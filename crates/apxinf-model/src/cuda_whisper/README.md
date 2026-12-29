# Whisper (large-v3-turbo)

OpenAI Whisper large-v3-turbo, ported into ApxInf as a native-F16 CUDA runtime
serving the `whisper` registry name. Input is a 16 kHz mono waveform of at most
30 s; output is decoder token ids plus a stop reason. Text decoding belongs to
the Python policy layer (`WhisperPolicy`).

This family is **one verified profile, not a general Whisper implementation**.
Every dimension below is compiled into the kernels; the loader rejects a
checkpoint whose `config.json` disagrees with them, naming the field and both
values. Adding a profile means adding a shape header and selecting it at build
time — never editing a literal inside a kernel.

## Registered names

| | |
|---|---|
| registry name | `whisper` (and the `apxinf` policy `whisper`) |
| torch family | `WhisperForConditionalGeneration` |
| loader | `cuda_whisper::load::load` (registry entry); `WhisperModel::load` |
| model | `cuda_whisper::WhisperModel` |

## Checkpoint

`openai/whisper-large-v3-turbo`, converted to `<rev>-apxinf` (three
`{encoder,decoder,frontend}.safetensors` shards + `config.json` + `manifest.json`).

| | |
|---|---|
| encoder | 32 layers, width 1280, 20 heads × 64, FFN 5120, GELU |
| decoder | 4 layers, width 1280, 20 heads × 64, FFN 5120 |
| encoder frames | 1500 (after the stride-2 conv2) |
| decoder positions | 448 (`max_target_positions`, also the greedy cap) |
| audio | 16 kHz mono, 480000 samples (30 s), n_fft 400, hop 160, 128 mel bins, 3000 frames |
| vocabulary | 51866 |
| control tokens | SOT 50258, `<\|zh\|>` 50260, `<\|transcribe\|>` 50360, `<\|notimestamps\|>` 50364, EOS 50257 |
| dtype | float16 weights, float16 activations (F32 frontend/GEMM intermediates) |

`config.json` is validated at load (`config::WhisperConfig::validate`): the 14
dimensions above, `scale_embedding=false`, `activation_function=gelu`,
`sampling_rate=16000`, the three control-token ids, and every entry of
`suppress_tokens` / `begin_suppress_tokens` against the vocabulary. The masks
used by the decode loop are read from the checkpoint, not compiled in. The
converted checkpoint carries weights and `config.json` only; tokenizer files
belong to `WhisperPolicy` (`tokenizer_dir=`, checked before importing
`transformers` and before loading the model runner; the loaded tokenizer must
have exactly 51866 tokens and the Whisper special-token ids).

## Module layout

| file | role |
|---|---|
| `shape.rs` | the one Rust copy of the kernel geometry, plus the `verify()` check against the linked native library |
| `config.rs` | checkpoint config parse + load-time validation + language/task token lookup |
| `load.rs` | `whisper` registry entry (`LoadOptions` validation, `cuda_recipe_options`) |
| `frontend.rs` | reflect-pad → STFT (F32 GEMM) → mel filterbank (F32 GEMM) → log-mel (F16) |
| `encoder.rs` | conv stem, 32 pre-norm transformer layers, final LayerNorm |
| `decoder.rs` | 4-layer decoder step: self-attention cache append, cross-attention over encoder memory, MLP |
| `generation.rs` | forced prefix, suppress masks, greedy loop, session-less and session paths |
| `decode_graph.rs` | graph capture: per-step, block and CUDA-13 WHILE variants using `WhisperDecodeAdvance` (`wait_and_read` / `wait_and_prepare`) and `WhileHandle`; prepared-plan capture/replay |
| `model.rs` | `AsrTrait` / `PreparedAsr` implementation, scratch/workspace/session ownership |
| `weights.rs` | the three-shard safetensors loader |
| `test_fixtures.rs` | fixtures-root resolver and NaN-safe comparison helpers for the GPU tests |

## Kernel geometry and its two definitions

`native/include/apxinf_cuda/whisper_shape.h` is the single C++ definition;
`shape.rs` mirrors it and `apxinf_whisper_geometry()` reports what the linked
library was actually built with. `shape::verify()` compares the two at model load
and fails with both tables on a mismatch. The control block shared by
`decode_advance.cu`, `argmax_advance_kernel` and the Rust host mapping is one
struct (`apxinf_whisper_decode_ctrl_t`) with a `static_assert` on its size and
alignment, so raising `max_target_positions` cannot grow the host mapping past
the device struct.

## Execution paths

Default (`no env`): one relaxed `ExecutionSession` per model, persistent stage
workspaces/scratch, and a captured decode graph replayed as a single CUDA 13
WHILE conditional graph. The decode graph is captured lazily on the first direct
transcription (the eager 4-token prelude runs first to produce the host-visible
first token); prepared plans capture eagerly in `prepare`.

| path | selector | shape |
|---|---|---|
| graph, WHILE | default (`SESSION=1`, `WS=1`, `GRAPH=1`, `DECODE_WHILE=1`) | one `ExecutionSession::dynamic` per model; persistent per-stage buffers; eager language/task prelude (4 prompt tokens + first argmax), then one WHILE-graph replay for the remaining tokens; the WHILE body audits to zero memcpy nodes |
| graph, per step | `DECODE_WHILE=0` (with `GRAPH=1`) | host re-replays one captured step per token, reading the argmax id via stream-ordered D2H |
| graph, block | `UNROLL=N` with `DECODE_WHILE=0` | `N` straight-line steps per replay; device advance writes a host-mapped run list |
| eager, session | `GRAPH=0` or `WS=0` (with `SESSION=1`) | eager greedy loop inside the relaxed session; variable-length buffers |
| session-less | `SESSION=0` | every buffer allocated per call; the rollback path |
| prepared plan | `AsrTrait::prepare` / `AsrRunner.prepare` | explicit fixed-profile CUDA graphs, see below |

`APXINF_WHISPER_SESSION`, `APXINF_WHISPER_GRAPH` and `APXINF_WHISPER_WS` are
snapshotted at model load. The Rust operator recipe switches (`DECODE_ATTN`,
`DECODE_WHILE`, `UNROLL`, fusion/GEMV flags) and the native frontend flags
`PACK_F16`/`LN_VEC` latch on first use (`OnceLock` / function-local `static`);
the native GEMV switches `GEMV_WIDE`, `GEMV_SPLIT`, `GEMV_WIDE_T` are read from
the environment on each native GEMV launch. Set all switches before loading the
model in a process; changing the latched ones after load/first use has no
effect.

All uploads are issued on the context's non-blocking stream
(`transfers::to_cuda_on` / `copy_from_host_async`), and host readbacks go through
stream-ordered `copy_to_host_on` / `HostMappedBuffer` copies. No legacy-default-
stream `cudaMemcpy` and no device-wide synchronize appear in the hot path; the
one sync at the end of a WHILE replay is `ctx.stream().synchronize()`.

### Prepared plan

`WhisperModel::prepare(&AsrSpec)` (exposed in Python as
`AsrRunner.prepare(audio_samples, prompt_tokens, max_new_tokens)`) validates and
captures a fixed profile:

- `audio_samples` in `1..=480000` (each replay must have this exact length and
  is zero-padded into the canonical 480000-sample device buffer; the tail is
  zeroed once);
- `prompt_tokens == 4` (the internal `[SOT, lang, task, notimestamps]` prefix);
- `max_new_tokens` in `1..=444` (448 decoder positions minus the 4-token
  prefix).

`prepare` allocates persistent buffers/caches, captures the frontend + encoder +
cross-attention K/V bind as one stage CUDA graph (`PreparedPhase`), captures the
decode graph once (`decode_graph::capture_for_plan`, starting at decoder
position 4; variant follows `DECODE_WHILE` / `UNROLL`), replays the stage once
and warms the eager prelude once inside a dedicated relaxed
`ExecutionSession::dynamic` so GEMM/attention native plans are prepared and the
first `run` does not pay preparation cost.

Each `run` validates the exact waveform length, `max_new_tokens` bound, language
and task, uploads the waveform prefix through pinned host staging with
`copy_from_host_async`, replays the stage graph, runs the 4-token
language/task prelude eagerly (positions 0..3 plus begin-suppress bias and
argmax; the first token is read back on the host via stream-ordered
`copy_to_host_on`), then replays the already-captured decode graph. The prelude
is the honest graph boundary: different requests may use different language/task
token ids, so it stays eager per request; the stage and decode graphs are
captured once in `prepare` and never re-captured in `run`. A plan is reused
sequentially on one thread (interior buffers are `RefCell`-owned); concurrent
`run` calls on one plan are not supported.

## Knobs

26 execution environment variables, each with a working default, plus the
diagnostic `APXINF_WHISPER_SESSION_STATS`:

| knob | default | non-default effect |
|---|---|---|
| `APXINF_WHISPER_SESSION` | `1` | `0` selects the session-less path (every buffer per call) |
| `APXINF_WHISPER_GRAPH` | `1` | `0` selects the eager greedy loop (effective only when `WS=1`) |
| `APXINF_WHISPER_WS` | `1` | `0` disables per-stage workspaces and implies graph off |
| `APXINF_WHISPER_DECODE_WHILE` | `1` | `0` re-replays one captured step per token from the host |
| `APXINF_WHISPER_UNROLL` | `1` | `N>1` captures `N` straight-line steps per replay; requires `DECODE_WHILE=0` |
| `APXINF_WHISPER_PACKED_ATTN` | `1` | `0` splits the encoder's packed QKV projection before attention |
| `APXINF_WHISPER_DECODE_ATTN` | `1` | `0` routes single-query cross-attention to generic FA2 instead of split-KV |
| `APXINF_WHISPER_DECODE_ATTN_LAYOUT` | `native` | `reorder` reads cached encoder K/V head-major |
| `APXINF_WHISPER_GEMV` | `1` | `0` keeps the vocabulary projection on the vendor GEMM |
| `APXINF_WHISPER_GEMV_DECODE` | `0` | `1` routes M=1 layer projections to the Whisper GEMV kernels |
| `APXINF_WHISPER_GEMV_SPLIT` | `1` (in range) | `0` disables the split-window native GEMV kernel |
| `APXINF_WHISPER_GEMV_SPLIT2` | `0` | `1` routes four `[1, 1280]` decode projections to split-window GEMV |
| `APXINF_WHISPER_GEMV_WIDE` | `1` | `0` disables the wide native GEMV kernel |
| `APXINF_WHISPER_GEMV_WIDE_T` | `128` | thread count in `32..=1024` for the wide native GEMV kernel |
| `APXINF_WHISPER_PACK_F16` | `1` | `0` disables the packed F16x4 native stage kernels |
| `APXINF_WHISPER_LN_VEC` | `1` | `0` disables the vectorized native LayerNorm kernel |
| `APXINF_WHISPER_FUSE_QKV` | `1` | `0` splits the packed QKV projection and Q scaling into two launches |
| `APXINF_WHISPER_FUSE_EMBED` | `1` | `0` separates the decode embedding gathers (with `FUSE_EMBED_LN=0`) |
| `APXINF_WHISPER_FUSE_EMBED_LN` | `1` | `0` keeps the first decoder LayerNorm separate; also implies `FUSE_EMBED` |
| `APXINF_WHISPER_FUSE_DECODER_LN` | `1` | `0` runs the decoder residual add as its own launch |
| `APXINF_WHISPER_FUSE_GELU` | `1` | `0` uses the exact erf GELU kernel instead of the vendor epilogue |
| `APXINF_WHISPER_FUSE_ADDLN` | `1` | `0` splits residual add and LayerNorm |
| `APXINF_WHISPER_FUSE_BOUNDARY_LN` | `1` | `0` splits each layer boundary residual add and LayerNorm |
| `APXINF_WHISPER_FUSE_CQ_SCALE` | `1` | `0` applies the cross-attention query scale as a launch |
| `APXINF_WHISPER_FUSE_SPLIT_APPEND` | `1` | `0` separates QKV split/scale from the K/V row scatter |
| `APXINF_WHISPER_FUSE_ARGADV` | `0` | `1` merges logits bias-add, argmax and decode advance |
| `APXINF_WHISPER_SESSION_STATS` | `0` | `1` prints operator-cache counters and selected profile (diagnostic) |

`APXINF_WHISPER_UNROLL > 1` requires `APXINF_WHISPER_DECODE_WHILE=0`; the
combination is rejected at runtime with a message naming both variables.
`APXINF_WHISPER_FUSE_EMBED=0` only changes the launch shape together with
`APXINF_WHISPER_FUSE_EMBED_LN=0` (`fuse_embed = fuse_ln || fuse_embed`).
`APXINF_WHISPER_GEMV_WIDE_T` values outside `32..=1024` fall back to `128`, so
a non-default check must use a valid value such as `256`.

The three execution switches (`SESSION`, `GRAPH`, `WS`) are snapshotted at
model load; the Rust operator switches and the native `PACK_F16`/`LN_VEC`
switches latch on first use (`OnceLock` / function-local `static`), while the
native GEMV switches (`GEMV_WIDE`, `GEMV_SPLIT`, `GEMV_WIDE_T`) are read from
the environment on each native GEMV launch. Set switches before loading the
model (or first use) in a process; changing a latched switch afterwards has no
effect. The prepared
plan captures its stage and decode graphs regardless of `SESSION`/`GRAPH`/`WS`;
its decode graph variant follows `DECODE_WHILE`/`UNROLL`.

The non-default verification matrix exercises every one of the 26 execution
knobs with a value that actually changes the selected path or kernel (for
example `GEMV_DECODE=1`, `GEMV_SPLIT2=1`, `FUSE_ARGADV=1`, `DECODE_WHILE=0`,
`UNROLL=2 DECODE_WHILE=0`, `FUSE_EMBED=0 FUSE_EMBED_LN=0`, `GEMV_WIDE_T=256`)
and reproduces the oracle tail token-exactly (72/72). Test-only variables
(`APXINF_WHISPER_FIXTURES`, `APXINF_WHISPER_CHECKPOINT`) are not part of that
set.

## Tests

35 host/unit tests plus seven `#[ignore]`d GPU tests, all resolving through one
fixtures root (`APXINF_WHISPER_FIXTURES`, plus `APXINF_WHISPER_CHECKPOINT`):

| test | reference |
|---|---|
| `frontend_matches_gpu_oracle` | `frontend/mel_oracle_gpu.npy` vs a `torch.stft` GPU oracle |
| `encoder_matches_gpu_oracle` | `encoder/enc_layer_in0.npy`, `enc_layer_outs.npy`, `enc_final.npy` |
| `decoder_matches_gpu_oracle` | `decoder/dec_*.npy` per-layer teacher-forced parity |
| `generation_tokens_match_oracle` | `decoder/greedy_tokens.json` |
| `model_transcribe_e2e_matches_oracle` | raw 30 s waveform → 72 generated tokens, token-exact, EOS |
| `prepared_plan_matches_direct_and_oracle` | `AsrTrait::prepare` plan vs direct path and oracle; replay validation |
| `direct_request_validation_rejects_bad_inputs` | empty/oversized/non-finite waveform, zero max tokens, non-empty prompt, missing/unknown language, unknown task |

The fixtures root must contain `frontend/`, `encoder/` and `decoder/`
subdirectories (or be one of them, for a single-stage run). The parity
comparators reject NaN/Inf (`test_fixtures::within_tol` / `worst_error`, with a
host-only unit test proving a NaN fails the comparison). The GPU tests share
one CUDA context per test process and must be run serially
(`--test-threads=1`).

L3 operator coverage lives in `crates/apxinf-cuda-new/src/ops/tests/l3_behavior.rs`
(grid-stride tail, reflect-range overflow, `hd128_decode`, geometry agreement).

## Known limits

- The converted checkpoint carries weights and `config.json` only.
  `WhisperPolicy.from_pretrained` requires tokenizer files (`tokenizer.json` or
  `vocab.json` + `merges.txt`); pass `tokenizer_dir=` pointing at the Hugging
  Face/Whisper tokenizer directory (or place the files in the checkpoint
  directory). Loading validates the tokenizer files, exact total token count
  (51866 including added special tokens), required Whisper special-token ids,
  and runner compatibility (`model_type == "whisper"`, `vocab_size == 51866`)
  in both `from_pretrained` and `__init__`, so a mismatched runner or tokenizer
  is rejected. `AsrRunner` needs neither `transformers` nor `torch`.
- The runtime resolves every language in the checkpoint's `lang_to_id` table
  (100 codes) through `WhisperConfig::language_token` and supports
  `task="transcribe"` only (`"translate"` is explicitly rejected for
  `whisper-large-v3-turbo`); only the `zh`/`transcribe` pair is validated
  against the frozen oracle. `WhisperPolicy` defaults to `language="en"`;
  there is no language auto-detection (`AsrRequest::language` is required).
- Timestamps are off (`<|notimestamps|>`); timestamp decoding is not implemented.
- 30 s maximum per request, no internal chunking. Longer audio must be split by
  the caller. Waveform samples must be finite; NaN/Inf inputs are rejected
  before upload.
- A prepared plan requires the exact `AsrSpec::audio_samples` waveform length
  per replay (`1..=480000`), `prompt_tokens == 4`, and `max_new_tokens` in
  `1..=444`; changing length requires preparing a new plan or clearing it.
  Plans are reused sequentially on one thread (interior buffers are
  `RefCell`-owned); concurrent `run` calls on one plan are not supported.
  Through a prepared plan the stop reason is `Eos` or `MaxTokens`
  (`PositionCap` is unreachable because the request bound is at most 444).
- Runtime `APXINF_WHISPER_GRAPH=1` has no eager fallback on capture failure: a
  shape the graph cannot capture is a hard error, not a silent slow path.
- Precision is F16 weights and F16 activations (F32 frontend/GEMM
  intermediates); there is no BF16/FP8 variant.
