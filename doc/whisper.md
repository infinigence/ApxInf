# Whisper (`cuda_whisper`)

ApxInf provides a CUDA-native **Whisper large-v3-turbo** F16 speech-recognition
runtime behind `apxinf_model::AsrTrait`, `apxinf_py.AsrRunner`, and
`apxinf.WhisperPolicy`. The family-local notes (module layout, kernel geometry,
environment knobs, tests) live in
[`crates/apxinf-model/src/cuda_whisper/README.md`](../crates/apxinf-model/src/cuda_whisper/README.md).

## What it does

One request is one canonical 30 s window:

```
16 kHz mono F32 waveform (1..=480000 samples)
  -> reflect-pad, STFT, mel filterbank, log-mel            (F16 [1, 3000, 128])
  -> conv stem + 32 encoder layers                         (F16 [1, 1500, 1280])
  -> 4 decoder layers, greedy, runtime-built forced prefix (token ids)
  -> policy layer                                          (text)
```

The decoder prefix is built by the runtime from the language and task, not by
the caller: `<|startoftranscript|><|lang|><|task|><|notimestamps|>` (four
tokens, resolved through the checkpoint's own `lang_to_id` / `task_to_id`
tables). The runtime owns every neural computation from waveform upload to
token ids; `WhisperPolicy` owns only tokenizer loading and text decoding.

## Checkpoint Format

The converted checkpoint directory (for example
`41f01f3fe87f28c78e2fbf8b568835947dd65ed9-apxinf`) contains:

- `encoder.safetensors`, `decoder.safetensors`, `frontend.safetensors`;
- `config.json` with the validated geometry, control-token ids, suppression
  masks, `task_to_id` and `lang_to_id`;
- `manifest.json` with conversion provenance.

`WhisperConfig::validate` checks every compiled-in dimension (d_model 1280,
encoder/decoder layers 32/4, 20 heads, FFN 5120, vocab 51866, 1500 encoder
frames, 448 decoder positions, 128 mels, n_fft 400, hop 160, 480000 samples,
3000 frames), `dtype=float16`, `scale_embedding=false`,
`activation_function=gelu`, `sampling_rate=16000`, the control token ids, every
`suppress_tokens` / `begin_suppress_tokens` entry, and every language/task table
entry. A checkpoint that disagrees is rejected with the field and both values.

The converted checkpoint carries weights and `config.json` only — **it does not
bundle tokenizer files**. `WhisperPolicy.from_pretrained` therefore requires
either `tokenizer_dir=` pointing at the Hugging Face/Whisper tokenizer directory
(the standard tokenizer files such as `tokenizer.json`, or `vocab.json` +
`merges.txt` with the tokenizer config) or those files copied into
the checkpoint directory. `apxinf_py.AsrRunner` (token ids only) depends on
neither `transformers` nor `torch`.

## Input, Language and Task Contract

- **Waveform**: 1-D mono `float32` PCM at **16 kHz**, `1..=480000` samples
  (`<= 30 s`). Empty waveforms, waveforms above `480000` samples, and waveforms
  with NaN/Inf samples are rejected; shorter non-empty inputs are zero-padded to
  the canonical 480000 sample window by the runtime. There is no internal
  chunking: longer audio must be split by the caller.
- **Language**: explicit bare code from the checkpoint table (`"zh"`, `"en"`,
  `"de"`, ...; 100 entries advertised by `AsrContract::languages` /
  `AsrRunner.languages`). There is no language auto-detection: Rust
  `AsrRequest::language` is required (`None` is rejected) and Python
  `AsrRunner.transcribe` requires `language`. `WhisperPolicy` defaults to
  `language="en"` and accepts `language="zh"` (etc.) per call.
- **Task**: `"transcribe"` only. Whisper large-v3-turbo does not support
  translation, so `"translate"` is rejected explicitly at both the Rust and
  Python entry points. `WhisperPolicy` fixes `task="transcribe"`.
- **Prompt**: built internally. Rust callers must pass an empty
  `prompt_token_ids`; the Python binding has no `prompt_token_ids` parameter.
- **Token bound**: `max_new_tokens` must be at least 1. Whisper has 448 decoder
  positions and a 4-token prefix, so at most **444** tokens can be generated.
  Direct `transcribe` accepts an unclamped bound and reports `position_cap` if
  the decoder position limit binds before EOS; a prepared plan requires
  `max_new_tokens` in `1..=444`. In Python, omitting `max_new_tokens` (`None`)
  uses the family default (`444` for Whisper, `512` for Qwen3-ASR) and adapts
  to an active prepared plan (`min(default_max_new_tokens, prepared.max_new_tokens)`),
  while explicit over-limit values are passed through and rejected.
- **Stop metadata**: `stopped_reason` is `"eos"`, `"max_tokens"`, or
  `"position_cap"`; `token_ids` excludes the prefix and includes EOS when
  produced; `valid_tokens == len(token_ids)`.

## Python API

### High-level Policy

```python
import numpy as np
from apxinf import WhisperPolicy

policy = WhisperPolicy.from_pretrained(
    "/models/whisper-large-v3-turbo-apxinf",
    device="cuda:0",
    tokenizer_dir="tokenizer-files-here",  # tokenizer.json / vocab+merges
    language="zh",  # default is "en"
)
waveform = np.fromfile("speech_30s.f32", dtype=np.float32)  # 16 kHz mono, <= 480000
result = policy.transcribe(waveform)
result["text"]            # decoded string (special tokens stripped)
result["token_ids"]       # generated ids, prefix excluded, EOS included
result["stopped_reason"]  # "eos" | "max_tokens" | "position_cap"
result["valid_tokens"]    # == len(token_ids)
```

`waveform` is a 1-D `numpy.float32` array already at 16 kHz; strided arrays are
made contiguous by the policy, and non-1-D arrays (for example stereo) are
rejected. Empty waveforms, inputs longer than 480000 samples, non-finite
samples, `max_new_tokens < 1`, and unknown languages are rejected before
inference. `WhisperPolicy` loads the tokenizer with
`transformers.AutoTokenizer` (`local_files_only=True`), checks that tokenizer
files exist before importing `transformers` and validates the tokenizer before
loading the model runner (a missing directory raises `FileNotFoundError` naming
`tokenizer_dir=`). Both `from_pretrained` and `__init__` validate tokenizer and
runner compatibility: the tokenizer must have exactly 51866 tokens including
added special tokens and map `<|endoftext|>`, `<|startoftranscript|>`, `<|zh|>`,
`<|transcribe|>`, and `<|notimestamps|>` to ids 50257, 50258, 50260, 50360, and
50364 respectively, and the runner must report `model_type == "whisper"` and
`vocab_size == 51866` (mismatched checkpoints in `from_pretrained` are rejected
before loading the runner). When `max_new_tokens` is omitted (`None`),
`WhisperPolicy.transcribe` delegates to the runner's default budget so it works
with an active prepared Whisper plan; explicit values are validated and
forwarded verbatim.

### Low-level Native Runner (`AsrRunner`)

```python
import numpy as np
from apxinf import AsrRunner

runner = AsrRunner.load("/models/whisper-large-v3-turbo-apxinf", device="cuda:0")
assert runner.sample_rate == 16000
assert runner.max_audio_samples == 480000
assert "zh" in runner.languages

# Direct path: variable length within 1..=480000, lazy decode-graph capture.
out = runner.transcribe(waveform_30s_f32, language="zh", task="transcribe", max_new_tokens=444)
print(out["stopped_reason"], out["valid_tokens"], out["token_ids"][-1])  # eos 72 50257

# Explicit fixed-profile plan: captures stage + decode graphs once in prepare().
runner.prepare(audio_samples=480_000, prompt_tokens=4, max_new_tokens=444)
assert runner.is_prepared
out_prepared = runner.transcribe(waveform_30s_f32, language="zh", max_new_tokens=444)
runner.clear_prepared()
```

`AsrRunner` contract details (also documented in
[`crates/apxinf-py/apxinf_py.pyi`](../crates/apxinf-py/apxinf_py.pyi)):

- `transcribe(waveform, language, task="transcribe", max_new_tokens=None)` has
  **no** `prompt_token_ids` parameter; Whisper builds its 4-token prefix from
  `language` and `task`. Language codes are the family's own bare codes
  (`runner.languages`). `"translate"` is rejected for Whisper large-v3-turbo.
- `prepare(audio_samples, prompt_tokens, max_new_tokens=None)` captures fixed
  profile graphs. For Whisper: `audio_samples` in `1..=480000`,
  `prompt_tokens == 4`, `max_new_tokens` in `1..=444`. Omitting
  `max_new_tokens` selects `runner.default_max_new_tokens` (`444` for Whisper,
  `512` for Qwen3-ASR); explicit over-limit values (such as `512` or `445` for
  Whisper) are rejected.
- While a plan is active, `transcribe` requires the waveform length to equal
  `audio_samples` exactly and any explicit `max_new_tokens` not to exceed the
  prepared bound; omitting `max_new_tokens` adapts to
  `min(default_max_new_tokens, prepared.max_new_tokens)`. Mismatches fail
  explicitly. Re-calling `prepare` replaces the active plan;
  `clear_prepared()` reverts to the direct path (variable lengths again
  accepted). A plan is reused sequentially on one thread.
- `model_type`, `vocab_size`, and `default_max_new_tokens` expose the loaded
  runtime's family identity and default budget so policies can reject
  mismatched runner/tokenizer pairings.

## Rust

Direct transcription through the `AsrTrait` contract:

```rust
use apxinf_model::asr_trait::{AsrRequest, AsrTrait};
use apxinf_model::cuda_whisper::WhisperModel;

let model = WhisperModel::load(&checkpoint_dir, 0, false, None)?;
let request = AsrRequest {
    waveform: &samples,               // 1..=480000 f32 samples at 16 kHz
    language: Some("zh"),             // explicit bare code; no auto-detect
    task: Some("transcribe"),         // None defaults to "transcribe"
    prompt_token_ids: &[],            // runtime builds the 4-token prefix
    max_new_tokens: 444,              // >= 1; decoder cap is 444 generated tokens
};
let out = model.transcribe(&request)?;
```

Explicit fixed-profile preparation:

```rust
use apxinf_model::asr_trait::{AsrRequest, AsrSpec, AsrTrait, PreparedAsr};
use apxinf_model::cuda_whisper::WhisperModel;

let model = WhisperModel::load(&checkpoint_dir, 0, false, None)?;
let plan = model.prepare(&AsrSpec {
    audio_samples: 480_000,  // 1..=480000; every replay must match exactly
    prompt_tokens: 4,        // fixed 4-token Whisper prefix
    max_new_tokens: 444,     // 1..=444
})?;
let out = plan.run(&AsrRequest {
    waveform: &samples,      // must be exactly 480_000 samples
    language: Some("zh"),
    task: Some("transcribe"),
    prompt_token_ids: &[],
    max_new_tokens: 444,     // <= prepared bound
})?;
```

`WhisperModel` is also the model returned by the `whisper` registry entry
(`cuda_whisper::load::load` via `AutoModel`), which validates `LoadOptions`
(precision must be `auto`, CUDA device only, absolute `tuning_path`).

## Execution Architecture & Graph Boundary

1. **GPU log-mel frontend** (`frontend.rs`, native `whisper_frontend` kernels):
   reflect padding, F32 STFT GEMMs, power, mel filterbank GEMM, global-max
   log-mel + F16 cast. All uploads run on the context's non-blocking stream.
2. **Encoder** (`encoder.rs`): conv stem + 32 pre-norm transformer layers +
   final LayerNorm, F16 activations with F32 GEMM intermediates and checkpoint
   weights uploaded lazily on the context stream.
3. **Decoder** (`decoder.rs`): 4 layers with self-attention KV cache append and
   cross-attention over the encoder memory; the encoder K/V are bound once per
   request (`bind_encoder` / `bind_encoder_into`).
4. **Greedy generation** (`generation.rs`, `decode_graph.rs`): checkpoint
   `suppress_tokens` / `begin_suppress_tokens` bias masks, argmax, EOS latch,
   448-position cap.

Default direct path (`no env`): one relaxed `ExecutionSession` per model,
persistent scratch/workspaces, and a decode graph captured lazily on the first
direct transcription. The eager 4-token prelude (language/task prefix warm-up,
begin-suppress bias, first argmax with stream-ordered host readback) produces
the first token; the remaining loop is one CUDA 13 conditional `WHILE` graph
replay whose body audits to zero memcpy nodes. `APXINF_WHISPER_DECODE_WHILE=0`
selects a host-driven per-step graph replay (`UNROLL=N` captures `N`
straight-line steps); `APXINF_WHISPER_GRAPH=0` or `WS=0` selects the eager loop
inside the session; `SESSION=0` selects the session-less path. The execution
switches are snapshotted at model load; Rust operator switches and native
`PACK_F16`/`LN_VEC` latch on first use, while native `GEMV_WIDE`/`GEMV_SPLIT`/
`GEMV_WIDE_T` are read from the environment on each native GEMV launch.

Explicit prepared plan (`AsrTrait::prepare` / `AsrRunner.prepare`):

- `prepare` allocates persistent buffers/caches, captures the
  `frontend -> encoder -> cross-attention bind` stage as one CUDA graph
  (`PreparedPhase`), captures the decode graph once starting at decoder
  position 4 (`capture_for_plan`), replays the stage once and warms the prelude
  in a dedicated relaxed session so the first `run` does not pay native-plan
  preparation.
- Each `run` validates the exact waveform length, `max_new_tokens` bound,
  language and task; uploads the waveform prefix through pinned host staging
  with `copy_from_host_async` (tail stays zero); replays the stage graph; runs
  the per-request 4-token language/task prelude eagerly (positions 0..3 plus
  begin-suppress bias and argmax, reading the first token via stream-ordered
  `copy_to_host_on`); then replays the already-captured decode graph.
- **Honest graph boundary**: the stage graph and decode graph are captured once
  in `prepare` and never re-captured in `run`; the per-request language/task
  prelude remains eager because different requests may use different language
  and task token ids and the first token must be host-visible.
- No legacy default-stream `cudaMemcpy` and no device-wide synchronize appear in
  the hot path; host readbacks go through stream-ordered `copy_to_host_on` /
  mapped buffers, and the WHILE replay synchronizes only the producing context
  stream.

## Supported profile

One geometry is compiled in; the loader rejects anything else:

| | |
|---|---|
| architecture | `whisper-large-v3-turbo` |
| dtype | `float16` weights and activations (F32 frontend/GEMM intermediates) |
| encoder / decoder | 32 / 4 layers, width 1280, 20 heads × 64, FFN 5120 |
| encoder frames | 1500 |
| decoder positions | 448 (max 444 generated tokens after the 4-token prefix) |
| audio | 30 s, 16 kHz, n_fft 400, hop 160, 128 mel bins, 3000 frames |
| vocabulary | 51866 |
| control tokens | SOT 50258, `<\|zh\|>` 50260, `<\|en\|>` 50259, transcribe 50360, translate 50359, notimestamps 50364, EOS 50257 |

## Knobs

26 execution environment variables (plus diagnostic
`APXINF_WHISPER_SESSION_STATS`) select the session/workspace/graph paths and
individual fused/GEMV/attention/frontend kernels. Defaults and exact semantics
are listed in
[`crates/apxinf-model/src/cuda_whisper/README.md`](../crates/apxinf-model/src/cuda_whisper/README.md#knobs).
Set them before loading the model / first use in a process (latched switches
cannot be changed afterwards; native GEMV switches are re-read per launch).

## Limits

- 30 s per request; no internal chunking.
- No language auto-detection (`AsrRequest::language` / `AsrRunner.transcribe`
  `language` is required); `WhisperPolicy` defaults to `"en"`.
- No timestamps (`<|notimestamps|>` profile only).
- All 100 language codes resolve through the checkpoint table, and only
  `"transcribe"` is supported (`"translate"` is rejected because
  `whisper-large-v3-turbo` does not translate). Only the `zh` / `transcribe`
  path is validated against a frozen oracle.
- Tokenizer files are not bundled in the converted checkpoint; pass
  `tokenizer_dir=` to `WhisperPolicy` (or copy the files into the checkpoint
  directory). Both `from_pretrained` and `__init__` validate the tokenizer
  (exactly 51866 tokens including added special tokens, with the required
  special-token ids) and runner compatibility (`model_type == "whisper"`,
  `vocab_size == 51866`).
- Device-side decode advance runs through the typed `WhisperDecodeAdvance`
  wrapper in `apxinf-cuda-new`, which retains the layer `KvCacheDecodeMeta`
  handles and validates active `WhileHandle` capture scope, stream, tensor
  shapes/alignment, and non-aliasing before launch.
- Waveforms must contain only finite samples; empty, oversized, and NaN/Inf
  inputs are rejected before upload.
- Prepared plans require exact waveform length (`audio_samples`), `prompt_tokens
  == 4`, `max_new_tokens <= 444`, and sequential reuse on one thread.
- `APXINF_WHISPER_GRAPH=1` (the default) has no eager fallback: a capture
  failure is a hard error.
- F16 only; no BF16/FP8 variant.

## Validation

```bash
# Host/unit tests (comparators, config validation, prepared spec, fixtures resolver)
cargo test -p apxinf-model --features cuda --lib cuda_whisper:: -- --test-threads=1

# GPU parity, end-to-end and prepared-plan tests (serial: shared CUDA context)
APXINF_WHISPER_FIXTURES=/path/to/whisper/fixtures \
APXINF_WHISPER_CHECKPOINT=/path/to/whisper-large-v3-turbo-apxinf \
cargo test -p apxinf-model --features cuda --lib cuda_whisper:: -- --ignored --test-threads=1 --nocapture

# Python policy unit tests
pytest python/apxinf/tests/test_whisper_policy.py
```

See the PR validation record for the measured results on thor1 (sm_110) and
orin1 (sm_87), including the non-default environment matrix, prepared-plan
variants, Python policy/runner checks, and paired latency measurements.
