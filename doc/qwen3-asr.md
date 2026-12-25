# Qwen3-ASR (`cuda_qwen3_asr`)

ApxInf provides a CUDA-native Qwen3-ASR-1.7B BF16 speech-recognition runtime behind
`apxinf_model::AsrTrait`, `apxinf_py.AsrRunner`, and `apxinf.Qwen3AsrPolicy`.

## Checkpoint Format & Conversion

Convert an upstream Hugging Face `Qwen3-ASR-1.7B` directory with
[`scripts/convert_qwen3asr_weights.py`](../scripts/convert_qwen3asr_weights.py):

```bash
python scripts/convert_qwen3asr_weights.py \
  --hf-dir /path/to/Qwen3-ASR-1.7B-hf \
  --out /path/to/Qwen3-ASR-1.7B-apxinf
```

The converter emits:

- `weights.safetensors`: single BF16 checkpoint plus `frontend.mel_filter` (`F32 [201, 128]`),
  matching the `transformers` Slaney mel filterbank (`--whisper-frontend` is optional).
- `config.json`: top-level `model_type: "qwen3_asr"` selects the `AutoModel` runtime; the
  `apxinf` metadata block (`runtime`, `dtype`, `languages`, `task`, `max_audio_seconds`,
  `sample_rate`) is informational and is not consumed by the loader.
- Tokenizer and config assets copied from `--hf-dir` (`tokenizer.json`, `tokenizer_config.json`,
  `generation_config.json`, `processor_config.json`, `chat_template.jinja`, etc.) so
  `Qwen3AsrPolicy.from_pretrained` loads directly from the converted directory without needing
  a separate `tokenizer_dir=`.

## Input & Language Contract

- **Waveform**: 1-D mono `float32` PCM at **16 kHz**, `1..=480_000` samples (`<= 30 s`).
  - Empty waveforms (`0` samples) and waveforms exceeding `480_000` samples are rejected.
  - Non-empty inputs shorter than `8_000` samples (`0.5 s`, `min_length = 8000`) are zero-padded to
    `8_000` before reflect-padded STFT (`50` valid mel frames -> `7` audio tokens -> `25` prompt
    tokens), matching Hugging Face `Qwen3ASRFeatureExtractor(padding=True)`.
- **Language / Task**: v1 supports `language="Chinese"` and `task="transcribe"`.
- **Prompt**: built internally (`<|im_start|>system...<|audio_start|>...<|audio_pad|>...<|asr_text|>`).
  Rust `AsrRequest` callers must pass an empty `prompt_token_ids`; the Python
  `AsrRunner.transcribe` binding has no `prompt_token_ids` parameter and passes
  an empty slice internally.

## Execution Architecture & Lifecycle

Every neural step executes on CUDA with zero CPU tensor roundtrips inside inference stages:

1. **GPU Log-Mel Frontend** (`cuda_qwen3_asr/model/frontend.rs`): reflect-padded STFT frames
   (`whisper_frames`), F32 DFT GEMMs (`cos_mat`/`sin_mat`), power, Slaney filterbank GEMM,
   global-max log-mel + F16-to-BF16 cast into leading `[valid_frames, 128]` rows, and on-device
   zero fill on trailing `[valid_frames..3000]` rows.
2. **Audio Tower + Projector** (`cuda_qwen3_asr/model/encoder.rs`): chunked 3-layer Conv2D stack,
   channel-permuted `conv_out` GEMM, on-device chunk packing with sinusoidal `audio.pos_emb` via
   `ops::elementwise::add`, 24 transformer encoder layers with windowed non-causal attention,
   `ln_post`, and 2-layer GELU multimodal projector.
3. **Text Decoder + CUDA Graph Capture** (`cuda_qwen3_asr/model/decoder.rs`,
   `cuda_qwen3_asr/model/decode_step.rs`, `cuda_qwen3_asr/model_runner/decode.rs`):
   28-layer Qwen3 decoder with persistent KV cache (`KV_CAPACITY = 1024`),
   per-step `DecodeGraph` replay, and fixed-shape `AsrTrait::prepare`
   (`Qwen3AsrPrepared`):
   - `AsrTrait::prepare` captures the entire `frontend -> encoder -> prefill` chain into one CUDA
     Graph (`PreparedPhase` `stage_phase`) and captures the full 28-layer decode step (embedding
     gather through `lm_head` + `argmax` + device-side token handoff) into a second CUDA Graph
     (`DecodeGraph`).
   - **Device-side token handoff**: the decode step ends with a graph-captured D2D copy of the
     greedy argmax (`ws.index -> ws.token`), and the first replay is seeded by a D2D copy from
     prefill's argmax tensor (`prefill_ws.index`). In graph decode the next-step input token id
     therefore stays on device and is never uploaded from the host between replays.
   - **Host-controlled EOS boundary**: `apxinf-cuda-new` exposes fixed-DAG CUDA Graph capture/launch
     only (`cudaGraphInstantiate`/`cudaGraphLaunch`; no conditional WHILE node), and ASR stops
     dynamically on EOS with variable output length, so the host replays `DecodeGraph` per token
     and checks EOS. Per-step host traffic in graph decode is exactly:
     1. **4-byte argmax readback**: `copy_to_host_on(ctx.stream())` (stream-ordered
        `cudaMemcpyAsync(D2H)` + `cudaStreamSynchronize` on the producing context stream) to read
        the greedy token id for the EOS/bounds check;
     2. **4-byte position upload**: `set_position` writes the current decode step's position to
        `ws.positions` via `copy_from_host_on(ctx.stream())`;
     3. **8-byte mapped attention metadata write**: `KvCacheDecodeMeta::update` writes the current
        decode step's `[valid_key_tokens, query_start]` (two `u32`s) into host-mapped device
        memory.
     The text tokenizer runs once on CPU after generation ends.
   - **Why not a single whole-loop CUDA Graph**: a graph spanning all decode steps would have to
     unroll `max_new_tokens` steps because the captured DAG cannot branch on EOS; the default bound
     is 512 (`MAX_NEW_TOKENS`) and the effective bound is clamped to the KV decode room. Unrolling
     would execute speculative steps past EOS (violating the no-speculative-work rule and hurting
     latency). All tensor computation stays on the GPU with zero CPU intermediate roundtrips; only
     the stopping control above crosses the boundary.
   - **Accepted scope (review, 2026-12-15)**: single-card on-device ASR may check EOS per token on
     the host; a full-GPU generation loop is not a merge requirement; the text tokenizer may run on
     CPU after generation; and token readback only waits on the runner stream that produced argmax
     (`id_to_host` uses `copy_to_host_on(ctx.stream())`). This is a scoped host-controlled EOS
     stopping boundary analogous to the CustomVoice precedent in `doc/model-execution-wiring.md`
     (`Accelerator port acceptance`) and leaves GPU/CUDA requirements for other model families
     unchanged.
   - **Measured per-step decode timing** (`APXINF_QWEN3ASR_TIMING=1`, debug `cargo test` build,
     47 decode replays producing the 48 output tokens of the 30 s speech fixture; `gpu_replay` is
     CUDA-event GPU duration, `host_sync_overhead = wall - gpu_replay`; representative runs on
     shared development boards):
     - Thor1 (`sm_110`): E2E graph avg wall **21.06 ms/step**, `gpu_replay` **20.83 ms**,
       `host_sync_overhead` **0.23 ms**; prepared 30 s avg **20.87 ms/step**, `gpu_replay`
       **20.52 ms**, `host_sync_overhead` **0.35 ms**.
     - Orin1 (`sm_87`): E2E graph avg wall **23.39 ms/step**, `gpu_replay` **23.13 ms**,
       `host_sync_overhead` **0.26 ms**; prepared 30 s avg **23.32 ms/step**, `gpu_replay`
       **23.08 ms**, `host_sync_overhead` **0.24 ms**.
     Host time in this debug build is an upper bound; the GPU replay dominates each step.
   - Direct (`AsrTrait::transcribe`) execution runs the frontend/encoder/prefill stage in an ad-hoc
     `ExecutionSession` cached by `(padded_samples, valid_frames)` and uses the captured
     `DecodeGraph` by default. The ad-hoc stage session retains only the single most recent
     `(padded_samples, valid_frames)` profile: a request whose length maps to a different key
     drops and re-prepares that session. Setting `APXINF_QWEN3ASR_GRAPH=0` selects the eager
     per-op decode fallback (`Decoder::decode_eager`), which uploads the 4-byte token id and
     position per step; it is useful for parity/debugging, not for the graph capture gate.

## Python API

### High-level Policy

```python
from apxinf import Qwen3AsrPolicy

policy = Qwen3AsrPolicy.from_pretrained("/path/to/Qwen3-ASR-1.7B-apxinf", device="cuda:0")
result = policy.transcribe(waveform_f32_16khz)
print(result["text"], result["token_ids"], result["stopped_reason"])
```

If an older converted directory lacks tokenizer files, `Qwen3AsrPolicy.from_pretrained` raises an
explicit error directing the caller to re-run `scripts/convert_qwen3asr_weights.py` or pass
`tokenizer_dir=`.

### Low-level Native Runner (`AsrRunner`)

```python
from apxinf_py import AsrRunner

runner = AsrRunner.load("/path/to/Qwen3-ASR-1.7B-apxinf", device="cuda:0")
runner.prepare(audio_samples=480_000, prompt_tokens=408, max_new_tokens=512)
out = runner.transcribe(waveform_f32_16khz, language="Chinese")
runner.clear_prepared()
```

`AsrRunner` contract details:

- `transcribe(waveform, language, task="transcribe", max_new_tokens=512)` has **no**
  `prompt_token_ids` parameter; the binding fills an empty slice and Qwen3-ASR builds its
  prompt internally.
- `prepare(audio_samples, prompt_tokens, max_new_tokens=512)` captures fixed-shape graphs for
  that exact profile. While a plan is prepared, `transcribe` requires
  `waveform.len() == audio_samples` exactly and rejects `max_new_tokens` above the prepared
  bound. `prompt_tokens` must equal the internally built prompt length for that audio length.
  To change the audio length, call `prepare` again (replaces the active plan) or
  `clear_prepared()`.
- `max_new_tokens` defaults to `512` (`MAX_NEW_TOKENS`) and is clamped to the remaining KV decode
  room (`KV_CAPACITY - prompt_tokens - 1`). It is an upper bound: generation can stop early on
  EOS (or the decoder position limit), as reported by `stopped_reason`.
- Without an active prepared plan, direct `transcribe` accepts variable lengths; its ad-hoc
  stage `ExecutionSession` keeps only the most recent `(padded_samples, valid_frames)` profile
  and replaces it when the audio length changes.

## Validation

```bash
# Non-ignored comparator test (host-only, checks NaN/Inf rejection)
cargo test -p apxinf-models-cuda --features cuda --lib cuda_qwen3_asr::tests::

# Rust + CUDA parity and fixed-shape prepare tests (on GPU host)
APXINF_QWEN3ASR_CHECKPOINT=/path/to/Qwen3-ASR-1.7B-apxinf \
APXINF_QWEN3ASR_FIXTURES=/path/to/fixtures \
cargo test -p apxinf-models-cuda --features cuda --lib cuda_qwen3_asr::tests:: -- --ignored --nocapture

# Python policy unit tests
pytest python/apxinf/tests/test_qwen3_asr_policy.py
```
