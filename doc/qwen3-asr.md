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
- `config.json`: `model_type: "qwen3_asr"` and runtime metadata for `AutoModel` dispatch.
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
  Requests to `AsrRunner` must pass an empty `prompt_token_ids`.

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
   `cuda_qwen3_asr/model_runner/decode.rs`): 28-layer Qwen3 decoder with persistent KV cache
   (`KV_CAPACITY = 1024`), per-step `DecodeGraph` replay, and fixed-shape `AsrTrait::prepare`
   (`Qwen3AsrPrepared`):
   - `AsrTrait::prepare` captures the entire `frontend -> encoder -> prefill` chain into one CUDA
     Graph (`PreparedPhase` `stage_phase`) and captures the full 28-layer decode step (embedding
     gather through `lm_head` + `argmax`) into a second CUDA Graph (`DecodeGraph`), replayed per
     generated token until dynamic EOS stopping (since `apxinf-cuda-new` does not expose a CUDA
     conditional WHILE graph node). Per-step host traffic during decode is limited to the 4-byte
     token/position update and 4-byte argmax readback for the EOS check.
   - Ad-hoc `AsrTrait::transcribe` caches stage `ExecutionSession` instances by `(padded_samples,
     valid_frames)` for variable input lengths and uses the captured `DecodeGraph` by default
     (`APXINF_QWEN3ASR_GRAPH=0` selects eager decode).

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

## Validation

```bash
# Rust + CUDA parity and fixed-shape prepare tests (on GPU host)
APXINF_QWEN3ASR_CHECKPOINT=/path/to/Qwen3-ASR-1.7B-apxinf \
APXINF_QWEN3ASR_FIXTURES=/path/to/fixtures \
cargo test -p apxinf-model --features cuda cuda_qwen3_asr -- --ignored --nocapture

# Python policy unit tests
pytest python/apxinf/tests/test_qwen3_asr_policy.py
```
