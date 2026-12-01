# Qwen3-TTS 1.7B-Base

The CUDA preview runs Qwen3-TTS in BF16 through the Rust `cuda_qwen3_tts` component API. The talker
selects the first codec code of each frame, the code predictor selects the
remaining 15 codes, and code2wav renders the frame as 24 kHz mono PCM. Each
codec frame covers 80 ms of audio.

## Checkpoint layout

Use the `Qwen3-TTS-12Hz-1.7B-Base` checkpoint directory as published. The Rust
loaders read the two SafeTensors files directly:

```text
<checkpoint>/
  model.safetensors
  speech_tokenizer/
    model.safetensors
```

## Run with reference embeddings

The Rust example accepts precomputed model inputs. Supply `step_embeds.bf16`
as rows of 2,048 little-endian BF16 values, and `prefill_embeds.bf16` as 114
rows of the same width for the reference prompt. The example cycles through
step rows and can synthesize prefill rows when the reference prefill is absent.
Use the original prefill and step inputs to compare against a reference run.

```bash
cargo run --release --features cuda -p apxinf-model --example tts_e2e -- \
  --ckpt /path/to/Qwen3-TTS-12Hz-1.7B-Base \
  --codec /path/to/Qwen3-TTS-12Hz-1.7B-Base \
  --bins /path/to/reference-inputs --frames 48 --seg \
  --dump-codes out.i32 --dump-pcm out.pcm
```

The example reports `stage_sum` (selected stages only) and per-run `[e2e-wall]` latency through host PCM, including the probe and any request-time codec capture. A normal first run starts at prefill with precomputed inputs, not raw text; later repeats continue its KV state. Neither measurement is an end-to-end speedup against the official text-to-speech API. BF16 is the default; W8 is opt-in. `codes_match=yes` checks talker decode
against the local probe path. Use `tts_predictor_check` for reference
predictor-code comparisons. The CUDA preview requires callers to supply the
embeddings. The `LoadedModel::Tts` adapter and Python text-to-speech entry
point for this CUDA family are pending.

## Decode codec codes directly

Input codes are little-endian `i32`, in frame order with 16 entries per frame.
The output is raw `f32` PCM at 24 kHz.

```bash
cargo run --release --features cuda -p apxinf-model --example tts_e2e -- \
  --codec /path/to/Qwen3-TTS-12Hz-1.7B-Base \
  --codes out.i32 --dump-pcm decoded.pcm
```
