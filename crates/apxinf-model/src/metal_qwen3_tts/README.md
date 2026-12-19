# Native Qwen3-TTS CustomVoice on MLX

This Metal-specific module owns checkpoint interpretation, the generation
schedule and per-request state for Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice. It
implements `TtsTrait` with safe `apxinf-mlx` operations, without Python.
The reference is the EngineTailor MLX parity path: mlx-audio revision
`70f4add32911bab6f869b824864ad9f1e24dcb97` with the cast seams of EngineTailor
`282adc1dc5af4c48ffd17ea2f41e75cc5a24b7ee`, eager, on MLX 0.32.3.

The family admits batch one, non-streaming synthesis, the checkpoint's voices
and non-dialect languages (or `auto`), an optional style instruction and a
seed. Sampling follows `generation_config.json`, which must hold the validated
values (temperature 0.9, top-k 50, top-p 1, repetition penalty 1.05 for the
first codebook); `max_new_tokens` is the frame limit, admitted in `1..=8192`.
The maximum follows the supported CustomVoice checkpoint's
[generation config](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice/blob/0c0e3051f131929182e2c023b9537f8b1c68adfe/generation_config.json).
Other model types, sizes and geometry fail at load.

- `config.rs` checks the fixed geometry of the Talker, code predictor and
  waveform decoder, and reads voices, languages and dialect overrides.
- `weights.rs` checks every key and shape. All floating weights execute in
  BF16, as the reference casts them; codebooks are computed from
  `embedding_sum` and `cluster_usage` in BF16. The waveform encoder and the
  decoder's unused input projections are not read.
- `talker.rs` runs the 28-layer Talker with interleaved MRoPE (text-only
  positions are equal on all axes) and the 5-layer code predictor, with
  mlx_lm-style KV caches. Prefill computes logits for every row, as the
  reference does, so each matmul keeps the reference's shape.
- `sample.rs` reproduces `_sample_token`: control-token suppression, the
  repetition penalty, temperature, compiled top-k and categorical sampling.
  The family owns the MLX key: the seed resets it, and each sample splits it.
  First-code repetition membership is a request-local device array. Codec ids
  are not downloaded to construct history or penalty indices. Both vocabulary
  profiles are explicitly prepared with independent scratch keys at load,
  without consuming a request's random sequence.
- `codec.rs` decodes 300-frame chunks with 25 frames of left context. As in
  mlx-audio, its transformer applies a full causal mask, not the
  checkpoint's 72-frame sliding window.
- `ops.rs` holds the parity arithmetic: FP32 SiLU before the BF16 cast, and
  the reference's compiled GELU and RoPE. Local GELU and one/two-row rotary
  profiles prepare at load; each actual Talker prefill length prepares before
  model execution. These are local functions, not compiled layers or speech
  loops. Ordinary runtime invocations execute once.

At load, the selected predictor fusion evaluates each retained layer twice for
both one- and two-row device scratch inputs, after weight packing. Before
waveform execution, the decoder derives distinct GELU profiles from the actual
300-frame chunks, left context, upsampling ratios and loaded projection widths,
then prepares each with materialized BF16 device scratch. It does not run a
whole decoder or consume request RNG during preparation. These warm calls are
included in complete load/request latency. They do not by themselves prove
absence of native JIT across the rest of the model.

## Scoped EOS control boundary

On 2026-10-19 the requesting Metal maintainer accepted only a host EOS stopping
Boolean for this batch-one, non-streaming family. The pinned MLX 0.32.3 native
interface has no device conditional loop for exact early stopping. The family
compares the first codec id with EOS on device and downloads one Boolean byte
per Talker step. The host may stop the fixed predictor schedule on that flag;
it may not receive codec ids, logits, repetition history or other intermediate
tensors. Codes, repetition penalties, residual-code prediction and waveform
decoding remain on device until final public audio transfer.

EOS is checked before the length cap. A stopping or capped first code executes
no residual predictor and consumes no residual sampling keys. This exception
does not authorize maximum-length speculative work, a changed RNG sequence,
CPU tensor computation or a generic speech/LLM control exception. Static masks,
positions and KV offsets may be prepared from known geometry and loop counters,
not reconstructed from downloaded intermediate data. All numerical, warm
preparation, resource, lifecycle and performance gates remain required before
Ready. The owner's scope decision is not upstream PR approval or qualification.

Variants: the default `auto` runs the five code predictor MLPs on
`apxinf_mlx::fusions::SwigluMlpGemv` only on the measured MLX architecture
`applegpu_g16g` (M4). Other architectures retain the reference composition
and report that choice on stderr; a new architecture needs its own numerical
and timing qualification before default enablement. Its reduction order differs
from MLX matmul. On Apple M4 it
measured +1.66% over the parity path (eight utterances, p = 0.013) with
identical codes and waveforms. `reference` keeps the parity path's composed
SwiGLU everywhere.

The optional `APXINF_TTS_W8_PREDICTOR` and `APXINF_TTS_W8_TALKER` switches
independently enable affine group-64 decode copies. Set either to `1` for
8 bits or to `4`, `6` or `8` for that width. Unset, `0` and unrecognized
values leave that component on BF16. Only a single input row uses a copy.
Multi-row inputs use the original weights.

With predictor fusion, only the 20 attention projections get copies. Fused
SwiGLU reads its BF16 weights directly. The unfused predictor uses 35 copies
and the talker uses 196 when enabled. Load evaluates all enabled copies
together in one stream call.

Quantization is lossy. In the original M4 experiment, the same English text
with voice `serena` produced 12.72 s of audio with BF16, 12.96 s with the
predictor at 8 bits and 12.56 s with both at 8 bits. The PR records the
timings from that experiment, which predates the load-time changes.

CPU tests cover configuration admission, voices, languages, dialects,
decode switches and single-row selection. Native tests cover projection
selection, batched evaluation and parity with dequantized matmul. Device
qualification still requires reference codes and waveforms, repeated
requests, memory and latency checks on the target hardware.
