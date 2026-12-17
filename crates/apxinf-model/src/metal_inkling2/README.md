# Inkling-2 on Apple Metal

## Inkling-2-Small with disk streaming

**Experimental, pending device validation.** `oq4e-stream` is an explicit
text-only variant for the converted `Inkling-2-Small-oQ4e` layout. With
`model_type=inkling2`, omitting the variant or choosing `auto` fails before
weight loading. Mini keeps its resident path and its own defaults.
For Small, leave `APXINF_INKLING2_DENSE_QUANT`, `APXINF_INKLING2_HEAD_QUANT`
and `APXINF_INKLING2_KV_QUANT` unset. Requests to requantize these weights
or use Q8 KV fail before the first weight read.

### Inspect a local checkpoint

On Apple Silicon, use the pinned MLX 0.32.4 C++ SDK. Set `MODEL` to a
local directory containing `config.json`, the tokenizer and chat template,
`model.safetensors.index.json` and the unmodified main shards. Keep the files
unchanged while a model is open. The example uses the checkpoint template
with reasoning effort set to `none` and requests a direct text answer.

```sh
export MLX_ROOT=/path/to/mlx-0.32.4
export DYLD_LIBRARY_PATH="$MLX_ROOT/lib"
export MODEL=/path/to/Inkling-2-Small-oQ4e
export CARGO_TARGET_DIR=devlocal/inkling2-small-storage/cargo
cargo build --locked --release -p apxinf-model --features mlx --example inkling2_stream_run
example="$CARGO_TARGET_DIR/release/examples/inkling2_stream_run"
"$example" --inspect "$MODEL"
```

`--inspect` checks configuration, tensor names, shapes, data types, byte
ranges and tokenization. It reads the index and shard headers without
creating a Metal stream or reading tensor payloads. The 49-shard layout
contains 7,178,004,480 bytes of resident text tensors and 330,225,942,528
bytes of routed expert rows. These counts exclude vision and draft weights.
They do not predict peak process memory.

### Run a short example

Run only on a monitored machine with memory and storage headroom. A long
prefill can select every expert in a layer. The runtime does not enforce a
system memory or swap limit. Stop if memory pressure or swap grows.

```sh
"$example" --run "$MODEL" 'Write a detailed essay about the history of the Roman Empire.'
```

This runs one greedy request with at most 128 input tokens and 32 output
tokens. The example prints the answer, token IDs and time to first token
after loading. Decode rate uses the intervals between successive token
callbacks. There is no rate for fewer than two tokens. In Rust, use
`AutoModel::load_model` on `Device::Metal(0)` with
`LoadOptions.model_variant = Some("oq4e-stream".into())`. The example uses
the shared `LoadedModel::generate_streaming` entry.

### What runs on the device

* The non-looped text backbone has 48 layers. Attention, routing, global
  scales, embeddings and the output head remain resident. The first 40
  layers use NVFP4 expert rows with group size 16. The last eight use affine
  Q4 rows with group size 64 and per-group biases.
* Each layer routes eight of 384 experts per token. The host downloads the
  selected indices, sorts and deduplicates them across the current input
  rows, and reads only those rows from both projections. Metal I/O fills
  fresh MLX arrays in groups of at most eight commands and 64 loads per
  command. A failed read aborts the step. There is no resident fallback.
* The engine gathers global scales in the same order as the selected experts
  and remaps the indices to preserve token order and routing probabilities.
  The existing Metal operations run both projections. The output and final
  convolution state are evaluated before moving on to the next selection.
* One full decode step selects about 6.41 GiB of logical expert data. Actual
  physical reads depend on the system cache. No application expert cache is
  retained across steps.

Host routing is a synchronization point. This variant reports runtime-managed
preparation with no compiled block or decode-step profile. It skips MTP,
prefix reuse and batched decoding. Images, long contexts, repeated requests,
sampling and serving are outside this example's validation scope. Before
promotion, compare real answers and logits against a trusted reference and
check time to first token, decode intervals, process and allocator peaks,
swap and repeated requests on the intended Mac.

## Inkling-2-Mini with resident weights

Native Rust/MLX implementation of `thinkingmachines/Inkling-2-Mini` (`inkling2_loop`),
following [Adding a New Model](../../../../doc/adding-a-new-model.md) and
[MLX Backend](../../../../doc/mlx-backend.md).

## Architecture Summary (`inkling2_loop_text`)
- Hidden size `2304`, `24` physical layers expanded to `48` layer visits via
  `loop_config` (`core_start: 6`, `core_end: 18`, `num_passes: 3`, `gate_rank: 64`).
- Attention: GQA (`24` Q heads, `8` KV heads, `head_dim: 128`) with sliding-window
  local layers (`sliding_window_size: 1024`, `sconv_kernel_size: 4`, fixed `O(1)`
  Ring-KV buffer), relative attention (`d_rel: 16`, `rel_extent: 1024`), QK/rel L2
  clipping, and log-scaling.
- MoE: `128` routed experts, `top-8`, `intermediate_size: 1152`, `route_scale: 8.0`,
  `mlp_gate_softcap: 4.0`, `mlp_up_softcap: 25.0`.
- Attention residuals: `n_layers_per_attn_res_block: 6` with `AttnResQuery`.
- Quantization & Speculation: `modelopt` NVFP4 / MXFP8 / affine Q4/Q8 mixed precision,
  3-layer fused DSpark MTP drafter + n-gram copy drafter, hoisted-`xstats` certified
  `Q6/g64` Cauchy-Schwarz LM-head screen (zero-copy shared with the draft LM head,
  saving `-608 MB` device weights), exact Gumbel-Max speculative sampling, atomic
  `ShortConv` + KV prefix-cache snapshots, and ragged continuous batching (`B=1..8`).

## Memory Footprint & Apple Silicon Selection Guide

Measured on Apple M5 Ultra unified memory (4-prompt OpenCode coding suite, `512` new
tokens, zero swap across all tiers up to `320K`):

| Mode | Peak RSS (1K–16K) | Peak RSS (128K / 320K) | Mean Decode (M5 Ultra) | Fidelity | Recommended Mac RAM |
| --- | ---: | ---: | ---: | --- | --- |
| **Default-Lossless** (`BF16 + MTP`) | **19.57 GB** | **28.5 / 35.7 GB** | **195.8 tok/s** (`157–269 tok/s`) | 100% bit-exact | **36–48 GB+** (up to 240K on 48 GB; 320K on 64–96 GB+) |
| `APXINF_INKLING2_DENSE_QUANT=q8` | **18.93 GB** | **27.8 / 35.0 GB** | **204.3 tok/s** (up to `356 tok/s`) | Opt-in Q8 dense | **36–48 GB** or **96 GB+** for peak single-stream speed |
| `APXINF_INKLING2_DENSE_QUANT=q4` | **18.93 GB** | **27.8 / 35.0 GB** | **187.2 tok/s** (`14.4–14.7 ms` cycle) | Opt-in Q4 dense | **36–48 GB** lowest per-cycle latency |
| `+ APXINF_INKLING2_KV_QUANT=q8` | **19.57 GB** | **26.5 / 31.9 GB** | ~195 tok/s | 100% token-exact @ 128K–320K | **48 GB Mac** running full **320K** context with zero swap |
| Ragged Batching (`B=4..8`) | ~22–28 GB | — | **261 tok/s** (BF16) / **276 tok/s** (Q8) | Bit-exact per-slot | **64–96 GB+** multi-user / multi-agent serving |

## Recommended Commands by Hardware Tier

```sh
# 36–48 GB Mac (M5 / M4 Pro 48 GB) — default bit-exact lossless (195.8 tok/s):
./target/release/apxinf generate \
  --model /path/to/Inkling-2-Mini --model-name metal_inkling2 --device metal --greedy \
  --max-tokens 512 --prompt 'Write a lock-free ring buffer in Rust.'

# 48 GB Mac @ extreme 320K context (31.9 GB peak, zero swap, 100% token-exact):
APXINF_INKLING2_KV_QUANT=q8 ./target/release/apxinf generate \
  --model /path/to/Inkling-2-Mini --model-name metal_inkling2 --device metal --greedy \
  --max-tokens 512 --prompt 'Analyze this long codebase context.'

# 48 GB or 96 GB+ Mac — maximum single-stream speed (204.3 tok/s mean, up to 356 tok/s):
APXINF_INKLING2_DENSE_QUANT=q8 ./target/release/apxinf generate \
  --model /path/to/Inkling-2-Mini --model-name metal_inkling2 --device metal --greedy \
  --max-tokens 512 --prompt 'Write a lock-free ring buffer in Rust.'

# 96 GB+ Mac — multi-turn coding agent server with exact ShortConv+KV prefix reuse:
APXINF_INKLING2_PREFIX_CACHE=1 ./target/release/apxinf serve \
  --model /path/to/Inkling-2-Mini --model-name metal_inkling2 --device metal
```

## Mini runtime switches
- `APXINF_INKLING2_MTP=0|1` (default `1`): enable or disable the 3-layer MTP speculative draft/verify loop.
- `APXINF_INKLING2_MTP_DEPTH=<n>` (default `7`): override MTP draft depth (`APXINF_INKLING2_ADAPTIVE=1` adjusts dynamically).
- `APXINF_INKLING2_DENSE_QUANT=bf16|q8|q4` (default `bf16`): opt-in affine group-64 quantization of dense attention projections.
- `APXINF_INKLING2_KV_QUANT=bf16|q8` (default `bf16`): opt-in symmetric Q8 global KV cache (`31.89 GB` peak @ 320K, 100% token-exact).
- `APXINF_INKLING2_SCREEN_MODE=q6|q8` (default `q6`): certified LM-head argmax screen (`q6` uses hoisted-`xstats` Cauchy-Schwarz `L2·L2` and zero-copy shares weights with the draft head).
- `APXINF_INKLING2_DRAFT_HEAD_BITS=6|8|4|0` (default `6`): draft LM-head bit width (`6` shares the `q6` verify screen weights with zero extra allocation).
- `APXINF_INKLING2_TREE_VERIFY=0|1` (default `0`): opt-in star-extended top-2 tree verification for low-acceptance prompts.
- `APXINF_INKLING2_PREFIX_CACHE=0|1` (default `0`): opt-in cross-request atomic KV + `ShortConv` prefix reuse (`8.79×–1395×` warm TTFT).
- `APXINF_INKLING2_DECODE_TRACE=0|1` (default `0`): log per-request decode path and MTP verifier statistics to `stderr`.
