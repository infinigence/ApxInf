# Qwen3.8-27B-NVFP4

Vision-language model with 64 language layers — 48 Gated DeltaNet (linear attention) + 16 full
attention — quantized to mixed NVFP4/FP8 by NVIDIA ModelOpt. ApxInf runs it
on Jetson AGX Thor (sm_110): batch 1, BF16 KV cache, CUDA-graph decode.

Implementation: `crates/apxinf-model/src/qwen38/`, organized per
[Model Layer Architecture](model-layer-architecture.md).

## Optimizations are always on

There is no environment variable that turns a Qwen3.8 optimization on. The
validated configuration — fused NVFP4 FC1 with SwiGLU and requantization,
merged GDN decay projections, fused GDN norm + FP8 quantization, split-KV FA2
decode, CUDA-graph decode, batched FlashInfer GDN prefill — is the default code
path, selected by checkpoint shape and by what the build linked, not by the
caller's environment.

The two selection inputs that do exist are build- or shape-derived:

| Input | Effect |
|---|---|
| `sm_110` build target | compiles the native NVFP4 GEMM + SwiGLU kernel, surfaced as `apxinf_cuda_new::NVFP4_GEMM_SWIGLU`; other targets use the generic quantize → GEMM → quantize sequence. |
| prompt length = 2048 tokens | the fused kernel is specialized to M=2048; other prefill lengths take the generic path. |

`APXINF_QWEN38_GEMM_TUNE_CACHE` / `APXINF_QWEN38_TUNE_CACHE` still override the
autotune recipe directory, and the `qwen38_*` test harnesses keep their own
switches for A/B comparison, but neither changes which product path runs. See
[Qwen3.8 env-gate audit](qwen38-env-gates-audit.md).

## Requirements

- Jetson AGX Thor (sm_110) with the CUDA toolkit; ~20 GiB free device memory.
- The checkpoint directory as published (safetensors shards, `config.json`,
  tokenizer assets). No conversion needed — `AutoModel` detects the model
  from `config.json`.

```bash
cargo build --features cuda --release --bin apxinf
```

## Inference with the CLI

```bash
./target/release/apxinf generate \
    --model <path-to-Qwen3.8-27B-NVFP4> \
    --device cuda \
    --chat-options '{"enable_thinking": false}' \
    --prompt "What is the capital of France? Answer in one sentence."
```

```
The capital of France is Paris.

=== Generation Profile ===
TTFT:             752.4 ms
TPOT:             77.4 ms/token
Generation TPS:   12.92 tok/s
=========================
```

The prompt is rendered with the checkpoint's own `chat_template.jinja`. This
short-answer example disables thinking explicitly so the default 50-token CLI
budget is spent on the answer instead of the checkpoint's xhigh reasoning
trace. Omit `--chat-options` or set `enable_thinking` to `true` when that trace
is wanted, and raise `--max-tokens` accordingly.

| Flag | Effect |
|---|---|
| `--max-tokens N` | generation budget |
| `--system TEXT` | override the system message |
| `--no-eos-stop` | fixed-length generation |
| `--sample --temperature T --top-k K --top-p P --seed S` | categorical sampling |

Typical demonstrations are text chat/reasoning, image description or OCR, and
comparison of two ordered screenshots or document images. The HTTP interface
accepts those image/text blocks as described below; the color-order examples in
the validation report are protocol smoke tests, not a task-quality benchmark.

Latency notes: online autotuning is disabled by default. A missing recipe
uses an inference fallback, which can make prefill substantially slower;
additional warm-up generations do not enable tuning. Explicit preparation
pays the tuning cost and persists recipes. The default directory is
`configs/tuning/nvidia/thor-sm110/cuda<version>-cublas<version>/`, relative to
the working directory. Each CLI invocation also pays weight loading and one
CUDA-graph capture.

## Ordered image and text requests

Build with `--features cuda,server` and start a resident server:

```bash
./target/release/apxinf serve \
    --model <path-to-Qwen3.8-27B-NVFP4> --device cuda:0 \
    --served-model-name qwen27b --port 8000 \
    --tuning-dir <absolute-recipe-directory>
```

For this checkpoint the default native KV capacity is 8192 total prompt and
generated tokens. HTTP `--max-input-tokens` and `--max-output-tokens` are
admission limits; increasing them does not enlarge that cache. Long reasoning
requests can provision it explicitly:

```bash
./target/release/apxinf serve \
    --model <path-to-Qwen3.8-27B-NVFP4> --device cuda:0 \
    --served-model-name qwen27b --max-model-len 73728 \
    --max-input-tokens 8192 --max-output-tokens 65536 \
    --tuning-dir <absolute-recipe-directory>
```

`--max-model-len` / `LoadOptions::max_model_len` configure this CUDA family's
prompt-plus-generation capacity. Explicit values are checked against
`text_config.max_position_embeddings` (or the top-level text checkpoint field)
before weights load. Other families reject this option. KV allocation may round
up internally, while request admission retains the exact configured limit.
Omitting the option preserves the existing allocation policy. This enables a
larger evaluation budget; it is not an accuracy result or a speedup claim.

Supply several `image_url` blocks and text blocks in the OpenAI request's
`messages[].content` array. Images must be inline PNG/JPEG base64 data URLs;
remote HTTP URLs are not fetched. Anthropic image blocks use the same decoded
RGB pipeline. See the [serving request example](../crates/apxinf-serving/README.md#image-input).

The checkpoint owns resize policy, normalization, patch layout and image-token
expansion. CUDA preprocessing preserves the CPU processor's uint8 antialiased
bicubic coefficient rounding and FP32-normalize-to-BF16 values. It reuses backend
resize/patch operators; the serving RGB cache is independent of this model and
device. `--model-variant cpu_preprocess` selects the original CPU processor for
comparison; omitted/`auto` selects CUDA for supported equal-RGB normalization.
Other normalization configurations retain CPU preprocessing.

Only the Qwen38 adapter currently selects `vision_preprocess/cuda.rs`; other
adapters keep their existing preprocessing path. The CUDA implementation accepts
BF16 patch16/temporal2/merge2 inputs with equal RGB normalization parameters.
The parent `vision_preprocess.rs` retains the shared checkpoint contract, image
admission and token/grid planning, plus the CPU implementation used by other
backends and numerical tests. The tower's 5120-wide output projection is
downstream of this preprocessing contract.

Each of up to 16 still images has its own position grid and independent visual
attention span. Image features are concatenated in input order and projected
to this checkpoint's 5120-wide language embeddings. The prepared visual profile
is keyed by ordered per-image patch counts, with stable staging buffers across
input-address changes. Transposing a grid reuses the plan while recomputing
positions from its current height/width. This shares no weights or family code
with the 35B MoE model.

Image count includes conversation history. The existing image-byte, decoded-pixel
and expanded-prompt limits still apply. Decoded RGB reuse avoids container
decoding only; it does not cache visual embeddings or language KV state.

## Benchmarking

For ordered-image HTTP measurements, CPU/CUDA preprocessing comparisons,
BLINK multi-view results and the unresolved independent-reference discrepancy,
see [multimodal validation](qwen38-multimodal-validation.md).

```bash
cargo run -p apxinf-model --features cuda --release --example qwen38_bench -- \
    <path-to-Qwen3.8-27B-NVFP4> --prompt-len 2048 --max-new 128 \
    --prepare --tuning-path ./devlocal/qwen38-bench/recipes

cargo run -p apxinf-model --features cuda --release --example qwen38_bench -- \
    <path-to-Qwen3.8-27B-NVFP4> --prompt-len 2048 --max-new 128 --warmups 2 --repeats 10 \
    --tuning-path ./devlocal/qwen38-bench/recipes
```

`--prepare` enables tuning in a separate process, verifies two deterministic
generations and exits without reporting latency statistics. The measurement
process disables tuning. Keep checkpoint, shapes, toolkit, kernel build and
recipe directory identical between the two commands; repeat preparation when
they change. Existing `APXINF_QWEN38_GEMM_TUNE_CACHE` and
`APXINF_QWEN38_TUNE_CACHE` overrides still take precedence for their operations;
unset them when using the explicit directory above, or keep them identical
throughout preparation and measurement. Without `--tuning-path`, both modes
use the default hardware/toolkit directory from the same working directory.

Deterministic prompt through the public entry (`AutoModel` →
`generate_streaming`); JSON per repeat plus a summary. `--warmups` controls
the excluded generations (default 1). The run asserts identical tokens
across repeats.

2026-12-10, Thor-1 / CUDA 13.0, fixed MAXN clocks (1575 MHz GPC,
2601 MHz CPU, 4266 MHz EMC), NVFP4/FP8 weights and BF16 KV:

| Metric | Steady state |
|---|---:|
| Prefill / TTFT, 2048-token prompt | 447.3 ms |
| Decode | 13.07 tok/s |

The table uses means from ten generations after two excluded warmups, with
128 generated tokens and 127 decode intervals per generation. Use
`--warmups 2 --repeats 10`; the summary excludes repeats 0–1 and averages 2–11.
The historical run used the earlier example and manually excluded repeat 1;
the explicit warmup option now reproduces that same sampling rule directly.
All generated token sequences are identical. Preparation is a separate process;
the 12 recipe files remain unchanged during measurement. Selection reports
contain only `source=recipe` or `source=memory-recipe`, with no tuning or fallback.

The initial process showed a timing step and is retained as an unqualified
run. A complete second process, using the same frozen recipes and counting
all ten measured generations, gives the table above; its decode rates range
from 13.065 to 13.070 tok/s. This is a refreshed absolute measurement, not a
paired demonstration of a new decode-kernel speedup or an MTP result.
Evidence and local validation tools are retained under
`devlocal/qwen27b-multi-image/text-bench/`.
Benchmark source revision: `167b7d8d`; binary SHA256:
`fc3d3b5982d03ab89364c1c2ba25fce06e969f081adac32f441e5eadfbd1930f`.
Recipe-set SHA256:
`70730ad0c32cad72ed0ca0141eda45f44a8b30d281673a1a327f6752dfb4e625`.

## Correctness

Task accuracy and tensor numerical agreement are separate checks.
[GPQA Diamond](https://github.com/idavidrein/gpqa) completed all **198 questions: 96/198 (48.48%)**, thinking enabled with checkpoint
xhigh effort and the current **8192-token prompt+output capacity**. Per-question
output budgets are 5351–8054 tokens. There are 98 length-limited responses and
97 unfinished thinking spans; unfinished thinking has no final answer and scores
zero. This score is not a 64K-output evaluation or a qualification of general
model accuracy.

[BLINK](https://huggingface.co/datasets/BLINK-Benchmark/BLINK)
Multi-view_Reasoning validation scores **57/133 (42.86%)**, greedy,
no thinking and `max_tokens=32`. A separate CPU/CUDA preprocessing comparison
used `max_tokens=64`; all 133 predictions matched in that comparison.
It is one complete subtask, not the overall BLINK score. A newer 2026-12-14
whole-model no-thinking control gives native **53/133 (39.85%)** and matched
vLLM **55/133 (41.35%)**. Both favor A even after option meanings are swapped;
this is not evidence of a native-only visual defect. Thinking-mode and longer
GPQA-budget controls remain in progress. The
[validation report](qwen38-multimodal-validation.md#whole-model-accuracy-and-community-references)
records exact settings, completed-run identities and separately labeled community
references; published scores with different budgets are not substituted for
measured results.

- Quantizer contract suites: `qwen38_fp8_quant_contract`,
  `qwen38_nvfp4_quant_contract` (`apxinf-cuda-new`).
- The 2048-token end-to-end benchmark exercises `ops::gemm_swiglu` with the
  block-quantized binding in every layer and checks identical generated tokens
  across repeats. Other prompt lengths exercise the generic fallback.

## Limitations

- Batch 1, text and up to 16 still images; prompt + generation bounded by the KV capacity fixed
  at load (`max_seq_len`, minimum 4096).
- Video is not supported. Visual execution uses one prepared dense-attention
  traversal per image, rather than a fused variable-length multi-image kernel.
- Validated on sm_110 only.
