# PI0.5 on HIP (AMD ROCm and Hygon DTK)

`crates/apxinf-model/src/hip_pi05/` is a second PI0.5 implementation, written
directly against `apxinf_hip::native` the way the CUDA one (`pi05/`) is written
against `apxinf-cuda-new`. It runs BF16 on Radeon 8060S (`gfx1151`, ROCm)
and Hygon BW (`gfx936`, DTK 26.04). Both use `device="hip:0"`.

## Layout: a self-contained port

`hip_pi05` imports no other model module. It owns copies of everything above the
device as well as everything below it:

| File | Owns |
|---|---|
| `config.rs` | checkpoint `config.json` parsing (LeRobot/OpenPI aliases), defaults, validation, time-embedding math |
| `checkpoint.rs` | SafeTensors reading, `[out, in]` → `[in, out]` transposes, Gemma `1 + w`, norm folding, synthetic weights |
| `weights.rs` | BF16 device weights, Q/K/V and gate/up packed into single GEMMs |
| `model.rs` | layer computations and stage methods |
| `runner.rs` | prepared inputs, execution policy, graph lifetime and `VlaRuntime` |
| `load.rs` | loader |

The copies are deliberate: a change made for the CUDA implementation (its FP8
schedule, say) cannot alter HIP's results, and the reverse. Agreement between
the two comes from passing the same accuracy fixtures, not from shared code, and
`scripts/check_model_family_boundaries.sh` enforces that neither imports the
other. Frontend overrides arrive in `LoadOptions::config`, typed as
`pi05::Pi05Config` (Python passes view/horizon overrides through it); `AutoModel`
converts that into `hip_pi05::Config` before calling the port, so the conversion
lives outside both families.

The layers follow `pi05/model/blocks/bf16.rs` operator for operator, so the
two implementations can be compared stage by stage. Attention providers
can round intermediate values differently. Three choices keep the HIP
execution plan stable across calls.

- Per-step modulation depends only on the fixed time schedule and is computed
  once at load, not every inference.
- Language layers write K/V straight into the prefix cache (which reserves the
  action rows), instead of copying them into it.
- Activations come from one `HipArena` per prepared plan, reset each run, so
  every run uses the same addresses. Inputs live in fixed buffers and nothing
  synchronizes mid-run. The model sizes one attention workspace for the
  largest of the vision, prefix and action calls on the context's stream.

`apxinf_hip::native` holds the operators (GEMM via hipBLAS; the norms and fused
residual norms, GeGLU, Euler step, gathers, QKV split with RoPE into a cache,
and non-causal attention). Each is tested against an F32 host reference at
pi05's shapes in `crates/apxinf-hip/tests/native.rs`.

## Attention and execution

`native::attention_kernel` selects a path by architecture and geometry.

- On AMD, the vendored CK forward instances cover `gfx115*`. CK split-KV on
  `gfx11*` uses four splits for ten action queries over a long prefix.
- On BW with OpenDAS enabled, the forward kernels handle unmasked BF16
  vision attention (16 heads of width 72) and prefix and action attention
  (8 query heads sharing one KV head of width 256). The wrapper passes
  the valid key count and the physical batch stride separately. Unused
  action slots in the prefix cache stay outside the softmax.
- The standard BW build uses `du_mma.h` for 16×16×16 BF16 matrix operations.
  One wave of 64 lanes processes 16 queries. Vision uses 72 channels per head.
  Prefix and action attention fold eight query heads over one shared KV
  head. The action expert divides keys into roughly 32-key groups and
  combines the partial outputs with log-sum-exp weights. Softmax accumulates
  in F32. A second matrix multiply adds the BF16 probability residual.
  This path also handles other supported head counts in an OpenDAS build.
- Masked or unsupported BW geometries use portable HIP attention. Set
  `APXINF_HIP_ATTENTION=apxinf` before loading to force that path for a comparison.

A prepared plan owns the device inputs, arena and captured output. The default
`PreferGraph` warms the exact shapes, then records RGB conversion (when used),
vision, the language prefix and the flow steps. Every call uploads the current
observation and fills the noise buffer before launching the graph. A changed
input spec replaces the implicit plan. With `PreferGraph`, a capture failure on
a healthy stream is reported in `PreparationStatus` and the plan runs eagerly.
`RequireGraph` propagates capture errors. `Eager` skips capture and warmup.

## OpenDAS Flash Attention on BW

This optional build uses the pure HIP generator from
[OpenDAS](https://developer.sourcefind.cn/codes/OpenDAS/flash-attention).
The commands below use the public AICC branch of the OpenDAS CUTLASS
mirror in place of the submodule host. They require DTK 26.04 with
`hipify-perl` and `du_mma.h`, CMake, Python 3 and Ninja or Make. Run
them once from the ApxInf root.

```sh
export ROCM_PATH=/opt/dtk APXINF_HIP_ARCH=gfx936
export APXINF_HIP_DAS_ROOT="$PWD/devlocal/hip-pi05/flash-attention"
src=https://developer.sourcefind.cn/codes/OpenDAS
git clone --no-recurse-submodules "$src/flash-attention.git" "$APXINF_HIP_DAS_ROOT"
git -C "$APXINF_HIP_DAS_ROOT" checkout --detach c38623ee0a2c4e37fc0a1e0b483d079190de1505
git clone -b feature/16x64-mmac-aicc "$src/cutlass_3.2.1.git" "$APXINF_HIP_DAS_ROOT/csrc/cutlass"
git -C "$APXINF_HIP_DAS_ROOT/csrc/cutlass" checkout --detach 8d3894084fe186442a6411b9df33d0f7f3eddb88
(cd "$APXINF_HIP_DAS_ROOT" && MHA_GPU_ARCHS=gfx936 MHA_CODEGEN_ONLY=1 bash compile.sh)
cargo test --release -p apxinf-hip -- --test-threads=1
```

Keep `APXINF_HIP_DAS_ROOT` exported for subsequent Cargo or maturin builds.
Cargo instantiates two non-causal BF16 kernels from the generated OpenDAS
headers. Both use 64 query rows and 64 keys per tile. This covers a 10- or
50-step action chunk in one query tile and doubles the block count for a
512-token prefix compared with a 128-row tile. The vision kernel checks the
72 valid columns of its 96-wide head. Both kernels use the OpenDAS
round-toward-zero BF16 conversion (`FLASH_ATTENTION_BF16_TYPE=1`) and write
one F32 log-sum-exp per query head on the caller's HIP stream.

Inference needs no Torch runtime, Python attention package or separate
OpenDAS shared library. The LIBERO evaluator uses PyTorch to read simulation
initial states. When packaging a binary with these kernels, include the
OpenDAS `LICENSE` and CUTLASS `LICENSE.txt` notices.

To check the dispatch without a fixture bundle, point `MODEL_DIR` at the
checkpoint and run both providers with the benchmark's built-in inputs.

```sh
for provider in auto dtk; do
  APXINF_HIP_ATTENTION="$provider" cargo run --release -p apxinf-model \
    --features hip --example pi05_hip_bench -- "$MODEL_DIR" --views 2 \
    --action-horizon 10 --token-count 21 --execution graph --iterations 30
done
```

Check `execution` and `attention_dispatches` in the JSON. For the LIBERO
checkpoint, expect `graph` with 448 calls under `das` for `auto` and
448 under `apxinf_or_dtk` for `dtk`. All other counts should be zero.
The counters record host dispatches during preparation and inference.
Graph replay reuses the captured calls. Supply `--reference` to check
accuracy. Unset `APXINF_HIP_DAS_ROOT` before rebuilding to omit OpenDAS.

## Use it

`AutoModel::load_model` routes `pi05` with `Device::Hip` to `hip_pi05::load`.
The supported variants are `auto` and `bf16`. Set `MODEL_DIR` to the checkpoint
directory and `TOKENIZER` to the PaliGemma SentencePiece file. The Rust example
also uses `FIXTURES`, the cross-backend bundle described below.

```sh
# On Hygon BW. For Radeon, use the ROCm root and the matching GPU target.
export ROCM_PATH=/opt/dtk APXINF_HIP_ARCH=gfx936
mkdir -p devlocal/hip-pi05
out=$(mktemp -d devlocal/hip-pi05/run.XXXXXXXX)

# Require graph execution. Use --execution eager for the comparison.
cargo run --release -p apxinf-model --features hip --example pi05_hip_bench -- \
  "$MODEL_DIR" --views 2 --action-horizon 10 --token-count 10 --execution graph \
  --images-u8 "$FIXTURES/task_08_first_replan-v2.nhwc-u8.raw" \
  --token-ids-u32le "$FIXTURES/task_08_first_replan.tokens.u32le" \
  --noise-bf16-u16le "$FIXTURES/task_08_first_replan-v2.noise-bf16.raw" \
  --reference "$FIXTURES/task_08_first_replan-v2.reference.json" \
  --dump-stages "$out/stages"

# Python: build the extension with HIP, then device="hip:0" everywhere
(cd crates/apxinf-py && maturin develop --release --features hip,extension-module)
python scripts/eval_libero.py --backend in-process --device hip:0 --precision bf16 \
  --model-dir "$MODEL_DIR" --norm-stats "$MODEL_DIR/norm_stats.json" --tokenizer "$TOKENIZER" \
  --action-horizon 10 --num-views 2 --action-dim 7 --suite libero_10 --tasks all \
  --seed 7 --trials-per-task 50 --replan-steps 5 --max-steps 520 \
  --results-jsonl "$out/results.jsonl" --summary-json "$out/summary.json"
```

`maturin develop --uv` is needed in a `uv` venv (no pip). The tokenizer crate
builds `sentencepiece-sys` with cmake; `pip install cmake` into the venv if the
host has none. ROCm 7.2's device linker on Ubuntu 26.04 needs the libxml2
workaround in `crates/apxinf-hip/README.md`.

## Comparing against CUDA

`pi05_stage_dump` (CUDA, `--features cuda`) and `pi05_hip_bench --dump-stages`
write the same stages as `.npy`: patches, vision tokens, prefix, every language
layer's K and V, the state after the first flow step, and the final actions.

```sh
python scripts/compare_pi05_stages.py <cuda-dump> <hip-dump>
```

prints cosine / relative L2 / max abs per stage in pipeline order; the first
stage whose agreement drops is where two implementations diverge.

## Radeon 8060S baseline (2026-10-27)

Fixtures: the cross-backend bundle (`cross-backend-accuracy-20260922`), 2 views,
H = 10, 10 flow steps. Gate: `doc/pi05-cuda-regression.md` BF16 — cosine >= 0.999,
relative L2 <= 0.05 against the bundle's `reference.json`.

| | vs reference: cosine / rel. L2 | eager latency P50 |
|---|---|---|
| HIP BF16, T=10 | 0.999991 / 0.0050 | 159 ms |
| HIP BF16, T=21 | 0.999991 / 0.0046 | 161 ms |
| HIP BF16, T=10, apxinf's own attention kernel (2026-10-21) | 0.999992 / 0.0042 | 265 ms |
| CUDA BF16 (Thor), T=10, same fixtures | 0.999994 / 0.0034 | — |

Against the CUDA stage dumps: patches bit-exact; every later stage >= 0.9994
(the worst is a language layer's V, 0.99947). That is slightly further from CUDA
than apxinf's own attention kernel was (0.99968): CK's BF16 rounding of the
probabilities does not match CUDA's attention any more closely. Repeat runs are
bit-identical.

Where the 159 ms goes (rocprofv3, one steady-state run): the GPU is busy 152 ms.
GEMMs take 132 ms of that — the language MLP 55 ms, the action expert's M = 10
GEMMs 58 ms at a third of memory bandwidth, vision 13 ms — and attention 7 ms.
Submitting the run's 2,310 launches takes the host 150 ms, nearly as long as the
GPU runs, so further GPU speed-ups need graph capture to show.

Python: `crates/apxinf-py/tests/test_smoke_pi05.py` passes on `hip:0` (7 tests).
LIBERO: in-process `eval_libero.py --device hip:0` runs through `AutoPolicy`.
LIBERO-10 tasks 0 and 1, 5 trials each (seed 7, H = 10, replan 5): **10/10
successes**, 162 ms model time per call (266 ms with apxinf's own attention
kernel, also 10/10). This is a smoke check, not the published 500-episode
protocol.

## Hygon BW checks

```sh
cargo test --release -p apxinf-hip -- --test-threads=1
cargo test --release -p apxinf-model --features hip --lib replay_reads_current_inputs_and_matches_eager -- --ignored
```

The first command checks operator results against host references. The second
requires a real device. It compares graph replay with eager inference after
changing the image, token IDs and RNG draw, and checks that a different token
count is rejected by the fixed-shape plan.

### Measurements on one 64 GB BW, DTK 26.04

The checkpoint was `lerobot/pi05_libero_base` (F32 SafeTensors, SHA-256
`21b8711787c4a75861b02cff6aa81675a3a943d32b435a68262ac4461e476ba4`).
The [tracked diagnostic inputs](../crates/apxinf-model/tests/fixtures/pi05_gpu/README.md)
provide the two RGB views, token IDs and 50×32 latent. For H = 10, both
HIP and the CPU F32 reference used the first ten rows of the latent.
The benchmark reads tokens as little-endian U32 and noise as little-endian
BF16, rounded to nearest with ties to even from the manifest's F32 values.
The Rust comparison used `gradient-t21-normal-noise` with H = 10 and
10 flow steps in one release build. DTK MMA used the `dtk`
override. OpenDAS used automatic selection. Each row uses 30 timed
`pi05_hip_bench` calls after preparation and a first run. The timer includes
input upload and synchronization and stops before action readback.

| Attention | Execution | P50 | P95 | Relative L2 vs. CPU F32 |
|---|---|---:|---:|---:|
| Portable HIP | graph | 136.24 ms | 136.37 ms | 6.25% |
| DTK MMA | eager | 55.20 ms | 55.72 ms | 3.77% |
| OpenDAS | eager | 45.76 ms | 46.09 ms | 2.34% |
| DTK MMA | graph | 52.01 ms | 52.06 ms | 3.77% |
| OpenDAS | graph | 42.68 ms | 42.71 ms | 2.34% |

OpenDAS reduced median graph latency by 17.9%. Warmup and capture each
issued 27 vision, 17 prefix and 180 action attention calls. All 448 went to
OpenDAS in the automatic run. For both DTK MMA and OpenDAS, graph and eager
returned identical actions. The portable HIP control exceeded the 5%
relative L2 limit on this input.

The first OpenDAS prototype used the default 128-row MQA tile. It reached
all 448 dispatches but missed the accuracy target (6.23% relative L2).
I varied the tile and BF16 conversion on the same input. With truncation
and a 64-row action tile, the error was 3.06%. Using 64 rows for the
prefix as well brought it to 2.34%. That gives nine query blocks per head
for the 533-token prefix, up from five, and still covers either action
horizon in one block. The original wheel-based experiment needed
`libtorch` and `libtorch_python`, so the integrated build instantiates the
two HIP kernels directly.

To check buffer boundaries, I filled unused KV rows with NaNs and placed
4 KiB guard regions at both ends of the inputs, output and log-sum-exp
workspace. All 38 shapes returned finite outputs and log-sum-exp values
without changing the guards or inputs. The cases included 63, 64 and
65 keys, padded batches and the 72-column vision heads.

At the Python `ModelRunner.infer_rgb` boundary, the timer also includes
action readback. Each configuration used 10 warmup calls and 30 samples
with the same images, token IDs and noise for both providers. All eight
outputs passed the CPU F32 gate. The table reports P50 and relative L2.

| Action horizon | Text tokens | DTK MMA | OpenDAS | DTK MMA L2 | OpenDAS L2 |
|---:|---:|---:|---:|---:|---:|
| 10 | 10 | 51.35 ms | 42.48 ms | 1.67% | 1.11% |
| 10 | 21 | 51.57 ms | 42.55 ms | 3.77% | 2.34% |
| 50 | 10 | 59.05 ms | 48.79 ms | 1.30% | 1.47% |
| 50 | 21 | 59.24 ms | 49.51 ms | 0.57% | 1.58% |

For each LIBERO-10 task, the first observation of trial 0 after ten settling
steps went through the policy's RGB and prompt preprocessing. Both providers
and the CPU F32 reference used the same two images, token IDs and supplied
latent. Each timing below is the median of the ten per-task P50s, using
the same 10 warmups and 30 samples. Errors compare the raw 10×32 actions.

| Provider | Median P50 | Median relative L2 | Max relative L2 | Min cosine |
|---|---:|---:|---:|---:|
| DTK MMA | 51.19 ms | 0.50% | 0.75% | 0.999972 |
| OpenDAS | 42.98 ms | 0.60% | 1.13% | 0.999950 |

On all ten inputs, OpenDAS reduced P50 by 15.3–16.3% and increased
relative L2. Both providers met the BF16 limits (cosine ≥ 0.999 and
relative L2 ≤ 5%). The DTK override reproduced the previous DTK outputs
exactly. The extension ran with Torch imports blocked for both the
fixed inputs and these first observations.

### LIBERO-10 on BW

I ran the in-process policy once with the original DTK MMA build and once
with OpenDAS enabled. Both runs used the same checkpoint, tokenizer,
normalization statistics and evaluation scripts. Each used LIBERO
`8f1084e3132a39270c3a13ebe37270a43ece2a01`, MuJoCo 3.2.3, robosuite 1.4.1,
seed 7, two views, H = 10, ten flow steps and five actions per replan.
Each trial started with ten settling steps and allowed up to 520 action
steps. Both runs covered all 50 initial states per task without retries.

| Attention | Successes | Replans | Mean model time per replan |
|---|---:|---:|---:|
| DTK MMA | 466/500 (93.2%) | 27,571 | 51.65 ms |
| OpenDAS | 460/500 (92.0%) | 27,671 | 42.60 ms |

With OpenDAS, mean model time fell by 17.5% and the observed success rate
fell by 1.2 percentage points. Model time excludes simulator rendering
and action execution.

| Task ID | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| DTK MMA successes / 50 | 47 | 49 | 48 | 50 | 49 | 49 | 48 | 49 | 29 | 48 |
| OpenDAS successes / 50 | 48 | 50 | 48 | 49 | 47 | 49 | 49 | 50 | 24 | 46 |

Task 8 asks the robot to put both moka pots on the stove. Of its 50 initial
states, both runs succeeded on 14, only DTK MMA on 15 and only OpenDAS on
10. Both timed out on the other 11. Across the other nine tasks, DTK MMA
succeeded on 437/450 and OpenDAS on 436/450.

The policy seeds the model once per run and draws noise at every replan.
By the start of task 8, DTK MMA had consumed 20,151 draws and OpenDAS
20,082. Matching an initial state and seed therefore does not isolate the
effect of the attention kernel on the final outcome.

I replayed each of the 50 task-8 first observations with both providers
and the two original noise draws for that state. All 100 original first
action chunk checksums matched. For the raw 10×32 predictions, the median
relative L2 difference was 0.55% when changing only the provider and 8.36%
when changing only the noise (100 comparisons each, using DTK MMA or its
recorded draw as the reference). This replay covers the first plan only.
