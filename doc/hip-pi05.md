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

The layers follow `pi05/model/blocks/bf16.rs` operator for operator, with the
same rounding points, so the two can be compared stage by stage. Differences
that do not change a value:

- Per-step modulation depends only on the fixed time schedule and is computed
  once at load, not every inference.
- Language layers write K/V straight into the prefix cache (which reserves the
  action rows), instead of copying them into it.
- Activations come from one `HipArena` per prepared plan, reset each run, so
  every run uses the same addresses. Inputs live in fixed buffers and nothing
  synchronizes mid-run. The model shares one split-KV workspace across
  layers and denoising steps on the context's stream.

`apxinf_hip::native` holds the operators (GEMM via hipBLAS; the norms and fused
residual norms, GeGLU, Euler step, gathers, QKV split with RoPE into a cache,
and non-causal attention). Each is tested against an F32 host reference at
pi05's shapes in `crates/apxinf-hip/tests/native.rs`.

## Attention and execution

`native::attention_kernel` selects a path by architecture and geometry.

- On AMD, the vendored CK forward instances cover `gfx115*`. CK split-KV on
  `gfx11*` uses four splits for ten action queries over a long prefix.
- On BW, `du_mma.h` supplies 16×16×16 BF16 matrix operations. One wave of 64
  lanes processes 16 queries. Vision attention uses 72 channels per head.
  Prefix and action attention fold eight query heads over one shared KV
  head. The action expert divides keys into roughly 32-key groups and
  combines the partial outputs with log-sum-exp weights. Softmax accumulates
  in F32. A second matrix multiply adds the BF16 probability residual.
- Masked or unsupported BW geometries use portable HIP attention. Set
  `APXINF_HIP_ATTENTION=apxinf` before loading to force that path for a comparison.

A prepared plan owns the device inputs, arena and captured output. The default
`PreferGraph` warms the exact shapes, then records RGB conversion (when used),
vision, the language prefix and the flow steps. Every call uploads the current
observation and fills the noise buffer before launching the graph. A changed
input spec replaces the implicit plan. With `PreferGraph`, a capture failure on
a healthy stream is reported in `PreparationStatus` and the plan runs eagerly.
`RequireGraph` propagates capture errors. `Eager` skips capture and warmup.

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
cargo test -p apxinf-hip -- --test-threads=1
cargo test -p apxinf-model --features hip --lib replay_reads_current_inputs_and_matches_eager -- --ignored
```

The first command checks operator results against host references. The second
requires a real device. It compares graph replay with eager inference after
changing the image, token IDs and RNG draw, and checks that a different token
count is rejected by the fixed-shape plan.

### Measurements on one 64 GB BW, DTK 26.04

The checkpoint was `lerobot/pi05_libero_base` (F32 SafeTensors, SHA-256
`21b8711787c4a75861b02cff6aa81675a3a943d32b435a68262ac4461e476ba4`).
The same release binary ran a fixed synthetic RGB pair, 21 token IDs and
one supplied latent with H = 10 and 10 flow steps. Each row uses 30 timed
`pi05_hip_bench` calls after preparation and a first run. Timings include
the upload and synchronization. The action readback is outside the timer.

| Attention | Execution | P50 | P95 | Relative L2 vs. CPU F32 |
|---|---|---:|---:|---:|
| Portable HIP | graph | 133.75 ms | 133.95 ms | 6.25% |
| DTK | eager | 54.11 ms | 54.41 ms | 3.77% |
| DTK | graph | 51.70 ms | 51.78 ms | 3.77% |

The portable control missed the BF16 gate on this input. DTK passed all four
fixed inputs (H = 10 or 50, T = 10 or 21), with minimum cosine 0.99940
and maximum relative L2 3.77%. The controls used the same weights and CPU
references. The separate `scripts/bench_pi05.py` benchmark with the default
10-token prompt and H = 10 measured 51.65 ms P50 at the Python policy API
(10 warmups, 30 samples).

For each LIBERO-10 task, the first observation of trial 0 after ten settling
steps went through the policy's RGB and prompt preprocessing. HIP BF16 and
CPU F32 consumed the same two images, token IDs and BF16-representable
latent. Across the ten raw 10×32 action tensors, cosine was at least 0.99997
and relative L2 ranged from 0.34% to 0.75% (median 0.50%).

### LIBERO-10 on BW

The in-process policy completed all 500 episodes with **466 successes
(93.2%)**. The run used LIBERO `8f1084e3132a39270c3a13ebe37270a43ece2a01`,
MuJoCo 3.2.3, robosuite 1.4.1, seed 7, two views, H = 10, ten flow steps,
and five actions per replan. Each trial started with ten settling steps and
allowed up to 520 action steps. Each task used all 50 initial states once.

| Task ID | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Successes / 50 | 47 | 49 | 48 | 50 | 49 | 49 | 48 | 49 | 29 | 48 |

Task 8, placing both moka pots on the stove, accounted for 21 of the 34
timeouts. The model averaged 51.65 ms per call across 27,571 replans.
The ledger had no missing or repeated trials and no retries.
