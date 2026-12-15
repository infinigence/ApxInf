# PI0.5 FP8 recipes: Thor SM110, default weight prefetch

This package preserves the recipes that achieved **31.285908 ms** median run
P50 in three independent paired runs on 2026-12-15. Compared with the original
single-operator-tuned recipes on the **same PR head**, the median paired latency
reduction was **19.925%**. Both sides used default weight prefetch. Only five
recipe selections changed; model kernels and prefetch settings were unchanged.

## Compatibility

| Property | Validated value |
|---|---|
| Source | PR [#264](https://github.com/infinigence/ApxInf/pull/264), head `0df76aab6f5e36ff16764caf81e80e478bb6a2fd` |
| GPU | NVIDIA Thor, SM110, 20 SMs, 32 MiB L2 |
| CUDA toolkit / nvcc | 13.2 / 13.2.86 |
| cuBLASLt | 13.4.1 (`130401`) |
| Driver | 595.78; recipe CUDA/driver domain `1302` |
| GEMM | recipe schema 11, Spec 9, `gemm-kb1-87ca92851e530c14ea41dd51ee9b1af3` |
| Attention | recipe schema 7, Spec 6, `attention-kb1-3faa8c4b9b46a9bb93f6603b3e1f7bbd` |
| Model | `pi05_libero_base`, `fp8_static`; checkpoint/config hashes in `manifest.json` |
| Workload | 2 x 224 x 224 RGB views, 10 tokens, action horizon 10, action dimension 32, 10 flow steps |
| Frequency | Existing MAXN/nvhost_podgov policy, dynamic 315–1575 MHz; no clock or page-pool changes |

**This is an explicitly selected historical benchmark package.** Merged main
`5f8f684f` uses GEMM Spec 10 and a different build fingerprint. These files will
miss its exact keys. Do not rename files or rewrite key headers to bypass
compatibility checks. Thor SM101/CUDA 12.8 and CUDA 13.0/cuBLASLt 13.0.0 are also
outside the validated domain. cuBLASLt `config` is a heuristic candidate rank,
not a stable algorithm ID across library versions. Porting to another domain
requires validation and measurement there.

## Contents

- `best/`: all 21 validated recipes, including unchanged preparation/attention records.
- `original/`: the 21 original recipes for a controlled comparison on the same code.
- `recipe-changes.json`: the five exact selection changes, with unchanged keys.
- `inputs/`: the exact 640-observation calibration scales and fixed token/noise
  bytes. No observation images, model weights or task trajectories are included.
- `benchmark.patch`: the exact auxiliary patch used by the validation binary.
- `validation.json`: all six formal runs' 50 latency samples, unique dispatch
  choices, integrity results and the shared 320-value action bit pattern.
- `manifest.json`: source, environment, checkpoint identity and per-file SHA-256.
- `reproduce.py`: CPU-only package verification and an optional checked benchmark run.

The calibration is retained byte for byte, including its original provenance
metadata. The checkpoint actually loaded is identified separately by its
`model.safetensors` SHA-256 in the manifest.

## Reproduce

First obtain this directory from the PR checkout. Keep it available while
building the pinned historical source in a separate checkout:

```bash
export RELEASE_DIR=/absolute/path/to/pi05-fp8-0df76aab-sm110-cuda13.2
python3 "$RELEASE_DIR/reproduce.py"

# From an ApxInf Git checkout, create a clean checkout at the tested revision.
git worktree add --detach /absolute/path/to/pi05-repro-source \
  0df76aab6f5e36ff16764caf81e80e478bb6a2fd
cd /absolute/path/to/pi05-repro-source
git apply --check "$RELEASE_DIR/benchmark.patch"
git apply "$RELEASE_DIR/benchmark.patch"

export PATH=/usr/local/cuda/bin:$HOME/.cargo/bin:$PATH
export APXINF_CUDA_ARCH=sm_110a
export APXINF_NVCC_PARALLELISM=6
export CARGO_BUILD_JOBS=6
cargo build --locked --offline --release -p apxinf-model --features cuda \
  --example pi05_bench
export PI05_BINARY="$PWD/target/release/examples/pi05_bench"
```

Use a CUDA 13.2 installation with cuBLASLt 13.4.1 and the usual ApxInf native
build dependencies. `--offline` assumes dependencies are already cached. The
patch selects an explicit recipe directory through `PR264_RECIPE_DIR`, emits
action bits, skips a second graph-only measurement loop for RGB inputs, and
repairs an unrelated Cosmos3 loader compile error. It does not alter Pi0.5
production code or native GEMM/Attention sources. The historical binary hash is
recorded for provenance; a rebuild may have a different binary hash.

Point `MODEL_DIR` at the existing checkpoint directory. The helper checks the
weight and config hashes, uses the bundled calibration and input bytes, clears
prefetch overrides to select defaults, and runs without `--autotune`:

```bash
export MODEL_DIR=/absolute/path/to/pi05_libero_base
export RESULTS_DIR=/absolute/path/to/new-results
python3 "$RELEASE_DIR/reproduce.py" --binary "$PI05_BINARY" \
  --model "$MODEL_DIR" --recipe-set best --output "$RESULTS_DIR/best-1"
```

Each invocation is a fresh process with 10 warmups and 50 measurements. The
output directory must be new. On shared boards, acquire the site's GPU lock
before compiling/running. To repeat the paired experiment, invoke the helper
six times in this order, each with its own output directory:
`original, best, best, original, original, best`.

The helper rejects recipe changes, fallback/autotune dispatch, dispatch choices
different from the selected release set, non-finite values, eager/Graph
integrity failures, and outputs different from the frozen action bits. It
records the current binary hash, stdout, stderr and result JSON. Successful
package verification alone does not establish runtime compatibility or latency.

## Measured result and limits

| Pair | Process order | Original run P50 (ms) | Best run P50 (ms) | Reduction |
|---|---|---:|---:|---:|
| 1 | original → best | 39.240146 | 31.492873 | 19.743% |
| 2 | best → original | 39.027542 | 31.064011 | 20.405% |
| 3 | original → best | 39.070812 | 31.285908 | 19.925% |

The medians of the two P50 columns are **39.070812 → 31.285908 ms**. The
19.925% figure is the median of the three pairwise reductions. Timing is host
wall time around **RGB/token/noise input update + CUDA Graph replay + stream
synchronize**, including GPU image patchification. It excludes model loading,
quantization, preparation/capture, CPU image decoding/resizing, tokenization,
Python policy overhead and action readback. It is not pure kernel time or
complete policy end-to-end latency.

All six processes preserved the 21 recipe files, used only recipe or
memory-recipe dispatch, passed the original eager/Graph gate and produced the
same finite 320 action values bit for bit. No LIBERO task-success campaign or
cross-input/device validation was performed. The baseline is the original
recipe set on PR head, not the PR's parent commit. The calibration differs from
the author's reported 100 observations; this is an independent reproduction
case, not strict reproduction of the author's original test package.

The search evaluated 203 candidates, visiting 14 of 17 tunable runtime operator
classes in a bounded coordinate search. It does not prove global optimality.
Two M=1 conditioning/modulation records remain unchanged because their work is
prepared before the measured graph. Independent prefetch-off diagnostics were
35.957605 ms (original) and 36.806773 ms (best), one process each; they are not
paired performance claims. They illustrate why recipes selected for isolated
operators need not minimize a model with concurrent prefetch.

This package is delivered through Git/this PR. It does not install recipes into
the shared default cache or claim validation for current main.
