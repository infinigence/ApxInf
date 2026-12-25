# Released PI0.5 FP8 recipes for Thor SM110

The parent directory contains 21 exact-key recipes for two-view PI0.5 static
FP8, T=10, H=10, action width 32 and 10 flow steps. Use the existing benchmark
and model loader; no dedicated reproduction script is needed.

## Normal build and benchmark

Follow the repository's [CUDA build instructions](../../../../../../README.md#build-apxinf).
The supported environment is Thor SM110/20 SMs, CUDA 13.2/nvcc 13.2.86,
cuBLASLt 13.4.1 and the ordinary automatically detected `sm_110` target
(CUTLASS `sm_110a`). The tested driver was 595.78. Explicit `sm_110a` and
multi-SM builds have different existing build fingerprints.

Prepare the checkpoint's `calibration.json` through the normal FP8 calibration
workflow, then run the benchmark from the repository root:

```bash
python scripts/bench_pi05.py --model-dir /path/to/pi05_libero_base \
  --model-variant fp8_static --layer l1 --action-horizon 10 \
  --warmup 10 --samples 50 --autotune
```

Bare `--autotune` reads the default hardware/toolkit directory containing
these recipes. Matching records are restored first, and only missing or
invalidated keys are tuned and saved. Use `--autotune RECIPE_DIR` to read
and write a different directory. With autotuning disabled, matching recipes
remain reusable under the existing inference policy. Leave prefetch overrides
unset to use model defaults.

## Verified measurements

On 2026-12-16, with 10 warmups and 50 measurements per process:

| Entry point / boundary | P50 |
|---|---:|
| Existing `bench_pi05.py`, L1, explicit recipe directory | **31.44 ms** |
| Native RGB input update + Graph replay + synchronization | **31.23 ms** |

The Python command had autotuning enabled, but all requested operations came
from recipe/memory-recipe hits: **zero actual tuning, zero fallback**, and all
21 recipe file hashes remained unchanged. The native check also matched all
320 frozen action values bit for bit and passed eager/Graph integrity.

On 2026-12-17, bare `--autotune` measured **31.35 ms** L1 P50 and **31.90 ms**
P95 with the same 10 warmups and 50 samples. The wheel was built from a fresh
checkout using the top-level README. It previously measured 31.51 ms L1 P50
with the release directory passed explicitly. The bare run recorded 21 disk
recipe hits and 308 in-memory hits, with zero tuning or fallback and identical
hashes for all 21 files before and after the run.

These are different input/timing boundaries. L1 includes binding and action
readback costs; the native measurement excludes them. Neither is the complete
L2 Python-policy or websocket latency. The experiment changed no frequency or
page-pool settings; the existing clock policy is recorded in `validation.json`.
On shared boards, acquire the site's GPU/build lock before compiling/running.

## Later updates and scope

The source revision in `manifest.json` is provenance, not a load gate. Recipe
keys contain no Git commit. Later source updates keep restoring these records
when the existing exact operator keys remain unchanged.

All existing invalidation rules remain: operator build fingerprints and
schema/Spec versions, architecture, GPU capability/SM count, CUDA/cuBLAS
versions, operation shape/dtypes/layout/scales and execution policy must match.
An NVFP4 addition that changes the shared GEMM fingerprint still invalidates
GEMM records. `--autotune` tunes such misses instead of treating them as reuse.
There is no second compatible key, build-ID override or runtime key rewriting.
Native implementation/version/supports/alignment/workspace/prepare checks
remain unchanged. Other generated recipes remain ignored by Git.

Reusability does not guarantee unchanged whole-model timing after scheduling
or power-policy changes. The selections came from a bounded model-level
search and do not prove global optimality. Qualification covers the stated
workload/environment, not LIBERO task success or every input/device.

`manifest.json` identifies checkpoint/calibration and recipe hashes;
`validation.json` records the actual benchmark command, samples and boundaries.
Normal inference uses the checkpoint's own calibration, not a bundled test
input package. Earlier fixed-input native evidence, including explicit
`sm_110a` measurements, is retained at PR #294 commit
`804f25e15f359fcf6fd9ada51ebd8d6a5e56b86e`; it is not a runtime dependency.
