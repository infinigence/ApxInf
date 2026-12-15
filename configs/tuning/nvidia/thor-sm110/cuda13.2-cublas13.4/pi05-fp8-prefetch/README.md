# PI0.5 FP8 recipes with default weight prefetch

The 21 `.recipe` files in the parent directory are committed defaults for
two-view PI0.5 FP8, T=10, H=10, action dimension 32 and 10 flow steps. They are
loaded by the existing native hardware/toolkit lookup. No recipe-directory
override, historical checkout, patch or online autotuning is needed.

On current main `5f8f684f` plus this PR's benchmark options, three fresh
processes measured **31.07, 31.29 and 31.13 ms** P50 (median **31.13 ms**).
Every run used 10 warmups and 50 samples, restored the default recipes without
fallback/autotuning, preserved their hashes and matched the frozen output bits.

## Build and run from a fresh checkout

Use a Thor SM110 with 20 SMs, CUDA toolkit 13.2/nvcc 13.2.86 and cuBLASLt 13.4.1.
The validated build target is **`APXINF_CUDA_ARCH=sm_110a`**. Target spelling is
part of the existing build fingerprint; automatic `sm_110` builds and multi-SM
builds have different exact keys. These recipes are not claimed for those builds.
The tested driver was 595.78 (recipe compatibility domain `1302`).
During the current-main runs the existing board policy held GPC at 1575 MHz,
NVD at 1692 MHz and memory at 4266 MHz. The experiment changed no frequency or
page-pool settings. Different power/thermal policies can change absolute time.

Prepare the existing `pi05_libero_base` checkpoint, then run from the checkout:

```bash
export PATH=/usr/local/cuda/bin:$HOME/.cargo/bin:$PATH
python3 scripts/repro_pi05_fp8_recipes.py --model-dir /path/to/pi05_libero_base
```

This command selects `sm_110a` when no architecture override is set, builds the
current checkout, and runs a fresh benchmark process. It uses the bundled
calibration, fixed token/noise bytes and explicitly generated RGB bytes, default prefetch, 10 warmups and 50
measurements. Outputs go under `devlocal/pi05-fp8-prefetch/`. On a shared board,
acquire the site's GPU/build lock first.

To reuse an already-built binary:

```bash
python3 scripts/repro_pi05_fp8_recipes.py \
  --model-dir /path/to/pi05_libero_base \
  --binary target/release/examples/pi05_bench
```

`--verify-only` checks package hashes on CPU without compiling or running the
model. Successful file verification alone does not establish runtime
compatibility or performance. During execution the helper rejects fallback or
autotuning, changed recipes, unexpected dispatch choices, eager/Graph failures,
and action bits different from the frozen 320-value reference. It clears
prefetch/debug benchmark overrides so the command always measures this case.

The same recipes are also available to ordinary model calls made from the
checkout root with a compatible build and default recipe options. The helper
does not copy, rename, import or synthesize any recipe at runtime.

## Later code updates

The source revision in `manifest.json` records where measurements were made;
it is **not** checked by the loader. The recipe key contains no Git revision.
Subsequent commits continue to use these records when their exact keys match.
For example, changing documentation, Python serving code or an unrelated model
does not by itself change these operator build fingerprints.

All existing invalidation rules remain in force: GEMM/Attention build
fingerprints and schema/Spec versions, architecture, GPU capability/SM count,
CUDA/cuBLAS versions, operation shape/dtypes/layout/scales and execution policy
must match. An NVFP4 addition that changes the shared GEMM fingerprint still
invalidates GEMM records. A mismatch follows the existing miss policy; the
reproduction helper reports it instead of presenting fallback timing as a
successful reproduction.

No second compatibility key, build-ID override or automatic header rewriting
is introduced. Restored records still pass native implementation/version,
supports, alignment, workspace and prepare validation. Other generated recipe
files remain Git-ignored; only the 21 listed records are shipped.

Reusability and performance qualification are separate. A change to Pi0.5's
prefetch or scheduling may leave operator keys unchanged while changing the
best whole-model choices. Repeat the model measurement for such a change;
continued recipe hits do not guarantee an unchanged millisecond result.

## Measurement scope

See `validation.json` for independent runs and `manifest.json` for checkpoint,
input and recipe identities. Timing is host wall time around RGB/token/noise
input update + CUDA Graph replay + stream synchronization, including CUDA
patchification. It excludes loading, quantization, preparation/capture,
CPU image decode/resize, tokenization, Python policy work and action readback.

The selections came from the bounded whole-model search for PR #264 and were
qualified again on merged main. This is not a global-optimality claim. The
historical PR-head experiment measured 39.07 → 31.29 ms with a 19.925% median
paired reduction. Current-main qualification reports absolute latency only:
an attempted migration of the original control choices failed the frozen
output check, so its timing is excluded as an invalid performance baseline.
No new current-main paired speedup is claimed. The calibration contains 640
observations, different from the author's reported original 100. This fixed
case does not establish cross-input/device performance or LIBERO task success.

The calibration is retained byte for byte, including its original provenance
metadata. The weight/config hashes in `manifest.json` identify the checkpoint
actually loaded during this qualification.

The previous historical `0df76aab` reproduction archive remains available in
PR #294 commit `d19194d24f39de8b9e96766e300d1d572cc545a4`. It is not a runtime
dependency of these defaults.
