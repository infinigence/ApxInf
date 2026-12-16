# GEMM tuning databases

Each hardware compatibility domain owns one shared `tactics.json` and one
diagnostic `tuning_report.json`. Records are keyed by the physical GEMM
contract, not by model, layer, or executor name.

```text
configs/tuning/<vendor>/<device-family>-sm<version>/cuda<major.minor>-cublas<major.minor>/
├── tactics.json
├── tuning_report.json
└── <exact-key-hash>.recipe
```

At runtime an exact key wins over a bucket key. Missing records use the safe
provider default in inference mode. With autotuning explicitly enabled, a real
request validates and benchmarks provider candidates, atomically merges the
exact winner into the hardware database, and records candidate measurements in
the report.

Legacy CUDA can also resolve older hardware-only directories when their records
are library-compatible. `kernel_build_id` and the full device name never reject
the whole legacy database. Provider
`implementation_version` (plus the relevant CUDA/cuBLAS compatibility for that
provider) controls record-local invalidation.

## cuda-new recipes

cuda-new GEMM and Attention default to the hardware/toolkit directory above,
independently of whether `tactics.json` exists. Each `.recipe` contains one exact
operator key and its selected implementation/configuration, not model weights or
a whole-model plan. Different models can share a record only when their exact
operator keys match. Build/device/library/shape/policy compatibility is validated
by the key; legacy JSON records are not imported.

PI05 `LoadOptions.autotune` and `pi05_bench --autotune` enable benchmarking on a
recipe miss during preparation or first execution, then persist the winner.
Without autotune, existing recipes are reused and misses use a safe fallback;
creating a cache directory alone does not tune anything. Explicit `cache_dir`
overrides the default; an empty string disables disk persistence. Paths are
relative to the process working directory unless explicitly absolute. Writes
require a writable directory. Generated `.recipe` files are machine-local
caches: `.gitignore` ignores `configs/tuning/**/*.recipe` on every vendor
side. Committed exceptions are the AMD measured defaults (see below) and the
explicitly listed, validated CUDA defaults described next.

## Released CUDA defaults

[PI0.5 FP8 with default weight prefetch on Thor SM110](nvidia/thor-sm110/cuda13.2-cublas13.4/pi05-fp8-prefetch/README.md)
ships 21 measured exact-key records in the ordinary hardware/toolkit directory.
With the documented GPU, libraries and build target, the existing loader uses
them automatically. The release records a source revision for provenance only;
it does not pin execution to that revision. Later unrelated commits continue
to hit the recipes when the exact operator keys remain unchanged.

All existing build/Spec/device/library/shape/policy invalidation and native
restore validation remain unchanged. Other generated CUDA recipe files stay
ignored by Git. The existing `scripts/bench_pi05.py --autotune RECIPE_DIR`
command reuses matching records from an explicit directory and tunes only
misses. Bare `--autotune` retains the default directory behavior.

## AMD / HIP GEMM recipes

`apxinf-hip` chooses between hipBLAS and hipBLASLt per GEMM shape. Neither wins
everywhere: measured over GR00T N1.7's 26 shapes on gfx1151, hipBLASLt is
1.05x–3.71x faster on the 13 shapes below the roofline ridge point and
0.58x–0.90x *slower* on the 5 above it, and no closed form separates the eight
near the ridge. The choice is therefore measured, not derived.

```text
configs/tuning/amd/<gfx-arch>/rocm<major.minor>-hipblaslt<version>/gemm.recipe
```

One line per shape: `bf16 M K N provider [tactic]`, where the tactic is a
serialized `hipblasLtMatmulAlgo_t`. hipBLASLt's header states that a recorded
solution cannot be used across library versions, so the version is in the
directory name — an upgraded host misses and re-tunes rather than reading a
file that no longer means what it says. The file also carries a
`# measured-on <arch> rocm<..> hipblaslt<..>` line, and a mismatch is refused
whole.

The path resolves against the working directory first, then against the
checkout root — Cargo runs tests with the crate directory as the working
directory, so only the second root finds it from there. The measured recipe is
committed at the checkout root: a fresh checkout runs the tuned choices with
no flags and no prior tuning run, and a re-tune run from the root arrives as a
diff to review instead of a silent cache. Autotune always writes the
working-directory path; a deployed directory without the checkout keeps its
own copy there. The committed file carries 33 keys (30 distinct shapes, the
rest fused-epilogue variants of the same shape); any shape it does not list
stays on hipBLAS.

| Situation | Behaviour |
| --- | --- |
| No recipe at the path | hipBLAS everywhere, as before |
| Recipe present | Its choices are used; shapes it does not list stay on hipBLAS |
| Recipe present, header mismatched | Refused with a message; hipBLAS everywhere |
| `APXINF_HIP_GEMM_AUTOTUNE=1` | Shapes the recipe misses are measured on first use and written back |

A recipe is honoured without a further flag because its path already states
which device and libraries it was measured on, the header is checked against
them, and every tactic is trial-launched before it is trusted. Tuning once
makes later loads faster with nothing to remember.

Autotune measures **cache-cold**, streaming a ring of weight copies past the
32 MB MALL. Timing one weight matrix back to back leaves it cache-resident,
which is not the state a real inference sees — the DiT alone streams 576 MB of
weights per flow step. The difference changes the answer: 3 of 12 shapes pick a
different provider when measured warm.

Tuning GR00T's 26 shapes — 31 recipe keys once the fused-epilogue variants of
the same shape count separately — costs about 5 s of load time, once.

Overrides, for A/B measurement rather than deployment:

| Variable | Effect |
| --- | --- |
| `APXINF_HIP_GEMM_PROVIDER` | unset: recipe (or autotune) decides; `hipblas`: hipBLAS everywhere, the forced A/B baseline — the recipe is loaded but never dispatched; `lt`: hipBLASLt everywhere; `auto`: recipe per shape |
| `APXINF_HIP_GEMM_TACTICS` | Read and write this recipe instead of the default path |
| `APXINF_HIP_GEMM_AUTOTUNE` | `1` to measure on a recipe miss |

Autotune writes the recipe through a `<name>.recipe.<pid>.tmp` file and an
atomic rename; an interrupted tune can leave the temporary behind, which is
why `*.recipe.*.tmp` is Git-ignored.

On the CUDA side generated `.recipe` files stay ignored by Git, except for
the explicitly listed measured defaults above. Ordinary autotune caches
remain local to one device/library/build compatibility domain. The AMD
recipe ships as a measured runtime default: the versioned
directory name, the `# measured-on` header check, and the per-tactic trial
launch before a solution is trusted together keep a mismatched host safe — it
refuses the file whole and stays on hipBLAS — so the measured default can ship
with the code.
