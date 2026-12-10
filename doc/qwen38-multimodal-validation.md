# Qwen27B ordered-image validation — 2026-12-10

This validates the native `qwen38` family with the existing
`Qwen3.8-27B-NVFP4` checkpoint on Thor-1, SM110. The checkpoint's visual
weights and inputs are BF16; language weights remain NVFP4/FP8 and KV remains
BF16. Greedy generation is used for latency comparisons. No MTP, reduced image
budget, changed resize resolution or relaxed numerical thresholds are used.

The changes start from upstream `3146b51bf6902621682fa84522b1ecca5726274c`.
The benchmark binary SHA256 is
`6d14a3f14ef740500d6a547f6ba050d2ef1b07dba46fc8d4a82f738805104ca8`.
CPU and CUDA preprocessing are selected in that same binary by
`--model-variant cpu_preprocess` and `--model-variant auto` respectively.
Preparation/autotuning runs separately; measured processes require existing
recipes. All measured processes retain the same 83 records, aggregate SHA256
`9fd8a351cc03ca6fb405b4daf3e7590751d1940aaf809cf613d316fa3047dd1b`.

The final CUDA implementation commit is `70798e54`. Its rebuilt binary is
`51b597dbe19169b0ef7b413204e5ca5e4f04853cfa5fb7c8ba80255dc026a417`;
all 12 final HTTP smoke responses/usage match the measured binary, and the
maintained HTTP tool passes against it. Since the timing build, the final source
adds invalidation when a cached resize plan belongs to a different device;
that condition is false in this single-device benchmark. Rejection wording,
tests, comments and formatting also changed. The rebuilt binary is identified separately, rather
than represented as the identical measured artifact.

## Functionality and preservation checks

- Real visual weights: ordered two-image outputs equal concatenated original
  single-image outputs elementwise, including prepared replay with changed input
  addresses, image reversal, and small merge-aligned grids. Tested packed patch
  counts are 640 and 12; projection width remains 5120.
- CPU/CUDA preprocessing: expanded token IDs, grids and BF16 patch values are
  elementwise equal. Cases cover non-square images, up/downscaling, retained
  outputs after profile replacement, bad RGB extents, prompt overflow and
  unsupported normalization/dtype rejection.
- Real HTTP service: one, two, four and sixteen images; color order and reversed
  order; ordinary/SSE equivalence; seeded sampling repeatability; seventeen-image
  and malformed-image rejection, followed by successful recovery.
- CPU/CUDA HTTP response text and token usage agree in the paired cases.

These preservation checks compare with the existing native execution. They do
not establish parity with a separate framework.

## HTTP latency

Two warmups and ten measured requests per configuration; medians below include
HTTP, warmed RGB decoding/cache handling, image preparation, visual execution,
language prefill and generation. Checkpoint load and online tuning are excluded.
MAXN clocks are fixed during A/B: GPU 1575 MHz, CPU 2601 MHz, EMC 4266 MHz.
The prior board configuration is restored afterwards.

| Input | CPU preprocessing | CUDA preprocessing | Interpretation |
|---|---:|---:|---|
| Two 256×256 images | 353.26 ms | 352.79 ms | No material end-to-end change |
| Four 256×256 images | 695.03 ms | 695.44 ms | No material end-to-end change |
| 1280×720 + 720×1280 images | 918.01 ms | 877.92 ms | Latency reduced 4.37%, 1.046× speedup |

The two-color prompts produce four completion tokens; the four-color prompt
produces eight. A subsequent CPU check agrees within 0.41% on these cases.
The single-image baseline drifts by 15.3%, so its apparent improvement is not
accepted. Earlier dynamic-clock runs also are not used as accepted speedups.
These are short synthetic requests, not long-dialogue or TensorRT comparisons.

## Preprocessing latency

The measured boundary is decoded RGB to GPU-ready BF16 patches, including host
uploads and synchronization in both arms. Two images are processed per request;
the second has transposed dimensions. Two warmups, ten measured samples, same
fixed clocks. Plan reuse is allowed in both the resident model and this test.

| Source dimensions | CPU → GPU-ready | CUDA → GPU-ready |
|---|---:|---:|
| 256×256 | 1.762 ms | 0.171 ms |
| 1024×768 | 24.828 ms | 0.402 ms |
| 1920×1080 | 102.623 ms | 0.978 ms |

These stage timings are not model speedups. Visual encoding and language
execution remain the larger end-to-end costs for the tested requests.

Separate paired Nsight Systems traces confirm that CUDA adds the existing
uint8 bicubic and rectangular BF16 patch kernels. For each large two-image
request, the input host-to-device transfer changes from 21,626,880 bytes of
CPU-prepared patches to two 2,764,800-byte RGB uploads (plus a 512-byte LUT).
The stable device-to-device patch staging remains in both paths. These traces
explain which work moved; summed kernel durations are not treated as a
critical-path fraction or used as the HTTP timing result.

## Decoded RGB cache

The serving router retains at most 32 entries / 64 MiB, keyed by original
encoded content SHA256. Hits still recheck each request's limits and return
owned RGB buffers. No model tensors, resize policy, KV state or credentials are
cached. PNG/JPEG limits and aggregate pixel accounting include repeated images.

An isolated CPU comparison of two identical PNGs, two warmups and ten measured
requests, gives the following median decoding/cache stage times. This is a
resident warm-cache comparison at the board's restored frequency policy,
not an end-to-end model speedup.

| Image side | Uncached decode | Cached RGB lookup/copy |
|---|---:|---:|
| 256 | 1.338 ms | 0.027 ms |
| 1024 | 14.320 ms | 0.639 ms |
| 2048 | 58.124 ms | 3.043 ms |

## Public quality benchmark

Dataset: [BLINK](https://huggingface.co/datasets/BLINK-Benchmark/BLINK), revision
`a3666eb249237ba3d5eca8db21176cc47967e040`, complete
`Multi-view_Reasoning` validation subtask: 133 questions, 266 original JPEGs.
Original prompts/choices are retained, with an instruction to return A or B.
Greedy generation, thinking disabled, maximum 64 completion tokens.

| Path | Correct | Accuracy |
|---|---:|---:|
| Native multi-image + CPU preprocessing | 57/133 | 42.86% |
| Native multi-image + CUDA preprocessing | 57/133 | 42.86% |

All 133 per-question predictions match. This is a low score and cannot establish
acceptable task quality. It is one complete subtask, not the overall BLINK score
or a comparison against published full-precision Qwen scores. No TensorRT or
other engine is measured here.

## Unresolved independent-reference discrepancy

The same packed synthetic input and checkpoint visual weights were also compared
against Transformers 5.3.0 `Qwen3_5VisionModel`, PyTorch 2.10.0. The diagnostic
criteria were fixed at finite outputs, cosine ≥ 0.999 and relative L2 ≤ 0.02.
This diagnostic **does not pass**:

| Packed patches | FP32 reference relative L2 | BF16 CUDA reference relative L2 |
|---|---:|---:|
| 12 | 0.01576 | 0.02294 |
| 640 | 0.02642 | 0.04480 |

The BF16 640-patch cosine is approximately 0.998999 and also misses the
criterion. Running each image independently in the reference gives the same
discrepancy. The new multi-image traversal remains bit-exact with the original
native single-image traversal, and CUDA input patches remain bit-exact with
CPU. Thus this evidence separates native-regression preservation from the
existing native/reference disagreement; its root cause is not established.
No threshold was relaxed. Framework parity and production task quality remain
unqualified.

### Reference triangulation and correction attempts

The 2%/0.999 criteria above are investigation thresholds, not Qwen's official
quality standard. Transformers is a reference implementation whose version,
dtype and attention path must be recorded. FP32 arithmetic with the same stored
BF16 weight values is a useful roundoff reference; casting the weights to FP32
does not recover any lost checkpoint precision. End-to-end task labels remain
necessary to assess practical quality.

Using identical weights and the 640-patch input, additional comparisons give:

| Actual output | Reference output | Relative L2 |
|---|---|---:|
| Transformers BF16 eager | Transformers FP32 CPU | 4.162% |
| Transformers BF16 SDPA | Transformers FP32 CPU | 3.937% |
| Transformers BF16 eager | Transformers BF16 SDPA | 5.124% |
| Native original path | Transformers FP32 CPU | 2.642% |
| Native original path | Transformers BF16 eager | 4.480% |
| Native original path | Transformers BF16 SDPA | 4.169% |

Relative L2 is directional: the reference is the denominator. PyTorch documents
that [SDPA kernels can produce different floating-point outputs](https://docs.pytorch.org/docs/2.10/generated/torch.nn.functional.scaled_dot_product_attention.html).
The reference/reference variation here exceeds the original native/eager gap;
that gap alone is not proof of an implementation bug. The original diagnostic
still fails and is not relabeled as a quality pass.

Layer probes identify different BF16 rounding boundaries in patch Conv3d bias,
learned-position interpolation, and fused linear/GELU. A candidate that stages
patch bias and linear/GELU rounding improves those local comparisons, but worsens
the complete tower's FP32-relative L2 from 2.642% to 4.000%. Substituting reference
position embeddings alone also fails to resolve the complete discrepancy.
These numerical candidates are rejected; the production arithmetic is retained.
The PR includes diagnostic probes and a reusable three-reference checker,
not a claim that a visual numerical bug has been fixed.

The checker also ran on eight original BLINK image pairs, in addition to the two
synthetic cases. Native packed/independent outputs, prepared replay and image
reversal are elementwise identical on all ten cases. On the eight real pairs,
native/FP32 relative L2 ranges from 1.753% to 2.848% (2/8 meet the original
diagnostic criteria); native/BF16 eager ranges from 2.532% to 5.537%, and
native/BF16 SDPA from 2.138% to 5.670%. These results do not establish framework
parity or production task quality.

This PR does not implement visual-feature/KV reuse, add MTP to the Qwen27B
runtime, or fix the Final branch's image/MTP row-verification decode issue.

## Reproduction

Start the server using the [model instructions](qwen38-nvfp4.md#ordered-image-and-text-requests).
Prepare the union of request shapes with `--autotune` in a separate process;
restart without it and set `APXINF_REQUIRE_RECIPES=1` for measurements.
Keep checkpoint, image bytes, recipe set, generation settings and clocks fixed.

```bash
python3 scripts/benchmark_vlm_http.py --model qwen27b \
    --images first.png second.png --warmups 2 --repeats 10 \
    --max-tokens 24 --recipes <absolute-recipe-directory> \
    --output <run-directory>/http.json

python3 scripts/prepare_blink_multiview.py --output <dataset-directory>
python3 scripts/benchmark_vlm_http.py --model qwen27b \
    --dataset-manifest <dataset-directory>/manifest.json --max-tokens 64 \
    --recipes <absolute-recipe-directory> --output <run-directory>/blink.json

APXINF_PREPROCESS_REPEATS=10 cargo test --release -p apxinf-model \
    --features cuda --test vision_preprocessing -- --ignored --nocapture

APXINF_QWEN38_MODEL=<checkpoint-directory> cargo test --release \
    -p apxinf-model --features cuda --lib \
    packed_images_equal_independent_prepared_visual_encoding -- --ignored --nocapture

# Export inputs/features by setting APXINF_VISION_EVIDENCE_DIR on the test above.
# Optional APXINF_VISION_REFERENCE_IMAGES points to a JSON array of local image
# filenames, grouped in pairs. No checkpoint or images are downloaded by the test.
python3 scripts/check_qwen38_vision_reference.py \
    --checkpoint <checkpoint-directory> --evidence <exported-evidence-directory> \
    --output <run-directory>/vision-reference.json
```

The HTTP tool can also target another OpenAI-compatible engine with the same
inputs; its reports include image hashes and raw answers. GPU/build commands
on shared Thor boards must run under the board's canonical lease. The local
task evidence retains raw responses, samples, recipe identities and failure
logs under `devlocal/qwen27b-multi-image/`; raw tensors/traces expire after
2027-01-09. Accepted summaries and reproduction inputs are retained.
