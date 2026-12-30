# Qwen3.5/3.6-35B-A3B visual component

The scalar NVFP4 decoder loads the vision tower on the first image request.
The standalone constructor and the default and `fp8_dynamic` scalar variants
use BF16. When patch convolution is available they select Conv3D, the default
GEMM policy, warp normalization and prepared BF16 attention together. Other
devices retain the ordered BF16 path.

On supported Thor devices, `--model-variant fp16` converts the checkpoint's
BF16 visual weights once when the encoder loads. The 35B CLI and HTTP
processor pass FP32 patches to the FP16 upload without intermediate BF16
rounding. Each canonical patch is already a
flattened non-overlapping Conv3D window, so the FP16 tower projects it with
a linear layer using the flattened filter and bias. It uses FP16 activations,
per-image non-causal attention, FP16 merger output, feature cache and embedding
injection. Different images never attend to each other. Floating-point
rounding can change greedy output relative to BF16.

FP16 blocks round each projection before adding its bias. QKV splitting,
GELU and residual staging consume the bias directly. On SM110 the FP16
FA2 path for 16 heads of width 72 uses an 80-column internal tile for
1024–2500 patches per image. The physical stride remains 72 and the
reduction still uses 64 keys per step. Regenerate tuning recipes after
updating, since these blocks now request plain GEMMs.

Scalar generation disables image feature reuse by default. Set
`LoadOptions::encoder_cache_budget_bytes` to a positive budget to enable reuse
on the loaded model. Standalone callers supply their own cache limits.

`cuda_qwen35moe::Qwen35VisionEncoder` accepts a validated checkpoint `VisionConfig`,
the `model.visual.*` CPU tensor map and a shared CUDA context. It validates the
27-block,1152-wide tower and2048-wide merger, then uploads visual weights once.
This differs from Qwen27B's5120-wide features. Networks and payload validity stay
family-local. Both families use `bounded_cache::BoundedLruCache` for policy.
The public configuration validator accepts both checkpoint vision names,
`qwen3_5_moe` and `qwen3_5_moe_vision`, with the same geometry and BF16 checks.

Call `encode(pixels, grids)` with ordered canonical `[patches,1536]` BF16/F16/F32
inputs and 1..16 still-image grids. On `[A,B] -> [A,B,C]`, cached A/B features are
reused and only C reaches the encoder. Partial misses are deduplicated and the
result preserves request order. Keys combine a SHA-256 tree digest of actual
processed pixels with dtype and grid. Each instance owns its checkpoint/device
namespace. For GPU inputs, the stream checks logical pixels for NaN and infinity
and computes digests when the cache is enabled. Only the finite-value status and
any requested digests return to the host. Partial misses gather directly into
CUDA storage. CPU inputs are validated over their logical extent and only the
missing slices are uploaded on a partial hit. The tower runs through a
fixed-profile CUDA Graph.

Pass `DEFAULT_ENCODER_CACHE_LIMITS` for 64 entries / 128 MiB, or explicit
`CacheLimits`. `set_cache_limits`, `clear_cache` and `cache_info` expose current
retained bytes and lifetime hit/miss/eviction, encoded-image, prepared-profile
and graph-replay counters. Either zero limit disables caching; oversized entries
stay uncached. Entry and byte pressure independently evict LRU values. Limits
count retained features only. The graph profile and output are separate.

`encode` returns a borrowed `&Tensor`. Finish all consumers, including other
streams, before calling it again. To keep a snapshot, copy the data, for
example with `transfers::to_cpu(encoder.encode(&pixels, &grids)?)?`.
Cloning the tensor shares its GPU storage and does not preserve the values.

The encoder checks input finiteness before growing the output or retiring
a captured graph. It reserves the output before cache admission and exposes
just the current rows. Full batches write directly to this allocation. On
partial hits the graph writes missing features to its own scratch, then the
encoder assembles the requested rows into the output.
The single retained graph profile is rebuilt when its bindings change.

If allocation of an optional retained feature copy reports CUDA out-of-memory,
admission is skipped and the already computed features remain usable. Other
CUDA errors and allocation failures for required request outputs still propagate.

The caller supplies checkpoint loading and preprocessing; this component does
not add another runtime tokenizer/processor/Transformers dependency. Integration
into the future35B language loader can share its context and visual tensor map.
The ordered GEMM path uses explicit numerical policies. With fallback enabled,
a missing recipe can select a candidate within the requested numerical mode
even when online tuning is disabled. Reproducible performance comparisons
require frozen recipes, no tuning and no fallback. Preparation precedes capture. On
later same-grid misses, new pixels are staged into stable addresses before graph
replay.

On supported SM110 systems with the cuDNN Graph provider, the visual patch
projection uses the checkpoint's NCDHW layout and rounds the convolution to
BF16 before bias. Before capture, each image plan reports its required
workspace. Convolution and attention share the larger of the maximum plan
requirement and the 64 MiB attention budget on one stream. Transformer blocks
use the GPU Welford reduction, FP32 axial rotary frequencies, BF16-staged
materialized attention, and the GPU linear and GELU paths.

Axial rotation writes Q and K only. Attention reads V directly
from the packed QKV projection. The ordered path retains a separate V tensor
for segmented attention. Each image runs at its own logical shape in the
request graph, sharing the tower scratch with the other images. This keeps
feature bytes independent of whether an image is encoded alone or in a packed
miss batch. Systems without the patch provider retain the ordered GEMM path.
Its historical measurements and feature discrepancies are documented below.

## Validation and limits

On 2026-12-22, the Q/K-only implementation on Thor-1 passed the six
frozen cases and the real 3,520-patch case under the original thresholds.
All seven outputs matched the previous native run byte for byte. A separate
cache-disabled public call with zero BF16 input `[8192,1536]` and grid
`[1,64,128]` returned finite `[2048,2048]` features, identical on graph replay.
This wide case checks workspace capacity and replay only.

The maintained ignored test uses an existing real checkpoint, reading only
visual tensors. It covers cache on/off bitwise parity, only-C encoding,
CPU/CUDA input immutability, result mutation isolation, graph/eager parity,
changed-input graph replay, profile replacement, duplicate/order assembly,
entry/byte eviction, disabled/oversized budgets, output and graph reuse after
rejecting a larger non-finite input, and caller copies after eviction.

```bash
cargo test --release -p apxinf-model --features cuda --lib cuda_qwen36_scalar::vision::
APXINF_QWEN35_MODEL=/existing/Qwen3.6-35B-A3B-NVFP4 \
APXINF_VISION_TEST_RECIPES=/absolute/vision-recipes \
  cargo test --release -p apxinf-model --features cuda --lib \
  real_visual_encoder_cache_graph_and_output_ownership -- --ignored --nocapture
```

Thor-2 SM110/CUDA13.2 runs real BF16 visual weights. Source-control comparisons
against the existing Final binary (SHA256 `f556538d818cb205c681be0d62eb40be97eb397452973c8874675becf5bddebf`)
use identical canonical pixels. Native outputs match bit for bit for12 patches
(`[[1,2,2],[1,2,4]]`,6144 elements) and640 patches
(`[[1,16,16],[1,16,24]]`,327680 elements). The referenced Final visual source
SHA256 is `ae4951ac7d92ce46a1026f75dfaa4705b7a9b6811928ae219f916c48c46ff18c`,
unchanged between its recorded revisions and Final `baf87baf`.

A historical Transformers5.14.1/PyTorch2.13 CPU BF16 comparison, preserving FP32
RoPE buffers, **fails** the frozen relativeL2<=2% / cosine>=.999 gate on the
12-patch case: relativeL2=2.8481%, cosine=.999614. Exact Final parity shows this
same discrepancy exists in the source implementation. This result and the
Final parity measurements apply to the earlier ordered GEMM path. The current
standalone GPU component is evaluated with the frozen real-image inputs below.

## Frozen component acceptance (2026-12-14)

For the repaired component, the user-approved minimum checks are:

| Check | Gate |
| --- | --- |
| Reference | Same checkpoint and canonical pixels/grids; pinned Transformers GPU BF16 eager path with FP32 RoPE |
| Representation | Exact feature shape, image order/count, no NaN or Inf |
| Per-image reference features | Cosine strictly greater than0.99 and every element satisfies `abs(actual-reference) <= 0.01 + 0.05 * abs(reference)` |
| Cache | Bitwise equality for on/off, partial hits, reordering, duplicates and eviction/recompute |
| Graph | Bitwise eager/replay equality, including changed inputs |

These are component checks adopted for this PR, not a community-wide threshold
or a whole-model accuracy standard. The12-patch CPU2% diagnostic above retains
its original result. It is not converted into a pass under the new protocol.
The frozen input set has four BLINK Multi-view_Reasoning JPEGs (IDs1-1,1-2,
10-1,100-1), a90-degree rotation of1-1 and a320x320 padded variant of100-1.
Image hashes, processed input bytes and exact reference versions were frozen
before GPU execution. Repaired source is bound by a new execution manifest;
thresholds and fixtures stay unchanged.

The retained `a3b66c5b` outputs fail the frozen elementwise GPU gate in all
six cases, although cosine exceeds0.99 throughout:

| Frozen case | Elements outside tolerance | Maximum absolute error |
| --- | ---: | ---: |
| image-0 | 12,636 / 614,400 | 0.625 |
| image-1 | 18,847 / 614,400 | 1.421875 |
| image-2 | 9,960 / 614,400 | 0.2734375 |
| image-3 | 14,098 / 614,400 | 0.5234375 |
| image-4 | 6,955 / 614,400 | 0.4140625 |
| image-5 | 3,697 / 204,800 | 0.1640625 |

These results were independently recomputed from the retained raw outputs on
2026-12-16. The pinned GPU reference reproduces image-0 bit for bit in its
original environment (PyTorch2.14.0+cu132 / Transformers5.25.1). This is an
encoder-feature failure, independent of whether the language model is integrated.
Native parity, cache/Graph parity and component timing do not waive this gate.
The follow-up keeps the weights, six canonical inputs and tolerances fixed.
The2026-12-16 follow-up to `f97591a8` reruns all six images on Thor-1
(SM110/CUDA13.0.48). All six outputs are bitwise equal to the retained outputs,
so the table above also describes the follow-up result. Visual weight bytes
are verified against SHA256
`db60a3abc2c3db4caefc5d1c101635cce96cb10b861cb52f18d1cea59e3acacc`;
the frozen protocol SHA256 is
`81cc832ced0218db5670f078edf08e3944ce9f72e1c64e157c766164e25b98ef`.

Stage comparison on image-0 finds learned position embeddings bitwise equal.
The first mismatch is the patch projection: 293,787 of1,382,400 BF16 elements
differ, with maximum absolute error0.03125. A private diagnostic that rounds
the convolution projection to BF16 before adding bias reduces that stage to
244 differing elements, but the final encoder still has9,776 elements outside
the frozen tolerance. Aligning the patch projection and the subsequent GPU
rounding and reductions together resolves the frozen six-image mismatch.

On 2026-12-17 the maintained CUDA component passed all six frozen images on
Thor-1 (SM110/CUDA 13.0.48/cuDNN 9.12), with the same visual weights, canonical
pixels, reference outputs and tolerances. Runs with tuning disabled and enabled
produced identical features. Five images were bitwise equal to the reference.
The rotated image (image-4) had a maximum absolute error of 0.00048828125 and
cosine greater than 0.999999999. No elements exceeded the tolerance. All six
passed the shape, finite-value and eager/Graph checks. The cache controls
passed partial hits, reordering, duplicates and eviction/recompute. The
maintained real-weight ownership and Graph regression also passed.

A separate 3,520-patch synthetic input passed eager/Graph and cache controls
but exceeded the same elementwise tolerance on 2,059 of 1,802,240 elements
(maximum absolute error 0.1328125, cosine 0.99917552). LayerNorm substitution
reproduced the discrepancy in the pinned reference. The six-image result
qualifies the tested GPU configuration and the frozen inputs. The 3,520-patch
diagnostic, full-model quality and combined-head performance remain open.

The device-side cache follow-up at `81b5df11` reproduced all six results on
Thor-1 and passed an independent 3,520-patch real-image check bit for bit
(1,802,240 BF16 feature elements, zero outside tolerance). This example uses
the BLINK Multi-view_Reasoning image 1-1, fitted with RGB 127 padding to
1280×704 and processed without further resizing. The canonical grid is
`[1,44,80]`. The frozen processor and Transformers GPU reference used the
same visual weights and original tolerances. The canonical BF16 pixel SHA256 is
`81dbfd9b2dda3d195de12354bce067d76e97513697e6e0cc1800b80ae853541c`.
The seven cases passed eager/Graph equality. The real-weight cache regression
also passed CPU-to-CUDA key reuse, CUDA partial misses, input immutability
and nonfinite input rejection with either cache setting.

The27B HTTP measurement is documented independently in
[qwen38-encoder-cache.md](qwen38-encoder-cache.md); it showed2.96% on its recorded
source. Final's43.5% timing cannot be reused as a27B or35B result.

The [ordered BF16 projection tiling report](qwen35-vision-pairwise.md) records
source-bound component performance and reproduction commands; its numerical
reference notes describe the earlier baseline.
