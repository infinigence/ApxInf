# CUDA L3 Operator Catalog

This document lists the model-independent L3 semantics currently exposed by `apxinf-cuda-new`. Model code must match the complete mathematical semantic and tensor contract, not only the operator name. If no interface matches completely, record an operator gap and follow [`doc/adding-new-kernels.md`](../../doc/adding-new-kernels.md).

This document describes only public contracts and does not promise a specific provider, candidate, or autotune winner. The tunable operators listed here support eager execution and `prepare_with_session` → capture → replay. Fixed model-building kernels are not required to own a session or a graph; the surrounding model/phase captures their direct stream enqueues.

## Shared Constraints

- Input, output, bias, and scale tensors must reside on the CUDA device of the current `CudaContext`.
- Tensors use contiguous row-major layout; output storage must not overlap read-only inputs.
- Shapes must be nonempty, and dimensions passed to the native layer must not exceed `i32::MAX`.
- Policy fields such as workspace, graph-safe, and deterministic affect only candidate eligibility and the recipe; they do not change the L3 mathematical semantic.
- `l3-operator` comments are machine-readable markers. A unit test compares them with the Rust semantic metadata registered by each operator family to ensure that every public semantic appears exactly once; a new family must be added to that set.

## Representation Conversion

`ops::quantization(ctx, QuantizationArgs)` also owns shape-preserving representation conversions used between L3 operators. `CastF16ToBf16` converts F16 to BF16 and `CastBf16ToF32` converts BF16 to F32; both require identical nonempty input/output shapes and distinct device buffers. The latter is the standard boundary for a BF16 backbone feeding an FP32 readout GEMM.

`RotateRowwiseI8` is the activation half of ConvRot W8A8. For BF16 `[rows, cols]` with `cols % 256 == 0` it multiplies every 256-column group by the normalized regular Hadamard matrix `H = (H4 ⊗ H4 ⊗ H4 ⊗ H4) / 16`, `H4 = [[1,1,1,-1],[1,1,-1,1],[1,-1,1,1],[-1,1,1,1]]` (symmetric, `H·H = I`), in FP32 without an intermediate BF16 rounding. It then quantizes each row exactly like `RowwiseI8` (`scale = max(amax/127, 1e-12)`, divide in FP32, round half away from zero, clamp to `[-128, 127]`) and returns INT8 `[rows, cols]` plus F32 `[rows]` scales. The weight must have been rotated offline as `W·H` per 256-column group. Comfy-kitchen divides in BF16 instead, so INT8 codes differ from it in about 6% of activations; the FP32 division is the more accurate of the two against the unquantized product.

## Shared GEMM Contract

GEMM uses `A=[M,K]` and a weight whose physical interpretation is carried by
`GemmWeightLayout`: `Kn` stores `B=[K,N]`, `OutputMajor` stores the same logical
weight as `[N,K]`, and `GateUpPairs` stores the paired gate/up encoding accepted
only by `gemm_swiglu`. `alpha` applies to the projection, and the final result is
divided by a finite positive `output_scale`. `projection(A,B)` interprets inputs
according to the following quantization contract:

- `None`: A/B have the same dtype, which is neither E4M3 nor INT8.
- `Fp8UnitScale`: A/B are both E4M3 tensors with the expected scaling already applied.
- `Fp8`: A/B are both E4M3; FP32 `row_scales=[M]` and `channel_scales=[N]` dequantize rows of A and columns of B, respectively.
- `W8A8`: A/B are both INT8 and use FP32 row/channel scales with the same shapes; output is BF16, `K <= 131071`, and the mode applies only to `gemm` and `gemm_bias`.

`RepackedWeight::upload_row_channel(ctx, host_weight)` accepts canonical CPU INT8
`[K,N]` storage and returns the device tensor together with its shared layout
state. It uploads fixed NK bytes when the compiled device backend supports the
row/channel W8A8 contract, otherwise canonical bytes. This choice is independent
of M and occurs before prepare; only one device representation is allocated.
Attach the returned state to every consumer, including vendor fallback paths.
`RepackedWeight::upload_row_channel_output_major(ctx, bytes, n, k)` does the same for a checkpoint
weight stored `[N,K]`: the bytes are uploaded unchanged when the device has an output-major candidate
for this K/N, otherwise transposed to canonical first. `OutputMajorSlot` is the reusable form for
streaming one weight after another through a fixed address from a `PinnedRegion` (see
`doc/cuda-new-api.md` §2.3a); a prepared execution binds that address and reads the current contents,
so a fill must be ordered before its readers and not overwritten until they complete.
The tensor retains its logical `[K,N]` shape and must not be read as canonical
storage after upload. Channel scales retain their original output-channel order.
- `BlockScaledWeight`: BF16 A `[M,K]`, output-major E2M1 B `[N,K/2]`, row-major E4M3 block scales `[N,K/16]`, device F32 global scale `[1]`, BF16 output. No activation quantization. The global scale multiplies the complete FP32 dot, followed by `alpha` and division by `output_scale`, then one BF16 rounding. The current zero-workspace SIMT candidate supports SM101/SM110, positive M, N multiples of 128 and K multiples of 64. All pointers and scale storage are retained by the ordinary GEMM Execution/session/Graph lifecycle.
- `Nvfp4`: A/B are both packed FP4 (`DType::E2M1Pair`, two E2M1 values per byte, low nibble first) with one unsigned-E4M3 scale per `block_size` elements along K. Output is BF16, `K` is a multiple of `block_size`, and the mode applies only to `gemm`.

`Nvfp4` uses operand storage different from the canonical `A=[M,K]`, `B=[K,N]`: both operands are K-packed, so `A` is stored `[M, K/2]` and `B` is stored `[N, K/2]`. That is the orientation a ModelOpt checkpoint already uses and the one the block-scaled kernel consumes, so requiring the usual layout would force a transpose that buys nothing. Any per-tensor scale a checkpoint carries alongside the block scales (ModelOpt's `weight_scale_2` and `input_scale`) multiplies the whole projection and therefore belongs in `alpha`, which also keeps it out of the tuning key.

`GemmArgs::weight_only_block_quantized(a, weight, block_scales, global_scale, out)`
constructs the `BlockScaledWeight` description; the public execution call remains
`ops::gemm(ctx, args)`. It accepts checkpoint-order weights and scales, without
caller-side tile packing. The provider selects private row tiles and decodes
weight blocks as they are read. A recipe miss with fallback allowed uses this
format-specific baseline, without persisting it as a tuned winner.

For `Nvfp4` (both operands quantized), block-scale tensors must be in the layout the candidate reads, which is **not** a plain `[rows, K/block_size]` array. Build them once with `ops::pack_block_scales` into a buffer sized by `ops::block_scale_buffer_bytes`; the layout depends only on `block_size`, so the result stays valid when the autotuner selects a different configuration.

Quantization occurs before the API call; the current L3 contract does not include dynamic quantization. At least one registered candidate must still support the concrete spec.

<!-- l3-operator:gemm -->
### `gemm`

| Item | Contract |
| --- | --- |
| Rust API | `ops::gemm(ctx, GemmArgs)` |
| Inputs | `A=[M,K]`, logical `B=[K,N]`; `GemmWeightLayout` records canonical `[K,N]`, checkpoint `[N,K]`, or the semantic-specific gate/up-pair encoding; supports `None`, `Fp8UnitScale`, `Fp8`, `W8A8`, `BlockScaledWeight`, and `Nvfp4` (whose operands are stored `A=[M,K/2]`, `B=[N,K/2]`) |
| Output | `Y=[M,N]` |
| Mathematical semantic | `Y = alpha * projection(A,B) / output_scale` |
| Constraints | W8A8 and NVFP4 output must be BF16; `WeightVersion` may declare immutable weights and allow prepare to cache an internal prepacked copy; `RepackedWeight` commits a model-owned layout in place and reuses it across executions; packing temporaries belong to preparation, never Execution |
| Numerical policy | `GemmNumerics::Default`, or `LegacyCublas` for the established unit-scale canonical BF16 reduction path; the model still calls `gemm` |
| Reference test | `gemm_all_candidates_match_torch`, `nvfp4_all_candidates_match_reference` |

Plain BF16/FP32 GEMM also enumerates CUDA 13 cuBLASLt configurations
72–79: algorithm 66, 128x224 tile, 64xAUTO stages, 2x1x1 cluster, custom
options 0–7. Preparation checks library capability, actual descriptor legality,
alignment, and workspace before allocating provider resources. Configurations
0–71 retain their existing meaning; selection uses the ordinary fingerprint
and autotuner, with no model-specific dispatch.

The cuBLAS (`cublas+custom-epilogue`) provider, which is also the fallback when no
recipe exists, shares one `cublasHandle_t` and its 4 MiB workspace among serving
executions prepared for the same device, stream, host thread and math mode. The
math mode (legacy default or pedantic) is set once at handle creation. Each launch
sets the stream before rebinding the shared workspace; captured graphs retain the
executions and replay on that stream. The handle and scratch live until the last
user releases them. Admission still charges 4 MiB per execution; this is not the
physical allocation per execution. The cuBLAS library workspace is not rebound
into the session scratch pool; projection, unpack and dequantization buffers
still use that pool when available. Tuning and validation trials use a private
handle and workspace. These rules do not guarantee an identical cold-tuned winner
across builds (see the [PI0.5 comparison](../../doc/molmoact2.md)).
Previously every execution created its own handle; on
Jetson Thor a handle costs tens of megabytes of device memory, so a whole-model
preparation with thousands of executions (MolmoAct2: 1,461 GEMM executions per plan traversal,
created again by the sizing probe and by the real preparation, 2,961 in total including model
construction) consumed tens of gigabytes. The cuBLASLt handle and the attention cuBLAS candidate
(`wide_bf16`) are still per execution.

<!-- l3-operator:gemm_bias -->
### `gemm_bias`

| Item | Contract |
| --- | --- |
| Rust API | `ops::gemm_bias(ctx, GemmBiasArgs { gemm, bias })` |
| Inputs | `A=[M,K]`, logical `B=[K,N]`, `bias=[N]`; plain BF16 checkpoint weights may use physical `[N,K]`; supports the applicable shared GEMM quantization contracts |
| Output | `Y=[M,N]` |
| Mathematical semantic | `Y = (alpha * projection(A,B) + bias) / output_scale`, with bias broadcast across M |
| Constraints | bias dtype matches the projection dtype; W8A8 output must be BF16 |
| Reference test | `gemm_bias_all_candidates_match_torch`, `gemm_bias_accepts_output_major_checkpoint_weights_and_replays` |

<!-- l3-operator:gemm_bias_residual -->
### `gemm_bias_residual`

| Item | Contract |
| --- | --- |
| Rust API | `ops::gemm_bias_residual(ctx, GemmBiasResidualArgs { gemm, bias, residual })` |
| Inputs | `A=[M,K]`, `B=[K,N]`, optional `bias=[N]`, `residual=[M,N]`; supports `Fp8UnitScale` only |
| Output | `Y=[M,N]` |
| Mathematical semantic | `Y = alpha * projection(A,B) + bias + residual`, with bias broadcast across M |
| Constraints | Requires unit-scale FP8 inputs and F16 output; bias and residual dtypes match the projection dtype; the residual must not alias the output |
| Reference test | `zero_weight_language_layer_is_residual_identity` (model-level; candidate parity is covered by the tuner's capture-replay output validation) |

<!-- l3-operator:gemm_bias_gelu -->
### `gemm_bias_gelu`

| Item | Contract |
| --- | --- |
| Rust API | `ops::gemm_bias_gelu(ctx, GemmBiasGeluArgs { gemm, bias })` |
| Inputs | `A=[M,K]`, `B=[K,N]`, `bias=[N]`; supports `None`, `Fp8UnitScale`, and `Fp8` |
| Output | `Y=[M,N]` |
| Mathematical semantic | `Y = GELU_tanh(alpha * projection(A,B) + bias) / output_scale` |
| Constraints | bias dtype matches the projection dtype; GELU uses the Torch reference's tanh approximation; W8A8 is unsupported |
| Reference test | `gemm_bias_gelu_all_candidates_match_torch` |

<!-- l3-operator:gemm_geglu -->
### `gemm_geglu`

| Item | Contract |
| --- | --- |
| Rust API | `ops::gemm_geglu(ctx, GemmGegluArgs { gemm })` |
| Inputs | `A=[M,K]`, `B=[K,2N]`; the first N columns of B are `B_gate`, and the last N columns are `B_up`; supports `None` and `Fp8UnitScale` |
| Output | `Y=[M,N]` |
| Mathematical semantic | `Y = GELU_tanh(alpha*(A@B_gate)) * (alpha*(A@B_up)) / output_scale` |
| Constraints | The second dimension of B is even; FP8 with row/channel scales and W8A8 are unsupported; candidate-specific packing may occur only internally |
| FP8 candidates | Vendor decomposition (FP16 projection for E4M3 output); dual-GeGLU at M522/M533; SM100-family split-GeGLU at M778, 2N32768, K2048; eligible decomposed candidates remain available to autotune |
| Reference tests | `gemm_geglu_all_candidates_match_torch`, `gemm_geglu_three_view_all_candidates_match_torch` (unit/non-unit scales, eager/graph) |

<!-- l3-operator:gemm_swiglu -->
### `gemm_swiglu`

| Item | Contract |
| --- | --- |
| Rust API | `ops::gemm_swiglu(ctx, GemmSwiGluArgs { gemm })` |
| Inputs | BF16 `A=[M,K]`, `B=[K,2N]`; `GemmWeightLayout::GateUpPairs { pair_width }` describes the paired gate/up column encoding |
| Output | BF16 `Y=[M,N]` |
| Mathematical semantic | rounded `SiLU(A@B_gate) * (A@B_up)` for each 256-column pair |
| Constraints | `2N` is divisible by 512; scales are unit; provider padding is private and never changes the output shape |
| Candidates | cuBLAS fallback; cuBLASLt; SM110 CUTLASS `cutlass-bf16-swiglu-sm110` (`GateUpInterleaved256`) for Qwen-Drive `M=3387`, logical `N=9216`, `K=2560`, and for MiniCPM5-2B tile-aligned `M` (multiple of 256), logical `N=6144`, `K=2048`. MiniCPM5 rasters M tiles along M at every prefill length. SM87 has no CUTLASS SwiGLU candidate; cublasLt may accept short interleaved `M`, otherwise the MiniCPM5 caller sticky-falls back to packed `gate_up` + `silu_mul`. |

## Shared Convolution Contract

Both convolution semantics take a channel-last input and return a channel-last
output, accumulate the projection in FP32, and write the result in the tensor
dtype. The build serves them through cuDNN when it is compiled in and the shape
is supported, otherwise through the direct temporal kernel; the choice is
private, is made per prepared execution, and never changes the result.

<!-- l3-operator:conv1d -->
### `conv1d`

| Item | Contract |
| --- | --- |
| Rust API | `ops::conv1d(ctx, Conv1dArgs)` |
| Inputs | `input=[B,Lin,Cin]`, `weight=[Cout,Cin/groups,K]`, optional `bias=[Cout]`; input, weight, bias, and output share F32, F16, or BF16 |
| Output | caller-owned `out=[B,Lout,Cout]` with `Lout=(Lin+2*padding-dilation*(K-1)-1)/stride+1`; any other length is rejected |
| Mathematical semantic | temporal cross-correlation, with `groups` splitting the channels into independent groups |
| Constraints | `stride`, `dilation`, and `groups` are nonzero; `Cin` and `Cout` are divisible by `groups`; `output_padding` is zero |
| Numerical policy | `Conv1dAccumulation::Default` lets the provider choose its FP32 accumulation order; `OrderedF32` keeps the direct kernel's sequential order for a result that feeds a discrete decision |
| Deferred bias | `with_direct_channel_last` binds the caller's channel-last buffers in place, takes no bias, and skips both layout transforms; the caller must then add it with this path's rounding, `round_dtype(x+bias)`. It needs a build with the cuDNN provider and a geometry that provider serves (an output channel count above one), and it rejects ordered accumulation; a shape the provider serves with a single deterministic engine keeps its NCHW path and reports `.channel_last_fallback` in the prepared summary |
| Reference test | `conv1d_matches_reference` |

<!-- l3-operator:conv-transpose1d -->
### `conv-transpose1d`

| Item | Contract |
| --- | --- |
| Rust API | `ops::conv1d(ctx, Conv1dArgs)` with `Conv1dSemantic::ConvTranspose1d` |
| Inputs | `input=[B,Lin,Cin]`, `weight=[Cin,Cout/groups,K]`, optional `bias=[Cout]`; same dtype rule as `conv1d` |
| Output | caller-owned `out=[B,Lout,Cout]` with `Lout=(Lin-1)*stride-2*padding+dilation*(K-1)+output_padding+1` |
| Mathematical semantic | adjoint of `conv1d`: each input position scatters its weight along the dilated, strided time axis |
| Constraints | `dilation` is 1 and `0<=output_padding<stride`; every other constraint is that of `conv1d` |
| Numerical policy | the same `Conv1dAccumulation` choice, except that `direct_channel_last` has no ordered-accumulation path and is rejected together with `OrderedF32` |
| Reference test | `conv_transpose1d_matches_reference` |

## Fixed routed MoE baseline

These fixed stream enqueues have one implementation, no recipes, no persistent
workspace, and are captured by the caller's phase. Imported from ApxInf Final
`96c62086b4c12fa5ba6a477dbc7d9afab59e1fcf`, with stricter alias/range checks
and padding-ID bounds protection. They do not select a model or hardware provider.

<!-- l3-operator:RoutedMoeRoute -->
### `routed_moe_route`

Softmax plus deterministic descending top-k (ties choose the lower expert ID),
optional selected-probability renormalization, then expert-major dispatch sorted
by `(expert, token, slot)`. Inputs are finite F32/F16/BF16 `[M,E]`; `1 <= E <= 256`,
`1 <= K <= min(E,8)`. IDs, inverse indices and offsets are I32, weights F32.
All caller-owned outputs must be disjoint from inputs and each other.

<!-- l3-operator:RoutedMoeRouteTopk -->
### `routed_moe_route_topk`

The same routing semantic without expert-major dispatch. Nonfinite device logits
are outside the mathematical domain but cannot select padding IDs or access
outside storage. No device-to-host validation or synchronization occurs.

<!-- l3-operator:RoutedMoeNvfp4Experts -->
### `routed_moe_quantized_experts`

W4A16 correctness baseline: BF16 `[M,H]` activations, checkpoint-native low-nibble
first E2M1 weights `[E,I,H/2]` / `[E,H,I/2]`, unsigned E4M3 row-major scales per
16 K elements, and F32 per-expert global weight scales. H and I are positive
multiples of 16. Produces BF16 expert-major `[routes,H]` and shared `[M,H]` outputs
with caller-owned BF16 intermediate buffers. Gate/up projections round to BF16,
then SwiGLU rounds to BF16 before the down projection. This is **not** the fused
W4A4 Edge path: activations are not FP4-quantized. IDs must come from the route
operation; out-of-range IDs cannot index weights/input. No AOT artifacts required.

<!-- l3-operator:RoutedMoeCombine -->
### `routed_moe_combine`

Weighted expert outputs are summed in expert-major order, then
`sigmoid(shared_gate) * shared_output` is added in FP32 and rounded once to the
F32/F16/BF16 output. Inverse IDs come from routing; invalid IDs produce nonfinite
output rather than an out-of-bounds access. Outputs cannot alias any input.

<!-- l3-operator:RoutedMoeAddShared -->
### `routed_moe_add_shared`

Add an already combined routed contribution to the sigmoid-gated shared expert
with the same numerical/storage rules. This does not route or run experts.

Validation: `tests/routed_moe_reference.rs` hand-computed CPU contracts;
`tests/routed_moe.rs` reference routing/combination, graph replay, read-only and
rejection boundaries; `tests/routed_moe_nvfp4.rs` independent E2M1/E4M3 decode
oracle at E256/top8/M1/H2048/I512, W4A16 expert/shared/combine and graph replay.
GPU tests print geometry and maximum absolute errors. All native dimensions and
route counts fit signed 32-bit indexing; buffer spans are bounds/alias checked.

### Materialized BF16 self-attention

`PreparedBf16Attention` rounds QK logits and scaled logits to BF16, reduces
softmax in F32, rounds probabilities to BF16, then projects P × V to BF16.
Query-row tiling bounds its scratch without splitting reductions. Q and K
are token-major. V may be a column range of a wider token-major matrix.
Preparation binds one stream and a caller-owned BLAS workspace. The execution
retains the workspace and reusable tiles during Graph capture.

## Shared Attention Contract

Attention computes `softmax(mask(scale * (Q @ K^T))) @ V`. Q/K/V have the same dtype, and `scale` is finite and positive with a default of `1/sqrt(head_dim)`. Dense and KV-cache support MHA, GQA, and MQA and require `query_heads % kv_heads == 0`.

<!-- l3-operator:attention -->
### `attention`

| Item | Contract |
| --- | --- |
| Rust API | `ops::attention(ctx, AttentionArgs)` |
| Inputs | `Q=[B,Tq,Hq,D]`, `K/V=[B,Tk,Hkv,D]`; Q/K/V share F16 or BF16 dtype; mask is `None` or `Causal` |
| Output | `Y=[B,Tq,Hq,D]`; ordinary output uses the input dtype, and F16 input may also be written as E4M3 |
| Mathematical semantic | dense scaled dot-product attention |
| Constraints | Causal requires `Tk>=Tq`, with queries aligned to the final positions of the key sequence; ordinary output requires `output_scale=1`; E4M3 stores `round_to_e4m3(attention/output_scale)` |
| Reference test | `attention_all_candidates_match_reference` |

The BF16 custom fallback parallelizes score generation for noncausal,
single-head, 384-dimensional inputs with at least 128 query/key tokens and
contiguous K/V rows, without dynamic decode metadata. It tiles K through shared
memory while preserving each dot-product accumulation order, then performs the
reference serial softmax reduction. It uses the existing probability workspace;
other shapes/masks keep the original path. `attention_wide_head.rs` covers a
nontrivial scale, batched tail tiles, CPU reference, and captured storage lifetime.
Kernel changes invalidate old recipes through the attention build fingerprint.

The BF16 D128 dense contract also exposes a persistent CUTLASS FMHA candidate
(provider 3, implementation 2, configuration 0). It preserves BF16 products and
FP32 softmax, uses a 200/64/48 register split, and omits unused inference LSE.
It requires the same 16-byte binding alignment and SM100-family capability as
the original candidate, with zero workspace. Kernel initialization happens in
preparation before Graph capture. Normal reference-gated tuning selects between
candidates; the original implementation remains available. The register variant
has a distinct scheduler/kernel type and translation unit to isolate its policy.
Derived persistent scheduler types retain the persistent shared-memory layout;
its mainloop and epilogue storage must not alias across scheduled tiles.

The existing CUTLASS FMHA candidate also covers BF16 noncausal dense attention
with B=1, Tq=1764, Tk in {512,1764}, Hq=Hkv=16 and D=128, under flexible
numerics and 16-byte binding alignment. Residual key masking excludes padding
from softmax when Tk is not a multiple of 128. Its existing 256x256, D72 domain
is retained. Provider selection stays inside the native registry and autotuner;
models do not select CUTLASS. The real-shape all-candidate reference test covers
non-default scale, nonuniform scores, uniform scores and graph capture/replay.

Causal BF16 prefill can read a head-major KV cache `[Hkv, capacity, D]` through
the runtime helper `apxinf_prefill_head_major_attention` (not a new L3
semantic). On `sm_87`, FA2 `fa2_bf16_causal_head_major` uses cache strides and
skips the token-major gather. On `sm_110`, `head_dim=128` and `Tq=Tk`, CUTLASS
FMHA `apxinf_attention_d128_causal_head_major_sm110` is preferred (`Tq<Tk` and
other head sizes keep FA2; `APXINF_PREFILL_FMHA_SM110=0` forces FA2). Both
paths require 16-byte bindings. `tests/prefill_head_major_fa2.rs` covers the
FA2 geometry.

<!-- l3-operator:kv_cache_attention -->
### `kv_cache_attention`

| Item | Contract |
| --- | --- |
| Rust API | `ops::kv_cache_attention(ctx, KvCacheAttentionArgs)` |
| Inputs | `Q=[B,Tq,Hq,D]`, `K_cache/V_cache=[B,key_capacity,Hkv,D]`; all share F16 or BF16 dtype; mask is `None` or `Causal`; one model-owned `KvCacheDecodeMeta` supplies `[valid_key_tokens, query_start]` from a fixed device-visible address |
| Output | `Y=[B,Tq,Hq,D]`, with the same dtype as the inputs |
| Mathematical semantic | scaled dot-product attention from the query to the first `valid_key_tokens` rows of the cache |
| Constraints | `0<valid_key_tokens<=key_capacity`; when causal, token i is at `query_start+i`, and `query_start+Tq<=valid_key_tokens` is required |
| hd32 decode fast path | Under Flexible numerics only, the custom provider dispatches a fused single-token kernel for batch=1, single-token causal decode, `head_dim=32`, capacity `<=4096` and 16-byte-aligned q/k/v bindings. The kernel's tree-ordered FP32 softmax and value reductions are not bit-identical to the sequential reference path; the accuracy contract and the re-validation instruction live in `attention.cuh`. Misaligned bindings, larger capacities, Stable numerics, non-decode shapes and other head dims keep the sequential path, and Stable numerics leaves dynamic decode with no registered candidate |
| Graph/tuning identity | For dynamic decode, `key_tokens` in the Spec equals fixed `key_capacity`; exact valid length and query position live only in `decode_meta`, so one execution and graph cover all positions within capacity |
| Reference test | `kv_cache_attention_all_candidates_match_reference`; hd32 fast-path precision, boundaries and dispatch guards are in `ops::tests::hd32_decode` |

Single-token BF16 GQA decode can also use the allocation-free runtime helper
`runtime::attention::flash_split_into`: the KV range is split across blocks and
one block serves a whole GQA group. Workspace bytes come from
`flash_split_workspace_bytes`. This is a decode-graph launcher, not an L3
candidate. `tests/flash_split_decode.rs` covers the kernel.

<!-- l3-operator:segmented_attention -->
### `segmented_attention`

| Item | Contract |
| --- | --- |
| Rust API | `ops::segmented_attention(ctx, SegmentedAttentionArgs)` |
| Inputs | Q/K/V are all `[total_tokens,H,D]` with the same dtype (F16 or BF16); device U32 offsets match the contents of `host_offsets` |
| Output | `Y=[total_tokens,H,D]`, with the same dtype as the inputs |
| Mathematical semantic | independent non-causal self-attention for each segment of a packed token sequence |
| Constraints | offsets contain at least two elements, are monotonically nondecreasing, begin at 0, and end at `total_tokens`; empty segments are allowed; causal and differing Q/KV head counts are unsupported |
| Reference test | `segmented_attention_all_candidates_match_reference` |

## Shared Speech Pipeline Contract

The speech pipeline needs relative attention plus elementwise, statistics, and
layout semantics that the language-model Pointwise ABI does not expose. Every
operator in the family below accepts F32, F16, or BF16 tensors, requires all
tensors of one call to share the dtype and CUDA device, and writes FP32
accumulation back in the tensor dtype at the rounding points its table names.
The speech models run one batch at a time, so these kernels are sized for that
geometry and are not tuned for large batches.

<!-- l3-operator:relative-attention -->
### `relative_attention`

| Item | Contract |
| --- | --- |
| Rust API | `ops::relative_attention(ctx, RelativeAttentionArgs)` |
| Inputs | `Q/K/V=[batch,length,heads,head_dim]`; head-shared `relative_key`, `relative_value` are `[2*window+1,head_dim]` |
| Output | caller-owned `out=[batch,length,heads,head_dim]`, the shape of `Q` |
| Mathematical semantic | `softmax(scale*(Q@K^T + Q@rk[j-pos+window])) @ (V + rv[j-pos+window])`; a relative row outside `[0,2*window]` contributes nothing and the attention is unmasked |
| Constraints | all five tensors and the output share dtype and device; `scale` is finite; `length<=12288`, the number of FP32 scores that fit the 48 KiB shared window |
| Numerical policy | scores and the weighted sum accumulate in FP32; each relative term is added in FP32 before the scale |
| Reference test | model-level: the official-capture SoVITS encoder comparison covers this path; no crate-level candidate test yet |

### `bias_activation` (pointwise family)

| Item | Contract |
| --- | --- |
| Rust API | `ops::pointwise` with `PointwiseSemantic::BiasActivation` |
| Inputs | `input=[rows,cols]` (F16/BF16); optional `bias=[cols]` |
| Output | `out=[rows,cols]` |
| Mathematical semantic | `out = activation(input + bias)` with the bias broadcast over every row; `activation` is a `PointwiseActivation` variant, `bias_rounding` rounds the sum to the tensor dtype before the activation |
| Reference test | `leaky_relu_bias_reproduces_the_ordinary_paths_rounding` (model-level) |

### `residual_add_bias` (norm family)

| Item | Contract |
| --- | --- |
| Rust API | `ops::residual_add` with `ResidualGate::None` and `BiasOrder::BiasThenResidual` |
| Inputs | `input` and `residual` with the same shape; `bias=[cols]` |
| Output | `out`, the shape of `input` |
| Mathematical semantic | `out = round(round(input + bias) + residual)` |
| Constraints | the intermediate sum is rounded to the tensor dtype, so this matches a deferred producer bias followed by an ordinary residual add |
| Reference test | `residual_add_bias_reproduces_the_ordinary_paths_rounding` (model-level) |

### `affine` (pointwise family)

| Item | Contract |
| --- | --- |
| Rust API | `ops::pointwise` with `PointwiseSemantic::Affine` |
| Inputs | `input=[rows,cols]`; `bias=[2*cols]` holding scale then shift |
| Output | `out=[rows,cols]` |
| Mathematical semantic | `out = input * bias[col] + bias[cols+col]` |
| Reference test | model-level: the official-capture CFM operator isolation compares every intermediate |

### `glu_separate` (pointwise family)

| Item | Contract |
| --- | --- |
| Rust API | `ops::pointwise` with `PointwiseSemantic::GluSeparate` |
| Inputs | `input` and `secondary` (gate) with the same shape |
| Output | `out`, the shape of `input` |
| Mathematical semantic | `out = input * sigmoid(secondary)` |
| Reference test | model-level: `official_ffn_operator_isolation` compares the CFM FFN intermediates |

### `tanh_sigmoid_gate` (pointwise family)

| Item | Contract |
| --- | --- |
| Rust API | `ops::pointwise` with `PointwiseSemantic::TanhSigmoidGate` |
| Inputs | `input=[rows,2*cols]`, whose last axis holds the `a` half then the `b` half; optional same-shaped `secondary` added element-wise to both halves first |
| Output | `out=[rows,cols]` |
| Mathematical semantic | `out = tanh(a + secondary_a) * sigmoid(b + secondary_b)` |
| Reference test | model-level: `official_ffn_operator_isolation` compares the CFM FFN intermediates |

### `grn` (norm family)

| Item | Contract |
| --- | --- |
| Rust API | `ops::norm` with `NormKind::Grn` and `Affine::Adaptive` |
| Inputs | `input=[rows,cols]`; `style=[2*cols]` holding gamma then beta |
| Output | `out=[rows,cols]` |
| Mathematical semantic | with `n_c = sqrt(sum_r input[r,c]^2)` and `m = mean_c(n_c) + 1e-6`, `out = gamma_c * (input * n_c/m) + beta_c`, every intermediate rounded to the tensor dtype |
| Constraints | `cols<=12288`, the FP32 normalizers that fit the 48 KiB shared window |
| Reference test | model-level: the official-capture CFM operator isolation compares every intermediate |

### `column_norm` (norm family)

| Item | Contract |
| --- | --- |
| Rust API | `ops::norm` with `NormKind::ColumnLayer`, `Affine::Adaptive`, and `eps=1e-5` |
| Inputs | `input=[rows,cols]`; `style=[2*cols]` holding gamma then beta |
| Output | `out=[rows,cols]` |
| Mathematical semantic | per-column LayerNorm over rows, `out = gamma_c * (x - mean_c) * rsqrt(var_c + eps) + beta_c` |
| Reference test | model-level: the official-capture CFM operator isolation compares every intermediate |

### `split_qkv_rope_head_major_cache` (rope family)

| Item | Contract |
| --- | --- |
| Rust API | `ops::rope::split_qkv_rope_append(ctx, SplitQkvRopeAppendArgs)` (ABI `SPLIT_QKV_ROPE_HEAD_MAJOR_CACHE`) |
| Inputs | packed BF16 QKV `[tokens, q_heads*D + 2*kv_heads*D]`; K/V caches `[kv_heads, capacity, D]` |
| Output | Q `[tokens, q_heads, D]`; K/V appended at `cache_offset` in the head-major caches |
| Mathematical semantic | split packed QKV, NeoX-rotate Q and K from `position_offset`, copy V; write K/V with token stride `D` and head stride `capacity*D` |
| Constraints | even `head_dim`; `q_heads % kv_heads == 0`; 16-byte bindings; `cache_offset + tokens <= capacity` |
| Reference test | `tests/split_qkv_rope_head_major.rs` |

### `rope_apply` (rope family, interleaved table)

| Item | Contract |
| --- | --- |
| Rust API | `ops::rope::apply_interleaved_table(ctx, input, cos, sin, out)` |
| Inputs | `input=[batch,time,heads,head_dim]` (F32/F16/BF16); `cos`/`sin` tables of at least `time*head_dim` |
| Output | `out`, the shape of `input` |
| Mathematical semantic | interleaved rotary embedding over adjacent `(2p, 2p+1)` pairs using the pair's own `cos`/`sin` entry |
| Constraints | every product is rounded to the tensor dtype before the final add or subtract, so the result never depends on FP16/BF16 fused-contract behavior |
| Reference test | `layer_norm_linear_rope_attention_match_reference` |

### `sinusoidal_embedding_table` (embedding family)

| Item | Contract |
| --- | --- |
| Rust API | `ops::embedding::sinusoidal_embedding_table(ctx, times, output, scale, max_period)` |
| Inputs | `times=[rows]`; `out=[rows,width]` with `width>=4` and even, F32/F16/BF16 |
| Output | caller-owned `out` |
| Mathematical semantic | `angle = (scale*times[row]) * exp(-(col % (width/2)) * ln(max_period)/(width/2-1))`; the product `scale*times[row]` is rounded to the storage dtype before the sweep; the first half of each row is `sin(angle)` and the second half `cos(angle)` |
| Constraints | `scale` is finite and `max_period>1` |
| Reference test | model-level: the official-capture CFM time embedding comparison |

### `mean_rows` (elementwise family)

| Item | Contract |
| --- | --- |
| Rust API | `ops::elementwise::mean_rows(ctx, input, out)` |
| Inputs | `input=[rows,cols]`, F32/F16/BF16 |
| Output | `out=[1,cols]` |
| Mathematical semantic | per-column mean over rows, summed sequentially in FP32 |
| Reference test | model-level: the official-capture SoVITS encoder comparison |

### `argmax_rows` (elementwise family)

| Item | Contract |
| --- | --- |
| Rust API | `ops::elementwise::argmax_rows(ctx, logits, index)` |
| Inputs | `logits=[rows,cols]`, F32/F16/BF16 |
| Output | I32 `index=[rows]` |
| Mathematical semantic | per-row argmax with first-index tie breaking |
| Reference test | model-level: `hubert` codebook assignment inside the official capture replay |

### `write_kv_cache_token` (cache family)

| Item | Contract |
| --- | --- |
| Rust API | `ops::cache::write_kv_cache_token(ctx, input, cache, meta)` |
| Inputs | `input=[1,1,heads,head_dim]`; `cache=[1,capacity,heads,head_dim]`; a `KvCacheDecodeMeta` whose second word is the write row |
| Output | `cache` updated in place |
| Mathematical semantic | copy the token into cache row `meta[1]` |
| Constraints | F16 or BF16 with both tensors agreeing; the write row is device state, and a row at or past `capacity` writes nothing, mirroring the clamp `kv_cache_attention` applies to the same metadata |
| Reference test | model-level: the dynamic decode-graph replay tests write and then attend over the same cache |

### `fill_zero` (elementwise family)

| Item | Contract |
| --- | --- |
| Rust API | `ops::elementwise::fill_zero(ctx, tensor)` |
| Inputs | any nonempty F32/F16/BF16/I32/I8 tensor |
| Output | the same tensor zeroed in place (memset) |
| Mathematical semantic | write zero to every element |
| Reference test | model-level: exercised by every decode and capture-replay test that starts from a zeroed buffer |

### `exponential_race_sample` (sampling family)

| Item | Contract |
| --- | --- |
| Rust API | `ops::sampling::exponential_race_sample(ctx, ExponentialRaceArgs { logits, seen, output, seed, step, top_k, temperature, repetition_penalty })` |
| Inputs | `logits=[1,vocab]` F16 or BF16 with `vocab <= 2048`; `seen`: one byte flag per entry (`I8`); `output`: four `I32` words; scalar `seed`, `step`, `top_k <= 128`, `temperature > 0`, `repetition_penalty` |
| Output | `output = [sampled, adjusted_argmax, status, 0]`; `seen` gains a flag on the sampled token; status 0 ok, 1 filtered logits invalid, 2 probability mass invalid |
| Mathematical semantic | repetition-penalized, temperature-scaled, top-k-truncated softmax probabilities raced against one Philox4x32-10 exponential per candidate; winner maximizes FP16(prob/noise), strict greater with lowest-index ties |
| Constraints | replicates the reference host sampler bit for bit (FP16 rounding boundaries, sequential FP32 softmax sum, first-index tie-break, counter words `[step_lo, step_hi, elem_lo, elem_hi]`, key `[seed_lo, seed_hi]`); nucleus (`top_p < 1.0`) truncation is not covered — callers keep that on the host |
| Reference test | model-level: `device_exponential_race_matches_host_sampler` runs the kernel against the reference sampler for 64 steps across five sampling configurations and asserts identical token sequences |

## Testing Responsibilities

The catalog test ensures only that semantics are neither missing nor duplicated; it cannot validate the written contracts. A new L3 semantic must also add a semantic test to `src/ops/tests/l3_behavior.rs` and an independent-reference all-candidate numerical test to `src/ops/tests/precision/precision.rs`.

Tests must run through `crates/apxinf-cuda-new/test-new.sh`; a normal `cargo test` from the repository root does not automatically test this crate.

The speech-pipeline family is currently validated through the model-level
official-capture comparisons listed in its tables: those tests compare every
intermediate the reference implementation materializes, one operator at a time,
but they run only with captured fixtures present. A crate-level reference test
still has to be added before a second model depends on these semantics.

The translated fixed-shape implementations are not separate model APIs.
D256 attention and the 624/2200 vision schedule are candidates in the existing
Attention registries. BF16 SwiGLU is the GEMM semantic above. First-prefill GDN
is `ops::gdn_first_prefill`; it owns both the fixed SM110 launch and the generic
decomposition, so candidate misses never escape to model code.
<!-- l3-operator:Conv3d -->
### Conv3d

`PreparedConv3d::new(ctx, Conv3dArgs)` binds a BF16 cross-correlation with FP32
accumulation and BF16 output rounding. Contiguous input, optional preceding
history and output use THWC; immutable weights use `[KT*KH*KW*Cin,Cout]`.
`Unfold3dGeometry` supplies kernel, stride and independent before/after zero
padding. Bias is a separate operation after convolution output rounding.
Output may not overlap input, history or weight. Weights must remain unchanged
through the execution/graph lifetime; input and history contents may change.

`PreparedConv3d::with_policy` adds optional online tuning and exact recipe
persistence through `Conv3dPolicy`; `new` defaults to no tuning with fallback
allowed. The baseline uses optional system cuDNN 9 direct convolution when
alignment and resources fit, then tiled Unfold3d plus deterministic GEMM.
Tuning compares this baseline with explicit backend engine configurations,
currently qualified for sm110/cuDNN 9.20. Invalid recipes are misses; a miss
with tuning and fallback disabled is an error. `cache_dir=None` uses the
context cache; an empty directory disables disk persistence. Preparation
benchmarks only isolated output and never changes caller-visible results.
`workspace_limit` bounds packed weights, transformed input, columns and provider
workspace. No provider name or selection enters the model API. The diagnostic
`summary()` identifies the implementation and selected algorithm/tile size.
Preparation loads symbols, creates descriptors, packs immutable weights and
allocates scratch before capture. Enqueue is asynchronous and allocation-free;
captured graphs retain the execution and storage. No recipes are persisted.
Aligned channel counts divisible by eight use128-bit input/history transfers
with checked32-bit indices; other materialization layouts keep the scalar path.

`prepare_patch_conv3d` binds independent BF16 NCDHW volumes and
`[Cout,Cin,D,H,W]` filters covering each entire volume. The convolution
writes `[N,Cout]` before bias. It prepares a deterministic backend execution
on supported SM110/cuDNN systems. Query `workspace_bytes()` on the plan,
then call `bind` with caller-owned workspace before capture. Availability
is exposed by `patch_conv3d_available`. Its exact execution has no engine
autotuning or numerical fallback after selection.

<!-- l3-operator:Unfold3d -->
### Unfold3d

`PreparedUnfold3d::new` binds a nonempty BF16 THWC volume, optional preceding
THWC history, asymmetric zero padding, positive three-axis kernel/stride and a
contiguous tile of flattened output rows. Columns are ordered kernel T/H/W/C.
This preserves causal history without a host readback or a full im2col allocation;
the caller tiles rows and composes ordinary GEMM. Output must not alias either
source. `enqueue` performs exact BF16 copies with zero padding, allocates no
memory and can be captured after preparation. Captured graphs retain the prepared execution and its
input/output storage even after caller handles are dropped. Deterministic dispatch
uses vectorized bit copies for supported aligned geometries with proven 32-bit
index bounds, and retains a 64-bit scalar path for all other valid inputs.
This adds no device workspace or persistent recipe and does not strengthen the
public BF16 alignment requirement. Supported dtype is BF16 only.
Target-device numerical/capture acceptance is required before a model claims it.

<!-- l3-operator:ChannelL2Norm -->
### ChannelL2Norm

`channel_l2_norm` uses the unified `NormArgs` contract with
`NormKind::ChannelL2` (plain weighted normalization, BF16 only, without
quantization or fused residuals). It accepts contiguous BF16 `[rows, channels]` and learned BF16
`[channels]` weights. It computes the L2 norm in FP32, rounds the norm to BF16,
clamps it by epsilon (normal positive FP32), divides and rounds to BF16, multiplies
by `sqrt(channels)` and rounds again, then multiplies by the learned weight.
The output is BF16 with the input shape. Epsilon is a lower bound on the norm,
not an additive variance epsilon. This distinct numerical semantic preserves
channel normalization used by causal video autoencoders. The fixed kernel has
no selection, workspace or allocation; it supports eager and captured launches.
The fused SiLU variant uses a packed four-lane subgroup for 96/192 channels and
at least 1024 rows when all three bindings are 16-byte aligned. Its tail guard
supports arbitrary row counts. Other alignments use the original warp path;
plain channel-L2 is unchanged. The packed path retains FP32 reduction order,
each staged BF16 rounding and exact in-place operation.

<!-- l3-operator:Multiply -->
### Multiply

`PointwiseSemantic::Multiply` multiplies same-shaped contiguous `[rows, cols]`
input and secondary tensors, with a single round to the output dtype. F16, BF16
and F32 are supported; all three tensors must have the same dtype. No bias,
activation or quantization scale is accepted. Exact in-place operation is
supported. The existing EulerUpdate semantic also accepts F32 for a full-precision
state boundary; F32 also requires identical shapes and rejects partial aliasing.
Its formula and existing F16/BF16 behavior are unchanged.

BF16 pointwise Multiply and EulerUpdate use eight-element vector loads/stores
for at least 1024 elements, counts divisible by eight and 16-byte aligned input,
secondary and output bindings. Other supported alignments, tail counts and
dtypes retain the scalar path. The scalar FP32 arithmetic and output rounding
are preserved, including exact input/output aliasing; partial overlap remains
rejected. `pointwise_vectors.rs` covers aligned/unaligned bindings, tails, the
real DiT activation shape and in-place Graph replay against a CPU reference.


<!-- l3-operator:RgbToPatchesStaged -->
### RgbToPatchesStaged

`GatherSemantic::RgbToPatchesStaged` uses the existing RGB patch geometry and
layouts, with a distinct normalization recipe: cast the byte to output F16 or
BF16, divide by 127.5 and round to that dtype, subtract 1 and round again.
The existing `RgbToPatches` single-round recipe is unchanged. The fixed kernel
has no workspace or selection; input bytes and output buffers remain device
resident during capture. Exhaustive byte rounding is checked in
`tests/mixed_precision_ops.rs`.

<!-- l3-operator:RgbToPatchesReciprocal -->
### RgbToPatchesReciprocal

`GatherSemantic::RgbToPatchesReciprocal` uses the existing RGB patch geometry and
layouts (NHWC or NCHW source, output rows `(view, patch_y, patch_x)`, columns
`(channel, dy, dx)`), with a third normalization recipe: convert the byte to FP32,
multiply by the FP32 reciprocal `float(1/255)`, multiply by 2, subtract 1 (each
operation rounded in FP32), then round once to the output dtype. F16, BF16 and F32
outputs are supported. It differs from `RgbToPatches`, which divides by 255 with a
true FP32 division, only where the reciprocal product and the quotient round to
different FP32 values and that difference survives the output rounding. The
`RgbToPatches` and `RgbToPatchesStaged` recipes are unchanged. The fixed kernel has no
workspace or selection; input bytes and output buffers remain device resident during
capture. Every byte value, channel, view, layout and dtype is checked against an
independent CPU reference in `tests/rgb_patch_normalization.rs`.

<!-- l3-operator:F64Recurrence -->
### F64Recurrence

`F64RecurrenceState` owns opaque FP64 state and previous-input storage tied to
one device stream. `prepare_reset` converts matching FP32 input to FP64 state,
zeros history and publishes FP32 output. `prepare_update` computes
`a*state + d*(b*input + c*previous_input)` with separate FP64 rounds, stores the
FP64 state/current input, and publishes rounded FP32 output. Coefficients must
be finite. Inputs and output have identical nonempty shapes; exact in-place
output is supported, partial aliasing is rejected. Call reset at every independent
sequence boundary. Prepared executions and captured graphs retain all storage.
This single fixed implementation has no recipe/tuning; enqueue allocates nothing.
`tests/mixed_precision_ops.rs` checks retained FP64 precision and graph ownership.

<!-- l3-operator:IndexedColumnMean -->
### IndexedColumnMean

`PreparedIndexedMean::new` accepts an FP32 input tensor, FP32 output and a static
row-major host index matrix `[rows, output.numel()]`. It validates and uploads
indices once, then computes each output column's indexed arithmetic mean on GPU.
Every index must be in bounds; output cannot overlap input. Rows are bounded by
2^24 so the FP32 divisor remains exact. The deterministic baseline accumulates
in FP32 with a 128-thread tree; its summation order is part of this implementation,
not a promise of bitwise identity with arbitrary framework reductions. Graphs
retain the input, index map, output and execution; enqueue has no allocation,
host transfer or tuning. Noncontiguous selection and graph lifetime are tested
in `tests/mixed_precision_ops.rs`.

## FP32 one-dimensional convolution family

`ops::vocoder_conv1d`, `ops::conv_transpose1d` and `ops::snake_beta` (`ops::conv1d::vocoder`) are the waveform-decoder operators of a
BigVGAN-style vocoder, separate from the channel-last `conv1d`/`conv-transpose1d` operator above. All tensors are
contiguous FP32 `[batch, channels, time]` on the context's device; accumulation is FP32 in input-channel-then-tap order with exact FP32
arithmetic (no TF32, no fast math), so a strict-FP32 reference agrees up to summation order. They are direct kernels, not GEMM lowerings, and
none uses a recipe, tuning or workspace. All three are enqueued on the context stream, allocate nothing and are graph-safe given stable
bindings. Output storage must not overlap an input, except that `snake_beta` may write its input in place.

Every geometry field (lengths, kernel, stride, dilation, padding, crop, groups) must fit a positive `i32`; a larger value is rejected
before enqueue. The kernels form every derived index — `padded = in_len + 2 * pad_left`, `t * stride + k * dilation`, `j + crop_left` —
in 64-bit arithmetic, so the entire admitted range is served exactly. Nothing wraps: a 32-bit `2 * pad_left` would compare every tap
against a negative padded length and return `bias` alone, a silent wrong answer rather than an error.

<!-- l3-operator:Conv1d -->
### Conv1d

`VocoderConv1dArgs { input, weight, bias, out, stride, dilation, padding, depthwise }`. `weight` is `[out_channels, in_channels, kernel]`, or
`[channels, 1, kernel]` with `depthwise` (one filter per channel, `in_channels == out_channels`). The result is
`out[b, co, t] = bias[co] + sum_{ci, k} weight[co, ci, k] * x[b, ci, t * stride + k * dilation - before]`. `Conv1dPadding::Zeros { before }`
reads zero outside the input; `Replicate { before }` reads the first or last column (`F.pad(mode="replicate")` followed by a valid
convolution). The output length is the caller's `out.shape[2]`; the operator performs no padding arithmetic of its own beyond `before`, so
"same", causal and anti-aliasing filters are all expressed by the caller's `before` and `out_len`.

<!-- l3-operator:ConvTranspose1d -->
### ConvTranspose1d

`ConvTranspose1dArgs { input, weight, bias, out, stride, replicate_pad, crop_left, groups, scale }`. The input is first padded with
`replicate_pad` copies of its first and last columns on both sides, the transposed convolution
`full[co, tf] = sum_{ci, k, p: p * stride + k = tf} x_padded[ci, p] * weight[ci, co, k]` is formed (`weight` is
`[in_channels, out_channels / groups, kernel]`, the `F.conv_transpose1d` layout, `groups` is 1 or depthwise), and
`out[co, j] = scale * full[co, j + crop_left] + bias[co]`. This covers a plain transposed convolution (`replicate_pad = 0`, `scale = 1`) and
the anti-aliased upsampler (`replicate_pad`, crop and `scale = ratio`) with one entry point.

<!-- l3-operator:SnakeBeta -->
### SnakeBeta

`SnakeBetaArgs { input, alpha, beta, out }`: `out = x + sin(alpha[c] * x)^2 / (beta[c] + 1e-9)` per channel, with `alpha` and `beta` the
already exponentiated `[channels]` parameters (the checkpoint stores them in log scale). `out` may be `input`.

## Precomputed RMSNorm + rotary embedding

`ops::rope::rms_norm_apply_precomputed(ctx, input, weight, table, epsilon, output)`
is the only public precomputed-rotation entry point. It fuses per-head RMSNorm
with half-split rotation over caller-provided FP32 cosine/sine coefficients.
Input and output are matching contiguous BF16 `[tokens, heads, head_dim]`;
weight is BF16 `[head_dim]`; table is FP32 `[tokens, 2, head_dim/2]`, cosine
first and sine second, broadcast over heads. Head dimension is positive, even
and at most 2048. The normalized value rounds to BF16 before each FP32 product,
each product and then the sum round separately, and the result converts to BF16
once. Coefficients are used as supplied, without device trigonometry or FMA
contraction. Exact input/output aliasing is allowed; partial overlap and
weight/table output overlap are rejected. The launcher selects a packed
eight-element path for aligned 128-wide rows and an explicit staged
Norm-then-rotation baseline otherwise; neither tunes, persists a recipe, nor
allocates during enqueue. The caller retains its tensors for graph lifetime.
Reference and in-place Graph coverage lives in `tests/rms_precomputed_rope.rs`.
Existing position-based, packed-QKV and vision rotation-table contracts remain
unchanged.

The bare rotation step is deliberately **not** exported: it is an internal
composition of this operator, and a second public entry point would let callers
compose the rounding order by hand. Tests that need the unfused form build it
from public `norm` plus a CPU reference.

### Grouped adaptive LayerNorm

`norm` accepts `Affine::GroupedAdaptive { style, shift_first }` with explicit
`NormNumerics::StagedBf16`. Input/output are contiguous BF16 `[rows, cols]`;
style is `[groups, parts, cols]`, with positive groups dividing rows and parts
2 or 3. Consecutive `rows/groups` rows share conditioning; the third part is
ignored. `shift_first` selects `[shift, scale]` versus `[scale, shift]`.
The result is `bf16(bf16(bf16(layer_norm(x)) * bf16(1 + scale)) + shift)`.
The existing 256-thread LayerNorm reduction order is retained. Quantization,
RMSNorm and fused residual modes are rejected for this layout/numerics pair.
Exact input/output aliasing is supported; partial input/output overlap and
output/style overlap are rejected. Existing vector-adaptive calls retain their
layout and arithmetic. The Norm ABI version is 9 and includes group geometry
and layout; older specs are rejected. `tests/grouped_adaptive_norm.rs` covers
independent CPU math, exact staged comparison, non-vector-aligned bindings,
shape/numerics/alias rejection, and captured replay with input updates.

For grouped adaptive LayerNorm, the 2048-column implementation retains each
thread's eight input values in registers, preserving the 256-thread reduction
order and staged BF16 rounding. Other column widths use the generic path.

`residual_add` additionally accepts `ResidualGate::GroupedStyle { style, numerics }`.
The BF16 style is `[groups, 3, cols]`; groups evenly divide activation rows,
and the third part is the gate. `NormNumerics::StagedBf16` explicitly requires
`bf16(residual + bf16(input * gate))`. Bias, other numerical modes, non-BF16
and malformed grouping are rejected. Input or residual may exactly alias output;
partial overlap and output/style overlap are rejected. The aligned vector path
loads eight BF16 values per transaction; arbitrary column widths and BF16-aligned
addresses use the scalar fallback. Existing packed-vector and unit-offset gates
retain their contracts. The same Norm ABI grouping fields represent this layout.
`tests/grouped_gated_residual.rs` covers both paths, all binding alignment classes,
CPU exact references, aliasing, rejection and captured binding-content updates.


<!-- l3-operator:RmsNormPrecomputedRoPE -->
### RMSNorm with precomputed RoPE

`rms_norm_apply_precomputed(ctx, input, weight, table, epsilon, output)` applies
per-head weighted RMSNorm, rounds that result to BF16, then applies half-split
rotary embedding with separately rounded FP32 products and sums before the
final BF16 conversion. Input/output are matching contiguous BF16
`[tokens, heads, dim]`; weight is BF16 `[dim]`; table is FP32
`[tokens, 2, dim/2]` with cosine followed by sine, broadcast over heads.
Dimensions are positive, dim is even and at most 2048, tokens*heads fits signed
32 bits, and epsilon is positive and finite. Exact input/output aliasing is
allowed; partial input/output overlap and any output overlap with weight/table
are rejected. Inputs, weights and coefficients may change between replays.

The native adapter selects a single-kernel 128-dimensional implementation,
preserving the existing RMSNorm reduction tree and BF16 stage boundary. With
at least 1024 rows and 16-byte-aligned input, weight and output, it packs eight
adjacent logical lanes per thread, retaining the same reduction order and
handling partial blocks with subgroup masks. Smaller or unaligned 128-dimensional
bindings use the scalar implementation. Other
head dimensions compose the existing Norm and RoPE adapters with the output
as intermediate storage. Both paths allocate no device memory or resources,
work during capture, and retain all bound buffers in the captured graph. The
fixed compound operation has its own ABI version 1; existing RoPE ABI v6 is
unchanged. There is no persisted selection or tuning. Tests in
`tests/rms_precomputed_rope.rs` compare against the unfused operators exactly
and independently check CPU math, aliases, rejection, binding updates and graph
replay after the caller drops its source tensors.

<!-- l3-operator:gemm_gelu_exact -->
### BF16 staged exact GELU GEMM

`gemm_gelu_exact(ctx, GemmArgs)` computes `bf16(GELU_erf(bf16(A @ B)))`
with FP32 accumulation and FP32 GELU evaluation. BF16 A `[M,K]`, KN weights
`[K,N]`, and BF16 output `[M,N]`; no bias, quantization or nonunit scales.
Existing GEMM device, storage, overflow and non-overlap validation applies.
The BF16 projection boundary is mandatory and differs from approximate
`tanh` GELU and an activation applied directly to an unrounded accumulator.
cuBLAS plus exact activation is the baseline. Thor SM110 has six prepared
CUTLASS epilogue configurations for 1764×8192×2048; other valid shapes and
insufficiently aligned bindings use the baseline. Prepared executions retain
bindings, including mutable weights, across capture; enqueue allocates nothing.

<!-- l3-operator:gemm_relu2 -->
### BF16 staged squared-ReLU GEMM

`gemm_relu_squared(ctx, GemmArgs)` computes `bf16(relu(bf16(A @ B))^2)` with
FP32 accumulation. The accumulator is rounded to BF16 before the activation,
matching the projection boundary of a separate `relu^2` pass. BF16 A `[M,K]`,
KN weights `[K,N]`, and BF16 output `[M,N]`; no bias, quantization or nonunit
scales. Existing GEMM device, storage, overflow and non-overlap validation
applies. cuBLAS plus a staged activation is the baseline. Thor SM110 has fifteen
prepared CUTLASS epilogue configurations for 1971×9216×2048, including explicit
tile shapes and tile-scheduler swizzle/raster policies. Only the production
in-graph winner (256×192×64, 2 SM, cluster 2×1) is enumerated: eager-only sweep
winners regress once the operator is captured in the policy Graph, so the
candidate list stays pinned to that configuration. Other valid shapes and
insufficiently
aligned bindings use the baseline. Prepared executions retain bindings,
including mutable weights, across capture; enqueue allocates nothing.

### Grouped gated residual followed by adaptive LayerNorm

`fused_add_norm` combines `NormKind::Layer`, `ResidualGate::GroupedStyle` and
`Affine::GroupedAdaptive` with `NormNumerics::StagedBf16` on both stages.
Gate style is `[groups, 3, cols]`; independent normalization style is
`[groups, 2 or 3, cols]`, with the same group count. Both styles remain mutable
bindings. The hidden result rounds the gate product to BF16, then rounds the
residual addition to BF16. Normalization and adaptive affine preserve the
existing staged BF16 rounding boundaries and reduction order.

Both native outputs are required and must be disjoint. Each may exactly alias
an activation input; partial activation overlap or any overlap with either
style is rejected. Bias, quantization and non-BF16 inputs are unsupported.
The 16-byte-aligned 2048-column path assigns one warp to each row and four
rows to a CTA, including a guarded tail. It retains the rounded BF16 hidden
values between passes and preserves the original 256 logical lanes' reduction
tree using warp shuffles. Gate and affine arithmetic use separate rounded BF16 pair multiply/add instructions; normalization and reductions remain FP32. The 4-byte-aligned path still packs pairs across
128 physical threads. Other shapes or
2-byte alignment use the existing residual and normalization kernels with
caller-owned hidden storage. Group geometry, epsilon and affine part order
remain runtime parameters. This extends the ABI9 contract without changing
its layout. `tests/grouped_fused_norm.rs` covers the independent closed-form
reference, staged-chain equivalence, in-place hidden, contract rejection,
mutable styles, capture/replay and retained storage.

### BF16 wide-head attention on SM110

Dense separate-QKV attention has a non-fallback cuBLAS candidate for BF16
input/output, batches 1–4, one query/KV head, dimension 384, noncausal flexible
numerics, and query/key lengths from 1 through 4096. It requires 16-byte
binding alignment. Configuration 0 uses serial FP32 softmax; configuration 1
uses a parallel FP32 reduction. QK GEMM accumulates into FP32, V is widened
exactly to FP32 on every call, and probability-times-V uses pedantic FP32 GEMM
before the final BF16 cast. Probabilities are never rounded to BF16 or TF32.
Reduction order can differ from the scalar fallback.

Preparation owns the cuBLAS handle, 4 MiB vendor workspace, FP32 probabilities,
and FP32 V/output buffers. Enqueue only launches prepared operations. Exact
attention recipe keys now include the runtime cuBLAS version as well as the
operator build fingerprint. Unsupported shapes/alignment/policy retain the
existing fallback. The Thor Cosmos batch-one/batch-four VAE paths select
configuration 1. Official model fixtures, all-candidate tests, cache/resource
checks, graph replay with mutable inputs, and retained-storage tests pass.
The full backend suite reports 201 passed, 0 failed, 20 ignored.

<!-- l3-operator:ChannelL2NormSilu -->
### ChannelL2NormSilu

`channel_l2_norm_silu` composes staged BF16 channel-L2 normalization and
SiLU through the Norm family (additive operation 3, unchanged Spec layout).
The normalized result rounds to BF16 before SiLU, retaining the separate
operator rounding boundary. It accepts the same `ChannelL2NormArgs`, including
exact input/output aliasing, and supports only unquantized weighted BF16
channel-L2. Large 96/192/384-channel rows use the fused warp kernel; other
shapes use the generic fused kernel. Both preserve the existing reduction tree.
No preparation allocation, tuning, or graph replay allocation is introduced.
Thor Cosmos full-model qualification passes with bitwise unchanged VAE and
full-joint outputs. Real AutoPolicy pooled median is 445.39 ms; the full
backend suite reports 202 passed, 0 failed, 20 ignored.

<!-- l3-operator:FusedAddChannelL2NormSilu -->
### FusedAddChannelL2NormSilu

`fused_add_channel_l2_norm_silu(FusedAddChannelL2NormArgs)` materializes both
`hidden = bf16(bf16(input + bias) + residual)` and its staged channel-L2
normalization followed by SiLU. An absent bias or residual omits that addition;
all existing BF16 normalization boundaries are retained. Matrices are contiguous
BF16 `[rows, cols]`; weight and optional bias are `[cols]`, and epsilon is finite
and positive. The two outputs must be disjoint. Either may exactly alias input
or residual; partial activation overlap and output overlap with weight/bias are
rejected by both the safe API and native adapter.

The stateless Norm backend fuses aligned 96/192-channel rows when `rows >= 1024`.
Other legal sizes and alignments use the staged pointwise update followed by the
existing channel normalization kernel. No scratch allocation or persistent
state is required. CUDA Graph callers retain all bound storage through replay.
The Norm Spec version is 10; its layout and the GEMM recipe contract are unchanged.

<!-- l3-operator:RgbPatch2x2 -->
### RgbPatch2x2

`ops::rgb_patch2x2` converts NHWC RGB bytes to BF16 `[T,H/2,W/2,12]`
patches for even rectangular image dimensions. Each output cell orders its
channels as `(color, patch-x, patch-y)` and preserves FP32 division by 127.5,
FP32 subtraction of one, and a single final BF16 rounding. Input/output storage
must be on the context device and cannot overlap. The deterministic CUDA
launch needs no workspace or tuning and retains storage during Graph capture.

## Explicit vision numerical policies

`GemmNumerics::PairwiseBf16Odd` admits only unit-scale NK BF16 GEMM+bias
with even K, ordered BF16 pair products and round-to-odd F32 pair/accumulator
updates. Its baseline has no workspace. `NormNumerics::Welford4F32` selects
plain BF16 weighted LayerNorm with four-lane FP32 Welford accumulation, widths
divisible by eight and at most32768. `PointwiseActivation::GeluTanhExp2`
provides unbiased BF16 tanh GELU with staged FP32 exp2 arithmetic (ABI value11).
`AttentionNumerics::StagedBf16` admits segmented BF16 self-attention with
explicit QK, scaling, probability and output boundaries. `AxialRopeNumerics::StagedFp32`
and `vision_position_staged` preserve explicit FP32 position arithmetic.
`transpose_pad_channels` transforms BF16 `[B,C,S]` to `[B,S,Cp]`, with zero
padding and nonoverlapping output. Existing default policies retain their
contracts. See `tests/vision_numerics.rs` and `tests/segmented_staged_bf16.rs`
for independent references, rejection and prepared Graph replay.


## Tensor metadata for host decisions

`tensor_metadata` optionally computes a SHA-256 tree digest for each of several
contiguous byte ranges and checks BF16 or F32 values for NaN and infinity.
The adapter uses the caller's context stream for all kernels and the metadata
copy. Output is 32 bytes per requested digest and a single 4-byte status word
when validation is requested. The input and digest scratch stay on CUDA.
Call outside graph capture, at the boundary where the host consumes the result.

## Fixed SM89 signatures

The optional `ultrafast` module exposes a set of fixed signatures through one
safe interface. Use `Op::spec(rows)` for the ordered bindings and
`Op::doc_id()` for the public mathematical contract. The
[signature catalog](native/kernels/ultrafast/triton/catalog.py) defines the
exact type, shape, element stride and access of each argument. A binding name
identifies a signature, not a new semantic or a tunable provider choice.
A change to length, prefetch target or tile alone needs no new marker.

### Existing matrix and attention contracts

These signatures use the catalog entries above with the following fixed
layouts and rounding constraints. Standard dense layouts remain available
through the original entry points.

| Contract | Binding signatures | Computation |
| --- | --- | --- |
| `gemm` | `TextQkv`, `TextUp` | INT8 dot with FP32 per-row and per-output scales, then BF16. |
| `gemm_bias` | `VisionDown`, `MergeUp`, `MergeDown`, `VisionOut`, `ImageKv`, `TextKv`, `ConditionQkv`, `ConditionUp`, `SelfQkv`, `DecoderDown` | BF16 projections use output-major weights. The vision projection and merger add bias in FP32 before conversion. The decoder rounds the dot first. Packed INT8 uses row/channel scales. Packed E4M3 uses FP32 weight scale divided by four. |
| `gemm_bias_residual` | `ConditionOut`, `AttentionOut` | The INT8 variant rounds the scaled, biased projection to BF16 before the residual. The E4M3 variant adds bias and residual before the BF16 store. |
| `attention` | `VisionAttention`, `Causal`, `Condition` | Scaled dot-product attention. Two separate 256-row images have 16 heads of width 64. Causal text has 16 query and eight KV heads of width 128. Non-causal conditioning uses 32 heads of width 64. |

### Shared fixed operations

These entries extend catalog coverage to existing fixed operations. The
SM89 signatures specify the exact numerical and layout policies below.

<!-- l3-operator:elementwise_add -->
<!-- l3-operator:BiasActivation -->
<!-- l3-operator:Norm -->
<!-- l3-operator:FusedAddNorm -->
<!-- l3-operator:Swiglu -->
<!-- l3-operator:EulerUpdate -->

| Contract | Binding signatures | Computation |
| --- | --- | --- |
| `elementwise_add` | `StateBias` | Dense 1536-element BF16 vector plus bias. |
| `BiasActivation` | `StateBiasRelu` | BF16 vector plus bias, then ReLU, width 1024. |
| `Norm` | `VisionNorm`, `DeepNorm`, `VlNorm` | Weighted BF16 LayerNorm with bias. Use epsilon 1e-6 for widths 1024 and 4096, 1e-5 for 2048. Preserve the four-warp FP32 reduction. |
| `FusedAddNorm` | `VisionResidual`, `VisionWarm` | Write both the BF16 residual sum and its weighted LayerNorm. The optional next weight is read only for prefetch. |
| `Swiglu` | `Gate` | Split the input into two 6144-column halves. Round SiLU to BF16 before multiplying by the second half. |
| `EulerUpdate` | `Euler` | Accumulate `x + 0.25 * velocity` in FP32 and return BF16. |

### Additional contracts

<!-- l3-operator:RgbResizeTemporalPatches -->
<!-- l3-operator:RangeNormalizePad -->
<!-- l3-operator:CropRangeDecode -->
<!-- l3-operator:TemporalPatchChannelPad -->
<!-- l3-operator:StagedLinearPosition -->
<!-- l3-operator:LinearRotaryQkv -->
<!-- l3-operator:LinearBf16Lookup -->
<!-- l3-operator:InterleaveEmbeddings -->
<!-- l3-operator:IndexedRowAdd -->
<!-- l3-operator:SeparateModalities -->
<!-- l3-operator:PackedQkRmsRotary -->
<!-- l3-operator:HadamardRowI8 -->
<!-- l3-operator:RmsHadamardRowI8 -->
<!-- l3-operator:LayerHadamardRowI8 -->
<!-- l3-operator:GatedHadamardRowI8 -->
<!-- l3-operator:LookupHadamardRowI8 -->
<!-- l3-operator:RowChannelI8Residual -->
<!-- l3-operator:Int8DotPartials -->
<!-- l3-operator:ScaledInt32FoldResidual -->
<!-- l3-operator:LinearStepSilu -->
<!-- l3-operator:PrependLinearPosition -->
<!-- l3-operator:StepAdaptiveLayerNorm -->
<!-- l3-operator:ScaledLayerNormE4m3 -->
<!-- l3-operator:ScaledGeluE4m3 -->
<!-- l3-operator:E4m3DotPartials -->
<!-- l3-operator:ScaledFoldResidual -->
<!-- l3-operator:ScaledFoldResidualAdaptive -->
<!-- l3-operator:AttentionE4m3 -->
<!-- l3-operator:ProjectedAttentionE4m3 -->
<!-- l3-operator:StagedLinearBiasRelu -->

| Contract | Binding signatures | Computation |
| --- | --- | --- |
| `RgbResizeTemporalPatches` | `Image` | Two U8 NHWC images, 256 square. Interpolate with a bounded I32 index/weight table (11 fractional bits), map through 256 BF16 entries and duplicate the temporal plane. Emit `[512,1536]` in 2×2 patch groups. |
| `RangeNormalizePad` | `State` | Map eight FP32 values from FP64 low/high bounds to `[-1,1]`, clamp and zero-pad to 132 BF16 values. Supply strictly increasing bounds. |
| `CropRangeDecode` | `Decode` | Crop `[40,132]` to the first `[16,7]`, clamp finite values to `[-1,1]`, undo the range transform with FP64 bounds and return FP32. Nonfinite inputs propagate. |
| `TemporalPatchChannelPad` | `Pad` | Reorder each `[3,512]` row to `[512,3]` and pad the last dimension to eight with zeros. |
| `StagedLinearPosition` | `Patch` | Round the BF16 projection, add bias and round again before adding the row position. |
| `LinearRotaryQkv` | `VisionQkv` | Project with bias, apply FP32 half-turn rotary tables to Q and K, then pack QKV by image and groups of four heads. |
| `LinearBf16Lookup` | `VisionUp` | Project with bias and use the resulting BF16 bits to index a caller-supplied 65,536-entry BF16 table. |
| `InterleaveEmbeddings` | `Embed` | Gather I32 token IDs from `[151936,2048]`, clamping IDs to the vocabulary, and replace rows `[4,68)` and `[70,134)` with two 64-row spans. |
| `IndexedRowAdd` | `Inject` | Update distinct rows in place with 128 BF16 vectors using I64 indices. Supply unique indices. Out-of-range rows are skipped. |
| `SeparateModalities` | `Separate` | Extract the two 64-row spans in order and compact the other rows into a separate tensor. |
| `PackedQkRmsRotary` | `QkNorm` | In-place RMSNorm (epsilon 1e-6) and rotary transform of the Q and K partitions in `[M,4096]`. V is untouched. Use BF16 intermediate products. |
| `HadamardRowI8` | `QuantPlain`, `QuantOut`, `Rotate` | Multiply by per-column inverse scales, rotate in groups and produce signed INT8 values plus FP32 row scales. |
| `RmsHadamardRowI8` | `QuantQkv`, `QuantUp` | Apply weighted RMSNorm (epsilon 1e-6) with BF16 stages before the 256-wide rotation. |
| `LayerHadamardRowI8` | `QuantLayerNorm` | Apply affine LayerNorm (epsilon 1e-5) and round to BF16 before the 64-wide rotation. |
| `GatedHadamardRowI8` | `QuantGate` | Apply staged BF16 SwiGLU before the 256-wide rotation. |
| `LookupHadamardRowI8` | `QuantGelu` | Apply a caller-supplied BF16 lookup before the 64-wide rotation. |
| `RowChannelI8Residual` | `TextOut` | Scale a packed INT8 projection using row and channel factors, round to BF16, then add the residual. No bias. |
| `Int8DotPartials` | `TextPieces`, `ConditionPieces` | Expose two half-depth signed I32 partial products of a packed INT8 projection. |
| `ScaledInt32FoldResidual` | `TextFold`, `ConditionFold` | Sum the two I32 planes, scale by row and channel, add optional BF16 bias, round to BF16 and add the residual. |
| `LinearStepSilu` | `Encode` | Project `[40,132]` to `[40,1536]`, round, add the selected step vector with BF16 rounding, then apply SiLU. |
| `PrependLinearPosition` | `Join` | Prepend a caller-supplied vector to 40 projected rows. Add positions after the biased projection has rounded to BF16. |
| `StepAdaptiveLayerNorm` | `Ada`, `Adaptive` | Normalize 41 rows of width 1536, round to BF16, then apply step scale and shift with one BF16 fused multiply-add. Return BF16 or scale by four and store E4M3. |
| `ScaledLayerNormE4m3` | `PreFf` | FP32 LayerNorm without affine weights, followed by scaling by eight and E4M3 conversion. |
| `ScaledGeluE4m3` | `FfUp` | Packed E4M3 projection with weight scale divided by eight, BF16 bias, tanh GELU and output scale four. |
| `E4m3DotPartials` | `Partial`, `FinalPartial` | Expose three FP32 planes of a packed E4M3 projection split evenly over the input width. Both schedules have the same contract. |
| `ScaledFoldResidual` | `Sum` | Sum three FP32 planes, scale by the weight factor divided by four, add bias and residual, and write BF16. |
| `ScaledFoldResidualAdaptive` | `MergeSelf`, `MergeCross` | Write both the BF16 fold result and its step-conditioned, normalized E4M3 form. The next projection weight is read only for prefetch. |
| `AttentionE4m3` | `SelfAttention` | Attend over 41 strided BF16 Q/K/V rows, 32 heads of width 48. Convert unnormalized probabilities to BF16 before multiplying by V, normalize in FP32, round to BF16 and scale by four for E4M3. |
| `ProjectedAttentionE4m3` | `Cross` | Produce the BF16 query from a packed E4M3 projection with scaled bias epilogue. Attend over strided BF16 keys and values with the same probability and output staging. |
| `StagedLinearBiasRelu` | `DecoderUp` | Round the projection to BF16, add BF16 bias, then apply ReLU. |

### Layout, precision and execution limits

- Select zero rows for constant signatures. Dynamic text matrices use
  `M = 138..160` inclusive. The separated key/value sequences use `M - 128`
  or 128 rows. The self-attention stride is 4608 elements, and the
  cross-attention key and value strides are 24576. Other arrays are dense.
  All storage must start on a 16-byte boundary on the library's device.
  Only `ReadWrite` bindings can be updated in place. Separate writable views
  cannot overlap any other argument. Two readers may share storage.
- In packed projections the logical weight is `[N,K]`. Store tiles as
  `[N/group,K/depth,group,depth]`. The INT8 group and depth come from
  `INT8` in the catalog. Split INT8 uses depth 128 with groups 2048 or 128.
  E4M3 uses depth 128 and groups 32 for QKV and partials, 512 for attention
  output, 384 for projected queries and 256 for GELU. Scales are device FP32.
- Hadamard rotations use the unnormalized Sylvester basis. The 256-wide path
  rotates FP32 values. The 64-wide path rounds before and after rotation to
  BF16. For each rotated row `z` and width `d`, set
  `a = max(max(abs(z)), 1e-12)`, emit nearest-even `z * 127 / a` and
  row scale `a / (127 * sqrt(d))`. Use device I32 step indices 0 through 3.
  Step normalization uses epsilon 1e-5. E4M3 conversion saturates at ±448.
- Construct one `Library` from a CUDA context outside sizing and capture.
  `Library::execute(Args)` and its `launch` shorthand normalize bindings
  before the first enqueue. A sizing pass validates without device work.
  Prepare each signature once on that stream before capture. The graph
  retains modules and allocations. Addresses can change on a subsequent
  enqueue. Graph replay uses the addresses captured by that graph.
- Each supported signature has one baseline, with no persisted selection.
  The maximum shared scratch is 1 MiB for biased BF16 projections and zero
  for other signatures. Invalid ABI versions, build IDs, shapes, alignment
  or workspace fail before launch. A device other than SM89 or a missing
  legal cuBLASLt algorithm is unsupported. There is no runtime compiler or
  approximate shape fallback.
- See the [independent Torch reference](src/ops/tests/precision/ultrafast_reference.py)
  and [reproduction commands](../../doc/ultrafast-cuda-gr00t.md). The tests
  check both eager and graph outputs and require bitwise agreement on replay.
