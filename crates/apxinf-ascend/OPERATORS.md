# Ascend quantized projections

Safe APIs are exported from `apxinf_ascend::l3::ops`.

| API | Contract | Implementation |
| --- | --- | --- |
| `dynamic_quantize` | BF16/F16 `[M,K]` -> I8 codes `[M,K]`, F32 per-token scales `[M]`; CANN symmetric dynamic rounding and zero-row semantics | Batched AscendC Vector kernel for BF16 `[951,2048]` with `910b-selective-int8` on Ascend 910B4. ACLNN DynamicQuant fallback |
| `gemm`, `GemmQuantization::W8A8` | I8 `[M,K]` @ I8 `[K,N]`, F32 row `[M]` and channel `[N]` scales -> BF16/F16 `[M,N]`; INT32 accumulation, unit alpha/output_scale | ACLNN QuantMatmulV4 |
| `try_gemm_bias_nz` | BF16 `[M,K] @ [K,N] + [N]` with aligned immutable weights and unit coefficients; bias precedes BF16 writeback | ACLNN AddmmWeightNz |
| `gemm_geglu` with BF16 action geometry | BF16 `[50,1024] @ [1024,8192]` with immutable NZ weights, then GeGLU | 16-core fixed-tiling Cube projection and Vector GeGLU, with tile-major BF16 staging when at least 24 Vector cores are available, with `910b-selective-int8` on Ascend 910B4. `APXINF_910B_ACTION_GATE_UP=0` restores the ACLNN projection |
| `gemm_geglu` with W8A8 | Above projection to float `[M,2N]`, followed by the same GeGLU as BF16 | QuantMatmulV4 + bounded single-output AscendC GeGLU (ACLNN fallback) |
| PI0.5 paired language gate/up and GeGLU quantization | INT8 `[951,2048]` × paired INT8 NZ `[2048,32768]`, FP32 row and channel scales, BF16 rounding before and after GeGLU, whole-row dynamic INT8 quantization | Ascend910B4 mixed Cube/Vector compact BF16 writeback plus Vector quantization |
| `geglu_dynamic_quant` | BF16 `[951,32768]` -> I8 `[951,16384]` and F32 `[951]`; symmetric quantization of BF16-rounded GeGLU | Independently registered AscendC Vector kernel with `910b-selective-int8` on Ascend 910B4 |
| `padded_small_mqa` | BF16 query `[1,50,8,256]` and K/V `[1,1024,1,256]` with 1001 live keys; scaled softmax excludes the padded columns | Fixed-tiling Cube QK, independently registered Vector softmax with ten query rows per core on a 40-core launch, and ACLNN Mm for PV on Ascend 910B4 |
| `try_action_input_norm` | BF16 action projection `[50,1024]`, bias `[1024]`, and modulation `[3072]`. Emits the BF16 biased residual and its adaptive RMS normalization | Vector kernel with `910b-selective-int8` on Ascend 910B4. `APXINF_910B_ACTION_INPUT_NORM=0` selects separate operations |
| `try_action_euler` | BF16 state and velocity `[50,32]`, BF16 velocity bias `[32]`, FP32 step size; rounds to BF16 after bias, scaling, and state add | Single Vector block with `910b-selective-int8` on Ascend 910B4. `APXINF_910B_ACTION_EULER=0` selects separate pointwise operations |
| `try_add_rms_dynamic_quant` | Two BF16 `[951,2048]` inputs and BF16 `[2048]` norm weight -> BF16 residual, I8 `[951,2048]` codes and F32 `[951]` scales; quantizes the BF16-rounded normalization without smoothing | Fused AscendC kernel with `910b-selective-int8` on Ascend 910B4 |

Quantized bindings must be on the context's device. Shapes/dtypes and output
aliasing are validated before FFI. FP8/NVFP4 modes are unsupported and return
errors. Codes, scales and output storage are caller-owned; temporary GeGLU
storage uses the execution session. Prepare/warm the real composition before
capture, retain the session and every binding until the graph and pending work
are released, and update input contents before replay. Model checkpoint
selection and weight-scale algorithms belong to model `weights/`, not here.
The independent INT8 test covers zero rows, integer accumulation/dequantization,
small and prefix-like row counts, eager/captured parity and changed-input replay.
Set `APXINF_910B_L_DYNAMIC_QUANT=0` to use ACLNN DynamicQuant for the
`[951,2048]` language attention output as well.

With `910b-selective-int8`, explicitly immutable I8 weights can be packed into
FRACTAL_NZ `[N/32,K/16,16,32]` storage for M >= 128, K divisible by 16
and N divisible by 32. Logical `[K,N]` codes and channel scales are unchanged.
Small, unaligned or mutable weights retain ND. BF16 immutable weights use
physical transpose by default, with plain ND for `[K,N]=[16384,2048]`. Aligned
BF16 weights use NZ `[N/16,K/16,16,16]` for K=1152 with M>=128 and for
`[K,N]=[1024,8192]` or `[4096,1024]` with M=50. Ascend 910B4 also uses NZ
for M=50 with `[K,N]=[1024,2560]` or `[2048,1024]`.
Two-dimensional floating GEMM uses ACLNN Mm with FP32 accumulation.

`GemmArgs::with_immutable_weight(WeightVersion)` opts into cached storage;
change the version whenever contents change. Packing is a device permutation
prepared outside capture in standalone allocation. The context cache retains
both source and packed storage, preventing address reuse; capture misses fail.
Copies are released with their owning context. Models never select layouts.

GeGLU BF16 `[M,8192]` or `[M,32768]`, 1<=M<=4096 uses a single-output
AscendC kernel with a launch width derived from the live vector-core count and
workload. On 910B, output width 16384 with at least 256 rows defaults to
double-buffered 4096-element tiles. Set `APXINF_910B_L_GEGLU_V2=0` to use
the original 8192-element tile path for that width. Output width 4096 uses
4096-element tiles. On 910B, the 50-row case also defaults to the pipelined
kernel, with up to 20 blocks under independent Vector registration on 910B4
and up to 15 blocks under the shared-library launch. Set `APXINF_910B_NARROW_GEGLU_V2=0` to use
the original launch for that case. Unsupported shapes/dtypes
use ACLNN GeGlu. It evaluates the tanh approximation in FP32 and rounds the
final result to BF16. Rare rounding-boundary differences are validated against
independent CANN references, graph replay, changed inputs and whole-model gates.
It does not change the weight or activation quantization grid.

The maintained W8A8 test checks physical NZ contents, ND fallback, independent
integer dequantization, eager/captured replay, changed activations and weight
version invalidation, including M=695/951 and vision K=4304,N=1152.
BF16 NZ checks independent sums and captured parity. `src/ops/npu910/test_fusions.py`
checks GeGLU across small/prefix rows, seeds, saturation values and changed-input
replay. Whole-model lifecycle and both view profiles require target validation.

PI0.5 uses `try_add_rms_dynamic_quant` before its wide INT8 language MLP when
the attention output projection has no bias. The 910B4 build registers this
kernel independently for Vector cores. The operator allocates its three
outputs through the execution session. Set `APXINF_910B_L_ADD_RMS_DYNAMIC_QUANT=0`
to use separate AddRmsNorm and DynamicQuant calls.

On 910B4, the W8A8 language stack's direct-cache schedule fuses each
bias-free INT8 down projection's residual add with the next BF16 RMSNorm
for `[951,2048]`. The kernel runs on Vector cores, writes the rounded BF16
residual for the next block, and normalizes that same value before its BF16
QKV projection.
Set `APXINF_910B_L_ADD_ROUNDED_RMS_NORM=0` to use separate Add and RMSNorm.

### Optional 910B BF16 fusions

With `910b-selective-int8` on 910B, vision QKV projections with 768 or more rows
prefer immutable-weight GEMM followed by the bounded row-blocked bias and
split kernel. On 910B4, the 768-row, 1152-channel case uses an independently
registered Vector kernel that assigns contiguous four-row tiles to each
block. Set `APXINF_910B_V_QKV_BIAS=0` to use the pre-split bias path.
The fused vision stack reuses Q/K/V storage across its layers after each
attention call has consumed it. With INT8 FC2 and the measured 910B4 geometry,
an 18-block Cube kernel can project directly into the three BF16 Q/K/V tensors.
It packs the immutable BF16 weight in NZ and widens the bias during warmup.
The Cube epilogue adds bias in FP32 before the single BF16 writeback. Set
`APXINF_910B_V_QKV_CUBE=0` to use the separate projection and bias/split,
which reuse the packed projection storage across layers.

On 910B4, the PI0.5 vision stack uses the fused FC2 bias, residual add
and next LayerNorm schedule by default for 768 rows, width 1152 and INT8
FC2. The fused AddLayerNorm does both adds before rounding the residual
to BF16. Set `APXINF_910B_V_FFN_FUSE=0` to use the separate operations.

The 768-by-1152 biased BF16 AddLayerNorm uses a 910B4 Vector kernel that
computes row statistics and the affine transform in FP32. It rounds the
residual and normalized outputs independently to BF16. Set
`APXINF_910B_V_ADD_LAYER_NORM=0` to use CANN AddLayerNorm.

For the 768-row vision FFN on 910B4, immutable BF16 FC1 weights and
bias are zero-padded from 4304 to 4352 outputs. FC1 adds the prepared FP32
bias in Cube and writes BF16 rows directly. Set `APXINF_910B_V_FC1_CUBE=0`
to use CANN AddmmWeightNz for the padded projection. The Vector kernel loads
contiguous BF16 rows, applies GELU, rounds to BF16 and emits INT8 codes and
one no-smooth FP32 activation scale per row. W8A8 FC2 uses zero-extended
NZ weight storage with the original active codes and channel scales.
Set `APXINF_910B_V_FFN_PADDED=0` to use 4304 columns through the fused
quantizer and FC2. Set `APXINF_910B_V_GELU_DYNAMIC_QUANT=0` to use the
separate GELU and DynamicQuant operations.

On 910B, `APXINF_910B_NONGEMM=1` enables additional shape-guarded BF16 kernels
for vision QKV split and bias, vision bias plus GELU, and long-prefix QKV/RoPE.
Their launch widths are bounded by the ACL runtime's vector-core
count and the row count. A failed core-count query is returned as an error.
The 950PR build uses its CATLASS QKV/RoPE kernel; 910B uses the row-oriented
implementation compatible with its CANN vector-copy instructions. On 910B4, the 50-row action
and 951-row language QKV/RoPE shapes with eight query heads and one KV head
use an independently registered Vector kernel.


On Ascend 910B4 with `910b-selective-int8`, unmasked BF16 attention with
Q/O `[1,50,8,256]`, 1001 live K/V rows and scale `1/16` can use
two BF16 matrix multiplies with batched FP32 scaled softmax between them.
PI0.5 reserves physical `[1024,256]` KV buffers and initializes their 23
padding rows once per prefix. The W8A8 language stack writes its prefix K/V
directly into these buffers. Set `APXINF_910B_L_KV_DIRECT=0` to use separate
prefix buffers and copies. Both matrix multiplies use the aligned pitch.
The padded softmax stages ten query rows per Vector core, reduces over
the 1001 live columns and clears its padded probability lanes before the second matrix
multiply. The query sequence and head dimensions are flattened in BSND
order. The fixed Cube tiling reads the transposed key directly from the
padded cache. Twenty Cube blocks cover five 80-row query groups and four
256-key groups. Each block keeps its full-K query panel in L1 across the
two key tiles. Set `APXINF_910B_SMALL_MQA_QK=0` to use ACLNN Mm with a
transpose view. For direct language KV writes, the 951-row RoPE kernel also
stores eight adjacent value rows at a time in the NZ operand and clears its
tail for action PV. Set
`APXINF_910B_L_ROPE_PACKED_PREFIX=0` to use the separate prefix pack.
The action RoPE kernel updates the NZ operand's 50
suffix rows each step. Full inference writes the suffix only to NZ when
using packed PV. Caller-visible and diagnostic paths retain ND suffix
writes. Set `APXINF_910B_SMALL_MQA_PACKED_VALUE=0` to use ND for
PV. Callers with exactly 1001 storage rows use the compact matrix
multiplies and pad-aware softmax.
Set `APXINF_910B_SMALL_MQA=0` to select FlashAttentionScore for this geometry.

## Ascend 950 gated delta recurrence

`l3::ops::linear_attention::GatedDeltaRule` is available with
`950-bf16`. It resolves CANN's `aclnnChunkGatedDeltaRule` during
preparation and returns an unsupported-operator error if either symbol
is missing. The admitted layout is one fixed-length sequence with
16 key heads, 16 value heads and width 128. Query and key are L2-normalized
before submission. Query, key, value and result are BF16 TND. Beta is BF16
and log-decay is FP32, with both shaped `[tokens, 16]`.

Preparation uploads the fixed length and allocates separate zero initial
state and final-state scratch. Submit all uses on the bound context's
stream. Warm the real call under its execution session before capture.
Keep the profile, session and bound tensors alive through queued work
and graph replay. This interface covers the recurrence. Causal convolution,
gate computation and the output normalization are separate operations.

## Ascend 950 explicit attention visibility

`l3::ops::attention::masked_attention` consumes contiguous BF16 BSND query,
key and value. Query and key lengths can differ. The query head count is a
multiple of the key/value head count. `AttentionVisibility` uploads a
`[batch, 1, query, key]` visibility matrix with at least one visible key per
query. CANN mask encoding is internal. Update the fixed mask buffer between
synchronized requests to preserve the captured address. A single mask is
shared across query heads.

`l3::ops::gemm::gemm_bias_before_rounding` selects the 950 fused provider for
a projection whose bias must be applied before the BF16 writeback.

### Ascend 910 recurrence baseline

The 910 provider exposes the same `GatedDeltaRule` operand shapes as the
950 provider. It uses a device-side sequential recurrence built from ACLNN
operators with FP32 scratch and BF16 input/output. Callers supply normalized
Q/K and log decay. The initial state is a private zero tensor. This baseline
needs on-device validation and has no measured performance claim. The 910
standard provider also exposes typed masked attention and uses ND `aclnnAddmm`
for its bias-before-rounding projection.


### Fixed TND KV row writes on the standard 910 provider

`ops::cache::write_rows` writes a contiguous sequence into a caller-owned
TND device tensor at a declared row offset. The source and destination have
the same dtype and head geometry, and the target interval may not overlap
the source. The operator uses stream-ordered ACLNN InplaceCopy for both
prompt writes and action updates.
