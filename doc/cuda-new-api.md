# cuda-new Public API

> The complete public interface that `crates/apxinf-cuda-new` exposes to the model layer.
> Architecture: `doc/cuda-new-design.md`; mathematical contracts: `crates/apxinf-cuda-new/cuda-operator.md`.

This document lists only **what the model layer may call**: the public items of the
crate root and the `ops` module. The internals of `ffi`, `workspace`, and `graph` are
out of scope.

The mechanically discovered `src/ops` public-item inventory is available with:

```bash
python3 verification/checks/cuda_new_architecture.py --list
```

CI runs the same checker without `--list`. It rejects new L3 names that expose dtype,
layout, fixed shape, or implementation details; direct model calls into cuda-new FFI;
and CUDA `__global__` definitions under `native/adapters`. Existing naming debt is an
explicit, shrinking allowlist in the checker and must not grow during migration.

Contents:

1. Overview (§1)
2. Infrastructure: context / stream / buffer (§2)
3. Tunable operators: GEMM family, Attention family (§3)
4. Fixed operators: gdn / attn_ops / mlp / model / NVFP4 quantization (§4)
5. Sessions and graph capture (§5)
6. Build-time constants (§6)

---

## 1. Overview

```rust
use apxinf_cuda_new::{
    // §2 infrastructure
    CudaContext, CudaStream, CudaEvent, CudaBuffer, CudaDeviceAddress, HostMappedBuffer,
    PinnedRegion,
    // §5 sessions and graphs
    ExecutionSession, GraphWorkspace, PreparedPhase, CapturedGraph, capture,
    // §6 build-time constants: tell dependents whether an optional kernel was
    // compiled into this build, so the model layer can branch between the
    // specialized and generic paths (cfgs do not cross crate boundaries, hence
    // the pub const re-export)
    NVFP4_GEMM_SWIGLU, FA2_DECODE,
};
use apxinf_cuda_new::ops;   // all operators live under ops::
```

Only three calling shapes exist:

| Category | Shape | Synchronization |
|---|---|---|
| Tunable operators (§3) | `ops::gemm(ctx, Args)` — an Args struct + policy | synchronous under eager; enqueue-only under session/capture |
| Fixed operators (§4) | `ops::rms_norm(ctx, tensors, scalars…)` — flat parameters | asynchronous enqueue; the caller synchronizes |
| Host helpers (§4.6) | pure arithmetic / constant queries, no GPU | immediate |

All tensor parameters must live on the current `CudaContext` device, be contiguous
row-major, and output storage must not overlap read-only inputs.

---

## 2. Infrastructure

### 2.1 `CudaContext`

One per device; the first parameter of every operator call.

```rust
CudaContext::new(device_id: usize) -> Result<Self, String>
ctx.device_id() -> usize
ctx.stream() -> &CudaStream          // this context's work stream; operators enqueue on it
ctx.synchronize() -> Result<(), String>
```

### 2.2 `CudaStream`

```rust
CudaStream::new() -> Result<Self, String>
CudaStream::default_stream() -> Self
stream.synchronize() -> Result<(), String>
stream.handle() -> cudaStream_t
stream.device() -> usize
```

### 2.3 `CudaBuffer` — device memory

```rust
CudaBuffer::alloc(num_bytes, device) -> Result<Self, String>
CudaBuffer::alloc_zeros(num_bytes, device) -> Result<Self, String>
CudaBuffer::alloc_zeros_async(num_bytes, device, stream: &CudaStream) -> Result<Self, String>
buf.copy_from_host_on(src: &[u8], stream: &CudaStream) -> Result<(), String>
buf.copy_to_host(dst: &mut [u8]) / buf.copy_to_host_on(dst: &mut [u8], stream: &CudaStream)
buf.zero() / buf.zero_async(stream: &CudaStream)
buf.len() / buf.is_empty() / buf.device()
buf.address() -> CudaDeviceAddress
buf.view(byte_offset, len) -> Result<Self, String>        // zero-copy slice
CudaBuffer::from_tensor(&Tensor) -> Result<Self, String>  // borrows the Tensor's storage
buf.as_tensor(shape, dtype) -> Result<Tensor, String>
```

**Stream ordering and `copy_from_host` removal (breaking change):**
`CudaBuffer::copy_from_host` was removed because legacy default-stream (Stream 0)
`cudaMemcpy` does not order against ApxInf's `CUDA_STREAM_NON_BLOCKING` context
stream. Existing callers must migrate to stream-explicit APIs:

- Stream-ordered buffer upload: `buf.copy_from_host_on(bytes, ctx.stream())`
  (checks `stream.device() == buf.device()` and drains `stream` before returning
  so pageable host slices can be dropped immediately).
- Whole-tensor upload: `transfers::to_cuda` (one-time init),
  `transfers::to_cuda_on(ctx, tensor)`, or
  `transfers::copy_cpu_to_cuda_on(ctx, src, dst)`.
- Zero initialization vs. subsequent uploads/reads: never pair default-stream
  `alloc_zeros` or `zero()` with `copy_from_host_on(..., ctx.stream())` or
  kernels launched on `ctx.stream()`—waiting on `ctx.stream()` does not drain
  Stream 0, so a delayed default-stream memset can overwrite uploaded data. Use
  `alloc` when the upload overwrites the whole buffer, or
  `alloc_zeros_async(len, device, ctx.stream())` / `zero_async(ctx.stream())`
  when zero initialization must be ordered before same-stream writes or reads.
- Readback: use `copy_to_host_on(dst, ctx.stream())` for stream-ordered reads
  (or synchronize the producing stream/device before `copy_to_host`).

### 2.3a Copy streams, events and streamed weights

For models whose weights do not fit beside the rest of the pipeline and must pass through the
device once per request. Three pieces, all outside any graph:

```rust
CudaStream::new_on(device) -> Result<Self, String>          // a second, non-blocking stream
stream.record(&event) / stream.wait_for(&event)             // order work between two streams
CudaEvent::new(device) -> Result<Self, String>              // timing disabled

PinnedRegion::register(owner: Arc<dyn AsRef<[u8]> + Send + Sync>, device) -> Result<Self, String>
PinnedRegion::unregistered(owner, device) -> Self           // pageable fallback, same API
buf.copy_from_region_async(dst_offset, &region, src_offset, len, &stream)   // enqueue, no wait

ops::OutputMajorSlot::new(ctx, n, k) -> Result<Self>       // reusable W8A8 weight address
slot.weight / slot.layout                                   // logical [K, N] tensor + shared layout state
slot.fill(&region, offset, &stream)                         // checkpoint [N, K] bytes into the slot
```

`PinnedRegion::register` page-locks the owner's bytes (`cudaHostRegister`, read-only), so a copy from
a file map is a DMA from the page cache with no staging copy; dropping the region waits for the
device and unregisters. Registration pins host memory and may be refused by the driver or the
container limit: callers fall back to `unregistered`, which is correct but about 3x slower. The
owner must not change while registered (a read-only file map satisfies this).

An `OutputMajorSlot` is filled in place for the next weight of the same shape. Executions bind the
slot's address, so a prepared GEMM or a captured graph reads whatever the slot holds when it runs;
order a fill before its readers with an event and do not refill until the readers have completed.
On a device with no output-major candidate for this K/N the slot is canonical `[K, N]` and each
fill transposes on the host first (`is_direct()` reports which). A copy stream that runs one weight
ahead of the compute stream, with two slot sets used alternately, overlaps transfer and compute.

### 2.4 `HostMappedBuffer` — fixed-address host-mapped memory

The carrier for a CUDA Graph's "runtime-mutable parameters" (design doc §5.6). The CPU
writes, the kernel reads; the address never changes after capture.

```rust
HostMappedBuffer::alloc(len, device) -> Result<Self, String>
hmb.write_u32(v) / hmb.write_u32s(&[u32])
hmb.address() -> CudaDeviceAddress
hmb.address_at(byte_offset, len) -> Result<CudaDeviceAddress, String>
hmb.len() / hmb.is_empty()
```

---

## 3. Tunable Operators

Multiple implementations, autotune selection, recipes persisted to disk (design doc
§2/§4). Every Args struct carries a `policy` field.

### 3.1 Policy

`GemmPolicy` and `AttentionPolicy` share the same fields (`GemmPolicy` adds
`accumulation_dtype`):

```rust
pub struct GemmPolicy {
    pub accumulation_dtype: DType,   // GEMM only; default F32, I32 for W8A8
    pub workspace_limit: usize,      // default 256 MiB
    pub online_tune: bool,           // default true: measure on first sight of a shape
    pub allow_fallback: bool,        // default true: fall back when no recipe is available
    pub graph_safe: bool,            // default true: accept only CUDA-Graph-safe candidates
    pub deterministic: bool,         // default false
    pub cache_dir: Option<String>,   // recipe directory; None = in-process cache only
}
```

### 3.2 GEMM family (8 semantics)

```rust
ops::gemm(ctx, GemmArgs) -> Result<()>                      // Y = alpha·A@B / output_scale
ops::gemm_bias(ctx, GemmBiasArgs { gemm, bias }) -> Result<()>
ops::gemm_bias_gelu(ctx, GemmBiasGeluArgs { gemm, bias }) -> Result<()>
ops::gemm_bias_residual(ctx, GemmBiasResidualArgs { gemm, bias, residual }) -> Result<()>
ops::gemm_geglu(ctx, GemmGegluArgs { gemm }) -> Result<()>  // B=[K,2N], gate/up halves
ops::gemm_swiglu(ctx, GemmSwiGluArgs { gemm }) -> Result<()> // paired gate/up layout
ops::gemm_gelu_exact(ctx, GemmArgs) -> Result<()>          // staged BF16 exact GELU
ops::gemm_relu_squared(ctx, GemmArgs) -> Result<()>        // staged BF16 squared ReLU
```

`GemmArgs` fields and constructors:

```rust
pub struct GemmArgs<'a> {
    pub a: &'a Tensor,               // [M, K] ([M, K/2] packed for NVFP4)
    pub b: &'a Tensor,               // [K, N] ([N, K/2] packed for NVFP4)
    pub out: &'a mut Tensor,         // [M, N] row-major
    pub quantization: GemmQuantization<'a>,
    pub weight_layout: GemmWeightLayout,
    pub alpha: f32,
    pub output_scale: f32,
    pub policy: GemmPolicy,
    pub weight_version: Option<WeightVersion>,
}

pub enum GemmNumerics {
    Default,
    LegacyCublas, // established BF16 reduction order; still selected by native dispatch
}

GemmArgs::new(a, b, out)                          // plain floating-point GEMM
GemmArgs::row_channel_quantized(a, row_scales, b, channel_scales, out)
    // FP8 versus INT8 and accumulation dtype are inferred from the operands
GemmArgs::block_quantized(a, a_block_scales, b, b_block_scales,
                          block_size, alpha, out)
args.with_immutable_weight(WeightVersion::new(v)) // asserts the weight is immutable,
                                                  // letting candidates cache a prepacked copy
```

`GemmWeightLayout` is `Kn` for canonical `[K,N]` weights, `OutputMajor` for
checkpoint `[N,K]` weights, or `GateUpPairs { pair_width }` for the
`gemm_swiglu` paired gate/up encoding. Layout is data interpretation in the
contract; provider padding and vectorization remain candidate-private.
`GemmPolicy::numerics` expresses a numerical compatibility requirement rather
than a provider name in the L3 function. `LegacyCublas` is accepted only for
unit-scale canonical BF16 `gemm`; native selection restricts that contract to
the matching cuBLAS candidate.

`GemmQuantization`: `None` / `Fp8UnitScale` / `Fp8 { row_scales, channel_scales }` /
`W8A8 { row_scales, channel_scales }` / `Nvfp4 { a_block_scales, b_block_scales, block_size }`.
Per-mode dtype and shape constraints are in `cuda-operator.md`.

### 3.3 Attention family (3 semantics)

```rust
ops::attention(ctx, AttentionArgs) -> Result<()>            // dense SDPA
ops::kv_cache_attention(ctx, KvCacheAttentionArgs) -> Result<()>
ops::segmented_attention(ctx, SegmentedAttentionArgs) -> Result<()>
```

Constructors and common modifiers:

```rust
pub enum AttentionMask { None, Causal }

AttentionArgs::new(query, key, value, out)        // Q=[B,Tq,Hq,D], K/V=[B,Tk,Hkv,D]; mask defaults to None
    .causal()                                     // mask: None → Causal

KvCacheAttentionArgs::new(query, key_cache, value_cache, out)
    .with_decode_meta(&meta)                      // dynamic decode: one graph covers every position
    .non_causal()
// remaining public fields: valid_key_tokens / query_start / mask / scale / policy

SegmentedAttentionArgs::new(query, key, value, out, offsets, host_offsets)
// numerics: Flexible (default), or StagedBf16 for explicit eager BF16 boundaries
// offsets: &CudaBuffer (U32 segment boundaries), host_offsets: &[u32] (same content on the host)
```

`AttentionNumerics::StagedBf16` is restricted to segmented BF16 self-attention.
The QK product rounds to BF16, scaling rounds again, softmax is computed in F32
and rounded to BF16, and the PV product accumulates in F32 before BF16 output.
Dot products use ordered BF16 pairs and round-to-odd F32 updates. Softmax uses
SLEEF F32 exp, a four-lane sum, then reciprocal multiplication.
Segments are independent; a prepared native implementation supports Graph replay
and can be selected with fallback disabled. This numerical contract does not
imply a model-level precision or throughput acceptance result.

`KvCacheDecodeMeta` — fixed-address metadata for CUDA Graph decode (design doc §5.6):

```rust
KvCacheDecodeMeta::new(device, key_capacity) -> Result<Self>
meta.update(valid_key_tokens, query_start) -> Result<()>    // call before each replay
```

---

## 4. Fixed Operators

Single implementation, direct enqueue, asynchronous return (design doc §3). Listed by
module.

### 4.1 `ops::` GDN linear attention (`gdn.rs`)

```rust
gdn_recurrent_step(ctx, state, q, k, v, decay, beta, output, k_heads)    // single-step decode recurrence
gdn_prefill(ctx, q, k, v, out, gate_log, beta, cu_seqlens, state, workspace,
            tokens, q_heads, v_heads, num_seqs, scale)                    // batched prefill scan
gdn_prepare_prefill(ctx, fused, q_out, k_out, v_out, g, alpha,
                    tokens, row_width, k_heads, v_heads, dim, epsilon)    // prefill input reordering
gdn_conv_prepare(ctx, input, weight, window, q_out, k_out, v_out, decay, alpha,
                 tokens, k_heads, v_heads, epsilon)
gdn_gated_norm(ctx, GdnGatedNormArgs {                                   // gated RMSNorm
    input,
    gate: GdnGate::Dense(gate)
        | GdnGate::Strided { tensor, column_offset, heads },
    weight, output,
    quantized: Option<GdnQuantizedOutput { tensor, input_scale }>,
    epsilon,
})
gdn_causal_conv_step(ctx, window, input, weight, output)                  // causal conv, one step
gdn_causal_conv_forward(ctx, input, weight, output, window, tokens, channels, kernel_width)
gdn_decay_and_beta(ctx, GdnDecayAndBetaArgs {                            // decay/beta preparation
    a, b, a_log, dt_bias, decay, beta,
})
gdn_l2_normalize_heads(ctx, data, epsilon)                                // per-head L2 norm of q/k
gdn_chunk_scan(ctx, GdnChunkScanArgs {                                    // reference scan
    input: GdnChunkScanInput::Split { q, k, v }
         | GdnChunkScanInput::Interleaved { fused, offsets },
    gate_log, beta, output, state, key_heads, chunk_size,
})
```

`gdn_gated_norm` infers single-step versus sequence execution from rank 2/3,
infers F16/BF16 input handling from the input Tensor, and selects the preserved
quantizing implementation only when `quantized` is present. `GdnGate::Dense`
binds a gate with the normalized input's logical shape;
`GdnGate::Strided` binds the planning layout where gate heads occupy a slice of
a wider row. The old `_seq`, `_seq_f16`, `_quantize`, and planning-specific
gated-RMS names are private L1 implementation details, not L3 APIs.

`gdn_decay_and_beta` infers recurrent-step versus sequence execution from rank 1/2.
`gdn_chunk_scan` expresses split and interleaved Q/K/V as one input-layout binding and
infers sequence length, row width, value heads and head dimension from its tensors.
The preserved `_seq` and `_interleaved` native launch details are not public L3 entries.

### 4.2 RoPE and attention companions

```rust
ops::rope::apply_precomputed(ctx, input, table, output)    // BF16 half-split, FP32 cosine/sine table
partial_rope(ctx, data, positions, rotary_width, theta)    // partial rotary embedding, in place
decode_rotation(ctx, DecodeRotationArgs { ... })           // one-token 1-D/multimodal rotation
decode_rope(ctx, DecodeRopeArgs::new(...))                 // rotate Q/K and append head-major K/V
split_qkv_vision(ctx, VisionQkvRopeArgs { ... })           // packed vision QKV + bias + 2-D RoPE
split_qkv_axial_rope(ctx, AxialRopeArgs { ... })           // caller-owned packed QKV split + axial RoPE
split_qkv_mrope_cache(ctx, MropeCacheArgs { ... })         // packed GQA split + mRoPE + token-major cache write
split_qkv_cache(ctx, QkvCacheRopeArgs { ... })             // Q/K norm + partial RoPE + token-major cache write
split_grouped_qkv(ctx, GroupedQkvRopeArgs { ... })         // group-major Q/G/K/V split + Q/K norm + partial RoPE
split_query_and_gate(ctx, fused, query, gate)              // q_proj output split
apply_output_gate(ctx, OutputGateArgs { ... })             // sigmoid output gate, source/numerics in the contract
```

`AxialRopeNumerics::StagedFp32` uses reciprocal positive-power frequencies,
separately rounded FP32 rotation products/sums and a final BF16 boundary.
`vision_position_staged` uses explicit FP32 four-tap interpolation and ordered
summation before BF16 output. These are opt-in numerical contracts; existing
rotation and interpolation entry points keep their previous defaults.

Precomputed BF16 half-split rotation uses compile-time indexing for H=16,
D=128 and the generic runtime-index path for other supported geometries. Both
preserve staged FP32 products/sums, BF16 rounding and exact in-place behavior;
this dispatch adds no workspace or model-visible contract.

Decode callers bind caller-owned Tensor views. The raw fixed-workspace
launchers are private to the RoPE family. `DecodeRopeArgs` preserves the
legacy head-major cache layout `[1, kv_heads, capacity, head_dim]`; scheduling
and dtype-specific native symbols are not exposed to models.

`OutputGateArgs::source` distinguishes a dense gate tensor from a gate embedded
in an interleaved projection row. `OutputGateNumerics::RoundedSigmoid` preserves
the Qwen-Drive checkpoint's BF16 rounding before multiplication; it is a
numerics field rather than a planning-specific entry point. Head-major backend
decode helpers live under crate-root `runtime::attention`, not `ops`.

`VisionQkvRopeArgs::rotation` selects either position IDs or a precomputed
rotation table as semantic input. The SM87 `[512, 16, 64]` vec2 launcher is an
internal candidate selected by the RoPE family; its shape, hardware gate, and
implementation name are not exposed to model callers.

`AxialRopeArgs::numerics` carries the established pre-rotation BF16 rounding
policy when a model requires it. `MropeCacheArgs` carries Q/KV head geometry,
three rotary sections, and the cache offset; the model does not call a fused
attention ABI or select the underlying fixed kernel.

### 4.3 Norm and related fixed building blocks

```rust
ops::norm::norm(ctx, NormArgs {
    input, output, kind,
    affine: Affine::Weight { weight, bias, offset }
          | Affine::Adaptive { style }
          | Affine::WeightedAdaptive { weight, scale, shift },
    quantized, numerics, eps,
})
ops::fused_add_norm(ctx, FusedAddNormArgs {
    input, residual,
    gate: None | Some(ResidualGate::PackedStyle(style))
               | Some(ResidualGate::UnitOffset(gate)),
    hidden, normalized, kind, affine, quantized, numerics, bias_order, eps,
})
ops::residual_add(ctx, ResidualAddArgs {
    input, residual, gate, hidden, bias_order, ..
})
swiglu(ctx, fused, output)                                 // fused=[.., 2N] → [.., N]
add_into(ctx, addend, accumulator)                         // accumulator += addend
elementwise::add(ctx, left, right, output)                 // caller-owned F32/F16/BF16 output
elementwise::mul(ctx, left, right, output)                 // caller-owned F32/BF16 output
elementwise::scale(ctx, input, output, factor)             // caller-owned F16/BF16 output
quantize_fp8_per_tensor(ctx, input, output, input_scale)
gemv(ctx, GemvArgs {                                       // M=1 projection
    weight, activation, output,
    block_scales: Option<GemvBlockScales {
        weight, activation, block_size,
    }),
    alpha,
})
```

The common norm family ABI uses Spec version 10. `operation`, `statistic`,
`affine`, `gate`, `quantization`, and `numerics` are independent fields; dtype
is inferred from the Tensor bindings. Weight-offset RMSNorm is selected with
`NormArgs::with_weight_offset()`. `NormNumerics::StableDecode` and
`NormNumerics::StablePlanning` preserve the established reduction and BF16
rounding orders without exposing a provider name. Weighted-adaptive affine,
unit-offset residual gating, and strided GDN gating likewise remain behind the
formal semantic entries; their exact kernels are private candidates/launchers,
not additional public functions. Input/output aliasing selects the preserved
head candidate without creating another public function.

Channel L2 normalization internally uses one warp per row for BF16 widths
96/192/384 when at least 1024 rows are present. It preserves the 256-thread
reduction tree and staged BF16 sqrt/clamp/divide/scale/weight arithmetic. Smaller
row counts and other widths keep the generic path; this does not change the
`ChannelL2NormArgs` / unified norm contract. The additive `channel_l2_norm_silu`
semantic accepts those same arguments and applies SiLU after rounding the
weighted normalization result to BF16. Its Norm operation is distinct from
plain normalization; both support exact input/output aliasing.

Plain weighted RMSNorm internally uses one warp per row for 128-column
FP16/BF16 inputs, with eight rows per block. Its reduction retains the four
32-element partial sums and the previous 256-thread combination order; exact
input/output aliasing is supported. Other widths and stable/fused/quantized
numerical contracts keep their existing dispatch. This is an implementation
choice behind `NormArgs`, not a new model-facing API.

`elementwise::add`, `elementwise::mul`, and `elementwise::scale` infer dtype
from their Tensor bindings. They do not allocate output storage; models and
backend adapters use `CudaContext::allocate_output` before invoking the
semantic operation. The former public raw decode add/mul wrappers have been
removed. Llama's fixed decode workspace exposes Tensor views over the same
buffers, preserving the existing kernels and launch parameters.

### 4.4 `ops::preprocess`

```rust
preprocess(ctx, PreprocessArgs {
    images, patches, lookup_table,
    spec: PreprocessSpec { layout, geometry, normalization },
})
pixel_shuffle_4(ctx, input, tokens_per_view)
```

`PatchGeometry` describes uniform images or heterogeneous rectangular frame
grids, including patch size, temporal patch size, and spatial merge size.
`PatchNormalization` selects unit-range, mean/std, or caller-supplied lookup
normalization. Input bytes are semantically RGB u8; output dtype is inferred
from `patches`. The three former implementation-shaped RGB entry points are
private dispatch targets and retain their original kernels and arithmetic.

### 4.5 `ops::` sampling and embedding

```rust
embedding_gather(ctx, table, ids, output)                  // embedding row gather
argmax(ctx, ArgmaxArgs::new(logits, index))                // index is a 1-element I32
argmax(ctx, ArgmaxArgs::new(logits, index).with_remap(remap))
                                                            // optional I32 token-id remap
softmax(ctx, input)                                        // [rows, cols] -> [rows, cols]
```

The logits dtype is inferred from the tensor. Unsupported dtypes are rejected by
the sampling family instead of selecting a dtype-named L3 entry point.

`softmax` is an unmasked row normalization for BF16 or F32 score matrices: it
reaches the preserved decode softmax with a single head and a full-width offset, so
no causal window is applied. The kernel recomputes each row's maximum and sum per
thread, which suits the narrow score matrices channel attention produces.

### 4.5a `ops::conv`

```rust
im2col(ctx, Im2colArgs { input, out, height, width, kernel, stride, padding })
depthwise_conv2d(ctx, DepthwiseConv2dArgs { input, weight, bias, out, height, width, kernel })
```

Both read and write token-major `[height * width, channels]` BF16 matrices.
`im2col` unfolds every kernel tap into `[out_h * out_w, channels * kh * kw]` in the
order `(c * kh + ky) * kw + kx`, with out-of-image taps read as zero; `out_h` and
`out_w` are derived from the arguments rather than supplied. `depthwise_conv2d` has
unit stride and `(kernel - 1) / 2` padding, weight `[channels, kh * kw]` and an
optional bias `[channels]`. Accumulation is FP32 in both.

### 4.6 `ops::` block quantization (`quantization/block.rs`)

Prepares packed operands and block scales for `GemmArgs::block_quantized` / block-quantized
`gemv`:

```rust
pack_block_scales(ctx, PackBlockScalesArgs {
    source, output, rows, k, block_size,
})
    // rewrites checkpoint row-major block scales into the kernel atom layout; once at load time

block_quantize(ctx, BlockQuantizationArgs::activation(
    activation, packed, scales, input_scale, block_size, layout,
))
block_quantize(ctx, BlockQuantizationArgs::rms_norm(
    input, norm_weight, packed, scales, epsilon, input_scale, block_size, layout,
))
block_quantize(ctx, BlockQuantizationArgs::swiglu(
    fused, packed, scales, input_scale, block_size, layout,
))

pub enum ScaleLayout { RowMajor, GemmAtom }   // which scale layout to emit: GEMV reads RowMajor, GEMM reads GemmAtom

gemm_swiglu(ctx, GemmSwiGluArgs::block_quantized(
    activation, activation_scales, weight, weight_scales,
    output, output_scales, alpha, input_global_scale,
    down_inverse_global_scale,
))
    // fixed NVFP4 GEMM+SwiGLU+requantize path; availability: §6 NVFP4_GEMM_SWIGLU
```

The concrete packed format is inferred from the tensors. NVFP4 remains the
private L2/native implementation name; it is not part of the public L3 function
name.

### 4.7 Host helpers (no GPU work)

```rust
ops::rotary_dim(head_dim, partial_rotary_factor) -> usize
ops::gdn_state_elements(v_heads, v_dim, k_dim) -> usize
ops::gdn_prefill_workspace_bytes(v_heads, num_seqs) -> usize
ops::decode_attention_workspace_bytes() -> usize
ops::block_scale_buffer_bytes(rows, k, block_size) -> Result<usize>
```

### 4.8 Fixed decode attention (`kv_cache_attention.rs`)

```rust
ops::decode_attention(ctx, query, key_cache, value_cache, output, workspace,
                      key_tokens, scale) -> Result<()>
```

Qwen3.8-specialized allocation-free FA2 decode (`[1,1,24,256]` query, BF16 caches).
Note: `key_tokens` is a scalar argument and **gets frozen into a captured graph** — any
path meant for CUDA Graph should use `kv_cache_attention + with_decode_meta` instead
(design doc §5.6). Availability: §6 `FA2_DECODE`.

### 4.9 FP32 one-dimensional convolution (`conv1d/vocoder`)

```rust
ops::vocoder_conv1d(ctx, VocoderConv1dArgs { input, weight, bias, out, stride, dilation,
    padding: Conv1dPadding::Zeros { before } | Replicate { before }, depthwise })
ops::conv_transpose1d(ctx, ConvTranspose1dArgs { input, weight, bias, out, stride,
    replicate_pad, crop_left, groups, scale })
ops::snake_beta(ctx, SnakeBetaArgs { input, alpha, beta, out })           // `out` may alias `input`
```

Contiguous `[batch, channels, time]` FP32 tensors, exact FP32 arithmetic (no TF32), direct
kernels. They exist for waveform decoders (MiniMax-H3's BigVGAN); contracts and the reference
checks are in `cuda-operator.md` ("FP32 one-dimensional convolution family"). They are distinct
from the channel-last `ops::conv1d` provider path, which serves `Conv1d`/`ConvTranspose1d`
for every supported dtype.

Geometry fields must fit a positive `i32` (larger values are rejected). Every derived index is
formed in 64-bit arithmetic inside the kernels, so all admitted shapes — `replicate_pad` up to
`i32::MAX`, `t * stride` or `j + crop_left` past `i32::MAX` — are served exactly.

### 4.10 `ops::` L2 weight prefetch side branch (`prefetch.rs`)

```rust
ops::l2_prefetch(ctx, &[&Tensor]) -> Result<L2PrefetchTicket>  // at most L2_PREFETCH_MAX_REGIONS tensors
ops::l2_prefetch_wait(ctx, ticket) -> Result<()>   // context stream waits for one fork (last 64 forks)
ops::l2_prefetch_join(ctx) -> Result<()>           // context stream waits for every fork
```

A fork records the context stream and, once the work enqueued so far completes, reads the
tensors' bytes into L2 on a per-device side stream (one 32-bit load per 32-byte sector:
the prefetch hint instructions leave almost nothing resident on Thor). The context stream does
not wait for side work until `l2_prefetch_join`; a graph capture must join every fork before
it ends. The branch only reads, so it changes timing and never results. Side kernels share SMs
with the main chain: few large CTAs (default 2 × 1024 threads; `APXINF_L2PF_CTAS`,
`APXINF_L2PF_THREADS`) interfere least. PI0.5 FP8 streams the action-expert GEMM weights (plus the layer's prefix K/V and
modulation) three GEMMs ahead, forking at the QKV and gate/up GEMMs of each layer, letting each
GEMM wait for its own prefetch and continuing across denoise steps; it joins after the last step
(`APXINF_PI05_L2PF_LEAD` / `_SLOTS` / `_WAIT` / `_EXTRAS` for experiments, `LEAD=0` disables).

---

## 5. Sessions and Graph Capture

Concepts and the two-pass mechanism are in design doc §5. The interface:

```rust
// session: handle cache + operator order + workspace arena
ExecutionSession::with_capacity(capacity_bytes, device) -> Result<Self>
ExecutionSession::with_virtual_capacity(capacity_bytes) -> Result<Self>   // no device memory
ExecutionSession::new(workspace: GraphWorkspace) -> Self
session.workspace() -> &GraphWorkspace

GraphWorkspace::new(capacity_bytes, device) -> Result<Self>
GraphWorkspace::new_virtual(capacity_bytes) -> Result<Self>  // synthetic addresses, measurement only
ws.allocate(bytes, device) -> Result<CudaBuffer>
ws.capacity() / ws.used() / ws.is_virtual()

// fixed-profile sizing: measure on the virtual arena, allocate the measured
// peak once, then run `operation` again on the real arena
session.prepare_right_sized(device, |session| prepare_with_session(session, forward))

// the two passes
ops::prepare_with_session(&session, || forward())   // prepare pass: may allocate/tune, records order
ops::with_session(&session, || forward())           // replay pass: cache hits only, verifies order, async enqueue

// capture (low level)
capture(ctx, || forward()) -> Result<CapturedGraph>
graph.replay() -> Result<()>

// recommended entry: two passes + capture packaged; the phase owns the graph
PreparedPhase::prepare_and_capture(ctx, session, || forward()) -> Result<PreparedPhase>
phase.replay() -> Result<()>
phase.session() -> &ExecutionSession
```

Usage constraints (violations are loud errors, never silent):

- The session and the forward pass must share one thread; nested sessions are not supported.
- During replay pass / capture, no operator call may appear that was absent from the
  prepare pass (cache misses and order mismatches are both errors).
- Capture requires fixed addresses for all inputs and outputs (scratch tensors +
  `HostMappedBuffer` metadata).
- `with_session` / `replay()` are asynchronous submissions; the caller invokes
  `ctx.synchronize()` at the outer boundary.
- A virtual arena is valid only for the measurement prepare inside
  `prepare_right_sized`; `with_session` and capture reject it. The measurement
  submits no device work, rejects device allocation, readback and host uploads
  into real device memory, and skips device-side fills. After sizing, every
  traversal must reproduce the measured allocation sizes, order and count.
  See [model execution wiring](model-execution-wiring.md).

---

## 6. Build-Time Constants

Two `pub const bool`s that carry build-time cfgs across the crate boundary so
dependents can branch:

| Constant | `true` means | When `false` |
|---|---|---|
| `NVFP4_GEMM_SWIGLU` | the SM110 native NVFP4 GEMM + SwiGLU implementation was compiled | `ops::gemm_swiglu` with `GemmSwiGluArgs::BlockQuantized` returns UNSUPPORTED; take the generic path |
| `FA2_DECODE` | the allocation-free FA2 decode kernel was compiled | `ops::decode_attention` returns UNSUPPORTED; use `kv_cache_attention` |

---

## Appendix: Typical Call Sequences

```rust
let ctx = CudaContext::new(0)?;

// eager: call directly; complete on return
ops::gemm(&ctx, GemmArgs::new(&a, &b, &mut out))?;

// graph one phase: prepare once + capture once, then replay every step
// (a fixed-profile runner sizes the arena with `prepare_right_sized` first)
let phase = PreparedPhase::prepare_and_capture(
    &ctx,
    ExecutionSession::with_capacity(64 << 20, ctx.device_id())?,
    || { mlp_forward(&ctx, &weights, &scratch); Ok(()) },
)?;
for _ in 0..num_tokens {
    phase.replay()?;          // asynchronous
    ctx.synchronize()?;
}

// dynamic decode attention: one graph covers every position
let meta = KvCacheDecodeMeta::new(ctx.device_id(), key_capacity)?;
// (at capture time)
let args = KvCacheAttentionArgs::new(&q, &k_cache, &v_cache, &mut out)
    .with_decode_meta(&meta);
ops::kv_cache_attention(&ctx, args)?;
// (before each replay)
meta.update(position + 1, position)?;
```

Aligned BF16 `embedding_gather` copies eight adjacent elements per thread when
row width is divisible by eight and the vector count fits uint32. Other widths,
BF16-aligned but not 16-byte-aligned views, and larger counts retain the scalar
path. Invalid IDs retain the existing clamp-to-row-zero behavior. The public
shape, allocation and Graph contracts are unchanged.

Grouped staged BF16 `fused_add_norm` accepts `ResidualGate::GroupedStyle`
and `Affine::GroupedAdaptive` together with `NormKind::Layer`. The gate and
normalization styles share group geometry but are separate mutable tensors.
Hidden and normalized outputs must be disjoint; each may exactly alias an
activation input. The backend preserves the two-stage BF16 gate/residual
rounding and grouped normalization semantics, with an aligned 2048-column
vectorized path and a general two-kernel fallback.


### Cosmos3-Edge operator coverage

`ops::gemm_relu_squared(ctx, GemmArgs)` computes an unquantized BF16
projection, rounds it to BF16, then computes squared ReLU and rounds again.
It admits unit alpha/output scale and no bias. An exact-shape SM110 CUTLASS
epilogue is offered to autotuning for `[1971,2048] @ [2048,9216]`; the baseline
cuBLAS plus staged activation remains available for other admitted shapes.
`PointwiseActivation::ReluSquared` provides the separate activation contract.

`ops::rope_apply_fractional_mrope_into` accepts caller-owned FP32 `[tokens,3]`
position storage and BF16 input/output, preserving fractional temporal IDs
without changing integer mRoPE callers. It performs no host upload or output
allocation. `ops::rgb_patch2x2` converts rectangular NHWC u8 RGB to BF16
`[frames,height/2,width/2,12]`, ordered `(color,patch-x,patch-y)`, with one final
BF16 rounding after FP32 normalization. Both are Graph-capturable with retained
input/output storage.

Attention offers the joint BF16 GQA geometry Q=1971/KV=2097, heads16/8,
dim128 to CUTLASS, and wide single-head dim640 to the existing BF16 provider.
Causal volume lowering vectorizes 160/320/640 channels; channel-L2 normalization
uses aligned warp kernels at these widths while retaining staged BF16 rounding
(the FP32 reduction order differs). Aligned 2048-column fused residual/RMSNorm
uses packed eight-element loads/stores while retaining the original reduction
tree. Geometry and alignment misses continue through existing generic paths.

The BF16 plain `1971x2048x9216` GEMM offers CUDA13 cuBLASLt split-K2/4/8
configurations during autotuning. These additions offer candidates; they do not
replace a persisted recipe or establish an end-to-end latency claim.

### Explicit vision numerical contracts

Vision numerical primitives preserve explicit arithmetic without changing the
family defaults. `GemmNumerics::PairwiseBf16Odd` admits only unit-scale BF16
output-major GEMM+bias, F32 accumulation and even K. `NormNumerics::Welford4F32`
admits plain BF16 weighted LayerNorm with width divisible by eight, at most
32768, and explicit four-lane Welford/FMA order. `PointwiseActivation::GeluTanhExp2`
is an unbiased BF16 tanh GELU with staged exp2 table/polynomial arithmetic.
These narrow contracts support caller-owned outputs and Graph replay.
`transpose_pad_channels` transforms BF16 `[B,C,S]` to `[B,S,Cp]` with zero
padding for `Cp >= C`, rejecting overlapping input/output storage.

GELU tanh-exp2 uses additive pointwise activation ABI value11; existing Mish5 through squared-ReLU10 retain their encodings. The ordered-pair GEMM baseline has custom implementation2, independent of weight-only implementation1. The existing default fallback identities are unchanged. These strict numerical policies require an exact prepared recipe or online tuning; they never fall back to different arithmetic.
