//! MLP building blocks: RMSNorm, SwiGLU and residual addition.
//!
//! These have a single implementation each and nothing to select between, so
//! they are direct entry points rather than registry-backed operators
//! (`doc/adding-new-kernels.md` section 6).

use apxinf_core::{DType, Result, Tensor};

use crate::ffi::abi::{mlp as abi, status};
use crate::ops::gemm::contracts::{invalid, tensor_storage};
use crate::CudaContext;

/// `y[r,c] = x[r,c] / sqrt(mean(x[r,:]^2) + epsilon) * (1 + weight[c])`
///
/// The reduction and zero-centered affine run in f32 regardless of the BF16
/// storage. FP16 additionally rounds the normalized value and `(1 + weight)`
/// to FP16 before their product and final output rounding. The fixed vector
/// specialization preserves the original FP32 reduction order and these stages.
/// This is the Qwen3.5/Qwen3.8 checkpoint convention; callers with a
/// conventional RMSNorm checkpoint must convert its multiplicative weight to
/// a delta before calling this operator.
pub fn rms_norm(
    ctx: &CudaContext,
    input: &Tensor,
    weight: &Tensor,
    output: &Tensor,
    epsilon: f32,
) -> Result<()> {
    let storage = storage_dtype(input)?;
    let dims = input.shape().dims().to_vec();
    if dims.len() != 2 {
        return Err(invalid("RMSNorm requires a rank-2 tensor"));
    }
    let (rows, width) = (dims[0], dims[1]);
    let input_buffer = tensor_storage(ctx, input, storage, &dims)?;
    let weight_buffer = tensor_storage(ctx, weight, storage, &[width])?;
    let output_buffer = tensor_storage(ctx, output, storage, &dims)?;
    unsafe {
        status::check((if storage == DType::F16 {
            abi::apxinf_new_rms_norm_bf16_storage_f16
        } else {
            abi::apxinf_new_rms_norm_bf16
        })(
            input_buffer.ptr(),
            weight_buffer.ptr(),
            output_buffer.ptr(),
            rows as i64,
            width as i64,
            epsilon,
            ctx.stream().handle(),
        ))
    }
}
/// Round the sum into the residual storage, then normalize that rounded row.
/// Supports width 2048 with 4096 rows, plus arbitrary positive FP16 rows.
pub fn add_rms_norm_prefill(
    ctx: &CudaContext,
    addend: &Tensor,
    residual: &Tensor,
    weight: &Tensor,
    normalized: &Tensor,
    epsilon: f32,
) -> Result<()> {
    let storage = storage_dtype(addend)?;
    let dims = addend.shape().dims();
    if dims.len() != 2
        || dims[1] != 2048
        || dims[0] == 0
        || dims[0] > i32::MAX as usize
        || !(dims[0] == 4096 || storage == DType::F16)
    {
        return Err(invalid(
            "residual RMSNorm requires [4096,2048], or FP16 [rows,2048]",
        ));
    }
    let rows = dims[0];
    let addend = tensor_storage(ctx, addend, storage, &dims)?;
    let residual = tensor_storage(ctx, residual, storage, &dims)?;
    let weight = tensor_storage(ctx, weight, storage, &[dims[1]])?;
    let normalized = tensor_storage(ctx, normalized, storage, &dims)?;
    let stream = ctx.stream().handle();
    crate::workspace::validate_capture_target(ctx.device_id(), stream as usize)?;
    unsafe {
        if storage == DType::F16 && rows != 4096 {
            return status::check(abi::apxinf_new_add_rms_norm_rows_storage_f16(
                addend.ptr(),
                residual.ptr(),
                weight.ptr(),
                normalized.ptr(),
                rows as i64,
                epsilon,
                stream,
            ));
        }
        status::check((if storage == DType::F16 {
            abi::apxinf_new_add_rms_norm_bf16_storage_f16
        } else {
            abi::apxinf_new_add_rms_norm_bf16
        })(
            addend.ptr(),
            residual.ptr(),
            weight.ptr(),
            normalized.ptr(),
            epsilon,
            stream,
        ))
    }
}

/// `y[r,c] = silu(fused[r,c]) * fused[r,width+c]`
///
/// `fused` is `[rows, 2*width]` with gate first, the layout one fused gate/up
/// GEMM produces. This is SwiGLU; `gemm_geglu` computes the GELU variant and
/// is not interchangeable.
pub fn swiglu(ctx: &CudaContext, fused: &Tensor, output: &Tensor) -> Result<()> {
    swiglu_impl(ctx, fused, output, false)
}

/// SwiGLU over independent contiguous `[rows, width]` gate and up matrices.
///
/// This preserves [`swiglu`]'s BF16 rounding order while allowing independent
/// projections to share a scratch allocation without row interleaving.
pub fn swiglu_split(ctx: &CudaContext, gate: &Tensor, up: &Tensor, output: &Tensor) -> Result<()> {
    let storage = storage_dtype(gate)?;
    let gate_dims = gate.shape().dims().to_vec();
    let up_dims = up.shape().dims().to_vec();
    let output_dims = output.shape().dims().to_vec();
    if gate_dims.len() != 2 || gate_dims != up_dims || gate_dims != output_dims {
        return Err(invalid(
            "split-input SwiGLU requires matching rank-2 tensors",
        ));
    }
    let gate_buffer = tensor_storage(ctx, gate, storage, &gate_dims)?;
    let up_buffer = tensor_storage(ctx, up, storage, &up_dims)?;
    let output_buffer = tensor_storage(ctx, output, storage, &output_dims)?;
    unsafe {
        status::check((if storage == DType::F16 {
            abi::apxinf_swiglu_split_bf16_storage_f16
        } else {
            abi::apxinf_swiglu_split_bf16
        })(
            gate_buffer.ptr(),
            up_buffer.ptr(),
            output_buffer.ptr(),
            output_dims[0] as i64,
            output_dims[1] as i64,
            ctx.stream().handle(),
        ))
    }
}

/// Qwen3.5 MTP SwiGLU order: `bf16(silu(bf16(gate)) * bf16(up))`.
///
/// Unlike [`swiglu`], the SiLU result is not materialized in BF16 before the
/// multiply. This preserves the operation order of the original fused MTP
/// kernel when its projections are moved to grouped/GEMM implementations.
pub fn swiglu_round_product(ctx: &CudaContext, fused: &Tensor, output: &Tensor) -> Result<()> {
    swiglu_impl(ctx, fused, output, true)
}

fn swiglu_impl(
    ctx: &CudaContext,
    fused: &Tensor,
    output: &Tensor,
    round_product_only: bool,
) -> Result<()> {
    let storage = storage_dtype(fused)?;
    let fused_dims = fused.shape().dims().to_vec();
    let output_dims = output.shape().dims().to_vec();
    if fused_dims.len() != 2 || output_dims.len() != 2 {
        return Err(invalid("SwiGLU requires rank-2 tensors"));
    }
    if fused_dims[0] != output_dims[0] || fused_dims[1] != output_dims[1] * 2 {
        return Err(invalid(
            "SwiGLU input must be [rows, 2*width] for an output of [rows, width]",
        ));
    }
    let fused_buffer = tensor_storage(ctx, fused, storage, &fused_dims)?;
    let output_buffer = tensor_storage(ctx, output, storage, &output_dims)?;
    let launch = if round_product_only {
        if storage == DType::F16 {
            abi::apxinf_swiglu_bf16_round_product_storage_f16
        } else {
            abi::apxinf_swiglu_bf16_round_product
        }
    } else {
        if storage == DType::F16 {
            abi::apxinf_swiglu_bf16_storage_f16
        } else {
            abi::apxinf_swiglu_bf16
        }
    };
    unsafe {
        status::check(launch(
            fused_buffer.ptr(),
            output_buffer.ptr(),
            output_dims[0] as i64,
            output_dims[1] as i64,
            ctx.stream().handle(),
        ))
    }
}
/// `accumulator += addend`, elementwise. Residual connections.
pub fn add_into(ctx: &CudaContext, addend: &Tensor, accumulator: &Tensor) -> Result<()> {
    let storage = storage_dtype(addend)?;
    let dims = addend.shape().dims().to_vec();
    if dims != accumulator.shape().dims() {
        return Err(invalid("residual add requires matching shapes"));
    }
    let addend_buffer = tensor_storage(ctx, addend, storage, &dims)?;
    let accumulator_buffer = tensor_storage(ctx, accumulator, storage, &dims)?;
    unsafe {
        status::check((if storage == DType::F16 {
            abi::apxinf_new_add_bf16_storage_f16
        } else {
            abi::apxinf_new_add_bf16
        })(
            addend_buffer.ptr(),
            accumulator_buffer.ptr(),
            dims.iter().product::<usize>() as i64,
            ctx.stream().handle(),
        ))
    }
}

/// Single-token BF16 projection with canonical `weight=[K,N]` storage.
///
/// The fixed per-column reduction order makes this path bitwise stable across
/// eager execution and CUDA Graph replay.
pub fn dense_gemv(
    ctx: &CudaContext,
    activation: &Tensor,
    weight: &Tensor,
    output: &Tensor,
) -> Result<()> {
    let storage = storage_dtype(activation)?;
    let weight_dims = weight.shape().dims().to_vec();
    if weight_dims.len() != 2 {
        return Err(invalid("BF16 GEMV weight must be [K, N]"));
    }
    let (k, n) = (weight_dims[0], weight_dims[1]);
    let activation_dims = activation.shape().dims().to_vec();
    if activation_dims.iter().product::<usize>() != k {
        return Err(invalid("BF16 GEMV activation must hold K elements"));
    }
    let output_dims = output.shape().dims().to_vec();
    if output_dims.iter().product::<usize>() != n {
        return Err(invalid("BF16 GEMV output must hold N elements"));
    }
    let activation_buffer = tensor_storage(ctx, activation, storage, &activation_dims)?;
    let weight_buffer = tensor_storage(ctx, weight, storage, &weight_dims)?;
    let output_buffer = tensor_storage(ctx, output, storage, &output_dims)?;
    unsafe {
        status::check((if storage == DType::F16 {
            abi::apxinf_bf16_gemv_storage_f16
        } else {
            abi::apxinf_bf16_gemv
        })(
            activation_buffer.ptr(),
            weight_buffer.ptr(),
            output_buffer.ptr(),
            n as i64,
            k as i64,
            ctx.stream().handle(),
        ))
    }
}

/// Quantize BF16 to E4M3 against a single per-tensor scale.
///
/// The FP8 projections in a ModelOpt checkpoint carry scalar `weight_scale`
/// and `input_scale`, not the `[M]`/`[N]` vectors [`GemmQuantization::Fp8`]
/// expects. Quantizing here against `input_scale` lets the projection run as
/// `Fp8UnitScale` with `alpha = weight_scale * input_scale`, so attention and
/// GDN need no new quantization contract.
pub fn quantize_activation_per_tensor(
    ctx: &CudaContext,
    input: &Tensor,
    output: &Tensor,
    input_scale: f32,
) -> Result<()> {
    let storage = storage_dtype(input)?;
    let dims = input.shape().dims().to_vec();
    if dims != output.shape().dims() {
        return Err(invalid("FP8 quantization requires matching shapes"));
    }
    if !(input_scale > 0.0) || !input_scale.is_finite() {
        return Err(invalid("FP8 input_scale must be finite and positive"));
    }
    let source = tensor_storage(ctx, input, storage, &dims)?;
    let destination = tensor_storage(ctx, output, DType::F8E4M3, &dims)?;
    unsafe {
        status::check((if storage == DType::F16 {
            abi::apxinf_quantize_fp8_per_tensor_storage_f16
        } else {
            abi::apxinf_quantize_fp8_per_tensor
        })(
            source.ptr(),
            destination.ptr(),
            dims.iter().product::<usize>() as i64,
            input_scale,
            ctx.stream().handle(),
        ))
    }
}

/// FP8 projection(s): `y[r,n] = alpha * sum_k weight[n,k] * a[r,k]`.
///
/// Weight is checkpoint-order `[N,K]`, with K divisible by16. The original
/// single-vector storage shapes remain supported. Batched input `[M,K]` and
/// BF16 or FP16 output `[M,N]` admit 2..4 independent rows with disjoint output storage.
/// Each row uses the scalar FP32 accumulation and warp-reduction order. This
/// fixed primitive has no allocation, autotuning or persistent resources.
pub fn scaled_gemv(
    ctx: &CudaContext,
    weight: &Tensor,
    activation: &Tensor,
    output: &Tensor,
    alpha: f32,
) -> Result<()> {
    let storage = storage_dtype(output)?;
    let weight_dims = weight.shape().dims().to_vec();
    if weight_dims.len() != 2 || weight_dims.contains(&0) {
        return Err(invalid("FP8 GEMV weight must be nonempty [N,K]"));
    }
    let (n, k) = (weight_dims[0], weight_dims[1]);
    if k % 16 != 0 || n > i32::MAX as usize || k > i32::MAX as usize {
        return Err(invalid("FP8 GEMV requires K divisible by16 and native integer extents"));
    }
    let weight_buffer = tensor_storage(ctx, weight, DType::F8E4M3, &weight_dims)?;
    let activation_dims = activation.shape().dims().to_vec();
    let elements = activation_dims.iter().product::<usize>();
    if k == 0 || elements % k != 0 || elements == 0 {
        return Err(invalid("FP8 projection row size is invalid"));
    }
    let rows = elements / k;
    if rows > 1 && (rows > 4 || activation_dims != vec![rows, k]) {
        return Err(invalid(
            "small-row FP8 projection supports only [2..4,K]",
        ));
    }
    if rows == 1 && elements != k {
        return Err(invalid("FP8 GEMV activation must hold K elements"));
    }
    let activation_buffer = tensor_storage(ctx, activation, DType::F8E4M3, &activation_dims)?;
    let output_dims = output.shape().dims().to_vec();
    if output_dims.iter().product::<usize>() != rows * n
        || (rows > 1 && output_dims != vec![rows, n])
    {
        return Err(invalid("FP8 GEMV output must hold N elements"));
    }
    let output_buffer = tensor_storage(ctx, output, storage, &output_dims)?;
    if rows > 1 {
        let op = output_buffer.ptr() as usize;
        for input in [&activation_buffer, &weight_buffer] {
            let p = input.ptr() as usize;
            if op < p.saturating_add(input.len()) && p < op.saturating_add(output_buffer.len()) {
                return Err(invalid("small-row FP8 projection output overlaps input"));
            }
        }
        if (weight_buffer.ptr() as usize) % 16 != 0 || (activation_buffer.ptr() as usize) % 16 != 0
        {
            return Err(invalid("small-row FP8 projection requires aligned inputs"));
        }
        crate::workspace::validate_capture_target(ctx.device_id(), ctx.stream().handle() as usize)?;
        return unsafe {
            status::check((if storage == DType::F16 {
                abi::apxinf_fp8_gemv_rows_f16
            } else {
                abi::apxinf_fp8_gemv_rows_bf16
            })(
                weight_buffer.ptr(),
                activation_buffer.ptr(),
                output_buffer.ptr(),
                rows as i64,
                n as i64,
                k as i64,
                alpha,
                ctx.stream().handle(),
            ))
        };
    }
    unsafe {
        status::check((if storage == DType::F16 {
            abi::apxinf_fp8_gemv_storage_f16
        } else {
            abi::apxinf_fp8_gemv
        })(
            weight_buffer.ptr(),
            activation_buffer.ptr(),
            output_buffer.ptr(),
            n as i64,
            k as i64,
            alpha,
            ctx.stream().handle(),
        ))
    }
}

/// Two FP8 projections sharing one activation, with independent alpha factors.
/// The measured fixed profile is A=[4,2048], W0=[8192,2048], W1=[4096,2048],
/// and FP16 outputs [4,8192]/[4,4096]. Arithmetic retains scalar FMA order.
/// Writable bindings must be disjoint; this operation allocates no workspace.
pub fn scaled_gemv_pair(
    ctx: &CudaContext,
    weights: [&Tensor; 2],
    activation: &Tensor,
    outputs: [&Tensor; 2],
    alphas: [f32; 2],
) -> Result<()> {
    let w0 = tensor_storage(ctx, weights[0], DType::F8E4M3, &[8192, 2048])?;
    let w1 = tensor_storage(ctx, weights[1], DType::F8E4M3, &[4096, 2048])?;
    let a = tensor_storage(ctx, activation, DType::F8E4M3, &[4, 2048])?;
    let o0 = tensor_storage(ctx, outputs[0], DType::F16, &[4, 8192])?;
    let o1 = tensor_storage(ctx, outputs[1], DType::F16, &[4, 4096])?;
    let stream = ctx.stream().handle();
    crate::workspace::validate_capture_target(ctx.device_id(), stream as usize)?;
    unsafe {
        status::check(abi::apxinf_fp8_gemv_pair_rows_f16(
            w0.ptr(),
            w1.ptr(),
            a.ptr(),
            o0.ptr(),
            o1.ptr(),
            alphas[0],
            alphas[1],
            stream,
        ))
    }
}

/// Three FP8 projections sharing A=[4,2048], with independent alpha factors.
/// Fixed weights are [8192,2048]/[512,2048]/[512,2048] and FP16 outputs are
/// [4,8192]/[4,512]/[4,512]. Keeps scalar FMA order, with disjoint writes and
/// no workspace allocation. Callers retain the shared activation binding.
pub fn scaled_gemv_triple(
    ctx: &CudaContext,
    weights: [&Tensor; 3],
    activation: &Tensor,
    outputs: [&Tensor; 3],
    alphas: [f32; 3],
) -> Result<()> {
    let w0 = tensor_storage(ctx, weights[0], DType::F8E4M3, &[8192, 2048])?;
    let w1 = tensor_storage(ctx, weights[1], DType::F8E4M3, &[512, 2048])?;
    let w2 = tensor_storage(ctx, weights[2], DType::F8E4M3, &[512, 2048])?;
    let a = tensor_storage(ctx, activation, DType::F8E4M3, &[4, 2048])?;
    let o0 = tensor_storage(ctx, outputs[0], DType::F16, &[4, 8192])?;
    let o1 = tensor_storage(ctx, outputs[1], DType::F16, &[4, 512])?;
    let o2 = tensor_storage(ctx, outputs[2], DType::F16, &[4, 512])?;
    let stream = ctx.stream().handle();
    crate::workspace::validate_capture_target(ctx.device_id(), stream as usize)?;
    unsafe {
        status::check(abi::apxinf_fp8_gemv_triple_rows_f16(
            w0.ptr(),
            w1.ptr(),
            w2.ptr(),
            a.ptr(),
            o0.ptr(),
            o1.ptr(),
            o2.ptr(),
            alphas[0],
            alphas[1],
            alphas[2],
            stream,
        ))
    }
}

/// Single-token NVFP4 projection.
///
/// Scales are plain row-major `[rows, K/16]` — the layout a checkpoint stores.
/// The CUTLASS atom layout exists for the tcgen05 MMA; a GEMV indexes scales
/// directly, so a decode-only path needs no relayout.
#[allow(clippy::too_many_arguments)]
pub fn block_quantized_gemv(
    ctx: &CudaContext,
    weight: &Tensor,
    weight_scales: &Tensor,
    activation: &Tensor,
    activation_scales: &Tensor,
    output: &Tensor,
    alpha: f32,
) -> Result<()> {
    let storage = storage_dtype(output)?;
    let weight_dims = weight.shape().dims().to_vec();
    if weight_dims.len() != 2 {
        return Err(invalid("NVFP4 GEMV weight must be [N, K/2]"));
    }
    let (n, k) = (weight_dims[0], weight_dims[1] * 2);
    let weight_buffer = tensor_storage(ctx, weight, DType::E2M1Pair, &weight_dims)?;
    let weight_scale_dims = weight_scales.shape().dims().to_vec();
    let weight_scale_buffer =
        tensor_storage(ctx, weight_scales, DType::F8E4M3, &weight_scale_dims)?;
    if weight_scale_buffer.len() < n * k / 16 {
        return Err(invalid("NVFP4 GEMV weight scales must hold N*K/16 entries"));
    }
    let activation_dims = activation.shape().dims().to_vec();
    let activation_buffer = tensor_storage(ctx, activation, DType::E2M1Pair, &activation_dims)?;
    if activation_buffer.len() < k / 2 {
        return Err(invalid("NVFP4 GEMV activation must hold K/2 bytes"));
    }
    let activation_scale_dims = activation_scales.shape().dims().to_vec();
    let activation_scale_buffer = tensor_storage(
        ctx,
        activation_scales,
        DType::F8E4M3,
        &activation_scale_dims,
    )?;
    if activation_scale_buffer.len() < k / 16 {
        return Err(invalid(
            "NVFP4 GEMV activation scales must hold K/16 entries",
        ));
    }
    let output_dims = output.shape().dims().to_vec();
    if output_dims.iter().product::<usize>() != n {
        return Err(invalid("NVFP4 GEMV output must hold N elements"));
    }
    let output_buffer = tensor_storage(ctx, output, storage, &output_dims)?;
    unsafe {
        status::check((if storage == DType::F16 {
            abi::apxinf_nvfp4_gemv_storage_f16
        } else {
            abi::apxinf_nvfp4_gemv
        })(
            weight_buffer.ptr(),
            weight_scale_buffer.ptr(),
            activation_buffer.ptr(),
            activation_scale_buffer.ptr(),
            output_buffer.ptr(),
            n as i64,
            k as i64,
            alpha,
            ctx.stream().handle(),
        ))
    }
}

/// TensorRT-Edge-LLM weight-only NVFP4 GEMV for 1, 2, 3, 4, 8, or 16 BF16 rows.
///
/// `qweights` and `block_scales` use `BLACKWELL_N128_K64_V1` storage:
/// `[N/128, K/64, 128, 32]` packed FP4 bytes and
/// `[N/128, K/64, 128, 4]` raw E4M3 bytes. `global_scale` is one F32 value.
pub fn block_quantized_weight_gemv(
    ctx: &CudaContext,
    activation: &Tensor,
    qweights: &Tensor,
    block_scales: &Tensor,
    global_scale: &Tensor,
    output: &Tensor,
) -> Result<()> {
    let storage = storage_dtype(activation)?;
    let q_dims = qweights.shape().dims().to_vec();
    if q_dims.len() != 4 || q_dims[2..] != [128, 32] {
        return Err(invalid("NVFP4-A16 qweights must be [N/128, K/64, 128, 32]"));
    }
    let n = q_dims[0]
        .checked_mul(128)
        .filter(|n| *n > 0 && i32::try_from(*n).is_ok())
        .ok_or_else(|| invalid("NVFP4-A16 N extent overflow"))?;
    let k = q_dims[1]
        .checked_mul(64)
        .filter(|k| *k > 0 && i32::try_from(*k).is_ok())
        .ok_or_else(|| invalid("NVFP4-A16 K extent overflow"))?;
    let scale_dims = block_scales.shape().dims().to_vec();
    if scale_dims != [q_dims[0], q_dims[1], 128, 4] {
        return Err(invalid("NVFP4-A16 scales must be [N/128, K/64, 128, 4]"));
    }
    let activation_dims = activation.shape().dims().to_vec();
    if activation_dims.len() != 2 || activation_dims[1] != k {
        return Err(invalid("NVFP4-A16 activation must be [M,K] BF16"));
    }
    let rows = activation_dims[0];
    if !matches!(rows, 1 | 2 | 3 | 4 | 8 | 16) {
        return Err(invalid("NVFP4-A16 row count must be one of 1,2,3,4,8,16"));
    }
    let output_dims = output.shape().dims().to_vec();
    if output_dims != [rows, n] {
        return Err(invalid("NVFP4-A16 output must be [M,N] BF16"));
    }
    let activation_buffer = tensor_storage(ctx, activation, storage, &activation_dims)?;
    let qweight_buffer = tensor_storage(ctx, qweights, DType::E2M1Pair, &q_dims)?;
    let scale_buffer = tensor_storage(ctx, block_scales, DType::F8E4M3, &scale_dims)?;
    let global_buffer = tensor_storage(ctx, global_scale, DType::F32, &[1])?;
    let output_buffer = tensor_storage(ctx, output, storage, &output_dims)?;
    let output_start = output_buffer.ptr() as usize;
    let output_end = output_start.saturating_add(output_buffer.len());
    for source in [
        &activation_buffer,
        &qweight_buffer,
        &scale_buffer,
        &global_buffer,
    ] {
        let start = source.ptr() as usize;
        if output_start < start.saturating_add(source.len()) && start < output_end {
            return Err(invalid(
                "NVFP4-A16 output must not overlap any input binding",
            ));
        }
    }
    unsafe {
        status::check((if storage == DType::F16 {
            abi::apxinf_nvfp4_a16_blackwell_gemv_storage_f16
        } else {
            abi::apxinf_nvfp4_a16_blackwell_gemv
        })(
            activation_buffer.ptr(),
            qweight_buffer.ptr(),
            scale_buffer.ptr(),
            global_buffer.ptr(),
            output_buffer.ptr(),
            n as i64,
            k as i64,
            rows as i64,
            ctx.stream().handle(),
        ))
    }
}

/// Validate the two supported transformer storage precisions.
pub(crate) fn storage_dtype(tensor: &Tensor) -> Result<DType> {
    match tensor.dtype() {
        DType::BF16 | DType::F16 => Ok(tensor.dtype()),
        _ => Err(invalid("transformer storage requires BF16 or F16")),
    }
}

/// Quantize one split FP16 SwiGLU row, including all GemmAtom scale padding.
/// Both SiLU and product round through FP16 exactly as `swiglu_split` does.
pub fn swiglu_split_quantize_decode(
    ctx: &CudaContext,
    gate: &Tensor,
    up: &Tensor,
    packed: &Tensor,
    scales: &Tensor,
    input_scale: f32,
) -> Result<()> {
    let dims = gate.shape().dims();
    if dims.len() != 2 || dims[0] != 1 || dims[1] == 0 || dims[1] > 512
        || dims[1] % 16 != 0 || !input_scale.is_finite() || input_scale <= 0.0
    {
        return Err(invalid("single-row SwiGLU NVFP4 shape/scale mismatch"));
    }
    let width = dims[1];
    let gate = tensor_storage(ctx, gate, DType::F16, dims)?;
    let up = tensor_storage(ctx, up, DType::F16, dims)?;
    let packed = tensor_storage(ctx, packed, DType::E2M1Pair, &[1, width / 2])?;
    let scales = tensor_storage(ctx, scales, DType::F8E4M3, scales.shape().dims())?;
    let required = crate::ops::block_scale_buffer_bytes(1, width, 16)?;
    if scales.len() < required
        || [gate.ptr(), up.ptr(), packed.ptr(), scales.ptr()]
            .iter().any(|p| (*p as usize) % 16 != 0)
    {
        return Err(invalid("single-row SwiGLU NVFP4 storage/alignment mismatch"));
    }
    if crate::workspace::is_measurement() {
        return Ok(());
    }
    let stream = ctx.stream().handle();
    crate::workspace::validate_capture_target(ctx.device_id(), stream as usize)?;
    unsafe {
        status::check(abi::apxinf_swiglu_nvfp4_decode_f16(
            gate.ptr(), up.ptr(), packed.ptr(), scales.ptr(),
            width as i64, required, input_scale, stream,
        ))
    }
}

/// Normalize one FP16 row and produce its static FP8 projection operand.
pub fn rms_norm_static_quantize(
    ctx: &CudaContext,
    input: &Tensor,
    weight: &Tensor,
    output: &Tensor,
    fp8: &Tensor,
    eps: f32,
    input_scale: f32,
) -> Result<()> {
    if !input_scale.is_finite() || input_scale <= 0.0 || !eps.is_finite() || eps <= 0.0 {
        return Err(invalid("invalid RMSNorm static FP8 scale or epsilon"));
    }
    let x = tensor_storage(ctx, input, DType::F16, &[1, 2048])?;
    let w = tensor_storage(ctx, weight, DType::F16, &[2048])?;
    let y = tensor_storage(ctx, output, DType::F16, &[1, 2048])?;
    let q = tensor_storage(ctx, fp8, DType::F8E4M3, &[1, 2048])?;
    unsafe {
        status::check(abi::apxinf_rms_norm_static_fp8_f16(
            x.ptr(),
            w.ptr(),
            y.ptr(),
            q.ptr(),
            eps,
            input_scale,
            ctx.stream().handle(),
        ))
    }
}
