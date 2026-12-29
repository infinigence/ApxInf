use super::contracts::{invalid, tensor_storage};
use crate::ffi::abi::{rope as abi, status};
use crate::{CudaBuffer, CudaContext};
use apxinf_core::{DType, Result, Tensor};
use std::rc::Rc;

/// Per-head RMSNorm followed by half-split rotary embedding.
/// Input/output: BF16 [tokens, heads, dim]; weight: BF16 [dim]; table:
/// FP32 [tokens, 2, dim/2], cosine then sine, broadcast over heads.
/// The RMS result rounds to BF16 before separately rounded FP32 rotary
/// products/sums and final BF16 conversion. Exact in-place output is allowed.
pub fn rms_norm_apply_precomputed(
    ctx: &CudaContext,
    input: &Tensor,
    weight: &Tensor,
    table: &Tensor,
    epsilon: f32,
    output: &Tensor,
) -> Result<()> {
    let d = input.shape().dims();
    if d.len() != 3
        || d.contains(&0)
        || d[2] > 2048
        || d[2] % 2 != 0
        || input.shape() != output.shape()
        || weight.shape().dims() != [d[2]]
        || table.shape().dims() != [d[0], 2, d[2] / 2]
        || !epsilon.is_finite()
        || epsilon <= 0.0
    {
        return Err(invalid(
            "RMSNorm precomputed RoPE shape or epsilon mismatch",
        ));
    }
    let rows = d[0]
        .checked_mul(d[1])
        .filter(|&n| n <= i32::MAX as usize)
        .ok_or_else(|| invalid("RMSNorm precomputed RoPE row count exceeds range"))?;
    let count = rows
        .checked_mul(d[2])
        .ok_or_else(|| invalid("RMSNorm RoPE size overflow"))?;
    let input = tensor_storage(ctx, input, DType::BF16, count)?;
    let output = tensor_storage(ctx, output, DType::BF16, count)?;
    let weight = tensor_storage(ctx, weight, DType::BF16, d[2])?;
    let table = tensor_storage(ctx, table, DType::F32, d[0] * d[2])?;
    let overlaps = |a: &CudaBuffer, b: &CudaBuffer| {
        let a0 = a.ptr() as usize;
        let b0 = b.ptr() as usize;
        a0 < b0.saturating_add(b.len()) && b0 < a0.saturating_add(a.len())
    };
    if (input.ptr() != output.ptr() && overlaps(&input, &output))
        || overlaps(&weight, &output)
        || overlaps(&table, &output)
    {
        return Err(invalid(
            "RMSNorm RoPE rejects partial input/output and weight/table output overlap",
        ));
    }
    let spec = abi::RmsPrecomputedSpec {
        version: 1,
        heads: d[1] as u32,
        dim: d[2] as u32,
        reserved: 0,
        tokens: d[0] as i64,
    };
    let bindings = abi::RmsPrecomputedBindings {
        input: input.ptr().cast_const(),
        weight: weight.ptr().cast_const(),
        table: table.ptr().cast_const(),
        output: output.ptr(),
        stream: ctx.stream().handle(),
        epsilon,
    };
    crate::workspace::validate_capture_target(ctx.device_id(), bindings.stream as usize)?;
    // Fixed operators do not need a prepared execution, but graphs must own all
    // storage referenced by their captured kernels even after caller tensors drop.
    // Retain the backing allocations only: pinning a session-arena lease here would
    // keep a freed block alive during capture that preparation had already reused,
    // moving every later arena allocation and breaking the prepared-execution keys
    // (the convention of the GEMM and Attention executions).
    let storage = Rc::new(
        [&input, &output, &weight, &table]
            .map(CudaBuffer::retained_for_execution)
            .to_vec(),
    );
    crate::workspace::retain_resource(&storage);
    if crate::workspace::is_measurement() {
        return Ok(());
    }
    unsafe {
        status::check(abi::apxinf_rope_rms_precomputed_launch(
            ctx.runtime(),
            &spec,
            &bindings,
        ))
    }
}

/// Weighted RMS and half-split RoPE with BF16 rounding after each stage.
/// Input and trigonometric tensors are contiguous BF16 [head_rows, 128].
/// Declines unaligned operands without launching; output must not overlap any input.
pub fn staged_rms_rope_128(
    ctx: &CudaContext,
    input: &Tensor,
    weight: &Tensor,
    cos: &Tensor,
    sin: &Tensor,
    epsilon: f32,
    output: &Tensor,
) -> Result<bool> {
    use crate::{ffi::raw::cuda_runtime as raw, workspace};
    use apxinf_core::Error;
    let &[rows, 128] = input.shape().dims() else {
        return Err(invalid("staged RMS RoPE requires [head_rows, 128]"));
    };
    let row_count = i32::try_from(rows).map_err(|_| invalid("staged RMS RoPE row count exceeds range"))?;
    if rows == 0 || !epsilon.is_finite() || epsilon <= 0.0 || weight.shape().dims() != [128]
        || [cos, sin, output].iter().any(|t| t.shape() != input.shape())
    {
        return Err(invalid("invalid staged RMS RoPE operand or epsilon"));
    }
    let count = rows.checked_mul(128).ok_or_else(|| invalid("staged RMS RoPE size overflow"))?;
    let input = tensor_storage(ctx, input, DType::BF16, count)?;
    let weight = tensor_storage(ctx, weight, DType::BF16, 128)?;
    let cos = tensor_storage(ctx, cos, DType::BF16, count)?;
    let sin = tensor_storage(ctx, sin, DType::BF16, count)?;
    let output = tensor_storage(ctx, output, DType::BF16, count)?;
    let out_ptr = output.ptr() as usize;
    let operands = [&input, &weight, &cos, &sin];
    for tensor in operands {
        let ptr = tensor.ptr() as usize;
        if ptr < out_ptr.saturating_add(output.len()) && out_ptr < ptr.saturating_add(tensor.len()) {
            return Err(invalid("staged RMS RoPE output overlaps input"));
        }
    }
    if operands.into_iter().chain([&output]).any(|b| b.ptr() as usize % 16 != 0) {
        return Ok(false);
    }
    let stream = ctx.stream();
    workspace::validate_capture_target(ctx.device_id(), stream.handle() as usize)?;
    for tensor in operands.into_iter().chain([&output]) {
        workspace::retain_buffer(&tensor.retained_for_execution());
    }
    if workspace::is_measurement() {
        return Ok(true);
    }
    stream.with_current_device(|| unsafe {
        raw::check_cuda(abi::apxinf_norm_staged_rms_rope_128(
            input.ptr(), weight.ptr(), cos.ptr(), sin.ptr(), output.ptr(), row_count, epsilon, stream.handle(),
        ))
    }).map_err(Error::Cuda)?;
    Ok(true)
}
