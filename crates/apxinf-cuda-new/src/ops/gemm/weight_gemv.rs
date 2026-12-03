//! Fixed weight-only block-quantized projection; no allocation or tuning.

use apxinf_core::{DType, Error, Result, Tensor};

use super::contracts::{invalid, tensor_storage};
use crate::ffi::abi::{gemm as abi, status};
use crate::{CudaBuffer, CudaContext};

pub(crate) const DOC_IDS: [&str; 1] = ["BlockQuantizedWeightGemv"];

/// BF16 activation / weight-only NVFP4 projection, with a final F32 multiplier.
///
/// `activation` is `[M,K]`, `output` is `[M,N]`, and M is 1, 2, 3, 4, 8 or 16.
/// Packed weights use physical N128/K64 tiles `[N/128,K/64,128,32]`:
/// low nibble first, two E2M1 values per byte (`DType::E2M1Pair`).
/// Block scales are E4M3 `[N/128,K/64,128,4]`, one scale per 16 K values.
/// `global_scale` is F32 `[1]`, applied after the complete FP32 dot product,
/// before one BF16 output rounding. Activations are not quantized to FP4.
///
/// All inputs are read-only; output must not overlap an input. The operation
/// supports SM101/SM110, allocates no device workspace and is CUDA Graph safe.
/// Input contents are device data: callers supply finite values/scales if they
/// require finite results. This API does not synchronize to inspect contents.
/// This fixed kernel is a baseline; no model throughput improvement is claimed.
pub fn block_quantized_weight_gemv(
    ctx: &CudaContext,
    activation: &Tensor,
    qweights: &Tensor,
    block_scales: &Tensor,
    global_scale: &Tensor,
    output: &Tensor,
) -> Result<()> {
    let q = qweights.shape().dims();
    if q.len() != 4 || q[2..] != [128, 32] {
        return Err(invalid(
            "weight GEMV expects packed weight[N/128,K/64,128,32]",
        ));
    }
    let n = q[0]
        .checked_mul(128)
        .filter(|v| *v > 0 && i32::try_from(*v).is_ok())
        .ok_or_else(|| invalid("weight GEMV N is zero or overflows i32"))?;
    let k = q[1]
        .checked_mul(64)
        .filter(|v| *v > 0 && i32::try_from(*v).is_ok())
        .ok_or_else(|| invalid("weight GEMV K is zero or overflows i32"))?;
    let a = activation.shape().dims();
    if a.len() != 2 || a[1] != k || !matches!(a[0], 1 | 2 | 3 | 4 | 8 | 16) {
        return Err(invalid(
            "weight GEMV expects activation[M,K], M in 1,2,3,4,8,16",
        ));
    }
    let m = a[0];
    let buffers = [
        tensor_storage(ctx, activation, DType::BF16, &[m, k])?,
        tensor_storage(ctx, qweights, DType::E2M1Pair, q)?,
        tensor_storage(ctx, block_scales, DType::F8E4M3, &[q[0], q[1], 128, 4])?,
        tensor_storage(ctx, global_scale, DType::F32, &[1])?,
        tensor_storage(ctx, output, DType::BF16, &[m, n])?,
    ];
    for (buffer, alignment) in buffers.iter().zip([16, 16, 2, 4, 2]) {
        if (buffer.ptr() as usize) % alignment != 0 {
            return Err(invalid("weight GEMV binding alignment mismatch"));
        }
    }
    let output_range = address_range(&buffers[4])?;
    for buffer in &buffers[..4] {
        let input_range = address_range(buffer)?;
        if output_range.start < input_range.end && input_range.start < output_range.end {
            return Err(invalid("weight GEMV output overlaps a read-only input"));
        }
    }
    if !matches!(ctx.caps().sm, 101 | 110) {
        return Err(invalid("weight GEMV requires SM101 or SM110"));
    }
    crate::workspace::validate_capture_target(ctx.device_id(), ctx.stream().handle() as usize)?;
    // Graph replay owns each binding even if its caller drops the original Tensor.
    for buffer in &buffers {
        crate::workspace::retain_buffer(buffer);
    }
    ctx.stream()
        .with_current_device(|| {
            unsafe {
                status::check(abi::apxinf_gemm_nvfp4_weight_gemv(
                    buffers[0].ptr(),
                    buffers[1].ptr(),
                    buffers[2].ptr(),
                    buffers[3].ptr(),
                    buffers[4].ptr(),
                    n as i64,
                    k as i64,
                    m as i64,
                    ctx.stream().handle(),
                ))
            }
            .map_err(|error| error.to_string())
        })
        .map_err(Error::Cuda)
}

fn address_range(buffer: &CudaBuffer) -> Result<std::ops::Range<usize>> {
    let start = buffer.ptr() as usize;
    if start == 0 {
        return Err(invalid("weight GEMV binding is null"));
    }
    let end = start
        .checked_add(buffer.len())
        .ok_or_else(|| invalid("weight GEMV storage address range overflow"))?;
    Ok(start..end)
}
