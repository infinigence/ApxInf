use std::ffi::c_void;

use apxinf_core::{DType, Error, Result, Tensor};

use crate::runtime::execution::AscendNewContext;

use super::{chunked::LARGE_CHUNK_SIZE, qkv_pack::TOKENS, HEADS, WIDTH};

const _: () = assert!(TOKENS == 528 && LARGE_CHUNK_SIZE == 48 && HEADS == 16 && WIDTH == 128);

extern "C" {
    fn aclrtlaunch_apxinf_delta_gated_readout_bf16_910b(
        blocks: u32,
        stream: *mut c_void,
        intra: *mut c_void,
        prior: *mut c_void,
        gate: *mut c_void,
        weight: *mut c_void,
        output: *mut c_void,
        eps: f32,
    ) -> u32;
}

pub(super) fn enqueue(
    ctx: &AscendNewContext,
    intra: usize,
    prior: usize,
    gate: usize,
    weight: usize,
    output: usize,
    eps: f32,
) -> Result<()> {
    let status = unsafe {
        aclrtlaunch_apxinf_delta_gated_readout_bf16_910b(
            40,
            ctx.raw_stream(),
            intra as *mut c_void,
            prior as *mut c_void,
            gate as *mut c_void,
            weight as *mut c_void,
            output as *mut c_void,
            eps,
        )
    };
    if status != 0 {
        return Err(Error::Other(format!(
            "910B BF16 delta gated readout launch failed: {status}"
        )));
    }
    Ok(())
}

extern "C" {
    fn aclrtlaunch_apxinf_delta_readout_rows_bf16_910b(
        blocks: u32,
        stream: *mut c_void,
        values: *mut c_void,
        gate: *mut c_void,
        weight: *mut c_void,
        output: *mut c_void,
        rows: u32,
        eps: f32,
    ) -> u32;
}

/// Readout for the contiguous [rows, 16, 128] BF16 chunk-rule output.
pub fn try_delta_readout_rows_bf16(
    ctx: &AscendNewContext,
    values: &Tensor,
    gate: &Tensor,
    weight: &Tensor,
    output: &mut Tensor,
    eps: f32,
) -> Result<bool> {
    use apxinf_core::Device;
    let &[rows, heads, width] = values.shape().dims() else {
        return Ok(false);
    };
    if rows == 0
        || rows > u32::MAX as usize
        || heads != HEADS
        || width != WIDTH
        || gate.shape() != values.shape()
        || output.shape() != values.shape()
        || weight.shape().dims() != [WIDTH]
        || !eps.is_finite()
        || eps <= 0.0
        || [values, gate, weight, &*output]
            .iter()
            .any(|t| t.dtype() != DType::BF16 || t.device() != Device::Npu(ctx.device_id()))
    {
        return Ok(false);
    }
    ctx.ensure_context();
    if !super::super::supports_910b4_1_kernels() {
        return Ok(false);
    }
    let address = |tensor: &Tensor| {
        tensor
            .storage()
            .as_gpu()
            .map(|handle| handle.ptr())
            .filter(|&ptr| ptr != 0 && ptr % 32 == 0)
    };
    let [values_ptr, gate_ptr, weight_ptr, output_ptr] = [values, gate, weight, &*output]
        .map(|tensor| address(tensor));
    let (values_ptr, gate_ptr, weight_ptr, output_ptr) =
        match (values_ptr, gate_ptr, weight_ptr, output_ptr) {
            (Some(a), Some(b), Some(c), Some(d)) => (a, b, c, d),
            _ => return Ok(false),
        };
    let output_end = output_ptr + output.size_in_bytes();
    let overlaps = |ptr: usize, bytes: usize| ptr < output_end && output_ptr < ptr + bytes;
    if overlaps(values_ptr, values.size_in_bytes())
        || overlaps(gate_ptr, gate.size_in_bytes())
        || overlaps(weight_ptr, weight.size_in_bytes())
    {
        return Ok(false);
    }
    let status = unsafe {
        aclrtlaunch_apxinf_delta_readout_rows_bf16_910b(
            40,
            ctx.raw_stream(),
            values_ptr as *mut c_void,
            gate_ptr as *mut c_void,
            weight_ptr as *mut c_void,
            output_ptr as *mut c_void,
            rows as u32,
            eps,
        )
    };
    if status != 0 {
        return Err(Error::Other(format!(
            "910B BF16 delta readout rows launch failed: {status}"
        )));
    }
    Ok(true)
}
