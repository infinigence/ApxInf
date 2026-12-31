use std::ffi::c_void;

use apxinf_core::{DType, Device, Error, Result, Storage, Tensor};

use crate::runtime::execution::AscendNewContext;

extern "C" {
    fn aclrtlaunch_apxinf_sigmoid_mul_bf16_910b(
        blocks: u32,
        stream: *mut c_void,
        input: *mut c_void,
        gate: *mut c_void,
        output: *mut c_void,
        rows: u32,
    ) -> u32;
}

/// Multiply a BF16 tensor by BF16-rounded sigmoid gates at supported shapes.
pub fn try_sigmoid_mul_bf16(
    ctx: &AscendNewContext,
    input: &Tensor,
    gate: &Tensor,
) -> Result<Option<Tensor>> {
    let (rows, blocks) = match input.shape().dims() {
        [16, 2048] => (16, 32),
        [320, 2048] => (320, 40),
        [384, 2048] => (384, 40),
        [448, 2048] => (448, 40),
        [528, 2048] => (528, 40),
        _ => return Ok(None),
    };
    if gate.shape() != input.shape() || input.dtype() != DType::BF16 || gate.dtype() != DType::BF16
    {
        return Ok(None);
    }
    ctx.ensure_context();
    if !super::super::supports_910b4_1_kernels() {
        return Ok(None);
    }
    if [input, gate]
        .iter()
        .any(|tensor| tensor.device() != Device::Npu(ctx.device_id()))
    {
        return Err(Error::Contract(
            "Sigmoid and multiply operands must be on the context's NPU",
        ));
    }
    let device_ptr = |tensor: &Tensor| match tensor.storage() {
        Storage::Gpu { handle, .. } => Ok(handle.ptr()),
        _ => Err(Error::Contract("Sigmoid and multiply requires NPU storage")),
    };
    let input_ptr = device_ptr(input)?;
    let gate_ptr = device_ptr(gate)?;
    if input_ptr % 32 != 0 || gate_ptr % 32 != 0 {
        return Ok(None);
    }

    let output = ctx.allocate_output(input.shape().clone(), DType::BF16)?;
    let output_ptr = device_ptr(&output)?;
    if [input_ptr, gate_ptr]
        .iter()
        .any(|ptr| ptr.abs_diff(output_ptr) < output.size_in_bytes())
    {
        return Err(Error::Contract(
            "Sigmoid and multiply output overlaps an input",
        ));
    }
    let status = unsafe {
        aclrtlaunch_apxinf_sigmoid_mul_bf16_910b(
            blocks,
            ctx.raw_stream(),
            input_ptr as *mut c_void,
            gate_ptr as *mut c_void,
            output_ptr as *mut c_void,
            rows,
        )
    };
    if status != 0 {
        return Err(Error::Other(format!(
            "910B BF16 sigmoid and multiply launch failed: {status}"
        )));
    }
    Ok(Some(output))
}
