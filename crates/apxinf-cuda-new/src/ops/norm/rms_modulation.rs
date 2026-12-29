use crate::{ffi::raw::cuda_runtime as raw, workspace, CudaBuffer, CudaContext};
use apxinf_core::{DType, Error, Result, Tensor};

use crate::ffi::abi::norm as abi;

/// Whether the backend has a fused RMS modulation kernel for this input.
pub fn supports_rms_modulation(ctx: &CudaContext, input: &Tensor) -> bool {
    ctx.caps().sm == 110 && input.dtype() == DType::BF16 && input.shape().dims() == [10, 768]
}

/// Non-affine RMS normalization followed by scale and shift. Each stage
/// rounds independently to BF16. All operands have the input shape.
pub fn rms_modulate(
    ctx: &CudaContext,
    input: &Tensor,
    scale: &Tensor,
    shift: &Tensor,
    eps: f32,
) -> Result<Tensor> {
    if !supports_rms_modulation(ctx, input) {
        return Err(Error::Other("unsupported RMS modulation input".into()));
    }
    if !eps.is_finite() || eps <= 0.0 {
        return Err(Error::Other(
            "RMS modulation requires a positive finite epsilon".into(),
        ));
    }
    let bind = |tensor: &Tensor| -> Result<CudaBuffer> {
        if tensor.dtype() != DType::BF16 || tensor.shape().dims() != [10, 768] {
            return Err(Error::Other("RMS modulation requires BF16 [10, 768]".into()));
        }
        let buffer = CudaBuffer::from_tensor(tensor).map_err(Error::Cuda)?;
        if buffer.device() != ctx.device_id()
            || buffer.len() < tensor.size_in_bytes()
            || buffer.ptr() as usize % 2 != 0
        {
            return Err(Error::Other("invalid RMS modulation buffer".into()));
        }
        Ok(buffer)
    };
    let [input_buffer, scale, shift] = [bind(input)?, bind(scale)?, bind(shift)?];
    let stream = ctx.stream();
    workspace::validate_capture_target(ctx.device_id(), stream.handle() as usize)?;
    let output = ctx.allocate_output(input.shape().clone(), DType::BF16)?;
    let output_buffer = bind(&output)?;
    for buffer in [&input_buffer, &scale, &shift, &output_buffer] {
        workspace::retain_buffer(&buffer.retained_for_execution());
    }
    if workspace::is_measurement() {
        return Ok(output);
    }
    stream.with_current_device(|| unsafe {
        raw::check_cuda(abi::apxinf_norm_rms_modulate_10x768_bf16(
            input_buffer.ptr(), scale.ptr(), shift.ptr(), output_buffer.ptr(), eps, stream.handle(),
        ))
    }).map_err(Error::Cuda)?;
    Ok(output)
}
