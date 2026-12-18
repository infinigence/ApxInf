use apxinf_core::{DType, Device, Error, Result, Tensor};

use crate::context::CudaContext;
use crate::ffi::abi::activation as activation_abi;
use crate::ops::validation::{check_cuda, expect_bf16, gpu_ptr, make_gpu_tensor};
use crate::workspace::output_buffer;

/// ELU with alpha 1 and BF16 storage.
pub fn elu(ctx: &CudaContext, input: &Tensor) -> Result<Tensor> {
    expect_bf16(input, "elu")?;
    let device = Device::Cuda(ctx.device_id());
    if input.device() != device {
        return Err(Error::DeviceMismatch {
            expected: device,
            got: input.device(),
        });
    }
    let count = i64::try_from(input.numel())
        .map_err(|_| Error::Other("ELU element count overflow".into()))?;
    if count == 0 {
        return Err(Error::Other("ELU input must be nonempty".into()));
    }
    let output = output_buffer(ctx, input.size_in_bytes())?;
    unsafe {
        check_cuda(activation_abi::apxinf_activation_elu_bf16(
            gpu_ptr(input)?,
            output.ptr(),
            count,
            ctx.stream().handle(),
        ))
    }?;
    Ok(make_gpu_tensor(
        input.shape().clone(),
        DType::BF16,
        ctx.device_id(),
        output,
    ))
}

/// Exact (erf) GELU with BF16 storage, owned by the pointwise family.
pub fn gelu_exact(ctx: &CudaContext, input: &Tensor) -> Result<Tensor> {
    expect_bf16(input, "gelu exact")?;
    let output = output_buffer(ctx, input.size_in_bytes())?;
    if crate::workspace::is_measurement() {
        return Ok(make_gpu_tensor(
            input.shape().clone(),
            DType::BF16,
            ctx.device_id(),
            output,
        ));
    }
    unsafe {
        check_cuda(activation_abi::apxinf_activation_gelu_exact_bf16(
            gpu_ptr(input)?,
            output.ptr(),
            input.numel() as i64,
            ctx.stream().handle(),
        ))
    }?;
    Ok(make_gpu_tensor(
        input.shape().clone(),
        DType::BF16,
        ctx.device_id(),
        output,
    ))
}
