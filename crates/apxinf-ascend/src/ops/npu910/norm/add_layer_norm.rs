use std::ffi::c_void;

use apxinf_core::{DType, Device, Error, Result, Storage, Tensor};

use crate::runtime::execution::AscendNewContext;

extern "C" {
    fn aclrtlaunch_apxinf_add_layer_norm_bf16_910b(
        blocks: u32,
        stream: *mut c_void,
        residual: *mut c_void,
        update: *mut c_void,
        weight: *mut c_void,
        bias: *mut c_void,
        hidden: *mut c_void,
        normalized: *mut c_void,
        eps: f32,
    ) -> u32;
}

/// Store a BF16 residual sum and normalize that rounded sum in FP32.
pub fn try_add_layer_norm_bf16(
    ctx: &AscendNewContext,
    residual: &Tensor,
    update: &Tensor,
    weight: &Tensor,
    bias: &Tensor,
    eps: f32,
) -> Result<Option<(Tensor, Tensor)>> {
    const ROWS: usize = 868;
    const WIDTH: usize = 1024;
    if [residual, update]
        .iter()
        .any(|x| x.dtype() != DType::BF16 || x.shape().dims() != [ROWS, WIDTH])
        || [weight, bias]
            .iter()
            .any(|x| x.dtype() != DType::BF16 || x.shape().dims() != [WIDTH])
        || !eps.is_finite()
        || eps <= 0.0
    {
        return Ok(None);
    }
    ctx.ensure_context();
    if !super::super::supports_910b4_1_kernels() {
        return Ok(None);
    }
    let device = Device::Npu(ctx.device_id());
    let address = |tensor: &Tensor| match tensor.storage() {
        Storage::Gpu {
            handle,
            device: actual,
        } if *actual == device
            && handle.ptr() != 0
            && handle.ptr() % 32 == 0
            && handle.len() >= tensor.size_in_bytes() =>
        {
            Ok(handle.ptr() as *mut c_void)
        }
        _ => Err(Error::Contract(
            "invalid 910B BF16 add and LayerNorm storage",
        )),
    };
    let (residual, update, weight, bias) = (
        address(residual)?,
        address(update)?,
        address(weight)?,
        address(bias)?,
    );
    let hidden = ctx.allocate_output((ROWS, WIDTH).into(), DType::BF16)?;
    let normalized = ctx.allocate_output((ROWS, WIDTH).into(), DType::BF16)?;
    let status = unsafe {
        aclrtlaunch_apxinf_add_layer_norm_bf16_910b(
            40,
            ctx.raw_stream(),
            residual,
            update,
            weight,
            bias,
            address(&hidden)?,
            address(&normalized)?,
            eps,
        )
    };
    if status != 0 {
        return Err(Error::Other(format!(
            "910B BF16 add and LayerNorm launch failed: {status}"
        )));
    }
    Ok(Some((hidden, normalized)))
}
