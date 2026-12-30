use std::ffi::c_void;

use apxinf_core::{DType, Device, Error, Result, Storage, Tensor};

use crate::runtime::execution::AscendNewContext;

extern "C" {
    fn aclrtlaunch_apxinf_add_rms_bf16_910b(
        blocks: u32,
        stream: *mut c_void,
        residual: *mut c_void,
        update: *mut c_void,
        weight: *mut c_void,
        hidden: *mut c_void,
        normalized: *mut c_void,
        eps: f32,
    ) -> u32;

    fn aclrtlaunch_apxinf_add_rms_448_bf16_910b(
        blocks: u32,
        stream: *mut c_void,
        residual: *mut c_void,
        update: *mut c_void,
        weight: *mut c_void,
        hidden: *mut c_void,
        normalized: *mut c_void,
        eps: f32,
    ) -> u32;

    fn aclrtlaunch_apxinf_add_rms_384_bf16_910b(
        blocks: u32,
        stream: *mut c_void,
        residual: *mut c_void,
        update: *mut c_void,
        weight: *mut c_void,
        hidden: *mut c_void,
        normalized: *mut c_void,
        eps: f32,
    ) -> u32;
}

/// Round the residual sum to BF16, then apply FP32 weighted RMS normalization.
pub fn try_add_rms_bf16(
    ctx: &AscendNewContext,
    residual: &Tensor,
    update: &Tensor,
    weight: &Tensor,
    eps: f32,
) -> Result<Option<(Tensor, Tensor)>> {
    const ROWS_528: usize = 528;
    const ROWS_448: usize = 448;
    const ROWS_384: usize = 384;
    const WIDTH: usize = 2048;
    let dims = residual.shape().dims();
    let rows = if dims == [ROWS_528, WIDTH] {
        ROWS_528
    } else if dims == [ROWS_448, WIDTH] {
        ROWS_448
    } else if dims == [ROWS_384, WIDTH] {
        ROWS_384
    } else {
        return Ok(None);
    };
    if [residual, update]
        .iter()
        .any(|x| x.dtype() != DType::BF16 || x.shape().dims() != [rows, WIDTH])
        || weight.dtype() != DType::F32
        || weight.shape().dims() != [WIDTH]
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
        _ => Err(Error::Contract("invalid 910B BF16 add and RMS storage")),
    };
    let (residual, update, weight) = (address(residual)?, address(update)?, address(weight)?);
    let hidden = ctx.allocate_output((rows, WIDTH).into(), DType::BF16)?;
    let normalized = ctx.allocate_output((rows, WIDTH).into(), DType::BF16)?;
    type Launch = unsafe extern "C" fn(
        u32,
        *mut c_void,
        *mut c_void,
        *mut c_void,
        *mut c_void,
        *mut c_void,
        *mut c_void,
        f32,
    ) -> u32;
    let launch: Launch = if rows == ROWS_528 {
        aclrtlaunch_apxinf_add_rms_bf16_910b
    } else if rows == ROWS_448 {
        aclrtlaunch_apxinf_add_rms_448_bf16_910b
    } else {
        aclrtlaunch_apxinf_add_rms_384_bf16_910b
    };
    let status = unsafe {
        launch(
            40,
            ctx.raw_stream(),
            residual,
            update,
            weight,
            address(&hidden)?,
            address(&normalized)?,
            eps,
        )
    };
    if status != 0 {
        return Err(Error::Other(format!(
            "910B BF16 add and RMS launch failed: {status}"
        )));
    }
    Ok(Some((hidden, normalized)))
}
