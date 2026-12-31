use std::ffi::c_void;

use apxinf_core::{DType, Device, Error, Result, Shape, Storage, Tensor};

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

    fn aclrtlaunch_apxinf_add_rms_320_bf16_910b(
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
    const ROWS_320: usize = 320;
    const WIDTH: usize = 2048;
    let dims = residual.shape().dims();
    let rows = if dims == [ROWS_528, WIDTH] {
        ROWS_528
    } else if dims == [ROWS_448, WIDTH] {
        ROWS_448
    } else if dims == [ROWS_384, WIDTH] {
        ROWS_384
    } else if dims == [ROWS_320, WIDTH] {
        ROWS_320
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
    } else if rows == ROWS_384 {
        aclrtlaunch_apxinf_add_rms_384_bf16_910b
    } else {
        aclrtlaunch_apxinf_add_rms_320_bf16_910b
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

#[cfg(feature = "910b-bf16-int8")]
extern "C" {
    fn aclrtlaunch_apxinf_add_rms_quant_384_bf16_910b(
        blocks: u32,
        stream: *mut c_void,
        residual: *mut c_void,
        update: *mut c_void,
        weight: *mut c_void,
        hidden: *mut c_void,
        normalized: *mut c_void,
        codes: *mut c_void,
        scales: *mut c_void,
        eps: f32,
    ) -> u32;

    fn aclrtlaunch_apxinf_add_rms_quant_320_bf16_910b(
        blocks: u32,
        stream: *mut c_void,
        residual: *mut c_void,
        update: *mut c_void,
        weight: *mut c_void,
        hidden: *mut c_void,
        normalized: *mut c_void,
        codes: *mut c_void,
        scales: *mut c_void,
        eps: f32,
    ) -> u32;
}

/// BF16 residual and per-row W8A8 activations for the next projection.
#[cfg(feature = "910b-bf16-int8")]
pub struct AddRmsQuantOutput {
    pub hidden: Tensor,
    /// Present only when the caller requested the BF16 normalized tensor.
    pub normalized: Option<Tensor>,
    pub codes: Tensor,
    pub scales: Tensor,
}

/// Fused 384-row BF16 residual add, weighted RMSNorm and per-token dynamic
/// INT8 quantization. The codes and scales are bit-identical to running the
/// standalone add_rms_384 and dynamic_quant_2048 kernels back to back.
#[cfg(feature = "910b-bf16-int8")]
pub fn try_add_rms_quant_bf16(
    ctx: &AscendNewContext,
    residual: &Tensor,
    update: &Tensor,
    weight: &Tensor,
    eps: f32,
    keep_normalized: bool,
) -> Result<Option<AddRmsQuantOutput>> {
    const WIDTH: usize = 2048;
    let rows = match residual.shape().dims() {
        [384, WIDTH] => 384,
        [320, WIDTH] => 320,
        _ => return Ok(None),
    };
    if update.shape().dims() != [rows, WIDTH]
        || residual.dtype() != DType::BF16
        || update.dtype() != DType::BF16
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
    let address = |tensor: &Tensor| -> Result<*mut c_void> {
        match tensor.storage() {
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
                "invalid 910B fused add and RMS quantization storage",
            )),
        }
    };
    let hidden = ctx.allocate_output((rows, WIDTH).into(), DType::BF16)?;
    let normalized = if keep_normalized {
        Some(ctx.allocate_output((rows, WIDTH).into(), DType::BF16)?)
    } else {
        None
    };
    let codes = ctx.allocate_output((rows, WIDTH).into(), DType::I8)?;
    let scales = ctx.allocate_output(Shape::new(vec![rows]), DType::F32)?;
    let mut outputs = vec![&hidden, &codes, &scales];
    if let Some(normalized) = &normalized {
        outputs.push(normalized);
    }
    super::super::gemm::validate_bindings(ctx, &[residual, update, weight], &outputs)?;
    let normalized_ptr = match &normalized {
        Some(tensor) => address(tensor)?,
        None => std::ptr::null_mut(),
    };
    type QuantLaunch = unsafe extern "C" fn(
        u32,
        *mut c_void,
        *mut c_void,
        *mut c_void,
        *mut c_void,
        *mut c_void,
        *mut c_void,
        *mut c_void,
        *mut c_void,
        f32,
    ) -> u32;
    let quant_launch: QuantLaunch = if rows == 384 {
        aclrtlaunch_apxinf_add_rms_quant_384_bf16_910b
    } else {
        aclrtlaunch_apxinf_add_rms_quant_320_bf16_910b
    };
    let status = unsafe {
        quant_launch(
            40,
            ctx.raw_stream(),
            address(residual)?,
            address(update)?,
            address(weight)?,
            address(&hidden)?,
            normalized_ptr,
            address(&codes)?,
            address(&scales)?,
            eps,
        )
    };
    if status != 0 {
        return Err(Error::Other(format!(
            "910B fused add, RMS and quantization launch failed: {status}"
        )));
    }
    Ok(Some(AddRmsQuantOutput {
        hidden,
        normalized,
        codes,
        scales,
    }))
}
