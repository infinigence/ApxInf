use std::ffi::c_void;

use apxinf_core::{DType, Device, Error, Result, Storage, Tensor};

use crate::runtime::execution::AscendNewContext;

extern "C" {
    fn aclrtlaunch_apxinf_causal_conv4_silu_bf16_910b(
        blocks: u32,
        stream: *mut c_void,
        padded: *mut c_void,
        tap0: *mut c_void,
        tap1: *mut c_void,
        tap2: *mut c_void,
        tap3: *mut c_void,
        output: *mut c_void,
    ) -> u32;

    fn aclrtlaunch_apxinf_causal_conv4_silu_448_bf16_910b(
        blocks: u32,
        stream: *mut c_void,
        padded: *mut c_void,
        tap0: *mut c_void,
        tap1: *mut c_void,
        tap2: *mut c_void,
        tap3: *mut c_void,
        output: *mut c_void,
    ) -> u32;
}

/// Convolve a contiguous BF16 matrix with three leading history rows.
/// The four FP32 taps run from delay zero to delay three. The FP32 sum
/// rounds to BF16 before SiLU, which also returns BF16.
pub fn try_causal_conv4_silu_bf16(
    ctx: &AscendNewContext,
    padded: &Tensor,
    taps: &[Tensor],
) -> Result<Option<Tensor>> {
    const ROWS_528: usize = 528;
    const ROWS_448: usize = 448;
    const CHANNELS: usize = 6144;
    let [tap0, tap1, tap2, tap3] = taps else {
        return Ok(None);
    };
    let dims = padded.shape().dims();
    let rows = if dims == [ROWS_528 + 3, CHANNELS] {
        ROWS_528
    } else if dims == [ROWS_448 + 3, CHANNELS] {
        ROWS_448
    } else {
        return Ok(None);
    };
    if padded.dtype() != DType::BF16
        || taps
            .iter()
            .any(|tap| tap.dtype() != DType::F32 || tap.shape().dims() != [1, CHANNELS])
    {
        return Ok(None);
    }
    ctx.ensure_context();
    if !super::super::supports_910b4_1_kernels() {
        return Ok(None);
    }
    let address = |tensor: &Tensor| {
        let expected = Device::Npu(ctx.device_id());
        match tensor.storage() {
            Storage::Gpu { handle, device }
                if *device == expected
                    && handle.ptr() != 0
                    && handle.ptr() % 32 == 0
                    && handle.len() >= tensor.size_in_bytes() =>
            {
                Ok(handle.ptr() as *mut c_void)
            }
            _ => Err(Error::Contract("invalid 910B causal convolution storage")),
        }
    };
    let output = ctx.allocate_output((rows, CHANNELS).into(), DType::BF16)?;
    type Launch = unsafe extern "C" fn(
        u32,
        *mut c_void,
        *mut c_void,
        *mut c_void,
        *mut c_void,
        *mut c_void,
        *mut c_void,
        *mut c_void,
    ) -> u32;
    let launch: Launch = if rows == ROWS_528 {
        aclrtlaunch_apxinf_causal_conv4_silu_bf16_910b
    } else {
        aclrtlaunch_apxinf_causal_conv4_silu_448_bf16_910b
    };
    let status = unsafe {
        launch(
            40,
            ctx.raw_stream(),
            address(padded)?,
            address(tap0)?,
            address(tap1)?,
            address(tap2)?,
            address(tap3)?,
            address(&output)?,
        )
    };
    if status != 0 {
        return Err(Error::Other(format!(
            "910B BF16 causal convolution SiLU launch failed: {status}"
        )));
    }
    Ok(Some(output))
}
