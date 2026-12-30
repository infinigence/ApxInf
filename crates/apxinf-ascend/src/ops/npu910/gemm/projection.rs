use std::ffi::c_void;

use apxinf_core::{DType, Error, Result, Tensor};

use crate::runtime::execution::context::AscendNewContext;

use super::{device_ptr, validate_bindings, Bf16NzWeight};

type Launch = unsafe extern "C" fn(u32, *mut c_void, *mut c_void, *mut c_void, *mut c_void) -> u32;

extern "C" {
    fn aclrtlaunch_apxinf_gemm_projection_528x2048x6144_bf16_910b(
        blocks: u32,
        stream: *mut c_void,
        input: *mut c_void,
        weight: *mut c_void,
        output: *mut c_void,
    ) -> u32;

    fn aclrtlaunch_apxinf_gemm_projection_528x2048x2048_bf16_910b(
        blocks: u32,
        stream: *mut c_void,
        input: *mut c_void,
        weight: *mut c_void,
        output: *mut c_void,
    ) -> u32;

    fn aclrtlaunch_apxinf_gemm_projection_528x2048x5120_bf16_910b(
        blocks: u32,
        stream: *mut c_void,
        input: *mut c_void,
        weight: *mut c_void,
        output: *mut c_void,
    ) -> u32;

    fn aclrtlaunch_apxinf_gemm_projection_528x2048x32_bf16_910b(
        blocks: u32,
        stream: *mut c_void,
        input: *mut c_void,
        weight: *mut c_void,
        output: *mut c_void,
    ) -> u32;

    fn aclrtlaunch_apxinf_gemm_projection_868x1024x3072_bf16_910b(
        blocks: u32,
        stream: *mut c_void,
        input: *mut c_void,
        weight: *mut c_void,
        output: *mut c_void,
    ) -> u32;

    fn aclrtlaunch_apxinf_gemm_projection_868x1024x1024_bf16_910b(
        blocks: u32,
        stream: *mut c_void,
        input: *mut c_void,
        weight: *mut c_void,
        output: *mut c_void,
    ) -> u32;

    fn aclrtlaunch_apxinf_gemm_projection_448x2048x6144_bf16_910b(
        blocks: u32,
        stream: *mut c_void,
        input: *mut c_void,
        weight: *mut c_void,
        output: *mut c_void,
    ) -> u32;

    fn aclrtlaunch_apxinf_gemm_projection_448x2048x2048_bf16_910b(
        blocks: u32,
        stream: *mut c_void,
        input: *mut c_void,
        weight: *mut c_void,
        output: *mut c_void,
    ) -> u32;

    fn aclrtlaunch_apxinf_gemm_projection_448x2048x5120_bf16_910b(
        blocks: u32,
        stream: *mut c_void,
        input: *mut c_void,
        weight: *mut c_void,
        output: *mut c_void,
    ) -> u32;

    fn aclrtlaunch_apxinf_gemm_projection_448x2048x32_bf16_910b(
        blocks: u32,
        stream: *mut c_void,
        input: *mut c_void,
        weight: *mut c_void,
        output: *mut c_void,
    ) -> u32;

    fn aclrtlaunch_apxinf_gemm_projection_384x2048x6144_bf16_910b(
        blocks: u32,
        stream: *mut c_void,
        input: *mut c_void,
        weight: *mut c_void,
        output: *mut c_void,
    ) -> u32;

    fn aclrtlaunch_apxinf_gemm_projection_384x2048x2048_bf16_910b(
        blocks: u32,
        stream: *mut c_void,
        input: *mut c_void,
        weight: *mut c_void,
        output: *mut c_void,
    ) -> u32;

    fn aclrtlaunch_apxinf_gemm_projection_384x2048x5120_bf16_910b(
        blocks: u32,
        stream: *mut c_void,
        input: *mut c_void,
        weight: *mut c_void,
        output: *mut c_void,
    ) -> u32;

    fn aclrtlaunch_apxinf_gemm_projection_384x2048x32_bf16_910b(
        blocks: u32,
        stream: *mut c_void,
        input: *mut c_void,
        weight: *mut c_void,
        output: *mut c_void,
    ) -> u32;

    fn aclrtlaunch_apxinf_gemm_projection_320x2048x6144_bf16_910b(
        blocks: u32,
        stream: *mut c_void,
        input: *mut c_void,
        weight: *mut c_void,
        output: *mut c_void,
    ) -> u32;

    fn aclrtlaunch_apxinf_gemm_projection_320x2048x2048_bf16_910b(
        blocks: u32,
        stream: *mut c_void,
        input: *mut c_void,
        weight: *mut c_void,
        output: *mut c_void,
    ) -> u32;

    fn aclrtlaunch_apxinf_gemm_projection_320x2048x5120_bf16_910b(
        blocks: u32,
        stream: *mut c_void,
        input: *mut c_void,
        weight: *mut c_void,
        output: *mut c_void,
    ) -> u32;

    fn aclrtlaunch_apxinf_gemm_projection_320x2048x32_bf16_910b(
        blocks: u32,
        stream: *mut c_void,
        input: *mut c_void,
        weight: *mut c_void,
        output: *mut c_void,
    ) -> u32;

    fn aclrtlaunch_apxinf_gemm_projection_16x2048x1024_bf16_910b(
        blocks: u32,
        stream: *mut c_void,
        input: *mut c_void,
        weight: *mut c_void,
        output: *mut c_void,
    ) -> u32;

    fn aclrtlaunch_apxinf_gemm_projection_16x1024x5120_bf16_910b(
        blocks: u32,
        stream: *mut c_void,
        input: *mut c_void,
        weight: *mut c_void,
        output: *mut c_void,
    ) -> u32;
}

fn launch_for(rows: usize, inner: usize, columns: usize) -> Option<(u32, Launch)> {
    match (rows, inner, columns) {
        (528, 2048, 6144) => Some((
            20,
            aclrtlaunch_apxinf_gemm_projection_528x2048x6144_bf16_910b,
        )),
        (528, 2048, 2048) => Some((
            20,
            aclrtlaunch_apxinf_gemm_projection_528x2048x2048_bf16_910b,
        )),
        (528, 2048, 5120) => Some((
            20,
            aclrtlaunch_apxinf_gemm_projection_528x2048x5120_bf16_910b,
        )),
        (528, 2048, 32) => Some((5, aclrtlaunch_apxinf_gemm_projection_528x2048x32_bf16_910b)),
        (868, 1024, 3072) => Some((
            20,
            aclrtlaunch_apxinf_gemm_projection_868x1024x3072_bf16_910b,
        )),
        (868, 1024, 1024) => Some((
            20,
            aclrtlaunch_apxinf_gemm_projection_868x1024x1024_bf16_910b,
        )),
        (448, 2048, 6144) => Some((
            20,
            aclrtlaunch_apxinf_gemm_projection_448x2048x6144_bf16_910b,
        )),
        (448, 2048, 2048) => Some((
            20,
            aclrtlaunch_apxinf_gemm_projection_448x2048x2048_bf16_910b,
        )),
        (448, 2048, 5120) => Some((
            20,
            aclrtlaunch_apxinf_gemm_projection_448x2048x5120_bf16_910b,
        )),
        (448, 2048, 32) => Some((
            4,
            aclrtlaunch_apxinf_gemm_projection_448x2048x32_bf16_910b,
        )),
        (384, 2048, 6144) => Some((
            20,
            aclrtlaunch_apxinf_gemm_projection_384x2048x6144_bf16_910b,
        )),
        (384, 2048, 2048) => Some((
            20,
            aclrtlaunch_apxinf_gemm_projection_384x2048x2048_bf16_910b,
        )),
        (384, 2048, 5120) => Some((
            20,
            aclrtlaunch_apxinf_gemm_projection_384x2048x5120_bf16_910b,
        )),
        (384, 2048, 32) => Some((5, aclrtlaunch_apxinf_gemm_projection_384x2048x32_bf16_910b)),
        (320, 2048, 6144) => Some((
            20,
            aclrtlaunch_apxinf_gemm_projection_320x2048x6144_bf16_910b,
        )),
        (320, 2048, 2048) => Some((
            20,
            aclrtlaunch_apxinf_gemm_projection_320x2048x2048_bf16_910b,
        )),
        (320, 2048, 5120) => Some((
            20,
            aclrtlaunch_apxinf_gemm_projection_320x2048x5120_bf16_910b,
        )),
        (320, 2048, 32) => Some((10, aclrtlaunch_apxinf_gemm_projection_320x2048x32_bf16_910b)),
        (16, 2048, 1024) => Some((
            16,
            aclrtlaunch_apxinf_gemm_projection_16x2048x1024_bf16_910b,
        )),
        (16, 1024, 5120) => Some((
            20,
            aclrtlaunch_apxinf_gemm_projection_16x1024x5120_bf16_910b,
        )),
        _ => None,
    }
}

/// Multiply a BF16 activation by a packed NZ BF16 weight and write the
/// row-major BF16 projection. Returns false for unsupported geometries.
pub fn try_gemm_weight_nz_bf16(
    ctx: &AscendNewContext,
    input: &Tensor,
    weight: &Bf16NzWeight,
    output: &mut Tensor,
) -> Result<bool> {
    let ([m, k], [wk, n], [om, on]) = (
        input.shape().dims(),
        weight.logical_shape().dims(),
        output.shape().dims(),
    ) else {
        return Ok(false);
    };
    if *wk != *k || *om != *m || *on != *n {
        return Ok(false);
    }
    let Some((blocks, launch)) = launch_for(*m, *k, *n) else {
        return Ok(false);
    };
    if input.dtype() != DType::BF16
        || output.dtype() != DType::BF16
        || !super::super::supports_910b4_1_kernels()
    {
        return Ok(false);
    }
    validate_bindings(ctx, &[input, &weight.storage], &[output])?;
    let status = unsafe {
        launch(
            blocks,
            ctx.raw_stream(),
            device_ptr(input)? as *mut c_void,
            device_ptr(&weight.storage)? as *mut c_void,
            device_ptr(output)? as *mut c_void,
        )
    };
    if status != 0 {
        return Err(Error::Other(format!(
            "910B BF16 projection launch failed: {status}"
        )));
    }
    Ok(true)
}
