//! Native 910B W8A8 kernels for the 384-row Nano short-prefill path.
//!
//! The Cube side runs INT8 x INT8 -> INT32 projections against FRACTAL_NZ
//! weights; the Vector side applies the per-output-channel and per-token
//! scales, rounds to BF16 and optionally fuses the rounded SwiGLU. The
//! dynamic quantizer produces the matching per-token INT8 codes and scales.

use std::ffi::c_void;

use apxinf_core::{DType, Device, Error, Result, Shape, Storage, Tensor};

use crate::runtime::execution::context::AscendNewContext;

pub const INT8_BLOCKS: u32 = 20;
// 192x128 tiles keep the 96 KiB L0C footprint of the earlier 96x256 tiles
// while halving the weight row-band rereads (RowTiles 4 -> 2).
const TILE_ROWS: usize = 192;
const TILE_COLS: usize = 128;
const SLOTS: usize = 2;
const SLOT_TILES: usize = 2;
/// INT32 elements for every cube core's two slots of up to two tiles.
pub const INT8_SCRATCH_ELEMENTS: usize =
    INT8_BLOCKS as usize * SLOTS * SLOT_TILES * TILE_ROWS * TILE_COLS;
// 320-row variants tile 160x128 (two row bands) over the same 20 blocks,
// keeping the two-row-band weight reuse and wave count of the 384-row tiles.
const TILE_ROWS_320: usize = 160;
pub const INT8_320_SCRATCH_ELEMENTS: usize =
    INT8_BLOCKS as usize * SLOTS * SLOT_TILES * TILE_ROWS_320 * TILE_COLS;

type ProjectionLaunch = unsafe extern "C" fn(
    blocks: u32,
    stream: *mut c_void,
    input: *mut c_void,
    weight: *mut c_void,
    row_scales: *mut c_void,
    channel_scales: *mut c_void,
    staging: *mut c_void,
    output: *mut c_void,
) -> u32;

type QuantLaunch = unsafe extern "C" fn(
    blocks: u32,
    stream: *mut c_void,
    input: *mut c_void,
    codes: *mut c_void,
    scales: *mut c_void,
    rows: u32,
) -> u32;

extern "C" {
    fn aclrtlaunch_apxinf_w8a8_384x2048x6144_910b(
        blocks: u32,
        stream: *mut c_void,
        input: *mut c_void,
        weight: *mut c_void,
        row_scales: *mut c_void,
        channel_scales: *mut c_void,
        staging: *mut c_void,
        output: *mut c_void,
    ) -> u32;
    fn aclrtlaunch_apxinf_w8a8_384x2048x2048_910b(
        blocks: u32,
        stream: *mut c_void,
        input: *mut c_void,
        weight: *mut c_void,
        row_scales: *mut c_void,
        channel_scales: *mut c_void,
        staging: *mut c_void,
        output: *mut c_void,
    ) -> u32;
    fn aclrtlaunch_apxinf_w8a8_384x2048x5120_910b(
        blocks: u32,
        stream: *mut c_void,
        input: *mut c_void,
        weight: *mut c_void,
        row_scales: *mut c_void,
        channel_scales: *mut c_void,
        staging: *mut c_void,
        output: *mut c_void,
    ) -> u32;
    fn aclrtlaunch_apxinf_w8a8_384x2048x512_910b(
        blocks: u32,
        stream: *mut c_void,
        input: *mut c_void,
        weight: *mut c_void,
        row_scales: *mut c_void,
        channel_scales: *mut c_void,
        staging: *mut c_void,
        output: *mut c_void,
    ) -> u32;
    fn aclrtlaunch_apxinf_w8a8_384x6144x2048_910b(
        blocks: u32,
        stream: *mut c_void,
        input: *mut c_void,
        weight: *mut c_void,
        row_scales: *mut c_void,
        channel_scales: *mut c_void,
        staging: *mut c_void,
        output: *mut c_void,
    ) -> u32;
    fn aclrtlaunch_apxinf_gate_up_swiglu_384_int8_910b(
        blocks: u32,
        stream: *mut c_void,
        input: *mut c_void,
        weight: *mut c_void,
        row_scales: *mut c_void,
        channel_scales: *mut c_void,
        staging: *mut c_void,
        output: *mut c_void,
    ) -> u32;
    fn aclrtlaunch_apxinf_w8a8_320x2048x6144_910b(
        blocks: u32,
        stream: *mut c_void,
        input: *mut c_void,
        weight: *mut c_void,
        row_scales: *mut c_void,
        channel_scales: *mut c_void,
        staging: *mut c_void,
        output: *mut c_void,
    ) -> u32;
    fn aclrtlaunch_apxinf_w8a8_320x2048x2048_910b(
        blocks: u32,
        stream: *mut c_void,
        input: *mut c_void,
        weight: *mut c_void,
        row_scales: *mut c_void,
        channel_scales: *mut c_void,
        staging: *mut c_void,
        output: *mut c_void,
    ) -> u32;
    fn aclrtlaunch_apxinf_w8a8_320x2048x5120_910b(
        blocks: u32,
        stream: *mut c_void,
        input: *mut c_void,
        weight: *mut c_void,
        row_scales: *mut c_void,
        channel_scales: *mut c_void,
        staging: *mut c_void,
        output: *mut c_void,
    ) -> u32;
    fn aclrtlaunch_apxinf_w8a8_320x2048x512_910b(
        blocks: u32,
        stream: *mut c_void,
        input: *mut c_void,
        weight: *mut c_void,
        row_scales: *mut c_void,
        channel_scales: *mut c_void,
        staging: *mut c_void,
        output: *mut c_void,
    ) -> u32;
    fn aclrtlaunch_apxinf_w8a8_320x6144x2048_910b(
        blocks: u32,
        stream: *mut c_void,
        input: *mut c_void,
        weight: *mut c_void,
        row_scales: *mut c_void,
        channel_scales: *mut c_void,
        staging: *mut c_void,
        output: *mut c_void,
    ) -> u32;
    fn aclrtlaunch_apxinf_gate_up_swiglu_320_int8_910b(
        blocks: u32,
        stream: *mut c_void,
        input: *mut c_void,
        weight: *mut c_void,
        row_scales: *mut c_void,
        channel_scales: *mut c_void,
        staging: *mut c_void,
        output: *mut c_void,
    ) -> u32;
    fn aclrtlaunch_apxinf_dynamic_quant_2048_bf16_910b(
        blocks: u32,
        stream: *mut c_void,
        input: *mut c_void,
        codes: *mut c_void,
        scales: *mut c_void,
        rows: u32,
    ) -> u32;
    fn aclrtlaunch_apxinf_dynamic_quant_6144_bf16_910b(
        blocks: u32,
        stream: *mut c_void,
        input: *mut c_void,
        codes: *mut c_void,
        scales: *mut c_void,
        rows: u32,
    ) -> u32;
    fn aclrtlaunch_apxinf_dynamic_quant_6144_320_bf16_910b(
        blocks: u32,
        stream: *mut c_void,
        input: *mut c_void,
        codes: *mut c_void,
        scales: *mut c_void,
        rows: u32,
    ) -> u32;
}

/// Allocate the shared INT32 staging buffer for the native W8A8 kernels.
pub fn allocate_int8_scratch(ctx: &AscendNewContext) -> Result<Tensor> {
    ctx.allocate_output(Shape::new(vec![INT8_SCRATCH_ELEMENTS]), DType::I32)
}

fn address(tensor: &Tensor, ctx: &AscendNewContext) -> Result<(*mut c_void, usize)> {
    if tensor.device() != Device::Npu(ctx.device_id()) {
        return Err(Error::Contract(
            "910B INT8 operand must be on the context NPU".into(),
        ));
    }
    let Storage::Gpu { handle, .. } = tensor.storage() else {
        return Err(Error::Contract(
            "910B INT8 operand requires device storage".into(),
        ));
    };
    let ptr = handle.ptr();
    let size = tensor.size_in_bytes();
    if ptr == 0 || ptr % 32 != 0 || handle.len() < size {
        return Err(Error::Contract("invalid 910B INT8 operand storage".into()));
    }
    Ok((ptr as *mut c_void, size))
}

fn check_disjoint(regions: &[(*mut c_void, usize)]) -> Result<()> {
    for (i, &(a_ptr, a_len)) in regions.iter().enumerate() {
        let a_start = a_ptr as usize;
        let a_end = a_start
            .checked_add(a_len)
            .ok_or(Error::Contract("910B INT8 address overflow".into()))?;
        for &(b_ptr, b_len) in &regions[i + 1..] {
            let b_start = b_ptr as usize;
            let b_end = b_start
                .checked_add(b_len)
                .ok_or(Error::Contract("910B INT8 address overflow".into()))?;
            if a_start < b_end && b_start < a_end {
                return Err(Error::Contract("910B INT8 operands must not alias".into()));
            }
        }
    }
    Ok(())
}

/// BF16 `[M, K]` -> INT8 codes `[M, K]` + F32 per-row scales `[M]`.
pub fn dynamic_quantize_bf16(
    ctx: &AscendNewContext,
    input: &Tensor,
    codes: &mut Tensor,
    scales: &mut Tensor,
) -> Result<bool> {
    let dims = input.shape().dims();
    if dims.len() != 2
        || dims.contains(&0)
        || input.dtype() != DType::BF16
        || codes.dtype() != DType::I8
        || codes.shape().dims() != dims
        || scales.dtype() != DType::F32
        || scales.shape().dims() != [dims[0]]
    {
        return Ok(false);
    }
    let (rows, cols) = (dims[0], dims[1]);
    let (rows_per_block, launch): (usize, QuantLaunch) = match cols {
        2048 => (24, aclrtlaunch_apxinf_dynamic_quant_2048_bf16_910b),
        6144 if rows == 320 => (8, aclrtlaunch_apxinf_dynamic_quant_6144_320_bf16_910b),
        6144 => (10, aclrtlaunch_apxinf_dynamic_quant_6144_bf16_910b),
        _ => return Ok(false),
    };
    let blocks = rows.div_ceil(rows_per_block);
    if blocks == 0 || blocks > 40 {
        return Ok(false);
    }
    let input = address(input, ctx)?;
    let codes = address(codes, ctx)?;
    let scales = address(scales, ctx)?;
    check_disjoint(&[codes, scales, input])?;
    let status = unsafe {
        launch(
            blocks as u32,
            ctx.raw_stream(),
            input.0,
            codes.0,
            scales.0,
            rows as u32,
        )
    };
    if status != 0 {
        return Err(Error::Other(format!(
            "910B INT8 dynamic quant launch failed: {status}"
        )));
    }
    Ok(true)
}

/// 384-row W8A8 projection with a FRACTAL_NZ `[N/32, K/16, 16, 32]` weight.
#[allow(clippy::too_many_arguments)]
pub fn w8a8_projection_384(
    ctx: &AscendNewContext,
    input: &Tensor,
    row_scales: &Tensor,
    weight_nz: &Tensor,
    channel_scales: &Tensor,
    scratch: &Tensor,
    output: &mut Tensor,
) -> Result<bool> {
    let a_dims = input.shape().dims();
    let out_dims = output.shape().dims();
    if a_dims.len() != 2
        || out_dims.len() != 2
        || a_dims[0] != 384
        || out_dims[0] != 384
        || input.dtype() != DType::I8
        || output.dtype() != DType::BF16
    {
        return Ok(false);
    }
    let (k, n) = (a_dims[1], out_dims[1]);
    if k == 0
        || n == 0
        || k % 16 != 0
        || n % 32 != 0
        || weight_nz.dtype() != DType::I8
        || weight_nz.shape().dims() != [n / 32, k / 16, 16, 32]
        || row_scales.dtype() != DType::F32
        || row_scales.shape().dims() != [384]
        || channel_scales.dtype() != DType::F32
        || channel_scales.shape().dims() != [n]
        || scratch.dtype() != DType::I32
        || scratch.shape().numel() < INT8_SCRATCH_ELEMENTS
    {
        return Ok(false);
    }
    let launch: ProjectionLaunch = match (k, n) {
        (2048, 6144) => aclrtlaunch_apxinf_w8a8_384x2048x6144_910b,
        (2048, 2048) => aclrtlaunch_apxinf_w8a8_384x2048x2048_910b,
        (2048, 5120) => aclrtlaunch_apxinf_w8a8_384x2048x5120_910b,
        (2048, 512) => aclrtlaunch_apxinf_w8a8_384x2048x512_910b,
        (6144, 2048) => aclrtlaunch_apxinf_w8a8_384x6144x2048_910b,
        _ => return Ok(false),
    };
    let blocks = ((384 / TILE_ROWS) * (n / TILE_COLS)).min(INT8_BLOCKS as usize) as u32;
    launch_projection(
        ctx,
        launch,
        blocks,
        input,
        weight_nz,
        row_scales,
        channel_scales,
        scratch,
        output,
    )
}

/// 384-row fused gate/up W8A8 projection with rounded BF16 SwiGLU.
#[allow(clippy::too_many_arguments)]
pub fn gate_up_swiglu_384(
    ctx: &AscendNewContext,
    input: &Tensor,
    row_scales: &Tensor,
    weight_nz: &Tensor,
    channel_scales: &Tensor,
    scratch: &Tensor,
    output: &mut Tensor,
) -> Result<bool> {
    let a_dims = input.shape().dims();
    let out_dims = output.shape().dims();
    if a_dims != [384, 2048]
        || out_dims != [384, 6144]
        || input.dtype() != DType::I8
        || output.dtype() != DType::BF16
        || weight_nz.dtype() != DType::I8
        || weight_nz.shape().dims() != [384, 128, 16, 32]
        || row_scales.dtype() != DType::F32
        || row_scales.shape().dims() != [384]
        || channel_scales.dtype() != DType::F32
        || channel_scales.shape().dims() != [12288]
        || scratch.dtype() != DType::I32
        || scratch.shape().numel() < INT8_SCRATCH_ELEMENTS
    {
        return Ok(false);
    }
    launch_projection(
        ctx,
        aclrtlaunch_apxinf_gate_up_swiglu_384_int8_910b,
        INT8_BLOCKS,
        input,
        weight_nz,
        row_scales,
        channel_scales,
        scratch,
        output,
    )
}

/// 320-row W8A8 projection with a FRACTAL_NZ `[N/32, K/16, 16, 32]` weight.
#[allow(clippy::too_many_arguments)]
pub fn w8a8_projection_320(
    ctx: &AscendNewContext,
    input: &Tensor,
    row_scales: &Tensor,
    weight_nz: &Tensor,
    channel_scales: &Tensor,
    scratch: &Tensor,
    output: &mut Tensor,
) -> Result<bool> {
    let a_dims = input.shape().dims();
    let out_dims = output.shape().dims();
    if a_dims.len() != 2
        || out_dims.len() != 2
        || a_dims[0] != 320
        || out_dims[0] != 320
        || input.dtype() != DType::I8
        || output.dtype() != DType::BF16
    {
        return Ok(false);
    }
    let (k, n) = (a_dims[1], out_dims[1]);
    if k == 0
        || n == 0
        || k % 16 != 0
        || n % 32 != 0
        || weight_nz.dtype() != DType::I8
        || weight_nz.shape().dims() != [n / 32, k / 16, 16, 32]
        || row_scales.dtype() != DType::F32
        || row_scales.shape().dims() != [320]
        || channel_scales.dtype() != DType::F32
        || channel_scales.shape().dims() != [n]
        || scratch.dtype() != DType::I32
        || scratch.shape().numel() < INT8_320_SCRATCH_ELEMENTS
    {
        return Ok(false);
    }
    let launch: ProjectionLaunch = match (k, n) {
        (2048, 6144) => aclrtlaunch_apxinf_w8a8_320x2048x6144_910b,
        (2048, 2048) => aclrtlaunch_apxinf_w8a8_320x2048x2048_910b,
        (2048, 5120) => aclrtlaunch_apxinf_w8a8_320x2048x5120_910b,
        (2048, 512) => aclrtlaunch_apxinf_w8a8_320x2048x512_910b,
        (6144, 2048) => aclrtlaunch_apxinf_w8a8_320x6144x2048_910b,
        _ => return Ok(false),
    };
    launch_projection(
        ctx,
        launch,
        INT8_BLOCKS,
        input,
        weight_nz,
        row_scales,
        channel_scales,
        scratch,
        output,
    )
}

/// 320-row fused gate/up W8A8 projection with rounded BF16 SwiGLU.
#[allow(clippy::too_many_arguments)]
pub fn gate_up_swiglu_320(
    ctx: &AscendNewContext,
    input: &Tensor,
    row_scales: &Tensor,
    weight_nz: &Tensor,
    channel_scales: &Tensor,
    scratch: &Tensor,
    output: &mut Tensor,
) -> Result<bool> {
    let a_dims = input.shape().dims();
    let out_dims = output.shape().dims();
    if a_dims != [320, 2048]
        || out_dims != [320, 6144]
        || input.dtype() != DType::I8
        || output.dtype() != DType::BF16
        || weight_nz.dtype() != DType::I8
        || weight_nz.shape().dims() != [384, 128, 16, 32]
        || row_scales.dtype() != DType::F32
        || row_scales.shape().dims() != [320]
        || channel_scales.dtype() != DType::F32
        || channel_scales.shape().dims() != [12288]
        || scratch.dtype() != DType::I32
        || scratch.shape().numel() < INT8_320_SCRATCH_ELEMENTS
    {
        return Ok(false);
    }
    launch_projection(
        ctx,
        aclrtlaunch_apxinf_gate_up_swiglu_320_int8_910b,
        INT8_BLOCKS,
        input,
        weight_nz,
        row_scales,
        channel_scales,
        scratch,
        output,
    )
}

#[allow(clippy::too_many_arguments)]
fn launch_projection(
    ctx: &AscendNewContext,
    launch: ProjectionLaunch,
    blocks: u32,
    input: &Tensor,
    weight: &Tensor,
    row_scales: &Tensor,
    channel_scales: &Tensor,
    scratch: &Tensor,
    output: &Tensor,
) -> Result<bool> {
    let input = address(input, ctx)?;
    let weight = address(weight, ctx)?;
    let rows = address(row_scales, ctx)?;
    let channels = address(channel_scales, ctx)?;
    let staging = address(scratch, ctx)?;
    let out = address(output, ctx)?;
    check_disjoint(&[out, staging, input, weight, rows, channels])?;
    let status = unsafe {
        launch(
            blocks,
            ctx.raw_stream(),
            input.0,
            weight.0,
            rows.0,
            channels.0,
            staging.0,
            out.0,
        )
    };
    if status != 0 {
        return Err(Error::Other(format!(
            "910B INT8 W8A8 launch failed: {status}"
        )));
    }
    Ok(true)
}
