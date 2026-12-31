use std::ffi::c_void;

use apxinf_core::{DType, Error, Result, Tensor};

use crate::runtime::execution::{context::AscendNewContext, transfers::to_npu};

use super::{device_ptr, validate_bindings, Bf16NzWeight};

const SHORT_ROWS: usize = 16;
const SHORT_INNER: usize = 1024;
const SHORT_WIDTH: usize = 2048;
const PAIRED_COLUMNS: usize = 128;
const PACKED_ROWS: usize = 528;
const PACKED_ROWS_448: usize = 448;
const PACKED_ROWS_384: usize = 384;
const PACKED_WIDTH: usize = 6144;
const PACKED_CORES: u32 = 20;
const FRACTAL: usize = 16;

/// Immutable BF16 gate/up weights packed for the short-row paired projection.
pub struct InterleavedGateUpBf16Weight(Bf16NzWeight);

impl InterleavedGateUpBf16Weight {
    /// Prepare gate/up weights supplied as a host matrix [2 * width, inner].
    /// The prepared layout is usable only at the given row count.
    pub fn try_pack(ctx: &AscendNewContext, rows: usize, weight: &Tensor) -> Result<Option<Self>> {
        if rows != SHORT_ROWS
            || weight.shape().dims() != [2 * SHORT_WIDTH, SHORT_INNER]
            || weight.dtype() != DType::BF16
            || tiling(ctx, rows, SHORT_INNER, SHORT_WIDTH).is_none()
        {
            return Ok(None);
        }
        let source = weight.as_bf16()?;
        let columns = 2 * SHORT_WIDTH;
        let mut packed = vec![source[0]; source.len()];
        for (column, input_weights) in source.chunks_exact(SHORT_INNER).enumerate() {
            let group = column / SHORT_WIDTH;
            let channel = column % SHORT_WIDTH;
            let tile = channel / PAIRED_COLUMNS;
            let packed_column = (2 * tile + group) * PAIRED_COLUMNS + channel % PAIRED_COLUMNS;
            for (k, &value) in input_weights.iter().enumerate() {
                packed[k * columns + packed_column] = value;
            }
        }
        let packed = Tensor::from_bf16((SHORT_INNER, columns), &packed)?;
        let device = to_npu(&packed, ctx.device_id())?;
        Bf16NzWeight::pack(ctx, &device).map(Self).map(Some)
    }
}

/// Weight layout selected by the gate/up projection geometry.
pub enum GateUpSwiGluWeight<'a> {
    Split(&'a Bf16NzWeight),
    Interleaved(&'a InterleavedGateUpBf16Weight),
}

type Launch = unsafe extern "C" fn(
    u32,
    *mut c_void,
    *mut c_void,
    *mut c_void,
    *mut c_void,
    *mut c_void,
) -> u32;

struct Tiling {
    cores: u32,
    scratch_elements: usize,
    launch: Launch,
}

/// Private projection tiles and BF16 activation storage for a rounded SwiGLU MLP.
pub struct SwiGluMlpBf16Scratch {
    tiles: Tensor,
    product: Tensor,
}

extern "C" {
    fn aclrtlaunch_apxinf_gate_up_swiglu_bf16_910b(
        blocks: u32,
        stream: *mut c_void,
        input: *mut c_void,
        weight: *mut c_void,
        scratch: *mut c_void,
        output: *mut c_void,
    ) -> u32;

    fn aclrtlaunch_apxinf_action_gate_up_swiglu_bf16_910b(
        blocks: u32,
        stream: *mut c_void,
        input: *mut c_void,
        weight: *mut c_void,
        scratch: *mut c_void,
        output: *mut c_void,
    ) -> u32;

    fn aclrtlaunch_apxinf_action_mlp_swiglu_bf16_910b(
        blocks: u32,
        stream: *mut c_void,
        input: *mut c_void,
        gate_up_weight: *mut c_void,
        down_weight: *mut c_void,
        scratch: *mut c_void,
        product: *mut c_void,
        output: *mut c_void,
    ) -> u32;

    fn aclrtlaunch_apxinf_gate_up_swiglu_448_bf16_910b(
        blocks: u32,
        stream: *mut c_void,
        input: *mut c_void,
        weight: *mut c_void,
        scratch: *mut c_void,
        output: *mut c_void,
    ) -> u32;

    fn aclrtlaunch_apxinf_gate_up_swiglu_384_bf16_910b(
        blocks: u32,
        stream: *mut c_void,
        input: *mut c_void,
        weight: *mut c_void,
        scratch: *mut c_void,
        output: *mut c_void,
    ) -> u32;

    fn aclrtlaunch_apxinf_swiglu_down_bf16_910b(
        blocks: u32,
        stream: *mut c_void,
        input: *mut c_void,
        weight: *mut c_void,
        output: *mut c_void,
    ) -> u32;

    fn aclrtlaunch_apxinf_swiglu_down_448_bf16_910b(
        blocks: u32,
        stream: *mut c_void,
        input: *mut c_void,
        weight: *mut c_void,
        output: *mut c_void,
    ) -> u32;

    fn aclrtlaunch_apxinf_swiglu_down_384_bf16_910b(
        blocks: u32,
        stream: *mut c_void,
        input: *mut c_void,
        weight: *mut c_void,
        output: *mut c_void,
    ) -> u32;
}

fn tiling(ctx: &AscendNewContext, rows: usize, inner: usize, width: usize) -> Option<Tiling> {
    // Every scratch slot contains one BF16 gate tile and one BF16 up tile.
    let (cores, slots, tile_rows, tile_cols, launch): (_, _, _, _, Launch) =
        match (rows, inner, width) {
            (PACKED_ROWS, 2048, PACKED_WIDTH) => (
                PACKED_CORES,
                2,
                128,
                256,
                aclrtlaunch_apxinf_gate_up_swiglu_bf16_910b,
            ),
            (PACKED_ROWS_448, 2048, PACKED_WIDTH) => (
                PACKED_CORES,
                2,
                128,
                256,
                aclrtlaunch_apxinf_gate_up_swiglu_448_bf16_910b,
            ),
            (PACKED_ROWS_384, 2048, PACKED_WIDTH) => (
                PACKED_CORES,
                2,
                128,
                256,
                aclrtlaunch_apxinf_gate_up_swiglu_384_bf16_910b,
            ),
            (SHORT_ROWS, SHORT_INNER, SHORT_WIDTH) => (
                16,
                1,
                16,
                PAIRED_COLUMNS,
                aclrtlaunch_apxinf_action_gate_up_swiglu_bf16_910b,
            ),
            _ => return None,
        };
    ctx.ensure_context();
    super::super::supports_910b4_1_kernels().then_some(Tiling {
        cores,
        scratch_elements: cores as usize * slots * 2 * tile_rows * tile_cols,
        launch,
    })
}

fn product_shape(rows: usize) -> &'static [usize] {
    if rows == PACKED_ROWS {
        &[
            PACKED_WIDTH / FRACTAL,
            PACKED_ROWS / FRACTAL,
            FRACTAL,
            FRACTAL,
        ]
    } else if rows == PACKED_ROWS_448 {
        &[
            PACKED_WIDTH / FRACTAL,
            PACKED_ROWS_448 / FRACTAL,
            FRACTAL,
            FRACTAL,
        ]
    } else if rows == PACKED_ROWS_384 {
        &[
            PACKED_WIDTH / FRACTAL,
            PACKED_ROWS_384 / FRACTAL,
            FRACTAL,
            FRACTAL,
        ]
    } else {
        &[SHORT_ROWS, SHORT_WIDTH]
    }
}

/// Scratch for the 910B4-1 BF16 gate/up, rounded SwiGLU and down projection.
pub fn try_allocate_swiglu_mlp_bf16_scratch(
    ctx: &AscendNewContext,
    rows: usize,
    inner: usize,
    width: usize,
) -> Result<Option<SwiGluMlpBf16Scratch>> {
    let Some(tiling) = tiling(ctx, rows, inner, width) else {
        return Ok(None);
    };
    Ok(Some(SwiGluMlpBf16Scratch {
        tiles: ctx.allocate_output(vec![tiling.scratch_elements].into(), DType::BF16)?,
        product: ctx.allocate_output(product_shape(rows).to_vec().into(), DType::BF16)?,
    }))
}

/// Project BF16 gate and up tiles, apply BF16 SwiGLU, then project down.
/// Both projections round before SiLU, which rounds before multiplication.
pub fn gemm_swiglu_mlp_bf16(
    ctx: &AscendNewContext,
    input: &Tensor,
    gate_up: GateUpSwiGluWeight<'_>,
    down: &Bf16NzWeight,
    scratch: &SwiGluMlpBf16Scratch,
    output: &mut Tensor,
) -> Result<()> {
    let (&[rows, inner], &[width, down_cols]) = (input.shape().dims(), down.logical_shape().dims())
    else {
        return Err(Error::Contract(
            "910B BF16 gate/up SwiGLU requires matrices",
        ));
    };
    let tiling = tiling(ctx, rows, inner, width).ok_or(Error::Contract(
        "unsupported 910B BF16 gate/up SwiGLU geometry",
    ))?;
    let weight = match (rows, gate_up) {
        (SHORT_ROWS, GateUpSwiGluWeight::Interleaved(weight)) => &weight.0,
        (PACKED_ROWS, GateUpSwiGluWeight::Split(weight)) => weight,
        (PACKED_ROWS_448, GateUpSwiGluWeight::Split(weight)) => weight,
        (PACKED_ROWS_384, GateUpSwiGluWeight::Split(weight)) => weight,
        _ => {
            return Err(Error::Contract(
                "incompatible 910B BF16 gate/up weight layout",
            ))
        }
    };
    if input.dtype() != DType::BF16
        || weight.logical_shape().dims() != [inner, 2 * width]
        || scratch.tiles.shape().dims() != [tiling.scratch_elements]
        || scratch.product.shape().dims() != product_shape(rows)
        || down_cols != inner
        || output.shape().dims() != [rows, down_cols]
        || output.dtype() != DType::BF16
    {
        return Err(Error::Contract(
            "incompatible 910B BF16 gate/up SwiGLU operands",
        ));
    }
    validate_bindings(
        ctx,
        &[input, &weight.storage, &down.storage],
        &[&scratch.tiles, &scratch.product, output],
    )?;
    let address = |tensor: &Tensor| {
        let ptr = device_ptr(tensor)?;
        let storage = tensor.storage().as_gpu().ok_or(Error::Contract(
            "910B BF16 gate/up SwiGLU requires device storage",
        ))?;
        if ptr == 0 || ptr % 32 != 0 || storage.len() < tensor.size_in_bytes() {
            return Err(Error::Contract("invalid 910B BF16 gate/up SwiGLU storage"));
        }
        Ok(ptr as *mut c_void)
    };
    let product = address(&scratch.product)?;
    if rows == SHORT_ROWS {
        // Single-launch Action MLP: gate/up + SwiGLU, global barrier, down.
        let status = unsafe {
            aclrtlaunch_apxinf_action_mlp_swiglu_bf16_910b(
                tiling.cores,
                ctx.raw_stream(),
                address(input)?,
                address(&weight.storage)?,
                address(&down.storage)?,
                address(&scratch.tiles)?,
                product,
                address(output)?,
            )
        };
        if status != 0 {
            return Err(Error::Other(format!(
                "910B BF16 action SwiGLU MLP launch failed: {status}"
            )));
        }
        return Ok(());
    }
    let packed_down = if rows == PACKED_ROWS || rows == PACKED_ROWS_448 || rows == PACKED_ROWS_384 {
        Some((address(&down.storage)?, address(output)?))
    } else {
        None
    };
    let status = unsafe {
        (tiling.launch)(
            tiling.cores,
            ctx.raw_stream(),
            address(input)?,
            address(&weight.storage)?,
            address(&scratch.tiles)?,
            product,
        )
    };
    if status != 0 {
        return Err(Error::Other(format!(
            "910B BF16 gate/up SwiGLU launch failed: {status}"
        )));
    }
    if let Some((weight, output_ptr)) = packed_down {
        type DownLaunch = unsafe extern "C" fn(
            u32,
            *mut c_void,
            *mut c_void,
            *mut c_void,
            *mut c_void,
        ) -> u32;
        let down_launch: DownLaunch = if rows == PACKED_ROWS {
            aclrtlaunch_apxinf_swiglu_down_bf16_910b
        } else if rows == PACKED_ROWS_448 {
            aclrtlaunch_apxinf_swiglu_down_448_bf16_910b
        } else {
            aclrtlaunch_apxinf_swiglu_down_384_bf16_910b
        };
        let status = unsafe {
            down_launch(
                PACKED_CORES,
                ctx.raw_stream(),
                product,
                weight,
                output_ptr,
            )
        };
        if status != 0 {
            return Err(Error::Other(format!(
                "910B BF16 packed SwiGLU down projection launch failed: {status}"
            )));
        }
        Ok(())
    } else {
        super::gemm_weight_nz(ctx, &scratch.product, down, output)
    }
}
