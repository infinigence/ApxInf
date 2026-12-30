use std::ffi::c_void;

use apxinf_core::{DType, Error, Result, Tensor};

use crate::runtime::execution::{context::AscendNewContext, transfers::to_npu};

use super::{device_ptr, validate_bindings, Bf16NzWeight};

const ROWS: usize = 868;
const INNER: usize = 1024;
const WIDTH: usize = 4096;
const CORES: u32 = 20;
const SCRATCH: usize = CORES as usize * 2 * 192 * 128;
const FRACTAL: usize = 16;
const PACKED_SHAPE: [usize; 4] = [WIDTH / FRACTAL, ROWS.div_ceil(FRACTAL), FRACTAL, FRACTAL];

/// An immutable NZ projection weight and FP32 accumulator bias for a BF16 GELU MLP.
pub struct BiasGeluBf16Weight {
    weight: Bf16NzWeight,
    bias: Tensor,
}

impl BiasGeluBf16Weight {
    pub fn try_pack(
        ctx: &AscendNewContext,
        weight: &Tensor,
        host_bias: &Tensor,
    ) -> Result<Option<Self>> {
        let &[inner, width] = weight.shape().dims() else {
            return Ok(None);
        };
        if weight.dtype() != DType::BF16
            || !matches!((inner, width), (INNER, WIDTH) | (WIDTH, INNER))
            || host_bias.dtype() != DType::BF16
            || host_bias.shape().dims() != [width]
            || !supported(ctx)
        {
            return Ok(None);
        }
        let bias = Tensor::from_f32(vec![width], &host_bias.to_f32_vec()?)?;
        Ok(Some(Self {
            weight: Bf16NzWeight::pack(ctx, weight)?,
            bias: ctx.retain_output(&to_npu(&bias, ctx.device_id())?)?,
        }))
    }
}

/// Reusable staging tiles and packed GELU activation, private to the two projections.
pub struct BiasGeluBf16Scratch {
    tiles: Tensor,
    activation: Tensor,
}

extern "C" {
    fn aclrtlaunch_apxinf_gemm_bias_gelu_bf16_910b(
        blocks: u32,
        stream: *mut c_void,
        input: *mut c_void,
        weight: *mut c_void,
        bias: *mut c_void,
        scratch: *mut c_void,
        output: *mut c_void,
    ) -> u32;

    fn aclrtlaunch_apxinf_gemm_bias_from_nz_bf16_910b(
        blocks: u32,
        stream: *mut c_void,
        input: *mut c_void,
        weight: *mut c_void,
        bias: *mut c_void,
        output: *mut c_void,
    ) -> u32;
}

fn supported(ctx: &AscendNewContext) -> bool {
    ctx.ensure_context();
    super::super::supports_910b4_1_kernels()
}

/// Scratch shared across sequential 868-row biased GELU projections on one stream.
pub fn try_allocate_bias_gelu_mlp_bf16_scratch(
    ctx: &AscendNewContext,
    rows: usize,
    inner: usize,
    width: usize,
) -> Result<Option<BiasGeluBf16Scratch>> {
    if (rows, inner, width) != (ROWS, INNER, WIDTH) || !supported(ctx) {
        return Ok(None);
    }
    Ok(Some(BiasGeluBf16Scratch {
        tiles: ctx.allocate_output(vec![SCRATCH].into(), DType::BF16)?,
        activation: ctx.allocate_output(PACKED_SHAPE.to_vec().into(), DType::BF16)?,
    }))
}

/// Apply a biased BF16 projection, rounded tanh GELU, and a biased down projection.
/// Both projections add bias in the FP32 accumulator before rounding.
pub fn gemm_bias_gelu_mlp_bf16(
    ctx: &AscendNewContext,
    input: &Tensor,
    up: &BiasGeluBf16Weight,
    down: &BiasGeluBf16Weight,
    scratch: &mut BiasGeluBf16Scratch,
    output: &mut Tensor,
) -> Result<()> {
    if input.shape().dims() != [ROWS, INNER]
        || up.weight.logical_shape().dims() != [INNER, WIDTH]
        || down.weight.logical_shape().dims() != [WIDTH, INNER]
        || output.shape().dims() != [ROWS, INNER]
        || input.dtype() != DType::BF16
        || output.dtype() != DType::BF16
        || !supported(ctx)
    {
        return Err(Error::Contract("incompatible 910B BF16 biased GELU MLP"));
    }
    validate_bindings(
        ctx,
        &[
            input,
            &up.weight.storage,
            &up.bias,
            &down.weight.storage,
            &down.bias,
        ],
        &[&scratch.tiles, &scratch.activation, output],
    )?;
    let address = |tensor: &Tensor| {
        let ptr = device_ptr(tensor)?;
        let storage = tensor.storage().as_gpu().ok_or(Error::Contract(
            "910B BF16 biased GELU projection requires device storage",
        ))?;
        if ptr == 0 || ptr % 32 != 0 || storage.len() < tensor.size_in_bytes() {
            return Err(Error::Contract("invalid 910B BF16 biased GELU storage"));
        }
        Ok(ptr as *mut c_void)
    };
    let activation = address(&scratch.activation)?;
    let down_weight = address(&down.weight.storage)?;
    let down_bias = address(&down.bias)?;
    let output = address(output)?;
    let stream = ctx.raw_stream();
    let status = unsafe {
        aclrtlaunch_apxinf_gemm_bias_gelu_bf16_910b(
            CORES,
            stream,
            address(input)?,
            address(&up.weight.storage)?,
            address(&up.bias)?,
            address(&scratch.tiles)?,
            activation,
        )
    };
    if status != 0 {
        return Err(Error::Other(format!(
            "910B BF16 biased GELU projection launch failed: {status}"
        )));
    }
    let status = unsafe {
        aclrtlaunch_apxinf_gemm_bias_from_nz_bf16_910b(
            CORES,
            stream,
            activation,
            down_weight,
            down_bias,
            output,
        )
    };
    if status != 0 {
        return Err(Error::Other(format!(
            "910B BF16 biased NZ projection launch failed: {status}"
        )));
    }
    Ok(())
}
