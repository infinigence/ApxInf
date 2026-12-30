//! W8A8 projections within the 910B fused composition.
use super::L3Policies;
use crate::ascend_pi05::backend::{ops, Context};
use crate::ascend_pi05::Bf16LinearWeights;
use apxinf_core::{DType, Error, Result, Shape, Tensor};

pub(super) fn project(
    ctx: &Context,
    policy: &L3Policies,
    input: &Tensor,
    weights: &Bf16LinearWeights,
    geglu: bool,
) -> Result<Tensor> {
    let a = input.shape().dims();
    let b = weights.weight.shape().dims();
    if a.len() != 2
        || b.len() != 2
        || input.dtype() != DType::BF16
        || weights.weight.dtype() != DType::I8
        || a[1] != b[0]
        || (geglu && b[1] % 2 != 0)
    {
        return Err(Error::Other(
            "PI0.5 W8A8 projection shape/dtype mismatch".into(),
        ));
    }
    let (codes, rows) = quantize(ctx, input)?;
    project_codes(ctx, policy, &codes, &rows, weights, geglu)
}

pub(super) fn quantize(ctx: &Context, input: &Tensor) -> Result<(Tensor, Tensor)> {
    let mut codes = ctx.allocate_output(input.shape().clone(), DType::I8)?;
    let mut rows = ctx.allocate_output(Shape::new(vec![input.shape().dims()[0]]), DType::F32)?;
    ops::dynamic_quantize(ctx, input, &mut codes, &mut rows)?;
    Ok((codes, rows))
}

pub(super) fn project_codes(
    ctx: &Context,
    policy: &L3Policies,
    codes: &Tensor,
    rows: &Tensor,
    weights: &Bf16LinearWeights,
    geglu: bool,
) -> Result<Tensor> {
    let m = codes.shape().dims()[0];
    let n = weights.weight.shape().dims()[1];
    let mut output = ctx.allocate_output(
        Shape::new(vec![m, if geglu { n / 2 } else { n }]),
        DType::BF16,
    )?;
    project_codes_into(ctx, policy, codes, rows, weights, geglu, &mut output)?;
    Ok(output)
}

pub(super) fn project_codes_into(
    ctx: &Context,
    policy: &L3Policies,
    codes: &Tensor,
    rows: &Tensor,
    weights: &Bf16LinearWeights,
    geglu: bool,
    output: &mut Tensor,
) -> Result<()> {
    let gemm = code_gemm_args(policy, codes, rows, weights, output)?;
    if geglu {
        ops::gemm_geglu(ctx, ops::GemmGegluArgs { gemm, bias: None })
    } else {
        ops::gemm(ctx, gemm)
    }
}

pub(super) fn code_gemm_args<'a>(
    policy: &L3Policies,
    codes: &'a Tensor,
    rows: &'a Tensor,
    weights: &'a Bf16LinearWeights,
    output: &'a mut Tensor,
) -> Result<ops::GemmArgs<'a>> {
    let channels = weights
        .channel_scales
        .as_ref()
        .ok_or_else(|| Error::Other("INT8 projection lacks channel scales".into()))?;
    let mut gemm = ops::GemmArgs::new(codes, &weights.weight, output);
    gemm.policy = policy.gemm.clone();
    gemm.weight_version = Some(ops::WeightVersion::new(1));
    gemm.quantization = ops::GemmQuantization::W8A8 {
        row_scales: rows,
        channel_scales: channels,
    };
    Ok(gemm)
}

#[cfg(feature = "ascend-910b-selective-int8")]
pub(super) fn wide_mlp_width(
    input: &Tensor,
    gate_up: &Bf16LinearWeights,
    down: &Bf16LinearWeights,
) -> Option<usize> {
    let [m, k] = *input.shape().dims() else {
        return None;
    };
    let [input_width, packed_width] = *gate_up.weight.shape().dims() else {
        return None;
    };
    let [down_width, _] = *down.weight.shape().dims() else {
        return None;
    };
    if input_width != k
        || gate_up.channel_scales.is_none()
        || down.channel_scales.is_none()
        || down_width != packed_width / 2
        || !ops::prefer_geglu_dynamic_quant(m, packed_width)
    {
        return None;
    }
    Some(down_width)
}

#[cfg(feature = "ascend-910b-selective-int8")]
pub(super) fn project_wide_mlp_down(
    ctx: &Context,
    policy: &L3Policies,
    gate_up: ops::GemmArgs<'_>,
    down: &Bf16LinearWeights,
    width: usize,
    scratch: &mut Option<(Tensor, Tensor)>,
) -> Result<Tensor> {
    let rows = gate_up.out.shape().dims()[0];
    let (codes, scales) = match scratch {
        Some(pair) if pair.0.shape().dims() == [rows, width] => pair,
        slot => slot.insert((
            ctx.allocate_output(Shape::new(vec![rows, width]), DType::I8)?,
            ctx.allocate_output(Shape::new(vec![rows]), DType::F32)?,
        )),
    };
    if !ops::try_w8a8_geglu_dynamic_quant(ctx, &gate_up, codes, scales)? {
        // Retain a view of the staging tensor for the ordinary GeGLU consumer.
        let packed = gate_up.out.clone();
        ops::gemm(ctx, gate_up)?;
        ops::geglu_dynamic_quant(ctx, &packed, codes, scales)?;
    }
    project_codes(ctx, policy, codes, scales, down, false)
}
