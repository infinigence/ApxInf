//! FP8 W8A8 projections for the language backbone, dispatched from the BF16
//! residual composition by weight dtype (mirrors `int8_dynamic::project`).
//!
//! `linear` holds F8E4M3 codes in `[N,K]` (out, in) layout plus per-output-
//! channel scales. An F32 scale marks one of the six per-token dynamic sites
//! (`dynamic_quantize` then `pertokenScale`); an I64 scale is the cast-only form
//! (`aclnnQuantMatmulV4` with a null `pertokenScale`), already encoded as
//! `npu_trans_quant_param` by the loader.
use super::L3Policies;
use crate::ascend_pi05::backend::{ops, Context};
use crate::ascend_pi05::backend::DeviceBuffer;
use crate::ascend_pi05::Bf16LinearWeights;
use apxinf_core::{DType, Error, Result, Shape, Tensor};

/// Slice a contiguous output-row range out of a packed cast-only FP8 linear
/// (`weight` is [N,K] F8 codes, `channel_scales` is [N] I64). Returned tensors
/// are zero-copy views into the packed weight/scale storage.
pub(super) fn slice_packed_cast_linear(
    linear: &Bf16LinearWeights,
    row_start: usize,
    rows: usize,
) -> Result<Bf16LinearWeights> {
    let weight_dims = linear.weight.shape().dims();
    let scales = linear
        .channel_scales
        .as_ref()
        .ok_or_else(|| Error::Other("packed FP8 linear lacks channel scales".into()))?;
    if weight_dims.len() != 2
        || linear.weight.dtype() != DType::F8E4M3
        || scales.dtype() != DType::I64
        || scales.shape().dims() != [weight_dims[0]]
        || linear.bias.is_some()
        || rows == 0
        || row_start + rows > weight_dims[0]
    {
        return Err(Error::Other("packed FP8 linear slice contract mismatch".into()));
    }
    let k = weight_dims[1];
    let weight = DeviceBuffer::from_tensor(&linear.weight)?
        .view(row_start * k, rows * k)?
        .as_tensor(apxinf_core::Shape::new(vec![rows, k]), DType::F8E4M3)?;
    let scale_rows = DeviceBuffer::from_tensor(scales)?
        .view(row_start * 8, rows * 8)?
        .as_tensor(apxinf_core::Shape::new(vec![rows]), DType::I64)?;
    Ok(Bf16LinearWeights {
        weight,
        channel_scales: Some(scale_rows),
        bias: None,
    })
}

pub(super) fn project(
    ctx: &Context,
    policy: &L3Policies,
    input: &Tensor,
    weights: &Bf16LinearWeights,
    geglu: bool,
) -> Result<Tensor> {
    project_with_prequant(ctx, policy, input, weights, geglu, None)
}

/// Like [`project`], but consumes activation codes/scales produced by an
/// upstream fused kernel (e.g. the AdaRMS epilogue), skipping the standalone
/// DynamicQuant launch for this site.
pub(super) fn project_with_prequant(
    ctx: &Context,
    policy: &L3Policies,
    input: &Tensor,
    weights: &Bf16LinearWeights,
    geglu: bool,
    prequant: Option<(&Tensor, Option<&Tensor>)>,
) -> Result<Tensor> {
    let a = input.shape().dims();
    let b = weights.weight.shape().dims();
    // Default layout is [N,K] transposeB (weight is [out, in]); a plain [K,N]
    // upload is accepted when the contract only fits that way (vision FC2 probe).
    let transpose_b = !(a[1] == b[0] && a[1] != b[1]);
    let n = if transpose_b { b[0] } else { b[1] };
    if !matches!(input.dtype(), DType::BF16 | DType::F8E4M3)
        || weights.weight.dtype() != DType::F8E4M3
        || a.len() != 2
        || b.len() != 2
        || (!transpose_b && a[1] != b[0])
        || (transpose_b && a[1] != b[1])
        || (geglu && n % 2 != 0)
    {
        return Err(Error::Other(
            "PI0.5 FP8 projection shape/dtype mismatch".into(),
        ));
    }
    let channels = weights
        .channel_scales
        .as_ref()
        .ok_or_else(|| Error::Other("FP8 projection lacks channel scales".into()))?;
    let dynamic = channels.dtype() == DType::F32;
    let mut rows = ctx.allocate_output(Shape::new(vec![a[0]]), DType::F32)?;
    // A cast-only site consumes F8 codes straight from the upstream fused
    // epilogue (no DynamicQuantV2 / Cast launch). A *dynamic* site instead needs
    // a real per-token activation scale, so an F8 activation is dequantized back
    // to BF16 and re-quantized by `DynamicQuant` — the same `npu.npu_quant_matmul
    // (..., pertoken_scale=...)` recipe ACS uses for its `fp8_dynamic_layers`.
    let codes = if input.dtype() == DType::F8E4M3 {
        if dynamic {
            let mut bf16 = ctx.allocate_output(input.shape().clone(), DType::BF16)?;
            ops::cast(ctx, input, DType::BF16, &mut bf16)?;
            let mut quantized = ctx.allocate_output(input.shape().clone(), DType::F8E4M3)?;
            ops::dynamic_quantize(ctx, &bf16, &mut quantized, &mut rows)?;
            quantized
        } else {
            input.clone()
        }
    } else if let Some((codes, scales)) = prequant {
        if let Some(scales) = scales {
            rows = scales.clone();
        }
        codes.clone()
    } else {
        let mut codes = ctx.allocate_output(input.shape().clone(), DType::F8E4M3)?;
        if dynamic {
            ops::dynamic_quantize(ctx, input, &mut codes, &mut rows)?;
        } else {
            ops::cast(ctx, input, DType::F8E4M3, &mut codes)?;
        }
        codes
    };
    let out_cols = if geglu { n / 2 } else { n };
    // Gate/up activated output is the down-projection activation: emit F8.
    let out_dtype = if geglu { DType::F8E4M3 } else { DType::BF16 };
    let mut output = ctx.allocate_output(Shape::new(vec![a[0], out_cols]), out_dtype)?;
    let mut gemm = ops::GemmArgs::new(&codes, &weights.weight, &mut output)
        .with_immutable_weight(ops::WeightVersion::new(1));
    gemm.policy = policy.gemm.clone();
    gemm.quantization = ops::GemmQuantization::Fp8 {
        channel_scales: channels,
        pertoken_scale: dynamic.then_some(&rows),
        transpose_b,
    };
    if geglu {
        ops::gemm_geglu(ctx, ops::GemmGegluArgs { gemm, bias: None })?;
    } else {
        ops::gemm(ctx, gemm)?;
    }
    Ok(output)
}
/// Fused 950 language gate/up + GeGLU for the fixed workload shape.
#[cfg(feature = "ascend-950-fp8")]
pub(super) fn project_paired_gate_up(
    ctx: &Context,
    activation: &Tensor,
    packed_weight: &Tensor,
    packed_scales: &Tensor,
) -> Result<Option<Tensor>> {
    if activation.shape().dims() != [951, 2048]
        || activation.dtype() != DType::BF16
        || packed_weight.shape().dims() != [32768, 2048]
        || packed_weight.dtype() != DType::F8E4M3
        || packed_scales.shape().dims() != [32768]
        || packed_scales.dtype() != DType::I64
    {
        return Ok(None);
    }
    let mut codes = ctx.allocate_output(activation.shape().clone(), DType::F8E4M3)?;
    ops::cast(ctx, activation, DType::F8E4M3, &mut codes)?;
    let mut output = ctx.allocate_output(Shape::new(vec![951, 16384]), DType::F8E4M3)?;
    let mut workspace = ctx.allocate_output(Shape::new(vec![28 * 2 * 256 * 256]), DType::BF16)?;
    ops::language_gate_up_geglu(
        ctx,
        &codes,
        packed_weight,
        packed_scales,
        &mut workspace,
        &mut output,
    )?;
    Ok(Some(output))
}
