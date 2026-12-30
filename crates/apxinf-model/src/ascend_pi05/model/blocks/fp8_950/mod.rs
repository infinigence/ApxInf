//! FP8 composition tree for PI0.5 on Ascend 950 (`fp8-mixed6`).
//!
//! Selected by the `ascend-950-fp8` feature in `blocks/mod.rs`. It mirrors the
//! reference FP8 build: the projection helpers below are this tree's private
//! children, so its `super::fp8_static` / `super::int8_dynamic` references stay
//! inside `fp8_950` and never resolve against the BF16 tree that shares the
//! `blocks` module.

// Flash-attention score statistics are a 910B-only diagnostic.
#[cfg(feature = "ascend-910b-fusions")]
use crate::ascend_pi05::backend::ops::{attention_with_stats, FlashAttentionStats};
use crate::ascend_pi05::backend::{
    ops::{
        adaptive_rms_norm as l3_adaptive_rms_norm, attention as l3_attention,
        bias_gelu as l3_bias_gelu, bias_residual as l3_bias_residual,
        bias_residual_layer_norm as l3_bias_residual_layer_norm,
        bias_residual_rms_norm as l3_bias_residual_rms_norm, concat_rows as l3_concat_rows,
        gather as l3_gather, gemm as l3_gemm, gemm_bias as l3_gemm_bias,
        gemm_geglu as l3_gemm_geglu,
        layer_norm as l3_layer_norm, pointwise as l3_pointwise,
        reserve_prefix as l3_reserve_prefix, rms_norm as l3_rms_norm, rope as l3_rope,
        AdaptiveRmsNormArgs, AttentionArgs, BiasResidualArgs, BiasResidualLayerNormArgs,
        BiasResidualRmsNormArgs, GatherArgs, GatherPatchGeometry, GatherSemantic, GemmArgs,
        GemmBiasArgs, GemmGegluArgs, LayerNormArgs, PointwiseActivation, PointwiseArgs,
        PointwiseSemantic, RmsNormArgs, RopeArgs, RopeSemantic, WeightVersion,
    },
    Context, DeviceBuffer,
};
use apxinf_core::{DType, Error, Result, Shape, Tensor};

use super::{DenoiseHistory, L3Policies};
use crate::ascend_pi05::{
    Bf16DeviceActionLayer, Bf16DeviceLanguageLayer, Bf16DeviceVisionBlock, Bf16LinearWeights,
    GemmaVariantConfig,
};

pub struct Bf16LanguageLayerOutput {
    pub hidden: Tensor,
    pub key: Tensor,
    pub value: Tensor,
}

pub struct Bf16ActionLayerOutput {
    pub hidden: Tensor,
    pub next_normalized: Tensor,
    /// Cast-only F8 codes of `next_normalized`, emitted by the fused gate
    /// kernel so the next layer's QKV projection needs no separate Cast.
    pub next_norm_codes: Option<Tensor>,
}

/// Intermediate tensors captured inside the first transformer block for
/// precision alignment debugging. All tensors remain on device; the caller
/// is responsible for copying to host.
///
/// Field names mirror the dump keys used in captures:
///   - normalized: hidden after adaptive_rms_norm (pre-QKV GEMM)
///   - qkv: QKV GEMM raw output [seq, (q+2kv)*head_dim]
///   - q_post_rope: Q after RoPE [seq, q_heads, head_dim]
///   - k_post_rope: K (sliced from cache) after RoPE [seq, kv_heads, head_dim]
///   - v: V (sliced from cache, no RoPE) [seq, kv_heads, head_dim]
///   - attn_out: MQA/FAS output [seq, q_heads, head_dim]
///   - attn_proj: attention output projection (GEMM) [seq, width]
///   - post_attn_hidden: hidden after adaptive gate + residual + RMS (mlp input residual)
///   - post_attn_norm: normalized hidden fed to MLP GEMM
///   - geglu_out: GeGLU activated [seq, mlp_dim]
///   - mlp_proj: down projection output [seq, width]
///   - mlp_hidden: final hidden after second adaptive gate + residual + RMS
///   - mlp_next_norm: final normalized (next layer's pre-norm input)
pub struct Bf16ActionLayerInternals {
    pub normalized: Tensor,
    pub qkv: Tensor,
    pub q_post_rope: Tensor,
    pub k_post_rope: Tensor,
    pub v: Tensor,
    pub attn_out: Tensor,
    pub attn_proj: Tensor,
    pub post_attn_hidden: Tensor,
    pub post_attn_norm: Tensor,
    pub geglu_out: Tensor,
    pub mlp_proj: Tensor,
    pub mlp_hidden: Tensor,
    pub mlp_next_norm: Tensor,
}

struct QkvTensors {
    q: Tensor,
    k: Tensor,
    v: Tensor,
}

struct ResidualNormTensors {
    hidden: Tensor,
    normalized: Tensor,
}

fn rms_bf16(ctx: &Context, input: &Tensor, weight: &Tensor, eps: f32) -> Result<Tensor> {
    let mut output = ctx.allocate_output(input.shape().clone(), DType::BF16)?;
    l3_rms_norm(ctx, RmsNormArgs::new(input, weight, &mut output, eps))?;
    Ok(output)
}

fn layer_bf16(
    ctx: &Context,
    input: &Tensor,
    weight: &Tensor,
    bias: &Tensor,
    eps: f32,
) -> Result<Tensor> {
    let mut output = ctx.allocate_output(input.shape().clone(), DType::BF16)?;
    l3_layer_norm(
        ctx,
        LayerNormArgs::new(input, weight, bias, &mut output, eps),
    )?;
    Ok(output)
}

fn adaptive_rms_bf16(ctx: &Context, input: &Tensor, style: &Tensor, eps: f32) -> Result<Tensor> {
    let cols = input
        .shape()
        .dims()
        .last()
        .copied()
        .ok_or_else(|| Error::Other("PI0.5 adaptive RMS input has no columns".into()))?;
    let style = bf16_vector_prefix(style, 2 * cols)?;
    let mut output = ctx.allocate_output(input.shape().clone(), DType::BF16)?;
    l3_adaptive_rms_norm(
        ctx,
        AdaptiveRmsNormArgs::new(input, &style, &mut output, eps),
    )?;
    Ok(output)
}

/// Adaptive RMS norm that also emits cast-only F8 codes for the FP8 QKV
/// projection, avoiding the standalone Cast launch.
fn adaptive_rms_bf16_codes(
    ctx: &Context,
    input: &Tensor,
    style: &Tensor,
    eps: f32,
) -> Result<(Tensor, Tensor)> {
    let cols = input
        .shape()
        .dims()
        .last()
        .copied()
        .ok_or_else(|| Error::Other("PI0.5 adaptive RMS input has no columns".into()))?;
    let style = bf16_vector_prefix(style, 2 * cols)?;
    #[cfg(feature = "ascend-950-fp8")]
    {
        // The QKV consumer uses only the cast-only F8 codes, so skip the
        // normalized BF16 write and pass the raw input as the shape holder.
        let mut codes = ctx.allocate_output(input.shape().clone(), DType::F8E4M3)?;
        crate::ascend_pi05::backend::ops::adaptive_rms_norm_cast_codes_only(
            ctx, input, &style, &mut codes, eps,
        )?;
        return Ok((input.clone(), codes));
    }
    #[cfg(not(feature = "ascend-950-fp8"))]
    {
        let mut normalized = ctx.allocate_output(input.shape().clone(), DType::BF16)?;
        let mut codes = ctx.allocate_output(input.shape().clone(), DType::F8E4M3)?;
        crate::ascend_pi05::backend::ops::adaptive_rms_norm_cast(
            ctx,
            AdaptiveRmsNormArgs::new(input, &style, &mut normalized, eps),
            &mut codes,
        )?;
        Ok((normalized, codes))
    }
}

fn bias_activation_bf16(
    ctx: &Context,
    input: &Tensor,
    bias: Option<&Tensor>,
    activation: PointwiseActivation,
) -> Result<Tensor> {
    let mut output = ctx.allocate_output(input.shape().clone(), DType::BF16)?;
    if activation == PointwiseActivation::Gelu {
        if let Some(bias) = bias {
            l3_bias_gelu(ctx, input, bias, &mut output)?;
            return Ok(output);
        }
    }
    let mut args = PointwiseArgs::new(PointwiseSemantic::BiasActivation, input, &mut output);
    args.bias = bias;
    args.activation = activation;
    l3_pointwise(ctx, args)?;
    Ok(output)
}

fn euler_update_bf16(
    ctx: &Context,
    state: &Tensor,
    velocity: &Tensor,
    bias: Option<&Tensor>,
    dt: f32,
) -> Result<Tensor> {
    let mut output = ctx.allocate_output(state.shape().clone(), DType::BF16)?;
    let biased_velocity;
    let velocity = if let Some(bias) = bias {
        #[cfg(feature = "ascend-910b-fusions")]
        if crate::ascend_pi05::backend::ops::try_action_euler(
            ctx, state, velocity, bias, &mut output, dt,
        )? {
            return Ok(output);
        }
        biased_velocity =
            bias_activation_bf16(ctx, velocity, Some(bias), PointwiseActivation::None)?;
        &biased_velocity
    } else {
        velocity
    };
    let mut args = PointwiseArgs::new(PointwiseSemantic::EulerUpdate, state, &mut output);
    args.secondary = Some(velocity);
    args.dt = dt;
    l3_pointwise(ctx, args)?;
    Ok(output)
}

fn gemm_bf16(
    ctx: &Context,
    policies: &L3Policies,
    activation: &Tensor,
    linear: &Bf16LinearWeights,
) -> Result<Tensor> {
    // Offline FP8 (`fp8_static`) language weights dispatch on the F8E4M3 weight
    // dtype ahead of the INT8 channel-scale hook (FP8 groups also carry channel
    // scales). Same dispatch as the bf16_cann.rs call sites, so this build keeps
    // its fused kernels for expert/vision while the language tower runs
    // aclnnQuantMatmulV4. The FP8 recipe carries no biases, so the downstream
    // bias parameters (split/rope, bias_residual*) stay None unchanged.
    if linear.weight.dtype() == DType::F8E4M3 {
        return super::fp8_static::project(ctx, policies, activation, linear, false);
    }
    if linear.channel_scales.is_some() {
        return super::int8_dynamic::project(ctx, policies, activation, linear, false);
    }
    let weight = &linear.weight;
    let a = activation.shape().dims();
    let b = weight.shape().dims();
    if activation.dtype() != DType::BF16
        || weight.dtype() != DType::BF16
        || a.len() != 2
        || b.len() != 2
        || a[1] != b[0]
    {
        return Err(Error::Other(format!(
            "PI0.5 BF16 GEMM shape/dtype mismatch: {} {a:?} @ {} {b:?}",
            activation.dtype(),
            weight.dtype()
        )));
    }
    let mut output = ctx.allocate_output(Shape::new(vec![a[0], b[1]]), DType::BF16)?;
    let mut args =
        GemmArgs::new(activation, weight, &mut output).with_immutable_weight(WeightVersion::new(1));
    args.policy = policies.gemm.clone();
    l3_gemm(ctx, args)?;
    Ok(output)
}

/// `gemm_bf16` plus a bias, kept in the same place the plain GEMM writes.
///
/// iter_19: used for the vision QKV projection so the bias is added once to the
/// pre-split `[rows, 3*heads*head_dim]` tensor instead of three times after the split.
fn gemm_bias_bf16(
    ctx: &Context,
    policies: &L3Policies,
    activation: &Tensor,
    linear: &Bf16LinearWeights,
    bias: &Tensor,
) -> Result<Tensor> {
    let weight = &linear.weight;
    let a = activation.shape().dims();
    let b = weight.shape().dims();
    if activation.dtype() != DType::BF16
        || weight.dtype() != DType::BF16
        || bias.dtype() != DType::BF16
        || a.len() != 2
        || b.len() != 2
        || a[1] != b[0]
    {
        return Err(Error::Other(format!(
            "PI0.5 BF16 GEMM+bias shape/dtype mismatch: {} {a:?} @ {} {b:?} + {} {:?}",
            activation.dtype(),
            weight.dtype(),
            bias.dtype(),
            bias.shape().dims()
        )));
    }
    let mut output = ctx.allocate_output(Shape::new(vec![a[0], b[1]]), DType::BF16)?;
    let mut gemm =
        GemmArgs::new(activation, weight, &mut output).with_immutable_weight(WeightVersion::new(1));
    gemm.policy = policies.gemm.clone();
    // r7 probe: fuse the bias into the GEMM launch (`aclnnFusedMatmul`) rather
    // than `aclnnMatmul` + a separate `aclnnAdd` for the vision QKV projection.
    gemm.policy.impl_preference = crate::ascend_pi05::backend::ops::GemmImpl::AclnnFusedMatmul;
    l3_gemm_bias(ctx, GemmBiasArgs { gemm, bias })?;
    Ok(output)
}

/// Projection with an optional bias folded into the GEMM launch.
fn gemm_bias_optional_bf16(
    ctx: &Context,
    policies: &L3Policies,
    activation: &Tensor,
    linear: &Bf16LinearWeights,
) -> Result<Tensor> {
    match linear.bias.as_ref() {
        Some(bias) => gemm_bias_bf16(ctx, policies, activation, linear, bias),
        None => gemm_bf16(ctx, policies, activation, linear),
    }
}

struct Bf16GeGluScratch {
    projection: Tensor,
    activation: Tensor,
}

fn device_ptr_of(tensor: &Tensor) -> usize {
    match tensor.storage() {
        apxinf_core::Storage::Gpu { handle, .. } => handle.ptr(),
        _ => 0,
    }
}

fn gemm_geglu_bf16(
    ctx: &Context,
    policies: &L3Policies,
    activation: &Tensor,
    linear: &Bf16LinearWeights,
    scratch_slot: Option<&mut Option<Bf16GeGluScratch>>,
) -> Result<Tensor> {
    gemm_geglu_bf16_prequant(ctx, policies, activation, linear, scratch_slot, None)
}

fn gemm_geglu_bf16_prequant(
    ctx: &Context,
    policies: &L3Policies,
    activation: &Tensor,
    linear: &Bf16LinearWeights,
    scratch_slot: Option<&mut Option<Bf16GeGluScratch>>,
    prequant: Option<(&Tensor, &Tensor)>,
) -> Result<Tensor> {
    // Offline FP8 (`fp8_static`) gate/up: the Fp8 quantization dispatches to
    // aclnnQuantMatmulV4 and, under the fusions feature, the GeGLU half still
    // lands on the fused `try_geglu` kernel (same [M,2N]->[M,N] contract as the
    // BF16 path).
    if linear.weight.dtype() == DType::F8E4M3 {
        let prequant = prequant.map(|(codes, scales)| (codes, Some(scales)));
        return super::fp8_static::project_with_prequant(
            ctx, policies, activation, linear, true, prequant,
        );
    }
    if linear.channel_scales.is_some() {
        return super::int8_dynamic::project(ctx, policies, activation, linear, true);
    }
    let canonical_weight = &linear.weight;
    let a = activation.shape().dims();
    let b = canonical_weight.shape().dims();
    if activation.dtype() != DType::BF16
        || canonical_weight.dtype() != DType::BF16
        || a.len() != 2
        || b.len() != 2
        || a[1] != b[0]
        || b[1] % 2 != 0
    {
        return Err(Error::Other(format!(
            "PI0.5 BF16 GEMM+GeGLU shape/dtype mismatch: {} {a:?} @ {} {b:?}",
            activation.dtype(),
            canonical_weight.dtype()
        )));
    }
    let output_dims = [a[0], b[1] / 2];
    let output_shape = Shape::new(output_dims.to_vec());
    let (mut output, projection) = if let Some(slot) = scratch_slot {
        let scratch = match slot {
            Some(scratch) if scratch.activation.shape().dims() == output_dims => scratch,
            slot => slot.insert(Bf16GeGluScratch {
                activation: ctx.allocate_output(output_shape, DType::BF16)?,
                projection: ctx.allocate_output(Shape::new(vec![a[0], b[1]]), DType::BF16)?,
            }),
        };
        (scratch.activation.clone(), Some(&mut scratch.projection))
    } else {
        (ctx.allocate_output(output_shape, DType::BF16)?, None)
    };
    let mut gemm = GemmArgs::new(activation, canonical_weight, &mut output)
        .with_immutable_weight(WeightVersion::new(1));
    gemm.policy = policies.gemm.clone();
    // 910B reuses an explicit [M, 2N] projection buffer across steps; the 950
    // op allocates its own intermediate.
    #[cfg(feature = "ascend-910b-fusions")]
    l3_gemm_geglu_with_scratch(ctx, GemmGegluArgs { gemm, bias: None }, projection)?;
    #[cfg(not(feature = "ascend-910b-fusions"))]
    {
        let _ = projection;
        l3_gemm_geglu(ctx, GemmGegluArgs { gemm, bias: None })?;
    }
    Ok(output)
}

#[derive(Default)]
struct LanguageMlpScratch {
    #[cfg(feature = "ascend-910b-fusions")]
    gate_up: Option<Tensor>,
    #[cfg(feature = "ascend-910b-fusions")]
    down_inputs: [Option<(Tensor, Tensor)>; 2],
}

fn language_mlp_projection_bf16(
    ctx: &Context,
    policies: &L3Policies,
    projected: &Tensor,
    residual: &Tensor,
    weights: &Bf16DeviceLanguageLayer,
    rms_eps: f32,
    _scratch: Option<&mut LanguageMlpScratch>,
) -> Result<(Tensor, Tensor)> {
    let post_attention_norm = || {
        bias_residual_rms_bf16(
            ctx,
            projected,
            weights.output.bias.as_ref(),
            residual,
            &weights.post_attention_norm_scale,
            rms_eps,
        )
    };

    #[cfg(feature = "ascend-910b-fusions")]
    if let Some(width) =
        super::int8_dynamic::wide_mlp_width(projected, &weights.gate_up, &weights.down)
    {
        let quantized = if weights.output.bias.is_none() {
            crate::ascend_pi05::backend::ops::try_add_rms_dynamic_quant(
                ctx,
                projected,
                residual,
                &weights.post_attention_norm_scale,
                rms_eps,
            )?
        } else {
            None
        };
        let (codes, scales, hidden) = if let Some(out) = quantized {
            (out.codes, out.scales, out.hidden)
        } else {
            let fused = post_attention_norm()?;
            let (codes, scales) = super::int8_dynamic::quantize(ctx, &fused.normalized)?;
            (codes, scales, fused.hidden)
        };
        let mut local = LanguageMlpScratch::default();
        let scratch = _scratch.unwrap_or(&mut local);
        let shape = [
            codes.shape().dims()[0],
            weights.gate_up.weight.shape().dims()[1],
        ];
        let packed = match &mut scratch.gate_up {
            Some(tensor) if tensor.shape().dims() == shape => tensor,
            slot => slot.insert(
                crate::ascend_pi05::backend::ops::allocate_geglu_projection_staging(
                    ctx, shape[0], shape[1],
                )?,
            ),
        };
        let gate_up = super::int8_dynamic::code_gemm_args(
            policies, &codes, &scales, &weights.gate_up, packed,
        )?;
        let down = super::int8_dynamic::project_wide_mlp_down(
            ctx,
            policies,
            gate_up,
            &weights.down,
            width,
            &mut scratch.down_inputs[0],
        )?;
        scratch.down_inputs.swap(0, 1);
        return Ok((down, hidden));
    }

    #[cfg(feature = "ascend-950-fp8")]
    if let (Some(packed_weight), Some(packed_scales)) = (
        &weights.gate_up_packed_weight,
        &weights.gate_up_packed_scales,
    ) {
        let norm_fused_ready = weights.output.bias.is_none()
            && projected.dtype() == DType::BF16
            && projected.shape().dims() == [951, 2048]
            && residual.dtype() == DType::BF16
            && residual.shape().dims() == [951, 2048]
            && weights.post_attention_norm_scale.dtype() == DType::BF16
            && weights.post_attention_norm_scale.shape().dims() == [2048];
        if norm_fused_ready {
            let mut codes = ctx.allocate_output(Shape::new(vec![951, 2048]), DType::F8E4M3)?;
            let mut hidden = ctx.allocate_output(Shape::new(vec![951, 2048]), DType::BF16)?;
            let mut activated = ctx.allocate_output(Shape::new(vec![951, 16384]), DType::F8E4M3)?;
            let mut workspace =
                ctx.allocate_output(Shape::new(vec![28 * 2 * 256 * 256]), DType::BF16)?;
            crate::ascend_pi05::backend::ops::language_gate_up_geglu_norm(
                ctx,
                &codes,
                packed_weight,
                packed_scales,
                &mut workspace,
                &mut activated,
                projected,
                residual,
                &weights.post_attention_norm_scale,
                &hidden,
                rms_eps,
            )?;
            let down = gemm_bf16(ctx, policies, &activated, &weights.down)?;
            return Ok((down, hidden));
        }
    }
    let fused = post_attention_norm()?;
    #[cfg(feature = "ascend-950-fp8")]
    if let (Some(packed_weight), Some(packed_scales)) = (
        &weights.gate_up_packed_weight,
        &weights.gate_up_packed_scales,
    ) {
        if let Some(activated) = super::fp8_static::project_paired_gate_up(
            ctx,
            &fused.normalized,
            packed_weight,
            packed_scales,
        )? {
            let down = gemm_bf16(ctx, policies, &activated, &weights.down)?;
            return Ok((down, fused.hidden));
        }
    }
    let activated = gemm_geglu_bf16(ctx, policies, &fused.normalized, &weights.gate_up, None)?;
    let down = gemm_bf16(ctx, policies, &activated, &weights.down)?;
    Ok((down, fused.hidden))
}

#[allow(clippy::too_many_arguments)]
fn mqa_bf16(
    ctx: &Context,
    policies: &L3Policies,
    query: &Tensor,
    key: &Tensor,
    value: &Tensor,
    key_tokens: usize,
    _allow_padded_cache: bool,
    _score_slot: Option<&mut Option<Tensor>>,
    _packed_value: Option<&Tensor>,
) -> Result<Tensor> {
    let q = query.shape().dims();
    let k = key.shape().dims();
    if query.dtype() != DType::BF16
        || key.dtype() != DType::BF16
        || value.dtype() != DType::BF16
        || q.len() != 3
        || value.shape() != key.shape()
        || !matches!(k.len(), 2 | 3)
        || k[k.len() - 1] != q[2]
    {
        return Err(Error::Other("PI0.5 BF16 MQA shape/dtype mismatch".into()));
    }
    let kv_heads = if k.len() == 2 { 1 } else { k[1] };
    let available_tokens = k[0];
    if key_tokens == 0 || key_tokens > available_tokens || q[1] % kv_heads != 0 {
        return Err(Error::Other("PI0.5 BF16 MQA token/head mismatch".into()));
    }
    #[cfg(not(feature = "ascend-910b-fusions"))]
    let storage_tokens = key_tokens;
    #[cfg(feature = "ascend-910b-fusions")]
    let storage_tokens = if _allow_padded_cache {
        crate::ascend_pi05::backend::ops::padded_small_mqa_rows(q, key_tokens, kv_heads)
            .filter(|&rows| rows == available_tokens)
            .unwrap_or(key_tokens)
    } else {
        key_tokens
    };
    let kv_elements = storage_tokens
        .checked_mul(kv_heads)
        .and_then(|count| count.checked_mul(q[2]))
        .ok_or_else(|| Error::Other("PI0.5 BF16 MQA size overflow".into()))?;
    let kv_bytes = kv_elements
        .checked_mul(DType::BF16.size_in_bytes())
        .ok_or_else(|| Error::Other("PI0.5 BF16 MQA byte-size overflow".into()))?;
    let kv_shape = Shape::new(vec![1, storage_tokens, kv_heads, q[2]]);
    let key = DeviceBuffer::from_tensor(key)
        .and_then(|buffer| buffer.view(0, kv_bytes))
        .and_then(|buffer| buffer.as_tensor(kv_shape.clone(), DType::BF16))
        .map_err(|e| Error::Other(format!("MQA key view: {e}")))?;
    let value = DeviceBuffer::from_tensor(value)
        .and_then(|buffer| buffer.view(0, kv_bytes))
        .and_then(|buffer| buffer.as_tensor(kv_shape, DType::BF16))
        .map_err(|e| Error::Other(format!("MQA value view: {e}")))?;
    let query4 = query.reshape(Shape::new(vec![1, q[0], q[1], q[2]]))?;
    let mut output = ctx.allocate_output(query4.shape().clone(), DType::BF16)?;
    let mut args = AttentionArgs::new(&query4, &key, &value, &mut output);
    args.policy = policies.attention.clone();
    #[cfg(feature = "ascend-910b-fusions")]
    if storage_tokens != key_tokens {
        let scores = if let Some(slot) = _score_slot {
            let scores = match slot {
                Some(scores) => scores,
                None => slot.insert(ctx.allocate_output(
                    Shape::new(vec![q[0] * q[1], storage_tokens]),
                    DType::BF16,
                )?),
            };
            Some(scores)
        } else {
            None
        };
        crate::ascend_pi05::backend::ops::padded_small_mqa_with_packed_value(
            ctx, args, key_tokens, scores, _packed_value,
        )?;
        return output.reshape(query.shape().clone());
    }
    l3_attention(ctx, args)?;
    output.reshape(query.shape().clone())
}

fn mha_bf16(
    ctx: &Context,
    policies: &L3Policies,
    query: &Tensor,
    key: &Tensor,
    value: &Tensor,
    tokens_per_batch: usize,
    #[cfg(feature = "ascend-910b-fusions")] stats: Option<&mut Option<FlashAttentionStats>>,
) -> Result<Tensor> {
    let shape = query.shape().dims();
    if query.dtype() != DType::BF16
        || key.dtype() != DType::BF16
        || value.dtype() != DType::BF16
        || shape.len() != 3
        || key.shape() != query.shape()
        || value.shape() != query.shape()
        || tokens_per_batch == 0
        || shape[0] % tokens_per_batch != 0
    {
        return Err(Error::Other("PI0.5 BF16 MHA shape/dtype mismatch".into()));
    }
    let batch = shape[0] / tokens_per_batch;
    let shape4 = Shape::new(vec![batch, tokens_per_batch, shape[1], shape[2]]);
    let query4 = query.reshape(shape4.clone())?;
    let key4 = key.reshape(shape4.clone())?;
    let value4 = value.reshape(shape4.clone())?;
    let mut output = ctx.allocate_output(shape4, DType::BF16)?;
    let mut args = AttentionArgs::new(&query4, &key4, &value4, &mut output);
    args.policy = policies.attention.clone();
    #[cfg(feature = "ascend-910b-fusions")]
    match stats {
        Some(stats) => attention_with_stats(ctx, args, stats)?,
        None => l3_attention(ctx, args)?,
    }
    // The 950 attention op exposes no score statistics.
    #[cfg(not(feature = "ascend-910b-fusions"))]
    l3_attention(ctx, args)?;
    output.reshape(query.shape().clone())
}

fn split_qkv_bias_bf16(
    ctx: &Context,
    qkv: &Tensor,
    bias: Option<&Tensor>,
    heads: usize,
    head_dim: usize,
) -> Result<QkvTensors> {
    let shape = qkv.shape().dims();
    if qkv.dtype() != DType::BF16 || shape.len() != 2 || shape[1] != 3 * heads * head_dim {
        return Err(Error::Other(
            "PI0.5 BF16 vision QKV shape/dtype mismatch".into(),
        ));
    }
    let mut output = allocate_qkv_bf16(ctx, shape[0], heads, head_dim)?;
    split_qkv_bias_bf16_into(ctx, qkv, bias, heads, head_dim, &mut output)?;
    Ok(output)
}

fn allocate_qkv_bf16(
    ctx: &Context,
    rows: usize,
    heads: usize,
    head_dim: usize,
) -> Result<QkvTensors> {
    let shape = Shape::new(vec![rows, heads, head_dim]);
    Ok(QkvTensors {
        q: ctx.allocate_output(shape.clone(), DType::BF16)?,
        k: ctx.allocate_output(shape.clone(), DType::BF16)?,
        v: ctx.allocate_output(shape, DType::BF16)?,
    })
}

fn split_qkv_bias_bf16_into(
    ctx: &Context,
    qkv: &Tensor,
    bias: Option<&Tensor>,
    heads: usize,
    head_dim: usize,
    output: &mut QkvTensors,
) -> Result<()> {
    l3_rope(
        ctx,
        RopeArgs {
            semantic: RopeSemantic::SplitQkvBias,
            qkv,
            bias,
            q: &mut output.q,
            k: &mut output.k,
            v: &mut output.v,
            q_heads: heads,
            kv_heads: heads,
            head_dim,
            theta: 1.0,
            position_offset: 0,
            kv_output_offset: 0,
        },
    )
}

#[allow(clippy::too_many_arguments)]
fn split_qkv_rope_bf16(
    ctx: &Context,
    qkv: &Tensor,
    bias: Option<&Tensor>,
    q_heads: usize,
    kv_heads: usize,
    head_dim: usize,
    theta: f32,
    position_offset: usize,
) -> Result<QkvTensors> {
    let shape = qkv.shape().dims();
    let expected_width = (q_heads + 2 * kv_heads)
        .checked_mul(head_dim)
        .ok_or_else(|| Error::Other("PI0.5 BF16 QKV width overflow".into()))?;
    if qkv.dtype() != DType::BF16 || shape.len() != 2 || shape[1] != expected_width {
        return Err(Error::Other(
            "PI0.5 BF16 rotary QKV shape/dtype mismatch".into(),
        ));
    }
    let mut q = ctx.allocate_output(Shape::new(vec![shape[0], q_heads, head_dim]), DType::BF16)?;
    let kv_shape = Shape::new(vec![shape[0], kv_heads, head_dim]);
    let mut k = ctx.allocate_output(kv_shape.clone(), DType::BF16)?;
    let mut v = ctx.allocate_output(kv_shape, DType::BF16)?;
    l3_rope(
        ctx,
        RopeArgs {
            semantic: RopeSemantic::SplitQkvRope,
            qkv,
            bias,
            q: &mut q,
            k: &mut k,
            v: &mut v,
            q_heads,
            kv_heads,
            head_dim,
            theta,
            position_offset,
            kv_output_offset: 0,
        },
    )?;
    Ok(QkvTensors { q, k, v })
}

enum PackedRopeValue<'a> {
    #[cfg(feature = "ascend-910b-fusions")]
    Prefix(&'a mut Tensor),
    Suffix(&'a Tensor, bool),
}

#[allow(clippy::too_many_arguments)]
fn split_qkv_rope_into_cache_bf16(
    ctx: &Context,
    qkv: &Tensor,
    bias: Option<&Tensor>,
    q_heads: usize,
    kv_heads: usize,
    head_dim: usize,
    theta: f32,
    position_offset: usize,
    key_cache: &Tensor,
    value_cache: &Tensor,
    cache_offset: usize,
    _packed_value: Option<PackedRopeValue<'_>>,
) -> Result<Tensor> {
    let shape = qkv.shape().dims();
    let expected_width = (q_heads + 2 * kv_heads)
        .checked_mul(head_dim)
        .ok_or_else(|| Error::Other("PI0.5 BF16 QKV width overflow".into()))?;
    if qkv.dtype() != DType::BF16 || shape.len() != 2 || shape[1] != expected_width {
        return Err(Error::Other(
            "PI0.5 BF16 cached rotary QKV shape/dtype mismatch".into(),
        ));
    }
    let mut q = ctx.allocate_output(Shape::new(vec![shape[0], q_heads, head_dim]), DType::BF16)?;
    let mut key_cache = key_cache.clone();
    let mut value_cache = value_cache.clone();
    let args = RopeArgs {
        semantic: RopeSemantic::SplitQkvRope,
        qkv,
        bias,
        q: &mut q,
        k: &mut key_cache,
        v: &mut value_cache,
        q_heads,
        kv_heads,
        head_dim,
        theta,
        position_offset,
        kv_output_offset: cache_offset,
    };
    #[cfg(feature = "ascend-910b-fusions")]
    if let Some(packed_value) = _packed_value {
        use crate::ascend_pi05::backend::ops::{
            rope_with_nz_action_value, rope_with_packed_action_value, rope_with_packed_prefix_value,
        };
        match packed_value {
            PackedRopeValue::Prefix(value) => rope_with_packed_prefix_value(ctx, args, value)?,
            PackedRopeValue::Suffix(value, true) => rope_with_packed_action_value(ctx, args, value)?,
            PackedRopeValue::Suffix(value, false) => rope_with_nz_action_value(ctx, args, value)?,
        }
        return Ok(q);
    }
    #[cfg(not(feature = "ascend-910b-fusions"))]
    let _ = _packed_value;
    l3_rope(ctx, args)?;
    Ok(q)
}

/// KV-only sibling of [`split_qkv_rope_into_cache_bf16`] for the last language
/// layer: rotates K (and copies V) straight into the persistent cache without
/// allocating or scattering Q.
#[cfg(feature = "ascend-950-fp8")]
#[allow(clippy::too_many_arguments)]
fn split_kv_rope_into_cache_bf16(
    ctx: &Context,
    qkv: &Tensor,
    kv_heads: usize,
    head_dim: usize,
    theta: f32,
    position_offset: usize,
    key_cache: &Tensor,
    value_cache: &Tensor,
    cache_offset: usize,
) -> Result<()> {
    let shape = qkv.shape().dims();
    let expected_width = 2 * kv_heads * head_dim;
    if qkv.dtype() != DType::BF16 || shape.len() != 2 || shape[1] != expected_width {
        return Err(Error::Other(format!(
            "PI0.5 BF16 KV-only RoPE shape/dtype mismatch: {} {:?}",
            qkv.dtype(),
            shape
        )));
    }
    let mut key_cache = key_cache.clone();
    let mut value_cache = value_cache.clone();
    // q_heads == 0 means the native kernel skips every Q write; the view is
    // never touched, so reuse the key cache pointer as a valid dummy handle.
    let mut q_unused = key_cache.clone();
    crate::ascend_pi05::backend::ops::rope(
        ctx,
        RopeArgs {
            semantic: RopeSemantic::SplitKvRope,
            qkv,
            bias: None,
            q: &mut q_unused,
            k: &mut key_cache,
            v: &mut value_cache,
            q_heads: 0,
            kv_heads,
            head_dim,
            theta,
            position_offset,
            kv_output_offset: cache_offset,
        },
    )
}

fn bf16_vector_prefix(tensor: &Tensor, elements: usize) -> Result<Tensor> {
    let bytes = elements
        .checked_mul(DType::BF16.size_in_bytes())
        .ok_or_else(|| Error::Other("PI0.5 BF16 vector size overflow".into()))?;
    DeviceBuffer::from_tensor(tensor)
        .and_then(|buffer| buffer.view(0, bytes))
        .and_then(|buffer| buffer.as_tensor(Shape::new(vec![elements]), DType::BF16))
        .map_err(|e| Error::Other(format!("bf16_vector_prefix: {e}")))
}

fn bias_residual_bf16(
    ctx: &Context,
    projection: &Tensor,
    bias: Option<&Tensor>,
    residual: &Tensor,
) -> Result<Tensor> {
    let mut hidden = ctx.allocate_output(projection.shape().clone(), DType::BF16)?;
    l3_bias_residual(
        ctx,
        BiasResidualArgs::new(projection, bias, residual, &mut hidden),
    )?;
    Ok(hidden)
}

fn bias_residual_rms_bf16(
    ctx: &Context,
    projection: &Tensor,
    bias: Option<&Tensor>,
    residual: &Tensor,
    weight: &Tensor,
    eps: f32,
) -> Result<ResidualNormTensors> {
    let mut hidden = ctx.allocate_output(projection.shape().clone(), DType::BF16)?;
    let mut normalized = ctx.allocate_output(projection.shape().clone(), DType::BF16)?;
    l3_bias_residual_rms_norm(
        ctx,
        BiasResidualRmsNormArgs::new(
            projection,
            bias,
            residual,
            weight,
            &mut hidden,
            &mut normalized,
            eps,
        ),
    )?;
    Ok(ResidualNormTensors { hidden, normalized })
}

#[allow(clippy::too_many_arguments)]
fn bias_residual_layer_bf16(
    ctx: &Context,
    projection: &Tensor,
    projection_bias: Option<&Tensor>,
    residual: &Tensor,
    norm_weight: &Tensor,
    norm_bias: &Tensor,
    eps: f32,
) -> Result<ResidualNormTensors> {
    let mut hidden = ctx.allocate_output(projection.shape().clone(), DType::BF16)?;
    let mut normalized = ctx.allocate_output(projection.shape().clone(), DType::BF16)?;
    l3_bias_residual_layer_norm(
        ctx,
        BiasResidualLayerNormArgs::new(
            projection,
            projection_bias,
            residual,
            norm_weight,
            norm_bias,
            &mut hidden,
            &mut normalized,
            eps,
        ),
    )?;
    Ok(ResidualNormTensors { hidden, normalized })
}

fn adaptive_gate_residual_rms_bf16(
    ctx: &Context,
    projection: &Tensor,
    residual: &Tensor,
    gate_style: &Tensor,
    norm_style: &Tensor,
    eps: f32,
) -> Result<ResidualNormTensors> {
    let cols = projection
        .shape()
        .dims()
        .last()
        .copied()
        .ok_or_else(|| Error::Other("PI0.5 AdaRMS input has no columns".into()))?;
    let norm_style = bf16_vector_prefix(norm_style, 2 * cols)?;
    let mut hidden = ctx.allocate_output(projection.shape().clone(), DType::BF16)?;
    let mut normalized = ctx.allocate_output(projection.shape().clone(), DType::BF16)?;
    crate::ascend_pi05::backend::ops::ada_gate_residual_rms_norm(
        ctx,
        crate::ascend_pi05::backend::ops::AdaGateResidualRmsNormArgs::new(
            projection,
            residual,
            &norm_style,
            gate_style,
            &mut hidden,
            &mut normalized,
            eps,
        ),
    )?;
    Ok(ResidualNormTensors { hidden, normalized })
}

/// [`adaptive_gate_residual_rms_bf16`] plus per-token FP8 codes/scales for the
/// `normalized` output, produced by the same fused kernel. Used when the MLP
/// gate/up consumes `normalized` through an FP8 dynamic projection so the
/// standalone DynamicQuant launch disappears.
fn adaptive_gate_residual_rms_bf16_fp8(
    ctx: &Context,
    projection: &Tensor,
    residual: &Tensor,
    gate_style: &Tensor,
    norm_style: &Tensor,
    eps: f32,
    dynamic: bool,
    need_normalized: bool,
) -> Result<(ResidualNormTensors, Tensor, Tensor)> {
    let cols = projection
        .shape()
        .dims()
        .last()
        .copied()
        .ok_or_else(|| Error::Other("PI0.5 AdaRMS input has no columns".into()))?;
    let norm_style = bf16_vector_prefix(norm_style, 2 * cols)?;
    let mut hidden = ctx.allocate_output(projection.shape().clone(), DType::BF16)?;
    let mut normalized = ctx.allocate_output(projection.shape().clone(), DType::BF16)?;
    let rows = projection.shape().dims()[0];
    let mut codes = ctx.allocate_output(projection.shape().clone(), DType::F8E4M3)?;
    let mut scales = ctx.allocate_output(Shape::new(vec![rows]), DType::F32)?;
    let args = crate::ascend_pi05::backend::ops::AdaGateResidualRmsNormArgs::new(
        projection,
        residual,
        &norm_style,
        gate_style,
        &mut hidden,
        &mut normalized,
        eps,
    );
    if dynamic {
        crate::ascend_pi05::backend::ops::ada_gate_residual_rms_norm_quant(
            ctx, args, &mut codes, &mut scales,
        )?;
    } else if need_normalized {
        #[cfg(feature = "ascend-950-fp8")]
        crate::ascend_pi05::backend::ops::ada_gate_residual_rms_norm_cast_normalized_only(
            ctx, args,
        )?;
        #[cfg(not(feature = "ascend-950-fp8"))]
        crate::ascend_pi05::backend::ops::ada_gate_residual_rms_norm_cast(ctx, args, &mut codes)?;
    } else {
        crate::ascend_pi05::backend::ops::ada_gate_residual_rms_norm_cast_codes_only(
            ctx, args, &mut codes,
        )?;
    }
    Ok((ResidualNormTensors { hidden, normalized }, codes, scales))
}

#[allow(clippy::too_many_arguments)]
pub fn language_layer_bf16(
    ctx: &Context,
    config: GemmaVariantConfig,
    weights: &Bf16DeviceLanguageLayer,
    input: &Tensor,
    compute_tail: bool,
    position_offset: usize,
    rms_eps: f32,
    rope_theta: f32,
) -> Result<Bf16LanguageLayerOutput> {
    language_layer_bf16_with_policies(
        ctx,
        &L3Policies::default(),
        config,
        weights,
        input,
        compute_tail,
        position_offset,
        rms_eps,
        rope_theta,
    )
}

#[allow(clippy::too_many_arguments)]
fn language_layer_bf16_with_policies(
    ctx: &Context,
    policies: &L3Policies,
    config: GemmaVariantConfig,
    weights: &Bf16DeviceLanguageLayer,
    input: &Tensor,
    compute_tail: bool,
    position_offset: usize,
    rms_eps: f32,
    rope_theta: f32,
) -> Result<Bf16LanguageLayerOutput> {
    let normalized = rms_bf16(ctx, input, &weights.input_norm_scale, rms_eps)?;
    let qkv = gemm_bf16(ctx, policies, &normalized, &weights.qkv)?;
    let qkv = split_qkv_rope_bf16(
        ctx,
        &qkv,
        weights.qkv.bias.as_ref(),
        config.num_heads,
        config.num_kv_heads,
        config.head_dim,
        rope_theta,
        position_offset,
    )?;
    let tokens = input.shape().dims()[0];
    if !compute_tail {
        return Ok(Bf16LanguageLayerOutput {
            hidden: input.clone(),
            key: qkv.key_2d(tokens, config.head_dim)?,
            value: qkv.value_2d(tokens, config.head_dim)?,
        });
    }
    let attention = mqa_bf16(ctx, policies, &qkv.q, &qkv.k, &qkv.v, tokens, false, None, None)?
        .reshape(vec![tokens, config.num_heads * config.head_dim])?;
    let projected = gemm_bf16(ctx, policies, &attention, &weights.output)?;
    let (down, residual) =
        language_mlp_projection_bf16(ctx, policies, &projected, input, weights, rms_eps, None)?;
    let hidden = bias_residual_bf16(ctx, &down, weights.down.bias.as_ref(), &residual)?;
    Ok(Bf16LanguageLayerOutput {
        hidden,
        key: qkv.key_2d(tokens, config.head_dim)?,
        value: qkv.value_2d(tokens, config.head_dim)?,
    })
}

/// Language prefix layer that writes K/V directly into the persistent cache
/// (final layout) instead of producing row tensors that are then copied.
///
/// Language attention reads the prefix rows. The action expert fills its
/// suffix rows, and the cache finalizer initializes any physical padding.
#[cfg(any(feature = "ascend-910b-fusions", feature = "ascend-950-fp8"))]
#[allow(clippy::too_many_arguments)]
fn language_layer_bf16_into_cache(
    ctx: &Context,
    policies: &L3Policies,
    config: GemmaVariantConfig,
    weights: &Bf16DeviceLanguageLayer,
    input: &Tensor,
    attention_normalized: Option<&Tensor>,
    next_layer: Option<&Bf16DeviceLanguageLayer>,
    position_offset: usize,
    rms_eps: f32,
    rope_theta: f32,
    key_cache: &Tensor,
    value_cache: &Tensor,
    cache_offset: usize,
    packed_value: Option<&mut Tensor>,
    mlp_scratch: &mut LanguageMlpScratch,
) -> Result<(Tensor, Option<Tensor>)> {
    let tokens = input.shape().dims()[0];
    let normalized = match attention_normalized {
        Some(normalized) => normalized.clone(),
        None => rms_bf16(ctx, input, &weights.input_norm_scale, rms_eps)?,
    };
    #[cfg(feature = "ascend-950-fp8")]
    if next_layer.is_none()
        && weights.qkv.weight.dtype() == DType::F8E4M3
        && weights
            .qkv
            .channel_scales
            .as_ref()
            .is_some_and(|scales| scales.dtype() == DType::I64)
        && weights.qkv.bias.is_none()
    {
        // The last language layer only materializes K/V for the cache: skip
        // the Q projection columns and Q RoPE scatter.
        let q_cols = config.num_heads * config.head_dim;
        let kv_cols = config.num_kv_heads * config.head_dim;
        let kv = super::fp8_static::slice_packed_cast_linear(&weights.qkv, q_cols, 2 * kv_cols)?;
        let projected = super::fp8_static::project_with_prequant(
            ctx, policies, &normalized, &kv, false, None,
        )?;
        split_kv_rope_into_cache_bf16(
            ctx,
            &projected,
            config.num_kv_heads,
            config.head_dim,
            rope_theta,
            position_offset,
            key_cache,
            value_cache,
            cache_offset,
        )?;
        return Ok((input.clone(), None));
    }
    let qkv = gemm_bf16(ctx, policies, &normalized, &weights.qkv)?;
    #[cfg(feature = "ascend-910b-fusions")]
    let packed_value = packed_value.map(PackedRopeValue::Prefix);
    #[cfg(not(feature = "ascend-910b-fusions"))]
    let packed_value = {
        let _ = packed_value;
        None
    };
    let q = split_qkv_rope_into_cache_bf16(
        ctx,
        &qkv,
        weights.qkv.bias.as_ref(),
        config.num_heads,
        config.num_kv_heads,
        config.head_dim,
        rope_theta,
        position_offset,
        key_cache,
        value_cache,
        cache_offset,
        packed_value,
    )?;
    let Some(next_layer) = next_layer else {
        return Ok((input.clone(), None));
    };
    let key = slice_kv_rows_bf16(
        key_cache,
        cache_offset,
        tokens,
        config.num_kv_heads,
        config.head_dim,
    )?;
    let value = slice_kv_rows_bf16(
        value_cache,
        cache_offset,
        tokens,
        config.num_kv_heads,
        config.head_dim,
    )?;
    let attention = mqa_bf16(ctx, policies, &q, &key, &value, tokens, false, None, None)?
        .reshape(vec![tokens, config.num_heads * config.head_dim])?;
    let projected = gemm_bf16(ctx, policies, &attention, &weights.output)?;
    let (down, residual) = language_mlp_projection_bf16(
        ctx, policies, &projected, input, weights, rms_eps, Some(mlp_scratch),
    )?;
    #[cfg(feature = "ascend-910b-fusions")]
    if weights.down.channel_scales.is_some()
        && weights.down.bias.is_none()
        && next_layer.qkv.channel_scales.is_none()
    {
        if let Some((hidden, normalized)) =
            crate::ascend_pi05::backend::ops::try_add_rounded_rms_norm(
                ctx,
                &down,
                &residual,
                &next_layer.input_norm_scale,
                rms_eps,
            )?
        {
            return Ok((hidden, Some(normalized)));
        }
    }
    // 950-native: fold the MLP residual add into the next layer's input
    // RMSNorm (`AddRmsNorm`) instead of materializing hidden with a standalone
    // `aclnnAdd` and then re-reading it in a separate `RmsNorm` launch. Both
    // outputs are consumed by the next iteration (`hidden` for the residual
    // chain, `normalized` as its attention input), mirroring the post-attention
    // norm path that already uses the same fused op.
    #[cfg(feature = "ascend-950-fp8")]
    {
        let fused = bias_residual_rms_bf16(
            ctx,
            &down,
            weights.down.bias.as_ref(),
            &residual,
            &next_layer.input_norm_scale,
            rms_eps,
        )?;
        return Ok((fused.hidden, Some(fused.normalized)));
    }
    #[allow(unreachable_code)]
    let hidden = bias_residual_bf16(ctx, &down, weights.down.bias.as_ref(), &residual)?;
    Ok((hidden, None))
}

#[allow(clippy::too_many_arguments)]
pub fn action_layer_bf16(
    ctx: &Context,
    config: GemmaVariantConfig,
    weights: &Bf16DeviceActionLayer,
    input: &Tensor,
    attention_normalized: Option<&Tensor>,
    attention_modulation: &Tensor,
    mlp_modulation: &Tensor,
    next_norm_modulation: &Tensor,
    prefix_k: &Tensor,
    prefix_v: &Tensor,
    position_offset: usize,
    kv_cache_offset: usize,
    kv_key_count: usize,
    rms_eps: f32,
    rope_theta: f32,
) -> Result<Bf16ActionLayerOutput> {
    let mut pending_out = None;
    action_layer_bf16_with_policies(
        ctx,
        &L3Policies::default(),
        config,
        weights,
        input,
        attention_normalized,
        None,
        true,
        attention_modulation,
        mlp_modulation,
        next_norm_modulation,
        prefix_k,
        prefix_v,
        position_offset,
        kv_cache_offset,
        kv_key_count,
        false,
        None,
        None,
        true,
        rms_eps,
        rope_theta,
        None,
        &mut pending_out,
    )
}

#[derive(Clone)]
struct PendingDownAdarms {
    projected: Tensor,
    residual: Tensor,
    gate_style: Tensor,
    norm_style: Tensor,
    eps: f32,
}

#[derive(Default)]
struct ActionLayerScratch {
    scores: Option<Tensor>,
    geglu: Option<Bf16GeGluScratch>,
    #[cfg(feature = "ascend-950-fp8")]
    fused_ws: Option<Tensor>,
    #[cfg(feature = "ascend-950-fp8")]
    fused_codes: Option<Tensor>,
    #[cfg(feature = "ascend-950-fp8")]
    fused_hidden: Option<Tensor>,
    #[cfg(feature = "ascend-950-fp8")]
    qkv_codes: Option<Tensor>,
    #[cfg(feature = "ascend-950-fp8")]
    qkv_hidden: Option<Tensor>,
}

#[cfg(feature = "ascend-950-fp8")]
const EXPERT_GATE_UP_BLOCKS: u32 = 20;
#[cfg(feature = "ascend-950-fp8")]
const EXPERT_GE_UP_WS_ELEMS: usize = 20 * 2 * 64 * 256;

#[allow(clippy::too_many_arguments)]
fn action_layer_bf16_with_policies(
    ctx: &Context,
    policies: &L3Policies,
    config: GemmaVariantConfig,
    weights: &Bf16DeviceActionLayer,
    input: &Tensor,
    attention_normalized: Option<&Tensor>,
    attention_codes: Option<&Tensor>,
    need_next_normalized: bool,
    attention_modulation: &Tensor,
    mlp_modulation: &Tensor,
    next_norm_modulation: &Tensor,
    prefix_k: &Tensor,
    prefix_v: &Tensor,
    position_offset: usize,
    kv_cache_offset: usize,
    kv_key_count: usize,
    allow_padded_cache: bool,
    mut scratch: Option<&mut ActionLayerScratch>,
    packed_value: Option<&Tensor>,
    store_dense_value: bool,
    rms_eps: f32,
    rope_theta: f32,
    pending_in: Option<PendingDownAdarms>,
    pending_out: &mut Option<PendingDownAdarms>,
) -> Result<Bf16ActionLayerOutput> {
    let scratch_available = scratch.is_some();
    let qkv_fp8_cast = weights.qkv.weight.dtype() == DType::F8E4M3
        && weights
            .qkv
            .channel_scales
            .as_ref()
            .is_some_and(|scales| scales.dtype() == DType::I64);
    let qkv_wdims = weights.qkv.weight.shape().dims();
    let qkv_sdims = weights
        .qkv
        .channel_scales
        .as_ref()
        .map(|s| s.shape().dims().to_vec());
    let qkv_adarms_ready = qkv_fp8_cast
        && input.shape().dims()[0] == 50
        && config.num_heads == 8
        && config.num_kv_heads == 1
        && config.head_dim == 256
        && weights.qkv.bias.is_none()
        && qkv_wdims == [2560, 1024]
        && qkv_sdims.as_deref() == Some(&[2560][..]);
    let mut pending_for_qkv: Option<PendingDownAdarms> = None;
    let mut hidden_override: Option<Tensor> = None;
    let mut codes_override: Option<Tensor> = None;
    if let Some(p) = pending_in {
        if qkv_adarms_ready && scratch_available {
            pending_for_qkv = Some(p);
        } else {
            let (fp, cp, _scales) = adaptive_gate_residual_rms_bf16_fp8(
                ctx,
                &p.projected,
                &p.residual,
                &p.gate_style,
                &p.norm_style,
                p.eps,
                false,
                false,
            )?;
            hidden_override = Some(fp.hidden);
            codes_override = Some(cp);
        }
    }
    let pending_hidden: Option<Tensor> = if pending_for_qkv.is_some() {
        match scratch.as_deref_mut() {
            Some(s) => {
                if s.qkv_hidden
                    .as_ref()
                    .is_none_or(|t| t.shape().dims() != [50, 1024] || t.dtype() != DType::BF16)
                {
                    s.qkv_hidden = Some(ctx.allocate_output(
                        Shape::new(vec![50, 1024]),
                        DType::BF16,
                    )?);
                }
                Some(s.qkv_hidden.as_ref().unwrap().clone())
            }
            None => Some(ctx.allocate_output(Shape::new(vec![50, 1024]), DType::BF16)?),
        }
    } else {
        None
    };
    let pending_codes: Option<Tensor> = if pending_for_qkv.is_some() {
        match scratch.as_deref_mut() {
            Some(s) => {
                if s.qkv_codes
                    .as_ref()
                    .is_none_or(|t| t.shape().dims() != [50, 1024] || t.dtype() != DType::F8E4M3)
                {
                    s.qkv_codes = Some(ctx.allocate_output(
                        Shape::new(vec![50, 1024]),
                        DType::F8E4M3,
                    )?);
                }
                Some(s.qkv_codes.as_ref().unwrap().clone())
            }
            None => Some(ctx.allocate_output(Shape::new(vec![50, 1024]), DType::F8E4M3)?),
        }
    } else {
        None
    };
    let input: &Tensor = if let Some(h) = pending_hidden.as_ref() {
        h
    } else if let Some(h) = hidden_override.as_ref() {
        h
    } else {
        input
    };
    let mut first_codes: Option<Tensor> = None;
    let normalized = if pending_for_qkv.is_some() {
        input.clone()
    } else {
        match attention_normalized {
            Some(value) => value.clone(),
            None => {
                if qkv_fp8_cast {
                    let (normalized, codes) =
                        adaptive_rms_bf16_codes(ctx, input, attention_modulation, rms_eps)?;
                    first_codes = Some(codes);
                    normalized
                } else {
                    adaptive_rms_bf16(ctx, input, attention_modulation, rms_eps)?
                }
            }
        }
    };
    let qkv_codes: Option<&Tensor> = if pending_for_qkv.is_some() {
        pending_codes.as_ref()
    } else if let Some(codes) = codes_override.as_ref() {
        Some(codes)
    } else {
        attention_codes.or(first_codes.as_ref())
    };
    #[cfg(feature = "ascend-950-fp8")]
    let fused_qkv_q = {
        if qkv_adarms_ready {
            if let Some(codes) = qkv_codes {
                if codes.shape().dims() == [50, 1024] {
                    let mut q = ctx.allocate_output(
                        Shape::new(vec![50, config.num_heads, config.head_dim]),
                        DType::BF16,
                    )?;
                    let ws = {
                        let needs_alloc = match scratch.as_deref() {
                            Some(scratch) => scratch
                                .fused_ws
                                .as_ref()
                                .is_none_or(|t| t.numel() != EXPERT_GE_UP_WS_ELEMS),
                            None => true,
                        };
                        if needs_alloc {
                            if let Some(scratch) = scratch.as_deref_mut() {
                                let ws = ctx.allocate_output(
                                    Shape::new(vec![EXPERT_GE_UP_WS_ELEMS]),
                                    DType::BF16,
                                )?;
                                scratch.fused_ws = Some(ws);
                            }
                        }
                        match scratch.as_deref() {
                            Some(scratch) if scratch.fused_ws.is_some() => {
                                scratch.fused_ws.as_ref().unwrap().clone()
                            }
                            _ => ctx.allocate_output(
                                Shape::new(vec![EXPERT_GE_UP_WS_ELEMS]),
                                DType::BF16,
                            )?,
                        }
                    };
                    let mut ws_mut = ws;
                    if let Some(p) = pending_for_qkv.take() {
                        let hidden_buf = pending_hidden
                            .as_ref()
                            .expect("pending hidden buffer");
                        crate::ascend_pi05::backend::ops::expert_qkv_rope_adarms(
                            ctx,
                            codes,
                            &weights.qkv.weight,
                            weights.qkv.channel_scales.as_ref().unwrap(),
                            &mut ws_mut,
                            &q,
                            prefix_k,
                            prefix_v,
                            position_offset,
                            kv_cache_offset,
                            rope_theta,
                            10,
                            crate::ascend_pi05::backend::ops::ExpertGateUpAdarms {
                                projection: &p.projected,
                                residual: &p.residual,
                                gate_style: &p.gate_style,
                                norm_style: &p.norm_style,
                                hidden_out: hidden_buf,
                                eps: rms_eps,
                            },
                        )?;
                    } else {
                        crate::ascend_pi05::backend::ops::expert_qkv_rope(
                            ctx,
                            codes,
                            &weights.qkv.weight,
                            weights.qkv.channel_scales.as_ref().unwrap(),
                            &mut ws_mut,
                            &q,
                            prefix_k,
                            prefix_v,
                            position_offset,
                            kv_cache_offset,
                            rope_theta,
                            10,
                        )?;
                    }
                    Some(q)
                } else {
                    None
                }
            } else {
                None
            }
        } else {
            None
        }
    };
    #[cfg(feature = "ascend-950-fp8")]
    if pending_for_qkv.is_some() {
        return Err(Error::Other(
            "pending post-down AdaRMS could not fuse into expert QKV".into(),
        ));
    }
    #[cfg(not(feature = "ascend-950-fp8"))]
    let fused_qkv_q: Option<Tensor> = None;
    let q = match fused_qkv_q {
        Some(q) => q,
        None => {
            let qkv = match (qkv_fp8_cast, qkv_codes) {
                (true, Some(codes)) => super::fp8_static::project_with_prequant(
                    ctx,
                    policies,
                    &normalized,
                    &weights.qkv,
                    false,
                    Some((codes, None)),
                )?,
                _ => gemm_bf16(ctx, policies, &normalized, &weights.qkv)?,
            };
            #[cfg(feature = "ascend-910b-fusions")]
            let packed_value = packed_value.filter(|_| {
                allow_padded_cache
                    && crate::ascend_pi05::backend::ops::padded_small_mqa_rows(
                        &[input.shape().dims()[0], config.num_heads, config.head_dim],
                        kv_key_count,
                        config.num_kv_heads,
                    )
                    .is_some_and(|rows| rows == prefix_k.shape().dims()[0])
            });
            split_qkv_rope_into_cache_bf16(
                ctx,
                &qkv,
                weights.qkv.bias.as_ref(),
                config.num_heads,
                config.num_kv_heads,
                config.head_dim,
                rope_theta,
                position_offset,
                prefix_k,
                prefix_v,
                kv_cache_offset,
                packed_value.map(|value| PackedRopeValue::Suffix(value, store_dense_value)),
            )?
        }
    };
    let attention = mqa_bf16(
        ctx,
        policies,
        &q,
        prefix_k,
        prefix_v,
        kv_key_count,
        allow_padded_cache,
        scratch.as_deref_mut().map(|scratch| &mut scratch.scores),
        packed_value,
    )?
    .reshape(vec![input.shape().dims()[0], config.num_heads * config.head_dim])?;
    let projected = gemm_bf16(ctx, policies, &attention, &weights.output)?;
    // When the expert gate/up runs FP8, the AdaRMS kernel emits the activation
    // codes itself so the projection needs no standalone DynamicQuant launch:
    // dynamic per-token scales use the INT64-weight path otherwise, and the
    // cast-only weight recipe uses the cheaper no-rescale epilogue.
    let fp8_gate_up = weights.gate_up.weight.dtype() == DType::F8E4M3;
    let dynamic_fp8 = fp8_gate_up
        && weights
            .gate_up
            .channel_scales
            .as_ref()
            .is_some_and(|scales| scales.dtype() == DType::F32);
    let mut precomputed_down: Option<Tensor> = None;
    let fused_gate_up_950: Option<(ResidualNormTensors, Tensor)> = {
        #[cfg(feature = "ascend-950-fp8")]
        {
            let dims = weights.gate_up.weight.shape().dims();
            let scale_dims = weights
                .gate_up
                .channel_scales
                .as_ref()
                .map(|s| s.shape().dims().to_vec());
            let adarms_shape = projected.dtype() == DType::BF16
                && projected.shape().dims() == [50, 1024]
                && input.dtype() == DType::BF16
                && input.shape().dims() == [50, 1024]
                && attention_modulation.dtype() == DType::BF16
                && attention_modulation.numel() >= 3 * 1024
                && mlp_modulation.dtype() == DType::BF16
                && mlp_modulation.numel() >= 2 * 1024;
            if fp8_gate_up
                && !dynamic_fp8
                && adarms_shape
                && dims == [8192, 1024]
                && scale_dims.as_deref() == Some(&[8192][..])
            {
                let (ws, codes_buf, hidden_buf) = match scratch.as_deref_mut() {
                    Some(scratch) => {
                        if scratch
                            .fused_ws
                            .as_ref()
                            .is_none_or(|t| t.numel() != EXPERT_GE_UP_WS_ELEMS)
                        {
                            scratch.fused_ws = Some(ctx.allocate_output(
                                Shape::new(vec![EXPERT_GE_UP_WS_ELEMS]),
                                DType::BF16,
                            )?);
                        }
                        if scratch.fused_codes.is_none() {
                            scratch.fused_codes = Some(ctx.allocate_output(
                                Shape::new(vec![50, 1024]),
                                DType::F8E4M3,
                            )?);
                        }
                        if scratch.fused_hidden.is_none() {
                            scratch.fused_hidden = Some(ctx.allocate_output(
                                Shape::new(vec![50, 1024]),
                                DType::BF16,
                            )?);
                        }
                        (
                            scratch.fused_ws.as_ref().unwrap().clone(),
                            scratch.fused_codes.as_ref().unwrap().clone(),
                            scratch.fused_hidden.as_ref().unwrap().clone(),
                        )
                    }
                    None => (
                        ctx.allocate_output(
                            Shape::new(vec![EXPERT_GE_UP_WS_ELEMS]),
                            DType::BF16,
                        )?,
                        ctx.allocate_output(Shape::new(vec![50, 1024]), DType::F8E4M3)?,
                        ctx.allocate_output(Shape::new(vec![50, 1024]), DType::BF16)?,
                    ),
                };
                let mut out = ctx.allocate_output(Shape::new(vec![50, 4096]), DType::F8E4M3)?;
                let mut ws_mut = ws;
                let down_ready = weights.down.weight.dtype() == DType::F8E4M3
                    && weights.down.weight.shape().dims() == [1024, 4096]
                    && weights.down
                        .channel_scales
                        .as_ref()
                        .is_some_and(|s| s.shape().dims() == [1024] && s.dtype() == DType::I64)
                    && weights.down.bias.is_none();
                if down_ready {
                    let mut down_out = ctx.allocate_output(Shape::new(vec![50, 1024]), DType::BF16)?;
                    crate::ascend_pi05::backend::ops::expert_gate_up_down_geglu_adarms(
                        ctx,
                        &codes_buf,
                        &weights.gate_up.weight,
                        weights.gate_up.channel_scales.as_ref().unwrap(),
                        &mut ws_mut,
                        &mut out,
                        EXPERT_GATE_UP_BLOCKS,
                        crate::ascend_pi05::backend::ops::ExpertGateUpAdarms {
                            projection: &projected,
                            residual: input,
                            gate_style: attention_modulation,
                            norm_style: mlp_modulation,
                            hidden_out: &hidden_buf,
                            eps: rms_eps,
                        },
                        &weights.down.weight,
                        weights.down.channel_scales.as_ref().unwrap(),
                        &mut down_out,
                    )?;
                    precomputed_down = Some(down_out);
                } else {
                    crate::ascend_pi05::backend::ops::expert_gate_up_geglu_adarms(
                        ctx,
                        &codes_buf,
                        &weights.gate_up.weight,
                        weights.gate_up.channel_scales.as_ref().unwrap(),
                        &mut ws_mut,
                        &mut out,
                        EXPERT_GATE_UP_BLOCKS,
                        crate::ascend_pi05::backend::ops::ExpertGateUpAdarms {
                            projection: &projected,
                            residual: input,
                            gate_style: attention_modulation,
                            norm_style: mlp_modulation,
                            hidden_out: &hidden_buf,
                            eps: rms_eps,
                        },
                    )?;
                }
                Some((
                    ResidualNormTensors {
                        hidden: hidden_buf.clone(),
                        normalized: hidden_buf,
                    },
                    out,
                ))
            } else {
                None
            }
        }
        #[cfg(not(feature = "ascend-950-fp8"))]
        {
            None
        }
    };
    let (fused, activated) = if let Some(pair) = fused_gate_up_950 {
        pair
    } else if fp8_gate_up {
        let (fused, codes, scales) = adaptive_gate_residual_rms_bf16_fp8(
            ctx,
            &projected,
            input,
            attention_modulation,
            mlp_modulation,
            rms_eps,
            dynamic_fp8,
            false,
        )?;
        #[cfg(feature = "ascend-950-fp8")]
        let fused_gate_up = {
            let dims = weights.gate_up.weight.shape().dims();
            let scale_dims = weights
                .gate_up
                .channel_scales
                .as_ref()
                .map(|s| s.shape().dims().to_vec());
            if !dynamic_fp8
                && dims == [8192, 1024]
                && codes.shape().dims() == [50, 1024]
                && scale_dims.as_deref() == Some(&[8192][..])
            {
                let mut out = ctx.allocate_output(Shape::new(vec![50, 4096]), DType::F8E4M3)?;
                let ws = scratch
                    .as_deref_mut()
                    .map(|scratch| {
                        let needs_alloc = scratch
                            .fused_ws
                            .as_ref()
                            .is_none_or(|t| t.numel() != EXPERT_GE_UP_WS_ELEMS);
                        if needs_alloc {
                            let ws = ctx
                                .allocate_output(
                                    Shape::new(vec![EXPERT_GE_UP_WS_ELEMS]),
                                    DType::BF16,
                                )
                                .unwrap();
                            scratch.fused_ws = Some(ws);
                        }
                        scratch.fused_ws.as_ref().unwrap()
                    })
                    .cloned();
                let local_ws;
                let ws = match ws {
                    Some(ws) => ws,
                    None => {
                        local_ws = ctx.allocate_output(
                            Shape::new(vec![EXPERT_GE_UP_WS_ELEMS]),
                            DType::BF16,
                        )?;
                        local_ws
                    }
                };
                let mut ws_mut = ws.clone();
                crate::ascend_pi05::backend::ops::expert_gate_up_geglu(
                    ctx,
                    &codes,
                    &weights.gate_up.weight,
                    weights.gate_up.channel_scales.as_ref().unwrap(),
                    &mut ws_mut,
                    &mut out,
                    EXPERT_GATE_UP_BLOCKS,
                )?;
                Some(out)
            } else {
                None
            }
        };
        #[cfg(not(feature = "ascend-950-fp8"))]
        let fused_gate_up: Option<Tensor> = None;
        let activated = match fused_gate_up {
            Some(out) => out,
            None => gemm_geglu_bf16_prequant(
                ctx,
                policies,
                &fused.normalized,
                &weights.gate_up,
                scratch.map(|scratch| &mut scratch.geglu),
                Some((&codes, &scales)),
            )?,
        };
        (fused, activated)
    } else {
        let fused = adaptive_gate_residual_rms_bf16(
            ctx,
            &projected,
            input,
            attention_modulation,
            mlp_modulation,
            rms_eps,
        )?;
        let activated = gemm_geglu_bf16(
            ctx,
            policies,
            &fused.normalized,
            &weights.gate_up,
            scratch.map(|scratch| &mut scratch.geglu),
        )?;
        (fused, activated)
    };
    #[cfg(feature = "ascend-910b-fusions")]
    if weights.down.channel_scales.is_none()
        && policies.gemm.impl_preference == crate::ascend_pi05::backend::ops::GemmImpl::AclnnMatmul
    {
        if let Some((hidden, next_normalized)) = crate::ascend_pi05::backend::ops::try_action_down_gate(
            ctx,
            &activated,
            &weights.down.weight,
            WeightVersion::new(1),
            &fused.hidden,
            mlp_modulation,
            next_norm_modulation,
            rms_eps,
        )? {
            return Ok(Bf16ActionLayerOutput {
                hidden,
                next_normalized,
                next_norm_codes: None,
            });
        }
    }
    let projected = match precomputed_down {
        Some(out) => out,
        None => gemm_bf16(ctx, policies, &activated, &weights.down)?,
    };
    #[cfg(feature = "ascend-950-fp8")]
    if !need_next_normalized && qkv_adarms_ready && scratch_available {
        *pending_out = Some(PendingDownAdarms {
            projected: projected.clone(),
            residual: fused.hidden.clone(),
            gate_style: mlp_modulation.clone(),
            norm_style: next_norm_modulation.clone(),
            eps: rms_eps,
        });
        return Ok(Bf16ActionLayerOutput {
            hidden: fused.hidden.clone(),
            next_normalized: fused.hidden.clone(),
            next_norm_codes: None,
        });
    }
    let (fused, next_norm_codes) = if qkv_fp8_cast {
        let (fused, codes, _scales) = adaptive_gate_residual_rms_bf16_fp8(
            ctx,
            &projected,
            &fused.hidden,
            mlp_modulation,
            next_norm_modulation,
            rms_eps,
            false,
            need_next_normalized,
        )?;
        (fused, Some(codes))
    } else {
        let fused = adaptive_gate_residual_rms_bf16(
            ctx,
            &projected,
            &fused.hidden,
            mlp_modulation,
            next_norm_modulation,
            rms_eps,
        )?;
        (fused, None)
    };
    Ok(Bf16ActionLayerOutput {
        hidden: fused.hidden,
        next_normalized: fused.normalized,
        next_norm_codes,
    })
}

/// Variant of [`action_layer_bf16_with_policies`] that captures every
/// intermediate tensor inside the block. Used only for precision alignment
/// diagnostics on step.0 action_layer.0 (the first transformer block).
#[allow(clippy::too_many_arguments)]
fn action_layer_bf16_with_policies_dump(
    ctx: &Context,
    policies: &L3Policies,
    config: GemmaVariantConfig,
    weights: &Bf16DeviceActionLayer,
    input: &Tensor,
    attention_normalized: Option<&Tensor>,
    attention_modulation: &Tensor,
    mlp_modulation: &Tensor,
    next_norm_modulation: &Tensor,
    prefix_k: &Tensor,
    prefix_v: &Tensor,
    position_offset: usize,
    kv_cache_offset: usize,
    kv_key_count: usize,
    rms_eps: f32,
    rope_theta: f32,
) -> Result<(Bf16ActionLayerOutput, Bf16ActionLayerInternals)> {
    let normalized = match attention_normalized {
        Some(value) => value.clone(),
        None => adaptive_rms_bf16(ctx, input, attention_modulation, rms_eps)?,
    };
    let qkv = gemm_bf16(ctx, policies, &normalized, &weights.qkv)?;
    let q = split_qkv_rope_into_cache_bf16(
        ctx,
        &qkv,
        weights.qkv.bias.as_ref(),
        config.num_heads,
        config.num_kv_heads,
        config.head_dim,
        rope_theta,
        position_offset,
        prefix_k,
        prefix_v,
        kv_cache_offset,
        None,
    )?;
    // Capture K and V from the prefix cache (post-RoPE for K).
    let seq_len = input.shape().dims()[0];
    let kv_heads = config.num_kv_heads;
    let head_dim = config.head_dim;
    let k_post_rope = slice_kv_rows_bf16(prefix_k, kv_cache_offset, seq_len, kv_heads, head_dim)?;
    let v = slice_kv_rows_bf16(prefix_v, kv_cache_offset, seq_len, kv_heads, head_dim)?;
    let attention = mqa_bf16(ctx, policies, &q, prefix_k, prefix_v, kv_key_count, true, None, None)?
        .reshape(vec![input.shape().dims()[0], config.num_heads * config.head_dim])?;
    let q_post_rope = q.clone();
    let attn_out = attention.clone();
    let projected = gemm_bf16(ctx, policies, &attention, &weights.output)?;
    let attn_proj = projected.clone();
    let fused = adaptive_gate_residual_rms_bf16(
        ctx,
        &projected,
        input,
        attention_modulation,
        mlp_modulation,
        rms_eps,
    )?;
    let post_attn_hidden = fused.hidden.clone();
    let post_attn_norm = fused.normalized.clone();
    let activated = gemm_geglu_bf16(ctx, policies, &fused.normalized, &weights.gate_up, None)?;
    let geglu_out = activated.clone();
    let projected = gemm_bf16(ctx, policies, &activated, &weights.down)?;
    let mlp_proj = projected.clone();
    let fused = adaptive_gate_residual_rms_bf16(
        ctx,
        &projected,
        &fused.hidden,
        mlp_modulation,
        next_norm_modulation,
        rms_eps,
    )?;
    Ok((
        Bf16ActionLayerOutput {
            hidden: fused.hidden.clone(),
            next_normalized: fused.normalized.clone(),
            next_norm_codes: None,
        },
        Bf16ActionLayerInternals {
            normalized,
            qkv,
            q_post_rope,
            k_post_rope,
            v,
            attn_out,
            attn_proj,
            post_attn_hidden,
            post_attn_norm,
            geglu_out,
            mlp_proj,
            mlp_hidden: fused.hidden,
            mlp_next_norm: fused.normalized,
        },
    ))
}

/// Slice `seq_len` rows starting at `offset` from a KV cache tensor.
/// Cache is 2D [cache_rows, kv_heads * head_dim]; output is 3D
/// [seq_len, kv_heads, head_dim]. The returned tensor shares storage with
/// `cache` (a view), so callers must dump it before any subsequent write to
/// the same cache region. In our dump path, this is safe because each layer
/// has its own KV cache (`prefix.keys[index]`), and we only dump layer 0
/// before any other layer writes to its own cache.
fn slice_kv_rows_bf16(
    cache: &Tensor,
    offset: usize,
    seq_len: usize,
    kv_heads: usize,
    head_dim: usize,
) -> Result<Tensor> {
    let dims = cache.shape().dims();
    if dims.len() != 2 || dims[1] != kv_heads * head_dim {
        return Err(Error::Other(format!(
            "slice_kv_rows_bf16: cache shape mismatch, got {:?}, expected [_, {}]",
            dims,
            kv_heads * head_dim
        )));
    }
    if offset + seq_len > dims[0] {
        return Err(Error::Other(format!(
            "slice_kv_rows_bf16: offset+seq_len exceeds cache rows: {}+{} > {}",
            offset, seq_len, dims[0]
        )));
    }
    let row_bytes = kv_heads * head_dim * DType::BF16.size_in_bytes();
    let start_byte = offset * row_bytes;
    let bytes = seq_len * row_bytes;
    DeviceBuffer::from_tensor(cache)
        .and_then(|buffer| buffer.view(start_byte, bytes))
        .and_then(|buffer| {
            buffer.as_tensor(Shape::new(vec![seq_len, kv_heads, head_dim]), DType::BF16)
        })
        .map_err(|e| Error::Other(format!("slice_kv_rows_bf16: {e}")))
}

pub fn vision_patch_embed_bf16(
    ctx: &Context,
    weights: &Bf16LinearWeights,
    position_embedding: &Tensor,
    patches: &Tensor,
    patches_per_view: usize,
) -> Result<Tensor> {
    vision_patch_embed_bf16_with_policies(
        ctx,
        &L3Policies::default(),
        weights,
        position_embedding,
        patches,
        patches_per_view,
    )
}

fn vision_patch_embed_bf16_with_policies(
    ctx: &Context,
    policies: &L3Policies,
    weights: &Bf16LinearWeights,
    position_embedding: &Tensor,
    patches: &Tensor,
    patches_per_view: usize,
) -> Result<Tensor> {
    // Fold the patch-embedding bias into the GEMM launch and add the per-view
    // position table in place (no tiled position copy, no bias Add launch).
    let projection = gemm_bias_optional_bf16(ctx, policies, patches, weights)?;
    let mut out = projection.clone();
    let mut args = GatherArgs::new(GatherSemantic::BiasPosition, &projection, &mut out);
    args.position = Some(position_embedding);
    args.tokens_per_view = patches_per_view;
    l3_gather(ctx, args)?;
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
pub fn vision_layer_bf16(
    ctx: &Context,
    weights: &Bf16DeviceVisionBlock,
    input: &Tensor,
    patches_per_view: usize,
    heads: usize,
    head_dim: usize,
    layer_norm_eps: f32,
) -> Result<Tensor> {
    vision_layer_bf16_with_policies(
        ctx,
        &L3Policies::default(),
        weights,
        input,
        patches_per_view,
        heads,
        head_dim,
        layer_norm_eps,
    )
}

/// Use the backend's preferred placement of the vision QKV bias.
fn vision_qkv_bf16(
    ctx: &Context,
    policies: &L3Policies,
    normalized: &Tensor,
    weights: &Bf16LinearWeights,
    heads: usize,
    head_dim: usize,
) -> Result<QkvTensors> {
    #[cfg(feature = "ascend-910b-fusions")]
    if crate::ascend_pi05::backend::ops::prefer_qkv_bias_fusion(
        normalized.shape().dims().first().copied().unwrap_or(0),
    ) {
        let qkv = gemm_bf16(ctx, policies, normalized, weights)?;
        return split_qkv_bias_bf16(ctx, &qkv, weights.bias.as_ref(), heads, head_dim);
    }
    let qkv = match weights.bias.as_ref() {
        Some(bias) => gemm_bias_bf16(ctx, policies, normalized, weights, bias)?,
        None => gemm_bf16(ctx, policies, normalized, weights)?,
    };
    split_qkv_bias_bf16(ctx, &qkv, None, heads, head_dim)
}

#[allow(clippy::too_many_arguments)]
fn vision_layer_bf16_with_policies(
    ctx: &Context,
    policies: &L3Policies,
    weights: &Bf16DeviceVisionBlock,
    input: &Tensor,
    patches_per_view: usize,
    heads: usize,
    head_dim: usize,
    layer_norm_eps: f32,
) -> Result<Tensor> {
    let normalized = layer_bf16(
        ctx,
        input,
        &weights.norm1.weight,
        &weights.norm1.bias,
        layer_norm_eps,
    )?;
    let qkv = vision_qkv_bf16(ctx, policies, &normalized, &weights.qkv, heads, head_dim)?;
    let attention = mha_bf16(
        ctx,
        policies,
        &qkv.q,
        &qkv.k,
        &qkv.v,
        patches_per_view,
        #[cfg(feature = "ascend-910b-fusions")]
        None,
    )?
    .reshape(vec![input.shape().dims()[0], heads * head_dim])?;
    let projection = gemm_bf16(ctx, policies, &attention, &weights.output)?;
    let fused = bias_residual_layer_bf16(
        ctx,
        &projection,
        weights.output.bias.as_ref(),
        input,
        &weights.norm2.weight,
        &weights.norm2.bias,
        layer_norm_eps,
    )?;
    let activation = gemm_bf16(ctx, policies, &fused.normalized, &weights.fc1)?;
    let activation = bias_activation_bf16(
        ctx,
        &activation,
        weights.fc1.bias.as_ref(),
        PointwiseActivation::Gelu,
    )?;
    let projection = gemm_bf16(ctx, policies, &activation, &weights.fc2)?;
    bias_residual_bf16(ctx, &projection, weights.fc2.bias.as_ref(), &fused.hidden)
}

/// Vision block whose FC2 bias + residual + *next* LayerNorm are folded into
/// one `AddLayerNorm`, consuming an already-normalized input. On 950 this
/// removes the two standalone `Add` launches plus the next block's LayerNorm
/// launch at every block boundary.
#[cfg(feature = "ascend-950-fp8")]
#[allow(clippy::too_many_arguments)]
fn vision_layer_bf16_with_next_norm(
    ctx: &Context,
    policies: &L3Policies,
    weights: &Bf16DeviceVisionBlock,
    normalized: &Tensor,
    input: &Tensor,
    patches_per_view: usize,
    heads: usize,
    head_dim: usize,
    layer_norm_eps: f32,
    next_norm: &crate::ascend_pi05::Bf16DeviceLayerNorm,
    vision_mlp_ws: &mut Tensor,
) -> Result<ResidualNormTensors> {
    let qkv = {
        #[cfg(feature = "ascend-950-fp8")]
        let fused_qkv = {
            let scales = weights
                .qkv
                .channel_scales
                .as_ref()
                .filter(|s| s.dtype() == DType::I64 && s.numel() == 3456);
            if weights.qkv.weight.dtype() == DType::F8E4M3
                && weights.qkv.weight.shape().dims() == [3456, 1152]
                && scales.is_some()
                && weights.qkv.bias.is_some()
                && normalized.dtype() == DType::BF16
                && normalized.shape().dims() == [768, 1152]
                && heads * head_dim == 1152
            {
                let mut codes = ctx.allocate_output(normalized.shape().clone(), DType::F8E4M3)?;
                crate::ascend_pi05::backend::ops::cast(
                    ctx,
                    normalized,
                    DType::F8E4M3,
                    &mut codes,
                )?;
                let bias = weights.qkv.bias.as_ref().unwrap();
                let mut qkv = allocate_qkv_bf16(ctx, 768, heads, head_dim)?;
                crate::ascend_pi05::backend::ops::vision_qkv_fused(
                    ctx,
                    &codes,
                    &weights.qkv.weight,
                    scales.unwrap(),
                    bias,
                    &mut qkv.q,
                    &mut qkv.k,
                    &mut qkv.v,
                )?;
                Some(qkv)
            } else {
                None
            }
        };
        #[cfg(not(feature = "ascend-950-fp8"))]
        let fused_qkv: Option<QkvTensors> = None;
        match fused_qkv {
            Some(qkv) => qkv,
            None => vision_qkv_bf16(ctx, policies, normalized, &weights.qkv, heads, head_dim)?,
        }
    };
    let attention = mha_bf16(ctx, policies, &qkv.q, &qkv.k, &qkv.v, patches_per_view)?
        .reshape(vec![input.shape().dims()[0], heads * head_dim])?;
    let projection = gemm_bf16(ctx, policies, &attention, &weights.output)?;
    #[cfg(feature = "ascend-950-fp8")]
    let norm_fused: Option<(Tensor, Tensor)> = {
        let fc1_scales = weights.fc1.channel_scales.as_ref().filter(|s| {
            s.dtype() == DType::I64 && s.numel() == 4304
        });
        let norm_ready = weights.output.bias.as_ref().is_some_and(|b| {
            b.dtype() == DType::BF16 && b.shape().dims() == [1152]
        }) && weights.norm2.weight.dtype() == DType::BF16
            && weights.norm2.weight.shape().dims() == [1152]
            && weights.norm2.bias.dtype() == DType::BF16
            && weights.norm2.bias.shape().dims() == [1152]
            && weights.fc1.weight.dtype() == DType::F8E4M3
            && weights.fc1.weight.shape().dims() == [4304, 1152]
            && weights.fc1.bias.as_ref().is_some_and(|b| b.dtype() == DType::BF16)
            && weights.fc2.weight.dtype() == DType::F8E4M3
            && weights.fc2.channel_scales.is_some()
            && projection.dtype() == DType::BF16
            && projection.shape().dims() == [768, 1152]
            && input.dtype() == DType::BF16
            && input.shape().dims() == [768, 1152];
        if norm_ready {
            if let Some(scales) = fc1_scales {
                let bias = weights.fc1.bias.as_ref().unwrap();
                let out_bias = weights.output.bias.as_ref().unwrap();
                let mut hidden = ctx.allocate_output(projection.shape().clone(), DType::BF16)?;
                let mut input_codes =
                    ctx.allocate_output(projection.shape().clone(), DType::F8E4M3)?;
                let mut codes =
                    ctx.allocate_output(Shape::new(vec![768, 4304]), DType::F8E4M3)?;
                crate::ascend_pi05::backend::ops::vision_fc1_gelu_norm_f8(
                    ctx,
                    &input_codes,
                    &weights.fc1.weight,
                    scales,
                    vision_mlp_ws,
                    bias,
                    &mut codes,
                    &projection,
                    input,
                    out_bias,
                    &weights.norm2.weight,
                    &weights.norm2.bias,
                    &hidden,
                    layer_norm_eps,
                )?;
                let projected = super::fp8_static::project_with_prequant(
                    ctx, policies, &codes, &weights.fc2, false, None,
                )?;
                Some((hidden, projected))
            } else {
                None
            }
        } else {
            None
        }
    };
    #[cfg(not(feature = "ascend-950-fp8"))]
    let norm_fused: Option<(Tensor, Tensor)> = None;
    let (fused_hidden, projection) = match norm_fused {
        Some(pair) => pair,
        None => {
            let fused = bias_residual_layer_bf16(
                ctx,
                &projection,
                weights.output.bias.as_ref(),
                input,
                &weights.norm2.weight,
                &weights.norm2.bias,
                layer_norm_eps,
            )?;
            let projection = {
                #[cfg(feature = "ascend-950-fp8")]
                {
                    let fc1_scales = weights.fc1.channel_scales.as_ref().filter(|s| {
                        s.dtype() == DType::I64 && s.numel() == 4304
                    });
                    if let (Some(bias), Some(scales)) = (
                        weights.fc1.bias.as_ref().filter(|b| b.dtype() == DType::BF16),
                        fc1_scales,
                    ) {
                        let fused_ready = weights.fc1.weight.dtype() == DType::F8E4M3
                            && weights.fc1.weight.shape().dims() == [4304, 1152]
                            && fused.normalized.dtype() == DType::BF16
                            && fused.normalized.shape().dims() == [768, 1152]
                            && weights.fc2.weight.dtype() == DType::F8E4M3
                            && weights.fc2.channel_scales.is_some();
                        if fused_ready {
                            let mut input_codes = ctx.allocate_output(
                                fused.normalized.shape().clone(),
                                DType::F8E4M3,
                            )?;
                            crate::ascend_pi05::backend::ops::cast(
                                ctx,
                                &fused.normalized,
                                DType::F8E4M3,
                                &mut input_codes,
                            )?;
                            let mut codes =
                                ctx.allocate_output(Shape::new(vec![768, 4304]), DType::F8E4M3)?;
                            crate::ascend_pi05::backend::ops::vision_fc1_gelu_f8(
                                ctx,
                                &input_codes,
                                &weights.fc1.weight,
                                scales,
                                vision_mlp_ws,
                                bias,
                                &mut codes,
                            )?;
                            super::fp8_static::project_with_prequant(
                                ctx, policies, &codes, &weights.fc2, false, None,
                            )?
                        } else {
                            let activation =
                                gemm_bf16(ctx, policies, &fused.normalized, &weights.fc1)?;
                            let activation = bias_activation_bf16(
                                ctx,
                                &activation,
                                Some(bias),
                                PointwiseActivation::Gelu,
                            )?;
                            gemm_bf16(ctx, policies, &activation, &weights.fc2)?
                        }
                    } else {
                        let activation = gemm_bf16(ctx, policies, &fused.normalized, &weights.fc1)?;
                        let activation = bias_activation_bf16(
                            ctx,
                            &activation,
                            weights.fc1.bias.as_ref(),
                            PointwiseActivation::Gelu,
                        )?;
                        gemm_bf16(ctx, policies, &activation, &weights.fc2)?
                    }
                }
                #[cfg(not(feature = "ascend-950-fp8"))]
                {
                    let activation = gemm_bf16(ctx, policies, &fused.normalized, &weights.fc1)?;
                    let activation = bias_activation_bf16(
                        ctx,
                        &activation,
                        weights.fc1.bias.as_ref(),
                        PointwiseActivation::Gelu,
                    )?;
                    gemm_bf16(ctx, policies, &activation, &weights.fc2)?
                }
            };
            (fused.hidden, projection)
        }
    };
    bias_residual_layer_bf16(
        ctx,
        &projection,
        weights.fc2.bias.as_ref(),
        &fused_hidden,
        &next_norm.weight,
        &next_norm.bias,
        layer_norm_eps,
    )
}

/// 950 fast path: run one vision block while leaving the post-FFN
/// Add+LayerNorm for the *next* block's QKV prologue. `first_normalized`
/// selects the first-block path (precomputed norm + cast); otherwise the
/// incoming `tail_proj/tail_residual/tail_bias` are combined with
/// `norm_gamma/norm_beta` by the QKV kernel's AIV prologue to produce this
/// block's residual hidden and F8 QKV codes.
#[cfg(feature = "ascend-950-fp8")]
#[allow(clippy::too_many_arguments)]
fn vision_layer_950_folded(
    ctx: &Context,
    policies: &L3Policies,
    weights: &Bf16DeviceVisionBlock,
    patches_per_view: usize,
    heads: usize,
    head_dim: usize,
    layer_norm_eps: f32,
    vision_mlp_ws: &mut Tensor,
    first_normalized: Option<&Tensor>,
    first_residual: Option<&Tensor>,
    tail_proj: Option<&Tensor>,
    tail_residual: Option<&Tensor>,
    tail_bias: Option<&Tensor>,
    norm_gamma: &Tensor,
    norm_beta: &Tensor,
) -> Result<(Tensor, Tensor, Tensor)> {
    let scales = weights
        .qkv
        .channel_scales
        .as_ref()
        .filter(|s| s.dtype() == DType::I64 && s.shape().dims() == [3456])
        .ok_or_else(|| Error::Other("vision folded QKV scales missing".into()))?;
    let qkv_bias = weights
        .qkv
        .bias
        .as_ref()
        .filter(|b| b.dtype() == DType::F32 && b.shape().dims() == [3456])
        .ok_or_else(|| Error::Other("vision folded QKV bias missing".into()))?;
    let mut qkv = allocate_qkv_bf16(ctx, 768, heads, head_dim)?;
    let hidden_in = if let (Some(normalized), Some(residual)) = (first_normalized, first_residual) {
        let mut codes = ctx.allocate_output(Shape::new(vec![768, 1152]), DType::F8E4M3)?;
        crate::ascend_pi05::backend::ops::cast(ctx, normalized, DType::F8E4M3, &mut codes)?;
        crate::ascend_pi05::backend::ops::vision_qkv_fused(
            ctx,
            &codes,
            &weights.qkv.weight,
            scales,
            qkv_bias,
            &mut qkv.q,
            &mut qkv.k,
            &mut qkv.v,
        )?;
        residual.clone()
    } else {
        let proj = tail_proj.ok_or_else(|| Error::Other("vision folded QKV proj missing".into()))?;
        let residual = tail_residual.ok_or_else(|| Error::Other("vision folded QKV residual missing".into()))?;
        let proj_bias = tail_bias.ok_or_else(|| Error::Other("vision folded QKV proj bias missing".into()))?;
        let mut hidden_in = ctx.allocate_output(Shape::new(vec![768, 1152]), DType::BF16)?;
        let mut codes = ctx.allocate_output(Shape::new(vec![768, 1152]), DType::F8E4M3)?;
        crate::ascend_pi05::backend::ops::vision_qkv_fused_norm(
            ctx,
            proj,
            residual,
            proj_bias,
            norm_gamma,
            norm_beta,
            &weights.qkv.weight,
            scales,
            qkv_bias,
            &hidden_in,
            &codes,
            &mut qkv.q,
            &mut qkv.k,
            &mut qkv.v,
            layer_norm_eps,
        )?;
        hidden_in
    };
    let attention = mha_bf16(ctx, policies, &qkv.q, &qkv.k, &qkv.v, patches_per_view)?
        .reshape(vec![768, heads * head_dim])?;
    let projection = gemm_bf16(ctx, policies, &attention, &weights.output)?;
    let fc1_scales = weights
        .fc1
        .channel_scales
        .as_ref()
        .filter(|s| s.dtype() == DType::I64 && s.shape().dims() == [4304])
        .ok_or_else(|| Error::Other("vision folded FC1 scales missing".into()))?;
    let fc1_bias = weights
        .fc1
        .bias
        .as_ref()
        .filter(|b| b.dtype() == DType::BF16 && b.shape().dims() == [4304])
        .ok_or_else(|| Error::Other("vision folded FC1 bias missing".into()))?;
    let out_bias = weights
        .output
        .bias
        .as_ref()
        .filter(|b| b.dtype() == DType::BF16 && b.shape().dims() == [1152])
        .ok_or_else(|| Error::Other("vision folded o_proj bias missing".into()))?;
    let mut fused_hidden = ctx.allocate_output(Shape::new(vec![768, 1152]), DType::BF16)?;
    let mut fc1_input = ctx.allocate_output(Shape::new(vec![768, 1152]), DType::F8E4M3)?;
    let mut fc1_codes = ctx.allocate_output(Shape::new(vec![768, 4304]), DType::F8E4M3)?;
    crate::ascend_pi05::backend::ops::vision_fc1_gelu_norm_f8(
        ctx,
        &fc1_input,
        &weights.fc1.weight,
        fc1_scales,
        vision_mlp_ws,
        fc1_bias,
        &mut fc1_codes,
        &projection,
        &hidden_in,
        out_bias,
        &weights.norm2.weight,
        &weights.norm2.bias,
        &mut fused_hidden,
        layer_norm_eps,
    )?;
    let fc2_out = super::fp8_static::project_with_prequant(
        ctx, policies, &fc1_codes, &weights.fc2, false, None,
    )?;
    Ok((hidden_in, fused_hidden, fc2_out))
}

/// The fused vision stack consumes these buffers on one stream before the
/// next layer writes them. They are private to this traversal and its graph arena.
#[cfg(feature = "ascend-910b-fusions")]
struct VisionQkvScratch {
    packed: Option<Tensor>,
    split: QkvTensors,
}

#[cfg(feature = "ascend-910b-fusions")]
#[derive(Default)]
struct VisionAttentionScratch {
    qkv: Option<VisionQkvScratch>,
    #[cfg(feature = "ascend-910b-fusions")]
    stats: Option<FlashAttentionStats>,
}

/// Vision block with the FC2 bias, FFN residual and *next* normalization
/// folded into one AddLayerNorm.
///
/// Baseline emits `Add(fc2_bias) -> Add(residual) -> LayerNorm(next)`; the
/// fused form removes the two intermediate BF16 round points inside that
/// chain. `next_norm` is the following block's `norm1`, or the final vision
/// post-norm for the last block.
#[cfg(feature = "ascend-910b-fusions")]
#[allow(clippy::too_many_arguments)]
fn vision_layer_ffn_fused_bf16(
    ctx: &Context,
    policies: &L3Policies,
    weights: &Bf16DeviceVisionBlock,
    normalized: &Tensor,
    residual: &Tensor,
    patches_per_view: usize,
    heads: usize,
    head_dim: usize,
    layer_norm_eps: f32,
    next_norm: &crate::ascend_pi05::Bf16DeviceLayerNorm,
    scratch: &mut VisionAttentionScratch,
) -> Result<ResidualNormTensors> {
    let rows = normalized.shape().dims()[0];
    let width = heads * head_dim;
    let linear = &weights.qkv;
    let owned;
    let qkv = if crate::ascend_pi05::backend::ops::prefer_qkv_bias_fusion(rows)
        && normalized.shape().dims() == [rows, width]
        && linear.weight.shape().dims() == [width, 3 * width]
        && linear.weight.dtype() == DType::BF16
        && linear.channel_scales.is_none()
    {
        let shared = match &mut scratch.qkv {
            Some(shared) => shared,
            None => scratch.qkv.insert(VisionQkvScratch {
                packed: None,
                split: allocate_qkv_bf16(ctx, rows, heads, head_dim)?,
            }),
        };
        let version = WeightVersion::new(1);
        let projected = if let Some(bias) = linear.bias.as_ref().filter(|_| {
            weights.fc2.channel_scales.is_some()
        }) {
            crate::ascend_pi05::backend::ops::try_vision_qkv_cube(
                ctx, normalized, &linear.weight, bias, version, &policies.gemm,
                [&mut shared.split.q, &mut shared.split.k, &mut shared.split.v],
            )?
        } else {
            false
        };
        if !projected {
            let packed = match &mut shared.packed {
                Some(packed) => packed,
                None => shared.packed.insert(
                    ctx.allocate_output(Shape::new(vec![rows, 3 * width]), DType::BF16)?,
                ),
            };
            let mut args = GemmArgs::new(normalized, &linear.weight, packed)
                .with_immutable_weight(version);
            args.policy = policies.gemm.clone();
            l3_gemm(ctx, args)?;
            split_qkv_bias_bf16_into(
                ctx, packed, linear.bias.as_ref(), heads, head_dim, &mut shared.split,
            )?;
        }
        &shared.split
    } else {
        owned = vision_qkv_bf16(ctx, policies, normalized, linear, heads, head_dim)?;
        &owned
    };
    // Allocate once per traversal. During graph capture the execution session
    // owns the buffers, and replay runs each layer on the capture stream.
    let attention = mha_bf16(
        ctx,
        policies,
        &qkv.q,
        &qkv.k,
        &qkv.v,
        patches_per_view,
        Some(&mut scratch.stats),
    )?
    .reshape(vec![residual.shape().dims()[0], heads * head_dim])?;
    let projection = gemm_bf16(ctx, policies, &attention, &weights.output)?;
    let fused = bias_residual_layer_bf16(
        ctx,
        &projection,
        weights.output.bias.as_ref(),
        residual,
        &weights.norm2.weight,
        &weights.norm2.bias,
        layer_norm_eps,
    )?;
    let projection = vision_ffn_projection(ctx, policies, &fused.normalized, weights)?;
    bias_residual_layer_bf16(
        ctx,
        &projection,
        weights.fc2.bias.as_ref(),
        &fused.hidden,
        &next_norm.weight,
        &next_norm.bias,
        layer_norm_eps,
    )
}

#[cfg(feature = "ascend-910b-fusions")]
fn vision_ffn_projection(
    ctx: &Context,
    policies: &L3Policies,
    normalized: &Tensor,
    weights: &Bf16DeviceVisionBlock,
) -> Result<Tensor> {
    use crate::ascend_pi05::backend::ops::{
        prefer_vision_fc1_addmm, try_gemm_bias_nz, try_vision_ffn_padded, try_vision_gelu_dynamic_quant,
    };

    let fc1 = &weights.fc1;
    let bias = fc1.bias.as_ref().filter(|_| prefer_vision_fc1_addmm(normalized, &fc1.weight));
    if let (Some(bias), Some(channels)) = (bias, weights.fc2.channel_scales.as_ref()) {
        let version = WeightVersion::new(1);
        if let Some(projected) = try_vision_ffn_padded(
            ctx, normalized, &fc1.weight, bias, &weights.fc2.weight, channels, version,
        )? {
            return Ok(projected);
        }
        let mut biased = ctx.allocate_output(
            Shape::new(vec![normalized.shape().dims()[0], fc1.weight.shape().dims()[1]]),
            DType::BF16,
        )?;
        let mut gemm = GemmArgs::new(normalized, &fc1.weight, &mut biased)
            .with_immutable_weight(version);
        gemm.policy = policies.gemm.clone();
        if try_gemm_bias_nz(ctx, GemmBiasArgs { gemm, bias })? {
            if let Some((codes, scales)) = try_vision_gelu_dynamic_quant(ctx, &biased)? {
                return super::int8_dynamic::project_codes(
                    ctx, policies, &codes, &scales, &weights.fc2, false,
                );
            }
            let activation = bias_activation_bf16(ctx, &biased, None, PointwiseActivation::Gelu)?;
            return gemm_bf16(ctx, policies, &activation, &weights.fc2);
        }
    }
    let projection = gemm_bf16(ctx, policies, normalized, fc1)?;
    let activation =
        bias_activation_bf16(ctx, &projection, fc1.bias.as_ref(), PointwiseActivation::Gelu)?;
    gemm_bf16(ctx, policies, &activation, &weights.fc2)
}

trait QkvViews {
    fn key_2d(&self, tokens: usize, head_dim: usize) -> Result<Tensor>;
    fn value_2d(&self, tokens: usize, head_dim: usize) -> Result<Tensor>;
}

impl QkvViews for QkvTensors {
    fn key_2d(&self, tokens: usize, head_dim: usize) -> Result<Tensor> {
        self.k.reshape(vec![tokens, head_dim])
    }

    fn value_2d(&self, tokens: usize, head_dim: usize) -> Result<Tensor> {
        self.v.reshape(vec![tokens, head_dim])
    }
}

// ── Backbone: owns weights and runs the full model schedule ───────────

pub(in crate::ascend_pi05::model) mod backbone {
    use super::*;
    use crate::ascend_pi05::backend::{Context, DeviceBuffer};
    use crate::ascend_pi05::weights::*;
    use crate::ascend_pi05::Pi05Config;
    use apxinf_core::{DType, Error, Result, Tensor};
    use std::sync::Arc;

    #[cfg(feature = "ascend-910b-fusions")]
    fn prefer_vision_ffn_fusion(patches: &Tensor, layers: &[Bf16DeviceVisionBlock]) -> bool {
        let Some(first) = layers.first() else {
            return false;
        };
        let rows = patches.shape().dims().first().copied().unwrap_or(0);
        let width = first.norm1.weight.numel();
        crate::ascend_pi05::backend::ops::prefer_vision_ffn_fusion(
            rows,
            width,
            first.fc2.channel_scales.is_some(),
        )
    }

    pub struct Bf16PrefixKvCache {
        pub keys: Vec<Tensor>,
        pub values: Vec<Tensor>,
        #[cfg(feature = "ascend-910b-fusions")]
        packed_values: Option<Vec<Tensor>>,
        #[cfg(feature = "ascend-910b-fusions")]
        store_dense_value: bool,
        pub tokens: usize,
        /// RoPE position offset for the action expert.
        /// Defaults to `tokens` (total prefix rows) in original mode.
        /// When `valid_prefix_tokens` is provided via `VlaMetadata`, this is
        /// set to that value to align with LeRobot's masked-token semantics.
        pub position_offset: usize,
    }

    #[derive(Clone)]
    pub struct Bf16StepModulation {
        attention: Vec<Tensor>,
        mlp: Vec<Tensor>,
        final_norm: Tensor,
    }

    pub struct Bf16Blocks {
        static_modulation: Option<Vec<Bf16StepModulation>>,
        pub(in crate::ascend_pi05::model) backend: Arc<Context>,
        pub(in crate::ascend_pi05::model) config: Arc<Pi05Config>,
        pub(in crate::ascend_pi05::model) weights: Arc<Bf16Weights>,
        pub(in crate::ascend_pi05::model) policies: L3Policies,
    }

    impl Bf16Blocks {
        pub(in crate::ascend_pi05) fn new(
            backend: Arc<Context>,
            config: Arc<Pi05Config>,
            weights: Arc<Bf16Weights>,
            policies: L3Policies,
        ) -> Result<Self> {
            config.validate()?;
            if weights.vision_layers.len() != config.vision_depth
                || weights.language_layers.len() != config.language.depth
                || weights.action_layers.len() != config.action_expert.depth
            {
                return Err(Error::Other(
                    "π0.5 BF16 device weight depth mismatch".into(),
                ));
            }
            let mut blocks = Self {
                static_modulation: None,
                backend,
                config,
                weights,
                policies,
            };
            if cfg!(feature = "ascend-910b-fusions") {
                let embeddings = crate::ascend_pi05::weights::upload_time_embeddings_bf16(
                    &blocks.config,
                    &blocks.backend,
                )?;
                blocks.static_modulation = Some(blocks.prepare_all_modulation(&embeddings)?);
                crate::ascend_pi05::backend::synchronize(&blocks.backend)?;
            }
            Ok(blocks)
        }

        pub(in crate::ascend_pi05::model) fn calibration_weights(&self) -> &Bf16Weights {
            &self.weights
        }

        fn ctx(&self) -> &Context {
            &self.backend
        }

        pub fn encode_vision_with_dump(&self, patches: &Tensor) -> Result<(Tensor, Vec<Tensor>)> {
            if patches.dtype() != DType::BF16 {
                return Err(Error::DTypeMismatch {
                    expected: DType::BF16,
                    got: patches.dtype(),
                });
            }
            #[cfg(feature = "ascend-910b-fusions")]
            if prefer_vision_ffn_fusion(patches, &self.weights.vision_layers) {
                let mut layer_outputs = Vec::with_capacity(self.config.vision_depth + 1);
                let output = self.encode_vision_ffn_fused(patches, Some(&mut layer_outputs))?;
                return Ok((output, layer_outputs));
            }
            let mut hidden = vision_patch_embed_bf16_with_policies(
                self.ctx(),
                &self.policies,
                &self.weights.patch_embedding,
                &self.weights.position_embedding,
                patches,
                self.config.patches_per_view(),
            )?;
            let mut layer_outputs = Vec::with_capacity(self.config.vision_depth + 1);
            layer_outputs.push(hidden.clone());
            #[cfg(feature = "ascend-950-fp8")]
            let hidden = {
                let mut prepared: Option<Tensor> = None;
                let mut vision_mlp_ws =
                    self.ctx().allocate_output(Shape::new(vec![28 * 2 * 256 * 256]), DType::BF16)?;
                for (index, layer) in self.weights.vision_layers.iter().enumerate() {
                    let normalized = match prepared.take() {
                        Some(normalized) => normalized,
                        None => layer_bf16(
                            self.ctx(),
                            &hidden,
                            &layer.norm1.weight,
                            &layer.norm1.bias,
                            self.config.layer_norm_eps,
                        )?,
                    };
                    let next_norm = self
                        .weights
                        .vision_layers
                        .get(index + 1)
                        .map(|next| &next.norm1)
                        .unwrap_or(&self.weights.vision_post_norm);
                    let fused = vision_layer_bf16_with_next_norm(
                        self.ctx(),
                        &self.policies,
                        layer,
                        &normalized,
                        &hidden,
                        self.config.patches_per_view(),
                        self.config.vision_heads,
                        self.config.vision_head_dim,
                        self.config.layer_norm_eps,
                        next_norm,
                        &mut vision_mlp_ws,
                    )?;
                    hidden = fused.hidden;
                    prepared = Some(fused.normalized);
                    layer_outputs.push(hidden.clone());
                }
                prepared.expect("vision depth is non-zero")
            };
            #[cfg(not(feature = "ascend-950-fp8"))]
            {
                for layer in &self.weights.vision_layers {
                    hidden = vision_layer_bf16_with_policies(
                        self.ctx(),
                        &self.policies,
                        layer,
                        &hidden,
                        self.config.patches_per_view(),
                        self.config.vision_heads,
                        self.config.vision_head_dim,
                        self.config.layer_norm_eps,
                    )?;
                    layer_outputs.push(hidden.clone());
                }
                hidden = layer_bf16(
                    self.ctx(),
                    &hidden,
                    &self.weights.vision_post_norm.weight,
                    &self.weights.vision_post_norm.bias,
                    self.config.layer_norm_eps,
                )?;
            };
            let output = gemm_bias_optional_bf16(
                self.ctx(),
                &self.policies,
                &hidden,
                &self.weights.multimodal_projector,
            )?;
            Ok((output, layer_outputs))
        }

        fn prefix_cache_rows(&self, prefix_tokens: usize) -> usize {
            let live_rows = prefix_tokens + self.config.action_horizon;
            #[cfg(feature = "ascend-910b-fusions")]
            {
                let expert = &self.config.action_expert;
                if self.config.language.head_dim == expert.head_dim {
                    return crate::ascend_pi05::backend::ops::padded_small_mqa_rows(
                        &[self.config.action_horizon, expert.num_heads, expert.head_dim],
                        live_rows,
                        self.config.language.num_kv_heads,
                    )
                    .unwrap_or(live_rows);
                }
            }
            live_rows
        }

        #[cfg(feature = "ascend-910b-fusions")]
        fn prefer_direct_prefix_cache(&self, prefix_tokens: usize, cache_rows: usize) -> bool {
            let padded_cache = cache_rows > prefix_tokens + self.config.action_horizon;
            let quantized_mlp = self
                .weights
                .language_layers
                .first()
                .is_some_and(|layer| layer.gate_up.channel_scales.is_some());
            crate::ascend_pi05::backend::ops::prefer_language_kv_direct(padded_cache, quantized_mlp)
        }

        fn finish_prefix_cache(
            &self,
            keys: Vec<Tensor>,
            values: Vec<Tensor>,
            tokens: usize,
            position_offset: Option<usize>,
            _packed_values: Option<Vec<Tensor>>,
        ) -> Result<Bf16PrefixKvCache> {
            let cache = Bf16PrefixKvCache {
                keys,
                values,
                #[cfg(feature = "ascend-910b-fusions")]
                packed_values: _packed_values,
                #[cfg(feature = "ascend-910b-fusions")]
                store_dense_value: true,
                tokens,
                position_offset: position_offset.unwrap_or(tokens),
            };
            #[cfg(feature = "ascend-910b-fusions")]
            let cache = {
                let mut cache = cache;
                if self.prefix_cache_rows(tokens) > tokens + self.config.action_horizon {
                    for (key, value) in cache.keys.iter_mut().zip(&mut cache.values) {
                        crate::ascend_pi05::backend::ops::init_padded_small_mqa_cache(
                            self.ctx(), key, value,
                        )?;
                    }
                    let expert = &self.config.action_expert;
                    if cache.packed_values.is_none()
                        && tokens == 951
                        && expert.num_kv_heads == 1
                        && self.weights.action_layers.iter().all(|layer| layer.qkv.bias.is_none())
                    {
                        cache.packed_values = cache
                            .values
                            .iter()
                            .map(|value| {
                                crate::ascend_pi05::backend::ops::try_pack_padded_small_mqa_value(
                                    self.ctx(), value,
                                )
                            })
                            .collect::<Result<Option<Vec<_>>>>()?;
                    }
                }
                cache
            };
            Ok(cache)
        }

        /// Prefix layer whose K/V are written directly into the persistent
        /// cache, skipping the reserve-and-copy step.
        #[cfg(any(feature = "ascend-910b-fusions", feature = "ascend-950-fp8"))]
        fn prefix_layer_into_cache(
            &self,
            layer: &Bf16DeviceLanguageLayer,
            input: &Tensor,
            attention_normalized: Option<&Tensor>,
            next_layer: Option<&Bf16DeviceLanguageLayer>,
            cache_rows: usize,
            packed_value: Option<&mut Tensor>,
            mlp_scratch: &mut LanguageMlpScratch,
        ) -> Result<(Bf16LanguageLayerOutput, Option<Tensor>)> {
            let kv_cols = self.config.language.num_kv_heads * self.config.language.head_dim;
            let key = self.ctx().allocate_output(
                Shape::new(vec![cache_rows, kv_cols]),
                DType::BF16,
            )?;
            let value = self.ctx().allocate_output(
                Shape::new(vec![cache_rows, kv_cols]),
                DType::BF16,
            )?;
            let (hidden, next_normalized) = language_layer_bf16_into_cache(
                self.ctx(),
                &self.policies,
                self.config.language,
                layer,
                input,
                attention_normalized,
                next_layer,
                0,
                self.config.rms_norm_eps,
                self.config.rope_theta,
                &key,
                &value,
                0,
                packed_value,
                mlp_scratch,
            )?;
            Ok((Bf16LanguageLayerOutput { hidden, key, value }, next_normalized))
        }

        pub fn prefix_forward_with_dump(
            &self,
            prefix: &Tensor,
            position_offset: Option<usize>,
        ) -> Result<(Bf16PrefixKvCache, Vec<Tensor>)> {
            let mut layer_outputs = Vec::with_capacity(self.config.language.depth);
            let cache = self.prefix_forward_impl(prefix, position_offset, Some(&mut layer_outputs))?;
            Ok((cache, layer_outputs))
        }

        pub fn denoise_step_with_modulation_and_dump(
            &self,
            state: &Tensor,
            modulation: &Bf16StepModulation,
            prefix: &Bf16PrefixKvCache,
            dt: f32,
            history: &mut DenoiseHistory,
        ) -> Result<(Tensor, Vec<Tensor>, Option<Bf16ActionLayerInternals>)> {
            if prefix.keys.len() != self.config.action_expert.depth
                || prefix.values.len() != self.config.action_expert.depth
                || modulation.attention.len() != self.config.action_expert.depth
                || modulation.mlp.len() != self.config.action_expert.depth
            {
                return Err(Error::Other(
                    "PI0.5 BF16 prefix/modulation depth mismatch".into(),
                ));
            }
            let hidden = gemm_bf16(self.ctx(), &self.policies, state, &self.weights.action_in)?;
            let mut hidden = bias_activation_bf16(
                self.ctx(),
                &hidden,
                self.weights.action_in.bias.as_ref(),
                PointwiseActivation::None,
            )?;
            let mut layer_outputs = Vec::with_capacity(self.config.action_expert.depth + 1);
            layer_outputs.push(hidden.clone());
            let mut attention_normalized = None;
            let mut first_block_internals: Option<Bf16ActionLayerInternals> = None;
            let mut pending_dump_unused: Option<PendingDownAdarms> = None;
            for index in 0..self.config.action_expert.depth {
                let layer = &self.weights.action_layers[index];
                let next_norm_modulation = if index + 1 < self.config.action_expert.depth {
                    &modulation.attention[index + 1]
                } else {
                    &modulation.final_norm
                };
                if index == 0 {
                    // First transformer block: capture internals for alignment.
                    let (output, internals) = action_layer_bf16_with_policies_dump(
                        self.ctx(),
                        &self.policies,
                        self.config.action_expert,
                        layer,
                        &hidden,
                        attention_normalized.as_ref(),
                        &modulation.attention[index],
                        &modulation.mlp[index],
                        next_norm_modulation,
                        &prefix.keys[index],
                        &prefix.values[index],
                        prefix.position_offset,
                        prefix.tokens,
                        prefix.tokens + self.config.action_horizon,
                        self.config.rms_norm_eps,
                        self.config.rope_theta,
                    )?;
                    hidden = output.hidden;
                    layer_outputs.push(hidden.clone());
                    attention_normalized = Some(output.next_normalized);
                    first_block_internals = Some(internals);
                } else {
                    let output = action_layer_bf16_with_policies(
                        self.ctx(),
                        &self.policies,
                        self.config.action_expert,
                        layer,
                        &hidden,
                        attention_normalized.as_ref(),
                        None,
                        true,
                        &modulation.attention[index],
                        &modulation.mlp[index],
                        next_norm_modulation,
                        &prefix.keys[index],
                        &prefix.values[index],
                        prefix.position_offset,
                        prefix.tokens,
                        prefix.tokens + self.config.action_horizon,
                        true,
                        None,
                        None,
                        true,
                        self.config.rms_norm_eps,
                        self.config.rope_theta,
                        None,
                        &mut pending_dump_unused,
                    )?;
                    hidden = output.hidden;
                    layer_outputs.push(hidden.clone());
                    attention_normalized = Some(output.next_normalized);
                }
            }
            let hidden = attention_normalized.ok_or_else(|| {
                Error::Other("PI0.5 action expert must contain at least one layer".into())
            })?;
            let velocity = gemm_bf16(
                self.ctx(),
                &self.policies,
                &hidden,
                &self.weights.action_out,
            )?;
            let velocity = bias_activation_bf16(
                self.ctx(),
                &velocity,
                self.weights.action_out.bias.as_ref(),
                PointwiseActivation::None,
            )?;
            let (velocity, dt) =
                history.update(self.ctx(), self.config.denoise_solver, velocity, dt)?;
            let next_state = euler_update_bf16(self.ctx(), state, &velocity, None, dt)?;
            Ok((next_state, layer_outputs, first_block_internals))
        }

        /// Vision stack with FC2-bias + FFN-residual + next-normalization
        /// folded per block. `record` receives the patch-embed hidden and each
        /// block's post-residual hidden, matching the dump layout.
        #[cfg(feature = "ascend-910b-fusions")]
        fn encode_vision_ffn_fused(
            &self,
            patches: &Tensor,
            mut record: Option<&mut Vec<Tensor>>,
        ) -> Result<Tensor> {
            let mut hidden = vision_patch_embed_bf16_with_policies(
                self.ctx(),
                &self.policies,
                &self.weights.patch_embedding,
                &self.weights.position_embedding,
                patches,
                self.config.patches_per_view(),
            )?;
            if let Some(outputs) = record.as_deref_mut() {
                outputs.push(hidden.clone());
            }
            let layers = &self.weights.vision_layers;
            let first = layers
                .first()
                .ok_or_else(|| Error::Other("PI0.5 vision stack is empty".into()))?;
            let mut normalized = layer_bf16(
                self.ctx(),
                &hidden,
                &first.norm1.weight,
                &first.norm1.bias,
                self.config.layer_norm_eps,
            )?;
            let mut attention_scratch = VisionAttentionScratch::default();
            for (index, layer) in layers.iter().enumerate() {
                let next_norm = match layers.get(index + 1) {
                    Some(next) => &next.norm1,
                    None => &self.weights.vision_post_norm,
                };
                let fused = vision_layer_ffn_fused_bf16(
                    self.ctx(),
                    &self.policies,
                    layer,
                    &normalized,
                    &hidden,
                    self.config.patches_per_view(),
                    self.config.vision_heads,
                    self.config.vision_head_dim,
                    self.config.layer_norm_eps,
                    next_norm,
                    &mut attention_scratch,
                )?;
                hidden = fused.hidden;
                normalized = fused.normalized;
                if let Some(outputs) = record.as_deref_mut() {
                    outputs.push(hidden.clone());
                }
            }
            gemm_bias_optional_bf16(
                self.ctx(),
                &self.policies,
                &normalized,
                &self.weights.multimodal_projector,
            )
        }

        pub fn encode_vision(&self, patches: &Tensor) -> Result<Tensor> {
            if patches.dtype() != DType::BF16 {
                return Err(Error::DTypeMismatch {
                    expected: DType::BF16,
                    got: patches.dtype(),
                });
            }
            #[cfg(feature = "ascend-910b-fusions")]
            if prefer_vision_ffn_fusion(patches, &self.weights.vision_layers) {
                return self.encode_vision_ffn_fused(patches, None);
            }
            let mut hidden = vision_patch_embed_bf16_with_policies(
                self.ctx(),
                &self.policies,
                &self.weights.patch_embedding,
                &self.weights.position_embedding,
                patches,
                self.config.patches_per_view(),
            )?;
            #[cfg(feature = "ascend-950-fp8")]
            let hidden = {
                let layers = &self.weights.vision_layers;
                let folded_ready = !layers.is_empty()
                    && hidden.dtype() == DType::BF16
                    && hidden.shape().dims() == [768, 1152]
                    && self.config.vision_heads * self.config.vision_head_dim == 1152
                    && self.weights.vision_post_norm.weight.dtype() == DType::BF16
                    && self.weights.vision_post_norm.weight.shape().dims() == [1152]
                    && self.weights.vision_post_norm.bias.dtype() == DType::BF16
                    && self.weights.vision_post_norm.bias.shape().dims() == [1152]
                    && layers.iter().all(|layer| {
                        layer.qkv.weight.dtype() == DType::F8E4M3
                            && layer.qkv.weight.shape().dims() == [3456, 1152]
                            && layer.qkv.channel_scales.as_ref().is_some_and(|s| {
                                s.dtype() == DType::I64 && s.shape().dims() == [3456]
                            })
                            && layer.qkv.bias.as_ref().is_some_and(|b| {
                                b.dtype() == DType::F32 && b.shape().dims() == [3456]
                            })
                            && layer.output.weight.dtype() == DType::BF16
                            && layer.output.bias.as_ref().is_some_and(|b| {
                                b.dtype() == DType::BF16 && b.shape().dims() == [1152]
                            })
                            && layer.norm1.weight.dtype() == DType::BF16
                            && layer.norm1.weight.shape().dims() == [1152]
                            && layer.norm1.bias.dtype() == DType::BF16
                            && layer.norm1.bias.shape().dims() == [1152]
                            && layer.norm2.weight.dtype() == DType::BF16
                            && layer.norm2.weight.shape().dims() == [1152]
                            && layer.norm2.bias.dtype() == DType::BF16
                            && layer.norm2.bias.shape().dims() == [1152]
                            && layer.fc1.weight.dtype() == DType::F8E4M3
                            && layer.fc1.weight.shape().dims() == [4304, 1152]
                            && layer.fc1.channel_scales.as_ref().is_some_and(|s| {
                                s.dtype() == DType::I64 && s.shape().dims() == [4304]
                            })
                            && layer.fc1.bias.as_ref().is_some_and(|b| {
                                b.dtype() == DType::BF16 && b.shape().dims() == [4304]
                            })
                            && layer.fc2.weight.dtype() == DType::F8E4M3
                            && layer.fc2.channel_scales.is_some()
                    });
                let mut vision_mlp_ws =
                    self.ctx().allocate_output(Shape::new(vec![28 * 2 * 256 * 256]), DType::BF16)?;
                if folded_ready {
                    let first = &layers[0];
                    let first_normalized = layer_bf16(
                        self.ctx(),
                        &hidden,
                        &first.norm1.weight,
                        &first.norm1.bias,
                        self.config.layer_norm_eps,
                    )?;
                    let (_, mut prev_fused_hidden, mut prev_fc2) = vision_layer_950_folded(
                        self.ctx(),
                        &self.policies,
                        first,
                        self.config.patches_per_view(),
                        self.config.vision_heads,
                        self.config.vision_head_dim,
                        self.config.layer_norm_eps,
                        &mut vision_mlp_ws,
                        Some(&first_normalized),
                        Some(&hidden),
                        None,
                        None,
                        None,
                        &first.norm1.weight,
                        &first.norm1.bias,
                    )?;
                    let mut final_normalized = None;
                    if layers.len() == 1 {
                        let tail = bias_residual_layer_bf16(
                            self.ctx(),
                            &prev_fc2,
                            first.fc2.bias.as_ref(),
                            &prev_fused_hidden,
                            &self.weights.vision_post_norm.weight,
                            &self.weights.vision_post_norm.bias,
                            self.config.layer_norm_eps,
                        )?;
                        final_normalized = Some(tail.normalized);
                    }
                    for index in 1..layers.len() {
                        let layer = &layers[index];
                        let prev_layer = &layers[index - 1];
                        let prev_bias = prev_layer.fc2.bias.as_ref().ok_or_else(|| {
                            Error::Other("vision folded prev FC2 bias missing".into())
                        })?;
                        let (_, fused_hidden, fc2_out) = vision_layer_950_folded(
                            self.ctx(),
                            &self.policies,
                            layer,
                            self.config.patches_per_view(),
                            self.config.vision_heads,
                            self.config.vision_head_dim,
                            self.config.layer_norm_eps,
                            &mut vision_mlp_ws,
                            None,
                            None,
                            Some(&prev_fc2),
                            Some(&prev_fused_hidden),
                            Some(prev_bias),
                            &layer.norm1.weight,
                            &layer.norm1.bias,
                        )?;
                        if index + 1 == layers.len() {
                            let tail = bias_residual_layer_bf16(
                                self.ctx(),
                                &fc2_out,
                                layer.fc2.bias.as_ref(),
                                &fused_hidden,
                                &self.weights.vision_post_norm.weight,
                                &self.weights.vision_post_norm.bias,
                                self.config.layer_norm_eps,
                            )?;
                            final_normalized = Some(tail.normalized);
                        }
                        prev_fused_hidden = fused_hidden;
                        prev_fc2 = fc2_out;
                    }
                    final_normalized.expect("vision depth is non-zero")
                } else {
                    let mut prepared: Option<Tensor> = None;
                    let mut loop_hidden = hidden.clone();
                    for (index, layer) in layers.iter().enumerate() {
                        let normalized = match prepared.take() {
                            Some(normalized) => normalized,
                            None => layer_bf16(
                                self.ctx(),
                                &loop_hidden,
                                &layer.norm1.weight,
                                &layer.norm1.bias,
                                self.config.layer_norm_eps,
                            )?,
                        };
                        let next_norm = layers
                            .get(index + 1)
                            .map(|next| &next.norm1)
                            .unwrap_or(&self.weights.vision_post_norm);
                        let fused = vision_layer_bf16_with_next_norm(
                            self.ctx(),
                            &self.policies,
                            layer,
                            &normalized,
                            &loop_hidden,
                            self.config.patches_per_view(),
                            self.config.vision_heads,
                            self.config.vision_head_dim,
                            self.config.layer_norm_eps,
                            next_norm,
                            &mut vision_mlp_ws,
                        )?;
                        loop_hidden = fused.hidden;
                        prepared = Some(fused.normalized);
                    }
                    prepared.expect("vision depth is non-zero")
                }
            };
            #[cfg(not(feature = "ascend-950-fp8"))]
            {
                for layer in &self.weights.vision_layers {
                    hidden = vision_layer_bf16_with_policies(
                        self.ctx(),
                        &self.policies,
                        layer,
                        &hidden,
                        self.config.patches_per_view(),
                        self.config.vision_heads,
                        self.config.vision_head_dim,
                        self.config.layer_norm_eps,
                    )?;
                }
                hidden = layer_bf16(
                    self.ctx(),
                    &hidden,
                    &self.weights.vision_post_norm.weight,
                    &self.weights.vision_post_norm.bias,
                    self.config.layer_norm_eps,
                )?;
            };
            gemm_bias_optional_bf16(
                self.ctx(),
                &self.policies,
                &hidden,
                &self.weights.multimodal_projector,
            )
        }

        pub fn embed_prefix(
            &self,
            vision_tokens: &Tensor,
            token_ids: &DeviceBuffer,
            token_count: usize,
        ) -> Result<Tensor> {
            if token_count == 0 || token_count > self.config.max_token_len {
                return Err(Error::Other(format!(
                    "π0.5 token count must be in 1..={}, got {token_count}",
                    self.config.max_token_len
                )));
            }
            let width = self.weights.token_embedding.shape().dims()[1];
            let mut language = self
                .ctx()
                .allocate_output(Shape::new(vec![token_count, width]), DType::BF16)?;
            let mut args = GatherArgs::new(
                GatherSemantic::EmbeddingLookup,
                &self.weights.token_embedding,
                &mut language,
            );
            args.ids = Some(token_ids);
            args.vocab_size = self.weights.token_embedding.shape().dims()[0];
            l3_gather(self.ctx(), args)?;
            l3_concat_rows(self.ctx(), vision_tokens, &language)
        }

        pub fn prefix_forward(
            &self,
            prefix: &Tensor,
            position_offset: Option<usize>,
        ) -> Result<Bf16PrefixKvCache> {
            self.prefix_forward_impl(prefix, position_offset, None)
        }

        fn prefix_forward_impl(
            &self,
            prefix: &Tensor,
            position_offset: Option<usize>,
            mut layer_outputs: Option<&mut Vec<Tensor>>,
        ) -> Result<Bf16PrefixKvCache> {
            let mut hidden = prefix.clone();
            let mut keys = Vec::with_capacity(self.config.language.depth);
            let mut values = Vec::with_capacity(self.config.language.depth);
            let total = prefix.shape().dims()[0];
            let cache_rows = self.prefix_cache_rows(total);
            #[cfg(feature = "ascend-910b-fusions")]
            let direct_cache = self.prefer_direct_prefix_cache(total, cache_rows);
            // On 950 the direct-write path is always taken: it removes the two
            // reserve_prefix D2D copies per language layer and is bit-identical.
            #[cfg(feature = "ascend-950-fp8")]
            let direct_cache = true;
            #[cfg(feature = "ascend-910b-fusions")]
            let mut packed_values = if direct_cache
                && cache_rows == 1024
                && total == 951
                && self.config.language.num_heads == 8
                && self.config.language.num_kv_heads == 1
                && self.config.language.head_dim == 256
                && self.config.action_expert.num_kv_heads == 1
                && self.weights.action_layers.iter().all(|layer| layer.qkv.bias.is_none())
                && self.weights.language_layers.iter().all(|layer| layer.qkv.bias.is_none())
            {
                (0..self.weights.language_layers.len())
                    .map(|_| crate::ascend_pi05::backend::ops::try_allocate_rope_packed_prefix_value(self.ctx()))
                    .collect::<Result<Option<Vec<_>>>>()?
            } else {
                None
            };
            #[cfg(not(feature = "ascend-910b-fusions"))]
            let mut packed_values: Option<Vec<Tensor>> = None;
            #[cfg(any(feature = "ascend-910b-fusions", feature = "ascend-950-fp8"))]
            let mut attention_normalized = None;
            // GeGLU and the down projection consume their inputs on this stream
            // before the next layer reuses the buffers.
            #[cfg(any(feature = "ascend-910b-fusions", feature = "ascend-950-fp8"))]
            let mut mlp_scratch = LanguageMlpScratch::default();
            for (index, layer) in self.weights.language_layers.iter().enumerate() {
                let compute_tail = index + 1 < self.config.language.depth;
                #[cfg(any(feature = "ascend-910b-fusions", feature = "ascend-950-fp8"))]
                if direct_cache {
                    let (output, next_normalized) = self.prefix_layer_into_cache(
                        layer,
                        &hidden,
                        attention_normalized.as_ref(),
                        self.weights.language_layers.get(index + 1),
                        cache_rows,
                        packed_values.as_mut().map(|values| &mut values[index]),
                        &mut mlp_scratch,
                    )?;
                    hidden = output.hidden;
                    attention_normalized = next_normalized;
                    if let Some(outputs) = layer_outputs.as_mut() {
                        outputs.push(hidden.clone());
                    }
                    keys.push(output.key);
                    values.push(output.value);
                    continue;
                }
                let output = language_layer_bf16_with_policies(
                    self.ctx(),
                    &self.policies,
                    self.config.language,
                    layer,
                    &hidden,
                    compute_tail,
                    0,
                    self.config.rms_norm_eps,
                    self.config.rope_theta,
                )?;
                hidden = output.hidden;
                if let Some(outputs) = layer_outputs.as_mut() {
                    outputs.push(hidden.clone());
                }
                keys.push(l3_reserve_prefix(self.ctx(), &output.key, cache_rows)?);
                values.push(l3_reserve_prefix(self.ctx(), &output.value, cache_rows)?);
            }
            self.finish_prefix_cache(keys, values, total, position_offset, packed_values)
        }

        fn conditioning(&self, time_embedding: &Tensor) -> Result<Tensor> {
            let hidden = gemm_bf16(
                self.ctx(),
                &self.policies,
                time_embedding,
                &self.weights.time_mlp_in,
            )?;
            let hidden = bias_activation_bf16(
                self.ctx(),
                &hidden,
                self.weights.time_mlp_in.bias.as_ref(),
                PointwiseActivation::Silu,
            )?;
            let output = gemm_bf16(
                self.ctx(),
                &self.policies,
                &hidden,
                &self.weights.time_mlp_out,
            )?;
            bias_activation_bf16(
                self.ctx(),
                &output,
                self.weights.time_mlp_out.bias.as_ref(),
                PointwiseActivation::Silu,
            )
        }

        fn modulation(&self, conditioning: &Tensor, weights: &Bf16LinearWeights) -> Result<Tensor> {
            let projected = gemm_bf16(self.ctx(), &self.policies, conditioning, weights)?;
            let modulation = bias_activation_bf16(
                self.ctx(),
                &projected,
                weights.bias.as_ref(),
                PointwiseActivation::None,
            )?;
            modulation.reshape(vec![modulation.numel()])
        }

        fn prepare_step_modulation(&self, time_embedding: &Tensor) -> Result<Bf16StepModulation> {
            let conditioning = self.conditioning(time_embedding)?;
            let mut attention = Vec::with_capacity(self.config.action_expert.depth);
            let mut mlp = Vec::with_capacity(self.config.action_expert.depth);
            for layer in &self.weights.action_layers {
                attention.push(self.modulation(&conditioning, &layer.input_modulation)?);
                mlp.push(self.modulation(&conditioning, &layer.post_attention_modulation)?);
            }
            let final_norm =
                self.modulation(&conditioning, &self.weights.action_final_modulation)?;
            Ok(Bf16StepModulation {
                attention,
                mlp,
                final_norm,
            })
        }

        pub(super) fn prepare_all_modulation(
            &self,
            time_embeddings: &[Tensor],
        ) -> Result<Vec<Bf16StepModulation>> {
            if time_embeddings.len() != self.config.num_flow_steps {
                return Err(Error::Other(format!(
                    "π0.5 expected {} timestep embeddings, got {}",
                    self.config.num_flow_steps,
                    time_embeddings.len()
                )));
            }
            time_embeddings
                .iter()
                .map(|embedding| self.prepare_step_modulation(embedding))
                .collect()
        }

        /// Identity deep copy of a device BF16 tensor into a standalone buffer.
        fn materialize_bf16(&self, t: &Tensor) -> Result<Tensor> {
            let out = self.ctx().allocate_output(t.shape().clone(), DType::BF16)?;
            crate::ascend_pi05::backend::ops::aclnn_muls(
                device_ptr_of(t),
                device_ptr_of(&out),
                t.shape(),
                1.0,
                DType::BF16,
                self.ctx().raw_stream(),
            )?;
            Ok(out)
        }

        /// Out-of-graph modulation preparation that owns every device buffer
        /// (the non-fusion `bf16_cann` path of `Pi05Model::prepare_modulation`
        /// calls this when the runner prepares the graph outside a session).
        pub(in crate::ascend_pi05) fn prepare_all_modulation_materialized(
            &self,
            time_embeddings: &[Tensor],
        ) -> Result<Vec<Bf16StepModulation>> {
            let mut steps = self.prepare_all_modulation(time_embeddings)?;
            for step in &mut steps {
                for style in step.attention.iter_mut().chain(step.mlp.iter_mut()) {
                    *style = self.materialize_bf16(style)?;
                }
                step.final_norm = self.materialize_bf16(&step.final_norm)?;
            }
            Ok(steps)
        }

        fn denoise_step_with_modulation(
            &self,
            state: &Tensor,
            modulation: &Bf16StepModulation,
            prefix: &Bf16PrefixKvCache,
            dt: f32,
            history: &mut DenoiseHistory,
        ) -> Result<Tensor> {
            if prefix.keys.len() != self.config.action_expert.depth
                || prefix.values.len() != self.config.action_expert.depth
                || modulation.attention.len() != self.config.action_expert.depth
                || modulation.mlp.len() != self.config.action_expert.depth
            {
                return Err(Error::Other(
                    "π0.5 BF16 prefix/modulation depth mismatch".into(),
                ));
            }
            let bias = self.weights.action_in.bias.as_ref();
            #[cfg(feature = "ascend-910b-fusions")]
            let input_norm: Option<(Tensor, Tensor)> = {
                let projection = gemm_bf16(self.ctx(), &self.policies, state, &self.weights.action_in)?;
                match (bias, modulation.attention.first()) {
                    (Some(bias), Some(style)) => crate::ascend_pi05::backend::ops::try_action_input_norm(
                        self.ctx(),
                        &projection,
                        bias,
                        style,
                        self.config.rms_norm_eps,
                    )?,
                    _ => None,
                }
            };
            #[cfg(not(feature = "ascend-910b-fusions"))]
            let input_norm = None;
            #[cfg(feature = "ascend-950-fp8")]
            let hidden_950 = {
                // Fold the action_in bias into the GEMM launch on 950.
                match bias {
                    Some(bias) => gemm_bias_bf16(self.ctx(), &self.policies, state, &self.weights.action_in, bias)?,
                    None => gemm_bf16(self.ctx(), &self.policies, state, &self.weights.action_in)?,
                }
            };
            let (mut hidden, mut attention_normalized) = match input_norm {
                Some((hidden, normalized)) => (hidden, Some(normalized)),
                None => {
                    #[cfg(feature = "ascend-950-fp8")]
                    { (hidden_950, None) }
                    #[cfg(not(feature = "ascend-950-fp8"))]
                    {
                        let projection = gemm_bf16(self.ctx(), &self.policies, state, &self.weights.action_in)?;
                        (bias_activation_bf16(self.ctx(), &projection, bias, PointwiseActivation::None)?, None)
                    }
                }
            };
            let mut attention_codes: Option<Tensor> = None;
            let mut pending_down: Option<PendingDownAdarms> = None;
            // PV, GeGLU, and the down projection consume their intermediates
            // on the same stream before the next layer reuses them.
            let mut scratch = ActionLayerScratch::default();
            for index in 0..self.config.action_expert.depth {
                let layer = &self.weights.action_layers[index];
                let next_norm_modulation = if index + 1 < self.config.action_expert.depth {
                    &modulation.attention[index + 1]
                } else {
                    &modulation.final_norm
                };
                #[cfg(feature = "ascend-910b-fusions")]
                let packed_value = prefix.packed_values.as_ref().map(|values| &values[index]);
                #[cfg(not(feature = "ascend-910b-fusions"))]
                let packed_value = None;
                #[cfg(feature = "ascend-910b-fusions")]
                let store_dense_value = prefix.store_dense_value;
                #[cfg(not(feature = "ascend-910b-fusions"))]
                let store_dense_value = true;
                let pending_in = pending_down.take();
                let output = action_layer_bf16_with_policies(
                    self.ctx(),
                    &self.policies,
                    self.config.action_expert,
                    layer,
                    &hidden,
                    attention_normalized.as_ref(),
                    attention_codes.as_ref(),
                    index + 1 == self.config.action_expert.depth,
                    &modulation.attention[index],
                    &modulation.mlp[index],
                    next_norm_modulation,
                    &prefix.keys[index],
                    &prefix.values[index],
                    prefix.position_offset,
                    prefix.tokens,
                    prefix.tokens + self.config.action_horizon,
                    true,
                    Some(&mut scratch),
                    packed_value,
                    store_dense_value,
                    self.config.rms_norm_eps,
                    self.config.rope_theta,
                    pending_in,
                    &mut pending_down,
                )?;
                hidden = output.hidden;
                attention_normalized = Some(output.next_normalized);
                attention_codes = output.next_norm_codes;
            }
            let hidden = attention_normalized.ok_or_else(|| {
                Error::Other("π0.5 action expert must contain at least one layer".into())
            })?;
            #[cfg(feature = "ascend-950-fp8")]
            let velocity = match self.weights.action_out.bias.as_ref() {
                Some(bias) => gemm_bias_bf16(
                    self.ctx(),
                    &self.policies,
                    &hidden,
                    &self.weights.action_out,
                    bias,
                )?,
                None => gemm_bf16(self.ctx(), &self.policies, &hidden, &self.weights.action_out)?,
            };
            #[cfg(not(feature = "ascend-950-fp8"))]
            let velocity = gemm_bf16(
                self.ctx(),
                &self.policies,
                &hidden,
                &self.weights.action_out,
            )?;
            #[cfg(feature = "ascend-950-fp8")]
            let velocity_bias = None;
            #[cfg(not(feature = "ascend-950-fp8"))]
            let velocity_bias = self.weights.action_out.bias.as_ref();
            let (velocity, dt) =
                history.update(self.ctx(), self.config.denoise_solver, velocity, dt)?;
            euler_update_bf16(
                self.ctx(),
                state,
                &velocity,
                velocity_bias,
                dt,
            )
        }

        pub fn denoise_step(
            &self,
            state: &Tensor,
            time_embedding: &Tensor,
            prefix: &Bf16PrefixKvCache,
            dt: f32,
        ) -> Result<Tensor> {
            let modulation = self.prepare_step_modulation(time_embedding)?;
            let mut history = DenoiseHistory::default();
            self.denoise_step_with_modulation(state, &modulation, prefix, dt, &mut history)
        }
    }

    impl super::super::Blocks for Bf16Blocks {
        type Prefix = Bf16PrefixKvCache;
        type StepModulation = Bf16StepModulation;
        fn config(&self) -> &Pi05Config {
            &self.config
        }
        fn vision(&self, patches: &Tensor, native: bool) -> Result<Tensor> {
            let _ = native;
            self.encode_vision(patches)
        }
        fn embed_prefix(
            &self,
            vision: &Tensor,
            ids: &DeviceBuffer,
            count: usize,
        ) -> Result<Tensor> {
            self.embed_prefix(vision, ids, count)
        }
        fn prefix(&self, input: &Tensor) -> Result<Self::Prefix> {
            self.prefix_forward(input, None)
        }
        fn prefix_with_offset(
            &self,
            input: &Tensor,
            position_offset: Option<usize>,
        ) -> Result<Self::Prefix> {
            let cache = self.prefix_forward(input, position_offset)?;
            #[cfg(feature = "ascend-910b-fusions")]
            let cache = Bf16PrefixKvCache {
                // Full inference owns the cache and consumes the suffix only through PV.
                store_dense_value: false,
                ..cache
            };
            Ok(cache)
        }
        fn prepare_modulation(&self, embeddings: &[Tensor]) -> Result<Vec<Self::StepModulation>> {
            self.prepare_all_modulation(embeddings)
        }
        fn eager_modulation(
            &self,
            embeddings: &[Tensor],
        ) -> Result<Option<Vec<Self::StepModulation>>> {
            if let Some(modulation) = &self.static_modulation {
                return Ok(Some(modulation.clone()));
            }
            self.prepare_all_modulation(embeddings).map(Some)
        }
        fn step(
            &self,
            state: &Tensor,
            embedding: &Tensor,
            prefix: &Self::Prefix,
            dt: f32,
        ) -> Result<Tensor> {
            self.denoise_step(state, embedding, prefix, dt)
        }
        type ActionScratch = DenoiseHistory;
        fn step_with_modulation(
            &self,
            state: &Tensor,
            modulation: &Self::StepModulation,
            prefix: &Self::Prefix,
            dt: f32,
            scratch: &mut Self::ActionScratch,
        ) -> Result<Tensor> {
            self.denoise_step_with_modulation(state, modulation, prefix, dt, scratch)
        }
    }
}

impl crate::ascend_pi05::model::PrepareBlocks for backbone::Bf16Blocks {
    fn backend(&self) -> &std::sync::Arc<crate::ascend_pi05::backend::Context> {
        &self.backend
    }
    fn workspace_requirements(
        &self,
        tokens: usize,
    ) -> apxinf_core::Result<crate::ascend_pi05::model::WorkspaceRequirements> {
        // Workspace pool for aclnn operators + output arena.
        // Two uses: (1) run_op workspace — alloc + rewind per op, only needs
        // peak single-op size; (2) allocate_output — accumulates without
        // rewind, needs sum of all output tensors in a forward pass.
        //
        // Size the pool from the actual token count like the CUDA-side
        // reservation (`cuda_graph_workspace_bytes_bf16`) instead of a fixed
        // 512MB, which under-sized real forwards and pushed every later
        // output into the individually-malloc'd overflow path (A1).
        // `APXINF_ASCEND_WORKSPACE_MB` (MiB) overrides the size to force the
        // overflow path for testing (overflow is now non-leaking).
        let int8 = self
            .weights
            .language_layers
            .iter()
            .any(|l| l.gate_up.channel_scales.is_some());
        let base = if int8 {
            self.config
                .cuda_graph_workspace_bytes_int8_dynamic(tokens)?
        } else {
            self.config.cuda_graph_workspace_bytes_bf16(tokens)?
        };
        let bytes = match std::env::var("APXINF_ASCEND_WORKSPACE_MB") {
            Ok(v) => v
                .parse::<usize>()
                .map(|mib| mib * 1024 * 1024)
                .unwrap_or(512 * 1024 * 1024),
            Err(_) => base
                .checked_add(64 * 1024 * 1024) // headroom for per-op aclnn workspace
                .unwrap_or(base),
        };
        Ok(crate::ascend_pi05::model::WorkspaceRequirements { bytes })
    }
    fn raw_patch_dtype(&self) -> apxinf_core::DType {
        apxinf_core::DType::BF16
    }
    fn preprocess(
        &self,
        images: &crate::ascend_pi05::backend::DeviceBuffer,
        patches: &Tensor,
        layout: crate::ascend_pi05::AscendPi05ImageLayout,
    ) -> Result<()> {
        let mut patches = patches.clone();
        l3_gather(
            &self.backend,
            GatherArgs::rgb_to_patches(
                images,
                &mut patches,
                GatherPatchGeometry {
                    views: self.config.num_views,
                    image_size: self.config.image_size,
                    patch_size: self.config.patch_size,
                    nhwc: matches!(layout, crate::ascend_pi05::AscendPi05ImageLayout::Nhwc),
                },
            ),
        )
    }
}
