//! Ascend 910B fused blocks with BF16 residuals and selective W8A8 projections.

mod int8_dynamic;

use crate::ascend_pi05::backend::ops::{attention_with_stats, FlashAttentionStats};
use crate::ascend_pi05::backend::{
    ops::{
        adaptive_rms_norm as l3_adaptive_rms_norm, attention as l3_attention,
        bias_gelu as l3_bias_gelu, bias_residual as l3_bias_residual,
        bias_residual_layer_norm as l3_bias_residual_layer_norm,
        bias_residual_rms_norm as l3_bias_residual_rms_norm, concat_rows as l3_concat_rows,
        gather as l3_gather, gemm as l3_gemm, gemm_bias as l3_gemm_bias,
        gemm_geglu_with_scratch as l3_gemm_geglu_with_scratch,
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

use super::{embed_fixed_prefix, DenoiseHistory, L3Policies, LiberoBucket, PrepareBlocks, WorkspaceRequirements};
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

#[derive(Clone)]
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
        #[cfg(feature = "ascend-910b-selective-int8")]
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

fn add_position_bf16(
    ctx: &Context,
    projection: &Tensor,
    bias: Option<&Tensor>,
    position: &Tensor,
    tokens_per_view: usize,
) -> Result<Tensor> {
    let mut output = ctx.allocate_output(projection.shape().clone(), DType::BF16)?;
    let mut args = GatherArgs::new(GatherSemantic::BiasPosition, projection, &mut output);
    args.bias = bias;
    args.position = Some(position);
    args.tokens_per_view = tokens_per_view;
    l3_gather(ctx, args)?;
    Ok(output)
}

#[derive(Clone, Copy)]
enum Bf16Projection {
    Standard,
    OverlapQkv,
    SerialActionAttentionOutput,
}

fn gemm_bf16(
    ctx: &Context,
    policies: &L3Policies,
    activation: &Tensor,
    linear: &Bf16LinearWeights,
) -> Result<Tensor> {
    gemm_bf16_with_scratch(
        ctx, policies, activation, linear, None, Bf16Projection::Standard,
    )
}

fn bf16_output(
    ctx: &Context,
    shape: Shape,
    scratch: Option<&mut Option<Tensor>>,
) -> Result<Tensor> {
    if let Some(slot) = scratch {
        let output = match slot {
            Some(output) if output.shape() == &shape => output,
            slot => slot.insert(ctx.allocate_output(shape, DType::BF16)?),
        };
        return Ok(output.clone());
    }
    ctx.allocate_output(shape, DType::BF16)
}

fn gemm_bf16_with_scratch(
    ctx: &Context,
    policies: &L3Policies,
    activation: &Tensor,
    linear: &Bf16LinearWeights,
    scratch: Option<&mut Option<Tensor>>,
    _projection: Bf16Projection,
) -> Result<Tensor> {
    if linear.channel_scales.is_some() {
        return int8_dynamic::project(ctx, policies, activation, linear, false);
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
    let mut output = bf16_output(ctx, Shape::new(vec![a[0], b[1]]), scratch)?;
    let mut args =
        GemmArgs::new(activation, weight, &mut output).with_immutable_weight(WeightVersion::new(1));
    args.policy = policies.gemm.clone();
    #[cfg(feature = "ascend-910b-selective-int8")]
    if linear.bias.is_none() {
        use crate::ascend_pi05::backend::ops;
        let dispatched = match _projection {
            Bf16Projection::Standard => false,
            Bf16Projection::OverlapQkv => ops::try_overlap_qkv(ctx, &args)?,
            Bf16Projection::SerialActionAttentionOutput => {
                ops::try_action_attention_output(ctx, &args)?
            }
        };
        if dispatched {
            return Ok(output);
        }
    }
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
    l3_gemm_bias(ctx, GemmBiasArgs { gemm, bias })?;
    Ok(output)
}

struct Bf16GeGluScratch {
    projection: Tensor,
    activation: Tensor,
}

fn gemm_geglu_bf16(
    ctx: &Context,
    policies: &L3Policies,
    activation: &Tensor,
    linear: &Bf16LinearWeights,
    scratch_slot: Option<&mut Option<Bf16GeGluScratch>>,
) -> Result<Tensor> {
    if linear.channel_scales.is_some() {
        return int8_dynamic::project(ctx, policies, activation, linear, true);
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
    l3_gemm_geglu_with_scratch(ctx, GemmGegluArgs { gemm }, projection)?;
    Ok(output)
}

#[derive(Default)]
struct LanguageMlpScratch {
    #[cfg(feature = "ascend-910b-selective-int8")]
    gate_up: Option<Tensor>,
    #[cfg(feature = "ascend-910b-selective-int8")]
    down_inputs: [Option<(Tensor, Tensor)>; 2],
}

#[derive(Default)]
struct PrefixAttentionScratch {
    #[cfg(feature = "ascend-910b-selective-int8")]
    projection: Option<Tensor>,
    #[cfg(feature = "ascend-910b-selective-int8")]
    query: Option<Tensor>,
    output: Option<Tensor>,
    stats: Option<FlashAttentionStats>,
}

#[cfg(feature = "ascend-910b-selective-int8")]
#[derive(Default)]
struct LanguageLayerScratch {
    attention: PrefixAttentionScratch,
    mlp: LanguageMlpScratch,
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

    #[cfg(feature = "ascend-910b-selective-int8")]
    if let Some(width) =
        int8_dynamic::wide_mlp_width(projected, &weights.gate_up, &weights.down)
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
            let (codes, scales) = int8_dynamic::quantize(ctx, &fused.normalized)?;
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
        let gate_up = int8_dynamic::code_gemm_args(
            policies, &codes, &scales, &weights.gate_up, packed,
        )?;
        let down = int8_dynamic::project_wide_mlp_down(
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

    let fused = post_attention_norm()?;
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
    _overlaps_prefix: bool,
    output_scratch: Option<&mut Option<Tensor>>,
    mut prefix_scratch: Option<&mut PrefixAttentionScratch>,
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
    #[cfg(not(feature = "ascend-910b-selective-int8"))]
    let storage_tokens = key_tokens;
    #[cfg(feature = "ascend-910b-selective-int8")]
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
    let mut output = bf16_output(
        ctx,
        query4.shape().clone(),
        output_scratch.or_else(|| {
            prefix_scratch.as_deref_mut().map(|scratch| &mut scratch.output)
        }),
    )?;
    let mut args = AttentionArgs::new(&query4, &key, &value, &mut output);
    args.policy = policies.attention.clone();
    #[cfg(feature = "ascend-910b-selective-int8")]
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
        if let Some(bucket) = &policies.libero_bucket {
            crate::ascend_pi05::backend::ops::padded_small_mqa_with_valid_prefix(
                ctx, args, scores, _packed_value, _overlaps_prefix, &bucket.valid_prefix,
            )?;
        } else {
            crate::ascend_pi05::backend::ops::padded_small_mqa_with_schedule(
                ctx, args, key_tokens, scores, _packed_value, _overlaps_prefix,
            )?;
        }
        return output.reshape(query.shape().clone());
    }
    if let Some(bucket) = &policies.libero_bucket {
        if q[0] != 951 {
            return Err(Error::Other("PI0.5 LIBERO bucket requires padded INT8 MQA".into()));
        }
        crate::ascend_pi05::backend::ops::attention_with_padding_mask(ctx, args, &bucket.prefix_mask)?;
        return output.reshape(query.shape().clone());
    }
    match prefix_scratch {
        Some(scratch) => attention_with_stats(ctx, args, &mut scratch.stats)?,
        None => l3_attention(ctx, args)?,
    }
    output.reshape(query.shape().clone())
}

fn mha_bf16(
    ctx: &Context,
    policies: &L3Policies,
    query: &Tensor,
    key: &Tensor,
    value: &Tensor,
    tokens_per_batch: usize,
    stats: Option<&mut Option<FlashAttentionStats>>,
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
    match stats {
        Some(stats) => attention_with_stats(ctx, args, stats)?,
        None => l3_attention(ctx, args)?,
    }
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
    #[cfg(feature = "ascend-910b-selective-int8")]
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
    query_scratch: Option<&mut Option<Tensor>>,
    action_policies: Option<&L3Policies>,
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
    let mut q = bf16_output(ctx, Shape::new(vec![shape[0], q_heads, head_dim]), query_scratch)?;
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
    #[cfg(feature = "ascend-910b-selective-int8")]
    if let Some(packed_value) = _packed_value {
        use crate::ascend_pi05::backend::ops::{
            rope_with_nz_action_value, rope_with_packed_action_value, rope_with_packed_prefix_value,
        };
        if let (PackedRopeValue::Suffix(value, store_dense), Some(bucket)) =
            (&packed_value, action_policies.and_then(|policies| policies.libero_bucket.as_ref()))
        {
            crate::ascend_pi05::backend::ops::rope::rope_with_replay_action_value(
                ctx, args, value, *store_dense, &bucket.action_rope,
            )?;
            return Ok(q);
        }
        match packed_value {
            PackedRopeValue::Prefix(value) => rope_with_packed_prefix_value(ctx, args, value)?,
            PackedRopeValue::Suffix(value, true) => rope_with_packed_action_value(ctx, args, value)?,
            PackedRopeValue::Suffix(value, false) => rope_with_nz_action_value(ctx, args, value)?,
        }
        return Ok(q);
    }
    if let Some(bucket) = action_policies.and_then(|policies| policies.libero_bucket.as_ref()) {
        crate::ascend_pi05::backend::ops::rope::rope_with_replay_tables(ctx, args, &bucket.action_rope)?;
    } else {
        l3_rope(ctx, args)?;
    }
    Ok(q)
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
    scratch: Option<&mut Option<ResidualNormTensors>>,
) -> Result<ResidualNormTensors> {
    let cols = projection
        .shape()
        .dims()
        .last()
        .copied()
        .ok_or_else(|| Error::Other("PI0.5 AdaRMS input has no columns".into()))?;
    let norm_style = bf16_vector_prefix(norm_style, 2 * cols)?;
    let allocate = || -> Result<ResidualNormTensors> {
        Ok(ResidualNormTensors {
            hidden: ctx.allocate_output(projection.shape().clone(), DType::BF16)?,
            normalized: ctx.allocate_output(projection.shape().clone(), DType::BF16)?,
        })
    };
    let mut outputs = if let Some(slot) = scratch {
        match slot {
            Some(outputs) if outputs.hidden.shape() == projection.shape() => outputs,
            slot => slot.insert(allocate()?),
        }
        .clone()
    } else {
        allocate()?
    };
    crate::ascend_pi05::backend::ops::ada_gate_residual_rms_norm(
        ctx,
        crate::ascend_pi05::backend::ops::AdaGateResidualRmsNormArgs::new(
            projection,
            residual,
            &norm_style,
            gate_style,
            &mut outputs.hidden,
            &mut outputs.normalized,
            eps,
        ),
    )?;
    Ok(outputs)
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
        None,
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
    valid_tokens: Option<usize>,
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
    let attention = mqa_bf16(
        ctx, policies, &qkv.q, &qkv.k, &qkv.v, valid_tokens.unwrap_or(tokens), false,
        None, None, false, None, None,
    )?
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
#[cfg(feature = "ascend-910b-selective-int8")]
#[allow(clippy::too_many_arguments)]
fn language_layer_bf16_into_cache(
    ctx: &Context,
    policies: &L3Policies,
    config: GemmaVariantConfig,
    weights: &Bf16DeviceLanguageLayer,
    input: &Tensor,
    valid_tokens: usize,
    attention_normalized: Option<&Tensor>,
    next_layer: Option<&Bf16DeviceLanguageLayer>,
    position_offset: usize,
    rms_eps: f32,
    rope_theta: f32,
    key_cache: &Tensor,
    value_cache: &Tensor,
    cache_offset: usize,
    packed_value: Option<&mut Tensor>,
    scratch: &mut LanguageLayerScratch,
) -> Result<(Tensor, Option<Tensor>)> {
    let tokens = input.shape().dims()[0];
    let normalized = match attention_normalized {
        Some(normalized) => normalized.clone(),
        None => rms_bf16(ctx, input, &weights.input_norm_scale, rms_eps)?,
    };
    let qkv = gemm_bf16_with_scratch(
        ctx,
        policies,
        &normalized,
        &weights.qkv,
        Some(&mut scratch.attention.projection),
        Bf16Projection::Standard,
    )?;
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
        packed_value.map(PackedRopeValue::Prefix),
        Some(&mut scratch.attention.query),
        None,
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
    let attention = mqa_bf16(
        ctx,
        policies,
        &q,
        &key,
        &value,
        valid_tokens,
        false,
        None,
        None,
        false,
        None,
        Some(&mut scratch.attention),
    )?
    .reshape(vec![tokens, config.num_heads * config.head_dim])?;
    let projected = gemm_bf16(ctx, policies, &attention, &weights.output)?;
    let (down, residual) = language_mlp_projection_bf16(
        ctx, policies, &projected, input, weights, rms_eps, Some(&mut scratch.mlp),
    )?;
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
    action_layer_bf16_with_policies(
        ctx,
        &L3Policies::default(),
        config,
        weights,
        input,
        attention_normalized,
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
        false,
        None,
        true,
        rms_eps,
        rope_theta,
    )
}

#[derive(Default)]
pub struct ActionLayerScratch {
    denoise_history: DenoiseHistory,
    qkv: Option<Tensor>,
    query: Option<Tensor>,
    scores: Option<Tensor>,
    attention_output: Option<Tensor>,
    attention_projection: Option<Tensor>,
    geglu: Option<Bf16GeGluScratch>,
    // The attention gate consumes the previous down residual, and the down
    // merge consumes the attention residual. Each stage needs its own pair.
    attention_norm: Option<ResidualNormTensors>,
    #[cfg(feature = "ascend-910b-selective-int8")]
    down_norm: crate::ascend_pi05::backend::ops::ActionDownScratch,
}

#[allow(clippy::too_many_arguments)]
fn action_layer_bf16_with_policies(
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
    allow_padded_cache: bool,
    mut scratch: Option<&mut ActionLayerScratch>,
    overlaps_prefix: bool,
    packed_value: Option<&Tensor>,
    store_dense_value: bool,
    rms_eps: f32,
    rope_theta: f32,
) -> Result<Bf16ActionLayerOutput> {
    let normalized = match attention_normalized {
        Some(value) => value.clone(),
        None => adaptive_rms_bf16(ctx, input, attention_modulation, rms_eps)?,
    };
    #[cfg(feature = "ascend-910b-selective-int8")]
    let packed_value = packed_value.filter(|_| {
        allow_padded_cache
            && crate::ascend_pi05::backend::ops::padded_small_mqa_rows(
                &[input.shape().dims()[0], config.num_heads, config.head_dim],
                kv_key_count,
                config.num_kv_heads,
            )
            .is_some_and(|rows| rows == prefix_k.shape().dims()[0])
    });
    let (qkv_scratch, query_scratch) = match scratch.as_deref_mut() {
        Some(scratch) if packed_value.is_some() => (Some(&mut scratch.qkv), Some(&mut scratch.query)),
        _ => (None, None),
    };
    let qkv = gemm_bf16_with_scratch(
        ctx,
        policies,
        &normalized,
        &weights.qkv,
        qkv_scratch,
        if overlaps_prefix && packed_value.is_some() {
            Bf16Projection::OverlapQkv
        } else {
            Bf16Projection::Standard
        },
    )?;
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
        packed_value.map(|value| PackedRopeValue::Suffix(value, store_dense_value)),
        query_scratch,
        Some(policies),
    )?;
    // The projection reads the PV output, and the gate reads the projection.
    // Both reads finish before the next serial layer reuses these buffers.
    let reuse_attention = packed_value.is_some() && !overlaps_prefix;
    let (score_scratch, attention_scratch, projection_scratch) = match scratch.as_deref_mut() {
        Some(scratch) => (
            Some(&mut scratch.scores),
            reuse_attention.then_some(&mut scratch.attention_output),
            reuse_attention.then_some(&mut scratch.attention_projection),
        ),
        None => (None, None, None),
    };
    let attention = mqa_bf16(
        ctx,
        policies,
        &q,
        prefix_k,
        prefix_v,
        kv_key_count,
        allow_padded_cache,
        score_scratch,
        packed_value,
        overlaps_prefix,
        attention_scratch,
        None,
    )?
    .reshape(vec![input.shape().dims()[0], config.num_heads * config.head_dim])?;
    let projected = gemm_bf16_with_scratch(
        ctx,
        policies,
        &attention,
        &weights.output,
        projection_scratch,
        if reuse_attention {
            Bf16Projection::SerialActionAttentionOutput
        } else {
            Bf16Projection::Standard
        },
    )?;
    let fused = adaptive_gate_residual_rms_bf16(
        ctx,
        &projected,
        input,
        attention_modulation,
        mlp_modulation,
        rms_eps,
        scratch
            .as_deref_mut()
            .filter(|_| packed_value.is_some())
            .map(|scratch| &mut scratch.attention_norm),
    )?;
    let activated = gemm_geglu_bf16(
        ctx,
        policies,
        &fused.normalized,
        &weights.gate_up,
        scratch.as_deref_mut().map(|scratch| &mut scratch.geglu),
    )?;
    if weights.down.channel_scales.is_none()
        && policies.gemm.impl_preference == crate::ascend_pi05::backend::ops::GemmImpl::AclnnMatmul
    {
        if let Some((hidden, next_normalized)) = crate::ascend_pi05::backend::ops::try_action_down_gate_with_scratch(
            ctx,
            &activated,
            &weights.down.weight,
            WeightVersion::new(1),
            &fused.hidden,
            mlp_modulation,
            next_norm_modulation,
            rms_eps,
            scratch
                .filter(|_| packed_value.is_some())
                .map(|scratch| &mut scratch.down_norm),
        )? {
            return Ok(Bf16ActionLayerOutput { hidden, next_normalized });
        }
    }
    let projected = gemm_bf16(ctx, policies, &activated, &weights.down)?;
    let fused = adaptive_gate_residual_rms_bf16(
        ctx,
        &projected,
        &fused.hidden,
        mlp_modulation,
        next_norm_modulation,
        rms_eps,
        None,
    )?;
    Ok(Bf16ActionLayerOutput {
        hidden: fused.hidden,
        next_normalized: fused.normalized,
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
        None,
        None,
    )?;
    // Capture K and V from the prefix cache (post-RoPE for K).
    let seq_len = input.shape().dims()[0];
    let kv_heads = config.num_kv_heads;
    let head_dim = config.head_dim;
    let k_post_rope = slice_kv_rows_bf16(prefix_k, kv_cache_offset, seq_len, kv_heads, head_dim)?;
    let v = slice_kv_rows_bf16(prefix_v, kv_cache_offset, seq_len, kv_heads, head_dim)?;
    let attention = mqa_bf16(
        ctx, policies, &q, prefix_k, prefix_v, kv_key_count, true,
        None, None, false, None, None,
    )?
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
        None,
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
        None,
    )?;
    Ok((
        Bf16ActionLayerOutput {
            hidden: fused.hidden.clone(),
            next_normalized: fused.normalized.clone(),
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
    let projection = gemm_bf16(ctx, policies, patches, weights)?;
    add_position_bf16(
        ctx,
        &projection,
        weights.bias.as_ref(),
        position_embedding,
        patches_per_view,
    )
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
    #[cfg(feature = "ascend-910b-selective-int8")]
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
    let attention = mha_bf16(ctx, policies, &qkv.q, &qkv.k, &qkv.v, patches_per_view, None)?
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

/// The fused vision stack consumes these buffers on one stream before the
/// next layer writes them. They are private to this traversal and its graph arena.
#[cfg(feature = "ascend-910b-selective-int8")]
struct VisionQkvScratch {
    packed: Option<Tensor>,
    split: QkvTensors,
}

#[cfg(feature = "ascend-910b-selective-int8")]
#[derive(Default)]
struct VisionLayerScratch {
    qkv: Option<VisionQkvScratch>,
    stats: Option<FlashAttentionStats>,
    attention: crate::ascend_pi05::backend::ops::VisionAttentionScratch,
    ffn: crate::ascend_pi05::backend::ops::VisionFfnScratch,
}

/// Vision block with the FC2 bias, FFN residual and *next* normalization
/// folded into one AddLayerNorm.
///
/// Baseline emits `Add(fc2_bias) -> Add(residual) -> LayerNorm(next)`; the
/// fused form removes the two intermediate BF16 round points inside that
/// chain. `next_norm` is the following block's `norm1`, or the final vision
/// post-norm for the last block.
#[cfg(feature = "ascend-910b-selective-int8")]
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
    scratch: &mut VisionLayerScratch,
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
    let native_attention = if patches_per_view == 256 && weights.fc2.channel_scales.is_some() {
        crate::ascend_pi05::backend::ops::try_vision_attention(
            ctx,
            [&qkv.q, &qkv.k, &qkv.v],
            &policies.attention,
            &mut scratch.attention,
        )?
    } else {
        None
    };
    let attention = match native_attention {
        Some(attention) => attention,
        None => mha_bf16(
            ctx,
            policies,
            &qkv.q,
            &qkv.k,
            &qkv.v,
            patches_per_view,
            Some(&mut scratch.stats),
        )?,
    }
    .reshape(vec![residual.shape().dims()[0], heads * head_dim])?;
    let projection = if weights.fc2.channel_scales.is_some()
        && weights.output.channel_scales.is_none()
    {
        crate::ascend_pi05::backend::ops::try_vision_out_cube(
            ctx, &attention, &weights.output.weight, WeightVersion::new(1), &policies.gemm,
        )?
    } else {
        None
    };
    let projection = match projection {
        Some(projection) => projection,
        None => gemm_bf16(ctx, policies, &attention, &weights.output)?,
    };
    let fused = bias_residual_layer_bf16(
        ctx,
        &projection,
        weights.output.bias.as_ref(),
        residual,
        &weights.norm2.weight,
        &weights.norm2.bias,
        layer_norm_eps,
    )?;
    let projection =
        vision_ffn_projection(ctx, policies, &fused.normalized, weights, &mut scratch.ffn)?;
    // Consume the FC2 output on this stream before the next layer reuses it.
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

#[cfg(feature = "ascend-910b-selective-int8")]
fn vision_ffn_projection(
    ctx: &Context,
    policies: &L3Policies,
    normalized: &Tensor,
    weights: &Bf16DeviceVisionBlock,
    scratch: &mut crate::ascend_pi05::backend::ops::VisionFfnScratch,
) -> Result<Tensor> {
    use crate::ascend_pi05::backend::ops::{
        prefer_vision_fc1_addmm, try_gemm_bias_nz, try_vision_ffn_padded_with_scratch,
        try_vision_gelu_dynamic_quant,
    };

    let fc1 = &weights.fc1;
    let bias = fc1.bias.as_ref().filter(|_| prefer_vision_fc1_addmm(normalized, &fc1.weight));
    if let (Some(bias), Some(channels)) = (bias, weights.fc2.channel_scales.as_ref()) {
        let version = WeightVersion::new(1);
        if let Some(projected) = try_vision_ffn_padded_with_scratch(
            ctx, normalized, &fc1.weight, bias, &weights.fc2.weight, channels, version, scratch,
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
                return int8_dynamic::project_codes(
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

    #[cfg(feature = "ascend-910b-selective-int8")]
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
        #[cfg(feature = "ascend-910b-selective-int8")]
        packed_values: Option<Vec<Tensor>>,
        #[cfg(feature = "ascend-910b-selective-int8")]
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
        pub(super) backend: Arc<Context>,
        pub(super) config: Arc<Pi05Config>,
        pub(super) weights: Arc<Bf16Weights>,
        pub(super) policies: L3Policies,
        prefix_padding: Option<Tensor>,
    }

    impl Bf16Blocks {
        pub(in crate::ascend_pi05) fn new(
            backend: Arc<Context>,
            config: Arc<Pi05Config>,
            weights: Arc<Bf16Weights>,
            mut policies: L3Policies,
        ) -> Result<Self> {
            config.validate()?;
            if config.libero_single_graph {
                policies.libero_bucket = Some(Arc::new(LiberoBucket::new(
                    &backend, config.rope_theta,
                )?));
            }
            let prefix_padding = if config.libero_fixed_prefix {
                Some(backend.allocate_output(Shape::new(vec![439, config.language.width]), DType::BF16)?)
            } else {
                None
            };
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
                prefix_padding,
            };
            if cfg!(feature = "ascend-910b-selective-int8") {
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
            #[cfg(feature = "ascend-910b-selective-int8")]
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
            let hidden = layer_bf16(
                self.ctx(),
                &hidden,
                &self.weights.vision_post_norm.weight,
                &self.weights.vision_post_norm.bias,
                self.config.layer_norm_eps,
            )?;
            let projected = gemm_bf16(
                self.ctx(),
                &self.policies,
                &hidden,
                &self.weights.multimodal_projector,
            )?;
            let output = bias_activation_bf16(
                self.ctx(),
                &projected,
                self.weights.multimodal_projector.bias.as_ref(),
                PointwiseActivation::None,
            )?;
            Ok((output, layer_outputs))
        }

        fn prefix_cache_rows(&self, prefix_tokens: usize) -> usize {
            let live_rows = prefix_tokens + self.config.action_horizon;
            #[cfg(feature = "ascend-910b-selective-int8")]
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

        #[cfg(feature = "ascend-910b-selective-int8")]
        fn prefer_direct_prefix_cache(&self, prefix_tokens: usize, cache_rows: usize) -> bool {
            let padded_cache = cache_rows > prefix_tokens + self.config.action_horizon;
            let quantized_mlp = self
                .weights
                .language_layers
                .first()
                .is_some_and(|layer| layer.gate_up.channel_scales.is_some());
            crate::ascend_pi05::backend::ops::prefer_language_kv_direct(padded_cache, quantized_mlp)
        }

        #[cfg(feature = "ascend-910b-selective-int8")]
        fn prefer_packed_prefix_values(&self, tokens: usize, cache_rows: usize) -> bool {
            cache_rows == 1024
                && tokens == 951
                && self.config.language.num_heads == 8
                && self.config.language.num_kv_heads == 1
                && self.config.language.head_dim == 256
                && self.config.action_expert.num_kv_heads == 1
                && self.weights.action_layers.iter().all(|layer| layer.qkv.bias.is_none())
                && self.weights.language_layers.iter().all(|layer| layer.qkv.bias.is_none())
                && crate::ascend_pi05::backend::ops::supports_rope_packed_prefix_value()
        }

        fn finish_prefix_cache(
            &self,
            keys: Vec<Tensor>,
            values: Vec<Tensor>,
            tokens: usize,
            position_offset: Option<usize>,
            _packed_values: Option<Vec<Tensor>>,
            _initialized: usize,
        ) -> Result<Bf16PrefixKvCache> {
            let cache = Bf16PrefixKvCache {
                keys,
                values,
                #[cfg(feature = "ascend-910b-selective-int8")]
                packed_values: _packed_values,
                #[cfg(feature = "ascend-910b-selective-int8")]
                store_dense_value: true,
                tokens,
                position_offset: position_offset.unwrap_or(tokens),
            };
            #[cfg(feature = "ascend-910b-selective-int8")]
            let cache = {
                let mut cache = cache;
                if self.prefix_cache_rows(tokens) > tokens + self.config.action_horizon {
                    if cache.packed_values.is_some() {
                        // Packed prefix RoPE also initializes the dense padding.
                        return Ok(cache);
                    }
                    for (key, value) in cache.keys.iter_mut().zip(&mut cache.values).skip(_initialized)
                    {
                        crate::ascend_pi05::backend::ops::init_padded_small_mqa_cache(
                            self.ctx(), key, value,
                        )?;
                    }
                    let expert = &self.config.action_expert;
                    if tokens == 951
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
        #[cfg(feature = "ascend-910b-selective-int8")]
        fn prefix_layer_into_cache(
            &self,
            layer: &Bf16DeviceLanguageLayer,
            input: &Tensor,
            valid_tokens: usize,
            attention_normalized: Option<&Tensor>,
            next_layer: Option<&Bf16DeviceLanguageLayer>,
            cache_rows: usize,
            packed_value: Option<&mut Tensor>,
            scratch: &mut LanguageLayerScratch,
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
                valid_tokens,
                attention_normalized,
                next_layer,
                0,
                self.config.rms_norm_eps,
                self.config.rope_theta,
                &key,
                &value,
                0,
                packed_value,
                scratch,
            )?;
            Ok((Bf16LanguageLayerOutput { hidden, key, value }, next_normalized))
        }

        pub fn prefix_forward_with_dump(
            &self,
            prefix: &Tensor,
            position_offset: Option<usize>,
        ) -> Result<(Bf16PrefixKvCache, Vec<Tensor>)> {
            let mut layer_outputs = Vec::with_capacity(self.config.language.depth);
            let cache = self.prefix_forward_impl(
                prefix, position_offset, Some(&mut layer_outputs), None,
            )?;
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
                        false,
                        None,
                        true,
                        self.config.rms_norm_eps,
                        self.config.rope_theta,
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
            let (velocity, dt) = history.update(
                self.ctx(),
                self.config.denoise_solver,
                velocity,
                dt,
            )?;
            let next_state = euler_update_bf16(self.ctx(), state, &velocity, None, dt)?;
            Ok((next_state, layer_outputs, first_block_internals))
        }

        /// Vision stack with FC2-bias + FFN-residual + next-normalization
        /// folded per block. `record` receives the patch-embed hidden and each
        /// block's post-residual hidden, matching the dump layout.
        #[cfg(feature = "ascend-910b-selective-int8")]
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
            let mut scratch = VisionLayerScratch::default();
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
                    &mut scratch,
                )?;
                hidden = fused.hidden;
                normalized = fused.normalized;
                if let Some(outputs) = record.as_deref_mut() {
                    outputs.push(hidden.clone());
                }
            }
            let projected = gemm_bf16(
                self.ctx(),
                &self.policies,
                &normalized,
                &self.weights.multimodal_projector,
            )?;
            bias_activation_bf16(
                self.ctx(),
                &projected,
                self.weights.multimodal_projector.bias.as_ref(),
                PointwiseActivation::None,
            )
        }

        pub fn encode_vision(&self, patches: &Tensor) -> Result<Tensor> {
            if patches.dtype() != DType::BF16 {
                return Err(Error::DTypeMismatch {
                    expected: DType::BF16,
                    got: patches.dtype(),
                });
            }
            #[cfg(feature = "ascend-910b-selective-int8")]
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
            let hidden = layer_bf16(
                self.ctx(),
                &hidden,
                &self.weights.vision_post_norm.weight,
                &self.weights.vision_post_norm.bias,
                self.config.layer_norm_eps,
            )?;
            let projected = gemm_bf16(
                self.ctx(),
                &self.policies,
                &hidden,
                &self.weights.multimodal_projector,
            )?;
            bias_activation_bf16(
                self.ctx(),
                &projected,
                self.weights.multimodal_projector.bias.as_ref(),
                PointwiseActivation::None,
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
            if let Some(padding) = &self.prefix_padding {
                return embed_fixed_prefix(self.ctx(), vision_tokens, &language, padding);
            }
            l3_concat_rows(self.ctx(), vision_tokens, &language)
        }

        pub fn prefix_forward(
            &self,
            prefix: &Tensor,
            position_offset: Option<usize>,
        ) -> Result<Bf16PrefixKvCache> {
            self.prefix_forward_impl(prefix, position_offset, None, None)
        }

        fn prefix_forward_impl(
            &self,
            prefix: &Tensor,
            position_offset: Option<usize>,
            mut layer_outputs: Option<&mut Vec<Tensor>>,
            #[allow(unused_mut, unused_variables)]
            mut checkpoint: Option<(&[usize], &mut dyn FnMut() -> Result<()>)>,
        ) -> Result<Bf16PrefixKvCache> {
            let mut hidden = prefix.clone();
            let mut keys = Vec::with_capacity(self.config.language.depth);
            let mut values = Vec::with_capacity(self.config.language.depth);
            let total = prefix.shape().dims()[0];
            let live = if self.config.libero_fixed_prefix && !self.config.libero_single_graph { position_offset } else { None };
            let cache_rows = self.prefix_cache_rows(total);
            #[cfg(feature = "ascend-910b-selective-int8")]
            let direct_cache = self.prefer_direct_prefix_cache(total, cache_rows);
            #[cfg(feature = "ascend-910b-selective-int8")]
            let mut packed_values = if live.is_none() && direct_cache && self.prefer_packed_prefix_values(total, cache_rows)
            {
                (0..self.weights.language_layers.len())
                    .map(|_| crate::ascend_pi05::backend::ops::try_allocate_rope_packed_prefix_value(self.ctx()))
                    .collect::<Result<Option<Vec<_>>>>()?
            } else {
                None
            };
            #[cfg(not(feature = "ascend-910b-selective-int8"))]
            let packed_values = None;
            #[cfg(feature = "ascend-910b-selective-int8")]
            let mut attention_normalized = None;
            // All consumers of these temporary tensors run on this stream
            // before the next layer reuses the buffers. K/V belong to each layer.
            #[cfg(feature = "ascend-910b-selective-int8")]
            let mut scratch = LanguageLayerScratch::default();
            #[cfg(feature = "ascend-910b-selective-int8")]
            let mut initialized = 0;
            #[cfg(not(feature = "ascend-910b-selective-int8"))]
            let initialized = 0;
            for (index, layer) in self.weights.language_layers.iter().enumerate() {
                let compute_tail = index + 1 < self.config.language.depth;
                #[cfg(feature = "ascend-910b-selective-int8")]
                if direct_cache {
                    let (output, next_normalized) = self.prefix_layer_into_cache(
                        layer,
                        &hidden,
                        live.unwrap_or(total),
                        attention_normalized.as_ref(),
                        self.weights.language_layers.get(index + 1),
                        cache_rows,
                        packed_values.as_mut().map(|values| &mut values[index]),
                        &mut scratch,
                    )?;
                    hidden = output.hidden;
                    attention_normalized = next_normalized;
                    if let Some(outputs) = layer_outputs.as_mut() {
                        outputs.push(hidden.clone());
                    }
                    keys.push(output.key);
                    values.push(output.value);
                    if let Some((_, split)) = checkpoint
                        .as_mut()
                        .filter(|(cuts, _)| cuts.contains(&(index + 1)))
                    {
                        // Publish padding before the action stream starts reading these layers.
                        if packed_values.is_none() {
                            for (key, value) in keys[initialized..].iter_mut().zip(&mut values[initialized..])
                            {
                                crate::ascend_pi05::backend::ops::init_padded_small_mqa_cache(
                                    self.ctx(), key, value,
                                )?;
                            }
                        }
                        initialized = index + 1;
                        split()?;
                    }
                    continue;
                }
                let output = language_layer_bf16_with_policies(
                    self.ctx(),
                    &self.policies,
                    self.config.language,
                    layer,
                    &hidden,
                    compute_tail,
                    live,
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
            self.finish_prefix_cache(
                keys, values, live.unwrap_or(total), position_offset, packed_values, initialized,
            )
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

        fn denoise_step_with_modulation(
            &self,
            state: &Tensor,
            modulation: &Bf16StepModulation,
            prefix: &Bf16PrefixKvCache,
            dt: f32,
            scratch: &mut ActionLayerScratch,
            mut checkpoint: Option<(&[usize], &mut dyn FnMut(usize) -> Result<()>)>,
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
            let projection = gemm_bf16(self.ctx(), &self.policies, state, &self.weights.action_in)?;
            let bias = self.weights.action_in.bias.as_ref();
            #[cfg(feature = "ascend-910b-selective-int8")]
            let input_norm = match (bias, modulation.attention.first()) {
                (Some(bias), Some(style)) => crate::ascend_pi05::backend::ops::try_action_input_norm(
                    self.ctx(),
                    &projection,
                    bias,
                    style,
                    self.config.rms_norm_eps,
                )?,
                _ => None,
            };
            #[cfg(not(feature = "ascend-910b-selective-int8"))]
            let input_norm = None;
            let (mut hidden, mut attention_normalized) = match input_norm {
                Some((hidden, normalized)) => (hidden, Some(normalized)),
                None => (
                    bias_activation_bf16(self.ctx(), &projection, bias, PointwiseActivation::None)?,
                    None,
                ),
            };
            // Each scratch slot's last reader is queued on this stream before
            // the next layer or Euler step can write the slot again.
            let overlap_layers = checkpoint
                .as_ref()
                .and_then(|(cuts, _)| cuts.last().copied())
                .unwrap_or(0);
            for index in 0..self.config.action_expert.depth {
                let layer = &self.weights.action_layers[index];
                let next_norm_modulation = if index + 1 < self.config.action_expert.depth {
                    &modulation.attention[index + 1]
                } else {
                    &modulation.final_norm
                };
                #[cfg(feature = "ascend-910b-selective-int8")]
                let packed_value = prefix.packed_values.as_ref().map(|values| &values[index]);
                #[cfg(not(feature = "ascend-910b-selective-int8"))]
                let packed_value = None;
                #[cfg(feature = "ascend-910b-selective-int8")]
                let store_dense_value = prefix.store_dense_value;
                #[cfg(not(feature = "ascend-910b-selective-int8"))]
                let store_dense_value = true;
                let output = action_layer_bf16_with_policies(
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
                    true,
                    Some(scratch),
                    index < overlap_layers,
                    packed_value,
                    store_dense_value,
                    self.config.rms_norm_eps,
                    self.config.rope_theta,
                )?;
                hidden = output.hidden;
                attention_normalized = Some(output.next_normalized);
                if let Some((_, split)) = checkpoint
                    .as_mut()
                    .filter(|(cuts, _)| cuts.contains(&(index + 1)))
                {
                    split(index + 1)?;
                }
            }
            let hidden = attention_normalized.ok_or_else(|| {
                Error::Other("π0.5 action expert must contain at least one layer".into())
            })?;
            let velocity = gemm_bf16(
                self.ctx(),
                &self.policies,
                &hidden,
                &self.weights.action_out,
            )?;
            if self.config.denoise_solver == crate::ascend_pi05::DenoiseSolver::Ab2 {
                let velocity = bias_activation_bf16(
                    self.ctx(),
                    &velocity,
                    self.weights.action_out.bias.as_ref(),
                    PointwiseActivation::None,
                )?;
                let (velocity, dt) = scratch.denoise_history.update(
                    self.ctx(),
                    self.config.denoise_solver,
                    velocity,
                    dt,
                )?;
                return euler_update_bf16(self.ctx(), state, &velocity, None, dt);
            }
            euler_update_bf16(
                self.ctx(),
                state,
                &velocity,
                self.weights.action_out.bias.as_ref(),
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
            self.denoise_step_with_modulation(
                state,
                &modulation,
                prefix,
                dt,
                &mut ActionLayerScratch::default(),
                None,
            )
        }
    }

    impl super::super::Blocks for Bf16Blocks {
        type Prefix = Bf16PrefixKvCache;
        type StepModulation = Bf16StepModulation;
        type ActionScratch = ActionLayerScratch;
        fn supports_overlap(&self, tokens: usize) -> bool {
            let cache_rows = self.prefix_cache_rows(tokens);
            cache_rows > tokens + self.config.action_horizon
                && self.prefer_direct_prefix_cache(tokens, cache_rows)
                && self.prefer_packed_prefix_values(tokens, cache_rows)
                && self.static_modulation.is_some()
                && self.config.action_expert.depth == self.config.language.depth
        }

        fn infer_overlapped<'a>(
            &self,
            embedded: &Tensor,
            valid_prefix: Option<usize>,
            noise: &Tensor,
            cuts: &[usize],
            regions: &mut crate::ascend_pi05::backend::CaptureRegions<'a>,
            secondary: &crate::ascend_pi05::backend::CaptureStream,
            secondary_session: &'a crate::ascend_pi05::backend::ExecutionSession,
        ) -> Result<Tensor> {
            let last_cut = cuts[cuts.len() - 1];
            let prefix = self.prefix_forward_impl(
                embedded,
                valid_prefix,
                None,
                Some((cuts, &mut || regions.next_on_current_stream())),
            )?;
            let prefix = Bf16PrefixKvCache {
                store_dense_value: valid_prefix.is_some(),
                ..prefix
            };
            regions.next_on_secondary(secondary, secondary_session)?;
            let modulation = self.static_modulation.as_ref().expect("static modulation");
            let dt = -self.config.flow_start_time / self.config.num_flow_steps as f32;
            let mut scratch = ActionLayerScratch::default();
            let mut state = self.denoise_step_with_modulation(
                noise,
                &modulation[0],
                &prefix,
                dt,
                &mut scratch,
                Some((cuts, &mut |layer| {
                    if layer == last_cut {
                        regions.next_on_primary()
                    } else {
                        regions.next_on_current_stream()
                    }
                })),
            )?;
            for step in &modulation[1..] {
                state = self.denoise_step_with_modulation(
                    &state, step, &prefix, dt, &mut scratch, None,
                )?;
            }
            Ok(state)
        }

        fn update_libero_bucket(&self, text_tokens: usize) -> Result<()> {
            if let Some(bucket) = &self.policies.libero_bucket {
                bucket.update(text_tokens)?;
            }
            Ok(())
        }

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
            #[cfg(feature = "ascend-910b-selective-int8")]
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
        fn step_with_modulation(
            &self,
            state: &Tensor,
            modulation: &Self::StepModulation,
            prefix: &Self::Prefix,
            dt: f32,
            scratch: &mut Self::ActionScratch,
        ) -> Result<Tensor> {
            self.denoise_step_with_modulation(state, modulation, prefix, dt, scratch, None)
        }
    }
}

impl PrepareBlocks for backbone::Bf16Blocks {
    fn backend(&self) -> &std::sync::Arc<crate::ascend_pi05::backend::Context> {
        &self.backend
    }
    fn workspace_requirements(
        &self,
        tokens: usize,
    ) -> apxinf_core::Result<WorkspaceRequirements> {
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
        Ok(WorkspaceRequirements { bytes })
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
