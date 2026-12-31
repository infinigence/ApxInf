//! Native-BF16 π0.5 transformer-layer computation (Ascend NPU).
//!
//! Composes Ascend operators for vision, language prefix, and action layers.

use crate::ascend_pi05::backend::{
    ops::{
        attention as l3_attention, concat_rows as l3_concat_rows, gather as l3_gather,
        adaptive_rms_norm as l3_adaptive_rms_norm, bias_residual as l3_bias_residual,
        bias_residual_layer_norm as l3_bias_residual_layer_norm,
        bias_residual_rms_norm as l3_bias_residual_rms_norm, gemm as l3_gemm,
        gemm_geglu as l3_gemm_geglu,
        gemm::{
            gemm_geglu_weight_nz, gemm_weight_nz, try_action_mlp_weight_nz,
            try_prefix_residual_mlp_weight_nz, try_vision_mlp_weight_nz,
        },
        layer_norm as l3_layer_norm,
        pointwise as l3_pointwise, rms_norm as l3_rms_norm,
        reserve_prefix as l3_reserve_prefix, rope as l3_rope, AttentionArgs, GatherArgs,
        AdaptiveRmsNormArgs, BiasResidualArgs, BiasResidualLayerNormArgs,
        BiasResidualRmsNormArgs, GatherPatchGeometry, GatherSemantic, GemmArgs, GemmGegluArgs,
        LayerNormArgs, PointwiseActivation, PointwiseArgs, PointwiseSemantic, RmsNormArgs,
        RopeArgs, RopeSemantic, WeightVersion,
    },
    Context, DeviceBuffer,
};
use apxinf_core::{DType, Error, Result, Shape, Tensor};

use super::{embed_fixed_prefix, DenoiseHistory, L3Policies, LiberoBucket, PrepareBlocks, WorkspaceRequirements};
use crate::ascend_pi05::{
    weights::Bf16LanguageGateUp, Bf16DeviceActionLayer, Bf16DeviceLanguageLayer,
    Bf16DeviceVisionBlock, Bf16LinearWeights, GemmaVariantConfig,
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

fn adaptive_rms_bf16(
    ctx: &Context,
    input: &Tensor,
    style: &Tensor,
    eps: f32,
) -> Result<Tensor> {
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
    dt: f32,
) -> Result<Tensor> {
    let mut output = ctx.allocate_output(state.shape().clone(), DType::BF16)?;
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

fn gemm_bf16(
    ctx: &Context,
    policies: &L3Policies,
    activation: &Tensor,
    weight: &Tensor,
) -> Result<Tensor> {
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
    let mut args = GemmArgs::new(activation, weight, &mut output);
    args.policy = policies.gemm.clone();
    l3_gemm(ctx, args)?;
    Ok(output)
}

fn project_bf16(
    ctx: &Context,
    policies: &L3Policies,
    activation: &Tensor,
    linear: &Bf16LinearWeights,
    prepacked_rows: usize,
) -> Result<Tensor> {
    if let Some(weight) = linear.nz_weight.as_ref() {
        let dims = weight.logical_shape().dims();
        if activation.shape().dims() == [prepacked_rows, dims[0]] {
            let mut output =
                ctx.allocate_output(Shape::new(vec![prepacked_rows, dims[1]]), DType::BF16)?;
            gemm_weight_nz(ctx, activation, weight, &mut output)?;
            return Ok(output);
        }
    }
    if let Some(weight) = transposed_rhs(linear, activation, prepacked_rows) {
        let mut output =
            ctx.allocate_output(Shape::new(vec![prepacked_rows, weight.shape().dims()[0]]), DType::BF16)?;
        let mut args = GemmArgs::new(activation, weight, &mut output).with_transposed_rhs();
        args.policy = policies.gemm.clone();
        l3_gemm(ctx, args)?;
        return Ok(output);
    }
    gemm_bf16(ctx, policies, activation, &linear.weight)
}

fn transposed_rhs<'a>(
    linear: &'a Bf16LinearWeights,
    input: &Tensor,
    rows: usize,
) -> Option<&'a Tensor> {
    let [actual_rows, input_width] = *input.shape().dims() else {
        return None;
    };
    let weight = linear.transposed_weight.as_ref()?;
    (actual_rows == rows && input_width == weight.shape().dims()[1]).then_some(weight)
}

fn action_geglu_bf16(
    ctx: &Context,
    policies: &L3Policies,
    activation: &Tensor,
    linear: &Bf16LinearWeights,
) -> Result<Tensor> {
    if let Some(weight) = linear.nz_weight.as_ref() {
        let dims = weight.logical_shape().dims();
        if activation.shape().dims() == [50, dims[0]] {
            let mut output =
                ctx.allocate_output(Shape::new(vec![50, dims[1] / 2]), DType::BF16)?;
            gemm_geglu_weight_nz(ctx, activation, weight, &mut output)?;
            return Ok(output);
        }
    }
    gemm_geglu_bf16(ctx, policies, activation, &linear.weight)
}

fn action_mlp_bf16(
    ctx: &Context,
    policies: &L3Policies,
    input: &Tensor,
    weights: &Bf16DeviceActionLayer,
) -> Result<Tensor> {
    if let (Some(gate_up), Some(down)) = (&weights.gate_up.nz_weight, &weights.packed_down) {
        if let Some(output) = try_action_mlp_weight_nz(ctx, input, gate_up, down)? {
            return Ok(output);
        }
    }
    let activated = action_geglu_bf16(ctx, policies, input, &weights.gate_up)?;
    project_bf16(ctx, policies, &activated, &weights.down, 50)
}

fn gemm_geglu_bf16(
    ctx: &Context,
    policies: &L3Policies,
    activation: &Tensor,
    canonical_weight: &Tensor,
) -> Result<Tensor> {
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
    let mut output = ctx.allocate_output(Shape::new(vec![a[0], b[1] / 2]), DType::BF16)?;
    let mut gemm = GemmArgs::new(activation, canonical_weight, &mut output)
        .with_immutable_weight(WeightVersion::new(1));
    gemm.policy = policies.gemm.clone();
    l3_gemm_geglu(ctx, GemmGegluArgs { gemm })?;
    Ok(output)
}

fn mqa_bf16(
    ctx: &Context,
    policies: &L3Policies,
    query: &Tensor,
    key: &Tensor,
    value: &Tensor,
    key_tokens: usize,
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
    let kv_view = |tensor: &Tensor, rows: usize| {
        let bytes = rows
            .checked_mul(kv_heads)
            .and_then(|count| count.checked_mul(q[2]))
            .and_then(|count| count.checked_mul(DType::BF16.size_in_bytes()))
            .ok_or_else(|| Error::Other("PI0.5 BF16 MQA byte-size overflow".into()))?;
        DeviceBuffer::from_tensor(tensor)
            .and_then(|buffer| buffer.view(0, bytes))
            .and_then(|buffer| {
                buffer.as_tensor(Shape::new(vec![1, rows, kv_heads, q[2]]), DType::BF16)
            })
    };
    let query4 = query.reshape(Shape::new(vec![1, q[0], q[1], q[2]]))?;
    let mut output = ctx.allocate_output(query4.shape().clone(), DType::BF16)?;
    if let Some(bucket) = &policies.libero_bucket {
        use crate::ascend_pi05::backend::ops::attention_with_padding_mask;
        if q[0] == 50 {
            let key = kv_view(key, available_tokens)?;
            let value = kv_view(value, available_tokens)?;
            let args = AttentionArgs::new(&query4, &key, &value, &mut output);
            let mqa = policies.mqa_910b.as_ref()
                .ok_or_else(|| Error::Other("PI0.5 LIBERO bucket requires BF16 MQA".into()))?;
            mqa.run_with_prefix_mask(ctx, args, &bucket.valid_prefix)?;
        } else {
            let key = kv_view(key, key_tokens)?;
            let value = kv_view(value, key_tokens)?;
            let args = AttentionArgs::new(&query4, &key, &value, &mut output);
            attention_with_padding_mask(ctx, args, &bucket.prefix_mask)?;
        }
        return output.reshape(query.shape().clone());
    }
    if let Some(mqa) = &policies.mqa_910b {
        let storage_rows = mqa.storage_rows(key_tokens, available_tokens);
        let key_view = kv_view(key, storage_rows)?;
        let value_view = kv_view(value, storage_rows)?;
        let mut args = AttentionArgs::new(&query4, &key_view, &value_view, &mut output);
        args.policy = policies.attention.clone();
        if mqa.matches_with_valid_rows(&args, key_tokens) {
            mqa.run_with_valid_rows(ctx, args, key_tokens)?;
            return output.reshape(query.shape().clone());
        }
    }
    let key = kv_view(key, key_tokens)?;
    let value = kv_view(value, key_tokens)?;
    let mut args = AttentionArgs::new(&query4, &key, &value, &mut output);
    args.policy = policies.attention.clone();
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
    if qkv.dtype() != DType::BF16
        || shape.len() != 2
        || shape[1] != 3 * heads * head_dim
    {
        return Err(Error::Other(
            "PI0.5 BF16 vision QKV shape/dtype mismatch".into(),
        ));
    }
    let output_shape = Shape::new(vec![shape[0], heads, head_dim]);
    let mut q = ctx.allocate_output(output_shape.clone(), DType::BF16)?;
    let mut k = ctx.allocate_output(output_shape.clone(), DType::BF16)?;
    let mut v = ctx.allocate_output(output_shape, DType::BF16)?;
    l3_rope(
        ctx,
        RopeArgs {
            semantic: RopeSemantic::SplitQkvBias,
            qkv,
            bias,
            q: &mut q,
            k: &mut k,
            v: &mut v,
            q_heads: heads,
            kv_heads: heads,
            head_dim,
            theta: 1.0,
            position_offset: 0,
            kv_output_offset: 0,
        },
    )?;
    Ok(QkvTensors { q, k, v })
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
    let mut q = ctx.allocate_output(
        Shape::new(vec![shape[0], q_heads, head_dim]),
        DType::BF16,
    )?;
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
    policies: Option<&L3Policies>,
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
    let mut q = ctx.allocate_output(
        Shape::new(vec![shape[0], q_heads, head_dim]),
        DType::BF16,
    )?;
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
    if let Some(bucket) = policies.and_then(|policies| policies.libero_bucket.as_ref()) {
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
    let qkv = project_bf16(ctx, policies, &normalized, &weights.qkv, 951)?;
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
    let attention = mqa_bf16(ctx, policies, &qkv.q, &qkv.k, &qkv.v, valid_tokens.unwrap_or(tokens))?
        .reshape(vec![tokens, config.num_heads * config.head_dim])?;
    let projected = project_bf16(ctx, policies, &attention, &weights.output, 951)?;
    let packed_projection = match (
        &weights.output.bias,
        &weights.paired_gate_up,
        &weights.down.nz_weight,
    ) {
        (None, Some(gate_up), Some(down)) => try_prefix_residual_mlp_weight_nz(
            ctx, &projected, input, &weights.post_attention_norm_scale, rms_eps, gate_up, down,
        )?,
        _ => None,
    };
    let (residual, projected) = if let Some(packed_projection) = packed_projection {
        packed_projection
    } else {
        let fused = bias_residual_rms_bf16(
            ctx, &projected, weights.output.bias.as_ref(), input,
            &weights.post_attention_norm_scale, rms_eps,
        )?;
        let activated = match &weights.gate_up {
            Bf16LanguageGateUp::Nd(weight) => gemm_geglu_bf16(ctx, policies, &fused.normalized, weight)?,
            Bf16LanguageGateUp::Nz(weight) => {
                let width = weight.logical_shape().dims()[1] / 2;
                let mut output = ctx.allocate_output(Shape::new(vec![tokens, width]), DType::BF16)?;
                gemm_geglu_weight_nz(ctx, &fused.normalized, weight, &mut output)?;
                output
            }
        };
        (fused.hidden, project_bf16(ctx, policies, &activated, &weights.down, 951)?)
    };
    let hidden =
        bias_residual_bf16(ctx, &projected, weights.down.bias.as_ref(), &residual)?;
    Ok(Bf16LanguageLayerOutput {
        hidden,
        key: qkv.key_2d(tokens, config.head_dim)?,
        value: qkv.value_2d(tokens, config.head_dim)?,
    })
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
        rms_eps,
        rope_theta,
    )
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
    rms_eps: f32,
    rope_theta: f32,
) -> Result<Bf16ActionLayerOutput> {
    let normalized = match attention_normalized {
        Some(value) => value.clone(),
        None => adaptive_rms_bf16(ctx, input, attention_modulation, rms_eps)?,
    };
    let qkv = project_bf16(ctx, policies, &normalized, &weights.qkv, 50)?;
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
        Some(policies),
    )?;
    let attention = mqa_bf16(
        ctx,
        policies,
        &q,
        prefix_k,
        prefix_v,
        kv_key_count,
    )?
    .reshape(vec![
        input.shape().dims()[0],
        config.num_heads * config.head_dim,
    ])?;
    let projected = project_bf16(ctx, policies, &attention, &weights.output, 50)?;
    let fused = adaptive_gate_residual_rms_bf16(
        ctx,
        &projected,
        input,
        attention_modulation,
        mlp_modulation,
        rms_eps,
    )?;
    let projected = action_mlp_bf16(ctx, policies, &fused.normalized, weights)?;
    let fused = adaptive_gate_residual_rms_bf16(
        ctx,
        &projected,
        &fused.hidden,
        mlp_modulation,
        next_norm_modulation,
        rms_eps,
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
    let qkv = project_bf16(ctx, policies, &normalized, &weights.qkv, 50)?;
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
    let attention = mqa_bf16(
        ctx,
        policies,
        &q,
        prefix_k,
        prefix_v,
        kv_key_count,
    )?
    .reshape(vec![
        input.shape().dims()[0],
        config.num_heads * config.head_dim,
    ])?;
    let q_post_rope = q.clone();
    let attn_out = attention.clone();
    let projected = project_bf16(ctx, policies, &attention, &weights.output, 50)?;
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
    let activated = action_geglu_bf16(ctx, policies, &fused.normalized, &weights.gate_up)?;
    let geglu_out = activated.clone();
    let projected = project_bf16(ctx, policies, &activated, &weights.down, 50)?;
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
            buffer.as_tensor(
                Shape::new(vec![seq_len, kv_heads, head_dim]),
                DType::BF16,
            )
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
    let projection = gemm_bf16(ctx, policies, patches, &weights.weight)?;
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
    let (projection, residual) = vision_mlp_projection_bf16(
        ctx,
        policies,
        weights,
        input,
        &normalized,
        patches_per_view,
        heads,
        head_dim,
        layer_norm_eps,
    )?;
    bias_residual_bf16(ctx, &projection, weights.fc2.bias.as_ref(), &residual)
}

/// Returns the FC2 projection and its residual so the caller can fuse the
/// residual update with the next LayerNorm.
#[allow(clippy::too_many_arguments)]
fn vision_mlp_projection_bf16(
    ctx: &Context,
    policies: &L3Policies,
    weights: &Bf16DeviceVisionBlock,
    input: &Tensor,
    normalized: &Tensor,
    patches_per_view: usize,
    heads: usize,
    head_dim: usize,
    layer_norm_eps: f32,
) -> Result<(Tensor, Tensor)> {
    let qkv = project_bf16(ctx, policies, normalized, &weights.qkv, 768)?;
    let qkv = split_qkv_bias_bf16(ctx, &qkv, weights.qkv.bias.as_ref(), heads, head_dim)?;
    let attention = mha_bf16(ctx, policies, &qkv.q, &qkv.k, &qkv.v, patches_per_view)?
        .reshape(vec![input.shape().dims()[0], heads * head_dim])?;
    let projection = project_bf16(ctx, policies, &attention, &weights.output, 768)?;
    let fused = bias_residual_layer_bf16(
        ctx,
        &projection,
        weights.output.bias.as_ref(),
        input,
        &weights.norm2.weight,
        &weights.norm2.bias,
        layer_norm_eps,
    )?;
    if let (Some(fc1), Some(bias), Some(fc2)) =
        (&weights.fc1_nz, &weights.fc1.bias, &weights.fc2.nz_weight)
    {
        if let Some(projection) =
            try_vision_mlp_weight_nz(ctx, &fused.normalized, fc1, bias, fc2)?
        {
            return Ok((projection, fused.hidden));
        }
    }
    let activation = match &weights.fc1_nz {
        Some(weight) if fused.normalized.shape().dims() == [768, 1152] => {
            let width = weight.logical_shape().dims()[1];
            let mut output = ctx.allocate_output(Shape::new(vec![768, width]), DType::BF16)?;
            gemm_weight_nz(ctx, &fused.normalized, weight, &mut output)?;
            bias_activation_bf16(
                ctx, &output, weights.fc1.bias.as_ref(), PointwiseActivation::Gelu,
            )?
        }
        _ => {
            let output = gemm_bf16(ctx, policies, &fused.normalized, &weights.fc1.weight)?;
            bias_activation_bf16(
                ctx, &output, weights.fc1.bias.as_ref(), PointwiseActivation::Gelu,
            )?
        }
    };
    let projection = project_bf16(ctx, policies, &activation, &weights.fc2, 768)?;
    Ok((projection, fused.hidden))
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

    pub struct Bf16PrefixKvCache {
        pub keys: Vec<Tensor>,
        pub values: Vec<Tensor>,
        pub tokens: usize,
        /// RoPE position offset for the action expert.
        /// Defaults to `tokens` (total prefix rows) in original mode.
        /// When `valid_prefix_tokens` is provided via `VlaMetadata`, this is
        /// set to that value to align with LeRobot's masked-token semantics.
        pub position_offset: usize,
    }

    pub struct Bf16StepModulation {
        attention: Vec<Tensor>,
        mlp: Vec<Tensor>,
        final_norm: Tensor,
    }

    pub struct Bf16Blocks {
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
            if config.action_horizon == 50
                && config.action_expert.num_heads == 8
                && config.action_expert.num_kv_heads == 1
                && config.action_expert.head_dim == 256
            {
                policies.mqa_910b =
                    crate::ascend_pi05::backend::ops::attention::Bf16Mqa910b::prepare(&backend)?;
            }
            Ok(Self {
                backend,
                config,
                weights,
                policies,
                prefix_padding,
            })
        }

        pub(in crate::ascend_pi05::model) fn calibration_weights(&self) -> &Bf16Weights {
            &self.weights
        }

        fn ctx(&self) -> &Context {
            &self.backend
        }

        pub fn encode_vision_with_dump(
            &self,
            patches: &Tensor,
        ) -> Result<(Tensor, Vec<Tensor>)> {
            let mut layer_outputs = Vec::with_capacity(self.config.vision_depth + 1);
            let output = self.encode_vision_impl(patches, |hidden| layer_outputs.push(hidden.clone()))?;
            Ok((output, layer_outputs))
        }

        fn reserve_prefix_kv(&self, key: &Tensor, value: &Tensor) -> Result<(Tensor, Tensor)> {
            let cache_rows = key.shape().dims()[0] + self.config.action_horizon;
            let config = self.config.action_expert;
            if (config.num_heads, config.num_kv_heads, config.head_dim) == (8, 1, 256) {
                if let Some(mqa) = &self.policies.mqa_910b {
                    if let Some(kv) = mqa.try_reserve_aligned_kv(self.ctx(), key, value, cache_rows)? {
                        return Ok(kv);
                    }
                }
            }
            Ok((
                l3_reserve_prefix(self.ctx(), key, cache_rows)?,
                l3_reserve_prefix(self.ctx(), value, cache_rows)?,
            ))
        }

        pub fn prefix_forward_with_dump(
            &self,
            prefix: &Tensor,
            position_offset: Option<usize>,
        ) -> Result<(Bf16PrefixKvCache, Vec<Tensor>)> {
            let mut hidden = prefix.clone();
            let mut keys = Vec::with_capacity(self.config.language.depth);
            let mut values = Vec::with_capacity(self.config.language.depth);
            let mut layer_outputs = Vec::with_capacity(self.config.language.depth);
            for (index, layer) in self.weights.language_layers.iter().enumerate() {
                let output = language_layer_bf16_with_policies(
                    self.ctx(),
                    &self.policies,
                    self.config.language,
                    layer,
                    &hidden,
                    index + 1 < self.config.language.depth,
                    None,
                    0,
                    self.config.rms_norm_eps,
                    self.config.rope_theta,
                )?;
                hidden = output.hidden;
                layer_outputs.push(hidden.clone());
                let (key, value) = self.reserve_prefix_kv(&output.key, &output.value)?;
                keys.push(key);
                values.push(value);
            }
            let total = prefix.shape().dims()[0];
            Ok((
                Bf16PrefixKvCache {
                    keys,
                    values,
                    tokens: total,
                    position_offset: position_offset.unwrap_or(total),
                },
                layer_outputs,
            ))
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
            let hidden = gemm_bf16(
                self.ctx(),
                &self.policies,
                state,
                &self.weights.action_in.weight,
            )?;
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
                &self.weights.action_out.weight,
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
            let next_state = euler_update_bf16(self.ctx(), state, &velocity, dt)?;
            Ok((next_state, layer_outputs, first_block_internals))
        }

        pub fn encode_vision(&self, patches: &Tensor) -> Result<Tensor> {
            self.encode_vision_impl(patches, |_| {})
        }

        fn encode_vision_impl(
            &self,
            patches: &Tensor,
            mut record_hidden: impl FnMut(&Tensor),
        ) -> Result<Tensor> {
            if patches.dtype() != DType::BF16 {
                return Err(Error::DTypeMismatch {
                    expected: DType::BF16,
                    got: patches.dtype(),
                });
            }
            let hidden = vision_patch_embed_bf16_with_policies(
                self.ctx(),
                &self.policies,
                &self.weights.patch_embedding,
                &self.weights.position_embedding,
                patches,
                self.config.patches_per_view(),
            )?;
            record_hidden(&hidden);
            let layers = &self.weights.vision_layers;
            let post_norm = &self.weights.vision_post_norm;
            let first_norm = layers.first().map_or(post_norm, |layer| &layer.norm1);
            let eps = self.config.layer_norm_eps;
            let normalized = layer_bf16(
                self.ctx(),
                &hidden,
                &first_norm.weight,
                &first_norm.bias,
                eps,
            )?;
            let mut state = ResidualNormTensors { hidden, normalized };
            for (index, layer) in layers.iter().enumerate() {
                let next_norm = layers.get(index + 1).map_or(post_norm, |next| &next.norm1);
                let (projection, residual) = vision_mlp_projection_bf16(
                    self.ctx(),
                    &self.policies,
                    layer,
                    &state.hidden,
                    &state.normalized,
                    self.config.patches_per_view(),
                    self.config.vision_heads,
                    self.config.vision_head_dim,
                    eps,
                )?;
                state = bias_residual_layer_bf16(
                    self.ctx(),
                    &projection,
                    layer.fc2.bias.as_ref(),
                    &residual,
                    &next_norm.weight,
                    &next_norm.bias,
                    eps,
                )?;
                record_hidden(&state.hidden);
            }
            let projected = gemm_bf16(
                self.ctx(),
                &self.policies,
                &state.normalized,
                &self.weights.multimodal_projector.weight,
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
            let mut hidden = prefix.clone();
            let mut keys = Vec::with_capacity(self.config.language.depth);
            let mut values = Vec::with_capacity(self.config.language.depth);
            let total = prefix.shape().dims()[0];
            let valid = if self.config.libero_fixed_prefix && !self.config.libero_single_graph { position_offset } else { None };
            for (index, layer) in self.weights.language_layers.iter().enumerate() {
                let output = language_layer_bf16_with_policies(
                    self.ctx(),
                    &self.policies,
                    self.config.language,
                    layer,
                    &hidden,
                    index + 1 < self.config.language.depth,
                    valid,
                    0,
                    self.config.rms_norm_eps,
                    self.config.rope_theta,
                )?;
                hidden = output.hidden;
                let (key, value) = self.reserve_prefix_kv(&output.key, &output.value)?;
                keys.push(key);
                values.push(value);
            }
            Ok(Bf16PrefixKvCache {
                keys,
                values,
                tokens: valid.unwrap_or(total),
                position_offset: position_offset.unwrap_or(total),
            })
        }

        fn conditioning(&self, time_embedding: &Tensor) -> Result<Tensor> {
            let hidden = gemm_bf16(
                self.ctx(),
                &self.policies,
                time_embedding,
                &self.weights.time_mlp_in.weight,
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
                &self.weights.time_mlp_out.weight,
            )?;
            bias_activation_bf16(
                self.ctx(),
                &output,
                self.weights.time_mlp_out.bias.as_ref(),
                PointwiseActivation::Silu,
            )
        }

        fn modulation(&self, conditioning: &Tensor, weights: &Bf16LinearWeights) -> Result<Tensor> {
            let projected = gemm_bf16(self.ctx(), &self.policies, conditioning, &weights.weight)?;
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
            let hidden = gemm_bf16(
                self.ctx(),
                &self.policies,
                state,
                &self.weights.action_in.weight,
            )?;
            let mut hidden = bias_activation_bf16(
                self.ctx(),
                &hidden,
                self.weights.action_in.bias.as_ref(),
                PointwiseActivation::None,
            )?;
            let mut attention_normalized = None;
            for index in 0..self.config.action_expert.depth {
                let layer = &self.weights.action_layers[index];
                let next_norm_modulation = if index + 1 < self.config.action_expert.depth {
                    &modulation.attention[index + 1]
                } else {
                    &modulation.final_norm
                };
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
                    self.config.rms_norm_eps,
                    self.config.rope_theta,
                )?;
                hidden = output.hidden;
                attention_normalized = Some(output.next_normalized);
            }
            let hidden = attention_normalized.ok_or_else(|| {
                Error::Other("π0.5 action expert must contain at least one layer".into())
            })?;
            let velocity = gemm_bf16(
                self.ctx(),
                &self.policies,
                &hidden,
                &self.weights.action_out.weight,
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
            euler_update_bf16(self.ctx(), state, &velocity, dt)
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
                state, &modulation, prefix, dt, &mut DenoiseHistory::default(),
            )
        }
    }

    impl super::super::Blocks for Bf16Blocks {
        type Prefix = Bf16PrefixKvCache;
        type StepModulation = Bf16StepModulation;
        type ActionScratch = DenoiseHistory;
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
        fn embed_prefix(&self, vision: &Tensor, ids: &DeviceBuffer, count: usize) -> Result<Tensor> {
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
            self.prefix_forward(input, position_offset)
        }
        fn prepare_modulation(&self, embeddings: &[Tensor]) -> Result<Vec<Self::StepModulation>> {
            self.prepare_all_modulation(embeddings)
        }
        fn load_modulation(
            &self,
            embeddings: &[Tensor],
        ) -> Result<Option<Vec<Self::StepModulation>>> {
            self.prepare_modulation(embeddings).map(Some)
        }
        fn eager_modulation(
            &self,
            embeddings: &[Tensor],
        ) -> Result<Option<Vec<Self::StepModulation>>> {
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
            self.denoise_step_with_modulation(state, modulation, prefix, dt, scratch)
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
        let base = self
            .config
            .cuda_graph_workspace_bytes_bf16(tokens)
            .unwrap_or(512 * 1024 * 1024);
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
