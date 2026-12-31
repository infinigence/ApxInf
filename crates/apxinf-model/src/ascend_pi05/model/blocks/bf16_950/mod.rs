//! BF16 blocks for PI0.5 (Ascend).
//!
//! The residual+norm helpers use fused aclnn ops so the op distribution matches
//! the torch_npu execution plan:
//!
//! - "aclnnInplaceAddRmsNorm" (1 op) replaces "aclnnInplaceAdd" +
//!   "aclnnAddRmsNorm" (2 ops) in the post-attention / post-MLP path.
//! - "aclnnAddLayerNorm" (1 op) replaces "aclnnAdd" + "aclnnLayerNorm"
//!   (2 ops) in the vision-encoder residual path.
//!
//! Every other op (attention, rope, split, pointwise silu/mul, gemm, geglu)
//! runs through the common L3 op layer.

use crate::ascend_pi05::backend::{
    ops::{
        attention as l3_attention, concat_rows as l3_concat_rows, gather as l3_gather,
        adaptive_rms_norm as l3_adaptive_rms_norm, bias_residual as l3_bias_residual,
        add_layer_norm as l3_add_layer_norm,
        bias_residual_layer_norm as l3_bias_residual_layer_norm,
        inplace_add_rms_norm_zero_copy as l3_inplace_add_rms_norm_zero_copy,
        bias_residual_rms_norm as l3_bias_residual_rms_norm, gemm as l3_gemm,
        gemm_bias as l3_gemm_bias, gemm_bias_gelu as l3_gemm_bias_gelu,
        gemm_geglu as l3_gemm_geglu, layer_norm as l3_layer_norm,
        pointwise as l3_pointwise, rms_norm as l3_rms_norm,
        reserve_prefix as l3_reserve_prefix, rope as l3_rope, AttentionArgs, GatherArgs,
        AdaptiveRmsNormArgs, AddLayerNormArgs, BiasResidualArgs, BiasResidualLayerNormArgs,
        BiasResidualRmsNormArgs, GatherPatchGeometry, GatherSemantic,
        GemmArgs, GemmBiasArgs, GemmBiasGeluArgs, GemmGegluArgs, LayerNormArgs, PointwiseActivation,
        PointwiseArgs, PointwiseSemantic, RmsNormArgs, RopeArgs, RopeSemantic, WeightVersion,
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
    /// Full `[prefix+horizon, kv_width]` persistent cache when the caller
    /// supplied one; already holds the prefix K/V rows written in place.
    pub cache_key: Option<Tensor>,
    pub cache_value: Option<Tensor>,
    /// Residual+norm for the next layer, produced by one AddRmsNorm.
    pub next_normalized: Option<Tensor>,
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

/// Deferred post-MLP residual + LayerNorm for a vision layer: computed by the
/// next layer's fused QKV kernel prologue instead of a standalone
/// aclnnAddLayerNorm launch.
struct VisionPendingNorm {
    projection: Tensor,
    proj_bias: Tensor,
    residual: Tensor,
    norm_weight: Tensor,
    norm_bias: Tensor,
}

struct VisionLayerOutput {
    hidden: Option<Tensor>,
    normalized: Option<Tensor>,
    pending_norm: Option<VisionPendingNorm>,
}

fn rms_bf16(ctx: &Context, input: &Tensor, weight: &Tensor, eps: f32) -> Result<Tensor> {
    let mut output = ctx.allocate_output(input.shape().clone(), DType::BF16)?;
    l3_rms_norm(ctx, RmsNormArgs::new(input, weight, &mut output, eps))?;
    Ok(output)
}

/// Extract raw device pointer from a tensor (for direct aclnn FFI calls).
fn device_ptr_2d(tensor: &Tensor) -> usize {
    match tensor.storage() {
        apxinf_core::Storage::Gpu { handle, .. } => handle.ptr(),
        _ => 0,
    }
}

/// Element-wise mul: `out = a * b` via `aclnnMul`.
/// Matches torch_npu graph `Mul` op for gate multiplication.
fn mul_bf16(ctx: &Context, a: &Tensor, b: &Tensor) -> Result<Tensor> {
    let out = ctx.allocate_output(a.shape().clone(), DType::BF16)?;
    let b_shape = b.shape();
    let b_reshaped = if b_shape.dims().len() == 1 && a.shape().dims().len() == 2 {
        b.reshape(Shape::new(vec![1, b_shape.dims()[0]]))?
    } else {
        b.clone()
    };
    crate::ascend_pi05::backend::ops::aclnn_mul(
        device_ptr_2d(a),
        device_ptr_2d(&b_reshaped),
        device_ptr_2d(&out),
        a.shape(),
        b_reshaped.shape(),
        DType::BF16,
        ctx.raw_stream(),
    )?;
    Ok(out)
}

/// Gelu (tanh approximation): `out = gelu(input)` via `aclnnGelu`.
/// Matches torch_npu graph `Gelu` op for MLP activation.
fn gelu_bf16(ctx: &Context, input: &Tensor) -> Result<Tensor> {
    let out = ctx.allocate_output(input.shape().clone(), DType::BF16)?;
    crate::ascend_pi05::backend::ops::aclnn_gelu(
        device_ptr_2d(input),
        device_ptr_2d(&out),
        input.shape(),
        DType::BF16,
        ctx.raw_stream(),
    )?;
    Ok(out)
}

/// Element-wise add: `out = a + alpha * b` via `aclnnAdd`.
/// Matches torch_npu graph `Add` op for residual addition.
fn add_bf16(ctx: &Context, a: &Tensor, b: &Tensor) -> Result<Tensor> {
    let out = ctx.allocate_output(a.shape().clone(), DType::BF16)?;
    crate::ascend_pi05::backend::ops::aclnn_add(
        device_ptr_2d(a),
        device_ptr_2d(b),
        device_ptr_2d(&out),
        a.shape(),
        b.shape(),
        1.0,
        DType::BF16,
        ctx.raw_stream(),
    )?;
    Ok(out)
}

/// Scalar mul: `out = input * scalar` via `aclnnMuls`.
/// Matches torch_npu graph `Muls` op for velocity * dt in euler update.
fn muls_bf16(ctx: &Context, input: &Tensor, scalar: f32) -> Result<Tensor> {
    let out = ctx.allocate_output(input.shape().clone(), DType::BF16)?;
    crate::ascend_pi05::backend::ops::aclnn_muls_with(
        device_ptr_2d(input),
        device_ptr_2d(&out),
        input.shape(),
        || scalar,
        DType::BF16,
        ctx.raw_stream(),
    )?;
    Ok(out)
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
    // `state + dt * velocity` in one `aclnnAdd` launch.
    //
    // The two-launch form (Muls(velocity, dt) then Add(state, scaled)) rounds
    // `velocity * dt` to bf16 before the add. Here one op applies the bf16
    // product of `velocity` and `dt` and adds it to `state` with a single
    // rounding, which is at least as accurate. The scalar is bound on every
    // call (see `aclnn_add_scaled`), so a recorded op carries its value.
    let out = ctx.allocate_output(state.shape().clone(), DType::BF16)?;
    crate::ascend_pi05::backend::ops::aclnn_add_scaled(
        device_ptr_2d(state),
        device_ptr_2d(&out),
        state.shape(),
        || dt,
        device_ptr_2d(velocity),
        velocity.shape(),
        DType::BF16,
        ctx.raw_stream(),
    )?;
    Ok(out)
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
    #[cfg(feature = "ascend-950-bf16")]
    if a == [50, 2048]
        && b == [2048, 1024]
        && crate::ascend_pi05::backend::ops::action_output_950(
            ctx, activation, weight, &mut output,
        )?
    {
        return Ok(output);
    }
    #[cfg(feature = "ascend-950-bf16")]
    if a == [951, 2048]
        && b == [2048, 2048]
        && crate::ascend_pi05::backend::ops::language_out_950(
            ctx, activation, weight, &mut output,
        )?
    {
        return Ok(output);
    }
    let mut args = GemmArgs::new(activation, weight, &mut output);
    // The action-expert output projection `[50,2048] @ [2048,1024]` is an
    // immutable weight; marking it immutable lets the 950 GEMM path pack it to
    // NZ once during warmup and reuse the packed descriptor on every replay.
    // Expert output (`[2048,1024]`) and both vision MLP projections
    // (`[1152,4304]` FC1, `[4304,1152]` FC2) are immutable. Marking them lets
    // the 950 GEMM path pack them to NZ once during warmup and reuse the packed
    // descriptor on every replay. Round 0011 measured the vision pair ~0.1 ms
    // faster per inference with no numerics change.
    if b == [2048, 1024] || b == [1152, 4304] || b == [4304, 1152] {
        args = args.with_immutable_weight(WeightVersion::new(1));
    }
    args.policy = policies.gemm.clone();
    // Bias/activation-free GEMMs run faster through MatMulV3 (`aclnnMm`) than
    // through the FusedMatMul common kernel on this 950PR: the expert down and
    // output projections and the LM down projection all measured lower kernel
    // time with no change in BF16 accumulation. Keep fused lanes where bias or
    // activation is actually consumed (`gemm_bias`, `gemm_geglu`).
    args.policy.impl_preference = crate::ascend_pi05::backend::ops::GemmImpl::AclnnMatmul;
    l3_gemm(ctx, args)?;
    Ok(output)
}

/// Plain GEMM forced through `aclnnMatmul` (MatMulV3), regardless of
/// `policies.gemm`. Used by the batched fold gemms (M = num_flow_steps) where
/// `aclnnFusedMatmul` measured only 13-22% MAC utilization vs 94% for the
/// `aclnnMatmul` path on comparable shapes. Pure matmul — no bias/activation
/// fusion — so the numerics are the same BF16 matmul as `gemm_bf16`
/// (bitwise-verified against the FusedMatmul path where applicable).
fn gemm_bf16_matmul(
    ctx: &Context,
    policies: &L3Policies,
    activation: &Tensor,
    weight: &Tensor,
) -> Result<Tensor> {
    let a = activation.shape().dims();
    let b = weight.shape().dims();
    // The FP8 recipes reach this fold with quantized weights; the forced
    // MatMulV3 shortcut only applies to a plain BF16 weight, so defer to the
    // general path (which owns the W8A8/FP8 epilogues) otherwise.
    if weight.dtype() != DType::BF16 && a.len() == 2 && b.len() == 2 && a[1] == b[1] {
        return gemm_bf16(ctx, policies, activation, weight);
    }
    if activation.dtype() != DType::BF16
        || weight.dtype() != DType::BF16
        || a.len() != 2
        || b.len() != 2
        || a[1] != b[0]
    {
        return Err(Error::Other(format!(
            "PI0.5 BF16 GEMM(MatMulV3) shape/dtype mismatch: {} {a:?} @ {} {b:?}",
            activation.dtype(),
            weight.dtype()
        )));
    }
    let mut output = ctx.allocate_output(Shape::new(vec![a[0], b[1]]), DType::BF16)?;
    let mut args = GemmArgs::new(activation, weight, &mut output);
    // Force the MatMulV3 implementation for this call regardless of policy.
    args.policy.impl_preference = crate::ascend_pi05::backend::ops::GemmImpl::AclnnMatmul;
    l3_gemm(ctx, args)?;
    Ok(output)
}

/// Fused GEMM + bias: `out = activation @ weight + bias`.
///
/// Under `AclnnFusedMatmul` policy, bias is fused into the matmul kernel
/// (1 launch instead of matmul + aclnnAdd). Falls back to 2-launch
/// `aclnnMatmul + aclnnAdd` under `AclnnMatmul` policy.
fn gemm_bias_bf16(
    ctx: &Context,
    policies: &L3Policies,
    activation: &Tensor,
    weight: &Tensor,
    bias: &Tensor,
) -> Result<Tensor> {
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
    let mut gemm = GemmArgs::new(activation, weight, &mut output);
    // Vision FC1 `[1152,4304]` is immutable; the 950 path packs it to NZ once
    // during warmup and folds the bias into the `aclnnAddmmWeightNz` epilogue.
    if b == [1152, 4304] {
        gemm = gemm.with_immutable_weight(WeightVersion::new(1));
    }
    gemm.policy = policies.gemm.clone();
    l3_gemm_bias(ctx, GemmBiasArgs { gemm, bias })?;
    Ok(output)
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
    l3_gemm_geglu(ctx, GemmGegluArgs { gemm, bias: None })?;
    Ok(output)
}

/// Fused GEMM + GeGLU with a concatenated gate/up projection bias.
///
/// `canonical_weight` columns are `[up | gate]` and `bias` is the matching
/// `[up_bias | gate_bias]`, so one fused launch computes
/// `gelu(normed @ gate + gate_bias) * (normed @ up + up_bias)`: the exact
/// math of the two `gemm_bias` calls plus `gelu` + `mul`, with the bias fused
/// into the matmul and both halves sharing one kernel.
fn gemm_geglu_bias_bf16(
    ctx: &Context,
    policies: &L3Policies,
    activation: &Tensor,
    canonical_weight: &Tensor,
    bias: &Tensor,
) -> Result<Tensor> {
    let a = activation.shape().dims();
    let b = canonical_weight.shape().dims();
    if activation.dtype() != DType::BF16
        || canonical_weight.dtype() != DType::BF16
        || bias.dtype() != DType::BF16
        || a.len() != 2
        || b.len() != 2
        || a[1] != b[0]
        || b[1] % 2 != 0
        || bias.shape().numel() != b[1]
    {
        return Err(Error::Other(format!(
            "PI0.5 BF16 GEMM+GeGLU+bias shape/dtype mismatch: {} {a:?} @ {} {b:?} + {} {:?}",
            activation.dtype(),
            canonical_weight.dtype(),
            bias.dtype(),
            bias.shape().dims()
        )));
    }
    let mut output = ctx.allocate_output(Shape::new(vec![a[0], b[1] / 2]), DType::BF16)?;
    let mut gemm = GemmArgs::new(activation, canonical_weight, &mut output)
        .with_immutable_weight(WeightVersion::new(1));
    gemm.policy = policies.gemm.clone();
    l3_gemm_geglu(ctx, GemmGegluArgs { gemm, bias: Some(bias) })?;
    Ok(output)
}

/// Fused GEMM + bias + GELU for the three-view vision FC1 lane.
fn gemm_bias_gelu_bf16(
    ctx: &Context,
    policies: &L3Policies,
    activation: &Tensor,
    weight: &Tensor,
    bias: &Tensor,
) -> Result<Tensor> {
    let a = activation.shape().dims();
    let b = weight.shape().dims();
    if activation.dtype() != DType::BF16
        || weight.dtype() != DType::BF16
        || bias.dtype() != DType::BF16
        || a.len() != 2
        || b.len() != 2
        || a[1] != b[0]
        || bias.shape().numel() != b[1]
    {
        return Err(Error::Other(format!(
            "PI0.5 BF16 GEMM+bias+GELU shape/dtype mismatch: {} {a:?} @ {} {b:?} + {} {:?}",
            activation.dtype(),
            weight.dtype(),
            bias.dtype(),
            bias.shape().dims()
        )));
    }
    let mut output = ctx.allocate_output(Shape::new(vec![a[0], b[1]]), DType::BF16)?;
    let mut gemm = GemmArgs::new(activation, weight, &mut output);
    gemm.policy = policies.gemm.clone();
    l3_gemm_bias_gelu(ctx, GemmBiasGeluArgs { gemm, bias })?;
    Ok(output)
}

fn mqa_bf16(
    ctx: &Context,
    policies: &L3Policies,
    query: &Tensor,
    key: &Tensor,
    value: &Tensor,
    key_tokens: usize,
    pre_scaled: bool,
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
    let kv_elements = key_tokens
        .checked_mul(kv_heads)
        .and_then(|count| count.checked_mul(q[2]))
        .ok_or_else(|| Error::Other("PI0.5 BF16 MQA size overflow".into()))?;
    let kv_bytes = kv_elements
        .checked_mul(DType::BF16.size_in_bytes())
        .ok_or_else(|| Error::Other("PI0.5 BF16 MQA byte-size overflow".into()))?;
    let key = DeviceBuffer::from_tensor(key)
        .and_then(|buffer| buffer.view(0, kv_bytes))
        .and_then(|buffer| {
            buffer.as_tensor(
                Shape::new(vec![1, key_tokens, kv_heads, q[2]]),
                DType::BF16,
            )
        })
        .map_err(|e| Error::Other(format!("MQA key view: {e}")))?;
    let value = DeviceBuffer::from_tensor(value)
        .and_then(|buffer| buffer.view(0, kv_bytes))
        .and_then(|buffer| {
            buffer.as_tensor(
                Shape::new(vec![1, key_tokens, kv_heads, q[2]]),
                DType::BF16,
            )
        })
        .map_err(|e| Error::Other(format!("MQA value view: {e}")))?;
    let query4 = query.reshape(Shape::new(vec![1, q[0], q[1], q[2]]))?;
    let mut output = ctx.allocate_output(query4.shape().clone(), DType::BF16)?;
    let mut args = AttentionArgs::new(&query4, &key, &value, &mut output);
    args.pre_scaled = pre_scaled;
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
    // A2 (iter8) tried binding q/k/v as zero-copy QKV views to drop the 3
    // split copies — it corrupted numerics + caused kernel timeouts under RI
    // capture, so the independent-buffer + aclnnSlice path is restored.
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
    // Restored: independent q/k/v buffers filled via aclnnSlice (A2 views were
    // numerically corrupt + caused kernel timeouts under RI capture).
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
    // Restored: independent q buffer; k/v via aclnnSlice into the persistent
    // cache at cache_offset (A2 views were numerically corrupt under RI capture).
    let mut q = ctx.allocate_output(
        Shape::new(vec![shape[0], q_heads, head_dim]),
        DType::BF16,
    )?;
    let mut key_cache = key_cache.clone();
    let mut value_cache = value_cache.clone();
    l3_rope(
        ctx,
        RopeArgs {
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
        },
    )?;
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

/// Unfused bias + residual + RMS norm (fallback path).
///
/// The fused path uses `gemm_bias_bf16` + `inplace_add_rms_bf16` instead.
/// Kept as a fallback for callers where bias cannot be fused into the GEMM
/// (e.g. when the projection comes from a non-GEMM source).
#[allow(dead_code)]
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

/// Gated residual + RMS norm in one launch when the native 950 kernel covers
/// the `[rows,1024]` BF16 shape; otherwise the exact two-launch fallback
/// (`aclnnMul` + `aclnnInplaceAddRmsNorm`).
fn gate_residual_rms_bf16(
    ctx: &Context,
    projection: &Tensor,
    gate: &Tensor,
    residual: &Tensor,
    weight: &Tensor,
    eps: f32,
) -> Result<ResidualNormTensors> {
    let mut hidden = ctx.allocate_output(projection.shape().clone(), DType::BF16)?;
    let mut normalized = ctx.allocate_output(projection.shape().clone(), DType::BF16)?;
    let fused = crate::ascend_pi05::backend::ops::try_gate_residual_rms_norm(
        ctx,
        projection,
        residual,
        gate,
        weight,
        &hidden,
        &normalized,
        eps,
    )?;
    if fused {
        return Ok(ResidualNormTensors { hidden, normalized });
    }
    let gated = mul_bf16(ctx, projection, gate)?;
    inplace_add_rms_bf16(ctx, gated, residual, weight, eps)
}

/// Fused residual + RMS norm via `aclnnInplaceAddRmsNorm`.
///
/// `projection_with_bias` is modified in place: `projection_with_bias += residual`.
/// Then `normalized = rms_norm(projection_with_bias, weight)`.
///
/// Replaces the 2-op path (`aclnnAddRmsNorm` which already fused add+norm
/// but needs a separate bias-add before it) when used together with
/// `gemm_bias_bf16`: `gemm_bias` (1 op, bias fused into matmul) +
/// `inplace_add_rms_bf16` (1 op) = 2 ops total, vs the original 3 ops
/// (matmul + inplace_add bias + AddRmsNorm).
///
/// Zero-copy variant: `projection_with_bias` becomes `normalized` (x1Ref is
/// overwritten in place by the operator), and `residual` becomes `hidden`
/// (x2Ref is overwritten with the residual sum). No `aclnnInplaceCopy` (d2d)
/// ops are emitted — saves ~754 d2d ops per inference vs the legacy wrapper.
///
/// Callers MUST NOT read `residual` after this call (its device memory is
/// overwritten). All current call sites satisfy this: `residual` is either
/// `input` (last use) or `&fused.hidden` (moved into the new `fused`).
fn inplace_add_rms_bf16(
    ctx: &Context,
    projection_with_bias: Tensor,
    residual: &Tensor,
    weight: &Tensor,
    eps: f32,
) -> Result<ResidualNormTensors> {
    // x2 clone is zero-copy (Arc refcount on GpuStorageHandle).
    let x2_owned = residual.clone();
    let (normalized, hidden) = l3_inplace_add_rms_norm_zero_copy(
        ctx,
        projection_with_bias,
        x2_owned,
        weight,
        eps,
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
    // Fused path: hidden = projection + projection_bias + residual via the
    // existing bias_residual helper, then layer_norm. The aclnnAddLayerNorm
    // fusion is not applicable here because bias_residual already performed
    // the add; a separate layer_norm op is correct and graph-safe.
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

/// Fused add + layer norm via `aclnnAddLayerNorm`.
///
/// `hidden = projection + residual; normalized = layer_norm(hidden, weight, bias)`.
/// Single op (1 kernel launch) replaces the 3-op `bias_residual_layer_bf16`
/// (add + inplace_add + layer_norm). Requires projection bias to be fused
/// into the upstream GEMM via `gemm_bias_bf16`.
fn add_layer_norm_bf16(
    ctx: &Context,
    projection: &Tensor,
    residual: &Tensor,
    norm_weight: &Tensor,
    norm_bias: &Tensor,
    eps: f32,
) -> Result<ResidualNormTensors> {
    let mut hidden = ctx.allocate_output(projection.shape().clone(), DType::BF16)?;
    let mut normalized = ctx.allocate_output(projection.shape().clone(), DType::BF16)?;
    l3_add_layer_norm(
        ctx,
        AddLayerNormArgs {
            x1: projection,
            x2: residual,
            weight: norm_weight,
            bias: norm_bias,
            norm_bias: None,
            normalized: &mut normalized,
            hidden: Some(&mut hidden),
            eps,
        },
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
        None,
        None,
        compute_tail,
        position_offset,
        rms_eps,
        rope_theta,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
fn language_layer_bf16_with_policies(
    ctx: &Context,
    policies: &L3Policies,
    config: GemmaVariantConfig,
    weights: &Bf16DeviceLanguageLayer,
    input: &Tensor,
    input_normalized: Option<&Tensor>,
    next_norm_scale: Option<&Tensor>,
    compute_tail: bool,
    position_offset: usize,
    rms_eps: f32,
    rope_theta: f32,
    kv_cache: Option<(&Tensor, &Tensor)>,
) -> Result<Bf16LanguageLayerOutput> {
    let normalized_owned;
    let normalized = match input_normalized {
        Some(n) => n,
        None => {
            normalized_owned = rms_bf16(ctx, input, &weights.input_norm_scale, rms_eps)?;
            &normalized_owned
        }
    };
    let tokens = input.shape().dims()[0];
    let (qkv, cache_key, cache_value) = match kv_cache {
        Some((key_cache, value_cache)) => {
            let mut fused_q = None;
            #[cfg(feature = "ascend-950-bf16")]
            if weights.qkv.bias.is_none()
                && tokens == 951
                && config.num_heads == 8
                && config.num_kv_heads == 1
                && config.head_dim == 256
                && position_offset == 0
            {
                let mut q_out = ctx.allocate_output(
                    Shape::new(vec![tokens, config.num_heads, config.head_dim]),
                    DType::BF16,
                )?;
                if crate::ascend_pi05::backend::ops::try_lm_qkv_rope(
                    ctx,
                    normalized,
                    &weights.qkv.weight,
                    None,
                    &q_out,
                    key_cache,
                    value_cache,
                    config.num_heads,
                    config.num_kv_heads,
                    config.head_dim,
                    rope_theta,
                    position_offset,
                )? {
                    fused_q = Some(q_out);
                }
            }
            // Non-fused fallback: GEMM then split QKV + RoPE, writing K/V
            // straight into the persistent `[prefix+horizon]` cache at row 0.
            let q = match fused_q {
                Some(q) => q,
                None => {
                    let qkv_tmp = gemm_bf16(ctx, policies, normalized, &weights.qkv.weight)?;
                    split_qkv_rope_into_cache_bf16(
                        ctx,
                        &qkv_tmp,
                        weights.qkv.bias.as_ref(),
                        config.num_heads,
                        config.num_kv_heads,
                        config.head_dim,
                        rope_theta,
                        position_offset,
                        key_cache,
                        value_cache,
                        0,
                    )?
                }
            };
            let k = slice_kv_rows_bf16(
                key_cache,
                0,
                tokens,
                config.num_kv_heads,
                config.head_dim,
            )?;
            let v = slice_kv_rows_bf16(
                value_cache,
                0,
                tokens,
                config.num_kv_heads,
                config.head_dim,
            )?;
            (
                QkvTensors { q, k, v },
                Some(key_cache.clone()),
                Some(value_cache.clone()),
            )
        }
        None => {
            let qkv_tmp = gemm_bf16(ctx, policies, normalized, &weights.qkv.weight)?;
            (
                split_qkv_rope_bf16(
                    ctx,
                    &qkv_tmp,
                    weights.qkv.bias.as_ref(),
                    config.num_heads,
                    config.num_kv_heads,
                    config.head_dim,
                    rope_theta,
                    position_offset,
                )?,
                None,
                None,
            )
        }
    };
    if !compute_tail {
        return Ok(Bf16LanguageLayerOutput {
            hidden: input.clone(),
            key: qkv.key_2d(tokens, config.head_dim)?,
            value: qkv.value_2d(tokens, config.head_dim)?,
            cache_key,
            cache_value,
            next_normalized: None,
        });
    }
    let attention = mqa_bf16(ctx, policies, &qkv.q, &qkv.k, &qkv.v, tokens, false)?
        .reshape(vec![tokens, config.num_heads * config.head_dim])?;
    // Fused path: gemm_bias (1 op, bias fused into matmul) +
    // inplace_add_rms (1 op) = 2 ops vs original 3 ops
    // (matmul + inplace_add bias + AddRmsNorm).
    let projected = match weights.output.bias.as_ref() {
        Some(bias) => gemm_bias_bf16(ctx, policies, &attention, &weights.output.weight, bias)?,
        None => gemm_bf16(ctx, policies, &attention, &weights.output.weight)?,
    };
    let fused = inplace_add_rms_bf16(
        ctx,
        projected,
        input,
        &weights.post_attention_norm_scale,
        rms_eps,
    )?;
    let activated = gemm_geglu_bf16(ctx, policies, &fused.normalized, &weights.gate_up.weight)?;
    // Fused path: gemm_bias (1 op) + bias_residual without bias (1 op,
    // just residual add) = 2 ops vs original 3 ops (matmul + bias add +
    // residual add). The down projection bias is fused into gemm_bias; the
    // residual add is a plain aclnnAdd (no norm here).
    let mut fused_down: Option<Tensor> = None;
    if weights.down.bias.is_none()
        && activated.shape().dims() == [951, 16384]
        && weights.down.weight.shape().dims() == [16384, 2048]
    {
        let mut down_out = ctx.allocate_output(Shape::new(vec![951, 2048]), DType::BF16)?;
        if crate::ascend_pi05::backend::ops::lm_down_950(
            ctx,
            &activated,
            &weights.down.weight,
            &mut down_out,
        )? {
            fused_down = Some(down_out);
        }
    }
    let projected = match (fused_down, weights.down.bias.as_ref()) {
        (Some(out), _) => out,
        (None, Some(bias)) => gemm_bias_bf16(ctx, policies, &activated, &weights.down.weight, bias)?,
        (None, None) => gemm_bf16(ctx, policies, &activated, &weights.down.weight)?,
    };
    let (hidden, next_normalized) = match next_norm_scale {
        Some(weight) => {
            let next = bias_residual_rms_bf16(ctx, &projected, None, &fused.hidden, weight, rms_eps)?;
            (next.hidden, Some(next.normalized))
        }
        None => (bias_residual_bf16(ctx, &projected, None, &fused.hidden)?, None),
    };
    Ok(Bf16LanguageLayerOutput {
        hidden,
        key: qkv.key_2d(tokens, config.head_dim)?,
        value: qkv.value_2d(tokens, config.head_dim)?,
        cache_key,
        cache_value,
        next_normalized,
    })
}

#[allow(clippy::too_many_arguments)]
pub fn action_layer_bf16(
    ctx: &Context,
    config: GemmaVariantConfig,
    weights: &Bf16DeviceActionLayer,
    input: &Tensor,
    attention_normalized: Option<&Tensor>,
    attention_scale_weight: &Tensor,
    attention_gate: &Tensor,
    post_attention_scale_weight: &Tensor,
    mlp_gate: &Tensor,
    next_scale_weight: &Tensor,
    qkv_bias: &Tensor,
    gate_proj_bias: &Tensor,
    up_proj_bias: &Tensor,
    gateup_proj_bias: &Tensor,
    gate_weight: &Tensor,
    up_weight: &Tensor,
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
        attention_scale_weight,
        attention_gate,
        post_attention_scale_weight,
        mlp_gate,
        next_scale_weight,
        qkv_bias,
        gate_proj_bias,
        up_proj_bias,
        gateup_proj_bias,
        gate_weight,
        up_weight,
        prefix_k,
        prefix_v,
        position_offset,
        kv_cache_offset,
        kv_key_count,
        rms_eps,
        rope_theta,
    )
}

/// Action layer matching torch_npu 31ms graph op sequence:
/// 1. RmsNorm(x, scale_weight) — first block only; later blocks reuse
///    previous block's InplaceAddRmsNorm normalized output
/// 2. MatMul(QKV) + bias (shift folded)
/// 3. SplitV → ApplyRotaryPosEmb → FAS (cross-attn)
/// 4. MatMul(output proj)
/// 5. Mul(attn_out, gate) — _gated_residual
/// 6. InplaceAddRmsNorm(scaled, residual, post_scale_weight) → hidden + normed
/// 7. MatMul(gate_proj) + bias → Gelu → MatMul(up_proj) + bias → Mul(gelu, up)
/// 8. MatMul(down_proj)
/// 9. Mul(mlp_out, gate) — _gated_residual
/// 10. InplaceAddRmsNorm(scaled, residual, next_scale_weight) → hidden + next_normed
#[allow(clippy::too_many_arguments)]
fn action_layer_bf16_with_policies(
    ctx: &Context,
    policies: &L3Policies,
    config: GemmaVariantConfig,
    weights: &Bf16DeviceActionLayer,
    input: &Tensor,
    attention_normalized: Option<&Tensor>,
    attention_scale_weight: &Tensor,
    attention_gate: &Tensor,
    post_attention_scale_weight: &Tensor,
    mlp_gate: &Tensor,
    next_scale_weight: &Tensor,
    qkv_bias: &Tensor,
    gate_proj_bias: &Tensor,
    up_proj_bias: &Tensor,
    gateup_proj_bias: &Tensor,
    gate_weight: &Tensor,
    up_weight: &Tensor,
    prefix_k: &Tensor,
    prefix_v: &Tensor,
    position_offset: usize,
    kv_cache_offset: usize,
    kv_key_count: usize,
    rms_eps: f32,
    rope_theta: f32,
) -> Result<Bf16ActionLayerOutput> {
    // 1. Pre-attn norm: RmsNorm(x, scale_weight=1+scale)
    //    For first block: RmsNorm(input, attention_scale_weight)
    //    For later blocks: attention_normalized is already the normed output
    let normalized = match attention_normalized {
        Some(value) => value.clone(),
        None => rms_bf16(ctx, input, attention_scale_weight, rms_eps)?,
    };

    // 2-3. Fused QKV GEMM + folded bias + split + RoPE into the persistent
    // KV cache for the fixed 50-row expert shape, with a generic fallback.
    let mut fused_q: Option<Tensor> = None;
    #[cfg(feature = "ascend-950-bf16")]
    if input.shape().dims() == [50, 1024]
        && weights.qkv.weight.shape().dims() == [1024, 2560]
        && qkv_bias.shape().numel() == 2560
        && config.num_heads == 8
        && config.num_kv_heads == 1
        && config.head_dim == 256
        && kv_key_count == 1001
    {
        let mut q_out = ctx.allocate_output(
            Shape::new(vec![50, config.num_heads, config.head_dim]),
            DType::BF16,
        )?;
        if crate::ascend_pi05::backend::ops::try_action_qkv_rope(
            ctx,
            &normalized,
            &weights.qkv.weight,
            qkv_bias,
            &q_out,
            prefix_k,
            prefix_v,
            config.num_heads,
            config.num_kv_heads,
            config.head_dim,
            rope_theta,
            position_offset,
            kv_cache_offset,
        )? {
            fused_q = Some(q_out);
        }
    }
    let fused_qkv = fused_q.is_some();
    let q = match fused_q {
        Some(q) => q,
        None => {
            // QKV GEMM with folded shift bias: MatMulV3(normed, qkv_weight, qkv_bias)
            let qkv = gemm_bias_bf16(ctx, policies, &normalized, &weights.qkv.weight, qkv_bias)?;
            // Split QKV + RoPE into cache
            split_qkv_rope_into_cache_bf16(
                ctx,
                &qkv,
                None, // bias already folded into qkv_bias via gemm_bias
                config.num_heads,
                config.num_kv_heads,
                config.head_dim,
                rope_theta,
                position_offset,
                prefix_k,
                prefix_v,
                kv_cache_offset,
            )?
        }
    };



    // 4. Cross-attention via FAS
    let attention = mqa_bf16(
        ctx,
        policies,
        &q,
        prefix_k,
        prefix_v,
        kv_key_count,
        fused_qkv,
    )?
    .reshape(vec![
        input.shape().dims()[0],
        config.num_heads * config.head_dim,
    ])?;

    // 5. Output projection: MatMul(attn, output_weight)
    let projected = gemm_bf16(ctx, policies, &attention, &weights.output.weight)?;

    // 6-7. Gated residual + pre-MLP norm in one native launch:
    //      hidden = bf16(bf16(projected * attention_gate) + input)
    //      normalized = rms_norm(hidden, post_attention_scale_weight)
    let fused = gate_residual_rms_bf16(
        ctx,
        &projected,
        attention_gate,
        input,
        post_attention_scale_weight,
        rms_eps,
    )?;


    // 8. MLP: one fused GEMM+GeGLU over the packed `[up | gate]` weight with
    //    the matching folded `[up_bias | gate_bias]` bias:
    //    activated = gelu(normed @ gate + gate_bias) * (normed @ up + up_bias).
    //    This replaces gate GEMM + Gelu + up GEMM + Mul (4 launches).
    let activated = gemm_geglu_bias_bf16(
        ctx,
        policies,
        &fused.normalized,
        &weights.gate_up.weight,
        gateup_proj_bias,
    )?;
    // MatMul(down_proj)
    let projected = gemm_bf16(ctx, policies, &activated, &weights.down.weight)?;

    // 9-10. Gated residual + next-layer pre-norm in one native launch.
    let fused = gate_residual_rms_bf16(
        ctx,
        &projected,
        mlp_gate,
        &fused.hidden,
        next_scale_weight,
        rms_eps,
    )?;


    Ok(Bf16ActionLayerOutput {
        hidden: fused.hidden,
        next_normalized: fused.normalized,
    })
}

/// Action layer with the post-MLP gated residual + RMS norm deferred into the
/// following layer's fused QKV kernel. Returns either the pending
/// `(mlp_projection, hidden_attn_residual)` for the next layer, or, when
/// `finish_norm` is set (last layer), the final normalized tensor feeding
/// `action_out`.
#[allow(clippy::too_many_arguments)]
fn action_layer_bf16_norm_fused(
    ctx: &Context,
    policies: &L3Policies,
    config: GemmaVariantConfig,
    weights: &Bf16DeviceActionLayer,
    hidden_input: Option<&Tensor>,
    pending_norm: Option<(&Tensor, &Tensor, &Tensor, &Tensor)>,
    attention_scale_weight: &Tensor,
    attention_gate: &Tensor,
    post_attention_scale_weight: &Tensor,
    mlp_gate: &Tensor,
    next_scale_weight: &Tensor,
    finish_norm: bool,
    qkv_bias: &Tensor,
    gateup_proj_bias: &Tensor,
    prefix_k: &Tensor,
    prefix_v: &Tensor,
    position_offset: usize,
    kv_cache_offset: usize,
    kv_key_count: usize,
    rms_eps: f32,
    rope_theta: f32,
) -> Result<(Option<(Tensor, Tensor)>, Option<Tensor>)> {
    let mut fused_q: Option<Tensor> = None;
    let (hidden_i, normalized_i) = if let Some((x, residual, gate, norm_weight)) = pending_norm {
        let mut hidden_out = ctx.allocate_output(x.shape().clone(), DType::BF16)?;
        let mut normalized_out = ctx.allocate_output(x.shape().clone(), DType::BF16)?;
        let mut fused_norm = false;
        #[cfg(feature = "ascend-950-bf16")]
        if x.shape().dims() == [50, 1024]
            && weights.qkv.weight.shape().dims() == [1024, 2560]
            && qkv_bias.shape().numel() == 2560
            && config.num_heads == 8
            && config.num_kv_heads == 1
            && config.head_dim == 256
            && kv_key_count == 1001
        {
            let q_out = ctx.allocate_output(
                Shape::new(vec![50, config.num_heads, config.head_dim]),
                DType::BF16,
            )?;
            if crate::ascend_pi05::backend::ops::try_action_norm_qkv_rope(
                ctx,
                x,
                residual,
                gate,
                norm_weight,
                &hidden_out,
                &normalized_out,
                &weights.qkv.weight,
                qkv_bias,
                rms_eps,
                &q_out,
                prefix_k,
                prefix_v,
                config.num_heads,
                config.num_kv_heads,
                config.head_dim,
                rope_theta,
                position_offset,
                kv_cache_offset,
            )? {
                fused_q = Some(q_out);
                fused_norm = true;
            }
        }
        if !fused_norm {
            let fused = gate_residual_rms_bf16(ctx, x, gate, residual, norm_weight, rms_eps)?;
            hidden_out = fused.hidden;
            normalized_out = fused.normalized;
        }
        (hidden_out, normalized_out)
    } else {
        let input = hidden_input.ok_or_else(|| {
            Error::Other("action_layer_bf16_norm_fused: missing layer input".into())
        })?;
        let mut normalized = ctx.allocate_output(input.shape().clone(), DType::BF16)?;
        let mut fused_norm = false;
        #[cfg(feature = "ascend-950-bf16")]
        if input.shape().dims() == [50, 1024]
            && weights.qkv.weight.shape().dims() == [1024, 2560]
            && qkv_bias.shape().numel() == 2560
            && config.num_heads == 8
            && config.num_kv_heads == 1
            && config.head_dim == 256
            && kv_key_count == 1001
        {
            let q_out = ctx.allocate_output(
                Shape::new(vec![50, config.num_heads, config.head_dim]),
                DType::BF16,
            )?;
            if crate::ascend_pi05::backend::ops::try_action_norm_only_qkv_rope(
                ctx,
                input,
                attention_scale_weight,
                &normalized,
                &weights.qkv.weight,
                qkv_bias,
                rms_eps,
                &q_out,
                prefix_k,
                prefix_v,
                config.num_heads,
                config.num_kv_heads,
                config.head_dim,
                rope_theta,
                position_offset,
                kv_cache_offset,
            )? {
                fused_q = Some(q_out);
                fused_norm = true;
            }
        }
        if !fused_norm {
            normalized = rms_bf16(ctx, input, attention_scale_weight, rms_eps)?;
        }
        (input.clone(), normalized)
    };

    let (q, pre_scaled) = match fused_q {
        Some(q) => (q, true),
        None => {
            let mut fallback_q: Option<Tensor> = None;
            #[cfg(feature = "ascend-950-bf16")]
            if hidden_i.shape().dims() == [50, 1024]
                && weights.qkv.weight.shape().dims() == [1024, 2560]
                && qkv_bias.shape().numel() == 2560
                && config.num_heads == 8
                && config.num_kv_heads == 1
                && config.head_dim == 256
                && kv_key_count == 1001
            {
                let q_out = ctx.allocate_output(
                    Shape::new(vec![50, config.num_heads, config.head_dim]),
                    DType::BF16,
                )?;
                if crate::ascend_pi05::backend::ops::try_action_qkv_rope(
                    ctx,
                    &normalized_i,
                    &weights.qkv.weight,
                    qkv_bias,
                    &q_out,
                    prefix_k,
                    prefix_v,
                    config.num_heads,
                    config.num_kv_heads,
                    config.head_dim,
                    rope_theta,
                    position_offset,
                    kv_cache_offset,
                )? {
                    fallback_q = Some(q_out);
                }
            }
            match fallback_q {
                Some(q) => (q, true),
                None => {
                    let qkv =
                        gemm_bias_bf16(ctx, policies, &normalized_i, &weights.qkv.weight, qkv_bias)?;
                    let q = split_qkv_rope_into_cache_bf16(
                        ctx,
                        &qkv,
                        None,
                        config.num_heads,
                        config.num_kv_heads,
                        config.head_dim,
                        rope_theta,
                        position_offset,
                        prefix_k,
                        prefix_v,
                        kv_cache_offset,
                    )?;
                    (q, false)
                }
            }
        }
    };

    let attention = mqa_bf16(
        ctx,
        policies,
        &q,
        prefix_k,
        prefix_v,
        kv_key_count,
        pre_scaled,
    )?
    .reshape(vec![
        hidden_i.shape().dims()[0],
        config.num_heads * config.head_dim,
    ])?;

    let projected = gemm_bf16(ctx, policies, &attention, &weights.output.weight)?;
    let mut fused_norm_mlp: Option<(ResidualNormTensors, Tensor)> = None;
    #[cfg(feature = "ascend-950-bf16")]
    if projected.shape().dims() == [50, 1024]
        && hidden_i.shape().dims() == [50, 1024]
        && attention_gate.numel() == 1024
        && post_attention_scale_weight.numel() == 1024
        && weights.gate_up.weight.shape().dims() == [1024, 8192]
        && gateup_proj_bias.shape().numel() == 8192
        && weights.down.weight.shape().dims() == [4096, 1024]
    {
        let mut hidden_out = ctx.allocate_output(Shape::new(vec![50, 1024]), DType::BF16)?;
        let mut normalized_out =
            ctx.allocate_output(Shape::new(vec![50, 1024]), DType::BF16)?;
        let mut gate_up_raw =
            ctx.allocate_output(Shape::new(vec![50, 8192]), DType::BF16)?;
        if crate::ascend_pi05::backend::ops::action_gate_up_norm_950(
            ctx,
            &projected,
            &hidden_i,
            attention_gate,
            post_attention_scale_weight,
            rms_eps,
            &weights.gate_up.weight,
            gateup_proj_bias,
            &mut hidden_out,
            &mut normalized_out,
            &mut gate_up_raw,
        )? {
            let mut down_out =
                ctx.allocate_output(Shape::new(vec![50, 1024]), DType::BF16)?;
            if crate::ascend_pi05::backend::ops::action_down_geglu_950(
                ctx,
                &gate_up_raw,
                None,
                &weights.down.weight,
                &mut down_out,
            )? {
                fused_norm_mlp = Some((
                    ResidualNormTensors {
                        hidden: hidden_out,
                        normalized: normalized_out,
                    },
                    down_out,
                ));
            }
        }
    }
    let (fused1, projected_mlp) = match fused_norm_mlp {
        Some(pair) => pair,
        None => {
            let fused1 = gate_residual_rms_bf16(
                ctx,
                &projected,
                attention_gate,
                &hidden_i,
                post_attention_scale_weight,
                rms_eps,
            )?;
            let projected_mlp = {
                let mut fused_mlp: Option<Tensor> = None;
                #[cfg(feature = "ascend-950-bf16")]
                if fused1.normalized.shape().dims() == [50, 1024]
                    && weights.gate_up.weight.shape().dims() == [1024, 8192]
                    && gateup_proj_bias.shape().numel() == 8192
                    && weights.down.weight.shape().dims() == [4096, 1024]
                {
                    let mut gate_up_raw =
                        ctx.allocate_output(Shape::new(vec![50, 8192]), DType::BF16)?;
                    if crate::ascend_pi05::backend::ops::action_gate_up_raw_950(
                        ctx,
                        &fused1.normalized,
                        &weights.gate_up.weight,
                        gateup_proj_bias,
                        &mut gate_up_raw,
                    )? {
                        let mut down_out =
                            ctx.allocate_output(Shape::new(vec![50, 1024]), DType::BF16)?;
                        if crate::ascend_pi05::backend::ops::action_down_geglu_950(
                            ctx,
                            &gate_up_raw,
                            None,
                            &weights.down.weight,
                            &mut down_out,
                        )? {
                            fused_mlp = Some(down_out);
                        }
                    }
                }
                match fused_mlp {
                    Some(out) => out,
                    None => {
                        let activated = gemm_geglu_bias_bf16(
                            ctx,
                            policies,
                            &fused1.normalized,
                            &weights.gate_up.weight,
                            gateup_proj_bias,
                        )?;
                        gemm_bf16(ctx, policies, &activated, &weights.down.weight)?
                    }
                }
            };
            (fused1, projected_mlp)
        }
    };

    // The last layer's deferred norm is returned as pending input so the
    // caller can fuse it with the action_out projection and Euler update.
    let _ = (finish_norm, mlp_gate, next_scale_weight);
    Ok((Some((projected_mlp, fused1.hidden)), None))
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
    attention_scale_weight: &Tensor,
    attention_gate: &Tensor,
    post_attention_scale_weight: &Tensor,
    mlp_gate: &Tensor,
    next_scale_weight: &Tensor,
    qkv_bias: &Tensor,
    gate_proj_bias: &Tensor,
    up_proj_bias: &Tensor,
    gateup_proj_bias: &Tensor,
    gate_weight: &Tensor,
    up_weight: &Tensor,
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
        None => rms_bf16(ctx, input, attention_scale_weight, rms_eps)?,
    };
    let normalized_capture = normalized.clone();
    let qkv = gemm_bias_bf16(ctx, policies, &normalized, &weights.qkv.weight, qkv_bias)?;
    let qkv_capture = qkv.clone();
    let q = split_qkv_rope_into_cache_bf16(
        ctx,
        &qkv,
        None,
        config.num_heads,
        config.num_kv_heads,
        config.head_dim,
        rope_theta,
        position_offset,
        prefix_k,
        prefix_v,
        kv_cache_offset,
    )?;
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
        false,
    )?
    .reshape(vec![
        input.shape().dims()[0],
        config.num_heads * config.head_dim,
    ])?;
    let q_post_rope = q.clone();
    let attn_out = attention.clone();
    let projected = gemm_bf16(ctx, policies, &attention, &weights.output.weight)?;
    let attn_proj = projected.clone();
    let gated = mul_bf16(ctx, &projected, attention_gate)?;
    let fused = inplace_add_rms_bf16(
        ctx,
        gated,
        input,
        post_attention_scale_weight,
        rms_eps,
    )?;
    let post_attn_hidden = fused.hidden.clone();
    let post_attn_norm = fused.normalized.clone();
    let gate_out = gemm_bias_bf16(ctx, policies, &fused.normalized, gate_weight, gate_proj_bias)?;
    let gelu_out = gelu_bf16(ctx, &gate_out)?;
    let up_out = gemm_bias_bf16(ctx, policies, &fused.normalized, up_weight, up_proj_bias)?;
    let activated = mul_bf16(ctx, &gelu_out, &up_out)?;
    let geglu_out = activated.clone();
    let projected = gemm_bf16(ctx, policies, &activated, &weights.down.weight)?;
    let mlp_proj = projected.clone();
    let gated = mul_bf16(ctx, &projected, mlp_gate)?;
    let fused = inplace_add_rms_bf16(
        ctx,
        gated,
        &fused.hidden,
        next_scale_weight,
        rms_eps,
    )?;
    Ok((
        Bf16ActionLayerOutput {
            hidden: fused.hidden.clone(),
            next_normalized: fused.normalized.clone(),
        },
        Bf16ActionLayerInternals {
            normalized: normalized_capture,
            qkv: qkv_capture,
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
        Some(input),
        None,
        None,
        None,
        false,
        patches_per_view,
        heads,
        head_dim,
        layer_norm_eps,
    )?
    .hidden
    .ok_or_else(|| Error::Other("vision_layer_bf16: missing hidden output".into()))
}

#[allow(clippy::too_many_arguments)]
fn vision_layer_bf16_with_policies(
    ctx: &Context,
    policies: &L3Policies,
    weights: &Bf16DeviceVisionBlock,
    input: Option<&Tensor>,
    pending_norm: Option<&VisionPendingNorm>,
    input_normalized: Option<&Tensor>,
    next_norm: Option<(&Tensor, &Tensor)>,
    fuse_norm: bool,
    patches_per_view: usize,
    heads: usize,
    head_dim: usize,
    layer_norm_eps: f32,
) -> Result<VisionLayerOutput> {
    let mut input_hidden_owned: Option<Tensor> = input.cloned();
    let mut normalized_owned: Option<Tensor> = input_normalized.cloned();
    let mut fused_qkv: Option<QkvTensors> = None;

    // Fuse the deferred post-MLP residual + LayerNorm (next layer's norm1)
    // into this layer's QKV kernel prologue.
    #[cfg(feature = "ascend-950-bf16")]
    if fuse_norm {
        if let Some(pn) = pending_norm {
            if pn.projection.shape().dims() == [768, 1152]
                && pn.residual.shape().dims() == [768, 1152]
                && weights.qkv.weight.shape().dims() == [1152, 3456]
                && weights.qkv.bias.as_ref().map_or(false, |b| b.numel() == 3456)
                && heads == 16
                && head_dim == 72
            {
                let mut hidden_out =
                    ctx.allocate_output(Shape::new(vec![768, 1152]), DType::BF16)?;
                let mut norm_out =
                    ctx.allocate_output(Shape::new(vec![768, 1152]), DType::BF16)?;
                let shape = Shape::new(vec![768, heads, head_dim]);
                let mut q = ctx.allocate_output(shape.clone(), DType::BF16)?;
                let mut k = ctx.allocate_output(shape.clone(), DType::BF16)?;
                let mut v = ctx.allocate_output(shape, DType::BF16)?;
                if crate::ascend_pi05::backend::ops::vision_qkv_split_norm_950(
                    ctx,
                    &pn.projection,
                    &pn.residual,
                    &pn.proj_bias,
                    &pn.norm_weight,
                    &pn.norm_bias,
                    layer_norm_eps,
                    &mut hidden_out,
                    &mut norm_out,
                    &weights.qkv.weight,
                    weights.qkv.bias.as_ref().unwrap(),
                    &mut q,
                    &mut k,
                    &mut v,
                )? {
                    fused_qkv = Some(QkvTensors { q, k, v });
                    input_hidden_owned = Some(hidden_out);
                    normalized_owned = Some(norm_out);
                }
            }
        }
    }
    if let Some(pn) = pending_norm {
        if fused_qkv.is_none() {
            let fused = bias_residual_layer_bf16(
                ctx,
                &pn.projection,
                Some(&pn.proj_bias),
                &pn.residual,
                &pn.norm_weight,
                &pn.norm_bias,
                layer_norm_eps,
            )?;
            input_hidden_owned = Some(fused.hidden);
            normalized_owned = Some(fused.normalized);
        }
    }
    let input_hidden =
        input_hidden_owned.ok_or_else(|| Error::Other("vision layer missing input".into()))?;
    let normalized = match normalized_owned {
        Some(n) => n,
        None => layer_bf16(
            ctx,
            &input_hidden,
            &weights.norm1.weight,
            &weights.norm1.bias,
            layer_norm_eps,
        )?,
    };
    // NOTE(iter8, 2026-11-13): bias folded into gemm_bias epilogue (skill
    // FUS-11) — this is an OPERATOR-IMPLEMENTATION change (gemm epilogue vs
    // standalone bias add), so sha may legitimately vary (was 4a68de9c →
    // fde93a1e, ULP-scale). Per the amended acceptance rule: verify passes
    // (finite), then perf + libero-10 success-rate decide; NOT a hard sha ban.
    #[cfg(feature = "ascend-950-bf16")]
    if fused_qkv.is_none()
        && normalized.dtype() == DType::BF16
        && normalized.shape().dims() == [768, 1152]
        && weights.qkv.weight.shape().dims() == [1152, 3456]
        && weights.qkv.bias.as_ref().map_or(false, |b| b.numel() == 3456)
        && heads == 16
        && head_dim == 72
    {
        let bias = weights.qkv.bias.as_ref().unwrap();
        let shape = Shape::new(vec![768, heads, head_dim]);
        let mut q = ctx.allocate_output(shape.clone(), DType::BF16)?;
        let mut k = ctx.allocate_output(shape.clone(), DType::BF16)?;
        let mut v = ctx.allocate_output(shape, DType::BF16)?;
        if crate::ascend_pi05::backend::ops::vision_qkv_split_950(
            ctx,
            &normalized,
            &weights.qkv.weight,
            bias,
            &mut q,
            &mut k,
            &mut v,
        )? {
            fused_qkv = Some(QkvTensors { q, k, v });
        }
    }
    let qkv = match fused_qkv {
        Some(qkv) => qkv,
        None => {
            let qkv = match weights.qkv.bias.as_ref() {
                Some(bias) => {
                    gemm_bias_bf16(ctx, policies, &normalized, &weights.qkv.weight, bias)?
                }
                None => gemm_bf16(ctx, policies, &normalized, &weights.qkv.weight)?,
            };
            split_qkv_bias_bf16(ctx, &qkv, None, heads, head_dim)?
        }
    };
    let attention = mha_bf16(ctx, policies, &qkv.q, &qkv.k, &qkv.v, patches_per_view)?
        .reshape(vec![input_hidden.shape().dims()[0], heads * head_dim])?;
    // Note: aclnnAddLayerNorm fusion attempted but produces NaN in graph
    // capture mode. Using the 3-op bias_residual_layer path for now.
    let projection = gemm_bf16(ctx, policies, &attention, &weights.output.weight)?;

    // Fuse norm2 (post-attention residual + LayerNorm) into the FC1 kernel
    // prologue on the fixed three-view shape.
    let mut fused_norm_fc1: Option<(ResidualNormTensors, Tensor)> = None;
    #[cfg(feature = "ascend-950-bf16")]
    if fuse_norm
        && projection.shape().dims() == [768, 1152]
        && input_hidden.shape().dims() == [768, 1152]
        && weights.output.bias.as_ref().map_or(false, |b| b.numel() == 1152)
        && weights.norm2.weight.numel() == 1152
        && weights.norm2.bias.numel() == 1152
        && weights.fc1.weight.shape().dims() == [1152, 4304]
        && weights.fc1.bias.as_ref().map_or(false, |b| b.numel() == 4304)
    {
        let mut hidden_out =
            ctx.allocate_output(Shape::new(vec![768, 1152]), DType::BF16)?;
        let mut norm_out = ctx.allocate_output(Shape::new(vec![768, 1152]), DType::BF16)?;
        let mut act = ctx.allocate_output(Shape::new(vec![768, 4304]), DType::BF16)?;
        if crate::ascend_pi05::backend::ops::vision_fc1_gelu_norm_950(
            ctx,
            &projection,
            &input_hidden,
            weights.output.bias.as_ref().unwrap(),
            &weights.norm2.weight,
            &weights.norm2.bias,
            layer_norm_eps,
            &weights.fc1.weight,
            weights.fc1.bias.as_ref().unwrap(),
            &mut hidden_out,
            &mut norm_out,
            &mut act,
        )? {
            fused_norm_fc1 = Some((
                ResidualNormTensors {
                    hidden: hidden_out,
                    normalized: norm_out,
                },
                act,
            ));
        }
    }
    let (fused, activation) = match fused_norm_fc1 {
        Some((fused, activation)) => (fused, activation),
        None => {
            let fused = bias_residual_layer_bf16(
                ctx,
                &projection,
                weights.output.bias.as_ref(),
                &input_hidden,
                &weights.norm2.weight,
                &weights.norm2.bias,
                layer_norm_eps,
            )?;
            // Vision FC1: fold the bias into the immutable-weight GEMM epilogue
            // and keep only the Gelu elementwise launch.
            let activation = match weights.fc1.bias.as_ref() {
                Some(bias)
                    if input_hidden.shape().dims()[0] == 768
                        && weights.fc1.weight.shape().dims() == [1152, 4304]
                        && weights.fc1.bias.as_ref().is_some() =>
                {
                    gemm_bias_gelu_bf16(
                        ctx,
                        policies,
                        &fused.normalized,
                        &weights.fc1.weight,
                        bias,
                    )?
                }
                Some(bias) => {
                    let projected = gemm_bias_bf16(
                        ctx,
                        policies,
                        &fused.normalized,
                        &weights.fc1.weight,
                        bias,
                    )?;
                    gelu_bf16(ctx, &projected)?
                }
                None => {
                    let projected =
                        gemm_bf16(ctx, policies, &fused.normalized, &weights.fc1.weight)?;
                    gelu_bf16(ctx, &projected)?
                }
            };
            (fused, activation)
        }
    };
    let projection = gemm_bf16(ctx, policies, &activation, &weights.fc2.weight)?;
    if let Some((weight, bias)) = next_norm {
        #[cfg(feature = "ascend-950-bf16")]
        if fuse_norm
            && projection.shape().dims() == [768, 1152]
            && fused.hidden.shape().dims() == [768, 1152]
            && weights.fc2.bias.as_ref().map_or(false, |b| b.numel() == 1152)
            && weight.numel() == 1152
            && bias.numel() == 1152
        {
            return Ok(VisionLayerOutput {
                hidden: None,
                normalized: None,
                pending_norm: Some(VisionPendingNorm {
                    projection,
                    proj_bias: weights.fc2.bias.as_ref().unwrap().clone(),
                    residual: fused.hidden,
                    norm_weight: weight.clone(),
                    norm_bias: bias.clone(),
                }),
            });
        }
        let fused = bias_residual_layer_bf16(
            ctx,
            &projection,
            weights.fc2.bias.as_ref(),
            &fused.hidden,
            weight,
            bias,
            layer_norm_eps,
        )?;
        Ok(VisionLayerOutput {
            hidden: Some(fused.hidden),
            normalized: Some(fused.normalized),
            pending_norm: None,
        })
    } else {
        Ok(VisionLayerOutput {
            hidden: Some(bias_residual_bf16(
                ctx,
                &projection,
                weights.fc2.bias.as_ref(),
                &fused.hidden,
            )?),
            normalized: None,
            pending_norm: None,
        })
    }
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

    /// Extract the raw device pointer from a tensor (for aclnn FFI calls).
    fn device_ptr_of(tensor: &Tensor) -> usize {
        match tensor.storage() {
            apxinf_core::Storage::Gpu { handle, .. } => handle.ptr(),
            _ => 0,
        }
    }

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

    /// Per-step modulation tables for the action expert, matching the
    /// torch_npu 31ms graph layout.
    ///
    ///  (= 1 + scale) is the RmsNorm gamma.  is the
    /// runtime element-wise gate.  is **not** stored here — it is
    /// folded into the downstream Linear biases (, ,
    /// , ) during precompute, eliminating the
    /// runtime  op (matching torch_npu's
    /// ).
    pub struct Bf16StepModulation {
        /// Per-layer pre-attn RmsNorm gamma = 1 + input_scale. [hidden]
        pub attention_scale_weight: Vec<Tensor>,
        /// Per-layer attn output gate. [hidden]
        pub attention_gate: Vec<Tensor>,
        /// Per-layer post-attn InplaceAddRmsNorm weight = 1 + post_scale. [hidden]
        pub post_attention_scale_weight: Vec<Tensor>,
        /// Per-layer MLP output gate. [hidden]
        pub mlp_gate: Vec<Tensor>,
        /// Final norm RmsNorm gamma = 1 + final_scale. [hidden]
        pub final_norm_scale_weight: Tensor,
        /// Per-layer QKV bias = qkv_weight^T @ input_shift (+ orig qkv bias).
        /// Folded shift eliminates runtime Add(normed, shift).
        pub qkv_bias: Vec<Tensor>,
        /// Per-layer gate_proj bias = gate_weight^T @ post_shift.
        pub gate_proj_bias: Vec<Tensor>,
        /// Per-layer up_proj bias = up_weight^T @ post_shift.
        pub up_proj_bias: Vec<Tensor>,
        /// Per-layer concatenated `[up_proj_bias | gate_proj_bias]` matching
        /// `weights.gate_up.weight`, for the fused GEMM+GeGLU MLP launch.
        pub gateup_proj_bias: Vec<Tensor>,
        /// action_out bias = action_out_weight^T @ final_shift + orig bias.
        pub action_out_bias: Tensor,
    }

    pub struct Bf16Blocks {
        pub(in crate::ascend_pi05::model) backend: Arc<Context>,
        pub(in crate::ascend_pi05::model) config: Arc<Pi05Config>,
        pub(in crate::ascend_pi05::model) weights: Arc<Bf16Weights>,
        pub(in crate::ascend_pi05::model) policies: L3Policies,
    }

    impl Bf16Blocks {
        /// Weights handle handed to the calibration observer.
        pub(in crate::ascend_pi05::model) fn calibration_weights(&self) -> &Bf16Weights {
            &self.weights
        }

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
            Ok(Self {
                backend,
                config,
                weights,
                policies,
            })
        }

        fn ctx(&self) -> &Context {
            &self.backend
        }

        pub fn encode_vision_with_dump(
            &self,
            patches: &Tensor,
        ) -> Result<(Tensor, Vec<Tensor>)> {
            if patches.dtype() != DType::BF16 {
                return Err(Error::DTypeMismatch {
                    expected: DType::BF16,
                    got: patches.dtype(),
                });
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
            let mut vision_normalized: Option<Tensor> = None;
            for (index, layer) in self.weights.vision_layers.iter().enumerate() {
                let next_norm = if index + 1 < self.weights.vision_layers.len() {
                    let norm = &self.weights.vision_layers[index + 1].norm1;
                    Some((&norm.weight, &norm.bias))
                } else {
                    None
                };
                let input_norm = vision_normalized.as_ref();
                let output = vision_layer_bf16_with_policies(
                    self.ctx(),
                    &self.policies,
                    layer,
                    Some(&hidden),
                    None,
                    input_norm,
                    next_norm,
                    false,
                    self.config.patches_per_view(),
                    self.config.vision_heads,
                    self.config.vision_head_dim,
                    self.config.layer_norm_eps,
                )?;
                hidden = output
                    .hidden
                    .ok_or_else(|| Error::Other("vision dump layer missing hidden".into()))?;
                vision_normalized = output.normalized;
                layer_outputs.push(hidden.clone());
            }
            let hidden = layer_bf16(
                self.ctx(),
                &hidden,
                &self.weights.vision_post_norm.weight,
                &self.weights.vision_post_norm.bias,
                self.config.layer_norm_eps,
            )?;
            // Fused path: gemm_bias (1 op) vs gemm + bias_activation (2 ops).
            let output = match self.weights.multimodal_projector.bias.as_ref() {
                Some(bias) => gemm_bias_bf16(
                    self.ctx(),
                    &self.policies,
                    &hidden,
                    &self.weights.multimodal_projector.weight,
                    bias,
                )?,
                None => gemm_bf16(
                    self.ctx(),
                    &self.policies,
                    &hidden,
                    &self.weights.multimodal_projector.weight,
                )?,
            };
            Ok((output, layer_outputs))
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
            let mut addrms_normalized: Option<Tensor> = None;
            for (index, layer) in self.weights.language_layers.iter().enumerate() {
                let next_scale = if index + 1 < self.config.language.depth {
                    Some(&self.weights.language_layers[index + 1].input_norm_scale)
                } else {
                    None
                };
                let tokens = prefix.shape().dims()[0];
                let cache_rows = tokens + self.config.action_horizon;
                let cache_cols =
                    self.config.language.num_kv_heads * self.config.language.head_dim;
                let key_cache = self
                    .ctx()
                    .allocate_output(Shape::new(vec![cache_rows, cache_cols]), DType::BF16)?;
                let value_cache = self
                    .ctx()
                    .allocate_output(Shape::new(vec![cache_rows, cache_cols]), DType::BF16)?;
                let input_norm = addrms_normalized.as_ref();
                let output = language_layer_bf16_with_policies(
                    self.ctx(),
                    &self.policies,
                    self.config.language,
                    layer,
                    &hidden,
                    input_norm,
                    next_scale,
                    index + 1 < self.config.language.depth,
                    0,
                    self.config.rms_norm_eps,
                    self.config.rope_theta,
                    Some((&key_cache, &value_cache)),
                )?;
                hidden = output.hidden;
                addrms_normalized = output.next_normalized.clone();
                layer_outputs.push(hidden.clone());
                keys.push(output.cache_key.clone().unwrap_or(key_cache));
                values.push(output.cache_value.clone().unwrap_or(value_cache));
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
            let _ = history;
            if prefix.keys.len() != self.config.action_expert.depth
                || prefix.values.len() != self.config.action_expert.depth
                || modulation.attention_scale_weight.len() != self.config.action_expert.depth
                || modulation.post_attention_scale_weight.len() != self.config.action_expert.depth
            {
                return Err(Error::Other(
                    "PI0.5 BF16 prefix/modulation depth mismatch".into(),
                ));
            }
            let mut hidden = match self.weights.action_in.bias.as_ref() {
                Some(bias) => gemm_bias_bf16(
                    self.ctx(),
                    &self.policies,
                    state,
                    &self.weights.action_in.weight,
                    bias,
                )?,
                None => gemm_bf16(
                    self.ctx(),
                    &self.policies,
                    state,
                    &self.weights.action_in.weight,
                )?,
            };
            let mut layer_outputs = Vec::with_capacity(self.config.action_expert.depth + 1);
            layer_outputs.push(hidden.clone());
            let mut attention_normalized = None;
            let mut first_block_internals: Option<Bf16ActionLayerInternals> = None;
            for index in 0..self.config.action_expert.depth {
                let layer = &self.weights.action_layers[index];
                let next_scale_weight = if index + 1 < self.config.action_expert.depth {
                    &modulation.attention_scale_weight[index + 1]
                } else {
                    &modulation.final_norm_scale_weight
                };
                let gate_w = &layer.gate;
                let up_w = &layer.up;
                if index == 0 {
                    let (output, internals) = action_layer_bf16_with_policies_dump(
                        self.ctx(),
                        &self.policies,
                        self.config.action_expert,
                        layer,
                        &hidden,
                        attention_normalized.as_ref(),
                        &modulation.attention_scale_weight[index],
                        &modulation.attention_gate[index],
                        &modulation.post_attention_scale_weight[index],
                        &modulation.mlp_gate[index],
                        next_scale_weight,
                        &modulation.qkv_bias[index],
                        &modulation.gate_proj_bias[index],
                        &modulation.up_proj_bias[index],
                        &modulation.gateup_proj_bias[index],
                        &gate_w.weight,
                        &up_w.weight,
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
                        &modulation.attention_scale_weight[index],
                        &modulation.attention_gate[index],
                        &modulation.post_attention_scale_weight[index],
                        &modulation.mlp_gate[index],
                        next_scale_weight,
                        &modulation.qkv_bias[index],
                        &modulation.gate_proj_bias[index],
                        &modulation.up_proj_bias[index],
                        &modulation.gateup_proj_bias[index],
                        &gate_w.weight,
                        &up_w.weight,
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
            let velocity = gemm_bias_bf16(
                self.ctx(),
                &self.policies,
                &hidden,
                &self.weights.action_out.weight,
                &modulation.action_out_bias,
            )?;
            let next_state = euler_update_bf16(self.ctx(), state, &velocity, dt)?;
            Ok((next_state, layer_outputs, first_block_internals))
        }

        pub fn encode_vision(&self, patches: &Tensor) -> Result<Tensor> {
            if patches.dtype() != DType::BF16 {
                return Err(Error::DTypeMismatch {
                    expected: DType::BF16,
                    got: patches.dtype(),
                });
            }
            let mut hidden = vision_patch_embed_bf16_with_policies(
                self.ctx(),
                &self.policies,
                &self.weights.patch_embedding,
                &self.weights.position_embedding,
                patches,
                self.config.patches_per_view(),
            )?;
            let mut vision_normalized: Option<Tensor> = None;
            let mut pending_norm: Option<VisionPendingNorm> = None;
            for (index, layer) in self.weights.vision_layers.iter().enumerate() {
                let next_norm = if index + 1 < self.weights.vision_layers.len() {
                    let norm = &self.weights.vision_layers[index + 1].norm1;
                    Some((&norm.weight, &norm.bias))
                } else {
                    None
                };
                let input_norm = vision_normalized.as_ref();
                let (input_ref, pending_ref) = if pending_norm.is_some() {
                    (None, pending_norm.as_ref())
                } else {
                    (Some(&hidden), None)
                };
                let output = vision_layer_bf16_with_policies(
                    self.ctx(),
                    &self.policies,
                    layer,
                    input_ref,
                    pending_ref,
                    input_norm,
                    next_norm,
                    true,
                    self.config.patches_per_view(),
                    self.config.vision_heads,
                    self.config.vision_head_dim,
                    self.config.layer_norm_eps,
                )?;
                if let Some(h) = output.hidden {
                    hidden = h;
                }
                vision_normalized = output.normalized;
                pending_norm = output.pending_norm;
            }
            let hidden = layer_bf16(
                self.ctx(),
                &hidden,
                &self.weights.vision_post_norm.weight,
                &self.weights.vision_post_norm.bias,
                self.config.layer_norm_eps,
            )?;
            // Fused path: gemm_bias (1 op) vs gemm + bias_activation (2 ops).
            match self.weights.multimodal_projector.bias.as_ref() {
                Some(bias) => gemm_bias_bf16(
                    self.ctx(),
                    &self.policies,
                    &hidden,
                    &self.weights.multimodal_projector.weight,
                    bias,
                ),
                None => gemm_bf16(
                    self.ctx(),
                    &self.policies,
                    &hidden,
                    &self.weights.multimodal_projector.weight,
                ),
            }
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
            let mut hidden = prefix.clone();
            let mut keys = Vec::with_capacity(self.config.language.depth);
            let mut values = Vec::with_capacity(self.config.language.depth);
            let mut addrms_normalized: Option<Tensor> = None;
            for (index, layer) in self.weights.language_layers.iter().enumerate() {
                let next_scale = if index + 1 < self.config.language.depth {
                    Some(&self.weights.language_layers[index + 1].input_norm_scale)
                } else {
                    None
                };
                let tokens = prefix.shape().dims()[0];
                let cache_rows = tokens + self.config.action_horizon;
                let cache_cols =
                    self.config.language.num_kv_heads * self.config.language.head_dim;
                let key_cache = self
                    .ctx()
                    .allocate_output(Shape::new(vec![cache_rows, cache_cols]), DType::BF16)?;
                let value_cache = self
                    .ctx()
                    .allocate_output(Shape::new(vec![cache_rows, cache_cols]), DType::BF16)?;
                let input_norm = addrms_normalized.as_ref();
                let output = language_layer_bf16_with_policies(
                    self.ctx(),
                    &self.policies,
                    self.config.language,
                    layer,
                    &hidden,
                    input_norm,
                    next_scale,
                    index + 1 < self.config.language.depth,
                    0,
                    self.config.rms_norm_eps,
                    self.config.rope_theta,
                    Some((&key_cache, &value_cache)),
                )?;
                hidden = output.hidden;
                addrms_normalized = output.next_normalized.clone();
                keys.push(output.cache_key.clone().unwrap_or(key_cache));
                values.push(output.cache_value.clone().unwrap_or(value_cache));
            }
            let total = prefix.shape().dims()[0];
            Ok(Bf16PrefixKvCache {
                keys,
                values,
                tokens: total,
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

        /// Compute modulation vector = dense(cond) + bias, then reshape to 1D.
        /// Output shape: [3 * hidden] (scale, shift, gate concatenated).
        fn modulation_raw(&self, conditioning: &Tensor, weights: &Bf16LinearWeights) -> Result<Tensor> {
            let projected = gemm_bf16(self.ctx(), &self.policies, conditioning, &weights.weight)?;
            let modulation = bias_activation_bf16(
                self.ctx(),
                &projected,
                weights.bias.as_ref(),
                PointwiseActivation::None,
            )?;
            modulation.reshape(vec![modulation.numel()])
        }

        /// Split a 1D modulation [3*hidden] into (scale, shift, gate) each [hidden].
        fn split_modulation(&self, modulation: &Tensor) -> Result<(Tensor, Tensor, Tensor)> {
            let cols = modulation.shape().dims()[0];
            if cols % 3 != 0 {
                return Err(Error::Other(format!(
                    "modulation length {} not divisible by 3", cols
                )));
            }
            let hidden = cols / 3;
            let bytes = hidden * DType::BF16.size_in_bytes();
            let scale = bf16_vector_prefix(modulation, hidden)?;
            let shift = DeviceBuffer::from_tensor(modulation)
                .and_then(|b| b.view(bytes, bytes))
                .and_then(|b| b.as_tensor(Shape::new(vec![hidden]), DType::BF16))
                .map_err(|e| Error::Other(format!("split_modulation shift: {e}")))?;
            let gate = DeviceBuffer::from_tensor(modulation)
                .and_then(|b| b.view(2 * bytes, bytes))
                .and_then(|b| b.as_tensor(Shape::new(vec![hidden]), DType::BF16))
                .map_err(|e| Error::Other(format!("split_modulation gate: {e}")))?;
            Ok((scale, shift, gate))
        }

        /// Compute scale_weight = 1 + scale via aclnnAdds.
        fn add_one_bf16(&self, input: &Tensor) -> Result<Tensor> {
            let out = self.ctx().allocate_output(input.shape().clone(), DType::BF16)?;
            crate::ascend_pi05::backend::ops::aclnn_adds(
                device_ptr_of(input),
                device_ptr_of(&out),
                input.shape(),
                1.0,
                DType::BF16,
                self.ctx().raw_stream(),
            )?;
            Ok(out)
        }

        /// Fold shift into Linear bias: bias = shift @ weight [+ orig_bias].
        /// shift: [hidden], weight: [in, out] -> bias: [out]
        fn fold_shift_to_bias(
            &self,
            shift: &Tensor,
            weight: &Tensor,
            orig_bias: Option<&Tensor>,
        ) -> Result<Tensor> {
            let shift_2d = shift.reshape(Shape::new(vec![1, shift.shape().dims()[0]]))?;
            let folded = gemm_bf16(self.ctx(), &self.policies, &shift_2d, weight)?;
            let bias = folded.reshape(Shape::new(vec![folded.shape().dims()[1]]))?;
            if let Some(orig) = orig_bias {
                let out = self.ctx().allocate_output(bias.shape().clone(), DType::BF16)?;
                crate::ascend_pi05::backend::ops::aclnn_add(
                    device_ptr_of(&bias),
                    device_ptr_of(orig),
                    device_ptr_of(&out),
                    bias.shape(),
                    orig.shape(),
                    1.0,
                    DType::BF16,
                    self.ctx().raw_stream(),
                )?;
                Ok(out)
            } else {
                Ok(bias)
            }
        }

        /// Interleave canonical gate/up bias vectors as 512-wide blocks:
        /// `[gate_chunk0 | up_chunk0 | gate_chunk1 | up_chunk1 ...]`.
        /// This matches the interleaved packed `gate_up` weight consumed by
        /// `aclnnGeluMul` on the action-expert GeGLU path.
        fn interleave_gate_up_bias(
            &self,
            gate: &Tensor,
            up: &Tensor,
            width: usize,
            materialize: bool,
        ) -> Result<Tensor> {
            const CHUNK: usize = 512;
            if width % CHUNK != 0
                || gate.dtype() != DType::BF16
                || up.dtype() != DType::BF16
                || gate.numel() != width
                || up.numel() != width
            {
                return Err(Error::Other(format!(
                    "interleave_gate_up_bias: unsupported width {width} or dtypes"
                )));
            }
            let out = self
                .ctx()
                .allocate_output(Shape::new(vec![2 * width]), DType::BF16)?;
            let out_ptr = device_ptr_of(&out);
            let gate_ptr = device_ptr_of(gate);
            let up_ptr = device_ptr_of(up);
            let chunk_bytes = CHUNK * DType::BF16.size_in_bytes();
            let stream = self.ctx().raw_stream();
            for c in 0..width / CHUNK {
                let gate_dst = out_ptr + 2 * c * chunk_bytes;
                let up_dst = gate_dst + chunk_bytes;
                crate::ascend_pi05::backend::ops::aclnn_d2d_copy(
                    gate_dst,
                    gate_ptr + c * chunk_bytes,
                    CHUNK,
                    DType::BF16,
                    stream,
                )?;
                crate::ascend_pi05::backend::ops::aclnn_d2d_copy(
                    up_dst,
                    up_ptr + c * chunk_bytes,
                    CHUNK,
                    DType::BF16,
                    stream,
                )?;
            }
            if materialize {
                self.materialize_bf16(&out)
            } else {
                Ok(out)
            }
        }

        fn prepare_step_modulation(&self, time_embedding: &Tensor) -> Result<Bf16StepModulation> {
            let conditioning = self.conditioning(time_embedding)?;
            let depth = self.config.action_expert.depth;
            let mut attention_scale_weight = Vec::with_capacity(depth);
            let mut attention_gate = Vec::with_capacity(depth);
            let mut post_attention_scale_weight = Vec::with_capacity(depth);
            let mut mlp_gate = Vec::with_capacity(depth);
            let mut qkv_bias = Vec::with_capacity(depth);
            let mut gate_proj_bias = Vec::with_capacity(depth);
            let mut up_proj_bias = Vec::with_capacity(depth);
            for layer in &self.weights.action_layers {
                let raw = self.modulation_raw(&conditioning, &layer.input_modulation)?;
                let (scale, shift, gate) = self.split_modulation(&raw)?;
                attention_scale_weight.push(self.add_one_bf16(&scale)?);
                attention_gate.push(gate);
                qkv_bias.push(self.fold_shift_to_bias(
                    &shift, &layer.qkv.weight, layer.qkv.bias.as_ref())?);

                let raw = self.modulation_raw(&conditioning, &layer.post_attention_modulation)?;
                let (scale, shift, gate) = self.split_modulation(&raw)?;
                post_attention_scale_weight.push(self.add_one_bf16(&scale)?);
                mlp_gate.push(gate);
                let gate_w = &layer.gate;
                let up_w = &layer.up;
                gate_proj_bias.push(self.fold_shift_to_bias(
                    &shift, &gate_w.weight, gate_w.bias.as_ref())?);
                up_proj_bias.push(self.fold_shift_to_bias(
                    &shift, &up_w.weight, up_w.bias.as_ref())?);
            }
            let raw = self.modulation_raw(&conditioning, &self.weights.action_final_modulation)?;
            let (scale, shift, _gate) = self.split_modulation(&raw)?;
            let final_norm_scale_weight = self.add_one_bf16(&scale)?;
            let action_out_bias = self.fold_shift_to_bias(
                &shift, &self.weights.action_out.weight,
                self.weights.action_out.bias.as_ref())?;
            let mut gateup_proj_bias = Vec::with_capacity(depth);
            for index in 0..depth {
                let width = gate_proj_bias[index].shape().numel();
                gateup_proj_bias.push(self.interleave_gate_up_bias(
                    &gate_proj_bias[index],
                    &up_proj_bias[index],
                    width,
                    false,
                )?);
            }
            Ok(Bf16StepModulation {
                attention_scale_weight,
                attention_gate,
                post_attention_scale_weight,
                mlp_gate,
                final_norm_scale_weight,
                qkv_bias,
                gate_proj_bias,
                up_proj_bias,
                gateup_proj_bias,
                action_out_bias,
            })
        }

        /// In-graph / eager path: keep the zero-copy views as-is.
        pub(super) fn prepare_all_modulation(
            &self,
            time_embeddings: &[Tensor],
        ) -> Result<Vec<Bf16StepModulation>> {
            self.prepare_all_modulation_inner(time_embeddings, false)
        }

        /// Iteration 7: pre-compute each per-step modulation so every field
        /// owns its device storage (deep copies the view-backed gates and the
        /// folded biases while their backing intermediates are still alive).
        /// See `prepare_all_modulation_inner` for the materialize flag.
        pub(in crate::ascend_pi05) fn prepare_all_modulation_materialized(
            &self,
            time_embeddings: &[Tensor],
        ) -> Result<Vec<Bf16StepModulation>> {
            self.prepare_all_modulation_inner(time_embeddings, true)
        }

        /// Stack the [1,width] per-step embeddings into a single
        /// [steps,width] tensor so all conditioning / modulation /
        /// fold gemms run as batchN (M=steps) instead of repeated batch=1
        /// matmuls — matching torch_npu's MatMulV3 which has zero batch=1
        /// gemms. The per-step outputs are recovered via zero-copy row
        /// views, so `Bf16StepModulation` layout is unchanged and the
        /// computation is mathematically identical to the per-step path.
        ///
        /// When `materialize` is true (out-of-graph prepared path) every
        /// view-backed field (`attention_gate`, `mlp_gate`, folded biases)
        /// is deep-copied to an owned standalone buffer *while its backing
        /// `raw` / `folded` intermediate is still alive*. Without this the
        /// out-of-session path frees those intermediates as soon as this
        /// function returns and replays would read freed memory (in-graph
        /// the pool keeps them alive, which is why the graph path was
        /// correct without materialization).
        pub(super) fn prepare_all_modulation_inner(
            &self,
            time_embeddings: &[Tensor],
            materialize: bool,
        ) -> Result<Vec<Bf16StepModulation>> {
            let steps = time_embeddings.len();
            if steps != self.config.num_flow_steps {
                return Err(Error::Other(format!(
                    "π0.5 expected {} timestep embeddings, got {}",
                    self.config.num_flow_steps,
                    steps
                )));
            }
            // Stack the [1,width] per-step embeddings into a single
            // [steps,width] tensor so all conditioning / modulation /
            // fold gemms run as batchN (M=steps) instead of repeated batch=1
            // matmuls — matching torch_npu's MatMulV3 which has zero batch=1
            // gemms. The per-step outputs are recovered via zero-copy row
            // views, so `Bf16StepModulation` layout is unchanged and the
            // computation is mathematically identical to the per-step path.
            let mut embs = time_embeddings[0].clone();
            for e in &time_embeddings[1..] {
                embs = l3_concat_rows(self.ctx(), &embs, e)?;
            }
            // Batched conditioning: [steps, width] -> [steps, width].
            let cond = self.conditioning_batched(&embs)?;
            let depth = self.config.action_expert.depth;
            let hidden = embs.shape().dims()[1];

            // Per-layer, per-step accumulation.
            let mut attention_scale_weight = vec![Vec::with_capacity(depth); steps];
            let mut attention_gate = vec![Vec::with_capacity(depth); steps];
            let mut post_attention_scale_weight = vec![Vec::with_capacity(depth); steps];
            let mut mlp_gate = vec![Vec::with_capacity(depth); steps];
            let mut qkv_bias = vec![Vec::with_capacity(depth); steps];
            let mut gate_proj_bias = vec![Vec::with_capacity(depth); steps];
            let mut up_proj_bias = vec![Vec::with_capacity(depth); steps];
            let mut gateup_proj_bias = vec![Vec::with_capacity(depth); steps];
            let mut final_norm_scale_weight = vec![Vec::with_capacity(1); steps];
            let mut action_out_bias = vec![Vec::with_capacity(1); steps];

            for layer in &self.weights.action_layers {
                // input modulation raw [steps, 3*hidden]; recover each step's
                // row ([3*hidden], row-major contiguous) then use the 1D split.
                let raw = self.modulation_raw_batched(&cond, &layer.input_modulation)?;
                for s in 0..steps {
                    let row = self.row_tensor(&raw, s, vec![3 * hidden])?;
                    let (scale, _shift, gate) = self.split_modulation(&row)?;
                    let scale_w = self.add_one_bf16(&scale)?;
                    attention_scale_weight[s].push(scale_w);
                    let gate = if materialize {
                        self.materialize_bf16(&gate)?
                    } else {
                        gate
                    };
                    attention_gate[s].push(gate);
                }
                let qkv_bs = self.fold_shift_batched(
                    &raw,
                    &layer.qkv.weight,
                    layer.qkv.bias.as_ref(),
                    hidden,
                    None,
                    materialize,
                )?;
                for s in 0..steps {
                    qkv_bias[s].push(qkv_bs[s].clone());
                }

                // post-attention modulation raw [steps, 3*hidden]
                let raw = self.modulation_raw_batched(&cond, &layer.post_attention_modulation)?;
                for s in 0..steps {
                    let row = self.row_tensor(&raw, s, vec![3 * hidden])?;
                    let (scale, _shift, gate) = self.split_modulation(&row)?;
                    let scale_w = self.add_one_bf16(&scale)?;
                    post_attention_scale_weight[s].push(scale_w);
                    let gate = if materialize {
                        self.materialize_bf16(&gate)?
                    } else {
                        gate
                    };
                    mlp_gate[s].push(gate);
                }
                let gate_w = &layer.gate;
                let up_w = &layer.up;
                // Slice the post-attention shift column once; both the gate
                // and up fold gemms reuse the same bytes (bit-identical numerics).
                let shift_batched = self.slice_shift_column(&raw, hidden)?;
                let gate_bs = self.fold_shift_batched(
                    &raw, &gate_w.weight, gate_w.bias.as_ref(), hidden,
                    Some(&shift_batched), materialize,
                )?;
                let up_bs = self.fold_shift_batched(
                    &raw, &up_w.weight, up_w.bias.as_ref(), hidden,
                    Some(&shift_batched), materialize,
                )?;
                for s in 0..steps {
                    gate_proj_bias[s].push(gate_bs[s].clone());
                    up_proj_bias[s].push(up_bs[s].clone());
                }
                // Interleave `[gate_chunk | up_chunk]` once per step/layer,
                // outside the timed replay, matching the packed `gate_up`
                // weight columns consumed by `aclnnGeluMul`.
                let width = gate_bs[0].shape().numel();
                for s in 0..steps {
                    gateup_proj_bias[s].push(self.interleave_gate_up_bias(
                        &gate_bs[s],
                        &up_bs[s],
                        width,
                        materialize,
                    )?);
                }
            }
            // final + action_out (per-step independent)
            let raw = self.modulation_raw_batched(&cond, &self.weights.action_final_modulation)?;
            for s in 0..steps {
                let row = self.row_tensor(&raw, s, vec![3 * hidden])?;
                let (scale, _shift, _gate) = self.split_modulation(&row)?;
                let scale_w = self.add_one_bf16(&scale)?;
                final_norm_scale_weight[s].push(scale_w);
            }
            let out_bs = self.fold_shift_batched(
                &raw,
                &self.weights.action_out.weight,
                self.weights.action_out.bias.as_ref(),
                hidden,
                None,
                materialize,
            )?;
            for s in 0..steps {
                action_out_bias[s].push(out_bs[s].clone());
            }

            let mut modulations = Vec::with_capacity(steps);
            for s in 0..steps {
                modulations.push(Bf16StepModulation {
                    attention_scale_weight: std::mem::take(&mut attention_scale_weight[s]),
                    attention_gate: std::mem::take(&mut attention_gate[s]),
                    post_attention_scale_weight: std::mem::take(
                        &mut post_attention_scale_weight[s],
                    ),
                    mlp_gate: std::mem::take(&mut mlp_gate[s]),
                    final_norm_scale_weight: std::mem::take(&mut final_norm_scale_weight[s])
                        .remove(0),
                    qkv_bias: std::mem::take(&mut qkv_bias[s]),
                    gate_proj_bias: std::mem::take(&mut gate_proj_bias[s]),
                    up_proj_bias: std::mem::take(&mut up_proj_bias[s]),
                    gateup_proj_bias: std::mem::take(&mut gateup_proj_bias[s]),
                    action_out_bias: std::mem::take(&mut action_out_bias[s]).remove(0),
                });
            }
            Ok(modulations)
        }

        // ── Batched (batchN) modulation helpers ──────────────────────────
        // These compute the same math as `conditioning` / `modulation_raw` /
        // `split_modulation` / `add_one_bf16` / `fold_shift_to_bias` but with
        // M = num_flow_steps (10) rows at once, eliminating the batch=1 gemm
        // chain that torch_npu does not have in its graph.

        fn conditioning_batched(&self, embs: &Tensor) -> Result<Tensor> {
            let hidden = gemm_bf16(self.ctx(), &self.policies, embs, &self.weights.time_mlp_in.weight)?;
            let hidden = bias_activation_bf16(
                self.ctx(),
                &hidden,
                self.weights.time_mlp_in.bias.as_ref(),
                PointwiseActivation::Silu,
            )?;
            let output = gemm_bf16(self.ctx(), &self.policies, &hidden, &self.weights.time_mlp_out.weight)?;
            bias_activation_bf16(
                self.ctx(),
                &output,
                self.weights.time_mlp_out.bias.as_ref(),
                PointwiseActivation::Silu,
            )
        }

        /// Batch modulation raw: [steps, hidden] @ [hidden, 3*hidden] -> [steps, 3*hidden].
        fn modulation_raw_batched(
            &self,
            conditioning: &Tensor,
            weights: &Bf16LinearWeights,
        ) -> Result<Tensor> {
            let projected = gemm_bf16(self.ctx(), &self.policies, conditioning, &weights.weight)?;
            bias_activation_bf16(
                self.ctx(),
                &projected,
                weights.bias.as_ref(),
                PointwiseActivation::None,
            )
        }

        /// Zero-copy view of row `r` of a contiguous [R, C] tensor.
        fn row_tensor(
            &self,
            tensor: &Tensor,
            r: usize,
            shape_dims: Vec<usize>,
        ) -> Result<Tensor> {
            let dims = tensor.shape().dims();
            let row_bytes = dims[1] * DType::BF16.size_in_bytes();
            DeviceBuffer::from_tensor(tensor)
                .and_then(|b| b.view(r * row_bytes, row_bytes))
                .and_then(|b| b.as_tensor(Shape::new(shape_dims.clone()), DType::BF16))
                .map_err(|e| Error::Other(format!("row_tensor: {e}")))
        }

        /// Slice the contiguous shift column `[steps, hidden]` out of a
        /// `modulation_raw` output `[steps, 3*hidden]` (row-major). Pure copy.
        fn slice_shift_column(&self, raw: &Tensor, hidden: usize) -> Result<Tensor> {
            let dims = raw.shape().dims();
            let steps = dims[0];
            let shift_batched = self.ctx().allocate_output(
                Shape::new(vec![steps, hidden]),
                DType::BF16,
            )?;
            crate::ascend_pi05::backend::ops::aclnn_slice_2d(
                device_ptr_of(raw),
                raw.shape(),
                device_ptr_of(&shift_batched),
                steps,
                hidden,
                hidden as i64,
                DType::BF16,
                self.ctx().raw_stream(),
            )?;
            Ok(shift_batched)
        }

        /// Batched fold of a `modulation_raw` output `[steps, 3*hidden]` into the
        /// per-step shift-folded bias vectors, replacing 10 batch=1 gemms with a
        /// single batch=steps gemm (mathematically identical).
        ///
        /// 1. Extract the contiguous shift column `[steps, hidden]` via aclnnSlice
        ///    (same op already used for QKV split; exact copy, no arithmetic).
        /// 2. `folded = shift_batched @ weight` -> `[steps, out]` (one gemm).
        /// 3. Per step: `row_tensor` -> `[out]`, then 1D add `orig_bias` (unchanged
        ///    from the validated per-step math) -> exactly the previous numerics.
        ///
        /// If `precomputed_shift` is `Some`, the caller already sliced the shift
        /// column (`[steps, hidden]`) from this `raw`; it is reused instead of
        /// issuing another `aclnnSlice`. This is a pure memory-layout reuse (the
        /// same bytes feed the fold gemm), so numerics are bit-identical; it only
        /// removes one duplicated slice op per shared caller.
        ///
        /// Returns `steps` bias tensors, each `[out]`, in step order.
        fn fold_shift_batched(
            &self,
            raw: &Tensor,
            weight: &Tensor,
            orig_bias: Option<&Tensor>,
            hidden: usize,
            precomputed_shift: Option<&Tensor>,
            materialize: bool,
        ) -> Result<Vec<Tensor>> {
            let dims = raw.shape().dims();
            let steps = dims[0];
            let out = weight.shape().dims()[1];
            // 1) contiguous shift column [steps, hidden]
            let shift_batched = match precomputed_shift {
                Some(s) => s.clone(),
                None => {
                    let shift_batched = self.ctx().allocate_output(
                        Shape::new(vec![steps, hidden]),
                        DType::BF16,
                    )?;
                    crate::ascend_pi05::backend::ops::aclnn_slice_2d(
                        device_ptr_of(raw),
                        raw.shape(),
                        device_ptr_of(&shift_batched),
                        steps,
                        hidden,
                        hidden as i64,
                        DType::BF16,
                        self.ctx().raw_stream(),
                    )?;
                    shift_batched
                }
            };
            // 2) single batched fold gemm [steps, out]
            //    Use MatMulV3 (aclnnMatmul) for these M=steps gemms: measured MAC
            //    utilization is 13-22% under aclnnFusedMatmul vs 94% under the
            //    aclnnMatmul path on comparable shapes (verified bit-identical
            //    output; end-to-end time neutral, structure strictly better).
            let folded = gemm_bf16_matmul(self.ctx(), &self.policies, &shift_batched, weight)?;
            // 3) optional bias add — a single batched broadcast add
            //    `[steps, out] + [out]` replaces the per-step 1D add loop.
            //    Each row is independently `folded[s,:] + orig_bias[:]`, so the
            //    per-row floating-point result is bit-identical to the previous
            //    10 separate 1D adds (no reassociation, no cross-row interaction).
            let folded = match orig_bias {
                Some(orig) => {
                    let out_t = self
                        .ctx()
                        .allocate_output(folded.shape().clone(), DType::BF16)?;
                    crate::ascend_pi05::backend::ops::aclnn_add(
                        device_ptr_of(&folded),
                        device_ptr_of(orig),
                        device_ptr_of(&out_t),
                        folded.shape(),
                        orig.shape(),
                        1.0,
                        DType::BF16,
                        self.ctx().raw_stream(),
                    )?;
                    out_t
                }
                None => folded,
            };
            // 4) per-step zero-copy row view (no arithmetic, no extra op).
            //    When `materialize` (out-of-graph prepared path) deep-copy each
            //    row here — `folded` is still alive; materializing after this
            //    function returns would read a freed buffer because `folded`
            //    is a standalone allocation dropped on return.
            let mut out_bias = Vec::with_capacity(steps);
            for s in 0..steps {
                let row = self.row_tensor(&folded, s, vec![out])?;
                out_bias.push(if materialize {
                    self.materialize_bf16(&row)?
                } else {
                    row
                });
            }
            Ok(out_bias)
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

        fn denoise_step_with_modulation(
            &self,
            state: &Tensor,
            modulation: &Bf16StepModulation,
            prefix: &Bf16PrefixKvCache,
            dt: f32,
        ) -> Result<Tensor> {
            if prefix.keys.len() != self.config.action_expert.depth
                || prefix.values.len() != self.config.action_expert.depth
                || modulation.attention_scale_weight.len() != self.config.action_expert.depth
                || modulation.post_attention_scale_weight.len() != self.config.action_expert.depth
            {
                return Err(Error::Other(
                    "PI0.5 BF16 prefix/modulation depth mismatch".into(),
                ));
            }
            let mut hidden = match self.weights.action_in.bias.as_ref() {
                Some(bias) => gemm_bias_bf16(
                    self.ctx(),
                    &self.policies,
                    state,
                    &self.weights.action_in.weight,
                    bias,
                )?,
                None => gemm_bf16(
                    self.ctx(),
                    &self.policies,
                    state,
                    &self.weights.action_in.weight,
                )?,
            };
            let depth = self.config.action_expert.depth;
            let mut pending: Option<(Tensor, Tensor)> = None;
            for index in 0..depth {
                let layer = &self.weights.action_layers[index];
                let next_scale_weight = if index + 1 < depth {
                    &modulation.attention_scale_weight[index + 1]
                } else {
                    &modulation.final_norm_scale_weight
                };
                let finish_norm = index + 1 == depth;
                let (pending_out, final_norm) = if index == 0 {
                    action_layer_bf16_norm_fused(
                        self.ctx(),
                        &self.policies,
                        self.config.action_expert,
                        layer,
                        Some(&hidden),
                        None,
                        &modulation.attention_scale_weight[index],
                        &modulation.attention_gate[index],
                        &modulation.post_attention_scale_weight[index],
                        &modulation.mlp_gate[index],
                        next_scale_weight,
                        finish_norm,
                        &modulation.qkv_bias[index],
                        &modulation.gateup_proj_bias[index],
                        &prefix.keys[index],
                        &prefix.values[index],
                        prefix.position_offset,
                        prefix.tokens,
                        prefix.tokens + self.config.action_horizon,
                        self.config.rms_norm_eps,
                        self.config.rope_theta,
                    )?
                } else {
                    let (prev_proj, prev_hidden) = pending.take().ok_or_else(|| {
                        Error::Other("PI0.5 action expert missing deferred norm input".into())
                    })?;
                    let prev_gate = &modulation.mlp_gate[index - 1];
                    action_layer_bf16_norm_fused(
                        self.ctx(),
                        &self.policies,
                        self.config.action_expert,
                        layer,
                        None,
                        Some((
                            &prev_proj,
                            &prev_hidden,
                            prev_gate,
                            &modulation.attention_scale_weight[index],
                        )),
                        &modulation.attention_scale_weight[index],
                        &modulation.attention_gate[index],
                        &modulation.post_attention_scale_weight[index],
                        &modulation.mlp_gate[index],
                        next_scale_weight,
                        finish_norm,
                        &modulation.qkv_bias[index],
                        &modulation.gateup_proj_bias[index],
                        &prefix.keys[index],
                        &prefix.values[index],
                        prefix.position_offset,
                        prefix.tokens,
                        prefix.tokens + self.config.action_horizon,
                        self.config.rms_norm_eps,
                        self.config.rope_theta,
                    )?
                };
                let _ = final_norm;
                pending = pending_out;
            }
            let (final_projected, final_hidden) = pending.take().ok_or_else(|| {
                Error::Other("PI0.5 action expert must contain at least one layer".into())
            })?;
            let final_gate = &modulation.mlp_gate[depth - 1];
            let final_weight = &modulation.final_norm_scale_weight;
            let mut updated_fused: Option<Tensor> = None;
            #[cfg(feature = "ascend-950-bf16")]
            if final_projected.shape().dims() == [50, 1024]
                && self.weights.action_out.weight.shape().dims() == [1024, 32]
                && modulation.action_out_bias.numel() == 32
                && state.shape().dims() == [50, 32]
            {
                let mut normalized =
                    self.ctx().allocate_output(Shape::new(vec![50, 1024]), DType::BF16)?;
                let mut updated =
                    self.ctx().allocate_output(Shape::new(vec![50, 32]), DType::BF16)?;
                if crate::ascend_pi05::backend::ops::action_out_norm_euler_950(
                    self.ctx(),
                    &final_projected,
                    final_gate,
                    &final_hidden,
                    final_weight,
                    self.config.rms_norm_eps,
                    &self.weights.action_out.weight,
                    &modulation.action_out_bias,
                    state,
                    dt,
                    &normalized,
                    &updated,
                )? {
                    updated_fused = Some(updated);
                }
            }
            let updated = match updated_fused {
                Some(updated) => updated,
                None => {
                    let hidden = gate_residual_rms_bf16(
                        self.ctx(),
                        &final_projected,
                        final_gate,
                        &final_hidden,
                        final_weight,
                        self.config.rms_norm_eps,
                    )?
                    .normalized;
                    let velocity = gemm_bias_bf16(
                        self.ctx(),
                        &self.policies,
                        &hidden,
                        &self.weights.action_out.weight,
                        &modulation.action_out_bias,
                    )?;
                    euler_update_bf16(self.ctx(), state, &velocity, dt)?
                }
            };
            Ok(updated)
        }

        pub fn denoise_step(
            &self,
            state: &Tensor,
            time_embedding: &Tensor,
            prefix: &Bf16PrefixKvCache,
            dt: f32,
        ) -> Result<Tensor> {
            let modulation = self.prepare_step_modulation(time_embedding)?;
            self.denoise_step_with_modulation(state, &modulation, prefix, dt)
        }
    }

    impl super::super::Blocks for Bf16Blocks {
        type Prefix = Bf16PrefixKvCache;
        type StepModulation = Bf16StepModulation;
        /// The BF16 timeline folds the solver update into
        /// `action_out_norm_euler`, so a step keeps no host-side history.
        type ActionScratch = DenoiseHistory;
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
        fn capture_modulation(
            &self, embeddings: &[Tensor],
        ) -> Result<Option<Vec<Self::StepModulation>>> {
            self.prepare_all_modulation_materialized(embeddings).map(Some)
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
            let _ = scratch;
            self.denoise_step_with_modulation(state, modulation, prefix, dt)
        }
    }
}

impl super::PrepareBlocks for backbone::Bf16Blocks {
    fn backend(&self) -> &std::sync::Arc<crate::ascend_pi05::backend::Context> {
        &self.backend
    }
    fn workspace_requirements(
        &self,
        _tokens: usize,
    ) -> apxinf_core::Result<super::WorkspaceRequirements> {
        // Workspace pool for aclnn operators + output tensor arena.
        // Two uses during graph capture: (1) run_op workspace — alloc +
        // rewind per op, only needs peak single-op size; (2) allocate_output
        // — accumulates without rewind, needs sum of all output tensors
        // baked into the captured graph (graph replay writes to these
        // deterministic addresses).
        // Pool is reused across inferences (model-runner-level session),
        // so aclrtMalloc(capacity) happens ONCE — no HBM fragmentation.
        // Capture-phase pool usage peaks at >4GB with the fused-op path
        // (gemm_bias + InplaceAddRmsNorm allocate larger combined workspaces
        // than the unfused matmul+inplace_add+AddRmsNorm sequence). 6GB gives
        // ample headroom so the pool never overflows (which would return Err
        // per CUDA semantics — no from_raw_ptr fallback, which leaked
        // ~5.6GB/run).
        // Pool is allocated ONCE (model-runner-level session reuse), so 6GB
        // does not cause HBM fragmentation.
        // If this returns Err in practice, increase here.
        Ok(super::WorkspaceRequirements {
            bytes: 6 * 1024 * 1024 * 1024,
        })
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
