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
        gemm_bias as l3_gemm_bias, gemm_bias_add as l3_gemm_bias_add, gemm_gelu as l3_gemm_gelu, gemm_geglu as l3_gemm_geglu, gemm_mul as l3_gemm_mul, gemm_mul_add_rms as l3_gemm_mul_add_rms, gemm_qkv_split as l3_gemm_qkv_split, gemm_qkv_split_into as l3_gemm_qkv_split_into, layer_norm as l3_layer_norm,
        pointwise as l3_pointwise, rms_norm as l3_rms_norm,
        reserve_prefix as l3_reserve_prefix, rope as l3_rope, rope_qk_inplace as l3_rope_qk_inplace, AttentionArgs, GatherArgs,
        AdaptiveRmsNormArgs, AddLayerNormArgs, BiasResidualArgs, BiasResidualLayerNormArgs,
        BiasResidualRmsNormArgs, GatherPatchGeometry, GatherSemantic,
        GemmArgs, GemmBiasAddArgs, GemmBiasArgs, GemmGegluArgs, GemmMulAddRmsArgs, GemmMulArgs, LayerNormArgs, PointwiseActivation,
        PointwiseArgs, PointwiseSemantic, RmsNormArgs, RopeArgs, RopeSemantic, WeightVersion,
    },
    Context, DeviceBuffer,
};
use apxinf_core::{DType, Error, Result, Shape, Tensor};

use super::L3Policies;
use crate::ascend_pi05::{
    Bf16DeviceActionLayer, Bf16DeviceLanguageLayer, Bf16DeviceVisionBlock, Bf16LinearWeights,
    GemmaVariantConfig,
};

pub struct Bf16LanguageLayerOutput {
    pub hidden: Tensor,
    pub key: Tensor,
    pub value: Tensor,
    /// Pre-normalized activation for the next layer when the down-projection
    /// residual add and that layer's input RMSNorm were fused into one
    /// ``aclnnInplaceAddRmsNorm`` launch at the end of this layer.
    pub normalized: Option<Tensor>,
    pub next_mx_codes: Option<Tensor>,
    pub next_mx_scales: Option<Tensor>,
}

pub struct Bf16ActionLayerOutput {
    pub hidden: Tensor,
    pub next_normalized: Tensor,
    pub next_mx_codes: Option<Tensor>,
    pub next_mx_scales: Option<Tensor>,
}

struct ActionNormTensors {
    hidden: Tensor,
    normalized: Option<Tensor>,
    codes: Option<Tensor>,
    scales: Option<Tensor>,
}

struct ActionActivated {
    bf16: Option<Tensor>,
    codes: Option<Tensor>,
    scales: Option<Tensor>,
}

struct VisionActivation {
    bf16: Option<Tensor>,
    codes: Option<Tensor>,
    scales: Option<Tensor>,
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
    crate::ascend_pi05::backend::ops::aclnn_muls(
        device_ptr_2d(input),
        device_ptr_2d(&out),
        input.shape(),
        scalar,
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
    // torch_npu graph: Muls(velocity, dt) -> Add(state, scaled_vel).
    // The Catlass single-launch Euler kernel reproduces exactly this pair;
    // `euler_update` falls back to the two-op ACLNN path otherwise.
    crate::ascend_pi05::backend::ops::euler_update(ctx, state, velocity, dt)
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

/// MXFP4 dispatch probe: packed E2M1Pair language weights route to
/// `mxfp4::project` (online MXFP4 W4A4, npu950 op set only).
#[cfg(feature = "ascend-950-mxfp4")]
fn is_mxfp4_weight(linear: &Bf16LinearWeights) -> bool {
    linear.weight.dtype() == DType::E2M1Pair
}
#[cfg(not(feature = "ascend-950-mxfp4"))]
fn is_mxfp4_weight(_linear: &Bf16LinearWeights) -> bool {
    false
}

/// Quantized-language projection entry: MXFP4 weights route to `mxfp4`,
/// everything else to the offline FP8 recipe.
#[cfg(feature = "ascend-950-mxfp4")]
fn project_quantized(
    ctx: &Context,
    policies: &L3Policies,
    input: &Tensor,
    linear: &Bf16LinearWeights,
    geglu: bool,
) -> Result<Tensor> {
    if is_mxfp4_weight(linear) {
        super::mxfp4::project(ctx, policies, input, linear, None, geglu)
    } else {
        // The MXFP4 build carries no FX8 recipe, so an F8E4M3 weight here is a
        // wiring bug rather than a dispatch choice.
        Err(Error::Other(format!(
            "PI0.5 MXFP4 projection received a {:?} weight; offline FP8 is not built \
             into `ascend-950-mxfp4`",
            linear.weight.dtype()
        )))
    }
}
#[cfg(not(feature = "ascend-950-mxfp4"))]
fn project_quantized(
    ctx: &Context,
    policies: &L3Policies,
    input: &Tensor,
    linear: &Bf16LinearWeights,
    geglu: bool,
) -> Result<Tensor> {
    super::fp8_static::project(ctx, policies, input, linear, geglu)
}

/// Zero-pad the last dimension of a BF16 activation to the MX kernel width
/// (K rounded up to 64). The pad block comes from `allocate_output`
/// (zero-filled) and `cat` writes the concatenation; the checkpoint's padded
/// weight columns are zero, so the GEMM result is unchanged (only ViT fc2
/// hits this: K 4304 -> 4352).
#[cfg(feature = "ascend-950-mxfp4")]
fn mx_pad_k_zeros_bf16(ctx: &Context, input: &Tensor, k_kernel: usize) -> Result<Tensor> {
    let dims = input.shape().dims();
    if dims.len() != 2 {
        return Err(Error::Other("mx_pad_k_zeros expects a 2D activation".into()));
    }
    let (m, k) = (dims[0], dims[1]);
    if k == k_kernel {
        return Ok(input.clone());
    }
    let pad = ctx.allocate_output(Shape::new(vec![m, k_kernel - k]), DType::BF16)?;
    let mut out = ctx.allocate_output(Shape::new(vec![m, k_kernel]), DType::BF16)?;
    crate::ascend_pi05::backend::ops::cat(ctx, &[input, &pad], 1, &mut out)?;
    Ok(out)
}

/// Standalone GeGLU pointwise (`[M, 2N] -> [M, N]`, first half * gelu(second
/// half)); mirrors the epilogue of `model/blocks/mxfp4.rs` for the
/// bias-carrying expert site (QMM V5 has no fused GeGLU epilogue).
#[cfg(feature = "ascend-950-mxfp4")]
fn geglu_pointwise_bf16(ctx: &Context, input: &Tensor) -> Result<Tensor> {
    let dims = input.shape().dims();
    if dims.len() != 2 || dims[1] % 2 != 0 {
        return Err(Error::Other("GeGLU pointwise expects [M, 2N]".into()));
    }
    let mut activated = ctx.allocate_output(Shape::new(vec![dims[0], dims[1] / 2]), DType::BF16)?;
    let mut args = PointwiseArgs::new(PointwiseSemantic::Geglu, input, &mut activated);
    args.output_scale = 1.0;
    l3_pointwise(ctx, args)?;
    Ok(activated)
}

fn gemm_bf16(
    ctx: &Context,
    policies: &L3Policies,
    activation: &Tensor,
    linear: &Bf16LinearWeights,
) -> Result<Tensor> {
    // Offline FP8 (`fp8_static`) language weights dispatch on the F8E4M3 weight
    // dtype ahead of the plain BF16 GEMM: the language tower runs
    // aclnnQuantMatmulV4 (+ Cast for cast-only sites, DynamicQuant for the six
    // per-token dynamic ones) while vision and the action expert keep BF16.
    // The FP8 recipe carries no biases, so the bias parameters of the callers
    // (split/rope, bias_residual*) stay None unchanged.
    if linear.weight.dtype() == DType::F8E4M3 {
        return Err(Error::Other(
            "PI0.5 MXFP4 chain received a F8E4M3 weight; offline FP8 is not built \
             into `ascend-950-mxfp4`"
                .into(),
        ));
    }
    // Online MXFP4 W4A4 language weights dispatch on the packed E2M1Pair dtype.
    #[cfg(feature = "ascend-950-mxfp4")]
    if is_mxfp4_weight(linear) {
        return super::mxfp4::project(ctx, policies, activation, linear, None, false);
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
    let mut args = GemmArgs::new(activation, weight, &mut output);
    args.policy = policies.gemm.clone();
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

/// Fused GEMM + multiply epilogue: `out = (activation @ weight) * gate`.
fn gemm_mul_bf16(
    ctx: &Context,
    policies: &L3Policies,
    activation: &Tensor,
    weight: &Tensor,
    gate: &Tensor,
) -> Result<Tensor> {
    let a = activation.shape().dims();
    let b = weight.shape().dims();
    if activation.dtype() != DType::BF16
        || weight.dtype() != DType::BF16
        || gate.dtype() != DType::BF16
        || a.len() != 2
        || b.len() != 2
        || a[1] != b[0]
    {
        return Err(Error::Other(format!(
            "PI0.5 BF16 GEMM*mul shape/dtype mismatch: {} {a:?} @ {} {b:?} * {} {:?}",
            activation.dtype(),
            weight.dtype(),
            gate.dtype(),
            gate.shape().dims()
        )));
    }
    let mut output = ctx.allocate_output(Shape::new(vec![a[0], b[1]]), DType::BF16)?;
    let mut gemm = GemmArgs::new(activation, weight, &mut output);
    gemm.policy = policies.gemm.clone();
    l3_gemm_mul(ctx, GemmMulArgs { gemm, gate })?;
    Ok(output)
}

/// GEMM × gate followed by residual add + RMSNorm.
///
/// On the fixed action down projection [50,4096] @ [4096,1024] and output
/// projection [50,2048] @ [2048,1024] the Catlass split-K reduce epilogue
/// absorbs the gate multiply, residual add and norm, deleting launches per
/// layer-step. Other shapes fall back to the two-op pair.
#[allow(clippy::too_many_arguments)]
fn gemm_mul_add_rms_bf16(
    ctx: &Context,
    policies: &L3Policies,
    activation: &Tensor,
    weight: &Tensor,
    gate: &Tensor,
    residual: &Tensor,
    norm_weight: &Tensor,
    eps: f32,
) -> Result<ResidualNormTensors> {
    let a = activation.shape().dims();
    let b = weight.shape().dims();
    if activation.dtype() == DType::BF16
        && weight.dtype() == DType::BF16
        && gate.dtype() == DType::BF16
        && ((a == [50, 4096] && b == [4096, 1024])
            || (a == [50, 2048] && b == [2048, 1024]))
    {
        let mut normalized =
            ctx.allocate_output(Shape::new(vec![a[0], b[1]]), DType::BF16)?;
        let mut gemm = GemmArgs::new(activation, weight, &mut normalized);
        gemm.policy = policies.gemm.clone();
        if l3_gemm_mul_add_rms(
            ctx,
            GemmMulAddRmsArgs {
                gemm,
                gate,
                residual,
                norm_weight,
                eps,
            },
        )? {
            return Ok(ResidualNormTensors {
                hidden: residual.clone(),
                normalized,
            });
        }
    }
    let gated = gemm_mul_bf16(ctx, policies, activation, weight, gate)?;
    inplace_add_rms_bf16(ctx, gated, residual, norm_weight, eps)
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
    gemm.policy = policies.gemm.clone();
    l3_gemm_bias(ctx, GemmBiasArgs { gemm, bias })?;
    Ok(output)
}

/// Fused GEMM + bias + residual: `out = activation @ weight + bias + residual`.
///
/// The residual add is folded into the `aclnnFusedMatmul` ADD epilogue, so the
/// standalone bandwidth-bound `aclnnAdd` launch is removed entirely.
fn gemm_bias_add_bf16(
    ctx: &Context,
    policies: &L3Policies,
    activation: &Tensor,
    weight: &Tensor,
    bias: Option<&Tensor>,
    residual: &Tensor,
) -> Result<Tensor> {
    let a = activation.shape().dims();
    let b = weight.shape().dims();
    if activation.dtype() != DType::BF16
        || weight.dtype() != DType::BF16
        || bias.map_or(false, |t| t.dtype() != DType::BF16)
        || residual.dtype() != DType::BF16
        || a.len() != 2
        || b.len() != 2
        || a[1] != b[0]
    {
        return Err(Error::Other(format!(
            "PI0.5 BF16 GEMM+bias+residual shape/dtype mismatch: {a:?} @ {b:?} bias {:?} residual {:?}",
            bias.map(|t| t.shape().dims()),
            residual.shape().dims()
        )));
    }
    let mut output = ctx.allocate_output(Shape::new(vec![a[0], b[1]]), DType::BF16)?;
    let mut gemm = GemmArgs::new(activation, weight, &mut output);
    gemm.policy = policies.gemm.clone();
    l3_gemm_bias_add(ctx, GemmBiasAddArgs { gemm, bias, residual })?;
    Ok(output)
}

fn gemm_geglu_bf16(
    ctx: &Context,
    policies: &L3Policies,
    activation: &Tensor,
    linear: &Bf16LinearWeights,
) -> Result<Tensor> {
    // Offline FP8 (`fp8_static`) gate/up: `gemm_geglu` dispatches the Fp8
    // quantization to aclnnQuantMatmulV4 and the GeGLU half consumes the same
    // [M,2N]->[M,N] tensor the BF16 path produces.
    if linear.weight.dtype() == DType::F8E4M3 {
        return Err(Error::Other(
            "PI0.5 MXFP4 GeGLU received a F8E4M3 weight; offline FP8 is not built \
             into `ascend-950-mxfp4`"
                .into(),
        ));
    }
    // Online MXFP4 W4A4 gate/up: QMM V5 has no GeGLU epilogue, so `project`
    // runs the standalone aclnnGeGlu pointwise after the GEMM.
    #[cfg(feature = "ascend-950-mxfp4")]
    if is_mxfp4_weight(linear) {
        return super::mxfp4::project(ctx, policies, activation, linear, None, true);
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
    let mut output = ctx.allocate_output(Shape::new(vec![a[0], b[1] / 2]), DType::BF16)?;
    let mut gemm = GemmArgs::new(activation, canonical_weight, &mut output)
        .with_immutable_weight(WeightVersion::new(1));
    gemm.policy = policies.gemm.clone();
    l3_gemm_geglu(ctx, GemmGegluArgs { gemm, bias: None })?;
    Ok(output)
}

/// Fused GEMM + GELU epilogue: `out = gelu(activation @ weight)`.
fn gemm_gelu_bf16(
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
            "PI0.5 BF16 GEMM+GELU shape/dtype mismatch: {} {a:?} @ {} {b:?}",
            activation.dtype(),
            weight.dtype()
        )));
    }
    let mut output = ctx.allocate_output(Shape::new(vec![a[0], b[1]]), DType::BF16)?;
    let mut gemm = GemmArgs::new(activation, weight, &mut output)
        .with_immutable_weight(WeightVersion::new(1));
    gemm.policy = policies.gemm.clone();
    l3_gemm_gelu(ctx, gemm)?;
    Ok(output)
}

fn gemm_bias_geglu_bf16(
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
    {
        return Err(Error::Other(format!(
            "PI0.5 BF16 GEMM+bias+GeGLU shape/dtype mismatch: {} {a:?} @ {} {b:?} + {} {:?}",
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

/// Action-expert MQA whose PV epilogue also produces the MXFP4 activation
/// codes/scales for the output projection, eliminating the standalone
/// DynamicMxQuant launch on the [50, 2048] attention output.
#[cfg(feature = "ascend-950-mxfp4")]
fn mqa_action_quant_mx(
    ctx: &Context,
    query: &Tensor,
    key: &Tensor,
    value: &Tensor,
    key_tokens: usize,
    rows: usize,
) -> Result<(Tensor, Tensor)> {
    let q = query.shape().dims();
    let k = key.shape().dims();
    if query.dtype() != DType::BF16
        || key.dtype() != DType::BF16
        || value.dtype() != DType::BF16
        || q.len() != 3
        || value.shape() != key.shape()
        || !matches!(k.len(), 2 | 3)
        || k[k.len() - 1] != q[2]
        || q[0] != rows
        || q[1] * q[2] != 2048
        || key_tokens != 1001
    {
        return Err(Error::Other(
            "PI0.5 BF16 action MQA quant shape/dtype mismatch".into(),
        ));
    }
    let kv_heads = if k.len() == 2 { 1 } else { k[1] };
    let kv_elements = key_tokens
        .checked_mul(kv_heads)
        .and_then(|count| count.checked_mul(q[2]))
        .ok_or_else(|| Error::Other("PI0.5 BF16 action MQA size overflow".into()))?;
    let kv_bytes = kv_elements
        .checked_mul(DType::BF16.size_in_bytes())
        .ok_or_else(|| Error::Other("PI0.5 BF16 action MQA byte-size overflow".into()))?;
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
    let (codes, scales) =
        super::mxfp4::alloc_activation(ctx, rows, q[1] * q[2])?;
    crate::ascend_pi05::backend::ops::attention_action_mqa_quant(
        ctx, &query4, &key, &value, &output, &codes, &scales,
    )?;
    Ok((codes, scales))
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
        compute_tail,
        position_offset,
        rms_eps,
        rope_theta,
        None,
        None,
        None,
        None,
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
    compute_tail: bool,
    position_offset: usize,
    rms_eps: f32,
    rope_theta: f32,
    kv_cache: Option<(&Tensor, &Tensor)>,
    next_norm_weight: Option<&Tensor>,
    input_normalized: Option<&Tensor>,
    input_mx_codes: Option<&Tensor>,
    input_mx_scales: Option<&Tensor>,
) -> Result<Bf16LanguageLayerOutput> {
    // The previous layer may already have produced this layer's pre-attention
    // MX-quantized activation (fused with its residual add); otherwise
    // normalize here.
    let mx_qkv = match (input_mx_codes, input_mx_scales) {
        (Some(c), Some(s)) if is_mxfp4_weight(&weights.qkv) => Some((c, s)),
        _ => None,
    };
    let normalized = if mx_qkv.is_some() {
        None
    } else {
        Some(match input_normalized {
            Some(value) => value.clone(),
            None => rms_bf16(ctx, input, &weights.input_norm_scale, rms_eps)?,
        })
    };
    let tokens = input.shape().dims()[0];
    let (q, key, value) = match kv_cache {
        Some((key_cache, value_cache)) => {
            // Fused QKV GEMM writes Q/K/V directly (folded SplitV); K/V land at
            // the start of the persistent cache, RoPE is applied in place.
            let fused = {
                let q_out = ctx.allocate_output(
                    Shape::new(vec![tokens, config.num_heads, config.head_dim]),
                    DType::BF16,
                )?;
                let k_view = slice_kv_rows_bf16(
                    key_cache,
                    0,
                    tokens,
                    config.num_kv_heads,
                    config.head_dim,
                )?;
                let v_view = slice_kv_rows_bf16(
                    value_cache,
                    0,
                    tokens,
                    config.num_kv_heads,
                    config.head_dim,
                )?;
                if mx_qkv.is_none()
                    && l3_gemm_qkv_split_into(
                        ctx,
                        normalized.as_ref().ok_or_else(|| {
                            Error::Other("language fused QKV lacks an activation".into())
                        })?,
                        &weights.qkv.weight,
                        weights.qkv.bias.as_ref(),
                        config.num_heads,
                        config.head_dim,
                        config.num_kv_heads,
                        &q_out,
                        &k_view,
                        &v_view,
                    )? {
                    l3_rope_qk_inplace(
                        ctx,
                        &q_out,
                        &k_view,
                        config.num_heads,
                        config.num_kv_heads,
                        config.head_dim,
                        rope_theta,
                        position_offset,
                    )?;
                    Some(q_out)
                } else {
                    None
                }
            };
            let q = match fused {
                Some(q) => q,
                None => {
                    let fused_q = if let Some((codes, scales)) = mx_qkv {
                    if super::mxfp4::custom_on("qkv_rope") {
                        let rows = codes.shape().dims()[0] / 2;
                        let k = codes.shape().dims()[1] * 2;
                        let n = weights.qkv.weight.shape().dims()[0] as usize;
                        super::mxfp4::language_qkv_split_rope_mx(
                            ctx,
                            codes,
                            scales,
                            &weights.qkv,
                            config.num_heads,
                            config.num_kv_heads,
                            config.head_dim,
                            rope_theta,
                            position_offset,
                            key_cache,
                            value_cache,
                            0,
                            rows,
                            k,
                            n,
                        )?
                    } else {
                        None
                    }
                } else {
                    None
                };
                let qkv_or_q = if let Some(q) = fused_q {
                    q
                } else {
                    let qkv = if let Some((codes, scales)) = mx_qkv {
                        let rows = codes.shape().dims()[0] / 2;
                        let k = codes.shape().dims()[1] * 2;
                        super::mxfp4::project_precomputed(
                            ctx,
                            policies,
                            codes,
                            scales,
                            &weights.qkv,
                            None,
                            rows,
                            k,
                            false,
                        )?
                    } else {
                        gemm_bf16(
                            ctx,
                            policies,
                            normalized.as_ref().ok_or_else(|| {
                                Error::Other("language QKV lacks a normalized activation".into())
                            })?,
                            &weights.qkv,
                        )?
                    };
                    split_qkv_rope_into_cache_bf16(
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
                        0,
                    )?
                };
                qkv_or_q
                }
            };
            (q, key_cache.clone(), value_cache.clone())
        }
        None => {
            if let Some((codes, scales)) = mx_qkv {
                let rows = codes.shape().dims()[0] / 2;
                let k = codes.shape().dims()[1] * 2;
                let qkv = super::mxfp4::project_precomputed(
                    ctx,
                    policies,
                    codes,
                    scales,
                    &weights.qkv,
                    None,
                    rows,
                    k,
                    false,
                )?;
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
                (qkv.q, qkv.k, qkv.v)
            } else {
                let normalized = normalized.as_ref().ok_or_else(|| {
                    Error::Other("language QKV lacks a normalized activation".into())
                })?;
                match l3_gemm_qkv_split(
                    ctx,
                    normalized,
                    &weights.qkv.weight,
                    weights.qkv.bias.as_ref(),
                    config.num_heads,
                    config.head_dim,
                    config.num_kv_heads,
                )? {
                    Some((q, k, v)) => {
                        l3_rope_qk_inplace(
                            ctx,
                            &q,
                            &k,
                            config.num_heads,
                            config.num_kv_heads,
                            config.head_dim,
                            rope_theta,
                            position_offset,
                        )?;
                        (q, k, v)
                    }
                    None => {
                        let qkv = gemm_bf16(ctx, policies, normalized, &weights.qkv)?;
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
                        (qkv.q, qkv.k, qkv.v)
                    }
                }
            }
        }
    };
    if !compute_tail {
        return Ok(Bf16LanguageLayerOutput {
            hidden: input.clone(),
            key,
            value,
            normalized: None,
            next_mx_codes: None,
            next_mx_scales: None,
        });
    }
    let attention = mqa_bf16(ctx, policies, &q, &key, &value, tokens)?
        .reshape(vec![tokens, config.num_heads * config.head_dim])?;
    // Fully fused post-attention chain (quant + o_proj/norm + gate_up/GEGLU +
    // down/norm) for the fixed 951-token language prefix shape.
    #[cfg(feature = "ascend-950-mxfp4")]
    if tokens == 951
        && is_mxfp4_weight(&weights.output)
        && is_mxfp4_weight(&weights.gate_up)
        && is_mxfp4_weight(&weights.down)
        && super::mxfp4::custom_on("lang")
        && super::mxfp4::custom_on("lang_norm")
    {
        if let (Some(next_weight), Some(out_bs), Some(gu_bs), Some(down_bs)) = (
            next_norm_weight,
            weights.output.channel_scales.as_ref(),
            weights.gate_up.channel_scales.as_ref(),
            weights.down.channel_scales.as_ref(),
        ) {
            if let Some(out) = crate::ascend_pi05::backend::ops::language_layer_post_fused(
                ctx,
                &attention,
                input,
                &weights.post_attention_norm_scale,
                &weights.output.weight,
                out_bs,
                &weights.gate_up.weight,
                gu_bs,
                &weights.down.weight,
                down_bs,
                next_weight,
                rms_eps,
            )? {
                return Ok(Bf16LanguageLayerOutput {
                    hidden: out.hidden.clone(),
                    key,
                    value,
                    normalized: Some(out.hidden),
                    next_mx_codes: Some(out.codes),
                    next_mx_scales: Some(out.scales),
                });
            }
        }
    }
    // Output projection: fold bias + residual add into the GEMM ADD epilogue
    // (1 op), then RMSNorm the already-residual-summed hidden state (1 op).
    // This keeps the launch count at 2 but removes the standalone residual
    // read/write pass that inplace_add_rms performed on the projection output.
    // Offline FP8 (`fp8_static`): the fused BF16 ADD-epilogue path cannot
    // consume F8E4M3 weights, so project through aclnnQuantMatmulV4 (the
    // recipe carries no bias) and add the residual separately.
    let mut gate_up_mx: Option<(Tensor, Tensor, usize, usize)> = None;
    let fused = if weights.output.weight.dtype() == DType::F8E4M3
        || is_mxfp4_weight(&weights.output)
    {
        // Fuse the MXFP4 output projection with the residual-add + RMSNorm +
        // MX quant epilogue when the custom kernel accepts the shape; the
        // standalone project + AddRmsNormDynamicMxQuant path stays as fallback.
        let mut fused_norm: Option<ResidualNormTensors> = None;
        if is_mxfp4_weight(&weights.output) && super::mxfp4::custom_on("lang_norm") {
            let rows = attention.shape().dims()[0] as usize;
            let k = attention.shape().dims()[1] as usize;
            let (in_codes, in_scales) =
                super::mxfp4::quantize_activation(ctx, &attention, rows, k)?;
            let (out_codes, out_scales) = super::mxfp4::alloc_activation(ctx, rows, k)?;
            let mut hidden = ctx.allocate_output(Shape::new(vec![rows, k]), DType::BF16)?;
            if super::mxfp4::gemm_add_rmsnorm_mx_quant(
                ctx,
                &in_codes,
                &in_scales,
                &weights.output,
                input,
                &weights.post_attention_norm_scale,
                &hidden,
                &out_codes,
                &out_scales,
                rows,
                k,
                rms_eps,
            )? {
                gate_up_mx = Some((out_codes, out_scales, rows, k));
                fused_norm = Some(ResidualNormTensors {
                    normalized: hidden.clone(),
                    hidden,
                });
            }
        }
        if let Some(result) = fused_norm {
            result
        } else {
            // Offline FP8 projection has no fused bias/residual epilogue. Route the
            // residual add and post-attention RMSNorm through one aclnnAddRmsNorm
            // launch instead of separate Add + RmsNorm kernels.
            let projected =
                project_quantized(ctx, policies, &attention, &weights.output, false)?;
            if is_mxfp4_weight(&weights.output) && super::mxfp4::custom_on("lang_norm") {
                let rows = projected.shape().dims()[0] as usize;
                let k = projected.shape().dims()[1] as usize;
                let (codes, scales) = super::mxfp4::alloc_activation(ctx, rows, k)?;
                let mut hidden = ctx.allocate_output(projected.shape().clone(), DType::BF16)?;
                super::mxfp4::add_rms_norm_dynamic_mx_quant(
                    ctx,
                    &projected,
                    input,
                    &weights.post_attention_norm_scale,
                    rms_eps,
                    rows,
                    k,
                    &codes,
                    &scales,
                    &mut hidden,
                )?;
                gate_up_mx = Some((codes, scales, rows, k));
                ResidualNormTensors {
                    normalized: hidden.clone(),
                    hidden,
                }
            } else {
                bias_residual_rms_bf16(
                    ctx,
                    &projected,
                    None,
                    input,
                    &weights.post_attention_norm_scale,
                    rms_eps,
                )?
            }
        }
    } else {
        let hidden = gemm_bias_add_bf16(
            ctx,
            policies,
            &attention,
            &weights.output.weight,
            weights.output.bias.as_ref(),
            input,
        )?;
        let normalized = rms_bf16(
            ctx,
            &hidden,
            &weights.post_attention_norm_scale,
            rms_eps,
        )?;
        ResidualNormTensors { hidden, normalized }
    };
    let mut down_mx: Option<(Tensor, Tensor, usize, usize)> = None;
    let activated = if weights.gate.channel_scales.is_none()
        && weights.up.channel_scales.is_none()
    {
        // Split gate/up halves: GELU is fused into the gate GEMM epilogue and
        // multiplied by the up GEMM output. This removes the bandwidth-bound
        // two-output GeGlu launch (and its throwaway gelu buffer).
        let gate = gemm_gelu_bf16(ctx, policies, &fused.normalized, &weights.gate.weight)?;
        gemm_mul_bf16(ctx, policies, &fused.normalized, &weights.up.weight, &gate)?
    } else if is_mxfp4_weight(&weights.gate_up)
        && is_mxfp4_weight(&weights.down)
        && super::mxfp4::custom_on("lang")
    {
        // Fused CatLASS MXFP4 gate_up GEMM + GeGLU + MX quant (two-slot UB
        // pipeline). Falls back to the split plain-GEMM + GeGLU path when
        // the fused kernel rejects the shape or library.
        let fused_out: Option<(Tensor, Tensor, usize, usize)> =
            if let Some((codes, scales, rows, k)) = &gate_up_mx {
                let n = weights.gate_up.weight.shape().dims()[0] as usize;
                let cols = n / 2;
                let (out_codes, out_scales) =
                    super::mxfp4::alloc_activation(ctx, *rows, cols)?;
                if super::mxfp4::gate_up_geglu_mx_quant(
                    ctx,
                    codes,
                    scales,
                    &weights.gate_up,
                    None,
                    *rows,
                    *k,
                    &out_codes,
                    &out_scales,
                )? {
                    Some((out_codes, out_scales, *rows, cols))
                } else {
                    None
                }
            } else {
                None
            };
        if let Some((codes, scales, rows, cols)) = fused_out {
            down_mx = Some((codes, scales, rows, cols));
            ctx.allocate_output(Shape::new(vec![rows, cols]), DType::BF16)?
        } else {
            let qmm = if let Some((codes, scales, rows, k)) = &gate_up_mx {
                super::mxfp4::project_precomputed(
                    ctx,
                    policies,
                    codes,
                    scales,
                    &weights.gate_up,
                    None,
                    *rows,
                    *k,
                    false,
                )?
            } else {
                project_quantized(ctx, policies, &fused.normalized, &weights.gate_up, false)?
            };
            let rows = qmm.shape().dims()[0] as usize;
            let two_n = qmm.shape().dims()[1] as usize;
            let cols = two_n / 2;
            let (codes, scales) = super::mxfp4::alloc_activation(ctx, rows, cols)?;
            super::mxfp4::geglu_mx_quant(ctx, &qmm, &codes, &scales, rows, cols)?;
            down_mx = Some((codes, scales, rows, cols));
            ctx.allocate_output(Shape::new(vec![rows, cols]), DType::BF16)?
        }
    } else {
        gemm_geglu_bf16(ctx, policies, &fused.normalized, &weights.gate_up)?
    };
    // Down-projection bias and the MLP residual add are both folded into the
    // GEMM ADD epilogue (1 op instead of matmul+bias+residual).
    // Offline FP8 (`fp8_static`): same dispatch as the output projection above
    // (aclnnQuantMatmulV4 + separate residual add; the six dynamic down_proj
    // sites additionally run DynamicQuant + pertokenScale inside `project`).
    let hidden = if weights.down.weight.dtype() == DType::F8E4M3 || is_mxfp4_weight(&weights.down) {
        if let (Some((codes, scales, rows, k)), Some(next_weight)) =
            (&down_mx, next_norm_weight)
        {
            if is_mxfp4_weight(&weights.down) && super::mxfp4::custom_on("lang_norm") {
                let out_shape = fused.hidden.shape().clone();
                let n = out_shape.dims().get(1).copied().unwrap_or(0) as usize;
                let (out_codes, out_scales) =
                    super::mxfp4::alloc_activation(ctx, *rows, n)?;
                let mut hidden_out = ctx.allocate_output(out_shape, DType::BF16)?;
                if super::mxfp4::gemm_add_rmsnorm_mx_quant(
                    ctx,
                    codes,
                    scales,
                    &weights.down,
                    &fused.hidden,
                    next_weight,
                    &hidden_out,
                    &out_codes,
                    &out_scales,
                    *rows,
                    *k,
                    rms_eps,
                )? {
                    return Ok(Bf16LanguageLayerOutput {
                        hidden: hidden_out.clone(),
                        key,
                        value,
                        normalized: Some(hidden_out),
                        next_mx_codes: Some(out_codes),
                        next_mx_scales: Some(out_scales),
                    });
                }
            }
        }
        let projected = if let Some((codes, scales, rows, k)) = &down_mx {
            super::mxfp4::project_precomputed(
                ctx,
                policies,
                codes,
                scales,
                &weights.down,
                None,
                *rows,
                *k,
                false,
            )?
        } else {
            project_quantized(ctx, policies, &activated, &weights.down, false)?
        };
        match next_norm_weight {
            Some(next_weight) => {
                if is_mxfp4_weight(&weights.down) && super::mxfp4::custom_on("lang_norm") {
                    let rows = projected.shape().dims()[0] as usize;
                    let k = projected.shape().dims()[1] as usize;
                    let (codes, scales) = super::mxfp4::alloc_activation(ctx, rows, k)?;
                    let mut hidden_out =
                        ctx.allocate_output(projected.shape().clone(), DType::BF16)?;
                    super::mxfp4::add_rms_norm_dynamic_mx_quant(
                        ctx,
                        &projected,
                        &fused.hidden,
                        next_weight,
                        rms_eps,
                        rows,
                        k,
                        &codes,
                        &scales,
                        &mut hidden_out,
                    )?;
                    return Ok(Bf16LanguageLayerOutput {
                        hidden: hidden_out.clone(),
                        key,
                        value,
                        normalized: Some(hidden_out),
                        next_mx_codes: Some(codes),
                        next_mx_scales: Some(scales),
                    });
                }
                // hidden = projected + residual, normalized = rms(hidden, next)
                // in one zero-copy aclnnInplaceAddRmsNorm launch (replaces the
                // standalone Add here plus the next layer's RmsNorm).
                let down = inplace_add_rms_bf16(
                    ctx,
                    projected,
                    &fused.hidden,
                    next_weight,
                    rms_eps,
                )?;
                return Ok(Bf16LanguageLayerOutput {
                    hidden: down.hidden,
                    key,
                    value,
                    normalized: Some(down.normalized),
                    next_mx_codes: None,
                    next_mx_scales: None,
                });
            }
            None => bias_residual_bf16(ctx, &projected, None, &fused.hidden)?,
        }
    } else {
        gemm_bias_add_bf16(
            ctx,
            policies,
            &activated,
            &weights.down.weight,
            weights.down.bias.as_ref(),
            &fused.hidden,
        )?
    };
    Ok(Bf16LanguageLayerOutput {
        hidden,
        key,
        value,
        normalized: None,
        next_mx_codes: None,
        next_mx_scales: None,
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
    gate_up_bias: &Tensor,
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
        None,
        None,
        true,
        attention_scale_weight,
        attention_gate,
        post_attention_scale_weight,
        mlp_gate,
        next_scale_weight,
        qkv_bias,
        gate_up_bias,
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
    attention_mx_codes: Option<&Tensor>,
    attention_mx_scales: Option<&Tensor>,
    emit_bf16_norm: bool,
    attention_scale_weight: &Tensor,
    attention_gate: &Tensor,
    post_attention_scale_weight: &Tensor,
    mlp_gate: &Tensor,
    next_scale_weight: &Tensor,
    qkv_bias: &Tensor,
    gate_up_bias: &Tensor,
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
    let mut owned_mx_qkv: Option<(Tensor, Tensor)> = None;
    if attention_mx_codes.is_none()
        && attention_mx_scales.is_none()
        && attention_normalized.is_none()
        && is_mxfp4_weight(&weights.qkv)
        && super::mxfp4::custom_on("qkv_rope")
    {
        let rows = input.shape().dims()[0] as usize;
        let k = input.shape().dims()[1] as usize;
        let (codes, scales) = super::mxfp4::alloc_activation(ctx, rows, k)?;
        if super::mxfp4::rmsnorm_mx_quant(
            ctx, input, attention_scale_weight, &codes, &scales, rows, k, rms_eps,
        )? {
            owned_mx_qkv = Some((codes, scales));
        }
    }
    let mx_qkv = match (&owned_mx_qkv, attention_mx_codes, attention_mx_scales) {
        (Some((c, s)), _, _) => Some((c, s)),
        (None, Some(c), Some(s)) if is_mxfp4_weight(&weights.qkv) => Some((c, s)),
        _ => None,
    };
    #[cfg(feature = "ascend-950-mxfp4")]
    if let Some((codes, scales)) = mx_qkv {
        if is_mxfp4_weight(&weights.qkv)
            && is_mxfp4_weight(&weights.output)
            && is_mxfp4_weight(&weights.gate_up)
            && is_mxfp4_weight(&weights.down)
            && config.num_heads == 8
            && config.num_kv_heads == 1
            && config.head_dim == 256
            && input.shape().dims() == [50, 1024]
            && kv_key_count == 1001
            && super::mxfp4::custom_on("qkv_rope")
            && super::mxfp4::custom_on("gate_add")
            && super::mxfp4::custom_on("gateup_geglu")
        {
            if let (Some(qkv_bs), Some(output_bs), Some(gateup_bs), Some(down_bs)) = (
                weights.qkv.channel_scales.as_ref(),
                weights.output.channel_scales.as_ref(),
                weights.gate_up.channel_scales.as_ref(),
                weights.down.channel_scales.as_ref(),
            ) {
                if let Some(out) = crate::ascend_pi05::backend::ops::action_layer_fused(
                    ctx,
                    codes,
                    scales,
                    &weights.qkv.weight,
                    qkv_bs,
                    qkv_bias,
                    position_offset,
                    rope_theta,
                    prefix_k,
                    prefix_v,
                    kv_cache_offset,
                    attention_gate,
                    &weights.output.weight,
                    output_bs,
                    input,
                    post_attention_scale_weight,
                    &weights.gate_up.weight,
                    gateup_bs,
                    gate_up_bias,
                    mlp_gate,
                    &weights.down.weight,
                    down_bs,
                    next_scale_weight,
                    emit_bf16_norm,
                    rms_eps,
                )? {
                    let crate::ascend_pi05::backend::ops::ActionLayerFusedOutput {
                        hidden,
                        codes,
                        scales,
                        norm_out,
                    } = out;
                    let next_normalized = norm_out.unwrap_or_else(|| hidden.clone());
                    return Ok(Bf16ActionLayerOutput {
                        hidden,
                        next_normalized,
                        next_mx_codes: if emit_bf16_norm { None } else { Some(codes) },
                        next_mx_scales: if emit_bf16_norm { None } else { Some(scales) },
                    });
                }
            }
        }
    }
    let normalized = if mx_qkv.is_some() {
        None
    } else {
        Some(match attention_normalized {
            Some(value) => value.clone(),
            None => rms_bf16(ctx, input, attention_scale_weight, rms_eps)?,
        })
    };

    // 2. QKV GEMM with folded shift bias: MatMulV3(normed, qkv_weight, qkv_bias)
    // MXFP4: QMM V5 on the packed codes; the adarms-folded bias rides the
    // split kernel (QMM V5 has no epilogue).
    let q = action_qkv_bf16(
        ctx,
        policies,
        weights,
        normalized.as_ref(),
        mx_qkv,
        qkv_bias,
        &config,
        rope_theta,
        position_offset,
        prefix_k,
        prefix_v,
        kv_cache_offset,
    )?;



    // 4. Cross-attention. On the MXFP4 action shape the fused PV epilogue
    // writes the output-projection activation codes/scales directly.
    let rows = input.shape().dims()[0];
    let (attention, attention_mx) = if is_mxfp4_weight(&weights.output)
        && q.shape().dims() == [rows, config.num_heads, config.head_dim]
        && kv_key_count == 1001
        && config.num_heads * config.head_dim == 2048
    {
        let (codes, scales) =
            mqa_action_quant_mx(ctx, &q, prefix_k, prefix_v, kv_key_count, rows)?;
        (None, Some((codes, scales)))
    } else {
        let attention = mqa_bf16(
            ctx,
            policies,
            &q,
            prefix_k,
            prefix_v,
            kv_key_count,
        )?
        .reshape(vec![rows, config.num_heads * config.head_dim])?;
        (Some(attention), None)
    };

    // 5-7. Output projection with gate multiply + residual add + RMSNorm fused
    // into the split-K reduce epilogue → hidden (residual), normalized (MLP).
    let fused = action_output_bf16(
        ctx,
        policies,
        weights,
        attention.as_ref(),
        attention_mx.as_ref(),
        attention_gate,
        input,
        post_attention_scale_weight,
        rms_eps,
    )?;


    // 8. MLP: merged gate/up GEMM + bias + GeGLU (2 ops vs 4).
    // MXFP4: QMM V5 + bias add + standalone GeGLU.
    let activated = action_gate_up_bf16(ctx, policies, weights, &fused, gate_up_bias)?;
    // 8-10. Down projection (gated mul) + residual add + RMSNorm fused into the
    // split-K reduce epilogue → hidden (residual), next_normalized.
    // MXFP4: QMM V5 + gate mul + inplace add-RMS.
    let fused = action_down_bf16(
        ctx,
        policies,
        weights,
        &activated,
        mlp_gate,
        &fused,
        next_scale_weight,
        rms_eps,
        emit_bf16_norm,
    )?;


    Ok(Bf16ActionLayerOutput {
        hidden: fused.hidden.clone(),
        next_normalized: fused.normalized.unwrap_or_else(|| fused.hidden.clone()),
        next_mx_codes: fused.codes,
        next_mx_scales: fused.scales,
    })
}

#[allow(clippy::too_many_arguments)]
fn action_qkv_bf16(
    ctx: &Context,
    policies: &L3Policies,
    weights: &Bf16DeviceActionLayer,
    normalized: Option<&Tensor>,
    mx_input: Option<(&Tensor, &Tensor)>,
    qkv_bias: &Tensor,
    config: &GemmaVariantConfig,
    rope_theta: f32,
    position_offset: usize,
    prefix_k: &Tensor,
    prefix_v: &Tensor,
    kv_cache_offset: usize,
) -> Result<Tensor> {
    #[cfg(feature = "ascend-950-mxfp4")]
    if is_mxfp4_weight(&weights.qkv) {
        let owned_mx;
        let mx_use = match mx_input {
            Some(pair) => Some(pair),
            None => {
                if super::mxfp4::custom_on("qkv_rope") {
                    if let Some(norm) = normalized {
                        let rows = norm.shape().dims()[0] as usize;
                        let k = norm.shape().dims()[1] as usize;
                        owned_mx = Some(super::mxfp4::quantize_activation(
                            ctx, norm, rows, k,
                        )?);
                        let (c, s) = owned_mx.as_ref().unwrap();
                        Some((c, s))
                    } else {
                        None
                    }
                } else {
                    None
                }
            }
        };
        if let Some((codes, scales)) = mx_use {
            let rows = codes.shape().dims()[0] / 2;
            let k = codes.shape().dims()[1] * 2;
            let n = weights.qkv.weight.shape().dims()[0] as usize;
            if super::mxfp4::custom_on("qkv_rope") {
                if let Some(q) = super::mxfp4::qkv_split_rope_mx(
                    ctx,
                    codes,
                    scales,
                    &weights.qkv,
                    qkv_bias,
                    config.num_heads,
                    config.num_kv_heads,
                    config.head_dim,
                    rope_theta,
                    position_offset,
                    prefix_k,
                    prefix_v,
                    kv_cache_offset,
                    rows,
                    k,
                    n,
                )? {
                    return Ok(q);
                }
            }
        }
        let qkv_out = match mx_input {
            Some((codes, scales)) => {
                let rows = codes.shape().dims()[0] / 2;
                let k = codes.shape().dims()[1] * 2;
                super::mxfp4::project_precomputed(
                    ctx,
                    policies,
                    codes,
                    scales,
                    &weights.qkv,
                    Some(qkv_bias),
                    rows,
                    k,
                    false,
                )?
            }
            None => super::mxfp4::project(
                ctx,
                policies,
                normalized.ok_or_else(|| {
                    Error::Other("action QKV MXFP4 path lacks an activation".into())
                })?,
                &weights.qkv,
                Some(qkv_bias),
                false,
            )?,
        };
        return split_qkv_rope_into_cache_bf16(
            ctx,
            &qkv_out,
            None,
            config.num_heads,
            config.num_kv_heads,
            config.head_dim,
            rope_theta,
            position_offset,
            prefix_k,
            prefix_v,
            kv_cache_offset,
        );
    }
    let normalized = normalized.ok_or_else(|| {
        Error::Other("action QKV BF16 path lacks an activation".into())
    })?;
    let qkv = gemm_bias_bf16(ctx, policies, normalized, &weights.qkv.weight, qkv_bias)?;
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
    )
}

fn action_output_bf16(
    ctx: &Context,
    policies: &L3Policies,
    weights: &Bf16DeviceActionLayer,
    attention: Option<&Tensor>,
    attention_mx: Option<&(Tensor, Tensor)>,
    attention_gate: &Tensor,
    residual: &Tensor,
    norm_weight: &Tensor,
    eps: f32,
) -> Result<ActionNormTensors> {
    #[cfg(feature = "ascend-950-mxfp4")]
    if is_mxfp4_weight(&weights.output) {
        if super::mxfp4::custom_on("gate_add") {
            if let Some((in_codes, in_scales)) = attention_mx {
                let rows = in_codes.shape().dims()[0] / 2;
                let k = in_codes.shape().dims()[1] * 2;
                let n = weights.output.weight.shape().dims()[0] as usize;
                let (codes, scales) = super::mxfp4::alloc_activation(ctx, rows, n)?;
                let mut hidden = ctx.allocate_output(Shape::new(vec![rows, n]), DType::BF16)?;
                if super::mxfp4::gemm_gate_add_rmsnorm_mx_quant(
                    ctx,
                    in_codes,
                    in_scales,
                    &weights.output,
                    attention_gate,
                    residual,
                    norm_weight,
                    &hidden,
                    &codes,
                    &scales,
                    rows,
                    k,
                    eps,
                )? {
                    return Ok(ActionNormTensors {
                        hidden,
                        normalized: None,
                        codes: Some(codes),
                        scales: Some(scales),
                    });
                }
            }
        }
        let projected = if let Some((codes, scales)) = attention_mx {
            let rows = codes.shape().dims()[0] / 2;
            let k = codes.shape().dims()[1] * 2;
            super::mxfp4::project_precomputed(
                ctx,
                policies,
                codes,
                scales,
                &weights.output,
                None,
                rows,
                k,
                false,
            )?
        } else {
            super::mxfp4::project(
                ctx,
                policies,
                attention.ok_or_else(|| {
                    Error::Other("action output MXFP4 path lacks an activation".into())
                })?,
                &weights.output,
                None,
                false,
            )?
        };
        let rows = projected.shape().dims()[0] as usize;
        let k = projected.shape().dims()[1] as usize;
        let (codes, scales) = super::mxfp4::alloc_activation(ctx, rows, k)?;
        let mut hidden = ctx.allocate_output(projected.shape().clone(), DType::BF16)?;
        if super::mxfp4::custom_on("gate_add") {
            super::mxfp4::dit_gate_add_rmsnorm_mx_quant(
                ctx,
                &projected,
                attention_gate,
                residual,
                norm_weight,
                &hidden,
                &codes,
                &scales,
                rows,
                eps,
            )?;
        } else {
            let gated = mul_bf16(ctx, &projected, attention_gate)?;
            super::mxfp4::add_rms_norm_dynamic_mx_quant(
                ctx, &gated, residual, norm_weight, eps, rows, k, &codes, &scales, &mut hidden,
            )?;
        }
        return Ok(ActionNormTensors {
            hidden,
            normalized: None,
            codes: Some(codes),
            scales: Some(scales),
        });
    }
    let attention = attention.ok_or_else(|| {
        Error::Other("action output BF16 path lacks an attention tensor".into())
    })?;
    let rn = gemm_mul_add_rms_bf16(
        ctx,
        policies,
        attention,
        &weights.output.weight,
        attention_gate,
        residual,
        norm_weight,
        eps,
    )?;
    Ok(ActionNormTensors {
        hidden: rn.hidden,
        normalized: Some(rn.normalized),
        codes: None,
        scales: None,
    })
}

fn action_gate_up_bf16(
    ctx: &Context,
    policies: &L3Policies,
    weights: &Bf16DeviceActionLayer,
    fused: &ActionNormTensors,
    gate_up_bias: &Tensor,
) -> Result<ActionActivated> {
    #[cfg(feature = "ascend-950-mxfp4")]
    if is_mxfp4_weight(&weights.gate_up) {
        if super::mxfp4::custom_on("gateup_geglu") {
            if let (Some(in_codes), Some(in_scales)) = (&fused.codes, &fused.scales) {
                let rows = in_codes.shape().dims()[0] / 2;
                let k = in_codes.shape().dims()[1] * 2;
                let n = weights.gate_up.weight.shape().dims()[0] as usize;
                let cols = n / 2;
                let mut scratch =
                    ctx.allocate_output(Shape::new(vec![rows, n]), DType::BF16)?;
                let (out_codes, out_scales) =
                    super::mxfp4::alloc_activation(ctx, rows, cols)?;
                if super::mxfp4::action_gateup_geglu_mx_quant(
                    ctx,
                    in_codes,
                    in_scales,
                    &weights.gate_up,
                    gate_up_bias,
                    &scratch,
                    &out_codes,
                    &out_scales,
                    rows,
                    k,
                )? {
                    return Ok(ActionActivated {
                        bf16: None,
                        codes: Some(out_codes),
                        scales: Some(out_scales),
                    });
                }
            }
        }
        // Fallback: QMM V5 has no bias/GeGLU epilogue: GEMM -> adarms-folded
        // bias add -> standalone GeGLU -> fused down-projection MX quant.
        let biased = match (&fused.codes, &fused.scales) {
            (Some(codes), Some(scales)) => {
                let rows = codes.shape().dims()[0] / 2;
                let k = codes.shape().dims()[1] * 2;
                super::mxfp4::project_precomputed(
                    ctx,
                    policies,
                    codes,
                    scales,
                    &weights.gate_up,
                    Some(gate_up_bias),
                    rows,
                    k,
                    false,
                )?
            }
            _ => super::mxfp4::project(
                ctx,
                policies,
                fused.normalized.as_ref().ok_or_else(|| {
                    Error::Other("action gate_up MXFP4 path lacks an activation".into())
                })?,
                &weights.gate_up,
                Some(gate_up_bias),
                false,
            )?,
        };
        if !super::mxfp4::custom_on("geglu") {
            let bf16 = geglu_pointwise_bf16(ctx, &biased)?;
            return Ok(ActionActivated { bf16: Some(bf16), codes: None, scales: None });
        }
        let rows = biased.shape().dims()[0] as usize;
        let two_n = biased.shape().dims()[1] as usize;
        let cols = two_n / 2;
        let (codes, scales) = super::mxfp4::alloc_activation(ctx, rows, cols)?;
        super::mxfp4::geglu_mx_quant(ctx, &biased, &codes, &scales, rows, cols)?;
        return Ok(ActionActivated {
            bf16: None,
            codes: Some(codes),
            scales: Some(scales),
        });
    }
    let normalized = fused.normalized.as_ref().ok_or_else(|| {
        Error::Other("action gate_up BF16 path lacks a normalized activation".into())
    })?;
    let bf16 = gemm_bias_geglu_bf16(
        ctx,
        policies,
        normalized,
        &weights.gate_up.weight,
        gate_up_bias,
    )?;
    Ok(ActionActivated {
        bf16: Some(bf16),
        codes: None,
        scales: None,
    })
}

fn action_down_bf16(
    ctx: &Context,
    policies: &L3Policies,
    weights: &Bf16DeviceActionLayer,
    activated: &ActionActivated,
    mlp_gate: &Tensor,
    fused: &ActionNormTensors,
    norm_weight: &Tensor,
    eps: f32,
    emit_bf16_norm: bool,
) -> Result<ActionNormTensors> {
    #[cfg(feature = "ascend-950-mxfp4")]
    if is_mxfp4_weight(&weights.down) {
        if emit_bf16_norm && super::mxfp4::custom_on("gate_add") {
            if let (Some(in_codes), Some(in_scales)) = (&activated.codes, &activated.scales) {
                let rows = in_codes.shape().dims()[0] / 2;
                let k = in_codes.shape().dims()[1] * 2;
                let n = weights.down.weight.shape().dims()[0] as usize;
                let (codes, scales) = super::mxfp4::alloc_activation(ctx, rows, n)?;
                let mut hidden = ctx.allocate_output(Shape::new(vec![rows, n]), DType::BF16)?;
                let mut norm_out = ctx.allocate_output(Shape::new(vec![rows, n]), DType::BF16)?;
                if super::mxfp4::gemm_gate_add_rmsnorm_mx_quant_norm(
                    ctx,
                    in_codes,
                    in_scales,
                    &weights.down,
                    mlp_gate,
                    &fused.hidden,
                    norm_weight,
                    &hidden,
                    &codes,
                    &scales,
                    &norm_out,
                    rows,
                    k,
                    eps,
                )? {
                    return Ok(ActionNormTensors {
                        hidden,
                        normalized: Some(norm_out),
                        codes: None,
                        scales: None,
                    });
                }
            }
        }
        if !emit_bf16_norm && super::mxfp4::custom_on("gate_add") {
            if let (Some(in_codes), Some(in_scales)) = (&activated.codes, &activated.scales) {
                let rows = in_codes.shape().dims()[0] / 2;
                let k = in_codes.shape().dims()[1] * 2;
                let n = weights.down.weight.shape().dims()[0] as usize;
                let (codes, scales) = super::mxfp4::alloc_activation(ctx, rows, n)?;
                let mut hidden = ctx.allocate_output(Shape::new(vec![rows, n]), DType::BF16)?;
                if super::mxfp4::gemm_gate_add_rmsnorm_mx_quant(
                    ctx,
                    in_codes,
                    in_scales,
                    &weights.down,
                    mlp_gate,
                    &fused.hidden,
                    norm_weight,
                    &hidden,
                    &codes,
                    &scales,
                    rows,
                    k,
                    eps,
                )? {
                    return Ok(ActionNormTensors {
                        hidden,
                        normalized: None,
                        codes: Some(codes),
                        scales: Some(scales),
                    });
                }
            }
        }
        let projected = match (&activated.codes, &activated.scales) {
            (Some(codes), Some(scales)) => {
                let rows = codes.shape().dims()[0] / 2;
                let k = codes.shape().dims()[1] * 2;
                super::mxfp4::project_precomputed(
                    ctx,
                    policies,
                    codes,
                    scales,
                    &weights.down,
                    None,
                    rows,
                    k,
                    false,
                )?
            }
            _ => super::mxfp4::project(
                ctx,
                policies,
                activated.bf16.as_ref().ok_or_else(|| {
                    Error::Other("action down MXFP4 path lacks an activation".into())
                })?,
                &weights.down,
                None,
                false,
            )?,
        };
        if emit_bf16_norm {
            let gated = mul_bf16(ctx, &projected, mlp_gate)?;
            let rn = inplace_add_rms_bf16(ctx, gated, &fused.hidden, norm_weight, eps)?;
            return Ok(ActionNormTensors {
                hidden: rn.hidden,
                normalized: Some(rn.normalized),
                codes: None,
                scales: None,
            });
        }
        let rows = projected.shape().dims()[0] as usize;
        let k = projected.shape().dims()[1] as usize;
        let (codes, scales) = super::mxfp4::alloc_activation(ctx, rows, k)?;
        let mut hidden = ctx.allocate_output(projected.shape().clone(), DType::BF16)?;
        if super::mxfp4::custom_on("gate_add") {
            super::mxfp4::dit_gate_add_rmsnorm_mx_quant(
                ctx,
                &projected,
                mlp_gate,
                &fused.hidden,
                norm_weight,
                &hidden,
                &codes,
                &scales,
                rows,
                eps,
            )?;
        } else {
            let gated = mul_bf16(ctx, &projected, mlp_gate)?;
            super::mxfp4::add_rms_norm_dynamic_mx_quant(
                ctx, &gated, &fused.hidden, norm_weight, eps, rows, k, &codes, &scales, &mut hidden,
            )?;
        }
        return Ok(ActionNormTensors {
            hidden,
            normalized: None,
            codes: Some(codes),
            scales: Some(scales),
        });
    }
    let bf16 = activated.bf16.as_ref().ok_or_else(|| {
        Error::Other("action down BF16 path lacks an activation".into())
    })?;
    let rn = gemm_mul_add_rms_bf16(
        ctx,
        policies,
        bf16,
        &weights.down.weight,
        mlp_gate,
        &fused.hidden,
        norm_weight,
        eps,
    )?;
    Ok(ActionNormTensors {
        hidden: rn.hidden,
        normalized: Some(rn.normalized),
        codes: None,
        scales: None,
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
    attention_scale_weight: &Tensor,
    attention_gate: &Tensor,
    post_attention_scale_weight: &Tensor,
    mlp_gate: &Tensor,
    next_scale_weight: &Tensor,
    qkv_bias: &Tensor,
    gate_up_bias: &Tensor,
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
    )?
    .reshape(vec![
        input.shape().dims()[0],
        config.num_heads * config.head_dim,
    ])?;
    let q_post_rope = q.clone();
    let attn_out = attention.clone();
    let attn_proj = gemm_mul_bf16(
        ctx,
        policies,
        &attention,
        &weights.output.weight,
        attention_gate,
    )?;
    let gated = attn_proj.clone();
    let fused = inplace_add_rms_bf16(
        ctx,
        gated,
        input,
        post_attention_scale_weight,
        rms_eps,
    )?;
    let post_attn_hidden = fused.hidden.clone();
    let post_attn_norm = fused.normalized.clone();
    let activated =
        gemm_bias_geglu_bf16(ctx, policies, &fused.normalized, &weights.gate_up.weight, gate_up_bias)?;
    let geglu_out = activated.clone();
    let mlp_proj = gemm_mul_bf16(ctx, policies, &activated, &weights.down.weight, mlp_gate)?;
    let gated = mlp_proj.clone();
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
            next_mx_codes: None,
            next_mx_scales: None,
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
        None,
        None,
        patches_per_view,
        heads,
        head_dim,
        layer_norm_eps,
    )
    .map(|(hidden, _)| hidden)
}

#[allow(clippy::too_many_arguments)]
fn vision_layer_bf16_with_policies(
    ctx: &Context,
    policies: &L3Policies,
    weights: &Bf16DeviceVisionBlock,
    input: &Tensor,
    precomp_norm1: Option<&(Tensor, Tensor)>,
    next_norm1: Option<(&Tensor, &Tensor)>,
    patches_per_view: usize,
    heads: usize,
    head_dim: usize,
    layer_norm_eps: f32,
) -> Result<(Tensor, Option<(Tensor, Tensor)>)> {
    let rows_v = input.shape().dims()[0];
    let cols_v = input.shape().dims()[1];
    #[cfg(feature = "ascend-950-mxfp4")]
    let mut norm1_mx: Option<(Tensor, Tensor)> = None;
    #[cfg(feature = "ascend-950-mxfp4")]
    let normalized = {
        if is_mxfp4_weight(&weights.qkv) && super::mxfp4::custom_on("vision_norm") {
            if let Some((codes, scales)) = precomp_norm1 {
                norm1_mx = Some((codes.clone(), scales.clone()));
                None
            } else {
                let (codes, scales) = super::mxfp4::alloc_activation(ctx, rows_v, cols_v)?;
                if super::mxfp4::layernorm_mx_quant(
                    ctx, input, None, None, &weights.norm1.weight, &weights.norm1.bias,
                    None, &codes, &scales, rows_v, cols_v, layer_norm_eps,
                )? {
                    norm1_mx = Some((codes, scales));
                    None
                } else {
                    Some(layer_bf16(ctx, input, &weights.norm1.weight,
                        &weights.norm1.bias, layer_norm_eps)?)
                }
            }
        } else {
            Some(layer_bf16(ctx, input, &weights.norm1.weight,
                &weights.norm1.bias, layer_norm_eps)?)
        }
    };
    #[cfg(not(feature = "ascend-950-mxfp4"))]
    let normalized = Some(layer_bf16(
        ctx,
        input,
        &weights.norm1.weight,
        &weights.norm1.bias,
        layer_norm_eps,
    )?);
    #[cfg(feature = "ascend-950-mxfp4")]
    let attention = vision_qkv_attention_bf16(
        ctx,
        policies,
        weights,
        normalized.as_ref(),
        norm1_mx.as_ref(),
        rows_v,
        heads,
        head_dim,
        patches_per_view,
    )?;
    #[cfg(not(feature = "ascend-950-mxfp4"))]
    let attention = vision_qkv_attention_bf16(
        ctx,
        policies,
        weights,
        normalized.as_ref().unwrap(),
        None,
        rows_v,
        heads,
        head_dim,
        patches_per_view,
    )?;
    // Fully fused post-attention chain (quant + outproj/norm2 + fc1 + fc2)
    // for the 26 layers that feed a next-layer norm1.
    #[cfg(feature = "ascend-950-mxfp4")]
    if is_mxfp4_weight(&weights.output)
        && is_mxfp4_weight(&weights.fc1)
        && is_mxfp4_weight(&weights.fc2)
        && super::mxfp4::custom_on("vision_norm")
        && super::mxfp4::custom_on("vision_fused")
        && rows_v == 768
        && cols_v == 1152
    {
        if let (Some((ng, nb)), Some(out_bs), Some(fc1_bs), Some(fc2_bs),
                Some(fc1_bias), Some(fc2_bias)) = (
            next_norm1,
            weights.output.channel_scales.as_ref(),
            weights.fc1.channel_scales.as_ref(),
            weights.fc2.channel_scales.as_ref(),
            weights.fc1.bias.as_ref(),
            weights.fc2.bias.as_ref(),
        ) {
            if let Some(out) = crate::ascend_pi05::backend::ops::vision_layer_post_fused(
                ctx,
                &attention,
                input,
                &weights.output.weight,
                out_bs,
                weights.output.bias.as_ref(),
                &weights.norm2.weight,
                &weights.norm2.bias,
                &weights.fc1.weight,
                fc1_bs,
                fc1_bias,
                &weights.fc2.weight,
                fc2_bs,
                fc2_bias,
                ng,
                nb,
                layer_norm_eps,
            )? {
                return Ok((out.hidden, Some((out.codes, out.scales))));
            }
        }
    }
    // Output projection + residual-add/LayerNorm, fused with the fc1 MX quant
    // when a custom kernel is available (otherwise the existing two-op path).
    let mut fused = None;
    #[cfg(feature = "ascend-950-mxfp4")]
    let mut fc1_mx: Option<(Tensor, Tensor)> = None;
    #[cfg(not(feature = "ascend-950-mxfp4"))]
    let fc1_mx: Option<(Tensor, Tensor)> = None;
    #[cfg(feature = "ascend-950-mxfp4")]
    if is_mxfp4_weight(&weights.output) && super::mxfp4::custom_on("vision_norm") {
        let mut fused_ok = false;
        let (acodes, ascales) =
            super::mxfp4::quantize_activation(ctx, &attention, rows_v, cols_v)?;
        {
            let (codes, scales) = super::mxfp4::alloc_activation(ctx, rows_v, cols_v)?;
            let mut hidden = ctx.allocate_output(input.shape().clone(), DType::BF16)?;
            if super::mxfp4::vision_outproj_gemm_norm_mx_quant(
                ctx, &acodes, &ascales, &weights.output, input,
                &weights.norm2.weight, &weights.norm2.bias, &hidden, &codes, &scales,
                rows_v, cols_v, cols_v,
            )? {
                fused = Some(ResidualNormTensors { hidden, normalized: attention.clone() });
                fc1_mx = Some((codes, scales));
                fused_ok = true;
            }
        }
        if !fused_ok {
            let projected =
                super::mxfp4::project(ctx, policies, &attention, &weights.output, None, false)?;
            let (codes, scales) = super::mxfp4::alloc_activation(ctx, rows_v, cols_v)?;
            let mut hidden = ctx.allocate_output(input.shape().clone(), DType::BF16)?;
            if super::mxfp4::layernorm_mx_quant(
                ctx, &projected, Some(input), weights.output.bias.as_ref(),
                &weights.norm2.weight, &weights.norm2.bias, Some(&hidden), &codes, &scales,
                rows_v, cols_v, layer_norm_eps,
            )? {
                fused = Some(ResidualNormTensors { hidden, normalized: projected });
                fc1_mx = Some((codes, scales));
            }
        }
    }
    let fused = match fused {
        Some(f) => f,
        None => vision_residual_norm_bf16(
            ctx,
            policies,
            weights,
            &attention,
            input,
            layer_norm_eps,
        )?,
    };
    let activation = vision_fc1_bf16(ctx, policies, weights, &fused, fc1_mx.as_ref())?;
    let mut next_mx = None;
    let hidden = vision_fc2_bf16(
        ctx, policies, weights, &activation, &fused, next_norm1, &mut next_mx,
    )?;
    Ok((hidden, next_mx))
}

#[allow(clippy::too_many_arguments)]
#[allow(clippy::too_many_arguments)]
fn vision_qkv_attention_bf16(
    ctx: &Context,
    policies: &L3Policies,
    weights: &Bf16DeviceVisionBlock,
    normalized: Option<&Tensor>,
    qkv_mx: Option<&(Tensor, Tensor)>,
    rows: usize,
    heads: usize,
    head_dim: usize,
    patches_per_view: usize,
) -> Result<Tensor> {
    #[cfg(feature = "ascend-950-mxfp4")]
    if is_mxfp4_weight(&weights.qkv) {
        if let (Some((codes, scales)), Some(bias)) = (qkv_mx, weights.qkv.bias.as_ref()) {
            let mx_rows = codes.shape().dims()[0] / 2;
            let kdim = codes.shape().dims()[1] * 2;
            let n = weights.qkv.weight.shape().dims()[0] as usize;
            let qshape = Shape::new(vec![mx_rows, heads, head_dim]);
            let mut q = ctx.allocate_output(qshape.clone(), DType::BF16)?;
            let mut k = ctx.allocate_output(qshape.clone(), DType::BF16)?;
            let mut v = ctx.allocate_output(qshape, DType::BF16)?;
            if super::mxfp4::vision_qkv_split_mx(
                ctx, codes, scales, &weights.qkv, bias, &q, &k, &v,
                mx_rows, kdim, n,
            )? {
                return Ok(mha_bf16(ctx, policies, &q, &k, &v, patches_per_view)?
                    .reshape(vec![rows, heads * head_dim])?);
            }
        }
        let qkv_out = match qkv_mx {
            Some((codes, scales)) => {
                let mx_rows = codes.shape().dims()[0] / 2;
                let k = codes.shape().dims()[1] * 2;
                super::mxfp4::project_precomputed(
                    ctx,
                    policies,
                    codes,
                    scales,
                    &weights.qkv,
                    None,
                    mx_rows,
                    k,
                    false,
                )?
            }
            None => super::mxfp4::project(
                ctx,
                policies,
                normalized.ok_or_else(|| {
                    Error::Other("vision QKV MXFP4 path lacks an activation".into())
                })?,
                &weights.qkv,
                None,
                false,
            )?,
        };
        let split = split_qkv_bias_bf16(
            ctx,
            &qkv_out,
            weights.qkv.bias.as_ref(),
            heads,
            head_dim,
        )?;
        return Ok(mha_bf16(ctx, policies, &split.q, &split.k, &split.v, patches_per_view)?
            .reshape(vec![rows, heads * head_dim])?);
    }
    let normalized = normalized.ok_or_else(|| {
        Error::Other("vision QKV BF16 path lacks an activation".into())
    })?;
    let fused_qkv = l3_gemm_qkv_split(
        ctx,
        normalized,
        &weights.qkv.weight,
        weights.qkv.bias.as_ref(),
        heads,
        head_dim,
        heads,
    )?;
    let attention = if let Some((q, k, v)) = fused_qkv {
        mha_bf16(ctx, policies, &q, &k, &v, patches_per_view)?
    } else {
        let qkv = match weights.qkv.bias.as_ref() {
            Some(bias) => gemm_bias_bf16(ctx, policies, normalized, &weights.qkv.weight, bias)?,
            None => gemm_bf16(ctx, policies, normalized, &weights.qkv)?,
        };
        let qkv = split_qkv_bias_bf16(ctx, &qkv, None, heads, head_dim)?;
        mha_bf16(ctx, policies, &qkv.q, &qkv.k, &qkv.v, patches_per_view)?
    };
    Ok(attention.reshape(vec![rows, heads * head_dim])?)
}

fn vision_residual_norm_bf16(
    ctx: &Context,
    policies: &L3Policies,
    weights: &Bf16DeviceVisionBlock,
    attention: &Tensor,
    input: &Tensor,
    layer_norm_eps: f32,
) -> Result<ResidualNormTensors> {
    #[cfg(feature = "ascend-950-mxfp4")]
    if is_mxfp4_weight(&weights.output) {
        let projected =
            super::mxfp4::project(ctx, policies, attention, &weights.output, None, false)?;
        return bias_residual_layer_bf16(
            ctx,
            &projected,
            weights.output.bias.as_ref(),
            input,
            &weights.norm2.weight,
            &weights.norm2.bias,
            layer_norm_eps,
        );
    }
    let hidden = gemm_bias_add_bf16(
        ctx,
        policies,
        attention,
        &weights.output.weight,
        weights.output.bias.as_ref(),
        input,
    )?;
    let normalized = layer_bf16(
        ctx,
        &hidden,
        &weights.norm2.weight,
        &weights.norm2.bias,
        layer_norm_eps,
    )?;
    Ok(ResidualNormTensors { hidden, normalized })
}

fn vision_fc1_bf16(
    ctx: &Context,
    policies: &L3Policies,
    weights: &Bf16DeviceVisionBlock,
    fused: &ResidualNormTensors,
    fc1_mx: Option<&(Tensor, Tensor)>,
) -> Result<VisionActivation> {
    #[cfg(feature = "ascend-950-mxfp4")]
    if is_mxfp4_weight(&weights.fc1) {
        if super::mxfp4::custom_on("vision_fused") {
            if let (Some((in_codes, in_scales)), Some(bias)) =
                (fc1_mx, weights.fc1.bias.as_ref())
            {
                let mx_rows = in_codes.shape().dims()[0] / 2;
                let k = in_codes.shape().dims()[1] * 2;
                let (out_codes, out_scales) =
                    super::mxfp4::alloc_activation(ctx, mx_rows, 4352)?;
                if super::mxfp4::vit_fc1_gemm_gelu_mx_quant(
                    ctx,
                    in_codes,
                    in_scales,
                    &weights.fc1,
                    bias,
                    &out_codes,
                    &out_scales,
                    mx_rows,
                    k,
                )? {
                    return Ok(VisionActivation {
                        bf16: None,
                        codes: Some(out_codes),
                        scales: Some(out_scales),
                    });
                }
            }
        }
        let projected = match fc1_mx {
            Some((codes, scales)) => {
                let mx_rows = codes.shape().dims()[0] / 2;
                let k = codes.shape().dims()[1] * 2;
                super::mxfp4::project_precomputed(
                    ctx,
                    policies,
                    codes,
                    scales,
                    &weights.fc1,
                    weights.fc1.bias.as_ref(),
                    mx_rows,
                    k,
                    false,
                )?
            }
            None => super::mxfp4::project(
                ctx,
                policies,
                &fused.normalized,
                &weights.fc1,
                weights.fc1.bias.as_ref(),
                false,
            )?,
        };
        if !super::mxfp4::custom_on("vision") {
            let bf16 = bias_activation_bf16(ctx, &projected, None, PointwiseActivation::Gelu)?;
            return Ok(VisionActivation { bf16: Some(bf16), codes: None, scales: None });
        }
        let rows = projected.shape().dims()[0] as usize;
        let k_kernel = 4352usize;
        let (codes, scales) = super::mxfp4::alloc_activation(ctx, rows, k_kernel)?;
        super::mxfp4::vit_gelu_pad_mx_quant(ctx, &projected, &codes, &scales, rows)?;
        return Ok(VisionActivation {
            bf16: None,
            codes: Some(codes),
            scales: Some(scales),
        });
    }
    let activation = match weights.fc1.bias.as_ref() {
        Some(bias) => gemm_bias_bf16(ctx, policies, &fused.normalized, &weights.fc1.weight, bias)?,
        None => gemm_bf16(ctx, policies, &fused.normalized, &weights.fc1)?,
    };
    let bf16 = bias_activation_bf16(ctx, &activation, None, PointwiseActivation::Gelu)?;
    Ok(VisionActivation {
        bf16: Some(bf16),
        codes: None,
        scales: None,
    })
}

fn vision_fc2_bf16(
    ctx: &Context,
    policies: &L3Policies,
    weights: &Bf16DeviceVisionBlock,
    activation: &VisionActivation,
    fused: &ResidualNormTensors,
    next_norm1: Option<(&Tensor, &Tensor)>,
    next_mx: &mut Option<(Tensor, Tensor)>,
) -> Result<Tensor> {
    #[cfg(feature = "ascend-950-mxfp4")]
    if is_mxfp4_weight(&weights.fc2) {
        if let (Some(codes), Some(scales), Some((gamma, beta))) =
            (&activation.codes, &activation.scales, next_norm1)
        {
            let rows = codes.shape().dims()[0] / 2;
            let k = codes.shape().dims()[1] * 2;
            let cols = weights.fc2.weight.shape().dims()[0] as usize;
            if super::mxfp4::custom_on("vision_norm") && cols == 1152 {
                let (ncodes, nscales) = super::mxfp4::alloc_activation(ctx, rows, cols)?;
                let mut hidden =
                    ctx.allocate_output(Shape::new(vec![rows, cols]), DType::BF16)?;
                if super::mxfp4::vision_fc2_gemm_add_norm_mx_quant(
                    ctx, codes, scales, &weights.fc2, &fused.hidden, gamma, beta,
                    &hidden, &ncodes, &nscales, rows, k, cols,
                )? {
                    *next_mx = Some((ncodes, nscales));
                    return Ok(hidden);
                }
            }
        }
        let projected = match (&activation.codes, &activation.scales) {
            (Some(codes), Some(scales)) => {
                let rows = codes.shape().dims()[0] / 2;
                let k = codes.shape().dims()[1] * 2;
                super::mxfp4::project_precomputed(
                    ctx,
                    policies,
                    codes,
                    scales,
                    &weights.fc2,
                    weights.fc2.bias.as_ref(),
                    rows,
                    k,
                    false,
                )?
            }
            _ => {
                // The exporter zero-pads the fc2 kernel K (4304 -> 4352) so
                // the E8M0 block scales form `[K/64, 2]` pairs; pad the
                // activation to the kernel width before quantizing.
                let bf16 = activation.bf16.as_ref().ok_or_else(|| {
                    Error::Other("vision fc2 MXFP4 path lacks an activation".into())
                })?;
                let k = bf16.shape().dims()[1];
                let k_kernel = (k + 63) / 64 * 64;
                let quant_in = mx_pad_k_zeros_bf16(ctx, bf16, k_kernel)?;
                super::mxfp4::project(
                    ctx,
                    policies,
                    &quant_in,
                    &weights.fc2,
                    weights.fc2.bias.as_ref(),
                    false,
                )?
            }
        };
        return bias_residual_bf16(ctx, &projected, None, &fused.hidden);
    }
    let bf16 = activation.bf16.as_ref().ok_or_else(|| {
        Error::Other("vision fc2 BF16 path lacks an activation".into())
    })?;
    gemm_bias_add_bf16(
        ctx,
        policies,
        bf16,
        &weights.fc2.weight,
        weights.fc2.bias.as_ref(),
        &fused.hidden,
    )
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
    #[derive(Clone)]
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
        /// Per-layer merged gate_up bias = gate_up_weight^T @ post_shift (+ orig bias).
        pub gate_up_bias: Vec<Tensor>,
        /// action_out bias = action_out_weight^T @ final_shift + orig bias.
        pub action_out_bias: Tensor,
    }

    pub struct Bf16Blocks {
        /// Modulation tables depend only on the fixed flow-matching time
        /// schedule, so they are constant-folded once at load instead of
        /// being rebuilt inside every timed inference.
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
            mut policies: L3Policies,
        ) -> Result<Self> {
            // The MXFP4 backbone is tuned against `aclnnFusedMatmul` for its
            // non-MX BF16 GEMMs (vision tower, connector, action IO): the
            // reference 11.7 ms op summary runs 14 fused matmuls and no plain
            // `aclnnMatmul`. The repository-wide 2026-12-09 decision to prefer
            // MatMulV3 belongs to the BF16/FP8 builds and is deliberately not
            // applied here.
            policies.gemm.impl_preference =
                crate::ascend_pi05::backend::ops::GemmImpl::AclnnFusedMatmul;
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
            let embeddings = crate::ascend_pi05::model::model::upload_time_embeddings_bf16(
                &blocks.config,
                &blocks.backend,
            )?;
            blocks.static_modulation =
                Some(blocks.prepare_all_modulation_materialized(&embeddings)?);
            crate::ascend_pi05::backend::synchronize(&blocks.backend)?;
            Ok(blocks)
        }

        /// Device weights, for the INT8 calibration pass that re-quantizes a
        /// loaded model in place.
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
            let mut precomp_norm1: Option<(Tensor, Tensor)> = None;
            for i in 0..self.weights.vision_layers.len() {
                let layer = &self.weights.vision_layers[i];
                let next_norm1 = self.weights.vision_layers.get(i + 1)
                    .map(|next| (&next.norm1.weight, &next.norm1.bias));
                let (next_hidden, next_mx) = vision_layer_bf16_with_policies(
                    self.ctx(), &self.policies, layer, &hidden,
                    precomp_norm1.as_ref(), next_norm1,
                    self.config.patches_per_view(), self.config.vision_heads,
                    self.config.vision_head_dim, self.config.layer_norm_eps,
                )?;
                hidden = next_hidden;
                precomp_norm1 = next_mx;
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
                    &self.weights.multimodal_projector,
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
            let mut normalized: Option<Tensor> = None;
            let mut mx_state: Option<(Tensor, Tensor)> = None;
            for (index, layer) in self.weights.language_layers.iter().enumerate() {
                let next_norm = self
                    .weights
                    .language_layers
                    .iter()
                    .nth(index + 1)
                    .map(|next| &next.input_norm_scale);
                let (mc, ms) = match &mx_state {
                    Some((c, s)) => (Some(c), Some(s)),
                    None => (None, None),
                };
                let output = language_layer_bf16_with_policies(
                    self.ctx(),
                    &self.policies,
                    self.config.language,
                    layer,
                    &hidden,
                    index + 1 < self.config.language.depth,
                    0,
                    self.config.rms_norm_eps,
                    self.config.rope_theta,
                    None,
                    next_norm,
                    normalized.as_ref(),
                    mc,
                    ms,
                )?;
                hidden = output.hidden;
                normalized = output.normalized;
                mx_state = match (output.next_mx_codes, output.next_mx_scales) {
                    (Some(c), Some(s)) => Some((c, s)),
                    _ => None,
                };
                layer_outputs.push(hidden.clone());
                let cache_rows = prefix.shape().dims()[0] + self.config.action_horizon;
                keys.push(l3_reserve_prefix(self.ctx(), &output.key, cache_rows)?);
                values.push(l3_reserve_prefix(self.ctx(), &output.value, cache_rows)?);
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
            history: &mut super::super::DenoiseHistory,
        ) -> Result<(Tensor, Vec<Tensor>, Option<Bf16ActionLayerInternals>)> {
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
                    &self.weights.action_in,
                )?,
            };
            let mut layer_outputs = Vec::with_capacity(self.config.action_expert.depth + 1);
            layer_outputs.push(hidden.clone());
            let mut attention_normalized = None;
            let mut attention_mx: Option<(Tensor, Tensor)> = None;
            let mut first_block_internals: Option<Bf16ActionLayerInternals> = None;
            for index in 0..self.config.action_expert.depth {
                let layer = &self.weights.action_layers[index];
                let next_scale_weight = if index + 1 < self.config.action_expert.depth {
                    &modulation.attention_scale_weight[index + 1]
                } else {
                    &modulation.final_norm_scale_weight
                };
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
                        &modulation.gate_up_bias[index],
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
                    attention_mx = match (output.next_mx_codes, output.next_mx_scales) {
                        (Some(c), Some(s)) => Some((c, s)),
                        _ => None,
                    };
                    first_block_internals = Some(internals);
                } else {
                    let (mx_c, mx_s) = match &attention_mx {
                        Some((c, s)) => (Some(c), Some(s)),
                        None => (None, None),
                    };
                    let output = action_layer_bf16_with_policies(
                        self.ctx(),
                        &self.policies,
                        self.config.action_expert,
                        layer,
                        &hidden,
                        attention_normalized.as_ref(),
                        mx_c,
                        mx_s,
                        index + 1 == self.config.action_expert.depth,
                        &modulation.attention_scale_weight[index],
                        &modulation.attention_gate[index],
                        &modulation.post_attention_scale_weight[index],
                        &modulation.mlp_gate[index],
                        next_scale_weight,
                        &modulation.qkv_bias[index],
                        &modulation.gate_up_bias[index],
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
                    attention_mx = match (output.next_mx_codes, output.next_mx_scales) {
                        (Some(c), Some(s)) => Some((c, s)),
                        _ => None,
                    };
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
            let (combined, step_dt) = history.update(
                self.ctx(),
                self.config.denoise_solver,
                velocity,
                dt,
            )?;
            let next_state = euler_update_bf16(self.ctx(), state, &combined, step_dt)?;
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
            let mut precomp_norm1: Option<(Tensor, Tensor)> = None;
            for i in 0..self.weights.vision_layers.len() {
                let layer = &self.weights.vision_layers[i];
                let next_norm1 = self.weights.vision_layers.get(i + 1)
                    .map(|next| (&next.norm1.weight, &next.norm1.bias));
                let (next_hidden, next_mx) = vision_layer_bf16_with_policies(
                    self.ctx(), &self.policies, layer, &hidden,
                    precomp_norm1.as_ref(), next_norm1,
                    self.config.patches_per_view(), self.config.vision_heads,
                    self.config.vision_head_dim, self.config.layer_norm_eps,
                )?;
                hidden = next_hidden;
                precomp_norm1 = next_mx;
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
                    &self.weights.multimodal_projector,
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
            let mut normalized: Option<Tensor> = None;
            let mut mx_state: Option<(Tensor, Tensor)> = None;
            for (index, layer) in self.weights.language_layers.iter().enumerate() {
                let cache_rows = prefix.shape().dims()[0] + self.config.action_horizon;
                let kv_width = self.config.language.num_kv_heads
                    * self.config.language.head_dim;
                let key_cache = self.ctx().allocate_output(
                    Shape::new(vec![cache_rows, kv_width]),
                    DType::BF16,
                )?;
                let value_cache = self.ctx().allocate_output(
                    Shape::new(vec![cache_rows, kv_width]),
                    DType::BF16,
                )?;
                let next_norm = self
                    .weights
                    .language_layers
                    .iter()
                    .nth(index + 1)
                    .map(|next| &next.input_norm_scale);
                let (mc, ms) = match &mx_state {
                    Some((c, s)) => (Some(c), Some(s)),
                    None => (None, None),
                };
                let output = language_layer_bf16_with_policies(
                    self.ctx(),
                    &self.policies,
                    self.config.language,
                    layer,
                    &hidden,
                    index + 1 < self.config.language.depth,
                    0,
                    self.config.rms_norm_eps,
                    self.config.rope_theta,
                    Some((&key_cache, &value_cache)),
                    next_norm,
                    normalized.as_ref(),
                    mc,
                    ms,
                )?;
                hidden = output.hidden;
                normalized = output.normalized;
                mx_state = match (output.next_mx_codes, output.next_mx_scales) {
                    (Some(c), Some(s)) => Some((c, s)),
                    _ => None,
                };
                keys.push(key_cache);
                values.push(value_cache);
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

        /// Compute modulation vector = dense(cond) + bias, then reshape to 1D.
        /// Output shape: [3 * hidden] (scale, shift, gate concatenated).
        fn modulation_raw(&self, conditioning: &Tensor, weights: &Bf16LinearWeights) -> Result<Tensor> {
            let projected = gemm_bf16(self.ctx(), &self.policies, conditioning, weights)?;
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
            let folded = gemm_bf16(self.ctx(), &self.policies, &shift_2d, &Bf16LinearWeights::new_without_fp8(weight.clone()))?;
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

        fn prepare_step_modulation(&self, time_embedding: &Tensor) -> Result<Bf16StepModulation> {
            let conditioning = self.conditioning(time_embedding)?;
            let depth = self.config.action_expert.depth;
            let mut attention_scale_weight = Vec::with_capacity(depth);
            let mut attention_gate = Vec::with_capacity(depth);
            let mut post_attention_scale_weight = Vec::with_capacity(depth);
            let mut mlp_gate = Vec::with_capacity(depth);
            let mut qkv_bias = Vec::with_capacity(depth);
            let mut gate_up_bias = Vec::with_capacity(depth);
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
                gate_up_bias.push(self.fold_shift_to_bias(
                    &shift, &layer.gate_up.weight, layer.gate_up.bias.as_ref())?);
            }
            let raw = self.modulation_raw(&conditioning, &self.weights.action_final_modulation)?;
            let (scale, shift, _gate) = self.split_modulation(&raw)?;
            let final_norm_scale_weight = self.add_one_bf16(&scale)?;
            let action_out_bias = self.fold_shift_to_bias(
                &shift, &self.weights.action_out.weight,
                self.weights.action_out.bias.as_ref())?;
            Ok(Bf16StepModulation {
                attention_scale_weight,
                attention_gate,
                post_attention_scale_weight,
                mlp_gate,
                final_norm_scale_weight,
                qkv_bias,
                gate_up_bias,
                action_out_bias,
            })
        }

        /// Constant-folded per-step modulation computed once at load.
        pub(in crate::ascend_pi05) fn static_modulation(
            &self,
        ) -> Option<&[Bf16StepModulation]> {
            self.static_modulation.as_deref()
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
            let mut gate_up_bias = vec![Vec::with_capacity(depth); steps];
            let mut final_norm_scale_weight = vec![Vec::with_capacity(1); steps];
            let mut action_out_bias = vec![Vec::with_capacity(1); steps];
            // Keep the batched `1 + scale` buffers alive until every per-step
            // row view has been consumed (the row views borrow these buffers).
            let mut scale_keepalive: Vec<Tensor> = Vec::new();

            for layer in &self.weights.action_layers {
                // input modulation raw [steps, 3*hidden]; recover each step's
                // row ([3*hidden], row-major contiguous) then use the 1D split.
                let raw = self.modulation_raw_batched(&cond, &layer.input_modulation)?;
                // Batch the `1 + scale` epilogue over all steps: one Adds
                // launch per layer instead of one per (step, layer).
                let scale_batched = self.slice_column_range(&raw, 0, hidden)?;
                let scale_batched = self.add_one_batched(&scale_batched)?;
                scale_keepalive.push(scale_batched.clone());
                for s in 0..steps {
                    let row = self.row_tensor(&raw, s, vec![3 * hidden])?;
                    let (_scale, _shift, gate) = self.split_modulation(&row)?;
                    let scale_w = self.row_tensor(&scale_batched, s, vec![hidden])?;
                    let scale_w = if materialize {
                        self.materialize_bf16(&scale_w)?
                    } else {
                        scale_w
                    };
                    attention_scale_weight[s].push(scale_w);
                    let _ = materialize;
                    let gate = self.expand_gate_rows(&gate)?;
                    attention_gate[s].push(gate);
                }
                // MXFP4 expert: the fold GEMM consumes the dequantized BF16
                // copy (`fold_qkv`); the W4A4 runtime path is untouched.
                let qkv_fold_w = layer
                    .fold_qkv
                    .as_ref()
                    .map(|f| &f.weight)
                    .unwrap_or(&layer.qkv.weight);
                let qkv_bs = self.fold_shift_batched(
                    &raw,
                    qkv_fold_w,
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
                let scale_batched = self.slice_column_range(&raw, 0, hidden)?;
                let scale_batched = self.add_one_batched(&scale_batched)?;
                scale_keepalive.push(scale_batched.clone());
                for s in 0..steps {
                    let row = self.row_tensor(&raw, s, vec![3 * hidden])?;
                    let (_scale, _shift, gate) = self.split_modulation(&row)?;
                    let scale_w = self.row_tensor(&scale_batched, s, vec![hidden])?;
                    let scale_w = if materialize {
                        self.materialize_bf16(&scale_w)?
                    } else {
                        scale_w
                    };
                    post_attention_scale_weight[s].push(scale_w);
                    let gate = self.expand_gate_rows(&gate)?;
                    mlp_gate[s].push(gate);
                }
                // Slice the post-attention shift column once; the merged
                // gate/up fold gemm consumes it directly.
                let shift_batched = self.slice_shift_column(&raw, hidden)?;
                // MXFP4 expert: dequantized BF16 copy for the fold GEMM.
                let gate_up_fold_w = layer
                    .fold_gate_up
                    .as_ref()
                    .map(|f| &f.weight)
                    .unwrap_or(&layer.gate_up.weight);
                let gate_up_bs = self.fold_shift_batched(
                    &raw, gate_up_fold_w, layer.gate_up.bias.as_ref(), hidden,
                    Some(&shift_batched), materialize,
                )?;
                for s in 0..steps {
                    gate_up_bias[s].push(gate_up_bs[s].clone());
                }
            }
            // final + action_out (per-step independent)
            let raw = self.modulation_raw_batched(&cond, &self.weights.action_final_modulation)?;
            let scale_batched = self.slice_column_range(&raw, 0, hidden)?;
            let scale_batched = self.add_one_batched(&scale_batched)?;
            scale_keepalive.push(scale_batched.clone());
            for s in 0..steps {
                let scale_w = self.row_tensor(&scale_batched, s, vec![hidden])?;
                let scale_w = if materialize {
                    self.materialize_bf16(&scale_w)?
                } else {
                    scale_w
                };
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

            let mxfp4_action = self.weights.action_layers.first().is_some_and(|l| {
                l.qkv.weight.dtype() == DType::E2M1Pair
            });
            let mut modulations = Vec::with_capacity(steps);
            drop(scale_keepalive);
            for s in 0..steps {
                let mut qkv_bs = std::mem::take(&mut qkv_bias[s]);
                let mut gate_up_bs = std::mem::take(&mut gate_up_bias[s]);
                if mxfp4_action {
                    // aclnnQuantMatmulV5 MX bias must be DT_FLOAT.
                    for b in qkv_bs.iter_mut().chain(gate_up_bs.iter_mut()) {
                        let mut f32_out = self.ctx().allocate_output(
                            b.shape().clone(), DType::F32)?;
                        crate::ascend_pi05::backend::ops::cast(
                            self.ctx(), b, DType::F32, &mut f32_out)?;
                        *b = f32_out;
                    }
                }
                modulations.push(Bf16StepModulation {
                    attention_scale_weight: std::mem::take(&mut attention_scale_weight[s]),
                    attention_gate: std::mem::take(&mut attention_gate[s]),
                    post_attention_scale_weight: std::mem::take(
                        &mut post_attention_scale_weight[s],
                    ),
                    mlp_gate: std::mem::take(&mut mlp_gate[s]),
                    final_norm_scale_weight: std::mem::take(&mut final_norm_scale_weight[s])
                        .remove(0),
                    qkv_bias: qkv_bs,
                    gate_up_bias: gate_up_bs,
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
            let hidden = gemm_bf16(self.ctx(), &self.policies, embs, &self.weights.time_mlp_in)?;
            let hidden = bias_activation_bf16(
                self.ctx(),
                &hidden,
                self.weights.time_mlp_in.bias.as_ref(),
                PointwiseActivation::Silu,
            )?;
            let output = gemm_bf16(self.ctx(), &self.policies, &hidden, &self.weights.time_mlp_out)?;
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
            let projected = gemm_bf16(self.ctx(), &self.policies, conditioning, weights)?;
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

        /// Slice `cols` contiguous columns starting at `start` out of a
        /// `modulation_raw` output `[steps, 3*hidden]` (row-major). Pure copy.
        fn slice_column_range(
            &self,
            raw: &Tensor,
            start: usize,
            cols: usize,
        ) -> Result<Tensor> {
            let dims = raw.shape().dims();
            let steps = dims[0];
            let sliced = self.ctx().allocate_output(
                Shape::new(vec![steps, cols]),
                DType::BF16,
            )?;
            crate::ascend_pi05::backend::ops::aclnn_slice_2d(
                device_ptr_of(raw),
                raw.shape(),
                device_ptr_of(&sliced),
                steps,
                cols,
                start as i64,
                DType::BF16,
                self.ctx().raw_stream(),
            )?;
            Ok(sliced)
        }

        /// Slice the contiguous shift column `[steps, hidden]` out of a
        /// `modulation_raw` output `[steps, 3*hidden]` (row-major). Pure copy.
        fn slice_shift_column(&self, raw: &Tensor, hidden: usize) -> Result<Tensor> {
            self.slice_column_range(raw, hidden, hidden)
        }

        /// Compute `1 + scale` for all steps at once. Replaces the previous
        /// per-(step, layer) `aclnnAdds` launches with one batched launch per
        /// projection; the result is element-wise bit-identical because every
        /// row is independent.
        fn add_one_batched(&self, input: &Tensor) -> Result<Tensor> {
            let out = self
                .ctx()
                .allocate_output(input.shape().clone(), DType::BF16)?;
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
            let folded = gemm_bf16_matmul(self.ctx(), &shift_batched, weight)?;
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

        /// Expand a per-step modulation gate [hidden] to `[horizon, hidden]`
        /// so the GEMM mul epilogue can consume it without a timed Expand.
        /// Runs during modulation preparation, outside the captured graph.
        fn expand_gate_rows(&self, gate: &Tensor) -> Result<Tensor> {
            let hidden = gate.shape().dims()[0];
            let rows = self.config.action_horizon;
            let row_view = gate.reshape(Shape::new(vec![1, hidden]))?;
            let mut out = self.ctx().allocate_output(
                Shape::new(vec![rows, hidden]),
                DType::BF16,
            )?;
            crate::ascend_pi05::backend::ops::expand(
                self.ctx(),
                &row_view,
                &[rows as i64, hidden as i64],
                &mut out,
            )?;
            Ok(out)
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
            let velocity = self.denoise_velocity_with_modulation(state, modulation, prefix)?;
            let updated = euler_update_bf16(self.ctx(), state, &velocity, dt)?;
            Ok(updated)
        }

        /// Raw model velocity for one denoise step (action expert forward up
        /// to `action_out`), without the Euler update. Shared by the Euler
        /// path (`denoise_step_with_modulation`) and the AB2 solver, which
        /// needs the previous *raw* velocity for its 2nd-order combination.
        fn denoise_velocity_with_modulation(
            &self,
            state: &Tensor,
            modulation: &Bf16StepModulation,
            prefix: &Bf16PrefixKvCache,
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
                    &self.weights.action_in,
                )?,
            };
            let mut attention_normalized = None;
            let mut attention_mx: Option<(Tensor, Tensor)> = None;
            for index in 0..self.config.action_expert.depth {
                let layer = &self.weights.action_layers[index];
                let next_scale_weight = if index + 1 < self.config.action_expert.depth {
                    &modulation.attention_scale_weight[index + 1]
                } else {
                    &modulation.final_norm_scale_weight
                };
                let (mx_c, mx_s) = match &attention_mx {
                    Some((c, s)) => (Some(c), Some(s)),
                    None => (None, None),
                };
                let output = action_layer_bf16_with_policies(
                    self.ctx(),
                    &self.policies,
                    self.config.action_expert,
                    layer,
                    &hidden,
                    attention_normalized.as_ref(),
                    mx_c,
                    mx_s,
                    index + 1 == self.config.action_expert.depth,
                    &modulation.attention_scale_weight[index],
                    &modulation.attention_gate[index],
                    &modulation.post_attention_scale_weight[index],
                    &modulation.mlp_gate[index],
                    next_scale_weight,
                    &modulation.qkv_bias[index],
                    &modulation.gate_up_bias[index],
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
                attention_mx = match (output.next_mx_codes, output.next_mx_scales) {
                    (Some(c), Some(s)) => Some((c, s)),
                    _ => None,
                };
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
            Ok(velocity)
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
        type ActionScratch = super::super::DenoiseHistory;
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
        /// One denoise step with the backend's solver (Euler or AB2).
        ///
        /// The raw velocity comes from `denoise_velocity_with_modulation`; the
        /// solver combination (`1.5*v - 0.5*v_prev` for AB2) and the state
        /// integration are applied by [`DenoiseHistory::update`] +
        /// `euler_update`, exactly the 910B AB2-6 contract
        /// (`num_flow_steps` and `denoise_solver` are independent fields).
        fn step_with_modulation(
            &self,
            state: &Tensor,
            modulation: &Self::StepModulation,
            prefix: &Self::Prefix,
            dt: f32,
            scratch: &mut Self::ActionScratch,
        ) -> Result<Tensor> {
            let velocity = self.denoise_velocity_with_modulation(state, modulation, prefix)?;
            let (combined, step_dt) = scratch.update(
                self.ctx(),
                self.config.denoise_solver,
                velocity,
                dt,
            )?;
            crate::ascend_pi05::backend::ops::euler_update(
                self.ctx(),
                state,
                &combined,
                step_dt,
            )
        }
    }
}

impl crate::ascend_pi05::model::PrepareBlocks for backbone::Bf16Blocks {
    fn backend(&self) -> &std::sync::Arc<crate::ascend_pi05::backend::Context> {
        &self.backend
    }
    fn workspace_requirements(
        &self,
        _tokens: usize,
    ) -> apxinf_core::Result<crate::ascend_pi05::model::WorkspaceRequirements> {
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
        Ok(crate::ascend_pi05::model::WorkspaceRequirements {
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
