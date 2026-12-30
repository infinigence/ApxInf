//! MXFP4 W4A4 projections for the language backbone, dispatched from the BF16
//! residual composition by weight dtype (mirrors `fp8_static::project`).
//!
//! Each projection runs `aclnnDynamicMxQuant` on the BF16 activation (block-32
//! E2M1 codes + E8M0 scales) followed by `aclnnQuantMatmulV5` against the
//! online-RTN-quantized weights. The GeGLU site has no fused QMM epilogue, so
//! the `[M, 2N]` GEMM result goes through the standalone `aclnnGeGlu`
//! pointwise, exactly like the FP8 GeGLU path's second stage.
//!
//! Buffer note: the 9.1.0 MX QMM tiling computes `floor(shape0/2)` rows and
//! touches the full declared extent, so the activation code/scale buffers are
//! allocated at 2x and only the first `M` rows carry the payload (see
//! `apxinf_ascend::ops::gemm_mxfp4` for the verified recipe).
use super::L3Policies;
use crate::ascend_pi05::backend::{ops, Context};
use crate::ascend_pi05::Bf16LinearWeights;
use apxinf_core::{DType, Error, Result, Shape, Tensor};

pub(super) fn project(
    ctx: &Context,
    _policy: &L3Policies,
    input: &Tensor,
    weights: &Bf16LinearWeights,
    bias: Option<&Tensor>,
    geglu: bool,
) -> Result<Tensor> {
    let a = input.shape().dims();
    // Weight is packed: [N, K/2] physical (E2M1Pair), scales [N, K/32] (E8M0).
    let b = weights.weight.shape().dims();
    let scales = weights
        .channel_scales
        .as_ref()
        .ok_or_else(|| Error::Other("MXFP4 projection lacks block scales".into()))?;
    if a.len() != 2
        || b.len() != 2
        || input.dtype() != DType::BF16
        || weights.weight.dtype() != DType::E2M1Pair
        || scales.dtype() != DType::E8M0
    {
        return Err(Error::Other(
            "PI0.5 MXFP4 projection shape/dtype mismatch".into(),
        ));
    }
    let m = a[0] as usize;
    let k = a[1] as usize;
    let n = b[0] as usize;
    if k % 64 != 0 || b[1] != k / 2 || scales.shape().dims() != [n, k / 32]
    {
        return Err(Error::Other(format!(
            "PI0.5 MXFP4 projection requires K%64==0 with [N,K/2] codes and [N,K/32] scales \
             (got input {a:?}, codes {b:?}, scales {:?})",
            scales.shape().dims()
        )));
    }
    if geglu && n % 2 != 0 {
        return Err(Error::Other("PI0.5 MXFP4 GeGLU weight row count is odd".into()));
    }

    // 1) Activation quantization into 2x-sized buffers (first M rows payload).
    let mut codes = ctx.allocate_output(Shape::new(vec![2 * m, k / 2]), DType::E2M1Pair)?;
    let mut act_scales =
        ctx.allocate_output(Shape::new(vec![2 * m, k / 32]), DType::E8M0)?;
    ops::dynamic_mx_quant(ctx, input, m, k, &codes, &act_scales)?;

    // 2) W4A4 GEMM; returns the zero-copy [M, N] prefix of the [2M, N] output.
    let gemm_out = ops::quant_matmul_mx_w4a4(
        ctx,
        &codes,
        &act_scales,
        &weights.weight,
        scales,
        bias,
        m,
        k,
        n,
    )?;

    // 3) GeGLU epilogue (standalone aclnnGeGlu) for the fused gate/up site.
    if !geglu {
        return Ok(gemm_out);
    }
    let cols = n / 2;
    let mut activated = ctx.allocate_output(Shape::new(vec![m, cols]), DType::BF16)?;
    let mut args = ops::PointwiseArgs::new(ops::PointwiseSemantic::Geglu, &gemm_out, &mut activated);
    args.output_scale = 1.0;
    ops::pointwise(ctx, args)?;
    Ok(activated)
}
/// Allocate the doubled-width activation code + scale buffers used by the
/// 9.1.0 MX QMM tiling quirk. Only the first `rows` rows carry payload.
pub(super) fn alloc_activation(
    ctx: &Context,
    rows: usize,
    k: usize,
) -> Result<(Tensor, Tensor)> {
    let codes = ctx.allocate_output(Shape::new(vec![2 * rows, k / 2]), DType::E2M1Pair)?;
    let scales = ctx.allocate_output(Shape::new(vec![2 * rows, k / 32]), DType::E8M0)?;
    Ok((codes, scales))
}

/// Fused Add+RMSNorm+MXQuant producer for the action expert / language path.
/// Writes the BF16 residual sum into `x_out`, and quantized normalized values
/// into the supplied doubled-width code/scale buffers.
#[allow(clippy::too_many_arguments)]
pub(super) fn add_rms_norm_dynamic_mx_quant(
    ctx: &Context,
    x1: &Tensor,
    x2: &Tensor,
    gamma: &Tensor,
    eps: f32,
    rows: usize,
    k: usize,
    codes: &Tensor,
    scales: &Tensor,
    x_out: &mut Tensor,
) -> Result<()> {
    ops::add_rms_norm_dynamic_mx_quant(
        ctx, x1, x2, gamma, eps, rows, k, codes, scales, x_out,
    )
}

/// MXFP4 projection consuming activation codes/scales produced by a fused
/// producer (no standalone DynamicMxQuant launch).
#[allow(clippy::too_many_arguments)]
pub(super) fn project_precomputed(
    ctx: &Context,
    _policy: &L3Policies,
    codes: &Tensor,
    act_scales: &Tensor,
    weights: &Bf16LinearWeights,
    bias: Option<&Tensor>,
    rows: usize,
    k: usize,
    geglu: bool,
) -> Result<Tensor> {
    let scales = weights
        .channel_scales
        .as_ref()
        .ok_or_else(|| Error::Other("MXFP4 projection lacks block scales".into()))?;
    let b = weights.weight.shape().dims();
    let n = b.first().copied().unwrap_or(0) as usize;
    if codes.dtype() != DType::E2M1Pair
        || act_scales.dtype() != DType::E8M0
        || codes.shape().dims() != [2 * rows, k / 2]
        || act_scales.shape().dims() != [2 * rows, k / 32]
        || weights.weight.dtype() != DType::E2M1Pair
        || scales.dtype() != DType::E8M0
        || scales.shape().dims() != [n, k / 32]
        || b.get(1).copied() != Some(k / 2)
        || (geglu && n % 2 != 0)
    {
        return Err(Error::Other(format!(
            "PI0.5 MXFP4 precomputed projection shape/dtype mismatch: \
             codes {:?} {:?} act_scales {:?} {:?} | weights {:?} {:?} scales {:?} {:?} \
             | rows={rows} k={k} n={n} geglu={geglu}",
            codes.dtype(),
            codes.shape().dims(),
            act_scales.dtype(),
            act_scales.shape().dims(),
            weights.weight.dtype(),
            weights.weight.shape().dims(),
            scales.dtype(),
            scales.shape().dims(),
        )));
    }
    let gemm_out = ops::quant_matmul_mx_w4a4(
        ctx,
        codes,
        act_scales,
        &weights.weight,
        scales,
        bias,
        rows,
        k,
        n,
    )?;
    if !geglu {
        return Ok(gemm_out);
    }
    let cols = n / 2;
    let mut activated = ctx.allocate_output(Shape::new(vec![rows, cols]), DType::BF16)?;
    let mut args = ops::PointwiseArgs::new(ops::PointwiseSemantic::Geglu, &gemm_out, &mut activated);
    args.output_scale = 1.0;
    ops::pointwise(ctx, args)?;
    Ok(activated)
}
/// Fused GeGLU + MX quant (no BF16 activation round trip).
pub(super) fn geglu_mx_quant(
    ctx: &Context,
    input: &Tensor,
    codes: &Tensor,
    scales: &Tensor,
    rows: usize,
    cols: usize,
) -> Result<()> {
    ops::geglu_mx_quant(ctx, input, codes, scales, rows, cols)
}





/// Fused Vision QKV MXFP4 GEMM + bias + SplitV.
#[allow(clippy::too_many_arguments)]
pub(super) fn vision_qkv_split_mx(
    ctx: &Context,
    input_codes: &Tensor,
    input_scales: &Tensor,
    weights: &Bf16LinearWeights,
    bias: &Tensor,
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    rows: usize,
    kdim: usize,
    n: usize,
) -> Result<bool> {
    let weight_scales = weights
        .channel_scales
        .as_ref()
        .ok_or_else(|| Error::Other("MXFP4 vision QKV lacks block scales".into()))?;
    ops::vision_qkv_split_mx(
        ctx, input_codes, input_scales, &weights.weight, weight_scales, bias,
        q, k, v, rows, kdim, n,
    )
}

/// Fused Vision residual-add + LayerNorm + MXFP4 activation quant (width 1152).
#[allow(clippy::too_many_arguments)]
pub(super) fn layernorm_mx_quant(
    ctx: &Context,
    x1: &Tensor,
    x2: Option<&Tensor>,
    pbias: Option<&Tensor>,
    gamma: &Tensor,
    beta: &Tensor,
    hidden_out: Option<&Tensor>,
    codes: &Tensor,
    scales: &Tensor,
    rows: usize,
    cols: usize,
    eps: f32,
) -> Result<bool> {
    ops::layernorm_mx_quant(
        ctx, x1, x2, pbias, gamma, beta, hidden_out, codes, scales, rows, cols, eps,
    )
}

/// Vision fc1 GELU + zero pad + MX quant.
pub(super) fn vit_gelu_pad_mx_quant(
    ctx: &Context,
    input: &Tensor,
    codes: &Tensor,
    scales: &Tensor,
    rows: usize,
) -> Result<()> {
    ops::vit_gelu_pad_mx_quant(ctx, input, codes, scales, rows)
}

/// Fused vision fc1 MXFP4 GEMM + bias + GELU + pad + activation MX quant.
#[allow(clippy::too_many_arguments)]
pub(super) fn vit_fc1_gemm_gelu_mx_quant(
    ctx: &Context,
    in_codes: &Tensor,
    in_scales: &Tensor,
    weights: &Bf16LinearWeights,
    bias: &Tensor,
    out_codes: &Tensor,
    out_scales: &Tensor,
    rows: usize,
    k: usize,
) -> Result<bool> {
    let weight_scales = weights
        .channel_scales
        .as_ref()
        .ok_or_else(|| Error::Other("MXFP4 vision fc1 lacks block scales".into()))?;
    let b = weights.weight.shape().dims();
    let n = b.first().copied().unwrap_or(0) as usize;
    if weights.weight.dtype() != DType::E2M1Pair
        || weight_scales.dtype() != DType::E8M0
        || b.get(1).copied() != Some(k / 2)
        || n != 4304
    {
        return Ok(false);
    }
    ops::vit_fc1_gemm_gelu_mx(
        ctx,
        in_codes,
        in_scales,
        &weights.weight,
        weight_scales,
        bias,
        out_codes,
        out_scales,
        rows,
        k,
        n,
    )
}

/// Action gate mul + residual add + RMSNorm + MX quant.
#[allow(clippy::too_many_arguments)]
pub(super) fn dit_gate_add_rmsnorm_mx_quant(
    ctx: &Context,
    proj: &Tensor,
    gate: &Tensor,
    residual: &Tensor,
    gamma: &Tensor,
    hidden_out: &Tensor,
    codes: &Tensor,
    scales: &Tensor,
    rows: usize,
    eps: f32,
) -> Result<()> {
    ops::dit_gate_add_rmsnorm_mx_quant(
        ctx, proj, gate, residual, gamma, hidden_out, codes, scales, rows, eps,
    )
}

/// Temporary diagnostic switch: APXINF_MX_OFF=gate_add,geglu,vision,lang
/// disables individual custom MX kernels (falls back to aclnn ops).
pub(super) fn custom_on(name: &str) -> bool {
    match std::env::var("APXINF_MX_OFF") {
        Ok(v) => !v.split(',').any(|x| x.trim() == name),
        Err(_) => true,
    }
}


/// Fused first-layer action RMSNorm + MXFP4 quant. Returns false on
/// unsupported geometry or when the custom kernel library is unavailable.
#[allow(clippy::too_many_arguments)]
pub(super) fn rmsnorm_mx_quant(
    ctx: &Context,
    input: &Tensor,
    gamma: &Tensor,
    codes: &Tensor,
    scales: &Tensor,
    rows: usize,
    cols: usize,
    eps: f32,
) -> Result<bool> {
    ops::dit_rmsnorm_mx_quant(ctx, input, gamma, codes, scales, rows, cols, eps)
}

/// Fused MXFP4 language GEMM + residual-add-RMSNorm + activation MX quant.
/// `hidden_out` receives the BF16 projection scratch from phase 1 and is then
/// overwritten with the residual sum by phase 2.
#[allow(clippy::too_many_arguments)]
pub(super) fn gemm_add_rmsnorm_mx_quant(
    ctx: &Context,
    in_codes: &Tensor,
    in_scales: &Tensor,
    weights: &Bf16LinearWeights,
    residual: &Tensor,
    gamma: &Tensor,
    hidden_out: &Tensor,
    out_codes: &Tensor,
    out_scales: &Tensor,
    rows: usize,
    k: usize,
    eps: f32,
) -> Result<bool> {
    let weight_scales = weights
        .channel_scales
        .as_ref()
        .ok_or_else(|| Error::Other("MXFP4 language norm project lacks block scales".into()))?;
    let b = weights.weight.shape().dims();
    let n = b.first().copied().unwrap_or(0) as usize;
    if weights.weight.dtype() != DType::E2M1Pair
        || weight_scales.dtype() != DType::E8M0
        || b.get(1).copied() != Some(k / 2)
        || n != 2048
    {
        return Ok(false);
    }
    ops::mx_gemm_add_rmsnorm_quant(
        ctx,
        in_codes,
        in_scales,
        &weights.weight,
        weight_scales,
        residual,
        gamma,
        hidden_out,
        out_codes,
        out_scales,
        rows,
        k,
        n,
        eps,
    )
}

/// Fused action gate_up MXFP4 GEMM + GeGLU + activation MX quant.
/// `scratch` receives the biased BF16 gate_up projection from phase 1.
#[allow(clippy::too_many_arguments)]
pub(super) fn action_gateup_geglu_mx_quant(
    ctx: &Context,
    in_codes: &Tensor,
    in_scales: &Tensor,
    weights: &Bf16LinearWeights,
    bias: &Tensor,
    scratch: &Tensor,
    out_codes: &Tensor,
    out_scales: &Tensor,
    rows: usize,
    k: usize,
) -> Result<bool> {
    let weight_scales = weights
        .channel_scales
        .as_ref()
        .ok_or_else(|| Error::Other("MXFP4 action gate_up lacks block scales".into()))?;
    let b = weights.weight.shape().dims();
    let n = b.first().copied().unwrap_or(0) as usize;
    if weights.weight.dtype() != DType::E2M1Pair
        || weight_scales.dtype() != DType::E8M0
        || b.get(1).copied() != Some(k / 2)
        || n != 8192
    {
        return Ok(false);
    }
    ops::action_gateup_geglu_mx(
        ctx,
        in_codes,
        in_scales,
        &weights.weight,
        weight_scales,
        bias,
        scratch,
        out_codes,
        out_scales,
        rows,
        k,
        n,
    )
}

/// Quantize a BF16 activation into the doubled-width MXFP4 code/scale buffers.
#[allow(clippy::too_many_arguments)]
pub(super) fn quantize_activation(
    ctx: &Context,
    input: &Tensor,
    rows: usize,
    k: usize,
) -> Result<(Tensor, Tensor)> {
    let (codes, scales) = alloc_activation(ctx, rows, k)?;
    ops::dynamic_mx_quant(ctx, input, rows, k, &codes, &scales)?;
    Ok((codes, scales))
}


/// Fused action QKV MXFP4 W4A4 GEMM + F32 bias + split + RoPE + Q pre-scale.
/// Returns `Ok(None)` when unavailable so the caller keeps the split path.
#[allow(clippy::too_many_arguments)]
pub(super) fn qkv_split_rope_mx(
    ctx: &Context,
    in_codes: &Tensor,
    in_scales: &Tensor,
    weights: &Bf16LinearWeights,
    bias: &Tensor,
    q_heads: usize,
    kv_heads: usize,
    head_dim: usize,
    theta: f32,
    position_offset: usize,
    key_cache: &Tensor,
    value_cache: &Tensor,
    cache_offset: usize,
    rows: usize,
    k: usize,
    n: usize,
) -> Result<Option<Tensor>> {
    let weight_scales = weights
        .channel_scales
        .as_ref()
        .ok_or_else(|| Error::Other("MXFP4 action QKV lacks block scales".into()))?;
    if weights.weight.dtype() != DType::E2M1Pair
        || weight_scales.dtype() != DType::E8M0
        || weights.weight.shape().dims() != [n, k / 2]
        || weight_scales.shape().dims() != [n, k / 32]
        || bias.dtype() != DType::F32
        || bias.numel() != n
    {
        return Ok(None);
    }
    ops::action_qkv_mx_split_rope(
        ctx,
        in_codes,
        in_scales,
        &weights.weight,
        weight_scales,
        bias,
        q_heads,
        kv_heads,
        head_dim,
        theta,
        position_offset,
        key_cache,
        value_cache,
        cache_offset,
        rows,
        k,
        n,
    )
}


/// Fused gate_up MXFP4 W4A4 GEMM + GeGLU + activation MX quant. `codes` and
/// `scales` are the upstream precomputed activation codes/scales for the
/// gate_up projection; on success the supplied `out_codes`/`out_scales`
/// buffers receive the down-projection activation quantization. Returns
/// Ok(false) (and writes nothing) when the fused kernel is unavailable.
#[allow(clippy::too_many_arguments)]
pub(super) fn gate_up_geglu_mx_quant(
    ctx: &Context,
    in_codes: &Tensor,
    in_scales: &Tensor,
    weights: &Bf16LinearWeights,
    bias: Option<&Tensor>,
    rows: usize,
    k: usize,
    out_codes: &Tensor,
    out_scales: &Tensor,
) -> Result<bool> {
    let weight_scales = weights
        .channel_scales
        .as_ref()
        .ok_or_else(|| Error::Other("MXFP4 gate_up lacks block scales".into()))?;
    let b = weights.weight.shape().dims();
    let n = b.first().copied().unwrap_or(0) as usize;
    if weights.weight.dtype() != DType::E2M1Pair
        || weight_scales.dtype() != DType::E8M0
        || b.get(1).copied() != Some(k / 2)
        || n == 0
        || n % 2 != 0
    {
        return Ok(false);
    }
    ops::mx_geglu_quant(
        ctx,
        in_codes,
        in_scales,
        &weights.weight,
        weight_scales,
        bias,
        out_codes,
        out_scales,
        rows,
        k,
        n,
    )
}


/// Fused Vision fc2 MXFP4 GEMM + bias + residual add + LayerNorm + MX quant
/// (LayerNorm is the next vision layer's norm1).
#[allow(clippy::too_many_arguments)]
pub(super) fn vision_fc2_gemm_add_norm_mx_quant(
    ctx: &Context, a_codes: &Tensor, a_scales: &Tensor, weights: &Bf16LinearWeights,
    residual: &Tensor, gamma: &Tensor, beta: &Tensor, hidden_out: &Tensor,
    codes: &Tensor, scales: &Tensor, rows: usize, k: usize, n: usize,
) -> Result<bool> {
    let weight_scales = weights.channel_scales.as_ref()
        .ok_or_else(|| Error::Other("MXFP4 vision fc2 lacks block scales".into()))?;
    if weights.weight.dtype() != DType::E2M1Pair || weight_scales.dtype() != DType::E8M0
        || weights.weight.shape().dims() != [n, k / 2]
        || weight_scales.shape().dims() != [n, k / 32] || n != 1152 {
        return Ok(false);
    }
    let bias = weights.bias.as_ref()
        .ok_or_else(|| Error::Other("MXFP4 vision fc2 lacks bias".into()))?;
    ops::vision_gemm_layernorm_mx_quant(
        ctx, 0, a_codes, a_scales, &weights.weight, weight_scales,
        Some(bias), residual, None, gamma, beta, hidden_out, codes, scales, rows, k,
    )
}

/// Fused Vision attention-output MXFP4 GEMM + residual add + projection bias
/// + LayerNorm + MX quant (norm2, producing fc1 activation codes).
#[allow(clippy::too_many_arguments)]
pub(super) fn vision_outproj_gemm_norm_mx_quant(
    ctx: &Context, a_codes: &Tensor, a_scales: &Tensor, weights: &Bf16LinearWeights,
    residual: &Tensor, gamma: &Tensor, beta: &Tensor, hidden_out: &Tensor,
    codes: &Tensor, scales: &Tensor, rows: usize, k: usize, n: usize,
) -> Result<bool> {
    let weight_scales = weights.channel_scales.as_ref()
        .ok_or_else(|| Error::Other("MXFP4 vision outproj lacks block scales".into()))?;
    if weights.weight.dtype() != DType::E2M1Pair || weight_scales.dtype() != DType::E8M0
        || weights.weight.shape().dims() != [n, k / 2]
        || weight_scales.shape().dims() != [n, k / 32] || n != 1152 {
        return Ok(false);
    }
    ops::vision_gemm_layernorm_mx_quant(
        ctx, 1, a_codes, a_scales, &weights.weight, weight_scales,
        None, residual, weights.bias.as_ref(), gamma, beta, hidden_out, codes, scales, rows, k,
    )
}

/// Fused language-prefix QKV MXFP4 W4A4 GEMM + split + RoPE.
#[allow(clippy::too_many_arguments)]
pub(super) fn language_qkv_split_rope_mx(
    ctx: &Context,
    a_codes: &Tensor,
    a_scales: &Tensor,
    weights: &Bf16LinearWeights,
    q_heads: usize,
    kv_heads: usize,
    head_dim: usize,
    theta: f32,
    position_offset: usize,
    key_cache: &Tensor,
    value_cache: &Tensor,
    cache_offset: usize,
    rows: usize,
    k: usize,
    n: usize,
) -> Result<Option<Tensor>> {
    let weight_scales = weights.channel_scales.as_ref()
        .ok_or_else(|| Error::Other("MXFP4 language QKV lacks block scales".into()))?;
    if weights.weight.dtype() != DType::E2M1Pair
        || weight_scales.dtype() != DType::E8M0
        || weights.weight.shape().dims() != [n, k / 2]
        || weight_scales.shape().dims() != [n, k / 32]
    {
        return Ok(None);
    }
    ops::language_qkv_split_rope_mx(
        ctx, a_codes, a_scales, &weights.weight, weight_scales,
        q_heads, kv_heads, head_dim, theta, position_offset,
        key_cache, value_cache, cache_offset, rows, k, n,
    )
}

/// Fused MXFP4 GEMM + gate multiply + residual add + RMSNorm + MX quant.
/// `hidden_out` also receives the projected scratch from phase 1 (the kernel
/// overwrites each row with the residual sum after reading the projection).
#[allow(clippy::too_many_arguments)]
pub(super) fn gemm_gate_add_rmsnorm_mx_quant(
    ctx: &Context,
    in_codes: &Tensor,
    in_scales: &Tensor,
    weights: &Bf16LinearWeights,
    gate: &Tensor,
    residual: &Tensor,
    gamma: &Tensor,
    hidden_out: &Tensor,
    out_codes: &Tensor,
    out_scales: &Tensor,
    rows: usize,
    k: usize,
    eps: f32,
) -> Result<bool> {
    let weight_scales = weights
        .channel_scales
        .as_ref()
        .ok_or_else(|| Error::Other("MXFP4 action norm project lacks block scales".into()))?;
    let b = weights.weight.shape().dims();
    let n = b.first().copied().unwrap_or(0) as usize;
    if weights.weight.dtype() != DType::E2M1Pair
        || weight_scales.dtype() != DType::E8M0
        || b.get(1).copied() != Some(k / 2)
        || n != 1024
    {
        return Ok(false);
    }
    ops::mx_gemm_gate_norm_quant(
        ctx,
        in_codes,
        in_scales,
        &weights.weight,
        weight_scales,
        hidden_out,
        gate,
        residual,
        gamma,
        hidden_out,
        out_codes,
        out_scales,
        rows,
        k,
        n,
        eps,
    )
}

/// Fused MXFP4 GEMM + gate multiply + residual add + RMSNorm + MX quant that
/// also materialises the BF16 normalized output (final action layer).
#[allow(clippy::too_many_arguments)]
pub(super) fn gemm_gate_add_rmsnorm_mx_quant_norm(
    ctx: &Context,
    in_codes: &Tensor,
    in_scales: &Tensor,
    weights: &Bf16LinearWeights,
    gate: &Tensor,
    residual: &Tensor,
    gamma: &Tensor,
    hidden_out: &Tensor,
    out_codes: &Tensor,
    out_scales: &Tensor,
    norm_out: &Tensor,
    rows: usize,
    k: usize,
    eps: f32,
) -> Result<bool> {
    let weight_scales = weights
        .channel_scales
        .as_ref()
        .ok_or_else(|| Error::Other("MXFP4 action norm project lacks block scales".into()))?;
    let b = weights.weight.shape().dims();
    let n = b.first().copied().unwrap_or(0) as usize;
    if weights.weight.dtype() != DType::E2M1Pair
        || weight_scales.dtype() != DType::E8M0
        || b.get(1).copied() != Some(k / 2)
        || n != 1024
    {
        return Ok(false);
    }
    ops::mx_gemm_gate_norm_quant_norm(
        ctx,
        in_codes,
        in_scales,
        &weights.weight,
        weight_scales,
        hidden_out,
        gate,
        residual,
        gamma,
        hidden_out,
        out_codes,
        out_scales,
        norm_out,
        rows,
        k,
        n,
        eps,
    )
}
