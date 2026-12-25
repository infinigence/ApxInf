//! Safe CUDA compositions shared by the Whisper components.

use apxinf_core::{DType, Device, Error, Result, Tensor};
use apxinf_cuda_new::ops::{
    self, AttentionArgs, AttentionMask, Conv1dArgs, Conv1dSemantic, GemmArgs, GemmBiasArgs,
    NormArgs, PointwiseActivation, PointwiseArgs, PointwiseSemantic,
};
use apxinf_cuda_new::CudaContext as Context;
use apxinf_cuda_new::{
    whisper_cross_attn_decode, whisper_cross_attn_decode_supported, whisper_gemv,
    whisper_gemv_supported,
};

pub(crate) const DTYPE: DType = DType::F16;

fn env_flag(name: &str) -> bool {
    !matches!(std::env::var(name), Ok(value) if value == "0")
}

/// `APXINF_WHISPER_GEMV=0` keeps the vocabulary projection on the vendor GEMM
/// (the A/B arm for the M = 1 GEMV).
pub(crate) fn gemv_lm_head() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("APXINF_WHISPER_GEMV"))
}

/// `APXINF_WHISPER_GEMV_DECODE=1` routes M = 1 layer projections to the
/// Whisper GEMV kernels. Off by default: the measured default arm is slower
/// than the vendor GEMM on the in-layer shapes.
pub(crate) fn gemv_decode() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED
        .get_or_init(|| matches!(std::env::var("APXINF_WHISPER_GEMV_DECODE"), Ok(v) if v == "1"))
}

/// `APXINF_WHISPER_GEMV_SPLIT2=1` routes the four `[1, 1280]` decode
/// projections (o, cross_q, cross_o, fc2) to the split-window GEMV kernel.
pub(crate) fn gemv_split2() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED
        .get_or_init(|| matches!(std::env::var("APXINF_WHISPER_GEMV_SPLIT2"), Ok(v) if v == "1"))
}

/// `APXINF_WHISPER_DECODE_WHILE=0` re-replays a per-step graph from the host;
/// the default runs the whole decode loop as one replay of a CUDA 13 WHILE
/// conditional graph, advancing position and stop state on the device.
pub(crate) fn decode_while() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("APXINF_WHISPER_DECODE_WHILE"))
}

/// `APXINF_WHISPER_FUSE_QKV=0` splits the packed QKV projection and scales Q
/// in two launches.
pub(crate) fn fuse_qkv() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("APXINF_WHISPER_FUSE_QKV"))
}

/// `APXINF_WHISPER_PACKED_ATTN=0` splits the encoder's packed QKV projection
/// back into a separate `qkv_split` launch instead of feeding it straight to
/// the provider (query scaled through the attention `scale`).
pub(crate) fn packed_attn() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("APXINF_WHISPER_PACKED_ATTN"))
}

/// `APXINF_WHISPER_FUSE_ADDLN=0` runs the residual add and the LayerNorm that
/// consumes it as two launches.
pub(crate) fn fuse_add_ln() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("APXINF_WHISPER_FUSE_ADDLN"))
}

/// `APXINF_WHISPER_FUSE_BOUNDARY_LN=0` runs each layer's residual add and the
/// LayerNorm that consumes it (next layer's LN1, or the final LayerNorm) as two
/// launches instead of one fused pass.
pub(crate) fn fuse_boundary_ln() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("APXINF_WHISPER_FUSE_BOUNDARY_LN"))
}

/// `APXINF_WHISPER_FUSE_DECODER_LN=0` runs the decoder's per-layer residual
/// add as its own launch; the default folds it into the following LayerNorm
/// (next layer's LN1, or the final LayerNorm). Separate from
/// [`fuse_boundary_ln`] so the decoder A/B arm leaves the encoder's production
/// fusion untouched.
pub(crate) fn fuse_decoder_ln() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("APXINF_WHISPER_FUSE_DECODER_LN"))
}

/// `APXINF_WHISPER_FUSE_CQ_SCALE=0` runs the per-layer `Q_SCALE` pass on the
/// cross-attention query on the launch stream; the default folds it into the
/// uploaded `cross_q` weight and bias.
pub(crate) fn fuse_cq_scale() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("APXINF_WHISPER_FUSE_CQ_SCALE"))
}

/// `APXINF_WHISPER_FUSE_GELU=0` keeps the exact erf GELU as its own kernel
/// instead of the vendor epilogue (tanh approximation).
pub(crate) fn fuse_gelu() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("APXINF_WHISPER_FUSE_GELU"))
}

/// `APXINF_WHISPER_FUSE_SPLIT_APPEND=0` keeps the QKV split/scale and the K/V
/// row scatter as two launches; the default merges them into one.
pub(crate) fn fuse_split_append() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("APXINF_WHISPER_FUSE_SPLIT_APPEND"))
}

pub(crate) fn alloc(ctx: &Context, dims: &[usize]) -> Result<Tensor> {
    ctx.allocate_output(apxinf_core::Shape::new(dims.to_vec()), DTYPE)
}

fn expect_f16_on_device(ctx: &Context, tensor: &Tensor, label: &str) -> Result<()> {
    let expected = Device::Cuda(ctx.device_id());
    if tensor.dtype() != DTYPE || tensor.device() != expected {
        return Err(Error::Other(format!(
            "whisper {label} must be {DTYPE:?} on {expected:?}, got {:?} {:?}",
            tensor.dtype(),
            tensor.device()
        )));
    }
    Ok(())
}

fn logical_bytes(tensor: &Tensor) -> Result<usize> {
    tensor
        .shape()
        .dims()
        .iter()
        .try_fold(tensor.dtype().size_in_bytes(), |bytes, &dim| {
            bytes.checked_mul(dim)
        })
        .ok_or_else(|| Error::Other("whisper tensor byte extent overflow".into()))
}

pub(crate) fn gemm(ctx: &Context, a: &Tensor, b: &Tensor, bias: Option<&Tensor>) -> Result<Tensor> {
    let a_dims = a.shape().dims().to_vec();
    let b_dims = b.shape().dims().to_vec();
    if a_dims.len() != 2 || b_dims.len() != 2 {
        return Err(Error::Other(format!(
            "whisper gemm shape mismatch: a={a_dims:?} b={b_dims:?}"
        )));
    }
    let mut out = alloc(ctx, &[a_dims[0], b_dims[1]])?;
    gemm_into(ctx, a, b, bias, &mut out)?;
    Ok(out)
}

/// GEMM into a caller-owned buffer (a persistent session buffer whose address
/// must stay fixed across transcriptions).
pub(crate) fn gemm_into(
    ctx: &Context,
    a: &Tensor,
    b: &Tensor,
    bias: Option<&Tensor>,
    out: &mut Tensor,
) -> Result<()> {
    let a_dims = a.shape().dims();
    let b_dims = b.shape().dims();
    if a_dims.len() != 2 || b_dims.len() != 2 || a_dims[1] != b_dims[0] {
        return Err(Error::Other(format!(
            "whisper gemm shape mismatch: a={a_dims:?} b={b_dims:?}"
        )));
    }
    let expected_device = Device::Cuda(ctx.device_id());
    if a.device() != expected_device || b.device() != expected_device {
        return Err(Error::Other(format!(
            "gemm device mismatch: a {:?}, b {:?}, expected {:?}",
            a.device(),
            b.device(),
            expected_device
        )));
    }
    if a.dtype() != DTYPE || b.dtype() != DTYPE {
        return Err(Error::Other(format!(
            "gemm dtype mismatch: a {:?} {:?}, b {:?} {:?}",
            a.dtype(),
            a_dims,
            b.dtype(),
            b_dims
        )));
    }
    let out_dims = out.shape().dims().to_vec();
    if out.dtype() != DTYPE || out.device() != expected_device || out_dims != [a_dims[0], b_dims[1]]
    {
        return Err(Error::Other(format!(
            "gemm output mismatch: {:?} {:?}, expected {DTYPE:?} [{}, {}]",
            out.dtype(),
            out_dims,
            a_dims[0],
            b_dims[1]
        )));
    }
    if let Some(bias) = bias {
        if bias.dtype() != DTYPE
            || bias.device() != expected_device
            || bias.shape().dims() != [b_dims[1]]
        {
            return Err(Error::Other(format!(
                "gemm bias mismatch: {:?} {:?} for n={}",
                bias.dtype(),
                bias.shape().dims(),
                b_dims[1]
            )));
        }
    }
    let bias_dims = bias.map(|tensor| tensor.shape().dims().to_vec());
    let context = |error: Error| {
        Error::Other(format!(
            "gemm a={a_dims:?} b={b_dims:?} out={out_dims:?} bias={bias_dims:?}: {error}"
        ))
    };
    if a_dims[0] == 1
        && b_dims[1] == 1280
        && gemv_split2()
        && whisper_gemv_supported(a, b, out, bias)
    {
        return whisper_gemv(ctx, a, b, out, bias).map_err(context);
    }
    if a_dims[0] == 1
        && b_dims[1] <= 8192
        && gemv_decode()
        && whisper_gemv_supported(a, b, out, bias)
    {
        return whisper_gemv(ctx, a, b, out, bias).map_err(context);
    }
    match bias {
        Some(bias) => ops::gemm_bias(
            ctx,
            GemmBiasArgs {
                gemm: GemmArgs::new(a, b, out),
                bias,
            },
        )
        .map_err(context)?,
        None => ops::gemm(ctx, GemmArgs::new(a, b, out)).map_err(context)?,
    }
    Ok(())
}

/// Bias + GELU fused into the GEMM epilogue, into a caller-owned buffer.
pub(crate) fn gemm_bias_gelu_into(
    ctx: &Context,
    a: &Tensor,
    b: &Tensor,
    bias: &Tensor,
    out: &mut Tensor,
) -> Result<()> {
    let a_dims = a.shape().dims().to_vec();
    let b_dims = b.shape().dims().to_vec();
    let out_dims = out.shape().dims().to_vec();
    if a_dims.len() != 2
        || b_dims.len() != 2
        || a_dims[1] != b_dims[0]
        || out_dims != [a_dims[0], b_dims[1]]
    {
        return Err(Error::Other(format!(
            "whisper gemm_bias_gelu shape mismatch: a={a_dims:?} b={b_dims:?} out={out_dims:?}"
        )));
    }
    expect_f16_on_device(ctx, a, "gemm_bias_gelu a")?;
    expect_f16_on_device(ctx, b, "gemm_bias_gelu b")?;
    expect_f16_on_device(ctx, bias, "gemm_bias_gelu bias")?;
    expect_f16_on_device(ctx, out, "gemm_bias_gelu out")?;
    if bias.shape().dims() != [b_dims[1]] {
        return Err(Error::Other(format!(
            "whisper gemm_bias_gelu bias must be [{}], got {:?}",
            b_dims[1],
            bias.shape().dims()
        )));
    }
    apxinf_cuda_new::ops::gemm_bias_gelu(
        ctx,
        apxinf_cuda_new::ops::GemmBiasGeluArgs {
            gemm: GemmArgs::new(a, b, out),
            bias,
        },
    )
    .map_err(|error| Error::Other(format!("gemm_bias_gelu a={a_dims:?} b={b_dims:?}: {error}")))
}

/// Rank-3 [B, T, C] linear: flattens to [B*T, C] and restores the shape.
pub(crate) fn linear_seq(
    ctx: &Context,
    input: &Tensor,
    weight: &Tensor,
    bias: Option<&Tensor>,
) -> Result<Tensor> {
    let dims = input.shape().dims().to_vec();
    if dims.len() != 3 {
        return Err(Error::Other(format!(
            "linear_seq expects rank-3 input, got {dims:?}"
        )));
    }
    let rows = dims[0]
        .checked_mul(dims[1])
        .ok_or_else(|| Error::Other(format!("linear_seq rows overflow: {dims:?}")))?;
    let flat = input.reshape(apxinf_core::Shape::new(vec![rows, dims[2]]))?;
    let out = gemm(ctx, &flat, weight, bias)?;
    let out_cols = out.shape().dims()[1];
    out.reshape(apxinf_core::Shape::new(vec![dims[0], dims[1], out_cols]))
}

/// Channel-last Conv1d: input [B, T_in, C_in] -> output [B, T_out, C_out].
/// Dilation is fixed at 1 (Whisper's conv stem uses stride 1, padding 1).
pub(crate) fn conv1d(
    ctx: &Context,
    input: &Tensor,
    weight: &Tensor,
    bias: Option<&Tensor>,
    stride: usize,
    padding: usize,
) -> Result<Tensor> {
    let input_dims = input.shape().dims();
    let weight_dims = weight.shape().dims();
    if input_dims.len() != 3 || weight_dims.len() != 3 {
        return Err(Error::Other(format!(
            "whisper conv1d expects rank-3 input/weight, got {input_dims:?} / {weight_dims:?}"
        )));
    }
    let in_length = input_dims[1];
    let kernel = weight_dims[2];
    if stride == 0 {
        return Err(Error::Other("whisper conv1d stride must be non-zero".into()));
    }
    if kernel == 0 {
        return Err(Error::Other("whisper conv1d kernel width must be non-zero".into()));
    }
    // PyTorch Conv1d (dilation 1): floor((L_in + 2p - k) / s) + 1.
    let in_length_i64 = i64::try_from(in_length)
        .map_err(|_| Error::Other("whisper conv1d input length exceeds i64".into()))?;
    let kernel_i64 = i64::try_from(kernel)
        .map_err(|_| Error::Other("whisper conv1d kernel exceeds i64".into()))?;
    let stride_i64 = i64::try_from(stride)
        .map_err(|_| Error::Other("whisper conv1d stride exceeds i64".into()))?;
    let padded_i64 = i64::try_from(padding)
        .map_err(|_| Error::Other("whisper conv1d padding exceeds i64".into()))?
        .checked_mul(2)
        .ok_or_else(|| Error::Other("whisper conv1d padding overflow".into()))?;
    let numerator = in_length_i64
        .checked_add(padded_i64)
        .and_then(|value| value.checked_sub(kernel_i64))
        .ok_or_else(|| Error::Other("whisper conv1d output length overflow".into()))?;
    let out_length = if numerator >= 0 {
        usize::try_from(numerator / stride_i64 + 1)
            .map_err(|_| Error::Other("whisper conv1d output length exceeds usize".into()))?
    } else {
        0
    };
    let mut out = alloc(ctx, &[input_dims[0], out_length, weight_dims[0]])?;
    conv1d_into(ctx, input, weight, bias, stride, padding, &mut out)?;
    Ok(out)
}

/// Channel-last Conv1d into a caller-owned buffer (a persistent session
/// buffer whose address must stay fixed across transcriptions).
pub(crate) fn conv1d_into(
    ctx: &Context,
    input: &Tensor,
    weight: &Tensor,
    bias: Option<&Tensor>,
    stride: usize,
    padding: usize,
    out: &mut Tensor,
) -> Result<()> {
    let input_dims = input.shape().dims().to_vec();
    let weight_dims = weight.shape().dims().to_vec();
    if input_dims.len() != 3 || weight_dims.len() != 3 {
        return Err(Error::Other(format!(
            "whisper conv1d expects rank-3 input/weight, got {input_dims:?} / {weight_dims:?}"
        )));
    }
    if stride == 0 {
        return Err(Error::Other("whisper conv1d stride must be non-zero".into()));
    }
    if weight_dims[2] == 0 {
        return Err(Error::Other("whisper conv1d kernel width must be non-zero".into()));
    }
    if weight_dims[1] != input_dims[2] {
        return Err(Error::Other(format!(
            "whisper conv1d channel mismatch: input {input_dims:?}, weight {weight_dims:?}"
        )));
    }
    expect_f16_on_device(ctx, input, "conv1d input")?;
    expect_f16_on_device(ctx, weight, "conv1d weight")?;
    if let Some(bias) = bias {
        if bias.dtype() != DTYPE
            || bias.device() != Device::Cuda(ctx.device_id())
            || bias.shape().dims() != [weight_dims[0]]
        {
            return Err(Error::Other(format!(
                "whisper conv1d bias must be [{}] {DTYPE:?} on device, got {:?} {:?}",
                weight_dims[0],
                bias.shape().dims(),
                bias.dtype()
            )));
        }
    }
    let in_length = input_dims[1];
    let kernel = weight_dims[2];
    // PyTorch Conv1d (dilation 1): floor((L_in + 2p - k) / s) + 1.
    let in_length_i64 = i64::try_from(in_length)
        .map_err(|_| Error::Other("whisper conv1d input length exceeds i64".into()))?;
    let kernel_i64 = i64::try_from(kernel)
        .map_err(|_| Error::Other("whisper conv1d kernel exceeds i64".into()))?;
    let stride_i64 = i64::try_from(stride)
        .map_err(|_| Error::Other("whisper conv1d stride exceeds i64".into()))?;
    let padded_i64 = i64::try_from(padding)
        .map_err(|_| Error::Other("whisper conv1d padding exceeds i64".into()))?
        .checked_mul(2)
        .ok_or_else(|| Error::Other("whisper conv1d padding overflow".into()))?;
    let numerator = in_length_i64
        .checked_add(padded_i64)
        .and_then(|value| value.checked_sub(kernel_i64))
        .ok_or_else(|| Error::Other("whisper conv1d output length overflow".into()))?;
    let out_length = if numerator >= 0 {
        usize::try_from(numerator / stride_i64 + 1)
            .map_err(|_| Error::Other("whisper conv1d output length exceeds usize".into()))?
    } else {
        0
    };
    let expected = [input_dims[0], out_length, weight_dims[0]];
    let out_dims = out.shape().dims().to_vec();
    if out_dims != expected || out.dtype() != DTYPE || out.device() != Device::Cuda(ctx.device_id()) {
        return Err(Error::Other(format!(
            "conv1d output mismatch: {:?} {:?} on {:?}, expected {DTYPE:?} {expected:?} on device {}",
            out_dims,
            out.dtype(),
            out.device(),
            ctx.device_id()
        )));
    }
    let mut args = Conv1dArgs::new(Conv1dSemantic::Conv1d, input, weight, out);
    args.stride = stride;
    args.padding = padding;
    if let Some(bias) = bias {
        args = args.with_bias(bias);
    }
    ops::conv1d(ctx, args).map_err(|error| {
        Error::Other(format!(
            "conv1d in={input_dims:?} w={weight_dims:?} out_len={out_length}: {error}"
        ))
    })?;
    Ok(())
}

/// LayerNorm over the last axis of an F16 tensor (rank-2 or rank-3).
pub(crate) fn layer_norm(
    ctx: &Context,
    input: &Tensor,
    weight: &Tensor,
    bias: &Tensor,
    eps: f32,
) -> Result<Tensor> {
    let dims = input.shape().dims().to_vec();
    let mut out = alloc(ctx, &dims)?;
    layer_norm_into(ctx, input, weight, bias, eps, &mut out)?;
    Ok(out)
}

/// LayerNorm into a caller-owned buffer.
pub(crate) fn layer_norm_into(
    ctx: &Context,
    input: &Tensor,
    weight: &Tensor,
    bias: &Tensor,
    eps: f32,
    out: &mut Tensor,
) -> Result<()> {
    let dims = input.shape().dims().to_vec();
    let out_dims = out.shape().dims().to_vec();
    if dims.is_empty() || out_dims != dims || out.dtype() != DTYPE {
        return Err(Error::Other(format!(
            "layer_norm output mismatch: {:?} {:?}, expected {DTYPE:?} {dims:?}",
            out_dims,
            out.dtype()
        )));
    }
    if !eps.is_finite() || eps < 0.0 {
        return Err(Error::Other(format!(
            "layer_norm eps must be finite and non-negative, got {eps}"
        )));
    }
    expect_f16_on_device(ctx, input, "layer_norm input")?;
    expect_f16_on_device(ctx, weight, "layer_norm weight")?;
    expect_f16_on_device(ctx, bias, "layer_norm bias")?;
    expect_f16_on_device(ctx, out, "layer_norm out")?;
    let cols = *dims.last().unwrap_or(&0);
    if cols == 0 {
        return Err(Error::Other("layer_norm needs a non-empty last dimension".into()));
    }
    if weight.shape().numel() != cols || bias.shape().numel() != cols {
        return Err(Error::Other(format!(
            "layer_norm weight/bias must hold {cols} values, got {}/{}",
            weight.shape().numel(),
            bias.shape().numel()
        )));
    }
    ops::norm(ctx, NormArgs::layer(input, weight, bias, out, eps))
        .map_err(|error| Error::Other(format!("layer_norm in={dims:?}: {error}")))?;
    Ok(())
}

/// Elementwise add into a caller-owned buffer.
pub(crate) fn add_into(ctx: &Context, a: &Tensor, b: &Tensor, out: &mut Tensor) -> Result<()> {
    let dims = a.shape().dims().to_vec();
    let out_dims = out.shape().dims().to_vec();
    if b.shape().dims() != dims || out_dims != dims || out.dtype() != DTYPE {
        return Err(Error::Other(format!(
            "add shape output mismatch: a={dims:?} b={:?} out={out_dims:?} {:?}, expected {DTYPE:?}",
            b.shape().dims(),
            out.dtype()
        )));
    }
    expect_f16_on_device(ctx, a, "add a")?;
    expect_f16_on_device(ctx, b, "add b")?;
    expect_f16_on_device(ctx, out, "add out")?;
    apxinf_cuda_new::whisper_add(ctx, a, b, out)
}

/// Host -> device upload into a fixed-address buffer, issued on the context
/// stream. The logical tensor bytes are copied directly into the destination
/// (no staging allocation), ordered with every later launch on that stream.
pub(crate) fn upload_into(ctx: &Context, host: &Tensor, dst: &Tensor) -> Result<()> {
    if host.device() != Device::Cpu {
        return Err(Error::Other("upload source must be a CPU tensor".into()));
    }
    if host.shape().dims() != dst.shape().dims() || host.dtype() != dst.dtype() {
        return Err(Error::Other(format!(
            "upload mismatch: source {:?} {:?}, destination {:?} {:?}",
            host.shape().dims(),
            host.dtype(),
            dst.shape().dims(),
            dst.dtype()
        )));
    }
    if dst.device() != Device::Cuda(ctx.device_id()) {
        return Err(Error::Other(format!(
            "upload destination must be on CUDA {}, got {:?}",
            ctx.device_id(),
            dst.device()
        )));
    }
    let bytes = logical_bytes(host)?;
    let source = host
        .storage()
        .as_cpu()
        .ok_or_else(|| Error::Other("upload source has no CPU storage".into()))?;
    if source.len() < bytes {
        return Err(Error::Other(format!(
            "upload source storage has {} bytes, logical tensor needs {bytes}",
            source.len()
        )));
    }
    let destination = apxinf_cuda_new::CudaBuffer::from_tensor(dst).map_err(Error::Cuda)?;
    if destination.len() < bytes {
        return Err(Error::Other(format!(
            "upload destination storage has {} bytes, logical tensor needs {bytes}",
            destination.len()
        )));
    }
    if bytes == 0 {
        return Ok(());
    }
    destination
        .copy_from_host_on(&source[..bytes], ctx.stream())
        .map_err(Error::Cuda)
}

/// Exact GELU activation on an F16 tensor (erf-based, matching PyTorch's
/// `nn.GELU()` default used by Whisper's activation_fn).
pub(crate) fn gelu_exact(ctx: &Context, input: &Tensor) -> Result<Tensor> {
    let dims = input.shape().dims().to_vec();
    let mut out = alloc(ctx, &dims)?;
    gelu_into(ctx, input, &mut out)?;
    Ok(out)
}

/// Exact GELU into a caller-owned buffer (a persistent session buffer whose
/// address must stay fixed across transcriptions).
pub(crate) fn gelu_into(ctx: &Context, input: &Tensor, out: &mut Tensor) -> Result<()> {
    let dims = input.shape().dims().to_vec();
    let cols = *dims
        .last()
        .ok_or_else(|| Error::Other("gelu needs a rank".into()))?;
    if cols == 0 {
        return Err(Error::Other("gelu needs a non-empty last dimension".into()));
    }
    let total = logical_bytes(input)? / input.dtype().size_in_bytes();
    let rows = total / cols;
    let out_dims = out.shape().dims().to_vec();
    if out_dims != dims || out.dtype() != DTYPE {
        return Err(Error::Other(format!(
            "gelu output mismatch: {:?} {:?}, expected {DTYPE:?} {dims:?}",
            out_dims,
            out.dtype()
        )));
    }
    expect_f16_on_device(ctx, input, "gelu input")?;
    expect_f16_on_device(ctx, out, "gelu out")?;
    let flat = input.reshape(apxinf_core::Shape::new(vec![rows, cols]))?;
    let mut out_flat = out.reshape(apxinf_core::Shape::new(vec![rows, cols]))?;
    let mut args = PointwiseArgs::new(PointwiseSemantic::BiasActivation, &flat, &mut out_flat);
    args.activation = PointwiseActivation::GeluExact;
    ops::pointwise(ctx, args)
        .map_err(|error| Error::Other(format!("gelu_exact in={dims:?}: {error}")))?;
    Ok(())
}

/// `APXINF_WHISPER_DECODE_ATTN=0` routes the single-query cross-attention to
/// the generic FA2 operator; the default uses the split-KV decode kernel. The
/// kernel reads the query either premultiplied (see [`fuse_cq_scale`]) or
/// scaled on the launch stream, independently of that switch.
pub(crate) fn decode_attn() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("APXINF_WHISPER_DECODE_ATTN"))
}

/// Cached encoder K/V memory order for the decode cross-attention.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum DecodeAttnLayout {
    /// `[1, kv, 20, 64]`, as projected by the encoder bindings.
    Native,
    /// `[20, kv, 64]`, head-major, reordered once per transcription.
    Reorder,
}

/// `APXINF_WHISPER_DECODE_ATTN_LAYOUT=reorder` reads the cached encoder K/V
/// head-major; the default reads them in their projected order.
pub(crate) fn decode_attn_layout() -> DecodeAttnLayout {
    static LAYOUT: std::sync::OnceLock<DecodeAttnLayout> = std::sync::OnceLock::new();
    *LAYOUT.get_or_init(
        || match std::env::var("APXINF_WHISPER_DECODE_ATTN_LAYOUT") {
            Ok(value) if value == "reorder" => DecodeAttnLayout::Reorder,
            _ => DecodeAttnLayout::Native,
        },
    )
}

/// Single-query cross-attention over the cached encoder K/V into a
/// fixed-address buffer, falling back to the generic FA2 operator when the
/// operands or the environment do not select the split-KV decode kernel.
pub(crate) fn cross_attention_into(
    ctx: &Context,
    q: &Tensor,
    k_native: &Tensor,
    v_native: &Tensor,
    k_reorder: Option<(&Tensor, &Tensor)>,
    out: &mut Tensor,
    acc: &mut Tensor,
    ml: &mut Tensor,
) -> Result<()> {
    if decode_attn() {
        let (k, v, layout) = match (decode_attn_layout(), k_reorder) {
            (DecodeAttnLayout::Reorder, Some((k, v))) => (k, v, 1),
            _ => (k_native, v_native, 0),
        };
        if whisper_cross_attn_decode_supported(q, k, v, out, acc, ml, layout) {
            return whisper_cross_attn_decode(ctx, q, k, v, out, acc, ml, layout)
                .map_err(|error| Error::Other(format!("cross_attn decode: {error}")));
        }
    }
    let out_dims = out.shape().dims().to_vec();
    // FA2 writes `out` in place; the split-KV scratch stays untouched.
    ops::attention(
        ctx,
        AttentionArgs {
            mask: AttentionMask::None,
            scale: 1.0,
            ..AttentionArgs::new(q, k_native, v_native, out)
        },
    )
    .map_err(|error| Error::Other(format!("cross_attn fa2 out={out_dims:?}: {error}")))?;
    Ok(())
}

/// `APXINF_WHISPER_FUSE_EMBED=0` keeps the two decode embedding gathers and
/// their clamp-add as separate launches; on by default they merge into one.
pub(crate) fn fuse_embed() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("APXINF_WHISPER_FUSE_EMBED"))
}

/// `APXINF_WHISPER_FUSE_EMBED_LN=0` keeps the first decoder layer's LayerNorm
/// as its own launch; on by default it folds into the merged embedding launch
/// and implies [`fuse_embed`].
pub(crate) fn fuse_embed_ln() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("APXINF_WHISPER_FUSE_EMBED_LN"))
}

/// `APXINF_WHISPER_FUSE_ARGADV=1` merges the logits bias-add, the greedy
/// argmax and the decode advance step into one launch. Off by default.
pub(crate) fn fuse_argadv() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED
        .get_or_init(|| matches!(std::env::var("APXINF_WHISPER_FUSE_ARGADV"), Ok(v) if v == "1"))
}
