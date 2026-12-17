//! Whisper log-mel frontend nonlinear stages (power and log-mel transforms).
//!
//! The DFT projections and the mel filterbank run through the shared GEMM
//! operator in F32; these launches cover `power = re^2 + im^2` and the
//! log-mel transform `clamp 1e-10 -> log10 -> floor(global_max - 8) ->
//! (x + 4) / 4 -> f16`, with the global max reduced on device.

use crate::{transfers, CudaContext as Context};
use apxinf_core::{Device, Error, Result, Tensor};

use crate::ffi::abi::status;
use crate::ffi::abi::whisper_frontend as abi;

fn tensor_ptr(tensor: &Tensor, ctx: &Context, label: &str) -> Result<*mut std::ffi::c_void> {
    if tensor.device() != Device::Cuda(ctx.device_id()) {
        return Err(Error::Other(format!(
            "whisper frontend {label} tensor is not on device {}",
            ctx.device_id()
        )));
    }
    let buffer = crate::CudaBuffer::from_tensor(tensor).map_err(Error::Cuda)?;
    Ok(buffer.ptr() as *mut std::ffi::c_void)
}

/// Reflect-pad `waveform` by `pad`, gather `frames` rows of `n_fft` at
/// `hop` stride, and multiply by the `hann` window, all on device.
/// `frames_out` is `[frames, n_fft]` F32.
pub fn whisper_frames(
    ctx: &Context,
    waveform: &Tensor,
    hann: &Tensor,
    frames_out: &mut Tensor,
    n_fft: usize,
    hop: usize,
    pad: usize,
) -> Result<()> {
    let n_samples = waveform.shape().numel();
    let frames = frames_out.shape().dims().first().copied().unwrap_or(0);
    if frames_out.shape().numel() != frames * n_fft {
        return Err(Error::Other(format!(
            "whisper frames output has {} elements, expected {}",
            frames_out.shape().numel(),
            frames * n_fft
        )));
    }
    for (tensor, label) in [
        (waveform, "waveform"),
        (hann, "hann"),
        (frames_out, "frames"),
    ] {
        if tensor.dtype() != apxinf_core::DType::F32 {
            return Err(Error::Other(format!(
                "whisper frames {label} must be F32, got {:?}",
                tensor.dtype()
            )));
        }
    }
    if hann.shape().numel() != n_fft {
        return Err(Error::Other(format!(
            "whisper frames hann has {} elements, expected n_fft={n_fft}",
            hann.shape().numel()
        )));
    }
    let bindings = abi::FramesBindings {
        waveform: tensor_ptr(waveform, ctx, "waveform")?,
        hann: tensor_ptr(hann, ctx, "hann")?,
        frames: tensor_ptr(frames_out, ctx, "frames")?,
        stream: ctx.stream().handle(),
    };
    unsafe {
        status::check(abi::apxinf_whisper_frames_launch(
            ctx.runtime(),
            n_samples as i64,
            n_fft as i64,
            hop as i64,
            pad as i64,
            frames as i64,
            &bindings,
        ))?;
    }
    Ok(())
}

/// `power[i] = re[i]^2 + im[i]^2` over `count` F32 elements.
pub fn whisper_power(ctx: &Context, re: &Tensor, im: &Tensor, power: &mut Tensor) -> Result<()> {
    let count = re.shape().numel();
    if im.shape().numel() != count || power.shape().numel() != count {
        return Err(Error::Other(format!(
            "whisper power element count mismatch: re={} im={} out={}",
            count,
            im.shape().numel(),
            power.shape().numel()
        )));
    }
    for (tensor, label) in [(re, "re"), (im, "im"), (power, "power")] {
        if tensor.dtype() != apxinf_core::DType::F32 {
            return Err(Error::Other(format!(
                "whisper power {label} must be F32, got {:?}",
                tensor.dtype()
            )));
        }
    }
    let re_ptr = tensor_ptr(re, ctx, "re")?;
    let im_ptr = tensor_ptr(im, ctx, "im")?;
    let power_ptr = tensor_ptr(power, ctx, "power")?;
    let bindings = abi::PowerBindings {
        re: re_ptr,
        im: im_ptr,
        power: power_ptr,
        stream: ctx.stream().handle(),
    };
    unsafe {
        status::check(abi::apxinf_whisper_power_launch(
            ctx.runtime(),
            count as i64,
            &bindings,
        ))?;
    }
    Ok(())
}

/// Log-mel transform over an F32 `spec` `[rows, cols]` into an F16 output:
/// `out = (max(log10(clamp(spec, 1e-10)), global_max - 8) + 4) / 4`.
///
/// `max_scratch` is a device F32 tensor with at least
/// `blocks + 1` elements where `blocks = ceil(rows * cols / 256)` capped at
/// 4096; the caller may reuse one scratch allocation across calls.
pub fn whisper_log_mel(
    ctx: &Context,
    spec: &Tensor,
    out_f16: &mut Tensor,
    max_scratch: &mut Tensor,
) -> Result<()> {
    let dims = spec.shape().dims().to_vec();
    if dims.len() != 2 {
        return Err(Error::Other(format!(
            "whisper log-mel expects a rank-2 spec, got {dims:?}"
        )));
    }
    let count = dims[0] * dims[1];
    if out_f16.shape().numel() != count {
        return Err(Error::Other(format!(
            "whisper log-mel output has {} elements, expected {count}",
            out_f16.shape().numel()
        )));
    }
    if spec.dtype() != apxinf_core::DType::F32 || out_f16.dtype() != apxinf_core::DType::F16 {
        return Err(Error::Other(format!(
            "whisper log-mel dtypes: spec {:?} (want F32), out {:?} (want F16)",
            spec.dtype(),
            out_f16.dtype()
        )));
    }
    let blocks = ((count + 255) / 256).min(4096).max(1);
    if max_scratch.shape().numel() < blocks + 1 {
        return Err(Error::Other(format!(
            "whisper log-mel scratch has {} elements, needs {}",
            max_scratch.shape().numel(),
            blocks + 1
        )));
    }
    if max_scratch.dtype() != apxinf_core::DType::F32 {
        return Err(Error::Other(format!(
            "whisper log-mel scratch must be F32, got {:?}",
            max_scratch.dtype()
        )));
    }
    let spec_ptr = tensor_ptr(spec, ctx, "spec")?;
    let out_ptr = tensor_ptr(out_f16, ctx, "out_f16")?;
    let scratch_ptr = tensor_ptr(max_scratch, ctx, "max_scratch")?;
    let bindings = abi::LogMelBindings {
        spec: spec_ptr,
        out_f16: out_ptr,
        max_scratch: scratch_ptr,
        stream: ctx.stream().handle(),
    };
    unsafe {
        status::check(abi::apxinf_whisper_log_mel_launch(
            ctx.runtime(),
            dims[0] as i64,
            dims[1] as i64,
            &bindings,
        ))?;
    }
    Ok(())
}

/// Upload a host F32 tensor to the context device.
pub fn to_device_f32(ctx: &Context, shape: &[usize], values: &[f32]) -> Result<Tensor> {
    let host = Tensor::from_f32(shape.to_vec(), values)?;
    transfers::to_cuda(&host, ctx.device_id())
}

/// `out = clamp(a + b, +-64504)` over `count` F16 elements (encoder
/// residual add with the reference's F16 finfo clamp).
pub fn whisper_add(ctx: &Context, a: &Tensor, b: &Tensor, out: &mut Tensor) -> Result<()> {
    let count = a.shape().numel();
    for (tensor, label) in [(a, "a"), (b, "b"), (out, "out")] {
        if tensor.dtype() != apxinf_core::DType::F16 {
            return Err(Error::Other(format!(
                "whisper add {label} must be F16, got {:?}",
                tensor.dtype()
            )));
        }
    }
    if b.shape().numel() != count || out.shape().numel() != count {
        return Err(Error::Other(format!(
            "whisper add element count mismatch: a={count} b={} out={}",
            b.shape().numel(),
            out.shape().numel()
        )));
    }
    let bindings = abi::AddBindings {
        a: tensor_ptr(a, ctx, "a")?,
        b: tensor_ptr(b, ctx, "b")?,
        out: tensor_ptr(out, ctx, "out")?,
        stream: ctx.stream().handle(),
    };
    unsafe {
        status::check(abi::apxinf_whisper_add_launch(
            ctx.runtime(),
            count as i64,
            &bindings,
        ))?;
    }
    Ok(())
}

/// In-place `x *= scale` over `count` F16 elements (exact for power-of-two
/// scales such as Whisper's head_dim^-0.5 = 0.125).
pub fn whisper_scale(ctx: &Context, x: &mut Tensor, scale: f32) -> Result<()> {
    let count = x.shape().numel();
    if x.dtype() != apxinf_core::DType::F16 {
        return Err(Error::Other(format!(
            "whisper scale x must be F16, got {:?}",
            x.dtype()
        )));
    }
    if !scale.is_finite() || scale == 0.0 {
        return Err(Error::Other(
            "whisper scale must be finite and non-zero".into(),
        ));
    }
    let bindings = abi::ScaleBindings {
        x: tensor_ptr(x, ctx, "x")?,
        stream: ctx.stream().handle(),
    };
    unsafe {
        status::check(abi::apxinf_whisper_scale_launch(
            ctx.runtime(),
            count as i64,
            scale,
            &bindings,
        ))?;
    }
    Ok(())
}

/// Split a packed `[T, 3E]` F16 QKV projection into contiguous `[B, T, H, D]`
/// Q, K, V tensors (one kernel launch).
pub fn whisper_qkv_split(
    ctx: &Context,
    qkv: &Tensor,
    batch: usize,
    tokens: usize,
    heads: usize,
    head_dim: usize,
) -> Result<(Tensor, Tensor, Tensor)> {
    let dims = qkv.shape().dims();
    let embed = heads * head_dim;
    if dims.len() != 2 || dims[1] != 3 * embed || dims[0] != batch * tokens {
        return Err(Error::Other(format!(
            "whisper qkv split expects [{}, {}], got {dims:?}",
            batch * tokens,
            3 * embed
        )));
    }
    let shape = apxinf_core::Shape::new(vec![batch, tokens, heads, head_dim]);
    let mut q = ctx.allocate_output(shape.clone(), apxinf_core::DType::F16)?;
    let mut k = ctx.allocate_output(shape.clone(), apxinf_core::DType::F16)?;
    let mut v = ctx.allocate_output(shape, apxinf_core::DType::F16)?;
    whisper_qkv_split_into(
        ctx, qkv, batch, tokens, heads, head_dim, &mut q, &mut k, &mut v,
    )?;
    Ok((q, k, v))
}

/// [`whisper_qkv_split`] into caller-owned Q/K/V buffers (persistent session
/// buffers whose addresses must stay fixed).
#[allow(clippy::too_many_arguments)]
pub fn whisper_qkv_split_into(
    ctx: &Context,
    qkv: &Tensor,
    batch: usize,
    tokens: usize,
    heads: usize,
    head_dim: usize,
    q: &mut Tensor,
    k: &mut Tensor,
    v: &mut Tensor,
) -> Result<()> {
    let dims = qkv.shape().dims();
    let embed = heads * head_dim;
    if dims.len() != 2 || dims[1] != 3 * embed || dims[0] != batch * tokens {
        return Err(Error::Other(format!(
            "whisper qkv split expects [{}, {}], got {dims:?}",
            batch * tokens,
            3 * embed
        )));
    }
    if qkv.dtype() != apxinf_core::DType::F16 {
        return Err(Error::Other(format!(
            "whisper qkv split must be F16, got {:?}",
            qkv.dtype()
        )));
    }
    let expected = [batch, tokens, heads, head_dim];
    for (name, out) in [("q", &q), ("k", &k), ("v", &v)] {
        if out.dtype() != apxinf_core::DType::F16
            || out.shape().dims() != expected
            || out.device() != Device::Cuda(ctx.device_id())
        {
            return Err(Error::Other(format!(
                "whisper qkv split {name} buffer must be {expected:?} F16 on device, got {:?} {:?}",
                out.shape().dims(),
                out.dtype()
            )));
        }
    }
    let bindings = abi::QkvSplitBindings {
        qkv: tensor_ptr(qkv, ctx, "qkv")?,
        q: tensor_ptr(q, ctx, "q")?,
        k: tensor_ptr(k, ctx, "k")?,
        v: tensor_ptr(v, ctx, "v")?,
        stream: ctx.stream().handle(),
    };
    unsafe {
        status::check(abi::apxinf_whisper_qkv_split_launch(
            ctx.runtime(),
            tokens as i64,
            embed as i64,
            &bindings,
        ))?;
    }
    Ok(())
}

/// F16 embedding gather without scaling: `out[t, :] = table[ids[t], :]` for
/// an F16 `[vocab, hidden]` table and an I32 `[tokens]` id tensor. Whisper's
/// `scale_embedding` is false, so no sqrt(width) factor applies.
pub fn whisper_gather(
    ctx: &Context,
    table: &Tensor,
    ids: &Tensor,
    tokens: usize,
) -> Result<Tensor> {
    let table_dims = table.shape().dims().to_vec();
    if table_dims.len() != 2 || table.dtype() != apxinf_core::DType::F16 {
        return Err(Error::Other(format!(
            "whisper gather table must be rank-2 F16, got {:?} {:?}",
            table.dtype(),
            table_dims
        )));
    }
    let hidden = table_dims[1];
    let mut out = ctx
        .allocate_output(
            apxinf_core::Shape::new(vec![tokens, hidden]),
            apxinf_core::DType::F16,
        )
        .map_err(|e| Error::Other(format!("gather alloc: {e}")))?;
    whisper_gather_into(ctx, table, ids, tokens, &mut out)?;
    Ok(out)
}

/// [`whisper_gather`] into a caller-owned buffer (a persistent session buffer
/// whose address must stay fixed).
pub fn whisper_gather_into(
    ctx: &Context,
    table: &Tensor,
    ids: &Tensor,
    tokens: usize,
    out: &mut Tensor,
) -> Result<()> {
    let table_dims = table.shape().dims().to_vec();
    if table_dims.len() != 2 || table.dtype() != apxinf_core::DType::F16 {
        return Err(Error::Other(format!(
            "whisper gather table must be rank-2 F16, got {:?} {:?}",
            table.dtype(),
            table_dims
        )));
    }
    let (vocab, hidden) = (table_dims[0], table_dims[1]);
    if ids.dtype() != apxinf_core::DType::I32
        || ids.shape().dims() != [tokens]
        || ids.device() != Device::Cuda(ctx.device_id())
    {
        return Err(Error::Other(format!(
            "whisper gather ids must be device I32 [{}], got {:?} {:?}",
            tokens,
            ids.dtype(),
            ids.shape().dims()
        )));
    }
    if out.dtype() != apxinf_core::DType::F16
        || out.shape().dims() != [tokens, hidden]
        || out.device() != Device::Cuda(ctx.device_id())
    {
        return Err(Error::Other(format!(
            "whisper gather out must be [{}, {}] F16 on device, got {:?} {:?}",
            tokens,
            hidden,
            out.shape().dims(),
            out.dtype()
        )));
    }
    let bindings = abi::GatherBindings {
        table: tensor_ptr(table, ctx, "table")?,
        ids: tensor_ptr(ids, ctx, "ids")?,
        out: tensor_ptr(out, ctx, "out")?,
        stream: ctx.stream().handle(),
    };
    unsafe {
        status::check(abi::apxinf_whisper_gather_launch(
            ctx.runtime(),
            tokens as i64,
            hidden as i64,
            vocab as i64,
            &bindings,
        ))?;
    }
    Ok(())
}

/// Index of the largest F16 logit in a contiguous row (`count` elements);
/// the first occurrence wins, matching `torch.argmax`. Writes one I32 into
/// `index`, which must be a device `[1]` I32 tensor.
pub fn whisper_argmax(ctx: &Context, logits: &Tensor, index: &Tensor) -> Result<()> {
    let count = logits.shape().numel();
    if logits.dtype() != apxinf_core::DType::F16 {
        return Err(Error::Other(format!(
            "whisper argmax logits must be F16, got {:?}",
            logits.dtype()
        )));
    }
    if index.dtype() != apxinf_core::DType::I32 || index.shape().numel() != 1 {
        return Err(Error::Other(format!(
            "whisper argmax index must be I32 [1], got {:?} {:?}",
            index.dtype(),
            index.shape().dims()
        )));
    }
    let bindings = abi::ArgmaxBindings {
        logits: tensor_ptr(logits, ctx, "logits")?,
        index: tensor_ptr(index, ctx, "index")?,
        stream: ctx.stream().handle(),
    };
    unsafe {
        status::check(abi::apxinf_whisper_argmax_launch(
            ctx.runtime(),
            count as i64,
            &bindings,
        ))?;
    }
    Ok(())
}

/// Split a packed `[T, 3E]` F16 QKV projection into `[B, T, H, D]` Q, K, V and
/// apply `q_scale` to Q in the same pass. Identical to
/// [`whisper_qkv_split_into`] followed by [`whisper_scale`] on Q whenever
/// `q_scale` is a power of two, which is the only scale Whisper uses.
#[allow(clippy::too_many_arguments)]
pub fn whisper_qkv_split_scale_into(
    ctx: &Context,
    qkv: &Tensor,
    batch: usize,
    tokens: usize,
    heads: usize,
    head_dim: usize,
    q_scale: f32,
    q: &mut Tensor,
    k: &mut Tensor,
    v: &mut Tensor,
) -> Result<()> {
    let dims = qkv.shape().dims();
    let embed = heads * head_dim;
    if dims.len() != 2 || dims[1] != 3 * embed || dims[0] != batch * tokens {
        return Err(Error::Other(format!(
            "whisper qkv split scale expects [{}, {}], got {dims:?}",
            batch * tokens,
            3 * embed
        )));
    }
    if qkv.dtype() != apxinf_core::DType::F16 {
        return Err(Error::Other(format!(
            "whisper qkv split scale must be F16, got {:?}",
            qkv.dtype()
        )));
    }
    if !q_scale.is_finite() || q_scale == 0.0 {
        return Err(Error::Other(
            "whisper qkv split scale must be finite and non-zero".into(),
        ));
    }
    let expected = [batch, tokens, heads, head_dim];
    for (name, out) in [("q", &q), ("k", &k), ("v", &v)] {
        if out.dtype() != apxinf_core::DType::F16
            || out.shape().dims() != expected
            || out.device() != Device::Cuda(ctx.device_id())
        {
            return Err(Error::Other(format!(
                "whisper qkv split scale {name} buffer must be {expected:?} F16 on device, got {:?} {:?}",
                out.shape().dims(),
                out.dtype()
            )));
        }
    }
    let bindings = abi::QkvSplitScaleBindings {
        qkv: tensor_ptr(qkv, ctx, "qkv")?,
        q: tensor_ptr(q, ctx, "q")?,
        k: tensor_ptr(k, ctx, "k")?,
        v: tensor_ptr(v, ctx, "v")?,
        stream: ctx.stream().handle(),
    };
    unsafe {
        status::check(abi::apxinf_whisper_qkv_split_scale_launch(
            ctx.runtime(),
            tokens as i64,
            embed as i64,
            q_scale,
            &bindings,
        ))?;
    }
    Ok(())
}

/// Split a packed `[T, 3E]` F16 QKV projection into `[B, T, H, D]` Q, K, V,
/// apply `q_scale` to Q, and write the K/V rows at `position` into the
/// per-layer caches, all in one launch. Identical to
/// [`whisper_qkv_split_scale_into`] followed by a cache row append of the
/// split K and V.
#[allow(clippy::too_many_arguments)]
pub fn whisper_qkv_split_scale_append_into(
    ctx: &Context,
    qkv: &Tensor,
    batch: usize,
    tokens: usize,
    heads: usize,
    head_dim: usize,
    q_scale: f32,
    q: &mut Tensor,
    k: &mut Tensor,
    v: &mut Tensor,
    cache_k: &Tensor,
    cache_v: &Tensor,
    position: &Tensor,
) -> Result<()> {
    let dims = qkv.shape().dims();
    let embed = heads * head_dim;
    if dims.len() != 2 || dims[1] != 3 * embed || dims[0] != batch * tokens {
        return Err(Error::Other(format!(
            "whisper qkv split scale append expects [{}, {}], got {dims:?}",
            batch * tokens,
            3 * embed
        )));
    }
    if qkv.dtype() != apxinf_core::DType::F16 {
        return Err(Error::Other(format!(
            "whisper qkv split scale append must be F16, got {:?}",
            qkv.dtype()
        )));
    }
    if !q_scale.is_finite() || q_scale == 0.0 {
        return Err(Error::Other(
            "whisper qkv split scale append scale must be finite and non-zero".into(),
        ));
    }
    let expected = [batch, tokens, heads, head_dim];
    for (name, out) in [("q", &q), ("k", &k), ("v", &v)] {
        if out.dtype() != apxinf_core::DType::F16
            || out.shape().dims() != expected
            || out.device() != Device::Cuda(ctx.device_id())
        {
            return Err(Error::Other(format!(
                "whisper qkv split scale append {name} buffer must be {expected:?} F16 on device, got {:?} {:?}",
                out.shape().dims(),
                out.dtype()
            )));
        }
    }
    let (capacity, cols) = append_cache_extent(cache_k.shape().dims())?;
    let (value_capacity, value_cols) = append_cache_extent(cache_v.shape().dims())?;
    if value_capacity != capacity || value_cols != cols {
        return Err(Error::Other(
            "whisper qkv split scale append needs equal key and value cache extents".into(),
        ));
    }
    if cols != tokens * embed {
        return Err(Error::Other(format!(
            "whisper qkv split scale append cache row is {cols}, expected {}",
            tokens * embed
        )));
    }
    if cache_k.dtype() != apxinf_core::DType::F16
        || cache_v.dtype() != apxinf_core::DType::F16
        || cache_k.device() != Device::Cuda(ctx.device_id())
        || cache_v.device() != Device::Cuda(ctx.device_id())
    {
        return Err(Error::Other(
            "whisper qkv split scale append caches must be F16 on device".into(),
        ));
    }
    if position.dtype() != apxinf_core::DType::I32 || position.shape().dims() != [1] {
        return Err(Error::Other(format!(
            "whisper qkv split scale append position must be I32 [1], got {:?} {:?}",
            position.shape().dims(),
            position.dtype()
        )));
    }
    let bindings = abi::QkvSplitScaleAppendBindings {
        qkv: tensor_ptr(qkv, ctx, "qkv")?,
        q: tensor_ptr(q, ctx, "q")?,
        k: tensor_ptr(k, ctx, "k")?,
        v: tensor_ptr(v, ctx, "v")?,
        cache_k: tensor_ptr(cache_k, ctx, "cache_k")?,
        cache_v: tensor_ptr(cache_v, ctx, "cache_v")?,
        position: tensor_ptr(position, ctx, "position")?,
        stream: ctx.stream().handle(),
    };
    unsafe {
        status::check(abi::apxinf_whisper_qkv_split_scale_append_launch(
            ctx.runtime(),
            tokens as i64,
            embed as i64,
            q_scale,
            cols as i64,
            capacity as i64,
            &bindings,
        ))?;
    }
    Ok(())
}

/// `(capacity, cols)` of a KV cache shaped `[capacity, cols]` or
/// `[1, capacity, heads, dim]`.
fn append_cache_extent(dims: &[usize]) -> Result<(usize, usize)> {
    let (capacity, cols) = match dims {
        [capacity, cols] => (*capacity, *cols),
        [1, capacity, heads, dim] => (*capacity, *heads * *dim),
        _ => {
            return Err(Error::Other(format!(
                "whisper qkv split scale append cache must be [capacity, cols] or [1, capacity, heads, dim], got {dims:?}"
            )))
        }
    };
    if capacity == 0 || cols == 0 {
        return Err(Error::Other(
            "whisper qkv split scale append cache has an empty extent".into(),
        ));
    }
    Ok((capacity, cols))
}

/// `hidden = clamp(a + b)` and `normalized = LayerNorm(hidden)` in one launch,
/// with the same reduction order and F16 round-trip as [`whisper_add`]
/// followed by the generic layer-norm operator on `hidden`.
#[allow(clippy::too_many_arguments)]
pub fn whisper_add_layer_norm(
    ctx: &Context,
    a: &Tensor,
    b: &Tensor,
    weight: &Tensor,
    bias: &Tensor,
    hidden: &mut Tensor,
    normalized: &mut Tensor,
    rows: usize,
    cols: usize,
    eps: f32,
) -> Result<()> {
    let expected = [rows, cols];
    for (tensor, label) in [(a, "a"), (b, "b")] {
        if tensor.dtype() != apxinf_core::DType::F16 || tensor.shape().dims() != expected {
            return Err(Error::Other(format!(
                "whisper add layer norm {label} must be {expected:?} F16, got {:?} {:?}",
                tensor.shape().dims(),
                tensor.dtype()
            )));
        }
    }
    for (tensor, label) in [(&*hidden, "hidden"), (&*normalized, "normalized")] {
        if tensor.dtype() != apxinf_core::DType::F16 || tensor.shape().dims() != expected {
            return Err(Error::Other(format!(
                "whisper add layer norm {label} must be {expected:?} F16, got {:?} {:?}",
                tensor.shape().dims(),
                tensor.dtype()
            )));
        }
    }
    for (tensor, label) in [(weight, "weight"), (bias, "bias")] {
        if tensor.dtype() != apxinf_core::DType::F16 || tensor.shape().numel() != cols {
            return Err(Error::Other(format!(
                "whisper add layer norm {label} must be {cols} F16 values, got {:?} {:?}",
                tensor.shape().dims(),
                tensor.dtype()
            )));
        }
    }
    let bindings = abi::AddLayerNormBindings {
        a: tensor_ptr(a, ctx, "a")?,
        b: tensor_ptr(b, ctx, "b")?,
        weight: tensor_ptr(weight, ctx, "weight")?,
        bias: tensor_ptr(bias, ctx, "bias")?,
        hidden: tensor_ptr(hidden, ctx, "hidden")?,
        normalized: tensor_ptr(normalized, ctx, "normalized")?,
        stream: ctx.stream().handle(),
    };
    unsafe {
        status::check(abi::apxinf_whisper_add_layer_norm_launch(
            ctx.runtime(),
            rows as i64,
            cols as i64,
            eps,
            &bindings,
        ))?;
    }
    Ok(())
}

/// Whether [`whisper_gemv`] serves these operands: F16 throughout, `x` of
/// `[1, k]`, `w` of `[k, n]` with an even `n`, `out` of `[1, n]`, an optional
/// F16 `[n]` bias, and `k` inside the kernel's shared-memory budget.
pub fn whisper_gemv_supported(x: &Tensor, w: &Tensor, out: &Tensor, bias: Option<&Tensor>) -> bool {
    const MAX_K: usize = 24576;
    let x_dims = x.shape().dims();
    let w_dims = w.shape().dims();
    let out_dims = out.shape().dims();
    x_dims.len() == 2
        && x_dims[0] == 1
        && w_dims.len() == 2
        && w_dims[0] == x_dims[1]
        && w_dims[1] % 2 == 0
        && w_dims[1] > 0
        && w_dims[0] <= MAX_K
        && out_dims.len() == 2
        && out_dims[0] == 1
        && out_dims[1] == w_dims[1]
        && x.dtype() == apxinf_core::DType::F16
        && w.dtype() == apxinf_core::DType::F16
        && out.dtype() == apxinf_core::DType::F16
        && bias.map_or(true, |b| {
            b.dtype() == apxinf_core::DType::F16 && b.shape().dims() == [w_dims[1]]
        })
}

/// `out = w^T x` for one row of an F16 `[kdim, n]` row-major weight, F32
/// accumulation, F16 result.
pub fn whisper_gemv(
    ctx: &Context,
    x: &Tensor,
    w: &Tensor,
    out: &mut Tensor,
    bias: Option<&Tensor>,
) -> Result<()> {
    if !whisper_gemv_supported(x, w, out, bias) {
        return Err(Error::Other(
            "whisper gemv operand contract mismatch".into(),
        ));
    }
    let kdim = w.shape().dims()[0];
    let n = w.shape().dims()[1];
    let bindings = abi::GemvBindings {
        w: tensor_ptr(w, ctx, "w")?,
        x: tensor_ptr(x, ctx, "x")?,
        out: tensor_ptr(out, ctx, "out")?,
        bias: match bias {
            Some(tensor) => tensor_ptr(tensor, ctx, "bias")? as *const std::ffi::c_void,
            None => std::ptr::null(),
        },
        stream: ctx.stream().handle(),
    };
    unsafe {
        status::check(abi::apxinf_whisper_gemv_launch(
            ctx.runtime(),
            kdim as i64,
            n as i64,
            &bindings,
        ))?;
    }
    Ok(())
}

/// Whether `pointer` satisfies the 16-byte alignment the vectorized kernels
/// assume.
fn aligned16(pointer: *const std::ffi::c_void) -> bool {
    pointer as usize % 16 == 0
}

/// Whether [`whisper_cross_attn_decode`] serves these operands: F16 `q`/`out`
/// of `[1, 1, 20, 64]`, F16 `k`/`v` in layout 0 (`[1, kv, 20, 64]`) or
/// layout 1 (`[20, kv, 64]`), F32 scratch `acc` of `[8, 20, 64]` and `ml` of
/// `[8, 20, 2]`, and `kv` inside the kernel's bound.
pub fn whisper_cross_attn_decode_supported(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    out: &Tensor,
    acc: &Tensor,
    ml: &Tensor,
    layout: i32,
) -> bool {
    const HEADS: usize = 20;
    const HEAD_DIM: usize = 64;
    const SPLITS: usize = 8;
    let q_dims = q.shape().dims();
    let k_dims = k.shape().dims();
    let v_dims = v.shape().dims();
    let out_dims = out.shape().dims();
    let acc_dims = acc.shape().dims();
    let ml_dims = ml.shape().dims();
    let kv_ok = match layout {
        0 => {
            k_dims.len() == 4
                && k_dims[0] == 1
                && k_dims[2] == HEADS
                && k_dims[3] == HEAD_DIM
                && (1..=4096).contains(&k_dims[1])
                && v_dims == k_dims
        }
        1 => {
            k_dims.len() == 3
                && k_dims[0] == HEADS
                && (1..=4096).contains(&k_dims[1])
                && k_dims[2] == HEAD_DIM
                && v_dims == k_dims
        }
        _ => false,
    };
    kv_ok
        && q_dims == [1, 1, HEADS, HEAD_DIM]
        && out_dims == [1, 1, HEADS, HEAD_DIM]
        && acc_dims == [SPLITS, HEADS, HEAD_DIM]
        && ml_dims == [SPLITS, HEADS, 2]
        && q.dtype() == apxinf_core::DType::F16
        && k.dtype() == apxinf_core::DType::F16
        && v.dtype() == apxinf_core::DType::F16
        && out.dtype() == apxinf_core::DType::F16
        && acc.dtype() == apxinf_core::DType::F32
        && ml.dtype() == apxinf_core::DType::F32
}

/// Single-query cross-attention over a cached encoder K/V, F32 accumulation,
/// F16 result. `layout` 0 reads K/V as `[1, kv, 20, 64]`, layout 1 as
/// `[20, kv, 64]` (see [`whisper_cross_attn_reorder`]).
pub fn whisper_cross_attn_decode(
    ctx: &Context,
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    out: &mut Tensor,
    acc: &mut Tensor,
    ml: &mut Tensor,
    layout: i32,
) -> Result<()> {
    const HEADS: usize = 20;
    const HEAD_DIM: usize = 64;
    if !whisper_cross_attn_decode_supported(q, k, v, out, acc, ml, layout) {
        return Err(Error::Other(
            "whisper cross-attn operand contract mismatch".into(),
        ));
    }
    let kv = k.shape().dims()[1];
    let q_ptr = tensor_ptr(q, ctx, "q")?;
    let k_ptr = tensor_ptr(k, ctx, "k")?;
    let v_ptr = tensor_ptr(v, ctx, "v")?;
    let out_ptr = tensor_ptr(out, ctx, "out")?;
    let acc_ptr = tensor_ptr(acc, ctx, "acc")?;
    let ml_ptr = tensor_ptr(ml, ctx, "ml")?;
    if !aligned16(q_ptr)
        || !aligned16(k_ptr)
        || !aligned16(v_ptr)
        || !aligned16(out_ptr)
        || !aligned16(acc_ptr)
        || !aligned16(ml_ptr)
    {
        return Err(Error::Other("whisper cross-attn buffer misaligned".into()));
    }
    let bindings = abi::CrossAttnBindings {
        q: q_ptr,
        k: k_ptr,
        v: v_ptr,
        out: out_ptr,
        acc_partial: acc_ptr,
        ml_partial: ml_ptr,
        layout,
        stream: ctx.stream().handle(),
    };
    unsafe {
        status::check(abi::apxinf_whisper_cross_attn_decode_launch(
            ctx.runtime(),
            kv as i64,
            HEADS as i64,
            HEAD_DIM as i64,
            &bindings,
        ))?;
    }
    Ok(())
}

/// One-shot `[1, kv, 20, 64]` -> `[20, kv, 64]` F16 reorder for layout 1.
pub fn whisper_cross_attn_reorder(ctx: &Context, src: &Tensor, dst: &mut Tensor) -> Result<()> {
    const HEADS: usize = 20;
    const HEAD_DIM: usize = 64;
    let src_dims = src.shape().dims();
    let dst_dims = dst.shape().dims();
    let ok = src_dims.len() == 4
        && src_dims[0] == 1
        && src_dims[2] == HEADS
        && src_dims[3] == HEAD_DIM
        && (1..=4096).contains(&src_dims[1])
        && dst_dims == [HEADS, src_dims[1], HEAD_DIM]
        && src.dtype() == apxinf_core::DType::F16
        && dst.dtype() == apxinf_core::DType::F16;
    if !ok {
        return Err(Error::Other(
            "whisper cross-attn reorder operand contract mismatch".into(),
        ));
    }
    let src_ptr = tensor_ptr(src, ctx, "reorder src")?;
    let dst_ptr = tensor_ptr(dst, ctx, "reorder dst")?;
    let bindings = abi::CrossAttnReorderBindings {
        src: src_ptr,
        dst: dst_ptr,
        stream: ctx.stream().handle(),
    };
    unsafe {
        status::check(abi::apxinf_whisper_cross_attn_reorder_launch(
            ctx.runtime(),
            src_dims[1] as i64,
            HEADS as i64,
            HEAD_DIM as i64,
            &bindings,
        ))?;
    }
    Ok(())
}

/// Advance the loop-carried decode state from the device and set the enclosing
/// WHILE handle.
///
/// The step consumes `index[0]` (the token the body's argmax just wrote),
/// appends it to the run list in `ctrl`, moves `pos_ids` and every layer's
/// `[valid_key_tokens, query_start]` word pair to the next position, and writes
/// the handle. `eos` stops the loop on the end-of-sequence token; `ctrl`'s
/// `limit` stops it on the position cap.
///
/// `ordered` must be a host-mapped (device-visible) array of `layers` 64-bit
/// device pointers; the kernel dereferences it on the device.
#[allow(clippy::too_many_arguments)]
pub fn whisper_decode_advance(
    ctx: &Context,
    handle: u64,
    pos_ids: &Tensor,
    ordered: &crate::HostMappedBuffer,
    layers: usize,
    index: &Tensor,
    ctrl: &crate::HostMappedBuffer,
    eos: i32,
) -> Result<()> {
    if layers == 0 {
        return Err(Error::Other(
            "whisper decode advance needs at least one layer".into(),
        ));
    }
    if ordered.address().device() != ctx.device_id() {
        return Err(Error::Other(format!(
            "whisper decode advance layer table is on CUDA {}, expected {}",
            ordered.address().device(),
            ctx.device_id()
        )));
    }
    if ordered.len() < layers * std::mem::size_of::<u64>() {
        return Err(Error::Other(format!(
            "whisper decode advance layer table is {} bytes, need {}",
            ordered.len(),
            layers * std::mem::size_of::<u64>()
        )));
    }
    if index.dtype() != apxinf_core::DType::I32 || index.shape().numel() != 1 {
        return Err(Error::Other(format!(
            "whisper decode advance index must be I32 [1], got {:?} {:?}",
            index.dtype(),
            index.shape().dims()
        )));
    }
    let bindings = abi::DecodeAdvanceBindings {
        pos_ids: tensor_ptr(pos_ids, ctx, "pos_ids")?,
        ordered: ordered.address().ptr().cast_const(),
        layers: layers as i64,
        index: tensor_ptr(index, ctx, "index")?.cast_const(),
        ctrl: ctrl.address().ptr(),
        stream: ctx.stream().handle(),
    };
    unsafe {
        status::check(abi::apxinf_whisper_decode_advance_launch(
            ctx.runtime(),
            handle,
            eos,
            &bindings,
        ))?;
    }
    Ok(())
}

/// Create a CUDA 13 WHILE conditional node with an empty body graph and a
/// condition handle whose default value is 1 (the first replay enters the body).
pub fn whisper_while_graph_create(ctx: &Context) -> Result<crate::WhileGraph> {
    let mut parent: *mut std::ffi::c_void = std::ptr::null_mut();
    let mut body: *mut std::ffi::c_void = std::ptr::null_mut();
    let mut handle: u64 = 0;
    unsafe {
        status::check(abi::apxinf_whisper_while_graph_create(
            ctx.runtime(),
            &mut parent,
            &mut body,
            &mut handle,
        ))?;
    }
    Ok(crate::WhileGraph::from_parts(parent, body, handle))
}

/// Node audit of a captured graph: `(nodes, memcpy nodes)`.
pub fn whisper_graph_audit(graph: *mut std::ffi::c_void) -> Result<(i64, i64)> {
    let mut nodes: i64 = 0;
    let mut memcpys: i64 = 0;
    unsafe {
        status::check(abi::apxinf_whisper_graph_audit(
            graph,
            &mut nodes,
            &mut memcpys,
        ))?;
    }
    Ok((nodes, memcpys))
}

/// Fused decode embedding: `out = clamp(table[ids[0]] + positions[pos_ids[0]])`
/// in one launch, element-wise identical to [`whisper_gather_into`] twice
/// followed by [`whisper_add`].
pub fn whisper_embed_add(
    ctx: &Context,
    table: &Tensor,
    ids: &Tensor,
    positions: &Tensor,
    pos_ids: &Tensor,
    out: &mut Tensor,
) -> Result<()> {
    let table_dims = table.shape().dims().to_vec();
    if table_dims.len() != 2 || table.dtype() != apxinf_core::DType::F16 {
        return Err(Error::Other(format!(
            "whisper embed add table must be rank-2 F16, got {:?} {:?}",
            table.dtype(),
            table_dims
        )));
    }
    let (vocab, hidden) = (table_dims[0], table_dims[1]);
    let pos_dims = positions.shape().dims().to_vec();
    if pos_dims.len() != 2 || pos_dims[1] != hidden || positions.dtype() != apxinf_core::DType::F16
    {
        return Err(Error::Other(format!(
            "whisper embed add positions must be [rows, {}] F16, got {:?} {:?}",
            hidden,
            positions.dtype(),
            pos_dims
        )));
    }
    for (tensor, label) in [(ids, "ids"), (pos_ids, "pos_ids")] {
        if tensor.dtype() != apxinf_core::DType::I32
            || tensor.shape().dims() != [1]
            || tensor.device() != Device::Cuda(ctx.device_id())
        {
            return Err(Error::Other(format!(
                "whisper embed add {label} must be device I32 [1], got {:?} {:?}",
                tensor.dtype(),
                tensor.shape().dims()
            )));
        }
    }
    if out.dtype() != apxinf_core::DType::F16
        || out.shape().dims() != [1, hidden]
        || out.device() != Device::Cuda(ctx.device_id())
    {
        return Err(Error::Other(format!(
            "whisper embed add out must be [1, {}] F16 on device, got {:?} {:?}",
            hidden,
            out.shape().dims(),
            out.dtype()
        )));
    }
    let bindings = abi::EmbedAddBindings {
        table: tensor_ptr(table, ctx, "table")?,
        ids: tensor_ptr(ids, ctx, "ids")?,
        positions: tensor_ptr(positions, ctx, "positions")?,
        pos_ids: tensor_ptr(pos_ids, ctx, "pos_ids")?,
        out: tensor_ptr(out, ctx, "out")?,
        stream: ctx.stream().handle(),
    };
    unsafe {
        status::check(abi::apxinf_whisper_embed_add_launch(
            ctx.runtime(),
            1,
            hidden as i64,
            vocab as i64,
            pos_dims[0] as i64,
            &bindings,
        ))?;
    }
    Ok(())
}

/// Fused decode embedding and first-layer LayerNorm: [`whisper_embed_add`]
/// followed by the same normalization the generic layer-norm operator applies
/// to that row, in one launch.
#[allow(clippy::too_many_arguments)]
pub fn whisper_embed_add_layer_norm(
    ctx: &Context,
    table: &Tensor,
    ids: &Tensor,
    positions: &Tensor,
    pos_ids: &Tensor,
    weight: &Tensor,
    bias: &Tensor,
    hidden_out: &mut Tensor,
    normalized: &mut Tensor,
    eps: f32,
) -> Result<()> {
    let table_dims = table.shape().dims().to_vec();
    if table_dims.len() != 2 || table.dtype() != apxinf_core::DType::F16 {
        return Err(Error::Other(format!(
            "whisper embed layer norm table must be rank-2 F16, got {:?} {:?}",
            table.dtype(),
            table_dims
        )));
    }
    let (vocab, hidden) = (table_dims[0], table_dims[1]);
    let pos_dims = positions.shape().dims().to_vec();
    if pos_dims.len() != 2 || pos_dims[1] != hidden || positions.dtype() != apxinf_core::DType::F16
    {
        return Err(Error::Other(format!(
            "whisper embed layer norm positions must be [rows, {}] F16, got {:?} {:?}",
            hidden,
            positions.dtype(),
            pos_dims
        )));
    }
    for (tensor, label) in [(ids, "ids"), (pos_ids, "pos_ids")] {
        if tensor.dtype() != apxinf_core::DType::I32
            || tensor.shape().dims() != [1]
            || tensor.device() != Device::Cuda(ctx.device_id())
        {
            return Err(Error::Other(format!(
                "whisper embed layer norm {label} must be device I32 [1], got {:?} {:?}",
                tensor.dtype(),
                tensor.shape().dims()
            )));
        }
    }
    for (tensor, label) in [(weight, "weight"), (bias, "bias")] {
        if tensor.dtype() != apxinf_core::DType::F16 || tensor.shape().numel() != hidden {
            return Err(Error::Other(format!(
                "whisper embed layer norm {label} must be {hidden} F16 values, got {:?} {:?}",
                tensor.shape().dims(),
                tensor.dtype()
            )));
        }
    }
    for (tensor, label) in [(&*hidden_out, "hidden"), (&*normalized, "normalized")] {
        if tensor.dtype() != apxinf_core::DType::F16
            || tensor.shape().dims() != [1, hidden]
            || tensor.device() != Device::Cuda(ctx.device_id())
        {
            return Err(Error::Other(format!(
                "whisper embed layer norm {label} must be [1, {}] F16 on device, got {:?} {:?}",
                hidden,
                tensor.shape().dims(),
                tensor.dtype()
            )));
        }
    }
    let bindings = abi::EmbedAddLayerNormBindings {
        table: tensor_ptr(table, ctx, "table")?,
        ids: tensor_ptr(ids, ctx, "ids")?,
        positions: tensor_ptr(positions, ctx, "positions")?,
        pos_ids: tensor_ptr(pos_ids, ctx, "pos_ids")?,
        weight: tensor_ptr(weight, ctx, "weight")?,
        bias: tensor_ptr(bias, ctx, "bias")?,
        hidden: tensor_ptr(hidden_out, ctx, "hidden")?,
        normalized: tensor_ptr(normalized, ctx, "normalized")?,
        stream: ctx.stream().handle(),
    };
    unsafe {
        status::check(abi::apxinf_whisper_embed_add_layer_norm_launch(
            ctx.runtime(),
            1,
            hidden as i64,
            vocab as i64,
            pos_dims[0] as i64,
            eps,
            &bindings,
        ))?;
    }
    Ok(())
}

/// Fused [`whisper_argmax`] over `clamp(logits + bias)` and
/// [`whisper_decode_advance`] in one launch: the token is written to `index`,
/// then appended, the position row and attention words advanced and the WHILE
/// handle set exactly as the separate advance step does.
#[allow(clippy::too_many_arguments)]
pub fn whisper_argmax_advance(
    ctx: &Context,
    handle: u64,
    logits: &Tensor,
    bias: &Tensor,
    index: &Tensor,
    pos_ids: &Tensor,
    ordered: &crate::HostMappedBuffer,
    layers: usize,
    ctrl: &crate::HostMappedBuffer,
    eos: i32,
) -> Result<()> {
    if layers == 0 {
        return Err(Error::Other(
            "whisper argmax advance needs at least one layer".into(),
        ));
    }
    if ordered.address().device() != ctx.device_id() {
        return Err(Error::Other(format!(
            "whisper argmax advance layer table is on CUDA {}, expected {}",
            ordered.address().device(),
            ctx.device_id()
        )));
    }
    if ordered.len() < layers * std::mem::size_of::<u64>() {
        return Err(Error::Other(format!(
            "whisper argmax advance layer table is {} bytes, need {}",
            ordered.len(),
            layers * std::mem::size_of::<u64>()
        )));
    }
    let count = logits.shape().numel();
    if logits.dtype() != apxinf_core::DType::F16
        || bias.dtype() != apxinf_core::DType::F16
        || bias.shape().numel() != count
    {
        return Err(Error::Other(format!(
            "whisper argmax advance needs matching F16 logits and bias, got {:?} {:?} / {:?} {:?}",
            logits.dtype(),
            logits.shape().dims(),
            bias.dtype(),
            bias.shape().dims()
        )));
    }
    if index.dtype() != apxinf_core::DType::I32 || index.shape().numel() != 1 {
        return Err(Error::Other(format!(
            "whisper argmax advance index must be I32 [1], got {:?} {:?}",
            index.dtype(),
            index.shape().dims()
        )));
    }
    let bindings = abi::ArgmaxAdvanceBindings {
        logits: tensor_ptr(logits, ctx, "logits")?,
        bias: tensor_ptr(bias, ctx, "bias")?,
        index: tensor_ptr(index, ctx, "index")?,
        pos_ids: tensor_ptr(pos_ids, ctx, "pos_ids")?,
        ordered: ordered.address().ptr().cast_const(),
        layers: layers as i64,
        ctrl: ctrl.address().ptr(),
        stream: ctx.stream().handle(),
    };
    unsafe {
        status::check(abi::apxinf_whisper_argmax_advance_launch(
            ctx.runtime(),
            handle,
            eos,
            count as i64,
            &bindings,
        ))?;
    }
    Ok(())
}
