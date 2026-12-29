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

fn geometry_overflow() -> Error {
    Error::Other("whisper frontend geometry exceeds the supported range".into())
}

fn elements(tensor: &Tensor) -> Result<usize> {
    tensor
        .shape()
        .dims()
        .iter()
        .try_fold(1usize, |count, dim| count.checked_mul(*dim))
        .ok_or_else(geometry_overflow)
}

fn abi_size(size: usize) -> Result<i64> {
    i64::try_from(size).map_err(|_| geometry_overflow())
}

/// Resolve a tensor's device pointer, checking both that it lives on the
/// context device and that its backing storage holds `count` elements.
///
/// The storage check keeps a shape element count that disagrees with the
/// allocation (the #219 reflect-range case) from reaching a kernel that would
/// read past the end.
fn tensor_ptr_checked(
    tensor: &Tensor,
    ctx: &Context,
    count: usize,
    label: &str,
) -> Result<*mut std::ffi::c_void> {
    if tensor.device() != Device::Cuda(ctx.device_id()) {
        return Err(Error::Other(format!(
            "whisper frontend {label} tensor is not on device {}",
            ctx.device_id()
        )));
    }
    let required = count
        .checked_mul(tensor.dtype().size_in_bytes())
        .ok_or_else(geometry_overflow)?;
    let buffer = crate::CudaBuffer::from_tensor(tensor).map_err(Error::Cuda)?;
    if buffer.len() < required {
        return Err(Error::Other(format!(
            "whisper frontend {label} storage has {} bytes, needs {required}",
            buffer.len()
        )));
    }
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
    let n_samples = elements(waveform)?;
    let out_dims = frames_out.shape().dims();
    let [frames, cols] = out_dims else {
        return Err(Error::Other(format!(
            "whisper frames output must be rank-2 [frames, n_fft], got {out_dims:?}"
        )));
    };
    if n_samples == 0 || n_fft == 0 || hop == 0 || *frames == 0 || *cols != n_fft {
        return Err(Error::Other(format!(
            "whisper frames invalid geometry: samples={n_samples} n_fft={n_fft} hop={hop} pad={pad} out={out_dims:?}"
        )));
    }
    if pad >= n_samples || pad >= n_fft {
        return Err(Error::Other(
            "whisper frames pad exceeds reflect range".into(),
        ));
    }
    let expected = frames.checked_mul(n_fft).ok_or_else(geometry_overflow)?;
    let out_count = elements(frames_out)?;
    if out_count != expected {
        return Err(Error::Other(format!(
            "whisper frames output has {out_count} elements, expected {expected}"
        )));
    }
    let samples_i = abi_size(n_samples)?;
    let n_fft_i = abi_size(n_fft)?;
    let hop_i = abi_size(hop)?;
    let pad_i = abi_size(pad)?;
    let frames_i = abi_size(*frames)?;
    let last_padded = samples_i - 1 + pad_i;
    let last_first = n_fft_i - 1 - pad_i;
    let remaining = last_padded - last_first;
    if remaining < 0 || frames_i - 1 > remaining / hop_i {
        return Err(Error::Other(
            "whisper frames range exceeds the padded signal".into(),
        ));
    }
    for (tensor, label) in [(waveform, "waveform"), (hann, "hann"), (frames_out, "frames")] {
        if tensor.dtype() != apxinf_core::DType::F32 {
            return Err(Error::Other(format!(
                "whisper frames {label} must be F32, got {:?}",
                tensor.dtype()
            )));
        }
    }
    let hann_count = elements(hann)?;
    if hann_count != n_fft {
        return Err(Error::Other(format!(
            "whisper frames hann has {hann_count} elements, expected n_fft={n_fft}"
        )));
    }
    let bindings = abi::FramesBindings {
        waveform: tensor_ptr_checked(waveform, ctx, n_samples, "waveform")?,
        hann: tensor_ptr_checked(hann, ctx, hann_count, "hann")?,
        frames: tensor_ptr_checked(frames_out, ctx, out_count, "frames")?,
        stream: ctx.stream().handle(),
    };
    unsafe {
        status::check(abi::apxinf_whisper_frames_launch(
            ctx.runtime(),
            samples_i,
            n_fft_i,
            hop_i,
            pad_i,
            frames_i,
            &bindings,
        ))
    }
}

/// `power[i] = re[i]^2 + im[i]^2` over `count` F32 elements.
pub fn whisper_power(ctx: &Context, re: &Tensor, im: &Tensor, power: &mut Tensor) -> Result<()> {
    let count = elements(re)?;
    let im_count = elements(im)?;
    let out_count = elements(power)?;
    if im_count != count || out_count != count {
        return Err(Error::Other(format!(
            "whisper power element count mismatch: re={count} im={im_count} out={out_count}"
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
    let bindings = abi::PowerBindings {
        re: tensor_ptr_checked(re, ctx, count, "re")?,
        im: tensor_ptr_checked(im, ctx, count, "im")?,
        power: tensor_ptr_checked(power, ctx, count, "power")?,
        stream: ctx.stream().handle(),
    };
    unsafe {
        status::check(abi::apxinf_whisper_power_launch(
            ctx.runtime(),
            abi_size(count)?,
            &bindings,
        ))
    }
}

/// Log-mel transform over an F32 `spec` `[rows, cols]` into an F16 output:
/// `out = (max(log10(clamp(spec, 1e-10)), global_max - 8) + 4) / 4`.
///
/// `max_scratch` is a device F32 tensor with at least `blocks + 1` elements
/// where `blocks = ceil(rows * cols / 256)` capped at 4096; the caller may
/// reuse one scratch allocation across calls.
pub fn whisper_log_mel(
    ctx: &Context,
    spec: &Tensor,
    out_f16: &mut Tensor,
    max_scratch: &Tensor,
) -> Result<()> {
    let dims = spec.shape().dims();
    let &[rows, cols] = dims else {
        return Err(Error::Other(format!(
            "whisper log-mel expects a rank-2 spec, got {dims:?}"
        )));
    };
    if rows == 0 || cols == 0 {
        return Err(Error::Other(
            "whisper log-mel expects a non-empty spec".into(),
        ));
    }
    let count = rows.checked_mul(cols).ok_or_else(geometry_overflow)?;
    let out_count = elements(out_f16)?;
    if out_count != count {
        return Err(Error::Other(format!(
            "whisper log-mel output has {out_count} elements, expected {count}"
        )));
    }
    if spec.dtype() != apxinf_core::DType::F32 || out_f16.dtype() != apxinf_core::DType::F16 {
        return Err(Error::Other(format!(
            "whisper log-mel dtypes: spec {:?} (want F32), out {:?} (want F16)",
            spec.dtype(),
            out_f16.dtype()
        )));
    }
    let blocks = count.div_ceil(256).clamp(1, 4096);
    let scratch_count = elements(max_scratch)?;
    if scratch_count < blocks + 1 {
        return Err(Error::Other(format!(
            "whisper log-mel scratch has {scratch_count} elements, needs {}",
            blocks + 1
        )));
    }
    if max_scratch.dtype() != apxinf_core::DType::F32 {
        return Err(Error::Other(format!(
            "whisper log-mel scratch must be F32, got {:?}",
            max_scratch.dtype()
        )));
    }
    let bindings = abi::LogMelBindings {
        spec: tensor_ptr_checked(spec, ctx, count, "spec")?,
        out_f16: tensor_ptr_checked(out_f16, ctx, count, "out_f16")?,
        max_scratch: tensor_ptr_checked(max_scratch, ctx, scratch_count, "max_scratch")?,
        stream: ctx.stream().handle(),
    };
    unsafe {
        status::check(abi::apxinf_whisper_log_mel_launch(
            ctx.runtime(),
            abi_size(rows)?,
            abi_size(cols)?,
            &bindings,
        ))
    }
}

/// Upload a host F32 tensor to the context device, ordered on the context
/// stream so every later launch on that stream observes it.
///
/// A legacy-default-stream `cudaMemcpy` is *not* ordered against the context's
/// non-blocking stream, so the upload must go through `to_cuda_on`.
pub fn stream_ordered_upload(ctx: &Context, shape: &[usize], values: &[f32]) -> Result<Tensor> {
    let expected = shape
        .iter()
        .try_fold(1usize, |count, dim| count.checked_mul(*dim))
        .ok_or_else(geometry_overflow)?;
    if expected != values.len() {
        return Err(Error::Other(format!(
            "whisper upload shape {shape:?} has {expected} elements, got {} values",
            values.len()
        )));
    }
    let host = Tensor::from_f32(shape.to_vec(), values)?;
    transfers::to_cuda_on(ctx, &host)
}

/// Previous name of [`stream_ordered_upload`], kept for the whisper family.
pub fn to_device_f32(ctx: &Context, shape: &[usize], values: &[f32]) -> Result<Tensor> {
    stream_ordered_upload(ctx, shape, values)
}

/// `out = clamp(a + b, +-64504)` over `count` F16 elements (encoder
/// residual add with the reference's F16 finfo clamp).
pub fn whisper_add(ctx: &Context, a: &Tensor, b: &Tensor, out: &mut Tensor) -> Result<()> {
    let count = elements(a)?;
    for (tensor, label) in [(a, "a"), (b, "b"), (out, "out")] {
        if tensor.dtype() != apxinf_core::DType::F16 {
            return Err(Error::Other(format!(
                "whisper add {label} must be F16, got {:?}",
                tensor.dtype()
            )));
        }
    }
    if !matches!(b.shape().dims(), dims if dims == a.shape().dims())
        || !matches!(out.shape().dims(), dims if dims == a.shape().dims())
    {
        return Err(Error::Other(format!(
            "whisper add shape mismatch: a={:?} b={:?} out={:?}",
            a.shape().dims(),
            b.shape().dims(),
            out.shape().dims()
        )));
    }
    let bindings = abi::AddBindings {
        a: tensor_ptr_checked(a, ctx, count, "a")?,
        b: tensor_ptr_checked(b, ctx, count, "b")?,
        out: tensor_ptr_checked(out, ctx, count, "out")?,
        stream: ctx.stream().handle(),
    };
    unsafe {
        status::check(abi::apxinf_whisper_add_launch(
            ctx.runtime(),
            abi_size(count)?,
            &bindings,
        ))?;
    }
    Ok(())
}

/// In-place `x *= scale` over `count` F16 elements (exact for power-of-two
/// scales such as Whisper's head_dim^-0.5 = 0.125).
pub fn whisper_scale(ctx: &Context, x: &mut Tensor, scale: f32) -> Result<()> {
    let count = elements(x)?;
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
        x: tensor_ptr_checked(x, ctx, count, "x")?,
        stream: ctx.stream().handle(),
    };
    unsafe {
        status::check(abi::apxinf_whisper_scale_launch(
            ctx.runtime(),
            abi_size(count)?,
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
    let embed = heads.checked_mul(head_dim).ok_or_else(geometry_overflow)?;
    let rows = batch.checked_mul(tokens).ok_or_else(geometry_overflow)?;
    let cols = embed.checked_mul(3).ok_or_else(geometry_overflow)?;
    if embed == 0 || rows == 0 || dims.len() != 2 || dims[1] != cols || dims[0] != rows {
        return Err(Error::Other(format!(
            "whisper qkv split expects [{rows}, {cols}], got {dims:?}"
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
    let embed = heads.checked_mul(head_dim).ok_or_else(geometry_overflow)?;
    let rows = batch.checked_mul(tokens).ok_or_else(geometry_overflow)?;
    let cols = embed.checked_mul(3).ok_or_else(geometry_overflow)?;
    if embed == 0 || rows == 0 || dims.len() != 2 || dims[1] != cols || dims[0] != rows {
        return Err(Error::Other(format!(
            "whisper qkv split expects [{rows}, {cols}], got {dims:?}"
        )));
    }
    if qkv.dtype() != apxinf_core::DType::F16 {
        return Err(Error::Other(format!(
            "whisper qkv split must be F16, got {:?}",
            qkv.dtype()
        )));
    }
    let out_elems = rows.checked_mul(embed).ok_or_else(geometry_overflow)?;
    let qkv_elems = rows.checked_mul(cols).ok_or_else(geometry_overflow)?;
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
        qkv: tensor_ptr_checked(qkv, ctx, qkv_elems, "qkv")?,
        q: tensor_ptr_checked(q, ctx, out_elems, "q")?,
        k: tensor_ptr_checked(k, ctx, out_elems, "k")?,
        v: tensor_ptr_checked(v, ctx, out_elems, "v")?,
        stream: ctx.stream().handle(),
    };
    unsafe {
        status::check(abi::apxinf_whisper_qkv_split_launch(
            ctx.runtime(),
            abi_size(rows)?,
            abi_size(embed)?,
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
    if vocab == 0 || hidden == 0 {
        return Err(Error::Other(
            "whisper gather table must be non-empty".into(),
        ));
    }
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
    let table_elems = vocab.checked_mul(hidden).ok_or_else(geometry_overflow)?;
    let out_elems = tokens.checked_mul(hidden).ok_or_else(geometry_overflow)?;
    let bindings = abi::GatherBindings {
        table: tensor_ptr_checked(table, ctx, table_elems, "table")?,
        ids: tensor_ptr_checked(ids, ctx, tokens, "ids")?,
        out: tensor_ptr_checked(out, ctx, out_elems, "out")?,
        stream: ctx.stream().handle(),
    };
    unsafe {
        status::check(abi::apxinf_whisper_gather_launch(
            ctx.runtime(),
            abi_size(tokens)?,
            abi_size(hidden)?,
            abi_size(vocab)?,
            &bindings,
        ))?;
    }
    Ok(())
}

/// Index of the largest F16 logit in a contiguous row (`count` elements);
/// the first occurrence wins, matching `torch.argmax`. Writes one I32 into
/// `index`, which must be a device `[1]` I32 tensor.
pub fn whisper_argmax(ctx: &Context, logits: &Tensor, index: &Tensor) -> Result<()> {
    let count = elements(logits)?;
    if count == 0 {
        return Err(Error::Other(
            "whisper argmax logits must not be empty".into(),
        ));
    }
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
        logits: tensor_ptr_checked(logits, ctx, count, "logits")?,
        index: tensor_ptr_checked(index, ctx, 1, "index")?,
        stream: ctx.stream().handle(),
    };
    unsafe {
        status::check(abi::apxinf_whisper_argmax_launch(
            ctx.runtime(),
            abi_size(count)?,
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
    let embed = heads.checked_mul(head_dim).ok_or_else(geometry_overflow)?;
    let rows = batch.checked_mul(tokens).ok_or_else(geometry_overflow)?;
    let cols = embed.checked_mul(3).ok_or_else(geometry_overflow)?;
    if embed == 0 || rows == 0 || dims.len() != 2 || dims[1] != cols || dims[0] != rows {
        return Err(Error::Other(format!(
            "whisper qkv split scale expects [{rows}, {cols}], got {dims:?}"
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
    let out_elems = rows.checked_mul(embed).ok_or_else(geometry_overflow)?;
    let qkv_elems = rows.checked_mul(cols).ok_or_else(geometry_overflow)?;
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
        qkv: tensor_ptr_checked(qkv, ctx, qkv_elems, "qkv")?,
        q: tensor_ptr_checked(q, ctx, out_elems, "q")?,
        k: tensor_ptr_checked(k, ctx, out_elems, "k")?,
        v: tensor_ptr_checked(v, ctx, out_elems, "v")?,
        stream: ctx.stream().handle(),
    };
    unsafe {
        status::check(abi::apxinf_whisper_qkv_split_scale_launch(
            ctx.runtime(),
            abi_size(rows)?,
            abi_size(embed)?,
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
    if batch != 1 {
        return Err(Error::Other(format!(
            "whisper qkv split scale append only supports batch 1, got {batch}"
        )));
    }
    let dims = qkv.shape().dims();
    let embed = heads.checked_mul(head_dim).ok_or_else(geometry_overflow)?;
    let rows = batch.checked_mul(tokens).ok_or_else(geometry_overflow)?;
    let cols = embed.checked_mul(3).ok_or_else(geometry_overflow)?;
    if embed == 0 || rows == 0 || dims.len() != 2 || dims[1] != cols || dims[0] != rows {
        return Err(Error::Other(format!(
            "whisper qkv split scale append expects [{rows}, {cols}], got {dims:?}"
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
    let out_elems = rows.checked_mul(embed).ok_or_else(geometry_overflow)?;
    let qkv_elems = rows.checked_mul(cols).ok_or_else(geometry_overflow)?;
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
    let (capacity, cache_cols) = append_cache_extent(cache_k.shape().dims())?;
    let (value_capacity, value_cols) = append_cache_extent(cache_v.shape().dims())?;
    if value_capacity != capacity || value_cols != cache_cols {
        return Err(Error::Other(
            "whisper qkv split scale append needs equal key and value cache extents".into(),
        ));
    }
    let expected_cols = tokens.checked_mul(embed).ok_or_else(geometry_overflow)?;
    if cache_cols != expected_cols {
        return Err(Error::Other(format!(
            "whisper qkv split scale append cache row is {cache_cols}, expected {expected_cols}"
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
    let cache_elems = capacity.checked_mul(cache_cols).ok_or_else(geometry_overflow)?;
    let bindings = abi::QkvSplitScaleAppendBindings {
        qkv: tensor_ptr_checked(qkv, ctx, qkv_elems, "qkv")?,
        q: tensor_ptr_checked(q, ctx, out_elems, "q")?,
        k: tensor_ptr_checked(k, ctx, out_elems, "k")?,
        v: tensor_ptr_checked(v, ctx, out_elems, "v")?,
        cache_k: tensor_ptr_checked(cache_k, ctx, cache_elems, "cache_k")?,
        cache_v: tensor_ptr_checked(cache_v, ctx, cache_elems, "cache_v")?,
        position: tensor_ptr_checked(position, ctx, 1, "position")?,
        stream: ctx.stream().handle(),
    };
    unsafe {
        status::check(abi::apxinf_whisper_qkv_split_scale_append_launch(
            ctx.runtime(),
            abi_size(tokens)?,
            abi_size(embed)?,
            q_scale,
            abi_size(cache_cols)?,
            abi_size(capacity)?,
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
        [1, capacity, heads, dim] => {
            let cols = heads.checked_mul(*dim).ok_or_else(geometry_overflow)?;
            (*capacity, cols)
        }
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
    if rows == 0 || cols == 0 {
        return Err(Error::Other(
            "whisper add layer norm needs non-empty rows and cols".into(),
        ));
    }
    if !eps.is_finite() || eps < 0.0 {
        return Err(Error::Other(
            "whisper add layer norm eps must be finite and non-negative".into(),
        ));
    }
    let count = rows.checked_mul(cols).ok_or_else(geometry_overflow)?;
    let expected = [rows, cols];
    for (tensor, label) in [(a, "a"), (b, "b")] {
        if tensor.dtype() != apxinf_core::DType::F16 || tensor.shape().dims() != expected {
            return Err(Error::Other(format!(
                "whisper add layer norm {label} must be {expected:?} F16, got {:?} {:?}",
                tensor.shape().dims(),
                tensor.dtype()
            )));
        }
        if tensor.device() != Device::Cuda(ctx.device_id()) {
            return Err(Error::Other(format!(
                "whisper add layer norm {label} is not on device {}",
                ctx.device_id()
            )));
        }
    }
    for (tensor, label) in [(&*hidden, "hidden"), (&*normalized, "normalized")] {
        if tensor.dtype() != apxinf_core::DType::F16
            || tensor.shape().dims() != expected
            || tensor.device() != Device::Cuda(ctx.device_id())
        {
            return Err(Error::Other(format!(
                "whisper add layer norm {label} must be {expected:?} F16 on device, got {:?} {:?}",
                tensor.shape().dims(),
                tensor.dtype()
            )));
        }
    }
    for (tensor, label) in [(weight, "weight"), (bias, "bias")] {
        if tensor.dtype() != apxinf_core::DType::F16
            || tensor.shape().numel() != cols
            || tensor.device() != Device::Cuda(ctx.device_id())
        {
            return Err(Error::Other(format!(
                "whisper add layer norm {label} must be {cols} F16 values on device, got {:?} {:?}",
                tensor.shape().dims(),
                tensor.dtype()
            )));
        }
    }
    let bindings = abi::AddLayerNormBindings {
        a: tensor_ptr_checked(a, ctx, count, "a")?,
        b: tensor_ptr_checked(b, ctx, count, "b")?,
        weight: tensor_ptr_checked(weight, ctx, cols, "weight")?,
        bias: tensor_ptr_checked(bias, ctx, cols, "bias")?,
        hidden: tensor_ptr_checked(hidden, ctx, count, "hidden")?,
        normalized: tensor_ptr_checked(normalized, ctx, count, "normalized")?,
        stream: ctx.stream().handle(),
    };
    unsafe {
        status::check(abi::apxinf_whisper_add_layer_norm_launch(
            ctx.runtime(),
            abi_size(rows)?,
            abi_size(cols)?,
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
    const MAX_K: usize = 23552;
    let x_dims = x.shape().dims();
    let w_dims = w.shape().dims();
    let out_dims = out.shape().dims();
    x_dims.len() == 2
        && x_dims[0] == 1
        && w_dims.len() == 2
        && w_dims[0] == x_dims[1]
        && w_dims[1] % 2 == 0
        && w_dims[1] > 0
        && w_dims[1] <= (i32::MAX as usize) - 7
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
    let w_elems = kdim.checked_mul(n).ok_or_else(geometry_overflow)?;
    if w.dtype() != apxinf_core::DType::F16
        || x.dtype() != apxinf_core::DType::F16
        || out.dtype() != apxinf_core::DType::F16
    {
        return Err(Error::Other(
            "whisper gemv operands must be F16".into(),
        ));
    }
    let w_ptr = tensor_ptr_checked(w, ctx, w_elems, "w")?;
    let x_ptr = tensor_ptr_checked(x, ctx, kdim, "x")?;
    let out_ptr = tensor_ptr_checked(out, ctx, n, "out")?;
    if (w_ptr as usize) % 4 != 0 {
        return Err(Error::Other("whisper gemv weight is not 4-byte aligned".into()));
    }
    let bias_ptr = match bias {
        Some(tensor) => tensor_ptr_checked(tensor, ctx, n, "bias")? as *const std::ffi::c_void,
        None => std::ptr::null(),
    };
    let bindings = abi::GemvBindings {
        w: w_ptr,
        x: x_ptr,
        out: out_ptr,
        bias: bias_ptr,
        stream: ctx.stream().handle(),
    };
    unsafe {
        status::check(abi::apxinf_whisper_gemv_launch(
            ctx.runtime(),
            abi_size(kdim)?,
            abi_size(n)?,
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
    const MAX_KV: usize = 1500;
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
                && (1..=MAX_KV).contains(&k_dims[1])
                && v_dims == k_dims
        }
        1 => {
            k_dims.len() == 3
                && k_dims[0] == HEADS
                && (1..=MAX_KV).contains(&k_dims[1])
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
    let q_elems = HEADS * HEAD_DIM;
    let kv_elems = kv
        .checked_mul(HEADS)
        .and_then(|count| count.checked_mul(HEAD_DIM))
        .ok_or_else(geometry_overflow)?;
    let acc_elems = 8 * HEADS * HEAD_DIM;
    let ml_elems = 8 * HEADS * 2;
    let q_ptr = tensor_ptr_checked(q, ctx, q_elems, "q")?;
    let k_ptr = tensor_ptr_checked(k, ctx, kv_elems, "k")?;
    let v_ptr = tensor_ptr_checked(v, ctx, kv_elems, "v")?;
    let out_ptr = tensor_ptr_checked(out, ctx, q_elems, "out")?;
    let acc_ptr = tensor_ptr_checked(acc, ctx, acc_elems, "acc")?;
    let ml_ptr = tensor_ptr_checked(ml, ctx, ml_elems, "ml")?;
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
            abi_size(kv)?,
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
        && (1..=1500).contains(&src_dims[1])
        && dst_dims == [HEADS, src_dims[1], HEAD_DIM]
        && src.dtype() == apxinf_core::DType::F16
        && dst.dtype() == apxinf_core::DType::F16;
    if !ok {
        return Err(Error::Other(
            "whisper cross-attn reorder operand contract mismatch".into(),
        ));
    }
    let kv = src_dims[1];
    let elems = kv
        .checked_mul(HEADS)
        .and_then(|count| count.checked_mul(HEAD_DIM))
        .ok_or_else(geometry_overflow)?;
    let src_ptr = tensor_ptr_checked(src, ctx, elems, "reorder src")?;
    let dst_ptr = tensor_ptr_checked(dst, ctx, elems, "reorder dst")?;
    if !aligned16(src_ptr) || !aligned16(dst_ptr) {
        return Err(Error::Other(
            "whisper cross-attn reorder buffer misaligned".into(),
        ));
    }
    let bindings = abi::CrossAttnReorderBindings {
        src: src_ptr,
        dst: dst_ptr,
        stream: ctx.stream().handle(),
    };
    unsafe {
        status::check(abi::apxinf_whisper_cross_attn_reorder_launch(
            ctx.runtime(),
            abi_size(src_dims[1])?,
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
/// Control-block layout shared with `apxinf_whisper_decode_ctrl_t`.
const ADVANCE_CTRL_WORDS: usize = 4;
const ADVANCE_MAX_TOKENS: usize = 448;
const ADVANCE_CTRL_BYTES: usize = (ADVANCE_CTRL_WORDS + ADVANCE_MAX_TOKENS) * 4;

fn check_mapped_buffer(
    ctx: &Context,
    buffer: &crate::HostMappedBuffer,
    required: usize,
    alignment: usize,
    label: &str,
) -> Result<()> {
    if buffer.address().device() != ctx.device_id() {
        return Err(Error::Other(format!(
            "whisper {label} is on CUDA {}, expected {}",
            buffer.address().device(),
            ctx.device_id()
        )));
    }
    if buffer.len() < required {
        return Err(Error::Other(format!(
            "whisper {label} is {} bytes, need {required}",
            buffer.len()
        )));
    }
    if alignment > 1 && buffer.address().ptr() as usize % alignment != 0 {
        return Err(Error::Other(format!(
            "whisper {label} is not {alignment}-byte aligned"
        )));
    }
    Ok(())
}

fn check_advance_ctrl(ctx: &Context, ctrl: &crate::HostMappedBuffer) -> Result<()> {
    check_mapped_buffer(ctx, ctrl, ADVANCE_CTRL_BYTES, 16, "control block")
}

fn check_i32_scalar_buf(
    ctx: &Context,
    tensor: &Tensor,
    label: &str,
) -> Result<(crate::CudaBuffer, *mut std::ffi::c_void)> {
    if tensor.dtype() != apxinf_core::DType::I32 || tensor.shape().dims() != [1] {
        return Err(Error::Other(format!(
            "whisper {label} must be I32 [1], got {:?} {:?}",
            tensor.dtype(),
            tensor.shape().dims()
        )));
    }
    if tensor.device() != Device::Cuda(ctx.device_id()) {
        return Err(Error::Other(format!(
            "whisper frontend {label} tensor is not on device {}",
            ctx.device_id()
        )));
    }
    let buffer = crate::CudaBuffer::from_tensor(tensor).map_err(Error::Cuda)?;
    let required = std::mem::size_of::<i32>();
    if buffer.len() < required {
        return Err(Error::Other(format!(
            "whisper frontend {label} storage has {} bytes, needs {required}",
            buffer.len()
        )));
    }
    let ptr = buffer.ptr() as *mut std::ffi::c_void;
    if (ptr as usize) % std::mem::align_of::<i32>() != 0 {
        return Err(Error::Other(format!(
            "whisper {label} is not {}-byte aligned",
            std::mem::align_of::<i32>()
        )));
    }
    Ok((buffer, ptr))
}

fn check_f16_buf(
    ctx: &Context,
    tensor: &Tensor,
    count: usize,
    label: &str,
) -> Result<(crate::CudaBuffer, *mut std::ffi::c_void)> {
    if tensor.device() != Device::Cuda(ctx.device_id()) {
        return Err(Error::Other(format!(
            "whisper frontend {label} tensor is not on device {}",
            ctx.device_id()
        )));
    }
    let required = count
        .checked_mul(tensor.dtype().size_in_bytes())
        .ok_or_else(geometry_overflow)?;
    let buffer = crate::CudaBuffer::from_tensor(tensor).map_err(Error::Cuda)?;
    if buffer.len() < required {
        return Err(Error::Other(format!(
            "whisper frontend {label} storage has {} bytes, needs {required}",
            buffer.len()
        )));
    }
    let ptr = buffer.ptr() as *mut std::ffi::c_void;
    if (ptr as usize) % std::mem::align_of::<u16>() != 0 {
        return Err(Error::Other(format!(
            "whisper {label} is not {}-byte aligned",
            std::mem::align_of::<u16>()
        )));
    }
    Ok((buffer, ptr))
}

struct WhisperDecodeAdvanceInner {
    ctrl: crate::HostMappedBuffer,
    pointers: crate::HostMappedBuffer,
    /// Cloned layer metadata handles so their host-mapped words remain valid
    /// for as long as this advance object (or any captured graph retaining it)
    /// can execute.
    layers: Vec<crate::KvCacheDecodeMeta>,
    stream: std::sync::Arc<crate::CudaStream>,
    device: usize,
    min_capacity: usize,
    armed: std::cell::Cell<Option<(usize, usize)>>,
}

impl Drop for WhisperDecodeAdvanceInner {
    fn drop(&mut self) {
        // Wait for any in-flight eager advance kernel on this stream before
        // releasing `ctrl`, `pointers`, and the cloned layer metadata handles.
        let _ = self.stream.synchronize();
    }
}

/// Host-visible snapshot of a [`WhisperDecodeAdvance`] control block read after
/// the producing CUDA stream has completed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WhisperDecodeResult {
    pub count: usize,
    pub stop: bool,
    pub tokens: Vec<i32>,
}

/// Lifetime-safe handle owning the control block, layer-pointer table, and
/// retained [`crate::KvCacheDecodeMeta`] handles for Whisper device-side decode
/// advance kernels.
///
/// The control block is initialized stopped (`stop = 1`) and must be armed with
/// [`Self::prepare`] (or [`Self::wait_and_prepare`]) before any eager launch.
/// During CUDA Graph capture the inner state and bound operand buffers are
/// retained by the captured graph so dropping caller handles cannot invalidate
/// device metadata mid-execution.
///
/// # GPU Completion Boundary
///
/// The control block is shared host-mapped memory updated asynchronously by the
/// producing CUDA stream. Calling [`Self::count`], [`Self::stop`], or
/// [`Self::tokens`] reads it directly without waiting, and [`Self::prepare`]
/// overwrites it directly without waiting. Direct callers must wait for prior
/// eager launches or captured graph replays on the producing stream to finish
/// (via [`Self::synchronize`] or `ctx.stream().synchronize()`) before reading
/// results or re-preparing the control block, or use the synchronizing helpers
/// [`Self::wait_and_read`] and [`Self::wait_and_prepare`].
pub struct WhisperDecodeAdvance {
    inner: std::rc::Rc<WhisperDecodeAdvanceInner>,
}

impl WhisperDecodeAdvance {
    pub fn new(ctx: &Context, layers: &[crate::KvCacheDecodeMeta]) -> Result<Self> {
        if crate::workspace::is_capturing() {
            return Err(Error::Other(
                "whisper decode advance cannot be constructed during CUDA Graph capture".into(),
            ));
        }
        if layers.is_empty() || layers.len() > i32::MAX as usize {
            return Err(Error::Other(format!(
                "whisper decode advance needs 1..={} layers, got {}",
                i32::MAX,
                layers.len()
            )));
        }
        let device = ctx.device_id();
        let mut min_capacity = usize::MAX;
        let mut words = Vec::with_capacity(layers.len() * 2);
        for (idx, meta) in layers.iter().enumerate() {
            if meta.device() != device {
                return Err(Error::Other(format!(
                    "whisper layer metadata {idx} is on CUDA {}, expected {device}",
                    meta.device()
                )));
            }
            let cap = meta.capacity();
            if cap == 0 {
                return Err(Error::Other(format!(
                    "whisper layer metadata {idx} has zero capacity"
                )));
            }
            let ptr = meta.device_address();
            if ptr.is_null() || (ptr as usize) % std::mem::align_of::<i32>() != 0 {
                return Err(Error::Other(format!(
                    "whisper layer metadata {idx} address is null or unaligned"
                )));
            }
            min_capacity = min_capacity.min(cap);
            let value = ptr as usize as u64;
            words.push(value as u32);
            words.push((value >> 32) as u32);
        }
        let ctrl = crate::HostMappedBuffer::alloc(ADVANCE_CTRL_BYTES, device)
            .map_err(Error::Cuda)?;
        let pointers_bytes = layers
            .len()
            .checked_mul(std::mem::size_of::<u64>())
            .ok_or_else(geometry_overflow)?;
        let pointers = crate::HostMappedBuffer::alloc(pointers_bytes, device)
            .map_err(Error::Cuda)?;
        check_advance_ctrl(ctx, &ctrl)?;
        check_mapped_buffer(ctx, &pointers, pointers_bytes, 8, "layer table")?;
        // Default to stopped so an unprepared control block is inert.
        ctrl.write_u32s_at(0, &[0, 0, 0, 1]).map_err(Error::Cuda)?;
        pointers.write_u32s_at(0, &words).map_err(Error::Cuda)?;
        Ok(Self {
            inner: std::rc::Rc::new(WhisperDecodeAdvanceInner {
                ctrl,
                pointers,
                layers: layers.to_vec(),
                stream: ctx.shared_stream(),
                device,
                min_capacity,
                armed: std::cell::Cell::new(None),
            }),
        })
    }

    pub fn layers(&self) -> usize {
        self.inner.layers.len()
    }

    fn validate_prepare_bounds(&self, start_position: usize, limit: usize) -> Result<(u32, u32)> {
        if crate::workspace::is_capturing() {
            return Err(Error::Other(
                "whisper decode advance cannot be prepared during CUDA Graph capture".into(),
            ));
        }
        if limit == 0 || limit > ADVANCE_MAX_TOKENS {
            return Err(Error::Other(format!(
                "whisper decode advance limit must be in 1..={ADVANCE_MAX_TOKENS}, got {limit}"
            )));
        }
        let end = start_position
            .checked_add(limit)
            .ok_or_else(geometry_overflow)?;
        if end > self.inner.min_capacity {
            return Err(Error::Other(format!(
                "whisper decode advance range [{start_position}, {end}) exceeds layer metadata capacity {}",
                self.inner.min_capacity
            )));
        }
        if end.checked_add(2).is_none_or(|v| v > i32::MAX as usize) {
            return Err(Error::Other(
                "whisper decode advance position exceeds i32 range".into(),
            ));
        }
        let start = u32::try_from(start_position)
            .map_err(|_| Error::Other("decode advance start exceeds u32".into()))?;
        let limit_u32 = u32::try_from(limit)
            .map_err(|_| Error::Other("decode advance limit exceeds u32".into()))?;
        Ok((start, limit_u32))
    }

    /// Wait for the producing CUDA stream to finish all prior work touching
    /// this advance object's shared control block.
    ///
    /// Once this returns `Ok(())`, [`Self::count`], [`Self::stop`],
    /// [`Self::tokens`], and [`Self::prepare`] are safe to call until the next
    /// launch or replay referencing this object. Fails if called during CUDA
    /// Graph capture.
    pub fn synchronize(&self) -> Result<()> {
        if crate::workspace::is_capturing() {
            return Err(Error::Other(
                "whisper decode advance cannot be synchronized during CUDA Graph capture".into(),
            ));
        }
        self.inner.stream.synchronize().map_err(Error::Cuda)
    }

    /// Arm the control block for a run that may advance up to `limit` steps
    /// starting at `start_position`.
    ///
    /// # GPU Completion Precondition
    ///
    /// This method overwrites the shared host-mapped control block directly
    /// without synchronizing. Before calling it, ensure no prior eager launch
    /// or captured graph replay referencing this advance object is still in
    /// flight on the producing stream (call [`Self::synchronize`],
    /// [`Self::wait_and_read`], or `ctx.stream().synchronize()`), or use
    /// [`Self::wait_and_prepare`] instead.
    pub fn prepare(&self, start_position: usize, limit: usize) -> Result<()> {
        let (start, limit_u32) = self.validate_prepare_bounds(start_position, limit)?;
        self.inner
            .ctrl
            .write_u32s_at(0, &[start, limit_u32, 0, 0])
            .map_err(Error::Cuda)?;
        self.inner.armed.set(Some((start_position, limit)));
        Ok(())
    }

    /// Synchronize the producing stream and then arm the shared control block
    /// for a run of up to `limit` steps starting at `start_position`.
    ///
    /// Validates bounds before synchronizing so invalid arguments fail fast
    /// without waiting on the GPU.
    pub fn wait_and_prepare(&self, start_position: usize, limit: usize) -> Result<()> {
        let (start, limit_u32) = self.validate_prepare_bounds(start_position, limit)?;
        self.synchronize()?;
        self.inner
            .ctrl
            .write_u32s_at(0, &[start, limit_u32, 0, 0])
            .map_err(Error::Cuda)?;
        self.inner.armed.set(Some((start_position, limit)));
        Ok(())
    }

    /// Read the recorded step count directly from the shared control block.
    ///
    /// # GPU Completion Precondition
    ///
    /// Does not synchronize. The caller must wait for the producing stream to
    /// finish (via [`Self::synchronize`] or `ctx.stream().synchronize()`)
    /// before reading, or call [`Self::wait_and_read`] for a guaranteed-ready
    /// snapshot.
    pub fn count(&self) -> Result<usize> {
        if crate::workspace::is_capturing() {
            return Err(Error::Other(
                "whisper decode advance cannot be read during CUDA Graph capture".into(),
            ));
        }
        Ok(self.inner.ctrl.read_u32(2).map_err(Error::Cuda)? as usize)
    }

    /// Read the stop flag directly from the shared control block.
    ///
    /// # GPU Completion Precondition
    ///
    /// Does not synchronize. The caller must wait for the producing stream to
    /// finish (via [`Self::synchronize`] or `ctx.stream().synchronize()`)
    /// before reading, or call [`Self::wait_and_read`] for a guaranteed-ready
    /// snapshot.
    pub fn stop(&self) -> Result<bool> {
        if crate::workspace::is_capturing() {
            return Err(Error::Other(
                "whisper decode advance cannot be read during CUDA Graph capture".into(),
            ));
        }
        Ok(self.inner.ctrl.read_u32(3).map_err(Error::Cuda)? != 0)
    }

    /// Read the first `count` generated tokens directly from the shared
    /// control block.
    ///
    /// # GPU Completion Precondition
    ///
    /// Does not synchronize. The caller must wait for the producing stream to
    /// finish (via [`Self::synchronize`] or `ctx.stream().synchronize()`)
    /// before reading, or call [`Self::wait_and_read`] for a guaranteed-ready
    /// snapshot.
    pub fn tokens(&self, count: usize) -> Result<Vec<i32>> {
        if crate::workspace::is_capturing() {
            return Err(Error::Other(
                "whisper decode advance cannot be read during CUDA Graph capture".into(),
            ));
        }
        if count > ADVANCE_MAX_TOKENS {
            return Err(Error::Other(format!(
                "decode advance produced {count} tokens, more than {ADVANCE_MAX_TOKENS}"
            )));
        }
        let mut run = Vec::with_capacity(count);
        for index in 0..count {
            let word = self
                .inner
                .ctrl
                .read_u32(ADVANCE_CTRL_WORDS + index)
                .map_err(Error::Cuda)?;
            run.push(word as i32);
        }
        Ok(run)
    }

    /// Wait for the producing CUDA stream to complete and return a consistent
    /// snapshot of `(count, stop, tokens)`.
    ///
    /// Once this returns `Ok(_)`, all prior GPU work on the producing stream
    /// has finished writing the control block, so the returned values are ready
    /// and the caller may immediately re-arm via [`Self::prepare`].
    pub fn wait_and_read(&self) -> Result<WhisperDecodeResult> {
        self.synchronize()?;
        let count = self.count()?;
        let stop = self.stop()?;
        let tokens = self.tokens(count)?;
        Ok(WhisperDecodeResult {
            count,
            stop,
            tokens,
        })
    }

    fn validate_launch(
        &self,
        ctx: &Context,
        while_handle: Option<crate::WhileHandle>,
    ) -> Result<u64> {
        if ctx.device_id() != self.inner.device {
            return Err(Error::Other(format!(
                "whisper decode advance is on CUDA {}, context targets {}",
                self.inner.device,
                ctx.device_id()
            )));
        }
        if ctx.stream().handle() != self.inner.stream.handle() {
            return Err(Error::Other(
                "whisper decode advance must launch on the stream it was created with".into(),
            ));
        }
        let handle = match while_handle {
            Some(handle) => crate::graph::validate_while_handle(ctx, handle)?,
            None => 0,
        };
        if !crate::workspace::is_capturing() && self.inner.armed.get().is_none() {
            return Err(Error::Other(
                "whisper decode advance must be prepared before eager launch".into(),
            ));
        }
        Ok(handle)
    }

    /// Launch the device decode-advance step using this object's retained
    /// control block and layer-metadata table.
    ///
    /// Asynchronous: the caller must wait for the producing stream to finish
    /// (via [`Self::synchronize`] or [`Self::wait_and_read`]) before reading
    /// results or calling [`Self::prepare`] again.
    pub fn advance(
        &self,
        ctx: &Context,
        while_handle: Option<crate::WhileHandle>,
        pos_ids: &Tensor,
        index: &Tensor,
        eos: i32,
    ) -> Result<()> {
        let handle = self.validate_launch(ctx, while_handle)?;
        let (pos_buf, pos_ptr) = check_i32_scalar_buf(ctx, pos_ids, "decode advance pos_ids")?;
        let (index_buf, index_ptr) = check_i32_scalar_buf(ctx, index, "decode advance index")?;
        if pos_ptr == index_ptr {
            return Err(Error::Other(
                "whisper decode advance pos_ids and index must not alias".into(),
            ));
        }
        crate::workspace::retain_resource(&self.inner);
        crate::workspace::retain_buffer(&pos_buf);
        crate::workspace::retain_buffer(&index_buf);
        whisper_decode_advance_raw(
            ctx,
            handle,
            pos_ptr,
            &self.inner.pointers,
            self.inner.layers.len(),
            index_ptr,
            &self.inner.ctrl,
            eos,
        )
    }

    /// Launch the fused bias-add + argmax + decode-advance kernel using this
    /// object's retained control block and layer-metadata table.
    ///
    /// Asynchronous: the caller must wait for the producing stream to finish
    /// (via [`Self::synchronize`] or [`Self::wait_and_read`]) before reading
    /// results or calling [`Self::prepare`] again.
    #[allow(clippy::too_many_arguments)]
    pub fn argmax_advance(
        &self,
        ctx: &Context,
        while_handle: Option<crate::WhileHandle>,
        logits: &Tensor,
        bias: &Tensor,
        index: &Tensor,
        pos_ids: &Tensor,
        eos: i32,
    ) -> Result<()> {
        let handle = self.validate_launch(ctx, while_handle)?;
        let count = elements(logits)?;
        if count == 0 || count > i32::MAX as usize {
            return Err(Error::Other(format!(
                "whisper argmax advance logits count must be in 1..={}, got {count}",
                i32::MAX
            )));
        }
        if logits.dtype() != apxinf_core::DType::F16
            || bias.dtype() != apxinf_core::DType::F16
            || bias.shape().dims() != logits.shape().dims()
        {
            return Err(Error::Other(format!(
                "whisper argmax advance needs matching F16 logits and bias, got {:?} {:?} / {:?} {:?}",
                logits.dtype(),
                logits.shape().dims(),
                bias.dtype(),
                bias.shape().dims()
            )));
        }
        let (index_buf, index_ptr) = check_i32_scalar_buf(ctx, index, "argmax advance index")?;
        let (pos_buf, pos_ptr) = check_i32_scalar_buf(ctx, pos_ids, "argmax advance pos_ids")?;
        if pos_ptr == index_ptr {
            return Err(Error::Other(
                "whisper argmax advance pos_ids and index must not alias".into(),
            ));
        }
        let (logits_buf, logits_ptr) = check_f16_buf(ctx, logits, count, "logits")?;
        let (bias_buf, bias_ptr) = check_f16_buf(ctx, bias, count, "bias")?;
        crate::workspace::retain_resource(&self.inner);
        crate::workspace::retain_buffer(&logits_buf);
        crate::workspace::retain_buffer(&bias_buf);
        crate::workspace::retain_buffer(&index_buf);
        crate::workspace::retain_buffer(&pos_buf);
        whisper_argmax_advance_raw(
            ctx,
            handle,
            logits_ptr,
            bias_ptr,
            count,
            index_ptr,
            pos_ptr,
            &self.inner.pointers,
            self.inner.layers.len(),
            &self.inner.ctrl,
            eos,
        )
    }
}

#[allow(clippy::too_many_arguments)]
fn whisper_decode_advance_raw(
    ctx: &Context,
    handle: u64,
    pos_ptr: *mut std::ffi::c_void,
    ordered: &crate::HostMappedBuffer,
    layers: usize,
    index_ptr: *mut std::ffi::c_void,
    ctrl: &crate::HostMappedBuffer,
    eos: i32,
) -> Result<()> {
    let bindings = abi::DecodeAdvanceBindings {
        pos_ids: pos_ptr,
        ordered: ordered.address().ptr().cast_const(),
        layers: abi_size(layers)?,
        index: index_ptr.cast_const(),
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
    Ok(crate::WhileGraph::from_parts(
        ctx.device_id(),
        parent,
        body,
        handle,
    ))
}

/// Node audit of a captured graph: `(nodes, memcpy nodes)`.
pub(crate) fn whisper_graph_audit(graph: *mut std::ffi::c_void) -> Result<(i64, i64)> {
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
    if vocab == 0 || hidden == 0 || hidden % 4 != 0 {
        return Err(Error::Other(
            "whisper embed add table must have hidden > 0 divisible by 4".into(),
        ));
    }
    let pos_dims = positions.shape().dims().to_vec();
    if pos_dims.len() != 2 || pos_dims[0] == 0 || pos_dims[1] != hidden || positions.dtype() != apxinf_core::DType::F16
    {
        return Err(Error::Other(format!(
            "whisper embed add positions must be [rows, {}] F16, got {:?} {:?}",
            hidden,
            positions.dtype(),
            pos_dims
        )));
    }
    if table.device() != Device::Cuda(ctx.device_id())
        || positions.device() != Device::Cuda(ctx.device_id())
    {
        return Err(Error::Other(
            "whisper embed add table and positions must be on the context device".into(),
        ));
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
    let table_elems = vocab.checked_mul(hidden).ok_or_else(geometry_overflow)?;
    let pos_elems = pos_dims[0].checked_mul(hidden).ok_or_else(geometry_overflow)?;
    let bindings = abi::EmbedAddBindings {
        table: tensor_ptr_checked(table, ctx, table_elems, "table")?,
        ids: tensor_ptr_checked(ids, ctx, 1, "ids")?,
        positions: tensor_ptr_checked(positions, ctx, pos_elems, "positions")?,
        pos_ids: tensor_ptr_checked(pos_ids, ctx, 1, "pos_ids")?,
        out: tensor_ptr_checked(out, ctx, hidden, "out")?,
        stream: ctx.stream().handle(),
    };
    unsafe {
        status::check(abi::apxinf_whisper_embed_add_launch(
            ctx.runtime(),
            1,
            abi_size(hidden)?,
            abi_size(vocab)?,
            abi_size(pos_dims[0])?,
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
    if vocab == 0 || hidden == 0 {
        return Err(Error::Other(
            "whisper embed layer norm table must be non-empty".into(),
        ));
    }
    let pos_dims = positions.shape().dims().to_vec();
    if pos_dims.len() != 2 || pos_dims[0] == 0 || pos_dims[1] != hidden || positions.dtype() != apxinf_core::DType::F16
    {
        return Err(Error::Other(format!(
            "whisper embed layer norm positions must be [rows, {}] F16, got {:?} {:?}",
            hidden,
            positions.dtype(),
            pos_dims
        )));
    }
    if table.device() != Device::Cuda(ctx.device_id())
        || positions.device() != Device::Cuda(ctx.device_id())
    {
        return Err(Error::Other(
            "whisper embed layer norm table and positions must be on the context device"
                .into(),
        ));
    }
    if !eps.is_finite() || eps < 0.0 {
        return Err(Error::Other(
            "whisper embed layer norm eps must be finite and non-negative".into(),
        ));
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
        if tensor.dtype() != apxinf_core::DType::F16
            || tensor.shape().numel() != hidden
            || tensor.device() != Device::Cuda(ctx.device_id())
        {
            return Err(Error::Other(format!(
                "whisper embed layer norm {label} must be {hidden} F16 values on device, got {:?} {:?}",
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
    let table_elems = vocab.checked_mul(hidden).ok_or_else(geometry_overflow)?;
    let pos_elems = pos_dims[0].checked_mul(hidden).ok_or_else(geometry_overflow)?;
    let bindings = abi::EmbedAddLayerNormBindings {
        table: tensor_ptr_checked(table, ctx, table_elems, "table")?,
        ids: tensor_ptr_checked(ids, ctx, 1, "ids")?,
        positions: tensor_ptr_checked(positions, ctx, pos_elems, "positions")?,
        pos_ids: tensor_ptr_checked(pos_ids, ctx, 1, "pos_ids")?,
        weight: tensor_ptr_checked(weight, ctx, hidden, "weight")?,
        bias: tensor_ptr_checked(bias, ctx, hidden, "bias")?,
        hidden: tensor_ptr_checked(hidden_out, ctx, hidden, "hidden")?,
        normalized: tensor_ptr_checked(normalized, ctx, hidden, "normalized")?,
        stream: ctx.stream().handle(),
    };
    unsafe {
        status::check(abi::apxinf_whisper_embed_add_layer_norm_launch(
            ctx.runtime(),
            1,
            abi_size(hidden)?,
            abi_size(vocab)?,
            abi_size(pos_dims[0])?,
            eps,
            &bindings,
        ))?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn whisper_argmax_advance_raw(
    ctx: &Context,
    handle: u64,
    logits_ptr: *mut std::ffi::c_void,
    bias_ptr: *mut std::ffi::c_void,
    count: usize,
    index_ptr: *mut std::ffi::c_void,
    pos_ptr: *mut std::ffi::c_void,
    ordered: &crate::HostMappedBuffer,
    layers: usize,
    ctrl: &crate::HostMappedBuffer,
    eos: i32,
) -> Result<()> {
    let bindings = abi::ArgmaxAdvanceBindings {
        logits: logits_ptr,
        bias: bias_ptr,
        index: index_ptr,
        pos_ids: pos_ptr,
        ordered: ordered.address().ptr().cast_const(),
        layers: abi_size(layers)?,
        ctrl: ctrl.address().ptr(),
        stream: ctx.stream().handle(),
    };
    unsafe {
        status::check(abi::apxinf_whisper_argmax_advance_launch(
            ctx.runtime(),
            handle,
            eos,
            abi_size(count)?,
            &bindings,
        ))?;
    }
    Ok(())
}

/// Compiled kernel geometry from the linked native library.
pub fn whisper_geometry() -> abi::WhisperGeometry {
    unsafe { abi::apxinf_whisper_geometry() }
}

#[cfg(test)]
mod tests {
    use super::*;
    use apxinf_core::{DType, Shape};

    fn i32_scalar_on(ctx: &Context, value: i32) -> Tensor {
        let host = Tensor::from_i32(vec![1], &[value]).unwrap();
        transfers::to_cuda_on(ctx, &host).unwrap()
    }

    fn read_i32_scalar(ctx: &Context, tensor: &Tensor) -> i32 {
        let buf = crate::CudaBuffer::from_tensor(tensor).unwrap();
        let mut bytes = [0u8; 4];
        buf.copy_to_host_on(&mut bytes, ctx.stream()).unwrap();
        i32::from_le_bytes(bytes)
    }

    fn f16_vec_on(ctx: &Context, vals: &[f32]) -> Tensor {
        let f16s: Vec<half::f16> = vals.iter().map(|v| half::f16::from_f32(*v)).collect();
        let host = Tensor::from_f16(vec![1, vals.len()], &f16s).unwrap();
        transfers::to_cuda_on(ctx, &host).unwrap()
    }

    #[test]
    fn decode_advance_validates_inputs_and_prepare_bounds() {
        let _guard = crate::CUDA_TEST_LOCK.lock().unwrap();
        let ctx = Context::new(0).unwrap();
        let other_ctx = Context::new(0).unwrap();
        assert!(WhisperDecodeAdvance::new(&ctx, &[]).is_err());

        let meta = crate::KvCacheDecodeMeta::new(ctx.device_id(), 8).unwrap();
        let adv = WhisperDecodeAdvance::new(&ctx, &[meta.clone()]).unwrap();

        assert!(adv.prepare(0, 0).is_err());
        assert!(adv.prepare(0, ADVANCE_MAX_TOKENS + 1).is_err());
        assert!(adv.prepare(5, 4).is_err());
        assert!(adv.tokens(ADVANCE_MAX_TOKENS + 1).is_err());

        let pos_ids = i32_scalar_on(&ctx, 1);
        let index = i32_scalar_on(&ctx, 42);
        let logits = f16_vec_on(&ctx, &[0.1, 0.9, 0.2, 0.3]);
        let bias = f16_vec_on(&ctx, &[0.0, 0.0, 0.0, 0.0]);
        let bad_shape = ctx
            .allocate_output(Shape::new(vec![2]), DType::I32)
            .unwrap();

        // Unarmed eager launches must fail.
        assert!(adv
            .advance(&ctx, None, &pos_ids, &index, 50257)
            .unwrap_err()
            .to_string()
            .contains("prepared before eager launch"));
        assert!(adv
            .argmax_advance(&ctx, None, &logits, &bias, &index, &pos_ids, 50257)
            .unwrap_err()
            .to_string()
            .contains("prepared before eager launch"));

        adv.prepare(2, 4).unwrap();
        // Wrong stream/context.
        assert!(adv
            .advance(&other_ctx, None, &pos_ids, &index, 50257)
            .unwrap_err()
            .to_string()
            .contains("stream"));
        // Wrong shape/dtype.
        assert!(adv.advance(&ctx, None, &bad_shape, &index, 50257).is_err());
        assert!(adv.advance(&ctx, None, &logits, &index, 50257).is_err());
        // Aliased pos_ids and index.
        assert!(adv
            .advance(&ctx, None, &pos_ids, &pos_ids, 50257)
            .unwrap_err()
            .to_string()
            .contains("alias"));
        assert!(adv
            .argmax_advance(&ctx, None, &logits, &bias, &pos_ids, &pos_ids, 50257)
            .unwrap_err()
            .to_string()
            .contains("alias"));
    }

    #[test]
    fn decode_advance_eager_updates_and_drops_safely() {
        let _guard = crate::CUDA_TEST_LOCK.lock().unwrap();
        let ctx = Context::new(0).unwrap();
        let meta0 = crate::KvCacheDecodeMeta::new(ctx.device_id(), 16).unwrap();
        let meta1 = crate::KvCacheDecodeMeta::new(ctx.device_id(), 16).unwrap();
        let adv = WhisperDecodeAdvance::new(&ctx, &[meta0.clone(), meta1.clone()]).unwrap();
        let pos_ids = i32_scalar_on(&ctx, 4);
        let index = i32_scalar_on(&ctx, 123);

        adv.prepare(4, 2).unwrap();
        adv.advance(&ctx, None, &pos_ids, &index, 50257).unwrap();
        ctx.stream().synchronize().unwrap();
        assert_eq!(adv.count().unwrap(), 1);
        assert!(!adv.stop().unwrap());
        assert_eq!(adv.tokens(1).unwrap(), vec![123]);
        assert_eq!(read_i32_scalar(&ctx, &pos_ids), 5);

        let logits = f16_vec_on(&ctx, &[0.1, 0.2, 0.9, 0.3]);
        let bias = f16_vec_on(&ctx, &[0.0, 0.0, 0.0, 0.0]);
        adv.argmax_advance(&ctx, None, &logits, &bias, &index, &pos_ids, 50257)
            .unwrap();
        ctx.stream().synchronize().unwrap();
        assert_eq!(adv.count().unwrap(), 2);
        assert!(adv.stop().unwrap());
        assert_eq!(adv.tokens(2).unwrap(), vec![123, 2]);
        assert_eq!(read_i32_scalar(&ctx, &index), 2);
        assert_eq!(read_i32_scalar(&ctx, &pos_ids), 6);

        // Drop caller metadata handles and advance object right after launch
        // without an explicit sync; Drop must synchronize safely.
        adv.prepare(4, 1).unwrap();
        adv.advance(&ctx, None, &pos_ids, &index, 50257).unwrap();
        drop(meta0);
        drop(meta1);
        drop(adv);
        assert_eq!(
            unsafe { crate::ffi::cudaPeekAtLastError() },
            crate::ffi::CUDA_SUCCESS
        );
    }

    #[test]
    fn decode_advance_graph_retains_metadata_and_rejects_leaked_while_handle() {
        let _guard = crate::CUDA_TEST_LOCK.lock().unwrap();
        let ctx = Context::new(0).unwrap();
        let meta = crate::KvCacheDecodeMeta::new(ctx.device_id(), 16).unwrap();
        let adv = WhisperDecodeAdvance::new(&ctx, &[meta.clone()]).unwrap();
        let pos_ids = i32_scalar_on(&ctx, 4);
        let index = i32_scalar_on(&ctx, 77);

        let mut leaked: Option<crate::WhileHandle> = None;
        let while_graph = whisper_while_graph_create(&ctx).unwrap();
        let captured_while = while_graph
            .capture(&ctx, |handle| {
                leaked = Some(handle);
                adv.advance(&ctx, Some(handle), &pos_ids, &index, 77)
            })
            .unwrap();
        // Original metadata handle dropped before replay; graph must retain it.
        drop(meta);
        let (nodes, memcpys) = captured_while.body_audit().unwrap().unwrap();
        assert!(nodes >= 1 && memcpys == 0, "nodes={nodes} memcpys={memcpys}");

        adv.prepare(4, 3).unwrap();
        captured_while.replay().unwrap();
        ctx.stream().synchronize().unwrap();
        assert_eq!(adv.count().unwrap(), 1);
        assert!(adv.stop().unwrap());
        assert_eq!(adv.tokens(1).unwrap(), vec![77]);

        // Reusing a leaked handle outside the active WHILE capture must fail.
        let leaked = leaked.expect("capture closure provided a handle");
        adv.prepare(4, 2).unwrap();
        let err = adv
            .advance(&ctx, Some(leaked), &pos_ids, &index, 77)
            .unwrap_err()
            .to_string();
        assert!(err.contains("active WHILE capture"), "{err}");

        // Straight-line graph capture also retains the advance object and replays.
        let captured = crate::capture(&ctx, || adv.advance(&ctx, None, &pos_ids, &index, 999))
            .unwrap();
        adv.prepare(4, 2).unwrap();
        captured.replay().unwrap();
        ctx.stream().synchronize().unwrap();
        assert_eq!(adv.count().unwrap(), 1);
        assert!(!adv.stop().unwrap());
    }

    #[test]
    fn decode_advance_wait_and_read_and_wait_and_prepare_sync_and_guard_capture() {
        let _guard = crate::CUDA_TEST_LOCK.lock().unwrap();
        let ctx = Context::new(0).unwrap();
        let meta = crate::KvCacheDecodeMeta::new(ctx.device_id(), 16).unwrap();
        let adv = WhisperDecodeAdvance::new(&ctx, &[meta]).unwrap();
        let pos_ids = i32_scalar_on(&ctx, 4);
        let index = i32_scalar_on(&ctx, 55);
        let logits = f16_vec_on(&ctx, &[0.1, 0.8, 0.2, 0.3]);
        let bias = f16_vec_on(&ctx, &[0.0, 0.0, 0.0, 0.0]);

        // wait_and_read after eager launch without manual stream sync.
        adv.wait_and_prepare(4, 2).unwrap();
        adv.advance(&ctx, None, &pos_ids, &index, 50257).unwrap();
        let first = adv.wait_and_read().unwrap();
        assert_eq!(
            first,
            WhisperDecodeResult {
                count: 1,
                stop: false,
                tokens: vec![55],
            }
        );

        // Second step directly after wait_and_read using wait_and_prepare (no manual sync).
        adv.argmax_advance(&ctx, None, &logits, &bias, &index, &pos_ids, 50257)
            .unwrap();
        let second = adv.wait_and_read().unwrap();
        assert_eq!(
            second,
            WhisperDecodeResult {
                count: 2,
                stop: true,
                tokens: vec![55, 1],
            }
        );

        // Invalid bounds fail fast in wait_and_prepare before touching CUDA.
        assert!(adv.wait_and_prepare(0, 0).is_err());
        assert!(adv.wait_and_prepare(14, 3).is_err());

        // Captured graph replay followed immediately by wait_and_prepare and wait_and_read.
        let while_graph = whisper_while_graph_create(&ctx).unwrap();
        let captured_while = while_graph
            .capture(&ctx, |handle| {
                // Control-block sync/read/prepare helpers must all fail during capture.
                assert!(adv.synchronize().is_err());
                assert!(adv.wait_and_read().is_err());
                assert!(adv.wait_and_prepare(4, 2).is_err());
                assert!(adv.count().is_err());
                assert!(adv.stop().is_err());
                assert!(adv.tokens(0).is_err());
                adv.advance(&ctx, Some(handle), &pos_ids, &index, 1)
            })
            .unwrap();

        adv.wait_and_prepare(4, 3).unwrap();
        captured_while.replay().unwrap();
        // Immediately re-arm after replay without an explicit ctx.stream().synchronize().
        adv.wait_and_prepare(4, 2).unwrap();
        captured_while.replay().unwrap();
        let replayed = adv.wait_and_read().unwrap();
        assert_eq!(
            replayed,
            WhisperDecodeResult {
                count: 1,
                stop: true,
                tokens: vec![1],
            }
        );
    }
}
