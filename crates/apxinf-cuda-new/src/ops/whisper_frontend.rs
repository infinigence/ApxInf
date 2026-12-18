//! Log-mel frontend nonlinear stages (framing, power and log-mel transforms).
//!
//! The DFT projections and the mel filterbank run through the shared GEMM
//! operator in F32; these launches cover the reflect-padded framing pass,
//! `power = re^2 + im^2`, and the log-mel transform
//! `clamp 1e-10 -> log10 -> floor(global_max - 8) -> (x + 4) / 4 -> f16`,
//! with the global max reduced on device.

use apxinf_core::{DType, Device, Error, Result, Tensor};

use crate::ffi::abi::status;
use crate::ffi::abi::whisper_frontend as abi;
use crate::{transfers, CudaContext as Context};

fn geometry_overflow() -> Error {
    Error::Other("log-mel frontend geometry exceeds the supported range".into())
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

fn tensor_ptr(
    tensor: &Tensor,
    ctx: &Context,
    count: usize,
    label: &str,
) -> Result<*mut std::ffi::c_void> {
    if tensor.device() != Device::Cuda(ctx.device_id()) {
        return Err(Error::Other(format!(
            "log-mel frontend {label} tensor is not on device {}",
            ctx.device_id()
        )));
    }
    let required = count
        .checked_mul(tensor.dtype().size_in_bytes())
        .ok_or_else(geometry_overflow)?;
    let buffer = crate::CudaBuffer::from_tensor(tensor).map_err(Error::Cuda)?;
    if buffer.len() < required {
        return Err(Error::Other(format!(
            "log-mel frontend {label} storage has {} bytes, needs {required}",
            buffer.len()
        )));
    }
    Ok(buffer.ptr())
}

/// Reflect-pad `waveform` by `pad`, gather `frames` rows of `n_fft` at
/// `hop` stride, and multiply by the `hann` window, all on device.
/// `frames_out` is `[frames, n_fft]` F32.
pub fn frames(
    ctx: &Context,
    waveform: &Tensor,
    hann: &Tensor,
    frames_out: &mut Tensor,
    n_fft: usize,
    hop: usize,
    pad: usize,
) -> Result<()> {
    let n_samples = elements(waveform)?;
    let frames = frames_out.shape().dims().first().copied().unwrap_or(0);
    let expected = frames.checked_mul(n_fft).ok_or_else(geometry_overflow)?;
    let out_count = elements(frames_out)?;
    if out_count != expected {
        return Err(Error::Other(format!(
            "frames output has {out_count} elements, expected {expected}"
        )));
    }
    for (tensor, label) in [(waveform, "waveform"), (hann, "hann"), (frames_out, "frames")] {
        if tensor.dtype() != DType::F32 {
            return Err(Error::Other(format!(
                "frames {label} must be F32, got {:?}",
                tensor.dtype()
            )));
        }
    }
    let hann_count = elements(hann)?;
    if hann_count != n_fft {
        return Err(Error::Other(format!(
            "frames hann has {hann_count} elements, expected n_fft={n_fft}"
        )));
    }
    let bindings = abi::FramesBindings {
        waveform: tensor_ptr(waveform, ctx, n_samples, "waveform")?,
        hann: tensor_ptr(hann, ctx, hann_count, "hann")?,
        frames: tensor_ptr(frames_out, ctx, out_count, "frames")?,
        stream: ctx.stream().handle(),
    };
    unsafe {
        status::check(abi::apxinf_whisper_frames_launch(
            ctx.runtime(),
            abi_size(n_samples)?,
            abi_size(n_fft)?,
            abi_size(hop)?,
            abi_size(pad)?,
            abi_size(frames)?,
            &bindings,
        ))
    }
}

/// `power[i] = re[i]^2 + im[i]^2` over `count` F32 elements.
pub fn power(ctx: &Context, re: &Tensor, im: &Tensor, power: &mut Tensor) -> Result<()> {
    let count = elements(re)?;
    let im_count = elements(im)?;
    let out_count = elements(power)?;
    if im_count != count || out_count != count {
        return Err(Error::Other(format!(
            "power element count mismatch: re={count} im={im_count} out={out_count}"
        )));
    }
    for (tensor, label) in [(re, "re"), (im, "im"), (power, "power")] {
        if tensor.dtype() != DType::F32 {
            return Err(Error::Other(format!(
                "power {label} must be F32, got {:?}",
                tensor.dtype()
            )));
        }
    }
    let bindings = abi::PowerBindings {
        re: tensor_ptr(re, ctx, count, "re")?,
        im: tensor_ptr(im, ctx, count, "im")?,
        power: tensor_ptr(power, ctx, count, "power")?,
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
pub fn log_mel(
    ctx: &Context,
    spec: &Tensor,
    out_f16: &mut Tensor,
    max_scratch: &mut Tensor,
) -> Result<()> {
    let dims = spec.shape().dims();
    let &[rows, cols] = dims else {
        return Err(Error::Other(format!(
            "log-mel expects a rank-2 spec, got {dims:?}"
        )));
    };
    let count = rows.checked_mul(cols).ok_or_else(geometry_overflow)?;
    let out_count = elements(out_f16)?;
    if out_count != count {
        return Err(Error::Other(format!(
            "log-mel output has {out_count} elements, expected {count}"
        )));
    }
    if spec.dtype() != DType::F32 || out_f16.dtype() != DType::F16 {
        return Err(Error::Other(format!(
            "log-mel dtypes: spec {:?} (want F32), out {:?} (want F16)",
            spec.dtype(),
            out_f16.dtype()
        )));
    }
    let blocks = count.div_ceil(256).clamp(1, 4096);
    let scratch_count = elements(max_scratch)?;
    if scratch_count < blocks + 1 {
        return Err(Error::Other(format!(
            "log-mel scratch has {scratch_count} elements, needs {}",
            blocks + 1
        )));
    }
    if max_scratch.dtype() != DType::F32 {
        return Err(Error::Other(format!(
            "log-mel scratch must be F32, got {:?}",
            max_scratch.dtype()
        )));
    }
    let bindings = abi::LogMelBindings {
        spec: tensor_ptr(spec, ctx, count, "spec")?,
        out_f16: tensor_ptr(out_f16, ctx, count, "out_f16")?,
        max_scratch: tensor_ptr(max_scratch, ctx, scratch_count, "max_scratch")?,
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
/// stream so later kernels on that stream observe it.
pub fn to_device(ctx: &Context, shape: &[usize], values: &[f32]) -> Result<Tensor> {
    let host = Tensor::from_f32(shape.to_vec(), values)?;
    transfers::to_cuda_on(ctx, &host)
}
