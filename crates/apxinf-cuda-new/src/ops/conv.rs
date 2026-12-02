//! Convolution input/output transforms over token-major activations.
//!
//! Both operators read and write `[height * width, channels]` matrices rather
//! than spatial NCHW tensors, which is the layout the vision towers keep their
//! activations in between attention blocks. `im2col` produces the column matrix
//! a GEMM consumes; `depthwise_conv2d` is the channel-wise convolution itself.

use apxinf_core::{DType, Error, Result, Tensor};

use crate::ffi::abi::{conv as conv_abi, status};
use crate::ops::validation::{matrix_shape, require_buffers};
use crate::{CudaBuffer, CudaContext};

/// Unfold kernel taps of a token-major image into a column matrix.
///
/// Input `[height * width, channels]`, output `[out_h * out_w, channels * kh * kw]`.
/// Row `oy * out_w + ox` holds the taps for output pixel `(oy, ox)` in the order
/// `(c * kh + ky) * kw + kx`; taps outside the zero-padded image read as zero.
/// `out_h` and `out_w` are derived from the arguments rather than supplied, so a
/// caller cannot pass an output tensor that disagrees with the geometry.
pub struct Im2colArgs<'a> {
    pub input: &'a Tensor,
    pub out: &'a mut Tensor,
    pub height: usize,
    pub width: usize,
    pub kernel: [usize; 2],
    pub stride: [usize; 2],
    pub padding: [usize; 2],
}

pub fn im2col(ctx: &CudaContext, args: Im2colArgs<'_>) -> Result<()> {
    let (height, width) = (args.height, args.width);
    let (kernel_h, kernel_w) = (args.kernel[0], args.kernel[1]);
    let (stride_h, stride_w) = (args.stride[0], args.stride[1]);
    let (pad_h, pad_w) = (args.padding[0], args.padding[1]);
    if height == 0 || width == 0 || kernel_h == 0 || kernel_w == 0 {
        return Err(invalid("im2col requires non-zero extents and kernel"));
    }
    if stride_h == 0 || stride_w == 0 {
        return Err(invalid("im2col requires a non-zero stride"));
    }
    let (in_rows, channels) = matrix_shape(args.input, "im2col input")?;
    let padded_h = height
        .checked_add(pad_h.checked_mul(2).ok_or_else(|| invalid("im2col padding overflow"))?)
        .ok_or_else(|| invalid("im2col padding overflow"))?;
    let padded_w = width
        .checked_add(pad_w.checked_mul(2).ok_or_else(|| invalid("im2col padding overflow"))?)
        .ok_or_else(|| invalid("im2col padding overflow"))?;
    if padded_h < kernel_h || padded_w < kernel_w {
        return Err(invalid("im2col kernel does not fit the padded image"));
    }
    let out_h = (padded_h - kernel_h) / stride_h + 1;
    let out_w = (padded_w - kernel_w) / stride_w + 1;
    let (out_rows, out_cols) = matrix_shape(args.out, "im2col output")?;
    let expected_rows = out_h
        .checked_mul(out_w)
        .ok_or_else(|| invalid("im2col output row count overflow"))?;
    let expected_cols = channels
        .checked_mul(kernel_h)
        .and_then(|value| value.checked_mul(kernel_w))
        .ok_or_else(|| invalid("im2col output column count overflow"))?;
    if in_rows != height * width || channels == 0 {
        return Err(Error::Other(format!(
            "im2col input must be [{}, channels] for a {height}x{width} image, got [{in_rows}, {channels}]",
            height * width
        )));
    }
    if out_rows != expected_rows || out_cols != expected_cols {
        return Err(Error::Other(format!(
            "im2col output must be [{expected_rows}, {expected_cols}], got [{out_rows}, {out_cols}]"
        )));
    }
    for (name, tensor) in [("input", &*args.input), ("output", &*args.out)] {
        if tensor.dtype() != DType::BF16 {
            return Err(invalid(format!(
                "im2col {name} must be BF16, got {}",
                tensor.dtype()
            )));
        }
    }
    let input = CudaBuffer::from_tensor(args.input).map_err(Error::Cuda)?;
    let output = CudaBuffer::from_tensor(args.out).map_err(Error::Cuda)?;
    require_buffers(
        ctx,
        "im2col",
        &[
            ("input", &input, in_rows * channels * 2),
            ("output", &output, expected_rows * expected_cols * 2),
        ],
    )?;
    // i64, so the arithmetic below cannot overflow inside the kernel; each
    // extent is still converted rather than cast.
    let to_i64 = |value: usize, what: &str| {
        i64::try_from(value).map_err(|_| invalid(format!("im2col {what} exceeds i64")))
    };
    unsafe {
        status::check(conv_abi::apxinf_conv_im2col(
            input.ptr(),
            output.ptr(),
            to_i64(channels, "channels")?,
            to_i64(height, "height")?,
            to_i64(width, "width")?,
            to_i64(kernel_h, "kernel height")?,
            to_i64(kernel_w, "kernel width")?,
            to_i64(stride_h, "stride height")?,
            to_i64(stride_w, "stride width")?,
            to_i64(pad_h, "padding height")?,
            to_i64(pad_w, "padding width")?,
            to_i64(out_h, "output height")?,
            to_i64(out_w, "output width")?,
            ctx.stream().handle(),
        ))?;
    }
    Ok(())
}

/// Depthwise convolution with unit stride and `(kernel - 1) / 2` padding.
///
/// Input `[height * width, channels]`, weight `[channels, kh * kw]` in tap order
/// `ky * kw + kx`, optional bias `[channels]`, output `[height * width, channels]`.
/// Each output element accumulates its taps in FP32 before storing BF16.
pub struct DepthwiseConv2dArgs<'a> {
    pub input: &'a Tensor,
    pub weight: &'a Tensor,
    pub bias: Option<&'a Tensor>,
    pub out: &'a mut Tensor,
    pub height: usize,
    pub width: usize,
    pub kernel: [usize; 2],
}

pub fn depthwise_conv2d(ctx: &CudaContext, args: DepthwiseConv2dArgs<'_>) -> Result<()> {
    let (height, width) = (args.height, args.width);
    let (kernel_h, kernel_w) = (args.kernel[0], args.kernel[1]);
    if height == 0 || width == 0 || kernel_h == 0 || kernel_w == 0 {
        return Err(invalid(
            "depthwise convolution requires non-zero extents and kernel",
        ));
    }
    let (in_rows, channels) = matrix_shape(args.input, "depthwise convolution input")?;
    let (out_rows, out_channels) = matrix_shape(args.out, "depthwise convolution output")?;
    let expected_rows = height
        .checked_mul(width)
        .ok_or_else(|| invalid("depthwise convolution row count overflow"))?;
    if in_rows != expected_rows || channels == 0 {
        return Err(Error::Other(format!(
            "depthwise convolution input must be [{expected_rows}, channels] for a {height}x{width} image, got [{in_rows}, {channels}]"
        )));
    }
    if out_rows != expected_rows || out_channels != channels {
        return Err(Error::Other(format!(
            "depthwise convolution output must be [{expected_rows}, {channels}], got [{out_rows}, {out_channels}]"
        )));
    }
    let taps = kernel_h
        .checked_mul(kernel_w)
        .ok_or_else(|| invalid("depthwise convolution kernel size overflow"))?;
    let (weight_rows, weight_cols) = matrix_shape(args.weight, "depthwise convolution weight")?;
    if weight_rows != channels || weight_cols != taps {
        return Err(Error::Other(format!(
            "depthwise convolution weight must be [{channels}, {taps}], got [{weight_rows}, {weight_cols}]"
        )));
    }
    if let Some(bias) = args.bias {
        let dims = bias.shape().dims();
        if dims != [channels] {
            return Err(Error::Other(format!(
                "depthwise convolution bias must be [{channels}], got {dims:?}"
            )));
        }
        if bias.dtype() != DType::BF16 {
            return Err(invalid(format!(
                "depthwise convolution bias must be BF16, got {}",
                bias.dtype()
            )));
        }
    }
    for (name, tensor) in [
        ("input", &*args.input),
        ("weight", args.weight),
        ("output", &*args.out),
    ] {
        if tensor.dtype() != DType::BF16 {
            return Err(invalid(format!(
                "depthwise convolution {name} must be BF16, got {}",
                tensor.dtype()
            )));
        }
    }
    let input = CudaBuffer::from_tensor(args.input).map_err(Error::Cuda)?;
    let weight = CudaBuffer::from_tensor(args.weight).map_err(Error::Cuda)?;
    let bias = args
        .bias
        .map(CudaBuffer::from_tensor)
        .transpose()
        .map_err(Error::Cuda)?;
    let output = CudaBuffer::from_tensor(args.out).map_err(Error::Cuda)?;
    require_buffers(
        ctx,
        "depthwise convolution",
        &[
            ("input", &input, expected_rows * channels * 2),
            ("weight", &weight, channels * taps * 2),
            ("output", &output, expected_rows * channels * 2),
        ],
    )?;
    if let Some(bias) = &bias {
        require_buffers(ctx, "depthwise convolution", &[("bias", bias, channels * 2)])?;
    }
    let to_i64 = |value: usize, what: &str| {
        i64::try_from(value).map_err(|_| invalid(format!("depthwise convolution {what} exceeds i64")))
    };
    unsafe {
        status::check(conv_abi::apxinf_conv_depthwise_conv2d(
            input.ptr(),
            weight.ptr(),
            bias.as_ref().map_or(std::ptr::null(), |buffer| buffer.ptr() as *const _),
            output.ptr(),
            to_i64(channels, "channels")?,
            to_i64(height, "height")?,
            to_i64(width, "width")?,
            to_i64(kernel_h, "kernel height")?,
            to_i64(kernel_w, "kernel width")?,
            ctx.stream().handle(),
        ))?;
    }
    Ok(())
}

fn invalid(message: impl Into<String>) -> Error {
    Error::Other(format!("CUDA convolution: {}", message.into()))
}
