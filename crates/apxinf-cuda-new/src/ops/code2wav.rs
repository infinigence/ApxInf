//! Operators the Qwen3-TTS code2wav decoder needs and the general library has
//! no equivalent for: SnakeBeta, clamp, per-channel scale, and causal
//! sliding-window attention.
//!
//! Every kernel reproduces the reference implementation's bf16 rounding
//! sequence one torch operator at a time, because the acceptance criterion
//! compares against the bf16 reference rather than against exact arithmetic.

use apxinf_core::{DType, Result, Tensor};

use crate::ffi::abi::{code2wav as abi, status};
use crate::ops::gemm::contracts::{invalid, tensor_storage};
use crate::CudaContext;

/// Row/column geometry of a rank-2 tensor or a rank-3 tensor with batch 1.
fn rows_channels(tensor: &Tensor, label: &str) -> Result<(usize, usize)> {
    let dims = tensor.shape().dims();
    match dims {
        [rows, channels] => Ok((*rows, *channels)),
        [1, rows, channels] => Ok((*rows, *channels)),
        _ => Err(invalid(format!(
            "{label} must be [rows, channels] or [1, rows, channels], got {dims:?}"
        ))),
    }
}

fn shape_of(tensor: &Tensor) -> Vec<usize> {
    tensor.shape().dims().to_vec()
}

/// `out = x + (1 / exp(beta)) * sin(x * exp(alpha))^2` with bf16 rounding after
/// each factor, matching the reference's elementwise sequence.
///
/// `alpha_exp` and `beta_exp` are `[channels]` and must already hold
/// `exp(alpha)` / `exp(beta)` rounded to bf16.
pub fn snake_beta(
    ctx: &CudaContext,
    input: &Tensor,
    alpha_exp: &Tensor,
    beta_exp: &Tensor,
    output: &Tensor,
) -> Result<()> {
    let (rows, channels) = rows_channels(input, "snake_beta input")?;
    if rows_channels(output, "snake_beta output")? != (rows, channels) {
        return Err(invalid("snake_beta output shape differs from the input"));
    }
    for (label, tensor) in [("alpha", alpha_exp), ("beta", beta_exp)] {
        if tensor.shape().dims() != [channels] {
            return Err(invalid(format!(
                "snake_beta {label} must be [{channels}], got {:?}",
                shape_of(tensor)
            )));
        }
    }
    let input_buffer = tensor_storage(ctx, input, DType::BF16, &[rows, channels])?;
    let alpha_buffer = tensor_storage(ctx, alpha_exp, DType::BF16, &[channels])?;
    let beta_buffer = tensor_storage(ctx, beta_exp, DType::BF16, &[channels])?;
    let output_buffer = tensor_storage(ctx, output, DType::BF16, &[rows, channels])?;
    unsafe {
        status::check(abi::apxinf_code2wav_snake_beta(
            input_buffer.ptr(),
            alpha_buffer.ptr(),
            beta_buffer.ptr(),
            output_buffer.ptr(),
            rows as i64,
            channels as i64,
            ctx.stream().handle(),
        ))
    }
}

/// The same activation with the convolution bias folded in, matching one bias
/// add followed by `snake_beta` bit for bit.
pub fn snake_beta_bias(
    ctx: &CudaContext,
    input: &Tensor,
    bias: &Tensor,
    alpha_exp: &Tensor,
    beta_exp: &Tensor,
    output: &Tensor,
) -> Result<()> {
    let (rows, channels) = rows_channels(input, "snake_beta_bias input")?;
    if rows_channels(output, "snake_beta_bias output")? != (rows, channels) {
        return Err(invalid("snake_beta_bias output shape differs from the input"));
    }
    for (label, tensor) in [("bias", bias), ("alpha", alpha_exp), ("beta", beta_exp)] {
        if tensor.shape().dims() != [channels] {
            return Err(invalid(format!(
                "snake_beta_bias {label} must be [{channels}], got {:?}",
                shape_of(tensor)
            )));
        }
    }
    let input_buffer = tensor_storage(ctx, input, DType::BF16, &[rows, channels])?;
    let bias_buffer = tensor_storage(ctx, bias, DType::BF16, &[channels])?;
    let alpha_buffer = tensor_storage(ctx, alpha_exp, DType::BF16, &[channels])?;
    let beta_buffer = tensor_storage(ctx, beta_exp, DType::BF16, &[channels])?;
    let output_buffer = tensor_storage(ctx, output, DType::BF16, &[rows, channels])?;
    unsafe {
        status::check(abi::apxinf_code2wav_snake_beta_bias(
            input_buffer.ptr(),
            bias_buffer.ptr(),
            alpha_buffer.ptr(),
            beta_buffer.ptr(),
            output_buffer.ptr(),
            rows as i64,
            channels as i64,
            ctx.stream().handle(),
        ))
    }
}

/// `out = round(round(residual + bias[c]) + current)`: the bias add fused into
/// the residual sum, two roundings exactly as the separate operators perform.
pub fn add_bias_residual(
    ctx: &CudaContext,
    residual: &Tensor,
    current: &Tensor,
    bias: &Tensor,
    output: &Tensor,
) -> Result<()> {
    let (rows, cols) = rows_channels(residual, "add_bias_residual residual")?;
    if rows_channels(current, "add_bias_residual current")? != (rows, cols) {
        return Err(invalid("add_bias_residual current shape differs from the residual"));
    }
    if rows_channels(output, "add_bias_residual output")? != (rows, cols) {
        return Err(invalid("add_bias_residual output shape differs from the residual"));
    }
    if bias.shape().dims() != [cols] {
        return Err(invalid(format!(
            "add_bias_residual bias must be [{cols}], got {:?}",
            shape_of(bias)
        )));
    }
    let residual_buffer = tensor_storage(ctx, residual, DType::BF16, &[rows, cols])?;
    let current_buffer = tensor_storage(ctx, current, DType::BF16, &[rows, cols])?;
    let bias_buffer = tensor_storage(ctx, bias, DType::BF16, &[cols])?;
    let output_buffer = tensor_storage(ctx, output, DType::BF16, &[rows, cols])?;
    unsafe {
        status::check(abi::apxinf_code2wav_add_bias_residual(
            residual_buffer.ptr(),
            current_buffer.ptr(),
            bias_buffer.ptr(),
            output_buffer.ptr(),
            rows as i64,
            cols as i64,
            ctx.stream().handle(),
        ))
    }
}

/// Elementwise clamp, one rounding.
pub fn clamp_bf16(
    ctx: &CudaContext,
    input: &Tensor,
    output: &Tensor,
    low: f32,
    high: f32,
) -> Result<()> {
    let dims = shape_of(input);
    if shape_of(output) != dims {
        return Err(invalid("clamp output shape differs from the input"));
    }
    if !(low <= high) {
        return Err(invalid("clamp bounds must satisfy low <= high"));
    }
    let count = input.shape().numel();
    let input_buffer = tensor_storage(ctx, input, DType::BF16, &dims)?;
    let output_buffer = tensor_storage(ctx, output, DType::BF16, &dims)?;
    unsafe {
        status::check(abi::apxinf_code2wav_clamp(
            input_buffer.ptr(),
            output_buffer.ptr(),
            count as i64,
            low,
            high,
            ctx.stream().handle(),
        ))
    }
}

/// `out = x * gamma[c]`, one rounding.
pub fn channel_scale(
    ctx: &CudaContext,
    input: &Tensor,
    gamma: &Tensor,
    output: &Tensor,
) -> Result<()> {
    let (rows, channels) = rows_channels(input, "channel_scale input")?;
    if rows_channels(output, "channel_scale output")? != (rows, channels) {
        return Err(invalid("channel_scale output shape differs from the input"));
    }
    if gamma.shape().dims() != [channels] {
        return Err(invalid(format!(
            "channel_scale gamma must be [{channels}], got {:?}",
            shape_of(gamma)
        )));
    }
    let input_buffer = tensor_storage(ctx, input, DType::BF16, &[rows, channels])?;
    let gamma_buffer = tensor_storage(ctx, gamma, DType::BF16, &[channels])?;
    let output_buffer = tensor_storage(ctx, output, DType::BF16, &[rows, channels])?;
    unsafe {
        status::check(abi::apxinf_code2wav_channel_scale(
            input_buffer.ptr(),
            gamma_buffer.ptr(),
            output_buffer.ptr(),
            rows as i64,
            channels as i64,
            ctx.stream().handle(),
        ))
    }
}

/// Reference RMSNorm: the normalized value is rounded to bf16 before the
/// weight multiplication and the product is rounded again.
pub fn rms_norm_hf(
    ctx: &CudaContext,
    input: &Tensor,
    weight: &Tensor,
    output: &Tensor,
    eps: f32,
) -> Result<()> {
    let (rows, cols) = rows_channels(input, "rms_norm_hf input")?;
    if rows_channels(output, "rms_norm_hf output")? != (rows, cols) {
        return Err(invalid("rms_norm_hf output shape differs from the input"));
    }
    if weight.shape().dims() != [cols] {
        return Err(invalid(format!(
            "rms_norm_hf weight must be [{cols}], got {:?}",
            shape_of(weight)
        )));
    }
    let input_buffer = tensor_storage(ctx, input, DType::BF16, &[rows, cols])?;
    let weight_buffer = tensor_storage(ctx, weight, DType::BF16, &[cols])?;
    let output_buffer = tensor_storage(ctx, output, DType::BF16, &[rows, cols])?;
    unsafe {
        status::check(abi::apxinf_code2wav_rms_norm_hf(
            input_buffer.ptr(),
            weight_buffer.ptr(),
            output_buffer.ptr(),
            rows as i64,
            cols as i64,
            eps,
            ctx.stream().handle(),
        ))
    }
}

/// Causal sliding-window attention over `[tokens, heads, 64]`.
///
/// Query `i` attends to keys `[max(0, i - window + 1), i]`. Scores accumulate
/// in f32 and the result rounds once, matching the reference's scaled dot
/// product attention.
pub fn window_attention(
    ctx: &CudaContext,
    query: &Tensor,
    key: &Tensor,
    value: &Tensor,
    output: &Tensor,
    window: usize,
    scale: f32,
) -> Result<()> {
    let dims = shape_of(query);
    if dims.len() != 3 {
        return Err(invalid(
            "window_attention expects [tokens, heads, head_dim]",
        ));
    }
    let (tokens, heads, head_dim) = (dims[0], dims[1], dims[2]);
    if head_dim != 64 {
        return Err(invalid(format!(
            "window_attention supports head_dim 64 only, got {head_dim}"
        )));
    }
    // A window wider than the sequence degenerates to plain causal attention;
    // the kernel clamps the first key at 0, so only a zero window is invalid.
    if window == 0 {
        return Err(invalid("window_attention window must be positive"));
    }
    for (label, tensor) in [("key", key), ("value", value), ("output", output)] {
        if shape_of(tensor) != dims {
            return Err(invalid(format!(
                "window_attention {label} must match the query shape {dims:?}"
            )));
        }
    }
    let query_buffer = tensor_storage(ctx, query, DType::BF16, &dims)?;
    let key_buffer = tensor_storage(ctx, key, DType::BF16, &dims)?;
    let value_buffer = tensor_storage(ctx, value, DType::BF16, &dims)?;
    let output_buffer = tensor_storage(ctx, output, DType::BF16, &dims)?;
    unsafe {
        status::check(abi::apxinf_code2wav_window_attention(
            query_buffer.ptr(),
            key_buffer.ptr(),
            value_buffer.ptr(),
            output_buffer.ptr(),
            tokens as i64,
            heads as i64,
            head_dim as i64,
            window as i64,
            scale,
            ctx.stream().handle(),
        ))
    }
}
