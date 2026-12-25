//! Per-head query/key normalization and the fused norm+rope decode stage.
//!
//! These two launches cover what the product `norm` and `rope` families
//! cannot express without an extra intermediate round trip: a weighted
//! per-head RMSNorm fused with partial rope, and a KV row append whose row
//! index is read on the device so a captured decode graph survives position
//! advance.
//!
//! Qwen3 uses plain-weight RMSNorm. The Qwen3.8 offset and fused
//! prefill entry points apply the zero-centered (1 + weight) variant.

use apxinf_core::{DType, Error, Result, Tensor};

use crate::ffi::abi::{qk_norm_rope as abi, status};
use crate::ops::rope::contracts::{invalid, tensor_storage};
use crate::CudaContext;

/// Fused per-head RMSNorm (weighted, bf16-rounded) + partial rope, one launch.
///
/// Bit-identical to `norm` (`NormKind::Rms`) followed by `rope::partial_rope`
/// on the same buffers: same 256-thread reduction tree, same plain-weight
/// multiplier, and the rope stage re-reads the norm output through memory
/// after the bf16 round trip.
///
/// `input` is `[tokens * heads, head_dim]` (the `q`/`k` projection output
/// reshaped); `output` must match and is written in place (rope mutates it, as
/// `partial_rope` does). `positions` is `[tokens]` I32.
pub fn qk_norm_rope(
    ctx: &CudaContext,
    input: &Tensor,
    weight: &Tensor,
    output: &mut Tensor,
    positions: &Tensor,
    heads: usize,
    head_dim: usize,
    rotary_dim: usize,
    theta: f32,
    eps: f32,
) -> Result<()> {
    let dims = input.shape().dims().to_vec();
    if dims.len() != 2 {
        return Err(invalid(
            "qk_norm_rope expects a rank-2 [rows, head_dim] input",
        ));
    }
    let (rows, cols) = (dims[0], dims[1]);
    if heads == 0 || rows % heads != 0 || cols != head_dim {
        return Err(invalid(
            "qk_norm_rope: rows must be tokens*heads and cols must be head_dim",
        ));
    }
    let tokens = rows / heads;
    if rotary_dim == 0 || rotary_dim > head_dim || rotary_dim % 2 != 0 {
        return Err(invalid("rotary width must be even and at most head_dim"));
    }
    if output.shape().dims() != dims.as_slice() {
        return Err(invalid("qk_norm_rope output must match input shape"));
    }
    let input_buffer = tensor_storage(ctx, input, DType::BF16, rows * cols)?;
    let output_buffer = tensor_storage(ctx, output, DType::BF16, rows * cols)?;
    let weight_buffer = tensor_storage(ctx, weight, DType::BF16, cols)?;
    let position_buffer = tensor_storage(ctx, positions, DType::I32, tokens)?;
    let stream = ctx.stream();
    let launch_status = stream
        .with_current_device(|| unsafe {
            Ok(abi::apxinf_qk_norm_rope_fused(
                input_buffer.ptr(),
                weight_buffer.ptr(),
                position_buffer.ptr(),
                output_buffer.ptr(),
                tokens as i64,
                heads as i64,
                head_dim as i64,
                rotary_dim as i64,
                theta,
                eps,
                stream.handle(),
            ))
        })
        .map_err(Error::Cuda)?;
    status::check(launch_status)
}

/// Fused per-head RMSNorm (weighted, bf16-rounded) + partial rope for q and k
/// in one launch: the pair form of [`qk_norm_rope`], one grid over both sides.
///
/// Bit-identical per side to [`qk_norm_rope`]: same 256-thread reduction tree,
/// same plain-weight multiplier, and the rope stage re-reads the norm output
/// through memory after the bf16 round trip.
///
/// `q` is `[tokens * q_heads, head_dim]` and `k` is `[tokens * k_heads,
/// head_dim]` (the two projection outputs reshaped); `q_output` / `k_output`
/// must match their own side's shape and are written in place (rope mutates
/// them, as `partial_rope` does). Both sides share `head_dim` and
/// `rotary_dim` but use their own weight. `positions` is `[tokens]` I32.
pub fn qk_norm_rope_pair(
    ctx: &CudaContext,
    q: &Tensor,
    k: &Tensor,
    q_weight: &Tensor,
    k_weight: &Tensor,
    q_output: &mut Tensor,
    k_output: &mut Tensor,
    positions: &Tensor,
    q_heads: usize,
    k_heads: usize,
    head_dim: usize,
    rotary_dim: usize,
    theta: f32,
    eps: f32,
) -> Result<()> {
    let q_dims = q.shape().dims().to_vec();
    if q_dims.len() != 2 {
        return Err(invalid(
            "qk_norm_rope_pair expects a rank-2 [rows, head_dim] q input",
        ));
    }
    let k_dims = k.shape().dims().to_vec();
    if k_dims.len() != 2 {
        return Err(invalid(
            "qk_norm_rope_pair expects a rank-2 [rows, head_dim] k input",
        ));
    }
    let (q_rows, q_cols) = (q_dims[0], q_dims[1]);
    let (k_rows, k_cols) = (k_dims[0], k_dims[1]);
    if q_heads == 0
        || k_heads == 0
        || q_rows % q_heads != 0
        || k_rows % k_heads != 0
        || q_cols != head_dim
        || k_cols != head_dim
    {
        return Err(invalid(
            "qk_norm_rope_pair: rows must be tokens*heads and cols must be head_dim on both sides",
        ));
    }
    let q_tokens = q_rows / q_heads;
    let k_tokens = k_rows / k_heads;
    if q_tokens != k_tokens {
        return Err(invalid(
            "qk_norm_rope_pair: q and k disagree on the token count",
        ));
    }
    let tokens = q_tokens;
    if rotary_dim == 0 || rotary_dim > head_dim || rotary_dim % 2 != 0 {
        return Err(invalid("rotary width must be even and at most head_dim"));
    }
    if q_output.shape().dims() != q_dims.as_slice() || k_output.shape().dims() != k_dims.as_slice()
    {
        return Err(invalid(
            "qk_norm_rope_pair outputs must each match their own input shape",
        ));
    }
    let q_buffer = tensor_storage(ctx, q, DType::BF16, q_rows * q_cols)?;
    let k_buffer = tensor_storage(ctx, k, DType::BF16, k_rows * k_cols)?;
    let q_weight_buffer = tensor_storage(ctx, q_weight, DType::BF16, head_dim)?;
    let k_weight_buffer = tensor_storage(ctx, k_weight, DType::BF16, head_dim)?;
    let q_output_buffer = tensor_storage(ctx, q_output, DType::BF16, q_rows * q_cols)?;
    let k_output_buffer = tensor_storage(ctx, k_output, DType::BF16, k_rows * k_cols)?;
    let position_buffer = tensor_storage(ctx, positions, DType::I32, tokens)?;
    let overlaps = |a: &crate::CudaBuffer, b: &crate::CudaBuffer| {
        let (a_ptr, b_ptr) = (a.ptr() as usize, b.ptr() as usize);
        a_ptr < b_ptr.saturating_add(b.len()) && b_ptr < a_ptr.saturating_add(a.len())
    };
    for input in [
        &q_buffer,
        &k_buffer,
        &q_weight_buffer,
        &k_weight_buffer,
        &position_buffer,
    ] {
        if overlaps(&q_output_buffer, input) || overlaps(&k_output_buffer, input) {
            return Err(invalid("qk_norm_rope_pair output overlaps an input"));
        }
    }
    if overlaps(&q_output_buffer, &k_output_buffer) {
        return Err(invalid("qk_norm_rope_pair outputs overlap"));
    }
    let stream = ctx.stream();
    let launch_status = stream
        .with_current_device(|| unsafe {
            Ok(abi::apxinf_qk_norm_rope_pair(
                q_buffer.ptr(),
                k_buffer.ptr(),
                q_weight_buffer.ptr(),
                k_weight_buffer.ptr(),
                position_buffer.ptr(),
                q_output_buffer.ptr(),
                k_output_buffer.ptr(),
                tokens as i64,
                q_heads as i64,
                k_heads as i64,
                head_dim as i64,
                rotary_dim as i64,
                theta,
                eps,
                stream.handle(),
            ))
        })
        .map_err(Error::Cuda)?;
    status::check(launch_status)
}

/// Append one BF16 row of `src` (any rank totalling `cols` elements) into the
/// row-major `cache` `[capacity, cols]` at the row index read from `position`
/// (I32 `[1]`).
///
/// The row index is read on the device, so the launch is CUDA-Graph-safe for
/// decode loops whose position advances every step: the captured graph stays
/// valid without recapture.
pub fn cache_append_row(
    ctx: &CudaContext,
    src: &Tensor,
    cache: &Tensor,
    position: &Tensor,
) -> Result<()> {
    let cache_dims = cache.shape().dims().to_vec();
    if cache_dims.len() != 2 || cache_dims.contains(&0) {
        return Err(invalid(
            "cache append expects a rank-2 [capacity, cols] cache",
        ));
    }
    let cols = cache_dims[1];
    let src_dims = src.shape().dims().to_vec();
    let src_elems: usize = src_dims.iter().product();
    if src_dims.is_empty() || src_elems != cols {
        return Err(invalid(format!(
            "cache append source holds {src_elems} elements, cache row is {cols}"
        )));
    }
    let src_buffer = tensor_storage(ctx, src, DType::BF16, src_elems)?;
    let cache_buffer = tensor_storage(ctx, cache, DType::BF16, cache_dims[0] * cols)?;
    let position_buffer = tensor_storage(ctx, position, DType::I32, 1)?;
    let stream = ctx.stream();
    let launch_status = stream
        .with_current_device(|| unsafe {
            Ok(abi::apxinf_qk_norm_rope_cache_append_row(
                src_buffer.ptr(),
                cache_buffer.ptr(),
                position_buffer.ptr(),
                cols as i64,
                cache_dims[0] as i64,
                stream.handle(),
            ))
        })
        .map_err(Error::Cuda)?;
    status::check(launch_status)
}

/// Fused decode query stage for zero-centered `(1 + weight)` per-head RMSNorm:
/// split a fused `[tokens, heads, 2 * head_dim]` projection into query and
/// gate, normalize the query half, then apply partial rope to it.
///
/// Bit-identical to `split_query_and_gate`, weight-offset head RMSNorm, and
/// `partial_rope` run in sequence. `head_dim` must be 256.
#[allow(clippy::too_many_arguments)]
pub fn split_q_norm_rope_offset(
    ctx: &CudaContext,
    fused: &Tensor,
    weight: &Tensor,
    query: &mut Tensor,
    gate: &mut Tensor,
    positions: &Tensor,
    heads: usize,
    head_dim: usize,
    rotary_dim: usize,
    theta: f32,
    eps: f32,
) -> Result<()> {
    let dims = fused.shape().dims().to_vec();
    if dims.len() != 3 || dims[1] != heads || dims[2] != 2 * head_dim {
        return Err(invalid(
            "split_q_norm_rope_offset expects [tokens, heads, 2 * head_dim]",
        ));
    }
    let tokens = dims[0];
    if tokens == 0 || heads == 0 || head_dim != 256 {
        return Err(invalid(
            "split_q_norm_rope_offset requires nonempty tokens and head_dim 256",
        ));
    }
    if rotary_dim == 0 || rotary_dim > head_dim || rotary_dim % 2 != 0 {
        return Err(invalid("rotary width must be even and at most head_dim"));
    }
    let out_dims = vec![tokens, heads, head_dim];
    if query.shape().dims() != out_dims.as_slice() || gate.shape().dims() != out_dims.as_slice()
    {
        return Err(invalid(
            "split_q_norm_rope_offset outputs must be [tokens, heads, head_dim]",
        ));
    }
    let fused_buffer = tensor_storage(ctx, fused, DType::BF16, tokens * heads * 2 * head_dim)?;
    let weight_buffer = tensor_storage(ctx, weight, DType::BF16, head_dim)?;
    let query_buffer = tensor_storage(ctx, query, DType::BF16, tokens * heads * head_dim)?;
    let gate_buffer = tensor_storage(ctx, gate, DType::BF16, tokens * heads * head_dim)?;
    let position_buffer = tensor_storage(ctx, positions, DType::I32, tokens)?;
    let stream = ctx.stream();
    let launch_status = stream
        .with_current_device(|| unsafe {
            Ok(abi::apxinf_qk_norm_rope_split_offset(
                fused_buffer.ptr(),
                weight_buffer.ptr(),
                position_buffer.ptr(),
                query_buffer.ptr(),
                gate_buffer.ptr(),
                tokens as i64,
                heads as i64,
                head_dim as i64,
                rotary_dim as i64,
                theta,
                eps,
                stream.handle(),
            ))
        })
        .map_err(Error::Cuda)?;
    status::check(launch_status)
}

/// Prefill query stage: split the query half out of the fused
/// `[tokens, heads, 2 * head_dim]` projection, zero-centered `(1 + weight)`
/// per-head RMSNorm, and partial rope, in one launch.
///
/// The gate half stays in `fused`; the fused gate quantizer reads it there.
/// `positions` holds one I32 token position every `position_stride` ints
/// (pass 1 for a dense `[tokens]` tensor, 3 for `[tokens, sections]`).
/// Bit-identical to `split_query_and_gate` + weight-offset head norm +
/// `partial_rope`; requires `head_dim = 256` and `rotary_dim = 64`.
#[allow(clippy::too_many_arguments)]
pub fn split_norm_rope_query_no_gate(
    ctx: &CudaContext,
    fused: &Tensor,
    query: &Tensor,
    weight: &Tensor,
    positions: &Tensor,
    position_stride: usize,
    heads: usize,
    head_dim: usize,
    rotary_dim: usize,
    theta: f32,
    eps: f32,
) -> Result<()> {
    let dims = fused.shape().dims().to_vec();
    if dims.len() != 3 || dims[1] != heads || dims[2] != 2 * head_dim {
        return Err(invalid(
            "split_norm_rope_query_no_gate expects [tokens, heads, 2 * head_dim]",
        ));
    }
    let tokens = dims[0];
    if tokens == 0 || heads == 0 || head_dim != 256 || position_stride == 0 {
        return Err(invalid(
            "split_norm_rope_query_no_gate requires nonempty tokens and head_dim 256",
        ));
    }
    if rotary_dim != 64 || position_stride > i32::MAX as usize / tokens {
        return Err(invalid("prefill query requires rotary 64 and a valid position stride"));
    }
    let out_dims = vec![tokens, heads, head_dim];
    if query.shape().dims() != out_dims.as_slice() {
        return Err(invalid(
            "split_norm_rope_query_no_gate output must be [tokens, heads, head_dim]",
        ));
    }
    let fused_buffer = tensor_storage(ctx, fused, DType::BF16, tokens * heads * 2 * head_dim)?;
    let weight_buffer = tensor_storage(ctx, weight, DType::BF16, head_dim)?;
    let query_buffer = tensor_storage(ctx, query, DType::BF16, tokens * heads * head_dim)?;
    let position_buffer =
        tensor_storage(ctx, positions, DType::I32, tokens * position_stride)?;
    let stream = ctx.stream();
    let launch_status = stream
        .with_current_device(|| unsafe {
            Ok(abi::apxinf_qk_norm_rope_split_nogate(
                fused_buffer.ptr(),
                weight_buffer.ptr(),
                position_buffer.ptr(),
                query_buffer.ptr(),
                tokens as i64,
                heads as i64,
                head_dim as i64,
                rotary_dim as i64,
                position_stride as i64,
                theta,
                eps,
                stream.handle(),
            ))
        })
        .map_err(Error::Cuda)?;
    status::check(launch_status)
}

/// Prefill key stage: zero-centered `(1 + weight)` per-head RMSNorm plus
/// partial rope in place over `[tokens, heads, head_dim]`. `head_dim` must be
/// 256 and `rotary_dim` 64. `positions` is read every `position_stride` ints.
#[allow(clippy::too_many_arguments)]
pub fn fused_key_norm_rope(
    ctx: &CudaContext,
    data: &Tensor,
    weight: &Tensor,
    positions: &Tensor,
    position_stride: usize,
    tokens: usize,
    heads: usize,
    head_dim: usize,
    rotary_dim: usize,
    theta: f32,
    eps: f32,
) -> Result<()> {
    if tokens == 0 || heads == 0 || head_dim != 256 || rotary_dim != 64 || position_stride == 0 {
        return Err(invalid(
            "fused_key_norm_rope requires nonempty tokens, head_dim 256, rotary 64",
        ));
    }
    if position_stride > i32::MAX as usize / tokens {
        return Err(invalid("prefill key position stride is too large"));
    }
    if data.shape().dims() != [tokens, heads, head_dim] {
        return Err(invalid(
            "fused_key_norm_rope expects [tokens, heads, head_dim]",
        ));
    }
    let data_buffer = tensor_storage(ctx, data, DType::BF16, tokens * heads * head_dim)?;
    let weight_buffer = tensor_storage(ctx, weight, DType::BF16, head_dim)?;
    let position_buffer =
        tensor_storage(ctx, positions, DType::I32, tokens * position_stride)?;
    let stream = ctx.stream();
    let launch_status = stream
        .with_current_device(|| unsafe {
            Ok(abi::apxinf_qk_norm_rope_key_offset_fused(
                data_buffer.ptr(),
                weight_buffer.ptr(),
                position_buffer.ptr(),
                tokens as i64,
                heads as i64,
                head_dim as i64,
                rotary_dim as i64,
                position_stride as i64,
                theta,
                eps,
                stream.handle(),
            ))
        })
        .map_err(Error::Cuda)?;
    status::check(launch_status)
}

/// Fused decode key stage: zero-centered `(1 + weight)` per-head RMSNorm plus
/// partial rope in place over `[rows, head_dim]`, with `head_dim == 256` and
/// the position read from `positions[0]`.
#[allow(clippy::too_many_arguments)]
pub fn k_norm_rope_offset(
    ctx: &CudaContext,
    data: &mut Tensor,
    weight: &Tensor,
    positions: &Tensor,
    rows: usize,
    head_dim: usize,
    rotary_dim: usize,
    theta: f32,
    eps: f32,
) -> Result<()> {
    if rows == 0 || head_dim != 256 {
        return Err(invalid(
            "k_norm_rope_offset requires nonempty rows and head_dim 256",
        ));
    }
    if rotary_dim == 0 || rotary_dim > head_dim || rotary_dim % 2 != 0 {
        return Err(invalid("rotary width must be even and at most head_dim"));
    }
    let data_buffer = tensor_storage(ctx, data, DType::BF16, rows * head_dim)?;
    let weight_buffer = tensor_storage(ctx, weight, DType::BF16, head_dim)?;
    let position_buffer = tensor_storage(ctx, positions, DType::I32, 1)?;
    let stream = ctx.stream();
    let launch_status = stream
        .with_current_device(|| unsafe {
            Ok(abi::apxinf_qk_norm_rope_k_offset(
                data_buffer.ptr(),
                weight_buffer.ptr(),
                position_buffer.ptr(),
                rows as i64,
                head_dim as i64,
                rotary_dim as i64,
                theta,
                eps,
                stream.handle(),
            ))
        })
        .map_err(Error::Cuda)?;
    status::check(launch_status)
}
