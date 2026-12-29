//! Per-head query/key normalization and the fused norm+rope decode stage.
//!
//! These two launches cover what the product `norm` and `rope` families
//! cannot express without an extra intermediate round trip: a weighted
//! per-head RMSNorm fused with partial rope, and a KV row append whose row
//! index is read on the device so a captured decode graph survives position
//! advance.
//!
//! Note the norm here is plain-weight RMSNorm (Qwen3 semantics: the weight
//! multiplies directly). The zero-centered `(1 + weight)` form is a different
//! numerics mode of the `norm` family (`with_weight_offset`) and does not
//! apply to q/k norm.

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
    if rows == 0 || heads == 0 || rows % heads != 0 || cols != head_dim {
        return Err(invalid(
            "qk_norm_rope: rows must be tokens*heads and cols must be head_dim",
        ));
    }
    if !theta.is_finite() || theta <= 0.0 || !eps.is_finite() || eps < 0.0 {
        return Err(invalid("qk_norm_rope theta and eps must be finite and valid"));
    }
    let tokens = rows / heads;
    if rotary_dim == 0 || rotary_dim > head_dim || rotary_dim % 2 != 0 {
        return Err(invalid("rotary width must be even and at most head_dim"));
    }
    if output.shape().dims() != dims.as_slice() {
        return Err(invalid("qk_norm_rope output must match input shape"));
    }
    let rows_cols = rows
        .checked_mul(cols)
        .ok_or_else(|| invalid("qk_norm_rope extent overflow"))?;
    let input_buffer = tensor_storage(ctx, input, DType::BF16, rows_cols)?;
    let output_buffer = tensor_storage(ctx, output, DType::BF16, rows_cols)?;
    let weight_buffer = tensor_storage(ctx, weight, DType::BF16, cols)?;
    let position_buffer = tensor_storage(ctx, positions, DType::I32, tokens)?;
    let tokens_i = i64::try_from(tokens).map_err(|_| invalid("qk_norm_rope tokens overflow"))?;
    let heads_i = i64::try_from(heads).map_err(|_| invalid("qk_norm_rope heads overflow"))?;
    let head_dim_i = i64::try_from(head_dim).map_err(|_| invalid("qk_norm_rope head_dim overflow"))?;
    let rotary_dim_i = i64::try_from(rotary_dim).map_err(|_| invalid("qk_norm_rope rotary_dim overflow"))?;
    let stream = ctx.stream();
    let launch_status = stream
        .with_current_device(|| unsafe {
            Ok(abi::apxinf_qk_norm_rope_fused(
                input_buffer.ptr(),
                weight_buffer.ptr(),
                position_buffer.ptr(),
                output_buffer.ptr(),
                tokens_i,
                heads_i,
                head_dim_i,
                rotary_dim_i,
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
    let src_elems: usize = src_dims
        .iter()
        .try_fold(1usize, |count, dim| count.checked_mul(*dim))
        .ok_or_else(|| invalid("cache append source extent overflow"))?;
    if src_dims.is_empty() || src_elems != cols {
        return Err(invalid(format!(
            "cache append source holds {src_elems} elements, cache row is {cols}"
        )));
    }
    let cache_elems = cache_dims[0]
        .checked_mul(cols)
        .ok_or_else(|| invalid("cache append cache extent overflow"))?;
    let src_buffer = tensor_storage(ctx, src, DType::BF16, src_elems)?;
    let cache_buffer = tensor_storage(ctx, cache, DType::BF16, cache_elems)?;
    let position_buffer = tensor_storage(ctx, position, DType::I32, 1)?;
    let cols_i = i64::try_from(cols).map_err(|_| invalid("cache append cols overflow"))?;
    let capacity_i = i64::try_from(cache_dims[0])
        .map_err(|_| invalid("cache append capacity overflow"))?;
    let stream = ctx.stream();
    let launch_status = stream
        .with_current_device(|| unsafe {
            Ok(abi::apxinf_qk_norm_rope_cache_append_row(
                src_buffer.ptr(),
                cache_buffer.ptr(),
                position_buffer.ptr(),
                cols_i,
                capacity_i,
                stream.handle(),
            ))
        })
        .map_err(Error::Cuda)?;
    status::check(launch_status)
}
fn cache_extent(dims: &[usize], name: &str) -> Result<(usize, usize)> {
    let (capacity, cols) = match dims {
        [capacity, cols] => (*capacity, *cols),
        [1, capacity, heads, dim] => {
            let cols = heads
                .checked_mul(*dim)
                .ok_or_else(|| invalid(format!("cache append {name} extent overflow")))?;
            (*capacity, cols)
        }
        _ => {
            return Err(invalid(format!(
                "cache append {name} must be [capacity, cols] or [1, capacity, heads, dim]"
            )))
        }
    };
    if capacity == 0 || cols == 0 {
        return Err(invalid(format!("cache append {name} has an empty extent")));
    }
    Ok((capacity, cols))
}

/// Append one F16 K row and one F16 V row per launch, both at the row index
/// read from `position` (I32 `[1]`).
///
/// Same device-indexed semantics as [`cache_append_row`], for the F16 caches
/// of the decoder self-attention.
pub fn cache_append_row_dual(
    ctx: &CudaContext,
    src_k: &Tensor,
    src_v: &Tensor,
    cache_k: &Tensor,
    cache_v: &Tensor,
    position: &Tensor,
) -> Result<()> {
    let (capacity, cols) = cache_extent(cache_k.shape().dims(), "key cache")?;
    let (value_capacity, value_cols) = cache_extent(cache_v.shape().dims(), "value cache")?;
    if capacity != value_capacity || cols != value_cols {
        return Err(invalid(
            "cache append dual needs equal key and value cache extents",
        ));
    }
    for (src, name) in [(src_k, "key"), (src_v, "value")] {
        let src_elems: usize = src
            .shape()
            .dims()
            .iter()
            .try_fold(1usize, |count, dim| count.checked_mul(*dim))
            .ok_or_else(|| invalid("cache append dual source extent overflow"))?;
        if src.shape().dims().is_empty() || src_elems != cols {
            return Err(invalid(format!(
                "cache append dual {name} source holds {src_elems} elements, cache row is {cols}"
            )));
        }
    }
    let cache_elems = capacity
        .checked_mul(cols)
        .ok_or_else(|| invalid("cache append dual extent overflow"))?;
    let src_k_buffer = tensor_storage(ctx, src_k, DType::F16, cols)?;
    let src_v_buffer = tensor_storage(ctx, src_v, DType::F16, cols)?;
    let cache_k_buffer = tensor_storage(ctx, cache_k, DType::F16, cache_elems)?;
    let cache_v_buffer = tensor_storage(ctx, cache_v, DType::F16, cache_elems)?;
    let position_buffer = tensor_storage(ctx, position, DType::I32, 1)?;
    let cols_i = i64::try_from(cols).map_err(|_| invalid("cache append dual cols overflow"))?;
    let capacity_i = i64::try_from(capacity)
        .map_err(|_| invalid("cache append dual capacity overflow"))?;
    let stream = ctx.stream();
    let launch_status = stream
        .with_current_device(|| unsafe {
            Ok(abi::apxinf_qk_norm_rope_cache_append_row_dual(
                src_k_buffer.ptr(),
                src_v_buffer.ptr(),
                cache_k_buffer.ptr(),
                cache_v_buffer.ptr(),
                position_buffer.ptr(),
                cols_i,
                capacity_i,
                stream.handle(),
            ))
        })
        .map_err(Error::Cuda)?;
    status::check(launch_status)
}
