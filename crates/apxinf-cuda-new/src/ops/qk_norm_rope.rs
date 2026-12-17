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
        return Err(invalid("qk_norm_rope expects a rank-2 [rows, head_dim] input"));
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
        return Err(invalid("cache append expects a rank-2 [capacity, cols] cache"));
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
fn cache_extent(dims: &[usize], name: &str) -> Result<(usize, usize)> {
    let (capacity, cols) = match dims {
        [capacity, cols] => (*capacity, *cols),
        [1, capacity, heads, dim] => (*capacity, heads * dim),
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
        let src_elems: usize = src.shape().dims().iter().product();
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
    let stream = ctx.stream();
    let launch_status = stream
        .with_current_device(|| unsafe {
            Ok(abi::apxinf_qk_norm_rope_cache_append_row_dual(
                src_k_buffer.ptr(),
                src_v_buffer.ptr(),
                cache_k_buffer.ptr(),
                cache_v_buffer.ptr(),
                position_buffer.ptr(),
                cols as i64,
                capacity as i64,
                stream.handle(),
            ))
        })
        .map_err(Error::Cuda)?;
    status::check(launch_status)
}
