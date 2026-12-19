//! Pointwise operations, patch conversion, token lookup and QKV splits.

use std::sync::Arc;

use apxinf_core::{Error, Result, Tensor};

use super::{
    bf16_ptr, disjoint_outputs, int, long, optional_ptr, pointwise_output, require_numel,
    rows_cols, same_shape, span,
};
use crate::ffi::{self, check};
use crate::{Buffer, MacaContext};

/// Fixed storage for one prepared plan's RGB images or token IDs.
pub struct MacaDeviceBytes(Arc<Buffer>);

impl MacaDeviceBytes {
    pub fn new(ctx: &MacaContext, len: usize) -> Result<Self> {
        Ok(Self(ctx.alloc(len)?))
    }

    pub fn upload(&self, bytes: &[u8]) -> Result<()> {
        if bytes.len() != self.len() {
            return Err(Error::DataLengthMismatch {
                expected: self.len(),
                got: bytes.len(),
            });
        }
        self.0.stream.upload(self.0.ptr, bytes)
    }

    pub fn upload_u32(&self, values: &[u32]) -> Result<()> {
        // SAFETY: u32 has no padding. The upload finishes before values is released.
        let bytes = unsafe {
            std::slice::from_raw_parts(values.as_ptr().cast(), std::mem::size_of_val(values))
        };
        self.upload(bytes)
    }

    pub fn len(&self) -> usize {
        self.0.bytes
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EmbeddingScale {
    SqrtWidth,
    None,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(i32)]
pub enum Activation {
    None = 0,
    GeluTanh = 1,
    Silu = 2,
}

/// `out = activation(x + bias)`, the bias per column and optional.
pub fn bias_activation(
    ctx: &MacaContext,
    x: &Tensor,
    bias: Option<&Tensor>,
    activation: Activation,
    out: &Tensor,
) -> Result<()> {
    let (rows, cols) = rows_cols(x)?;
    same_shape(x, out)?;
    let pb = optional_ptr(ctx, bias, cols)?;
    let (px, py) = (bf16_ptr(ctx, x)?, bf16_ptr(ctx, out)?);
    let n = out.numel();
    pointwise_output(span(py, 0, n), &[span(px, 0, n), span(pb, 0, cols)])?;
    check("bias_activation", unsafe {
        ffi::apxinf_maca_native_bias_activation(
            px,
            pb,
            py,
            long(rows)?,
            int(cols)?,
            activation as i32,
            ctx.stream()?,
        )
    })
}

/// GeGLU over a packed `[rows, 2 * inner]` gate/up projection, gate half
/// first: `out[rows, inner] = gelu_tanh(gate) * up`.
pub fn geglu(ctx: &MacaContext, gate_up: &Tensor, out: &Tensor) -> Result<()> {
    let (rows, packed) = rows_cols(gate_up)?;
    let (out_rows, inner) = rows_cols(out)?;
    if packed != 2 * inner || out_rows != rows {
        return Err(Error::ShapeMismatch {
            expected: format!("[{rows}, {}] from [{rows}, {packed}]", packed / 2),
            got: out.shape().to_string(),
        });
    }
    let (pg, py) = (bf16_ptr(ctx, gate_up)?, bf16_ptr(ctx, out)?);
    disjoint_outputs(&[span(py, 0, out.numel())], &[span(pg, 0, gate_up.numel())])?;
    check("geglu", unsafe {
        ffi::apxinf_maca_native_geglu(pg, py, long(rows)?, int(inner)?, ctx.stream()?)
    })
}

/// One explicit-Euler flow step: `out = state + dt * velocity`.
pub fn euler_update(
    ctx: &MacaContext,
    state: &Tensor,
    velocity: &Tensor,
    dt: f32,
    out: &Tensor,
) -> Result<()> {
    same_shape(state, velocity)?;
    same_shape(state, out)?;
    let (ps, pv, py) = (
        bf16_ptr(ctx, state)?,
        bf16_ptr(ctx, velocity)?,
        bf16_ptr(ctx, out)?,
    );
    let n = out.numel();
    pointwise_output(span(py, 0, n), &[span(ps, 0, n), span(pv, 0, n)])?;
    check("euler_update", unsafe {
        ffi::apxinf_maca_native_euler_update(ps, pv, py, long(n)?, dt, ctx.stream()?)
    })
}

/// Token-embedding lookup scaled by `sqrt(width)`: `out[t] = table[ids[t]] *
/// sqrt(width)` for the first `out.rows` ids in `ids` (`u32`, native order).
/// Ids outside the vocabulary produce zero rows.
pub fn embedding(
    ctx: &MacaContext,
    table: &Tensor,
    ids: &MacaDeviceBytes,
    scale: EmbeddingScale,
    out: &Tensor,
) -> Result<()> {
    let dims = table.shape().dims();
    if dims.len() != 2 {
        return Err(Error::Contract(
            "apxinf-maca embedding: table must be [vocab, width]",
        ));
    }
    let (vocab, width) = (dims[0], dims[1]);
    let (tokens, out_width) = rows_cols(out)?;
    if out_width != width {
        return Err(Error::ShapeMismatch {
            expected: format!("[tokens, {width}]"),
            got: out.shape().to_string(),
        });
    }
    ids.0.check_context(ctx)?;
    if ids.len() < tokens * 4 {
        return Err(Error::DataLengthMismatch {
            expected: tokens * 4,
            got: ids.len(),
        });
    }
    let vocab = u32::try_from(vocab)
        .map_err(|_| Error::Contract("apxinf-maca embedding: vocabulary exceeds u32"))?;
    let (pt, py) = (bf16_ptr(ctx, table)?, bf16_ptr(ctx, out)?);
    disjoint_outputs(&[span(py, 0, out.numel())], &[span(pt, 0, table.numel())])?;
    check("embedding", unsafe {
        ffi::apxinf_maca_native_embedding(
            pt,
            ids.0.ptr,
            py,
            int(tokens)?,
            int(width)?,
            vocab,
            i32::from(scale == EmbeddingScale::SqrtWidth),
            ctx.stream()?,
        )
    })
}

/// Vision patch-embedding epilogue: `out = projection + position (+ bias)`,
/// where `position` is `[tokens_per_view, cols]` and repeats across views.
pub fn add_position(
    ctx: &MacaContext,
    projection: &Tensor,
    bias: Option<&Tensor>,
    position: &Tensor,
    tokens_per_view: usize,
    out: &Tensor,
) -> Result<()> {
    let (rows, cols) = rows_cols(projection)?;
    same_shape(projection, out)?;
    if tokens_per_view == 0 || !rows.is_multiple_of(tokens_per_view) {
        return Err(Error::Contract(
            "apxinf-maca add_position: rows are not whole views",
        ));
    }
    require_numel(position, tokens_per_view * cols, || {
        format!("[{tokens_per_view}, {cols}]")
    })?;
    let pb = optional_ptr(ctx, bias, cols)?;
    let (pp, ppos, py) = (
        bf16_ptr(ctx, projection)?,
        bf16_ptr(ctx, position)?,
        bf16_ptr(ctx, out)?,
    );
    let n = out.numel();
    pointwise_output(
        span(py, 0, n),
        &[
            span(pp, 0, n),
            span(pb, 0, cols),
            span(ppos, 0, position.numel()),
        ],
    )?;
    check("add_position", unsafe {
        ffi::apxinf_maca_native_add_position(
            pp,
            pb,
            ppos,
            py,
            long(rows)?,
            int(cols)?,
            int(tokens_per_view)?,
            ctx.stream()?,
        )
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ImageLayout {
    Nhwc,
    Nchw,
}

/// Cut `views` square RGB `u8` images into flattened patches
/// `[views * (image_size / patch_size)², 3 * patch_size²]`, channel-major
/// within a patch, mapping `[0, 255]` to `[-1, 1]`.
pub fn rgb_to_patches(
    ctx: &MacaContext,
    images: &MacaDeviceBytes,
    layout: ImageLayout,
    views: usize,
    image_size: usize,
    patch_size: usize,
    out: &Tensor,
) -> Result<()> {
    if patch_size == 0 || !image_size.is_multiple_of(patch_size) {
        return Err(Error::Contract(
            "apxinf-maca rgb_to_patches: image is not whole patches",
        ));
    }
    images.0.check_context(ctx)?;
    let image_bytes = image_size
        .checked_mul(image_size)
        .and_then(|pixels| pixels.checked_mul(3))
        .and_then(|bytes| bytes.checked_mul(views))
        .filter(|&bytes| bytes != 0 && bytes <= i32::MAX as usize)
        .ok_or(Error::Contract("apxinf-maca: invalid RGB image size"))?;
    if images.len() < image_bytes {
        return Err(Error::DataLengthMismatch {
            expected: image_bytes,
            got: images.len(),
        });
    }
    let per_view = (image_size / patch_size).pow(2);
    let width = 3 * patch_size * patch_size;
    require_numel(out, views * per_view * width, || {
        format!("[{}, {width}]", views * per_view)
    })?;
    let py = bf16_ptr(ctx, out)?;
    check("rgb_to_patches", unsafe {
        ffi::apxinf_maca_native_rgb_to_patches(
            images.0.ptr,
            py,
            int(views)?,
            int(image_size)?,
            int(patch_size)?,
            (layout == ImageLayout::Nhwc) as i32,
            ctx.stream()?,
        )
    })
}

/// Geometry of a packed `[tokens, (q_heads + 2 kv_heads) * head_dim]` QKV
/// projection and the RoPE applied to its Q and K.
#[derive(Clone, Copy, Debug)]
pub struct QkvRope {
    pub q_heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub theta: f32,
    /// Position of the first token.
    pub position_offset: usize,
}

/// Split a packed QKV projection, add the optional bias, apply half-split RoPE
/// (frequency `theta^(-pair / (head_dim / 2))`) to Q and K, and copy V.
///
/// `q` receives `[tokens, q_heads, head_dim]`. `k` and `v` are
/// `[rows, kv_heads, head_dim]` buffers — typically a KV cache — and token `t`
/// lands at row `kv_row_offset + t`.
#[allow(clippy::too_many_arguments)]
pub fn split_qkv_rope(
    ctx: &MacaContext,
    qkv: &Tensor,
    bias: Option<&Tensor>,
    rope: &QkvRope,
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    kv_row_offset: usize,
) -> Result<()> {
    let QkvRope {
        q_heads,
        kv_heads,
        head_dim,
        theta,
        position_offset,
    } = *rope;
    let (tokens, width) = rows_cols(qkv)?;
    if q_heads == 0
        || kv_heads == 0
        || head_dim == 0
        || !theta.is_finite()
        || theta <= 0.0
        || position_offset > i32::MAX as usize - tokens
        || kv_row_offset > i32::MAX as usize - tokens
    {
        return Err(Error::Contract("apxinf-maca: invalid RoPE geometry"));
    }
    let fused = kv_heads
        .checked_mul(2)
        .and_then(|kv| q_heads.checked_add(kv))
        .and_then(|heads| heads.checked_mul(head_dim))
        .ok_or(Error::Contract("apxinf-maca: QKV width overflow"))?;
    if width != fused || head_dim % 2 != 0 {
        return Err(Error::ShapeMismatch {
            expected: format!("[tokens, {fused}] with an even head_dim"),
            got: qkv.shape().to_string(),
        });
    }
    require_numel(q, tokens * q_heads * head_dim, || {
        format!("[{tokens}, {q_heads}, {head_dim}]")
    })?;
    let kv_row = kv_heads * head_dim;
    for cache in [k, v] {
        if !cache.numel().is_multiple_of(kv_row) || cache.numel() / kv_row < kv_row_offset + tokens
        {
            return Err(Error::ShapeMismatch {
                expected: format!("[>= {}, {kv_heads}, {head_dim}]", kv_row_offset + tokens),
                got: cache.shape().to_string(),
            });
        }
    }
    let pb = optional_ptr(ctx, bias, fused)?;
    let pqkv = bf16_ptr(ctx, qkv)?;
    let (pq, pk, pv) = (bf16_ptr(ctx, q)?, bf16_ptr(ctx, k)?, bf16_ptr(ctx, v)?);
    let offset = kv_row_offset * kv_row;
    disjoint_outputs(
        &[
            span(pq, 0, q.numel()),
            span(pk, offset, tokens * kv_row),
            span(pv, offset, tokens * kv_row),
        ],
        &[span(pqkv, 0, qkv.numel()), span(pb, 0, fused)],
    )?;
    check("split_qkv_rope", unsafe {
        ffi::apxinf_maca_native_split_qkv_rope(
            pqkv,
            pb,
            pq,
            pk,
            pv,
            int(tokens)?,
            int(q_heads)?,
            int(kv_heads)?,
            int(head_dim)?,
            theta,
            int(position_offset)?,
            int(kv_row_offset)?,
            ctx.stream()?,
        )
    })
}

/// Split a packed `[tokens, 3 * width]` projection into `q`, `k`, `v` of
/// `[tokens, width]` elements each, adding the optional bias; no rotation.
pub fn split_qkv_bias(
    ctx: &MacaContext,
    qkv: &Tensor,
    bias: Option<&Tensor>,
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
) -> Result<()> {
    let (tokens, fused) = rows_cols(qkv)?;
    if fused % 3 != 0 {
        return Err(Error::Contract(
            "apxinf-maca split_qkv_bias: width is not 3 * projection",
        ));
    }
    let width = fused / 3;
    for t in [q, k, v] {
        require_numel(t, tokens * width, || format!("{tokens} x {width} elements"))?;
    }
    let pb = optional_ptr(ctx, bias, fused)?;
    let pqkv = bf16_ptr(ctx, qkv)?;
    let (pq, pk, pv) = (bf16_ptr(ctx, q)?, bf16_ptr(ctx, k)?, bf16_ptr(ctx, v)?);
    disjoint_outputs(
        &[
            span(pq, 0, q.numel()),
            span(pk, 0, k.numel()),
            span(pv, 0, v.numel()),
        ],
        &[span(pqkv, 0, qkv.numel()), span(pb, 0, fused)],
    )?;
    check("split_qkv_bias", unsafe {
        ffi::apxinf_maca_native_split_qkv_bias(
            pqkv,
            pb,
            pq,
            pk,
            pv,
            int(tokens)?,
            int(width)?,
            ctx.stream()?,
        )
    })
}

/// Copy all rows of `src` into `dst` starting at row `dst_row`; both are
/// `[.., cols]` with the same column count. Concatenation is two of these.
pub fn copy_rows(ctx: &MacaContext, src: &Tensor, dst: &Tensor, dst_row: usize) -> Result<()> {
    let (rows, cols) = rows_cols(src)?;
    let (dst_rows, dst_cols) = rows_cols(dst)?;
    if cols != dst_cols || src.dtype() != dst.dtype() || dst_row.saturating_add(rows) > dst_rows {
        return Err(Error::ShapeMismatch {
            expected: format!(
                "[>= {}, {cols}] {}",
                dst_row.saturating_add(rows),
                src.dtype()
            ),
            got: format!("{} {}", dst.shape(), dst.dtype()),
        });
    }
    let element = src.dtype().size_in_bytes();
    let (ps, pd) = (ctx.ptr(src)?, ctx.ptr(dst)?);
    let pd = pd.wrapping_byte_add(dst_row * cols * element);
    let bytes = rows * cols * element;
    if (pd as usize).abs_diff(ps as usize) < bytes {
        return Err(Error::Contract("apxinf-maca: overlapping row copy"));
    }
    check("mcMemcpy D2D", unsafe {
        ffi::apxinf_maca_memcpy_dtod(pd, ps, bytes as u64, ctx.stream()?)
    })
}
