//! Normalizations, plain and fused with the residual add that precedes them.
//!
//! Semantics are cuda-new's (see `kernels/norm.hip`). In the fused kernels,
//! `hidden` is the residual sum rounded to BF16 and `normalized` is computed
//! from that stored value.

use apxinf_core::{Error, Result, Tensor};

use super::{bf16_ptr, int, long, optional_ptr, require_numel, rows_cols, same_shape};
use crate::ffi::{self, check, DTYPE_BF16};
use crate::runtime::HipContext;

/// `out = x * rsqrt(mean(x²) + eps) * weight`, per row of `[..., cols]`.
pub fn rms_norm(
    ctx: &HipContext,
    x: &Tensor,
    weight: &Tensor,
    eps: f32,
    out: &Tensor,
) -> Result<()> {
    let (rows, cols) = rows_cols(x)?;
    same_shape(x, out)?;
    require_numel(weight, cols, || format!("[{cols}]"))?;
    let (px, pw, py) = (
        bf16_ptr(ctx, x)?,
        bf16_ptr(ctx, weight)?,
        bf16_ptr(ctx, out)?,
    );
    check("rms_norm", unsafe {
        ffi::apxinf_hip_rms_norm(
            DTYPE_BF16,
            px,
            pw,
            py,
            long(rows)?,
            long(cols)?,
            eps,
            ctx.stream(),
        )
    })
}

/// Full-width RMSNorm whose BF16-rounded output is immediately re-normalized
/// per head chunk — the action expert's context-key pair (`context_norm`
/// over the whole width, then the cross-attention key norm per head) in one
/// pass: one read and one write of the row instead of two of each, and one
/// launch instead of two.
///
/// `weight` is the full-width scale, `head_weight` the per-head one; both are
/// all-ones in the model (the checkpoint's norms are affine-free). The kernel
/// reproduces both rounding points and both reduction trees of the
/// [`rms_norm`] pair (see `norm.hip`), so the two agree bit for bit — which
/// is the acceptance contract between them.
pub fn rms_norm_per_head(
    ctx: &HipContext,
    x: &Tensor,
    weight: &Tensor,
    head_weight: &Tensor,
    head_dim: usize,
    eps: f32,
    out: &Tensor,
) -> Result<()> {
    let (rows, cols) = rows_cols(x)?;
    same_shape(x, out)?;
    require_numel(weight, cols, || format!("[{cols}]"))?;
    require_numel(head_weight, head_dim, || format!("[{head_dim}]"))?;
    if head_dim == 0
        || head_dim % 8 != 0
        || head_dim > 256
        || cols % head_dim != 0
        || cols / head_dim > 8
        || cols > 2048
    {
        return Err(Error::Contract(
            "apxinf-hip rms_norm_per_head: geometry outside the fused contract \
             (head_dim a multiple of 8 and at most 256, cols a multiple of head_dim, \
             at most 8 heads, cols at most 2048)",
        ));
    }
    let (px, pw, phw, py) = (
        bf16_ptr(ctx, x)?,
        bf16_ptr(ctx, weight)?,
        bf16_ptr(ctx, head_weight)?,
        bf16_ptr(ctx, out)?,
    );
    check("rms_norm_per_head", unsafe {
        ffi::apxinf_hip_native_rms_norm_per_head(
            px.cast_const(),
            pw.cast_const(),
            phw.cast_const(),
            py,
            long(rows)?,
            int(cols)?,
            int(head_dim)?,
            eps,
            ctx.stream(),
        )
    })
}

/// `out = (x - mean) * rsqrt(var + eps) * weight + bias`, per row.
pub fn layer_norm(
    ctx: &HipContext,
    x: &Tensor,
    weight: &Tensor,
    bias: &Tensor,
    eps: f32,
    out: &Tensor,
) -> Result<()> {
    let (rows, cols) = rows_cols(x)?;
    same_shape(x, out)?;
    require_numel(weight, cols, || format!("[{cols}]"))?;
    require_numel(bias, cols, || format!("[{cols}]"))?;
    let (px, pw, pb, py) = (
        bf16_ptr(ctx, x)?,
        bf16_ptr(ctx, weight)?,
        bf16_ptr(ctx, bias)?,
        bf16_ptr(ctx, out)?,
    );
    check("layer_norm", unsafe {
        ffi::apxinf_hip_native_layer_norm(
            px,
            pw,
            pb,
            py,
            long(rows)?,
            int(cols)?,
            eps,
            ctx.stream(),
        )
    })
}

/// Width of the ones-row pad the qkv fold appends to a normalized output:
/// one BF16 `1.0` then seven zeros. Eight keeps the padded row 16-byte
/// aligned (`2 * (cols + 8)` bytes) so one V8 store covers the pad, and the
/// K dimension the qkv GEMM runs with stays a multiple of the k-tile width
/// plus one remainder slice.
pub const QKV_ONES_PAD: usize = 8;

/// `out` is `[rows, cols + QKV_ONES_PAD]` for a `[rows, cols]` input.
fn require_qkv_padded(out: &Tensor, rows: usize, cols: usize) -> Result<()> {
    let dims = out.shape().dims();
    let padded = cols + QKV_ONES_PAD;
    if dims.len() == 2 && dims[0] == rows && dims[1] == padded {
        Ok(())
    } else {
        Err(Error::ShapeMismatch {
            expected: format!("[{rows}, {padded}]"),
            got: out.shape().to_string(),
        })
    }
}

/// The qkv-fold variant of [`layer_norm`]: `out` is `[rows, cols +
/// QKV_ONES_PAD]` -- the normalized columns at row stride `cols +
/// QKV_ONES_PAD`, then the ones-row pad. A GEMM whose weight carries the
/// projection bias in its `K + QKV_ONES_PAD`-th row reads this output as its
/// A operand and leaves the GEMM already biased, replacing the separate bias
/// pass over the `[rows, qkv_width]` product.
pub fn layer_norm_qkv(
    ctx: &HipContext,
    x: &Tensor,
    weight: &Tensor,
    bias: &Tensor,
    eps: f32,
    out: &Tensor,
) -> Result<()> {
    let (rows, cols) = rows_cols(x)?;
    require_qkv_padded(out, rows, cols)?;
    require_numel(weight, cols, || format!("[{cols}]"))?;
    require_numel(bias, cols, || format!("[{cols}]"))?;
    let (px, pw, pb, py) = (
        bf16_ptr(ctx, x)?,
        bf16_ptr(ctx, weight)?,
        bf16_ptr(ctx, bias)?,
        bf16_ptr(ctx, out)?,
    );
    check("layer_norm_qkv", unsafe {
        ffi::apxinf_hip_native_layer_norm_qkv(
            px,
            pw,
            pb,
            py,
            long(rows)?,
            int(cols)?,
            eps,
            ctx.stream(),
        )
    })
}

/// Adaptive LayerNorm: `out = (x - mean) * rsqrt(var + eps) * (1 + scale)
/// + shift`, per row, with `style` holding `[scale; shift]` as `2 * cols`
/// values.
///
/// GR00T's DiT conditioning: the same per-call modulation
/// [`ada_rms_norm`] takes, over LayerNorm statistics instead of RMS.
pub fn ada_layer_norm(
    ctx: &HipContext,
    x: &Tensor,
    style: &Tensor,
    eps: f32,
    out: &Tensor,
) -> Result<()> {
    let (rows, cols) = rows_cols(x)?;
    same_shape(x, out)?;
    style_covers(style, 2 * cols)?;
    let (px, ps, py) = (
        bf16_ptr(ctx, x)?,
        bf16_ptr(ctx, style)?,
        bf16_ptr(ctx, out)?,
    );
    check("ada_layer_norm", unsafe {
        ffi::apxinf_hip_native_ada_layer_norm(
            px,
            ps,
            py,
            long(rows)?,
            int(cols)?,
            eps,
            ctx.stream(),
        )
    })
}

/// Adaptive RMSNorm: `out = rms(x) * (1 + scale) + shift`, with `style`'s
/// first `2 * cols` elements holding scale then shift.
pub fn ada_rms_norm(
    ctx: &HipContext,
    x: &Tensor,
    style: &Tensor,
    eps: f32,
    out: &Tensor,
) -> Result<()> {
    ada_rms_norm_at(ctx, x, style, 0, eps, out)
}

/// [`ada_rms_norm`](self::ada_rms_norm) reading its `[scale; shift]` pair at
/// `style_offset` inside a wider row. MolmoAct2's step modulation is one
/// `[9 * width]` projection output; each of a block's three sublayers reads its
/// own pair from it, so the slice never becomes a copy.
pub fn ada_rms_norm_at(
    ctx: &HipContext,
    x: &Tensor,
    style: &Tensor,
    style_offset: usize,
    eps: f32,
    out: &Tensor,
) -> Result<()> {
    let (rows, cols) = rows_cols(x)?;
    same_shape(x, out)?;
    style_covers(style, style_offset + 2 * cols)?;
    let (px, ps, py) = (
        bf16_ptr(ctx, x)?,
        bf16_ptr(ctx, style)?,
        bf16_ptr(ctx, out)?,
    );
    check("ada_rms_norm", unsafe {
        ffi::apxinf_hip_native_ada_rms_norm(
            px,
            ps,
            py,
            long(rows)?,
            int(cols)?,
            int(style_offset)?,
            eps,
            ctx.stream(),
        )
    })
}

/// [`ada_rms_norm_at`] on rows `[row_offset, row_offset + rows)` of `x` and
/// `out`, whose tensors may hold more rows than the call covers.
///
/// This is how one buffer of `N * C` rows gets per-chunk modulation: each
/// chunk of `C` rows is normalized against its own `[scale; shift]` pair, which
/// sits at `style_offset` in a wider style row, without copying the rows out.
/// A single call over all `N * C` rows would have to share one pair.
#[allow(clippy::too_many_arguments)]
pub fn ada_rms_norm_rows(
    ctx: &HipContext,
    x: &Tensor,
    style: &Tensor,
    style_offset: usize,
    eps: f32,
    out: &Tensor,
    row_offset: usize,
    rows: usize,
) -> Result<()> {
    let (total, cols) = rows_cols(x)?;
    same_shape(x, out)?;
    if rows == 0 || total < row_offset + rows {
        return Err(Error::ShapeMismatch {
            expected: format!("{rows} rows at row offset {row_offset} inside {total}"),
            got: x.shape().to_string(),
        });
    }
    style_covers(style, style_offset + 2 * cols)?;
    let offset = row_offset * cols * 2;
    // SAFETY: both pointers advance by `offset`, which the check above proved
    // stays inside tensors of `total * cols` elements, and only `rows * cols`
    // elements are read or written from there.
    let (px, ps, py) = unsafe {
        (
            (bf16_ptr(ctx, x)? as *mut u8).add(offset) as *mut std::ffi::c_void,
            bf16_ptr(ctx, style)?,
            (bf16_ptr(ctx, out)? as *mut u8).add(offset) as *mut std::ffi::c_void,
        )
    };
    check("ada_rms_norm", unsafe {
        ffi::apxinf_hip_native_ada_rms_norm(
            px,
            ps,
            py,
            long(rows)?,
            int(cols)?,
            int(style_offset)?,
            eps,
            ctx.stream(),
        )
    })
}

/// `hidden = projection + residual (+ bias)`, rounded once.
pub fn bias_residual(
    ctx: &HipContext,
    projection: &Tensor,
    bias: Option<&Tensor>,
    residual: &Tensor,
    hidden: &Tensor,
) -> Result<()> {
    let (rows, cols) = rows_cols(projection)?;
    same_shape(projection, residual)?;
    same_shape(projection, hidden)?;
    let pb = optional_ptr(ctx, bias, cols)?;
    let (pp, pr, ph) = (
        bf16_ptr(ctx, projection)?,
        bf16_ptr(ctx, residual)?,
        bf16_ptr(ctx, hidden)?,
    );
    check("bias_residual", unsafe {
        ffi::apxinf_hip_native_bias_residual(pp, pb, pr, ph, long(rows)?, int(cols)?, ctx.stream())
    })
}

/// [`bias_residual`] into `hidden`, then [`rms_norm`] of it into `normalized`.
#[allow(clippy::too_many_arguments)]
pub fn bias_residual_rms_norm(
    ctx: &HipContext,
    projection: &Tensor,
    bias: Option<&Tensor>,
    residual: &Tensor,
    weight: &Tensor,
    eps: f32,
    hidden: &Tensor,
    normalized: &Tensor,
) -> Result<()> {
    let (rows, cols) = rows_cols(projection)?;
    for t in [residual, hidden, normalized] {
        same_shape(projection, t)?;
    }
    require_numel(weight, cols, || format!("[{cols}]"))?;
    let pb = optional_ptr(ctx, bias, cols)?;
    let (pp, pr, pw) = (
        bf16_ptr(ctx, projection)?,
        bf16_ptr(ctx, residual)?,
        bf16_ptr(ctx, weight)?,
    );
    let (ph, pn) = (bf16_ptr(ctx, hidden)?, bf16_ptr(ctx, normalized)?);
    check("bias_residual_rms_norm", unsafe {
        ffi::apxinf_hip_native_bias_residual_rms_norm(
            pp,
            pb,
            pr,
            pw,
            ph,
            pn,
            long(rows)?,
            int(cols)?,
            eps,
            ctx.stream(),
        )
    })
}

/// [`bias_residual`] into `hidden`, then [`layer_norm`] of it into `normalized`.
#[allow(clippy::too_many_arguments)]
pub fn bias_residual_layer_norm(
    ctx: &HipContext,
    projection: &Tensor,
    bias: Option<&Tensor>,
    residual: &Tensor,
    norm_weight: &Tensor,
    norm_bias: &Tensor,
    eps: f32,
    hidden: &Tensor,
    normalized: &Tensor,
) -> Result<()> {
    let (rows, cols) = rows_cols(projection)?;
    for t in [residual, hidden, normalized] {
        same_shape(projection, t)?;
    }
    require_numel(norm_weight, cols, || format!("[{cols}]"))?;
    require_numel(norm_bias, cols, || format!("[{cols}]"))?;
    let pb = optional_ptr(ctx, bias, cols)?;
    let (pp, pr) = (bf16_ptr(ctx, projection)?, bf16_ptr(ctx, residual)?);
    let (pw, pnb) = (bf16_ptr(ctx, norm_weight)?, bf16_ptr(ctx, norm_bias)?);
    let (ph, pn) = (bf16_ptr(ctx, hidden)?, bf16_ptr(ctx, normalized)?);
    check("bias_residual_layer_norm", unsafe {
        ffi::apxinf_hip_native_bias_residual_layer_norm(
            pp,
            pb,
            pr,
            pw,
            pnb,
            ph,
            pn,
            long(rows)?,
            int(cols)?,
            eps,
            ctx.stream(),
        )
    })
}

/// The qkv-fold variant of [`bias_residual_layer_norm`]: `normalized` is
/// `[rows, cols + QKV_ONES_PAD]` -- the normalized columns at row stride
/// `cols + QKV_ONES_PAD`, then the ones-row pad. `hidden` keeps the plain
/// `[rows, cols]` shape: only the tensor the next block's qkv GEMM reads as
/// its A operand carries the pad. See [`layer_norm_qkv`] for the fold.
pub fn add_position_layer_norm_qkv(
    ctx: &HipContext,
    projection: &Tensor,
    position: &Tensor,
    tokens_per_view: usize,
    norm_weight: &Tensor,
    norm_bias: &Tensor,
    eps: f32,
    positioned: &Tensor,
    normalized: &Tensor,
) -> Result<()> {
    let (rows, cols) = rows_cols(projection)?;
    if tokens_per_view == 0 || rows % tokens_per_view != 0 {
        return Err(Error::Contract(
            "add_position_layer_norm_qkv: rows must be a multiple of tokens_per_view",
        ));
    }
    same_shape(projection, positioned)?;
    require_qkv_padded(normalized, rows, cols)?;
    require_numel(position, tokens_per_view * cols, || {
        format!("[{tokens_per_view}, {cols}]")
    })?;
    require_numel(norm_weight, cols, || format!("[{cols}]"))?;
    require_numel(norm_bias, cols, || format!("[{cols}]"))?;
    let (pp, ppos, pw, pb, ph, pn) = (
        bf16_ptr(ctx, projection)?,
        bf16_ptr(ctx, position)?,
        bf16_ptr(ctx, norm_weight)?,
        bf16_ptr(ctx, norm_bias)?,
        bf16_ptr(ctx, positioned)?,
        bf16_ptr(ctx, normalized)?,
    );
    check("add_position_layer_norm_qkv", unsafe {
        ffi::apxinf_hip_native_add_position_layer_norm_qkv(
            pp,
            ppos,
            pw,
            pb,
            ph,
            pn,
            long(rows)?,
            int(cols)?,
            int(tokens_per_view)?,
            eps,
            ctx.stream(),
        )
    })
}

pub fn bias_residual_layer_norm_qkv(
    ctx: &HipContext,
    projection: &Tensor,
    bias: Option<&Tensor>,
    residual: &Tensor,
    norm_weight: &Tensor,
    norm_bias: &Tensor,
    eps: f32,
    hidden: &Tensor,
    normalized: &Tensor,
) -> Result<()> {
    let (rows, cols) = rows_cols(projection)?;
    for t in [residual, hidden] {
        same_shape(projection, t)?;
    }
    require_qkv_padded(normalized, rows, cols)?;
    require_numel(norm_weight, cols, || format!("[{cols}]"))?;
    require_numel(norm_bias, cols, || format!("[{cols}]"))?;
    let pb = optional_ptr(ctx, bias, cols)?;
    let (pp, pr) = (bf16_ptr(ctx, projection)?, bf16_ptr(ctx, residual)?);
    let (pw, pnb) = (bf16_ptr(ctx, norm_weight)?, bf16_ptr(ctx, norm_bias)?);
    let (ph, pn) = (bf16_ptr(ctx, hidden)?, bf16_ptr(ctx, normalized)?);
    check("bias_residual_layer_norm_qkv", unsafe {
        ffi::apxinf_hip_native_bias_residual_layer_norm_qkv(
            pp,
            pb,
            pr,
            pw,
            pnb,
            ph,
            pn,
            long(rows)?,
            int(cols)?,
            eps,
            ctx.stream(),
        )
    })
}

/// `hidden = round(projection + residual (+ bias))`, and `normalized` its
/// adaptive LayerNorm under `style`.
///
/// Replaces [`bias_residual`] followed by [`ada_layer_norm`], which is how a
/// DiT block ends and the next one begins. Both outputs are produced because
/// both are used: `hidden` is the residual the next block carries forward.
///
/// Numerically identical to the pair, not merely close: `hidden` is rounded to
/// BF16 and read back before the statistics, because that is what the separate
/// path does. Summing the unrounded values would be more accurate and would
/// not match.
pub fn bias_residual_ada_layer_norm(
    ctx: &HipContext,
    projection: &Tensor,
    bias: Option<&Tensor>,
    residual: &Tensor,
    style: &Tensor,
    eps: f32,
    hidden: &Tensor,
    normalized: &Tensor,
) -> Result<()> {
    let (rows, cols) = rows_cols(projection)?;
    for t in [residual, hidden, normalized] {
        same_shape(projection, t)?;
    }
    style_covers(style, 2 * cols)?;
    let pb = optional_ptr(ctx, bias, cols)?;
    let (pp, pr) = (bf16_ptr(ctx, projection)?, bf16_ptr(ctx, residual)?);
    let (ps, ph, pn) = (
        bf16_ptr(ctx, style)?,
        bf16_ptr(ctx, hidden)?,
        bf16_ptr(ctx, normalized)?,
    );
    check("bias_residual_ada_layer_norm", unsafe {
        ffi::apxinf_hip_native_bias_residual_ada_layer_norm(
            pp,
            pb,
            pr,
            ps,
            ph,
            pn,
            long(rows)?,
            int(cols)?,
            eps,
            ctx.stream(),
        )
    })
}

/// The action expert's gated residual: `hidden = residual + projection * gate`,
/// the gate being elements `[2 cols, 3 cols)` of `gate_style`, then
/// [`ada_rms_norm`] of `hidden` under `norm_style` into `normalized`.
#[allow(clippy::too_many_arguments)]
pub fn ada_gate_residual_rms_norm(
    ctx: &HipContext,
    projection: &Tensor,
    residual: &Tensor,
    gate_style: &Tensor,
    norm_style: &Tensor,
    eps: f32,
    hidden: &Tensor,
    normalized: &Tensor,
) -> Result<()> {
    let (rows, cols) = rows_cols(projection)?;
    for t in [residual, hidden, normalized] {
        same_shape(projection, t)?;
    }
    style_covers(gate_style, 3 * cols)?;
    style_covers(norm_style, 2 * cols)?;
    let (pp, pr) = (bf16_ptr(ctx, projection)?, bf16_ptr(ctx, residual)?);
    let (pg, ps) = (bf16_ptr(ctx, gate_style)?, bf16_ptr(ctx, norm_style)?);
    let (ph, pn) = (bf16_ptr(ctx, hidden)?, bf16_ptr(ctx, normalized)?);
    check("ada_gate_residual_rms_norm", unsafe {
        ffi::apxinf_hip_native_ada_gate_residual_rms_norm(
            pp,
            pr,
            pg,
            ps,
            ph,
            pn,
            long(rows)?,
            int(cols)?,
            eps,
            ctx.stream(),
        )
    })
}

/// [`ada_gate_residual_rms_norm`] with both style slices taken at element
/// offsets inside (possibly shared) modulation rows. `gate_offset` is the
/// BASE of the (scale, shift, gate) group (the kernel reads its gate slot at
/// +2*cols); `norm_offset` is the base of a (scale, shift) pair. The
/// MolmoAct2 action block reads two different groups of ONE modulation row
/// in each fused tail.
#[allow(clippy::too_many_arguments)]
pub fn ada_gate_residual_rms_norm_at(
    ctx: &HipContext,
    projection: &Tensor,
    residual: &Tensor,
    gate_style: &Tensor,
    gate_offset: usize,
    norm_style: &Tensor,
    norm_offset: usize,
    eps: f32,
    hidden: &Tensor,
    normalized: &Tensor,
) -> Result<()> {
    let (rows, cols) = rows_cols(projection)?;
    for t in [residual, hidden, normalized] {
        same_shape(projection, t)?;
    }
    style_covers(gate_style, gate_offset + 3 * cols)?;
    style_covers(norm_style, norm_offset + 2 * cols)?;
    let (pp, pr) = (bf16_ptr(ctx, projection)?, bf16_ptr(ctx, residual)?);
    let (pg, ps) = (bf16_ptr(ctx, gate_style)?, bf16_ptr(ctx, norm_style)?);
    let (ph, pn) = (bf16_ptr(ctx, hidden)?, bf16_ptr(ctx, normalized)?);
    check("ada_gate_residual_rms_norm", unsafe {
        ffi::apxinf_hip_native_ada_gate_residual_rms_norm_at(
            pp,
            pr,
            pg,
            ps,
            ph,
            pn,
            long(rows)?,
            int(cols)?,
            int(gate_offset)?,
            int(norm_offset)?,
            eps,
            ctx.stream(),
        )
    })
}

/// [`ada_gate_residual_rms_norm_at`] on rows `[row_offset, row_offset + rows)`
/// of every row tensor, which may each hold more rows than the call covers.
///
/// The row tensors share one window because they always do in the caller: one
/// block of `N * C` rows is fused tail by tail, each chunk against its own
/// gate and norm style pair.
#[allow(clippy::too_many_arguments)]
pub fn ada_gate_residual_rms_norm_rows(
    ctx: &HipContext,
    projection: &Tensor,
    residual: &Tensor,
    gate_style: &Tensor,
    gate_offset: usize,
    norm_style: &Tensor,
    norm_offset: usize,
    eps: f32,
    hidden: &Tensor,
    normalized: &Tensor,
    row_offset: usize,
    rows: usize,
) -> Result<()> {
    let (total, cols) = rows_cols(projection)?;
    for t in [residual, hidden, normalized] {
        same_shape(projection, t)?;
    }
    if rows == 0 || total < row_offset + rows {
        return Err(Error::ShapeMismatch {
            expected: format!("{rows} rows at row offset {row_offset} inside {total}"),
            got: projection.shape().to_string(),
        });
    }
    style_covers(gate_style, gate_offset + 3 * cols)?;
    style_covers(norm_style, norm_offset + 2 * cols)?;
    let offset = row_offset * cols * 2;
    // SAFETY: as in `ada_rms_norm_rows` -- the range check above bounds every
    // advance, and only `rows * cols` elements are touched from each base.
    let (pp, pr, ph, pn) = unsafe {
        (
            (bf16_ptr(ctx, projection)? as *mut u8).add(offset) as *mut std::ffi::c_void,
            (bf16_ptr(ctx, residual)? as *mut u8).add(offset) as *mut std::ffi::c_void,
            (bf16_ptr(ctx, hidden)? as *mut u8).add(offset) as *mut std::ffi::c_void,
            (bf16_ptr(ctx, normalized)? as *mut u8).add(offset) as *mut std::ffi::c_void,
        )
    };
    let (pg, ps) = (bf16_ptr(ctx, gate_style)?, bf16_ptr(ctx, norm_style)?);
    check("ada_gate_residual_rms_norm", unsafe {
        ffi::apxinf_hip_native_ada_gate_residual_rms_norm_at(
            pp,
            pr,
            pg,
            ps,
            ph,
            pn,
            long(rows)?,
            int(cols)?,
            int(gate_offset)?,
            int(norm_offset)?,
            eps,
            ctx.stream(),
        )
    })
}

/// Modulation vectors carry more segments than any one kernel reads; only the
/// prefix a kernel uses has to be present.
fn style_covers(style: &Tensor, elements: usize) -> Result<()> {    if style.numel() >= elements {
        Ok(())
    } else {
        Err(apxinf_core::Error::ShapeMismatch {
            expected: format!("at least {elements} elements"),
            got: style.shape().to_string(),
        })
    }
}

pub fn pack_w32_n2(ctx: &HipContext, src: &Tensor, dst: &Tensor) -> Result<()> {
    let (k, n) = rows_cols(src)?;
    same_shape(src, dst)?;
    let (ps, pd) = (bf16_ptr(ctx, src)?, bf16_ptr(ctx, dst)?);
    check("pack_w32_n2", unsafe {
        ffi::apxinf_hip_native_pack_w32_n2(ps, pd, int(k)?, int(n)?, ctx.stream())
    })
}

pub fn pack_w32_gate_up(ctx: &HipContext, src: &Tensor, dst: &Tensor) -> Result<()> {
    let (k, n) = rows_cols(src)?;
    if n % 2 != 0 {
        return Err(apxinf_core::Error::Contract("pack_w32_gate_up expects even N".into()));
    }
    same_shape(src, dst)?;
    let (ps, pd) = (bf16_ptr(ctx, src)?, bf16_ptr(ctx, dst)?);
    check("pack_w32_gate_up", unsafe {
        ffi::apxinf_hip_native_pack_w32_gate_up(ps, pd, int(k)?, int(n / 2)?, ctx.stream())
    })
}

pub fn m10_w32_gate_up_silu(ctx: &HipContext, a: &Tensor, b_pack: &Tensor, out: &Tensor) -> Result<()> {
    let (m, k) = rows_cols(a)?;
    let (bk, bn) = rows_cols(b_pack)?;
    let (om, oi) = rows_cols(out)?;
    if m != 10 || om != 10 || k != bk || bn != 2 * oi {
        return Err(apxinf_core::Error::Contract("m10_w32_gate_up_silu shape mismatch".into()));
    }
    let (pa, pb, po) = (bf16_ptr(ctx, a)?, bf16_ptr(ctx, b_pack)?, bf16_ptr(ctx, out)?);
    check("m10_w32_gate_up_silu", unsafe {
        ffi::apxinf_hip_native_m10_w32_gate_up_silu(pa, pb, po, int(k)?, int(oi)?, ctx.stream())
    })
}

pub fn m10_w32_gemm_bias(
    ctx: &HipContext,
    a: &Tensor,
    b_pack: &Tensor,
    bias: Option<&Tensor>,
    out: &Tensor,
) -> Result<()> {
    let (m, k) = rows_cols(a)?;
    let (bk, n) = rows_cols(b_pack)?;
    let (om, on) = rows_cols(out)?;
    if m != 10 || om != 10 || k != bk || n != on {
        return Err(apxinf_core::Error::Contract("m10_w32_gemm_bias shape mismatch".into()));
    }
    let (pa, pb, po) = (bf16_ptr(ctx, a)?, bf16_ptr(ctx, b_pack)?, bf16_ptr(ctx, out)?);
    let pbias = match bias {
        Some(b) => bf16_ptr(ctx, b)? as *const std::ffi::c_void,
        None => std::ptr::null(),
    };
    check("m10_w32_gemm_bias", unsafe {
        ffi::apxinf_hip_native_m10_w32_gemm(pa, pb, pbias, po, int(k)?, int(n)?, 1, ctx.stream())
    })
}

pub fn m10_w32_gemm_splitk(
    ctx: &HipContext,
    a: &Tensor,
    b_pack: &Tensor,
    k_split: usize,
    partials: &Tensor,
) -> Result<()> {
    let (m, k) = rows_cols(a)?;
    let (bk, n) = rows_cols(b_pack)?;
    if m != 10 || k != bk || partials.dtype() != apxinf_core::DType::F32 || partials.numel() < k_split * 10 * n {
        return Err(apxinf_core::Error::Contract("m10_w32_gemm_splitk shape mismatch".into()));
    }
    let (pa, pb, po) = (bf16_ptr(ctx, a)?, bf16_ptr(ctx, b_pack)?, ctx.ptr(partials)?);
    check("m10_w32_gemm_splitk", unsafe {
        ffi::apxinf_hip_native_m10_w32_gemm(pa, pb, std::ptr::null(), po, int(k)?, int(n)?, int(k_split)?, ctx.stream())
    })
}

#[allow(clippy::too_many_arguments)]
pub fn ada_gate_residual_rms_norm_768_splitk_at(
    ctx: &HipContext,
    partials: &Tensor,
    k_split: usize,
    bias: Option<&Tensor>,
    residual: &Tensor,
    gate_style: &Tensor,
    gate_offset: usize,
    norm_style: &Tensor,
    norm_offset: usize,
    eps: f32,
    hidden: &Tensor,
    normalized: &Tensor,
) -> Result<()> {
    let (rows, cols) = rows_cols(residual)?;
    if rows != 10 || cols != 768 || partials.dtype() != apxinf_core::DType::F32 || partials.numel() < k_split * 10 * 768 {
        return Err(apxinf_core::Error::Contract("ada_gate_residual_rms_norm_768_splitk_at shape mismatch".into()));
    }
    same_shape(residual, hidden)?;
    same_shape(residual, normalized)?;
    style_covers(gate_style, gate_offset + 3 * cols)?;
    style_covers(norm_style, norm_offset + 2 * cols)?;
    let pp = ctx.ptr(partials)?;
    let pb = match bias {
        Some(b) => bf16_ptr(ctx, b)? as *const std::ffi::c_void,
        None => std::ptr::null(),
    };
    let (pr, pg, ps) = (bf16_ptr(ctx, residual)?, bf16_ptr(ctx, gate_style)?, bf16_ptr(ctx, norm_style)?);
    let (ph, pn) = (bf16_ptr(ctx, hidden)?, bf16_ptr(ctx, normalized)?);
    check("ada_gate_residual_rms_norm_768_splitk_at", unsafe {
        ffi::apxinf_hip_native_ada_gate_residual_rms_norm_768_splitk_at(
            pp, int(k_split)?, pb, pr, pg, ps, ph, pn,
            int(gate_offset)?, int(norm_offset)?, eps, ctx.stream(),
        )
    })
}

pub fn pack_128x32(ctx: &HipContext, src: &Tensor, dst: &Tensor) -> Result<()> {
    let (k, n) = rows_cols(src)?;
    let padded_n = ((n + 127) / 128) * 128;
    let (dk, dn) = rows_cols(dst)?;
    if dk != k || dn != padded_n || (k % 64) != 0 || (n % 8) != 0 {
        return Err(apxinf_core::Error::Contract("pack_128x32 shape mismatch"));
    }
    let (ps, pd) = (bf16_ptr(ctx, src)?, bf16_ptr(ctx, dst)?);
    check("pack_128x32", unsafe {
        ffi::apxinf_hip_native_pack_128x32(ps, pd, int(k)?, int(n)?, ctx.stream())
    })
}

pub fn gemm_bias_gelu_2lds(
    ctx: &HipContext,
    a: &Tensor,
    b_pack: &Tensor,
    bias: &Tensor,
    out: &Tensor,
) -> Result<()> {
    let (m, k) = rows_cols(a)?;
    let (bk, _) = rows_cols(b_pack)?;
    let (om, n) = rows_cols(out)?;
    if m == 0 || bk != k || om != m || bias.shape().dims() != [n] {
        return Err(apxinf_core::Error::Contract(
            "gemm_bias_gelu_2lds shape mismatch",
        ));
    }
    let (pa, pb, pbias, po) = (
        bf16_ptr(ctx, a)?,
        bf16_ptr(ctx, b_pack)?,
        bf16_ptr(ctx, bias)?,
        bf16_ptr(ctx, out)?,
    );
    check("gemm_bias_gelu_2lds", unsafe {
        ffi::apxinf_hip_native_gemm_bias_gelu_2lds(
            pa,
            pb,
            pbias,
            po,
            int(m)?,
            int(k)?,
            int(n)?,
            ctx.stream(),
        )
    })
}

pub fn pack_gate_up_128x32(ctx: &HipContext, src: &Tensor, dst: &Tensor) -> Result<()> {
    let (k, n) = rows_cols(src)?;
    let (dk, dn) = rows_cols(dst)?;
    if k != dk || n != dn || (n % 128) != 0 || (k % 64) != 0 {
        return Err(apxinf_core::Error::Contract(
            "pack_gate_up_128x32 shape mismatch",
        ));
    }
    let (ps, pd) = (bf16_ptr(ctx, src)?, bf16_ptr(ctx, dst)?);
    check("pack_gate_up_128x32", unsafe {
        ffi::apxinf_hip_native_pack_gate_up_128x32(ps, pd, int(k)?, int(n / 2)?, ctx.stream())
    })
}

pub fn gemm_gate_up_silu_2lds(
    ctx: &HipContext,
    a: &Tensor,
    b_pack: &Tensor,
    out: &Tensor,
) -> Result<()> {
    let (m, k) = rows_cols(a)?;
    let (bk, n) = rows_cols(b_pack)?;
    let (om, oi) = rows_cols(out)?;
    if m == 0 || om != m || k != bk || n != 2 * oi {
        return Err(apxinf_core::Error::Contract(
            "gemm_gate_up_silu_2lds shape mismatch",
        ));
    }
    let (pa, pb, po) = (bf16_ptr(ctx, a)?, bf16_ptr(ctx, b_pack)?, bf16_ptr(ctx, out)?);
    check("gemm_gate_up_silu_2lds", unsafe {
        ffi::apxinf_hip_native_gemm_gate_up_silu_2lds(
            pa,
            pb,
            po,
            int(m)?,
            int(k)?,
            int(oi)?,
            ctx.stream(),
        )
    })
}
