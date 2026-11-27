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
