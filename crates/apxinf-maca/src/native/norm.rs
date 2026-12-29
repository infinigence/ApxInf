//! Normalizations, plain and fused with the residual add that precedes them.
//!
//! In the fused kernels,
//! `hidden` is the residual sum rounded to BF16 and `normalized` is computed
//! from that stored value. Both outputs must be disjoint from one another
//! and from the ranges read by the kernel.

use apxinf_core::{Result, Tensor};

use super::{
    bf16_ptr, disjoint_outputs, int, long, optional_ptr, pointwise_output, require_numel,
    rows_cols, same_shape, span,
};
use crate::ffi::{self, check, DTYPE_BF16};
use crate::MacaContext;

/// `out = x * rsqrt(mean(x²) + eps) * weight`, per row of `[..., cols]`.
pub fn rms_norm(
    ctx: &MacaContext,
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
    disjoint_outputs(
        &[span(py, 0, out.numel())],
        &[span(px, 0, x.numel()), span(pw, 0, cols)],
    )?;
    check("rms_norm", unsafe {
        ffi::apxinf_maca_rms_norm(
            DTYPE_BF16,
            px,
            pw,
            py,
            long(rows)?,
            long(cols)?,
            eps,
            ctx.stream()?,
        )
    })
}

/// `out = (x - mean) * rsqrt(var + eps) * weight + bias`, per row.
pub fn layer_norm(
    ctx: &MacaContext,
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
    disjoint_outputs(
        &[span(py, 0, out.numel())],
        &[span(px, 0, x.numel()), span(pw, 0, cols), span(pb, 0, cols)],
    )?;
    check("layer_norm", unsafe {
        ffi::apxinf_maca_native_layer_norm(
            px,
            pw,
            pb,
            py,
            long(rows)?,
            int(cols)?,
            eps,
            ctx.stream()?,
        )
    })
}

/// Adaptive RMSNorm: `out = rms(x) * (1 + scale) + shift`, with `style`'s
/// first `2 * cols` elements holding scale then shift.
pub fn ada_rms_norm(
    ctx: &MacaContext,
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
    disjoint_outputs(
        &[span(py, 0, out.numel())],
        &[span(px, 0, x.numel()), span(ps, 0, 2 * cols)],
    )?;
    check("ada_rms_norm", unsafe {
        ffi::apxinf_maca_native_ada_rms_norm(
            px,
            ps,
            py,
            long(rows)?,
            int(cols)?,
            eps,
            ctx.stream()?,
        )
    })
}

/// `hidden = projection + residual (+ bias)`, rounded once.
pub fn bias_residual(
    ctx: &MacaContext,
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
    let n = hidden.numel();
    pointwise_output(
        span(ph, 0, n),
        &[span(pp, 0, n), span(pb, 0, cols), span(pr, 0, n)],
    )?;
    check("bias_residual", unsafe {
        ffi::apxinf_maca_native_bias_residual(
            pp,
            pb,
            pr,
            ph,
            long(rows)?,
            int(cols)?,
            ctx.stream()?,
        )
    })
}

/// [`bias_residual`] into `hidden`, then [`rms_norm`] of it into `normalized`.
#[allow(clippy::too_many_arguments)]
pub fn bias_residual_rms_norm(
    ctx: &MacaContext,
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
    let n = projection.numel();
    disjoint_outputs(
        &[span(ph, 0, n), span(pn, 0, n)],
        &[
            span(pp, 0, n),
            span(pr, 0, n),
            span(pb, 0, cols),
            span(pw, 0, cols),
        ],
    )?;
    check("bias_residual_rms_norm", unsafe {
        ffi::apxinf_maca_native_bias_residual_rms_norm(
            pp,
            pb,
            pr,
            pw,
            ph,
            pn,
            long(rows)?,
            int(cols)?,
            eps,
            ctx.stream()?,
        )
    })
}

/// [`bias_residual`] into `hidden`, then [`layer_norm`] of it into `normalized`.
#[allow(clippy::too_many_arguments)]
pub fn bias_residual_layer_norm(
    ctx: &MacaContext,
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
    let n = projection.numel();
    disjoint_outputs(
        &[span(ph, 0, n), span(pn, 0, n)],
        &[
            span(pp, 0, n),
            span(pr, 0, n),
            span(pb, 0, cols),
            span(pw, 0, cols),
            span(pnb, 0, cols),
        ],
    )?;
    check("bias_residual_layer_norm", unsafe {
        ffi::apxinf_maca_native_bias_residual_layer_norm(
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
            ctx.stream()?,
        )
    })
}

/// The action expert's gated residual: `hidden = residual + projection * gate`,
/// the gate being elements `[2 cols, 3 cols)` of `gate_style`, then
/// [`ada_rms_norm`] of `hidden` under `norm_style` into `normalized`.
#[allow(clippy::too_many_arguments)]
pub fn ada_gate_residual_rms_norm(
    ctx: &MacaContext,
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
    let n = projection.numel();
    disjoint_outputs(
        &[span(ph, 0, n), span(pn, 0, n)],
        &[
            span(pp, 0, n),
            span(pr, 0, n),
            span(pg, 2 * cols, cols),
            span(ps, 0, 2 * cols),
        ],
    )?;
    check("ada_gate_residual_rms_norm", unsafe {
        ffi::apxinf_maca_native_ada_gate_residual_rms_norm(
            pp,
            pr,
            pg,
            ps,
            ph,
            pn,
            long(rows)?,
            int(cols)?,
            eps,
            ctx.stream()?,
        )
    })
}

/// Modulation vectors carry more segments than any one kernel reads; only the
/// prefix a kernel uses has to be present.
fn style_covers(style: &Tensor, elements: usize) -> Result<()> {
    if style.numel() >= elements {
        Ok(())
    } else {
        Err(apxinf_core::Error::ShapeMismatch {
            expected: format!("at least {elements} elements"),
            got: style.shape().to_string(),
        })
    }
}

#[cfg(all(test, apxinf_maca_runtime))]
#[test]
fn norm_checks_the_accessed_bf16_ranges() -> Result<()> {
    use apxinf_core::{DType, Error};

    let ctx = MacaContext::new(0)?;
    let buffer = ctx.alloc(64)?;
    ctx.stream.upload(buffer.ptr, &[0; 64])?;
    let view = |start: usize, len| buffer.tensor(2 * start, (1, len).into(), DType::BF16);
    let (x, r, b, w, nb) = (
        view(0, 4)?,
        view(4, 4)?,
        view(8, 4)?,
        view(12, 4)?,
        view(16, 4)?,
    );
    // Gate reads [8, 12), scale and shift read [12, 20).
    let (gate, style) = (view(0, 12)?, view(12, 12)?);
    let run = |h: &Tensor, n: &Tensor| {
        [
            bias_residual_rms_norm(&ctx, &x, Some(&b), &r, &w, 1e-6, h, n),
            bias_residual_layer_norm(&ctx, &x, Some(&b), &r, &w, &nb, 1e-6, h, n),
            ada_gate_residual_rms_norm(&ctx, &x, &r, &gate, &style, 1e-6, h, n),
        ]
    };
    let h = view(20, 4)?;
    for start in [0, 1, 4, 5, 8, 9, 12, 20, 23] {
        let overlap = view(start, 4)?;
        for result in run(&h, &overlap).into_iter().chain(run(&overlap, &h)) {
            assert!(matches!(
                result,
                Err(Error::Contract("apxinf-maca: overlapping operator buffers"))
            ));
        }
    }
    let [_, layer, adaptive] = run(&h, &nb);
    assert!(layer.is_err() && adaptive.is_err());
    // A two-row output could overwrite the scale and shift shared by both rows.
    let input = view(0, 8)?.reshape(vec![2, 4])?;
    let params = view(12, 8)?.reshape(vec![2, 4])?;
    assert!(ada_rms_norm(&ctx, &input, &params, 1e-6, &params).is_err());
    assert!(ada_rms_norm(&ctx, &x, &style, 1e-6, &view(19, 4)?).is_err());
    assert!(layer_norm(&ctx, &input, &w, &nb, 1e-6, &params).is_err());
    assert!(layer_norm(&ctx, &x, &w, &nb, 1e-6, &view(19, 4)?).is_err());
    // The unused style tail and the adjacent output are both valid.
    ada_rms_norm(&ctx, &x, &style, 1e-6, &h)?;
    for result in run(&h, &view(24, 4)?) {
        result?;
    }
    ctx.synchronize()
}
