//! One GEMM shape across the providers, for answering "is this shape slow, or
//! is it at the device's limit?".
//!
//! `gemm.rs` picks a provider per shape from a measured table, but that table
//! only ever compared hipBLAS against hipBLASLt. This module exists so a
//! measurement can also report the achieved TFLOPS next to a large square
//! GEMM's, which is the only way to tell a shape that is badly served from one
//! that is already at the machine's arithmetic limit.
//!
//! It lives inside the crate because the BLAS handles are `pub(crate)` on
//! [`HipContext`]; an example crate cannot reach them.

use std::ffi::c_void;
use std::time::Instant;

use apxinf_core::{DType, Result, Tensor};

use crate::ffi::{self, DTYPE_BF16};
use crate::runtime::HipContext;

use super::elementwise::EPILOGUE_NONE;
use super::{bf16_ptr, int};

/// One provider's verdict on one shape.
pub struct Row {
    pub provider: &'static str,
    /// `None` when the provider refused the shape (a non-zero status).
    pub ms: Option<f64>,
    pub tflops: Option<f64>,
    pub status: i32,
}

/// Time `iters` calls after one warm-up, synchronizing once at the end.
///
/// A non-zero status on the warm-up means the provider cannot serve this
/// shape; it is reported rather than treated as an error, because
/// `hipBLASLt` saying `kInvalidArgument` is exactly the case the dispatcher
/// falls back on.
fn time_calls<F: FnMut() -> i32>(ctx: &HipContext, iters: usize, mut call: F) -> Result<(Option<f64>, i32)> {
    let status = call();
    if status != 0 {
        return Ok((None, status));
    }
    ctx.synchronize()?;
    let started = Instant::now();
    for _ in 0..iters {
        let status = call();
        if status != 0 {
            return Ok((None, status));
        }
    }
    ctx.synchronize()?;
    Ok((
        Some(started.elapsed().as_secs_f64() * 1e3 / iters as f64),
        status,
    ))
}

/// `m x k @ k x n`, zero-filled: values do not change GEMM cost.
pub fn bench(
    ctx: &HipContext,
    m: usize,
    n: usize,
    k: usize,
    iters: usize,
) -> Result<Vec<Row>> {
    let a = ctx.to_device(&Tensor::zeros(vec![m, k], DType::BF16))?;
    let b = ctx.to_device(&Tensor::zeros(vec![k, n], DType::BF16))?;
    let c = ctx.to_device(&Tensor::zeros(vec![m, n], DType::BF16))?;
    let (pa, pb, pc) = (bf16_ptr(ctx, &a)?, bf16_ptr(ctx, &b)?, bf16_ptr(ctx, &c)?);
    let (im, i_n, ik) = (int(m)?, int(n)?, int(k)?);
    let flops = 2.0 * m as f64 * n as f64 * k as f64;
    let tflops = |ms: Option<f64>| ms.map(|ms| flops / ms / 1e9);

    let mut rows = Vec::with_capacity(2);

    let (ms, status) = time_calls(ctx, iters, || unsafe {
        ffi::apxinf_hip_gemm(ctx.blas(), DTYPE_BF16, im, i_n, ik, pa, pb, pc)
    })?;
    rows.push(Row {
        provider: "hipBLAS",
        ms,
        tflops: tflops(ms),
        status,
    });

    let (ms, status) = time_calls(ctx, iters, || unsafe {
        ffi::apxinf_hip_gemm_lt(
            ctx.blaslt(),
            DTYPE_BF16,
            im,
            i_n,
            ik,
            pa,
            pb,
            pc,
            EPILOGUE_NONE,
            std::ptr::null::<c_void>(),
        )
    })?;
    rows.push(Row {
        provider: "hipBLASLt",
        ms,
        tflops: tflops(ms),
        status,
    });

    Ok(rows)
}

/// The k-major-activation form the model uses for `down`.
///
/// `gemm_nt` goes straight to hipBLAS with no provider choice, so this is the
/// number that decides whether `down` is limited by the shape or by avoiding a
/// transpose copy.
pub fn bench_nt(ctx: &HipContext, m: usize, n: usize, k: usize, iters: usize) -> Result<Row> {
    let a_t = ctx.to_device(&Tensor::zeros(vec![k, m], DType::BF16))?;
    let b = ctx.to_device(&Tensor::zeros(vec![k, n], DType::BF16))?;
    let c = ctx.to_device(&Tensor::zeros(vec![m, n], DType::BF16))?;
    let (pa, pb, pc) = (bf16_ptr(ctx, &a_t)?, bf16_ptr(ctx, &b)?, bf16_ptr(ctx, &c)?);
    let (im, i_n, ik, lda) = (int(m)?, int(n)?, int(k)?, int(m)?);
    let flops = 2.0 * m as f64 * n as f64 * k as f64;
    let (ms, status) = time_calls(ctx, iters, || unsafe {
        ffi::apxinf_hip_gemm_nt(ctx.blas(), DTYPE_BF16, im, i_n, ik, lda, pa, pb, pc)
    })?;
    Ok(Row {
        provider: "hipBLAS nt",
        ms,
        tflops: ms.map(|ms| flops / ms / 1e9),
        status,
    })
}
