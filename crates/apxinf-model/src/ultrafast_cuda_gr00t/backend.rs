// SPDX-License-Identifier: Apache-2.0
//! Safe CUDA boundary. Reuse the shared operators on zero-copy dense views.
//! All allocations, including outputs, follow the caller's session lifetime.

use apxinf_core::{DType, Error, Result, Shape, Tensor};
pub(super) use apxinf_cuda_new::ops::ultrafast::{Access, Array, Element, Library, Op};
use apxinf_cuda_new::ops::{
    add_into, gemm, pointwise, GemmArgs, GemmWeightLayout, PointwiseActivation, PointwiseArgs,
    PointwiseSemantic,
};
pub(super) use apxinf_cuda_new::{
    capture, sampling, CapturedGraph, CudaBuffer, CudaContext, CudaNewBackend, ExecutionSession,
    GraphWorkspace,
};

pub(super) use crate::accelerator::downcast_cuda_new_arc;

fn matrix(x: &Array) -> Result<Tensor> {
    let (rows, cols) = match *x.shape() {
        [n] => (1, n),
        [m, n] => (m, n),
        _ => return Err(Error::Other("expected a vector or matrix".into())),
    };
    if x.element() != Element::Bf16 || x.stride() != cols {
        return Err(Error::Other("expected dense BF16 storage".into()));
    }
    x.storage()
        .as_tensor(Shape::new(vec![rows, cols]), DType::BF16)
        .map_err(Error::Cuda)
}

/// The caller gives up the last use of the activation. Never pass a weight,
/// input binding or a view needed by a subsequent layer as the accumulator.
pub(super) fn add_residual(ctx: &CudaContext, x: Array, skip: &Array) -> Result<Array> {
    add_into(ctx, &matrix(skip)?, &matrix(&x)?)?;
    Ok(x)
}

pub(super) fn exact_gelu(ctx: &CudaContext, ws: &GraphWorkspace, x: &Array) -> Result<Array> {
    let y = Array::dense(
        ws.allocate(x.storage().len(), ctx.device_id())?,
        Element::Bf16,
        x.shape(),
    )?;
    let input = matrix(x)?;
    let mut output = matrix(&y)?;
    let mut args = PointwiseArgs::new(PointwiseSemantic::BiasActivation, &input, &mut output);
    args.activation = PointwiseActivation::GeluExact;
    pointwise(ctx, args)?;
    Ok(y)
}

/// Vectors use canonical [K,N] weights. The first BF16 down projection
/// consumes a matrix and its original [N,K] checkpoint weight directly.
pub(super) fn project(
    ctx: &CudaContext,
    ws: &GraphWorkspace,
    x: &Array,
    weight: &Array,
) -> Result<Array> {
    let (shape, layout) = match (x.shape(), weight.shape()) {
        ([k], [inner, n]) if k == inner => (vec![*n], GemmWeightLayout::Kn),
        ([m, k], [n, inner]) if k == inner => (vec![*m, *n], GemmWeightLayout::OutputMajor),
        _ => return Err(Error::Other("invalid BF16 projection dimensions".into())),
    };
    let bytes = shape
        .iter()
        .copied()
        .try_fold(Element::Bf16.bytes(), usize::checked_mul)
        .ok_or_else(|| Error::Other("BF16 projection size overflow".into()))?;
    let y = Array::dense(ws.allocate(bytes, ctx.device_id())?, Element::Bf16, &shape)?;
    let input = matrix(x)?;
    let w = matrix(weight)?;
    let mut output = matrix(&y)?;
    let mut args = GemmArgs::new(&input, &w, &mut output);
    args.weight_layout = layout;
    gemm(ctx, args)?;
    Ok(y)
}
