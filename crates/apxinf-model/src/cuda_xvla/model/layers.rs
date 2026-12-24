//! Allocating building blocks shared by the vision, text and action stacks.
//!
//! cuda-new's operator surface allocates first and then calls with an argument
//! struct, while the X-VLA forward passes read as expressions. These wrappers
//! keep that difference in one file so the per-layer code stays a transcription
//! of the reference implementation.

use apxinf_core::{DType, Error, Result, Shape, Tensor};

use super::super::backend::{ops, Context, DeviceBuffer};
use super::super::weights::LayerNormWeights;

/// `x @ weight^T (+ bias)`, BF16 in and out.
pub(super) fn linear(
    ctx: &Context,
    x: &Tensor,
    weight: &Tensor,
    bias: Option<&Tensor>,
) -> Result<Tensor> {
    let Some(bias) = bias else {
        return ops::gemm::matmul(ctx, x, weight);
    };
    let (rows, cols) = gemm_shape(x, weight)?;
    let mut out = ctx.allocate_output(Shape::new(vec![rows, cols]), DType::BF16)?;
    ops::gemm_bias(
        ctx,
        ops::GemmBiasArgs {
            gemm: ops::GemmArgs::new(x, weight, &mut out),
            bias,
        },
    )?;
    Ok(out)
}

/// `gelu_exact(x @ weight^T + bias)`.
pub(super) fn linear_gelu_exact(
    ctx: &Context,
    x: &Tensor,
    weight: &Tensor,
    bias: &Tensor,
) -> Result<Tensor> {
    let (rows, cols) = gemm_shape(x, weight)?;
    let mut out = ctx.allocate_output(Shape::new(vec![rows, cols]), DType::BF16)?;
    ops::gemm_bias_gelu(
        ctx,
        ops::GemmBiasGeluArgs {
            gemm: ops::GemmArgs::new(x, weight, &mut out),
            bias,
        },
    )?;
    Ok(out)
}

/// `gelu_tanh(x @ weight^T + bias)`, the action head's MLP activation.
pub(super) fn linear_gelu_tanh(
    ctx: &Context,
    x: &Tensor,
    weight: &Tensor,
    bias: &Tensor,
) -> Result<Tensor> {
    let projected = linear(ctx, x, weight, Some(bias))?;
    let out = ctx.allocate_output(projected.shape().clone(), DType::BF16)?;
    ops::elementwise_activation(
        ctx,
        &projected,
        &out,
        ops::ElementwiseActivation::GeluTanh,
    )?;
    Ok(out)
}

pub(super) fn layer_norm(
    ctx: &Context,
    x: &Tensor,
    weights: &LayerNormWeights,
    eps: f32,
) -> Result<Tensor> {
    let out = ctx.allocate_output(x.shape().clone(), DType::BF16)?;
    ops::norm::norm(
        ctx,
        ops::NormArgs::layer(x, &weights.weight, &weights.bias, &out, eps),
    )?;
    Ok(out)
}

/// `bias_residual(projection, bias, residual)`: one rounded add of all three.
pub(super) fn add_bias_residual(
    ctx: &Context,
    projection: &Tensor,
    bias: Option<&Tensor>,
    residual: &Tensor,
) -> Result<Tensor> {
    let out = ctx.allocate_output(projection.shape().clone(), DType::BF16)?;
    ops::residual_add(
        ctx,
        ops::ResidualAddArgs {
            input: projection,
            bias,
            residual,
            gate: None,
            hidden: &out,
            bias_order: ops::BiasOrder::SingleRound,
        },
    )?;
    Ok(out)
}

pub(super) fn add(ctx: &Context, a: &Tensor, b: &Tensor) -> Result<Tensor> {
    let out = ctx.allocate_output(a.shape().clone(), DType::BF16)?;
    ops::elementwise::add(ctx, a, b, &out)?;
    Ok(out)
}

/// `normalized = layer_norm(bias_residual(projection, bias, residual))`.
///
/// Returns only the normalized stream; the residual is not carried forward by
/// any caller in this model, unlike the two-output form other families use.
pub(super) fn add_bias_residual_norm(
    ctx: &Context,
    projection: &Tensor,
    bias: Option<&Tensor>,
    residual: &Tensor,
    norm: &LayerNormWeights,
    eps: f32,
) -> Result<Tensor> {
    let hidden = ctx.allocate_output(projection.shape().clone(), DType::BF16)?;
    let normalized = ctx.allocate_output(projection.shape().clone(), DType::BF16)?;
    ops::fused_add_norm(
        ctx,
        ops::FusedAddNormArgs {
            input: projection,
            bias,
            residual,
            gate: None,
            hidden: &hidden,
            normalized: Some(&normalized),
            kind: ops::NormKind::Layer,
            affine: ops::Affine::Weight {
                weight: &norm.weight,
                bias: Some(&norm.bias),
                offset: false,
            },
            quantized: None,
            numerics: ops::NormNumerics::Flexible,
            bias_order: ops::BiasOrder::SingleRound,
            eps,
        },
    )?;
    Ok(normalized)
}

pub(super) fn scale(ctx: &Context, x: &Tensor, factor: f32) -> Result<Tensor> {
    let out = ctx.allocate_output(x.shape().clone(), DType::BF16)?;
    ops::elementwise::scale(ctx, x, &out, factor)?;
    Ok(out)
}

/// Sigmoid over the gripper columns, every other column copied unchanged.
///
/// The ee6d action space stores the gripper command as a logit; the reference
/// postprocess squashes exactly those two columns of the final chunk. `keep` is
/// one everywhere except those columns and `inverse` is its complement, both
/// built once at load time — the columns are not contiguous, and nothing here
/// may touch the host once the flow loop is captured.
pub(super) fn sigmoid_columns(
    ctx: &Context,
    x: &Tensor,
    keep: &Tensor,
    inverse: &Tensor,
) -> Result<Tensor> {
    let dims = x.shape().dims();
    if dims.len() != 2 || keep.shape().dims() != dims || inverse.shape().dims() != dims {
        return Err(Error::Other(format!(
            "X-VLA gripper masks {:?}/{:?} do not match {dims:?}",
            keep.shape().dims(),
            inverse.shape().dims()
        )));
    }
    let mut activated = ctx.allocate_output(x.shape().clone(), DType::BF16)?;
    let mut args =
        ops::PointwiseArgs::new(ops::PointwiseSemantic::BiasActivation, x, &mut activated);
    args.activation = ops::PointwiseActivation::Sigmoid;
    ops::pointwise(ctx, args)?;

    let unaffected = ctx.allocate_output(x.shape().clone(), DType::BF16)?;
    ops::elementwise::mul(ctx, x, keep, &unaffected)?;
    let squashed = ctx.allocate_output(x.shape().clone(), DType::BF16)?;
    ops::elementwise::mul(ctx, &activated, inverse, &squashed)?;
    add(ctx, &unaffected, &squashed)
}

/// Pack `[action | proprio | time]` rows for the flow head.
///
/// The reference zeroes the gripper columns of the action and proprio blocks
/// before projecting; the same zeros come from zeroing the corresponding input
/// rows of the encoder weight at load time, so the packing here is a plain
/// column concatenation of an already-broadcast proprio block and the static
/// timestep row.
pub(super) fn pack_action_tokens(
    ctx: &Context,
    action: &Tensor,
    proprio_rows: &Tensor,
    time_rows: &Tensor,
) -> Result<Tensor> {
    ops::elementwise::concat_columns(ctx, &[action, proprio_rows, time_rows])
}

/// Broadcast a `[dim]` vector to `rows` identical rows.
pub(super) fn broadcast_row(ctx: &Context, row: &Tensor, rows: usize) -> Result<Tensor> {
    let dims = row.shape().dims();
    if dims.len() != 1 {
        return Err(Error::Other(format!(
            "X-VLA broadcast expects a vector, got {dims:?}"
        )));
    }
    let table: Vec<u32> = vec![0; rows];
    let plan = RowTable::prepare(ctx, &table, 1)?;
    let matrix = row.reshape(vec![1, dims[0]])?;
    plan.gather(ctx, &matrix)
}

/// Split a packed `[tokens, heads * head_dim]` QKV projection into three
/// `[tokens, heads, head_dim]` tensors, adding the projection bias first.
pub(super) fn split_qkv(
    ctx: &Context,
    qkv: &Tensor,
    bias: Option<&Tensor>,
    heads: usize,
    head_dim: usize,
) -> Result<(Tensor, Tensor, Tensor)> {
    let dims = qkv.shape().dims();
    // A packed projection carries Q, K and V side by side.
    if dims.len() != 2 || dims[1] != 3 * heads * head_dim {
        return Err(Error::Other(format!(
            "X-VLA QKV split expects [tokens, {}], got {dims:?}",
            3 * heads * head_dim
        )));
    }
    let tokens = dims[0];
    let shape = Shape::new(vec![tokens, heads, head_dim]);
    let mut q = ctx.allocate_output(shape.clone(), DType::BF16)?;
    let mut k = ctx.allocate_output(shape.clone(), DType::BF16)?;
    let mut v = ctx.allocate_output(shape.clone(), DType::BF16)?;
    ops::rope(
        ctx,
        ops::RopeArgs {
            semantic: ops::RopeSemantic::SplitQkvBias,
            qkv,
            bias,
            q: &mut q,
            k: &mut k,
            v: &mut v,
            q_heads: heads,
            kv_heads: heads,
            head_dim,
            theta: 10_000.0,
            position_offset: 0,
            kv_output_offset: 0,
        },
    )?;
    Ok((q, k, v))
}

/// Non-causal attention over `[batch, tokens, heads, head_dim]`, scaled by
/// `1/sqrt(head_dim)`.
pub(super) fn attention(ctx: &Context, q: &Tensor, k: &Tensor, v: &Tensor) -> Result<Tensor> {
    let mut out = ctx.allocate_output(q.shape().clone(), DType::BF16)?;
    let mut args = ops::AttentionArgs::new(q, k, v, &mut out);
    args.numerics = ops::AttentionNumerics::Stable;
    ops::attention(ctx, args)?;
    Ok(out)
}

/// Reshape `[batch * tokens, heads, head_dim]` to `[batch, tokens, heads,
/// head_dim]` for [`attention`].
pub(super) fn into_batch(
    x: &Tensor,
    batch: usize,
    tokens: usize,
    heads: usize,
    head_dim: usize,
) -> Result<Tensor> {
    x.reshape(vec![batch, tokens, heads, head_dim])
}

fn gemm_shape(x: &Tensor, weight: &Tensor) -> Result<(usize, usize)> {
    let a = x.shape().dims();
    let b = weight.shape().dims();
    if a.len() != 2 || b.len() != 2 || a[1] != b[0] {
        return Err(Error::Other(format!(
            "X-VLA linear shape mismatch: {a:?} @ {b:?}"
        )));
    }
    Ok((a[0], b[1]))
}

/// A device row-index table that survives a CUDA-graph replay.
///
/// Captured graphs read the table by address, so a new request rewrites the
/// existing buffer instead of allocating one — the same contract the reference
/// implementation had, kept here because `PreparedRowIndices` is immutable by
/// design and the window partition needs rows beyond the source matrix.
pub(crate) struct RowTable {
    indices: DeviceBuffer,
    rows: usize,
    input_rows: usize,
}

impl std::fmt::Debug for RowTable {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("RowTable")
            .field("rows", &self.rows)
            .field("input_rows", &self.input_rows)
            .finish_non_exhaustive()
    }
}

impl RowTable {
    pub(crate) fn prepare(ctx: &Context, rows: &[u32], input_rows: usize) -> Result<Self> {
        if rows.is_empty() || input_rows == 0 {
            return Err(Error::Other(
                "X-VLA row table needs indices and a non-empty source".into(),
            ));
        }
        check_bounds(rows, input_rows)?;
        let table = Self {
            indices: DeviceBuffer::alloc(rows.len() * std::mem::size_of::<u32>(), ctx.device_id())
                .map_err(Error::Cuda)?,
            rows: rows.len(),
            input_rows,
        };
        table.update_rows(ctx, rows)?;
        Ok(table)
    }

    pub(crate) fn rows(&self) -> usize {
        self.rows
    }

    /// Rewrite the table for a new instruction, outside any capture.
    pub(crate) fn update_rows(&self, ctx: &Context, rows: &[u32]) -> Result<()> {
        if rows.len() != self.rows {
            return Err(Error::Other(format!(
                "X-VLA row table expects {} indices, got {}",
                self.rows,
                rows.len()
            )));
        }
        check_bounds(rows, self.input_rows)?;
        let bytes: Vec<u8> = rows.iter().flat_map(|row| row.to_ne_bytes()).collect();
        self.indices
            .copy_from_host_on(&bytes, ctx.stream())
            .map_err(Error::Cuda)
    }

    /// Gather this table's rows out of a BF16 matrix with `input_rows` rows.
    pub(crate) fn gather(&self, ctx: &Context, input: &Tensor) -> Result<Tensor> {
        let dims = input.shape().dims();
        if dims.len() != 2 || dims[0] != self.input_rows || input.dtype() != DType::BF16 {
            return Err(Error::Other(format!(
                "X-VLA row gather expects a BF16 [{}, C] source, got {} {:?}",
                self.input_rows,
                input.dtype(),
                dims
            )));
        }
        ops::elementwise::gather_rows(ctx, input, &self.indices, self.rows)
    }
}

fn check_bounds(rows: &[u32], input_rows: usize) -> Result<()> {
    if let Some(row) = rows
        .iter()
        .copied()
        .find(|row| *row as usize >= input_rows)
    {
        return Err(Error::Other(format!(
            "X-VLA row index {row} is outside 0..{input_rows}"
        )));
    }
    Ok(())
}