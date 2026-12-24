//! Self-attention with explicit BF16 logits, scaled logits and probabilities.
use super::contracts::{invalid, range, required_bytes, tensor_storage};
use crate::ffi::abi::{attention as abi, status};
use crate::{CudaBuffer, CudaContext, CudaStream};
use apxinf_core::{DType, Error, Result, Tensor};
use std::{ffi::c_void, ptr::NonNull, rc::Rc, sync::Arc};

const TILE_ROWS: usize = 128;

/// Self-attention execution for a reusable capacity. Only query rows are
/// tiled. Every row sees all keys in its image, and the softmax sum is F32.
pub struct PreparedBf16Attention {
    state: Rc<Execution>,
    capacity: usize,
    heads: usize,
    dim: usize,
}

struct Execution {
    raw: NonNull<c_void>,
    stream: Arc<CudaStream>,
    _workspace: CudaBuffer,
    scores: CudaBuffer,
    probabilities: CudaBuffer,
    weighted: CudaBuffer,
}

impl Drop for Execution {
    fn drop(&mut self) {
        let _ = self.stream.set_current_device();
        let _ = self.stream.synchronize();
        unsafe { abi::apxinf_materialized_bf16_attention_destroy(self.raw.as_ptr()) }
    }
}

fn native_extent(n: usize) -> Result<i32> {
    i32::try_from(n).map_err(|_| invalid("materialized BF16 attention extent exceeds i32"))
}

impl PreparedBf16Attention {
    /// Caller-owned workspace is used for the matrix multiplications. The plan
    /// owns the bounded logits, probability and weighted-output tiles.
    pub fn new(
        ctx: &CudaContext,
        capacity: usize,
        heads: usize,
        dim: usize,
        workspace: &CudaBuffer,
    ) -> Result<Self> {
        if !crate::workspace::may_prepare_native_resources()
            || [capacity, heads, dim].contains(&0)
            || workspace.device() != ctx.device_id()
            || workspace.len() == 0
            || workspace.ptr() as usize % 256 != 0
        {
            return Err(invalid("invalid materialized BF16 attention preparation"));
        }
        let tile = TILE_ROWS.min(capacity);
        native_extent(capacity)?;
        native_extent(required_bytes(DType::BF16, &[tile, heads, dim])? / 2)?;
        let alloc = |dims: &[usize]| {
            let bytes = required_bytes(DType::BF16, dims)?;
            CudaBuffer::alloc(bytes, ctx.device_id()).map_err(Error::Cuda)
        };
        let scores = alloc(&[tile, heads, capacity][..])?;
        let probabilities = alloc(&[tile, heads, capacity][..])?;
        let weighted = alloc(&[tile, heads, dim][..])?;
        let mut raw = std::ptr::null_mut();
        unsafe {
            status::check(abi::apxinf_materialized_bf16_attention_prepare(
                ctx.runtime(),
                ctx.stream().handle(),
                workspace.ptr(),
                workspace.len(),
                &mut raw,
            ))?;
        }
        Ok(Self {
            state: Rc::new(Execution {
                raw: NonNull::new(raw).ok_or_else(|| invalid("null BF16 attention execution"))?,
                stream: ctx.shared_stream(),
                _workspace: workspace.clone(),
                scores,
                probabilities,
                weighted,
            }),
            capacity,
            heads,
            dim,
        })
    }

    /// Q, K and output are [tokens, heads, head_dim]. The value rows may be
    /// stored next to other projections. `value_column` selects their first
    /// column in a contiguous rank-2 matrix.
    pub fn enqueue(
        &self,
        ctx: &CudaContext,
        query: &Tensor,
        key: &Tensor,
        value: &Tensor,
        value_column: usize,
        output: &Tensor,
        scale: f32,
    ) -> Result<()> {
        let tokens = query.shape().dims().first().copied().unwrap_or(0);
        let value_shape = value.shape().dims();
        let width = self.heads * self.dim;
        if tokens == 0
            || tokens > self.capacity
            || value_shape.len() != 2
            || value_shape[0] != tokens
            || value_column
                .checked_add(width)
                .is_none_or(|end| end > value_shape[1])
            || !scale.is_finite()
            || scale <= 0.0
            || self.state.stream.device() != ctx.device_id()
            || self.state.stream.handle() != ctx.stream().handle()
        {
            return Err(invalid("invalid materialized BF16 attention binding"));
        }
        let shape = [tokens, self.heads, self.dim];
        let q = tensor_storage(ctx, query, DType::BF16, &shape)?;
        let k = tensor_storage(ctx, key, DType::BF16, &shape)?;
        let v = tensor_storage(ctx, value, DType::BF16, value_shape)?;
        let y = tensor_storage(ctx, output, DType::BF16, &shape)?;
        let output_range = range(&y, required_bytes(DType::BF16, &shape)?)?;
        let workspace = &self.state._workspace;
        let scratch_range = range(workspace, workspace.len())?;
        for buffer in [&q, &k, &v, &y] {
            let source = range(buffer, buffer.len())?;
            if source.start < scratch_range.end && scratch_range.start < source.end {
                return Err(invalid("BF16 attention workspace overlaps a tensor"));
            }
            if !std::ptr::eq(buffer, &y)
                && source.start < output_range.end
                && output_range.start < source.end
            {
                return Err(invalid("BF16 attention output overlaps an input"));
            }
            crate::workspace::retain_buffer(buffer);
        }
        crate::workspace::validate_capture_target(ctx.device_id(), ctx.stream().handle() as usize)?;
        crate::workspace::retain_resource(&self.state);
        unsafe {
            status::check(abi::apxinf_materialized_bf16_attention_enqueue(
                self.state.raw.as_ptr(),
                q.ptr(),
                k.ptr(),
                v.ptr().cast::<u16>().wrapping_add(value_column).cast(),
                y.ptr(),
                self.state.scores.ptr(),
                self.state.probabilities.ptr(),
                self.state.weighted.ptr(),
                native_extent(tokens)?,
                native_extent(self.heads)?,
                native_extent(self.dim)?,
                native_extent(value_shape[1])?,
                scale,
            ))
        }
    }
}
