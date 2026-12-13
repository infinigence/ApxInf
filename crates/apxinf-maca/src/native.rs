//! BF16 PI0.5 operators. The caller supplies all outputs on the same stream.

mod elementwise;
mod norm;

use std::cell::Cell;
use std::ffi::c_void;
use std::ops::Range;
use std::sync::Arc;

use apxinf_core::{DType, Error, NormalGenerator, Result, RngKey, SamplingBackend, Shape, Tensor};
use apxinf_cpu::CpuBackend;

use crate::ffi::{self, check, DTYPE_BF16};
use crate::{byte_len, host_bytes, Buffer, MacaContext};

pub use elementwise::{
    add_position, bias_activation, copy_rows, embedding, euler_update, geglu, rgb_to_patches,
    split_qkv_bias, split_qkv_rope, Activation, EmbeddingScale, ImageLayout, MacaDeviceBytes,
    QkvRope,
};
pub use norm::{
    ada_gate_residual_rms_norm, ada_rms_norm, bias_residual, bias_residual_layer_norm,
    bias_residual_rms_norm, layer_norm, rms_norm,
};

/// A plan reuses its activation memory on every inference. Views retain the
/// allocation, but the next run overwrites them after `reset`.
pub struct MacaArena {
    buffer: Arc<Buffer>,
    offset: Cell<usize>,
    peak: Cell<usize>,
}

impl MacaArena {
    pub fn new(ctx: &MacaContext, capacity: usize) -> Result<Self> {
        Ok(Self {
            buffer: ctx.alloc(capacity)?,
            offset: Cell::new(0),
            peak: Cell::new(0),
        })
    }

    pub fn tensor(&self, dims: impl Into<Vec<usize>>, dtype: DType) -> Result<Tensor> {
        let start = self.offset.get().next_multiple_of(256);
        let tensor = self.buffer.tensor(start, Shape::new(dims.into()), dtype)?;
        let end = start + tensor.size_in_bytes();
        self.offset.set(end);
        self.peak.set(self.peak.get().max(end));
        Ok(tensor)
    }

    pub fn reset(&self) {
        self.offset.set(0);
    }

    pub fn peak(&self) -> usize {
        self.peak.get()
    }

    pub fn capacity(&self) -> usize {
        self.buffer.bytes
    }
}

/// Fill a fixed device tensor and wait for the host transfer to finish.
pub fn upload(ctx: &MacaContext, src: &Tensor, dst: &Tensor) -> Result<()> {
    same_shape(src, dst)?;
    if src.dtype() != dst.dtype() {
        return Err(Error::DTypeMismatch {
            expected: dst.dtype(),
            got: src.dtype(),
        });
    }
    ctx.stream.upload(ctx.ptr(dst)?, host_bytes(src)?)
}

struct Noise {
    ctx: Arc<MacaContext>,
    output: Tensor,
    host: Box<dyn NormalGenerator>,
}

impl NormalGenerator for Noise {
    fn output(&self) -> &Tensor {
        &self.output
    }

    fn generate(&mut self, rng: RngKey) -> Result<&Tensor> {
        upload(&self.ctx, self.host.generate(rng)?, &self.output)?;
        Ok(&self.output)
    }
}

/// Use the same Philox stream and BF16 rounding as the CPU reference.
pub fn normal_generator(
    ctx: &Arc<MacaContext>,
    output: Tensor,
) -> Result<Box<dyn NormalGenerator>> {
    bf16_ptr(ctx, &output)?;
    let staging = Tensor::zeros(output.shape().clone(), output.dtype());
    Ok(Box::new(Noise {
        ctx: Arc::clone(ctx),
        output,
        host: CpuBackend.create_normal_generator(staging)?,
    }))
}

/// Row-major [M, K] @ [K, N], with BF16 storage and FP32 accumulation.
pub fn gemm(ctx: &MacaContext, a: &Tensor, b: &Tensor, out: &Tensor) -> Result<()> {
    let (m, k) = rows_cols(a)?;
    let (rows, n) = rows_cols(out)?;
    if b.shape().dims() != [k, n] || rows != m {
        return Err(Error::Other(format!(
            "apxinf-maca: invalid GEMM {} @ {} -> {}",
            a.shape(),
            b.shape(),
            out.shape()
        )));
    }
    let (pa, pb, pc) = (bf16_ptr(ctx, a)?, bf16_ptr(ctx, b)?, bf16_ptr(ctx, out)?);
    disjoint_outputs(
        &[span(pc, 0, out.numel())],
        &[span(pa, 0, a.numel()), span(pb, 0, b.numel())],
    )?;
    ctx.stream()?;
    check("mcblasGemmEx", unsafe {
        ffi::apxinf_maca_gemm(ctx.blas, DTYPE_BF16, int(m)?, int(n)?, int(k)?, pa, pb, pc)
    })
}

#[derive(Clone, Copy, Debug)]
pub struct AttentionGeometry {
    pub batch: usize,
    pub q_tokens: usize,
    pub q_heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub kv_tokens: usize,
    pub causal_query_start: Option<usize>,
}

/// K and V may reserve extra cache rows. Batch stride includes these rows,
/// while each query sees only the first `kv_tokens` rows of its batch.
pub fn attention(
    ctx: &MacaContext,
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    geometry: &AttentionGeometry,
    out: &Tensor,
) -> Result<()> {
    let AttentionGeometry {
        batch,
        q_tokens,
        q_heads,
        kv_heads,
        head_dim,
        kv_tokens,
        causal_query_start,
    } = *geometry;
    for dim in [batch, q_tokens, q_heads, kv_heads, head_dim, kv_tokens] {
        if int(dim)? == 0 {
            return Err(Error::Contract("apxinf-maca: zero attention dimension"));
        }
    }
    if q_heads % kv_heads != 0
        || causal_query_start.is_some_and(|s| s >= kv_tokens || s > i32::MAX as usize - q_tokens)
    {
        return Err(Error::Contract("apxinf-maca: invalid attention geometry"));
    }
    let q_stride = q_heads * head_dim;
    let kv_stride = kv_heads * head_dim;
    let elements = (batch * q_tokens)
        .checked_mul(q_stride)
        .ok_or(Error::Contract("apxinf-maca: query size overflow"))?;
    for t in [q, out] {
        require_numel(t, elements, || {
            format!("[{batch}, {q_tokens}, {q_heads}, {head_dim}]")
        })?;
    }
    same_shape(k, v)?;
    let (pk, pv) = (bf16_ptr(ctx, k)?, bf16_ptr(ctx, v)?);
    let batch_stride = k.numel() / batch;
    if k.numel() % batch != 0
        || batch_stride % kv_stride != 0
        || batch_stride / kv_stride < kv_tokens
    {
        return Err(Error::Contract(
            "apxinf-maca: invalid KV cache shape or length",
        ));
    }
    let (pq, po) = (bf16_ptr(ctx, q)?, bf16_ptr(ctx, out)?);
    let output = [span(po, 0, elements)];
    disjoint_outputs(&output, &[span(pq, 0, elements)])?;
    for b in 0..batch {
        let offset = b * batch_stride;
        let visible = kv_tokens * kv_stride;
        disjoint_outputs(
            &output,
            &[span(pk, offset, visible), span(pv, offset, visible)],
        )?;
    }
    let lse = ctx
        .attention_lse
        .as_ref()
        .filter(|buffer| elements / head_dim <= buffer.bytes / size_of::<f32>())
        .map_or(std::ptr::null_mut(), |buffer| buffer.ptr);
    check("attention", unsafe {
        ffi::apxinf_maca_native_attention(
            pq,
            pk,
            pv,
            po,
            lse,
            int(batch)?,
            int(q_tokens)?,
            int(q_heads)?,
            int(kv_heads)?,
            int(head_dim)?,
            int(kv_tokens)?,
            long(batch_stride)?,
            long(kv_stride)?,
            long(q_stride)?,
            1.0 / (head_dim as f32).sqrt(),
            causal_query_start.map(int).transpose()?.unwrap_or(-1),
            ctx.stream()?,
        )
    })
}

// The caller has validated the BF16 allocation and the touched row range.
// Distinct views of the same arena are legal when these byte ranges differ.
fn span(ptr: *const c_void, offset: usize, elements: usize) -> Range<usize> {
    if ptr.is_null() {
        return 0..0; // Optional bias.
    }
    let start = ptr as usize + offset * 2;
    start..start + elements * 2
}

fn disjoint_outputs(outputs: &[Range<usize>], inputs: &[Range<usize>]) -> Result<()> {
    for (i, out) in outputs.iter().enumerate() {
        if inputs
            .iter()
            .chain(&outputs[..i])
            .any(|other| out.start < other.end && other.start < out.end)
        {
            return Err(Error::Contract("apxinf-maca: overlapping operator buffers"));
        }
    }
    Ok(())
}

fn require_bf16(tensor: &Tensor) -> Result<()> {
    if tensor.dtype() == DType::BF16 {
        Ok(())
    } else {
        Err(Error::UnsupportedDType {
            got: tensor.dtype(),
            allowed: "bf16",
        })
    }
}

/// `[..., cols]` as (rows, cols), the leading dimensions folded into rows.
fn rows_cols(tensor: &Tensor) -> Result<(usize, usize)> {
    let cols = *tensor.shape().dims().last().ok_or(Error::Contract(
        "apxinf-maca native: operand has no dimensions",
    ))?;
    let rows = byte_len(tensor.shape(), tensor.dtype())? / tensor.dtype().size_in_bytes() / cols;
    int(rows)?;
    int(cols)?;
    Ok((rows, cols))
}

fn same_shape(expected: &Tensor, got: &Tensor) -> Result<()> {
    if expected.shape() == got.shape() {
        Ok(())
    } else {
        Err(Error::ShapeMismatch {
            expected: expected.shape().to_string(),
            got: got.shape().to_string(),
        })
    }
}

fn require_numel(tensor: &Tensor, numel: usize, expected: impl FnOnce() -> String) -> Result<()> {
    if byte_len(tensor.shape(), tensor.dtype())? / tensor.dtype().size_in_bytes() == numel {
        Ok(())
    } else {
        Err(Error::ShapeMismatch {
            expected: expected(),
            got: tensor.shape().to_string(),
        })
    }
}

/// Device address of a BF16 tensor on this context's device.
fn bf16_ptr(ctx: &MacaContext, tensor: &Tensor) -> Result<*mut c_void> {
    require_bf16(tensor)?;
    ctx.ptr(tensor)
}

/// Address of an optional BF16 operand of exactly `numel` elements, or null.
fn optional_ptr(ctx: &MacaContext, tensor: Option<&Tensor>, numel: usize) -> Result<*const c_void> {
    match tensor {
        None => Ok(std::ptr::null()),
        Some(tensor) => {
            require_numel(tensor, numel, || format!("[{numel}]"))?;
            Ok(bf16_ptr(ctx, tensor)?.cast_const())
        }
    }
}

/// Kernel extents are `int`; refuse anything larger instead of truncating.
fn int(value: usize) -> Result<i32> {
    i32::try_from(value).map_err(|_| Error::Contract("apxinf-maca native: extent exceeds i32"))
}

fn long(value: usize) -> Result<i64> {
    i64::try_from(value).map_err(|_| Error::Contract("apxinf-maca native: extent exceeds i64"))
}
