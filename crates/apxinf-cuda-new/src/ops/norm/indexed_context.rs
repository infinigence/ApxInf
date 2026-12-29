//! Fixed-geometry indexed normalization of two projected context matrices.
use apxinf_core::{Error, Result, Tensor};

use crate::CudaContext;

#[cfg(apxinf_segmented_attention_sm110)]
use {
    crate::{ffi::raw::cuda_runtime as raw, workspace, CudaBuffer},
    apxinf_core::{DType, Shape},
};

#[cfg(apxinf_segmented_attention_sm110)]
use crate::ffi::abi::norm as abi;

/// The BF16 context geometry verified for the fused path.
pub fn supports_indexed_context(ctx: &CudaContext, tokens: usize, rows: usize) -> bool {
    cfg!(apxinf_segmented_attention_sm110)
        && ctx.caps().sm == 110
        && matches!((tokens, rows), (497, 495) | (489, 487) | (487, 485))
}

/// Gather projected `[tokens, 768]` matrices in row-map order. Normalize both
/// matrices by row, then normalize the rounded key by each 96-channel head.
pub fn indexed_context_rms(
    ctx: &CudaContext,
    key: &Tensor,
    value: &Tensor,
    rows: &Tensor,
    eps: f32,
    head_eps: f32,
) -> Result<(Tensor, Tensor)> {
    #[cfg(apxinf_segmented_attention_sm110)]
    {
        let (&[tokens, 768], &[count]) = (key.shape().dims(), rows.shape().dims()) else {
            return Err(Error::Other("invalid indexed context matrix or map shape".into()));
        };
        if !supports_indexed_context(ctx, tokens, count)
            || key.dtype() != DType::BF16
            || value.dtype() != DType::BF16
            || value.shape().dims() != [tokens, 768]
            || rows.dtype() != DType::I32
            || !eps.is_finite()
            || eps <= 0.0
            || !head_eps.is_finite()
            || head_eps <= 0.0
        {
            return Err(Error::Other("unsupported indexed context operands".into()));
        }
        let stream = ctx.stream();
        workspace::validate_capture_target(ctx.device_id(), stream.handle() as usize)?;
        let buffer = |tensor: &Tensor| CudaBuffer::from_tensor(tensor).map_err(Error::Cuda);
        let (key, value, rows) = (buffer(key)?, buffer(value)?, buffer(rows)?);
        if [(&key, 2), (&value, 2), (&rows, 4)]
            .into_iter()
            .any(|(binding, alignment)| binding.device() != ctx.device_id() || binding.ptr() as usize % alignment != 0)
        {
            return Err(Error::Other("invalid indexed context binding".into()));
        }
        let shape = Shape::new(vec![count, 768]);
        let key_out = ctx.allocate_output(shape.clone(), DType::BF16)?;
        let value_out = ctx.allocate_output(shape, DType::BF16)?;
        let (key_buffer, value_buffer) = (buffer(&key_out)?, buffer(&value_out)?);
        for binding in [&key, &value, &rows, &key_buffer, &value_buffer] {
            workspace::retain_buffer(&binding.retained_for_execution());
        }
        if workspace::is_measurement() {
            return Ok((key_out, value_out));
        }
        stream.with_current_device(|| unsafe {
            raw::check_cuda(abi::apxinf_indexed_context_rms(
                key.ptr(), value.ptr(), rows.ptr(), key_buffer.ptr(), value_buffer.ptr(),
                tokens as i32, count as i32, eps, head_eps, stream.handle(),
            ))
        }).map_err(Error::Cuda)?;
        Ok((key_out, value_out))
    }
    #[cfg(not(apxinf_segmented_attention_sm110))]
    {
        let _ = (ctx, key, value, rows, eps, head_eps);
        Err(Error::Other("indexed context RMS is unavailable for this build".into()))
    }
}
