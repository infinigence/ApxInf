//! Short cross-attention with a staged query RMS norm.
use apxinf_core::{Error, Result, Tensor};

use crate::CudaContext;

#[cfg(apxinf_segmented_attention_sm110)]
use {
    crate::{ffi::raw::cuda_runtime as raw, workspace, CudaBuffer},
    apxinf_core::{DType, Shape},
};

#[cfg(apxinf_segmented_attention_sm110)]
use crate::ffi::abi::attention as abi;

/// Prepared provider for fixed-shape cross-attention with query normalization.
pub struct ShortCrossAttention {
    #[cfg(apxinf_segmented_attention_sm110)]
    device: usize,
}

impl ShortCrossAttention {
    /// Reserve the kernel's dynamic shared-memory limit before graph capture.
    pub fn try_new(ctx: &CudaContext) -> Result<Option<Self>> {
        #[cfg(apxinf_segmented_attention_sm110)]
        {
            if ctx.caps().sm != 110 {
                return Ok(None);
            }
            if workspace::is_capturing() || workspace::is_measurement() {
                return Err(Error::Other("short cross-attention must be prepared before capture".into()));
            }
            let device = ctx.device_id();
            let mut supported = 0;
            ctx.stream()
                .with_current_device(|| unsafe {
                    raw::check_cuda(abi::apxinf_fa2_prepare_cross_rms(device as i32, &mut supported))
                })
                .map_err(Error::Cuda)?;
            Ok((supported != 0).then_some(Self { device }))
        }
        #[cfg(not(apxinf_segmented_attention_sm110))]
        {
            let _ = ctx;
            Ok(None)
        }
    }

    /// Read raw `[10,768]` queries and dense `[1,rows,8,96]` keys/values.
    /// The query RMS uses the BF16 `[96]` affine weight. Output is `[10,768]`.
    pub fn run(
        &self,
        ctx: &CudaContext,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        weight: &Tensor,
        eps: f32,
    ) -> Result<Tensor> {
        #[cfg(apxinf_segmented_attention_sm110)]
        {
            let &[1, rows, 8, 96] = k.shape().dims() else {
                return Err(Error::Other("invalid short cross-attention key shape".into()));
            };
            if self.device != ctx.device_id() || !matches!(rows, 495 | 487 | 485) || !eps.is_finite() || eps <= 0.0 {
                return Err(Error::Other("unsupported short cross-attention device, rows or epsilon".into()));
            }
            let operands = [(q, &[10, 768][..]), (k, k.shape().dims()), (v, k.shape().dims()), (weight, &[96])];
            if operands.into_iter().any(|(tensor, shape)| tensor.dtype() != DType::BF16 || tensor.shape().dims() != shape) {
                return Err(Error::Other("invalid short cross-attention operand shape or dtype".into()));
            }
            let stream = ctx.stream();
            workspace::validate_capture_target(ctx.device_id(), stream.handle() as usize)?;
            let buffer = |tensor: &Tensor| CudaBuffer::from_tensor(tensor).map_err(Error::Cuda);
            let (q, k, v, weight) = (buffer(q)?, buffer(k)?, buffer(v)?, buffer(weight)?);
            let reads = [&q, &k, &v, &weight];
            if reads.into_iter().any(|binding| binding.device() != self.device || binding.ptr() as usize % 16 != 0) {
                return Err(Error::Other("invalid short cross-attention device or alignment".into()));
            }
            let output = ctx.allocate_output(Shape::new(vec![10, 768]), DType::BF16)?;
            let out = buffer(&output)?;
            let lse = workspace::output_buffer_uninitialized(ctx, 10 * 8 * 4)?;
            for binding in reads.into_iter().chain([&out, &lse]) {
                workspace::retain_buffer(&binding.retained_for_execution());
            }
            if workspace::is_measurement() {
                return Ok(output);
            }
            stream.with_current_device(|| unsafe {
                raw::check_cuda(abi::apxinf_fa2_cross_rms(
                    q.ptr(), k.ptr(), v.ptr(), weight.ptr(), out.ptr(), lse.ptr(),
                    rows as i32, (96.0_f32).sqrt().recip(), eps, stream.handle(),
                ))
            }).map_err(Error::Cuda)?;
            Ok(output)
        }
        #[cfg(not(apxinf_segmented_attention_sm110))]
        {
            let _ = (ctx, q, k, v, weight, eps);
            Err(Error::Other("short cross-attention is unavailable for this build".into()))
        }
    }
}
