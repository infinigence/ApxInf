use apxinf_core::{Error, Result, Tensor};

use crate::CudaContext;

#[cfg(apxinf_segmented_attention_sm110)]
use {
    crate::{ffi::raw::cuda_runtime as raw, workspace, CudaBuffer},
    apxinf_core::{DType, Shape},
};

#[cfg(apxinf_segmented_attention_sm110)]
use crate::ffi::abi::attention as abi;

/// Fixed-geometry self-attention on token-major BF16 [Q | K | V] rows.
pub struct PackedBf16Attention72 {
    #[cfg(apxinf_segmented_attention_sm110)]
    device: usize,
}

impl PackedBf16Attention72 {
    pub fn try_new(ctx: &CudaContext) -> Result<Option<Self>> {
        #[cfg(apxinf_segmented_attention_sm110)]
        {
            if ctx.caps().sm != 110 {
                return Ok(None);
            }
            if workspace::is_capturing() || workspace::is_measurement() {
                return Err(Error::Other("packed BF16 attention must be prepared before capture".into()));
            }
            let device = ctx.device_id();
            let mut supported = 0;
            ctx.stream().with_current_device(|| unsafe {
                raw::check_cuda(abi::apxinf_fa2_prepare_packed_bf16_attention72(device as i32, &mut supported))
            }).map_err(Error::Cuda)?;
            Ok((supported != 0).then_some(Self { device }))
        }
        #[cfg(not(apxinf_segmented_attention_sm110))]
        {
            let _ = ctx;
            Ok(None)
        }
    }

    /// Read `[1458, 3456]` as two independent sequences, each with 729 tokens and 16 heads.
    /// Return contiguous `[1458, 1152]` BF16 output.
    pub fn run(&self, ctx: &CudaContext, packed: &Tensor) -> Result<Tensor> {
        #[cfg(apxinf_segmented_attention_sm110)]
        {
            const ROWS: usize = 2 * 729;
            const HIDDEN: usize = 16 * 72;
            if self.device != ctx.device_id()
                || packed.shape().dims() != [ROWS, 3 * HIDDEN]
                || packed.dtype() != DType::BF16
            {
                return Err(Error::Other("invalid packed BF16 attention device, shape or dtype".into()));
            }
            let stream = ctx.stream();
            workspace::validate_capture_target(ctx.device_id(), stream.handle() as usize)?;
            let input = CudaBuffer::from_tensor(packed).map_err(Error::Cuda)?;
            if input.device() != self.device || input.ptr() as usize % 16 != 0 {
                return Err(Error::Other("invalid packed BF16 attention buffer device or alignment".into()));
            }
            let out = workspace::output_buffer_uninitialized(ctx, ROWS * HIDDEN * 2)?;
            let lse = workspace::output_buffer_uninitialized(ctx, ROWS * 16 * 4)?;
            for buffer in [&input, &out, &lse] {
                workspace::retain_buffer(&buffer.retained_for_execution());
            }
            if workspace::is_measurement() {
                return Ok(out.into_tensor(Shape::new(vec![ROWS, HIDDEN]), DType::BF16));
            }
            stream.with_current_device(|| unsafe {
                raw::check_cuda(abi::apxinf_fa2_packed_bf16_attention72(
                    input.ptr(), out.ptr(), lse.ptr(), 1.0 / 72.0_f32.sqrt(), stream.handle(),
                ))
            }).map_err(Error::Cuda)?;
            Ok(out.into_tensor(Shape::new(vec![ROWS, HIDDEN]), DType::BF16))
        }
        #[cfg(not(apxinf_segmented_attention_sm110))]
        {
            let _ = (ctx, packed);
            Err(Error::Other("packed BF16 attention is unavailable for this build".into()))
        }
    }
}
