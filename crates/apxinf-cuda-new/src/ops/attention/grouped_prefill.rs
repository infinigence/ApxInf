use apxinf_core::{Error, Result, Tensor};

use crate::CudaContext;

#[cfg(apxinf_segmented_attention_sm110)]
use {
    crate::{ffi::raw::cuda_runtime as raw, workspace, CudaBuffer},
    apxinf_core::DType,
};

#[cfg(apxinf_segmented_attention_sm110)]
use crate::ffi::abi::attention as abi;

/// Four regular H128 GQA segments from a fixed two-image BF16 prefill layout.
pub struct GroupedBf16Prefill {
    #[cfg(apxinf_segmented_attention_sm110)]
    device: usize,
}

impl GroupedBf16Prefill {
    pub fn try_new(ctx: &CudaContext) -> Result<Option<Self>> {
        #[cfg(apxinf_segmented_attention_sm110)]
        {
            if ctx.caps().sm != 110 {
                return Ok(None);
            }
            if workspace::is_capturing() || workspace::is_measurement() {
                return Err(Error::Other("grouped BF16 prefill must be prepared before capture".into()));
            }
            let device = ctx.device_id();
            let mut supported = 0;
            ctx.stream()
                .with_current_device(|| unsafe {
                    raw::check_cuda(abi::apxinf_fa2_prepare_grouped_prefill(device as i32, &mut supported))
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

    pub fn supports_tokens(tokens: usize) -> bool {
        matches!(tokens, 487 | 489 | 497)
    }

    /// Writes rows `0..202` and `205..tokens` of `out` using packed K/V rows `[0..202, 205..403]`.
    pub fn run(&self, ctx: &CudaContext, qkv: [&Tensor; 3], out: &Tensor) -> Result<()> {
        self.run_with_middle(ctx, qkv, out, || Ok(()))
    }

    /// Submit the independent middle causal segment between the K/V gather and grouped attention.
    /// The middle launch uses the same stream and writes only rows `202..205` of `out`.
    pub fn run_with_middle(
        &self, ctx: &CudaContext, qkv: [&Tensor; 3], out: &Tensor,
        middle: impl FnOnce() -> Result<()>,
    ) -> Result<()> {
        #[cfg(apxinf_segmented_attention_sm110)]
        {
            let tokens = qkv[0].shape().dims().first().copied().unwrap_or_default();
            if self.device != ctx.device_id() || !Self::supports_tokens(tokens) {
                return Err(Error::Other("invalid grouped BF16 prefill device or token count".into()));
            }
            let bind = |tensor: &Tensor, shape: [usize; 3]| {
                if tensor.shape().dims() != shape || tensor.dtype() != DType::BF16 {
                    return Err(Error::Other("invalid grouped BF16 prefill shape or dtype".into()));
                }
                let buffer = CudaBuffer::from_tensor(tensor).map_err(Error::Cuda)?;
                if buffer.device() != self.device || buffer.ptr() as usize % 16 != 0 {
                    return Err(Error::Other("invalid grouped BF16 prefill buffer device or alignment".into()));
                }
                Ok(buffer)
            };
            let output = bind(out, [tokens, 32, 128])?;
            let inputs = [
                bind(qkv[0], [tokens, 32, 128])?,
                bind(qkv[1], [tokens, 8, 128])?,
                bind(qkv[2], [tokens, 8, 128])?,
            ];
            let out_start = output.ptr() as usize;
            let out_end = out_start + out.size_in_bytes();
            for (buffer, tensor) in inputs.iter().zip(qkv) {
                let start = buffer.ptr() as usize;
                if start < out_end && out_start < start + tensor.size_in_bytes() {
                    return Err(Error::Other("grouped BF16 prefill output aliases input".into()));
                }
            }
            let stream = ctx.stream();
            workspace::validate_capture_target(ctx.device_id(), stream.handle() as usize)?;
            const PACKED_KV_BYTES: usize = 400 * 8 * 128 * 2;
            let packed_k = workspace::output_buffer_uninitialized(ctx, PACKED_KV_BYTES)?;
            let packed_v = workspace::output_buffer_uninitialized(ctx, PACKED_KV_BYTES)?;
            let lse = workspace::output_buffer_uninitialized(ctx, (tokens - 3) * 32 * 4)?;
            for buffer in inputs.iter().chain([&output, &packed_k, &packed_v, &lse]) {
                workspace::retain_buffer(&buffer.retained_for_execution());
            }
            if workspace::is_measurement() {
                return middle();
            }
            stream.with_current_device(|| unsafe {
                raw::check_cuda(abi::apxinf_fa2_gather_grouped_prefill_kv(
                    inputs[1].ptr(), inputs[2].ptr(), packed_k.ptr(), packed_v.ptr(), stream.handle(),
                ))
            }).map_err(Error::Cuda)?;
            middle()?;
            stream.with_current_device(|| unsafe {
                raw::check_cuda(abi::apxinf_fa2_grouped_prefill(
                    inputs[0].ptr(), inputs[1].ptr(), inputs[2].ptr(), packed_k.ptr(), packed_v.ptr(),
                    output.ptr(), lse.ptr(), tokens as i32, 1.0 / 128.0_f32.sqrt(), stream.handle(),
                ))
            }).map_err(Error::Cuda)
        }
        #[cfg(not(apxinf_segmented_attention_sm110))]
        {
            let _ = (ctx, qkv, out, middle);
            Err(Error::Other("grouped BF16 prefill is unavailable for this build".into()))
        }
    }
}
