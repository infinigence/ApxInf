//! Weight-only int8 copies of the decode projections.
//!
//! Every projection is streamed once per frame, so frame time is set by the
//! weight bytes. Quantizing the rank-2 BF16 weights per input channel halves
//! that traffic; the int8 GEMV folds the per-channel scale into the
//! activation and keeps the K reduction in FP32.
//!
//! Copies are keyed by the BF16 tensor they came from, because the projection
//! call sites only see the tensor. Every copy is built at model load, before
//! any graph capture: quantizing inside a capture would allocate on a
//! captured stream.

use std::collections::HashMap;

use apxinf_core::{Device, Error, Result, Storage, Tensor};
use apxinf_cuda_new::ops::quantization;
use apxinf_cuda_new::CudaContext as Context;

/// `APXINF_QWEN3TTS_W8=1` routes eligible single-row projections through the
/// int8 weight. The model reads this at load time.
pub(crate) fn enabled() -> bool {
    std::env::var("APXINF_QWEN3TTS_W8").as_deref() == Ok("1")
}

/// Quantized values, per-input-channel scales, and the `[K, N]` shape they
/// were built from. The shape is part of the entry because a weight view
/// shares its storage address with the matrix it slices.
type Entry = (Tensor, Tensor, Vec<usize>);

#[derive(Default)]
pub(super) struct W8Weights(HashMap<(Device, usize), Entry>);

fn key(weight: &Tensor) -> Option<(Device, usize)> {
    match weight.storage() {
        Storage::Gpu { device, handle } => Some((*device, handle.ptr())),
        _ => None,
    }
}

impl W8Weights {
    pub(super) fn find(&self, weight: &Tensor) -> Option<(&Tensor, &Tensor)> {
        if self.0.is_empty() {
            return None;
        }
        let (values, scales, dims) = self.0.get(&key(weight)?)?;
        (dims.as_slice() == weight.shape().dims()).then_some((values, scales))
    }

    pub(super) fn register(&mut self, ctx: &Context, weight: &Tensor) -> Result<()> {
        let address = key(weight)
            .ok_or_else(|| Error::Other("INT8 weight must live on the device".into()))?;
        let quantized = quantization::quantize_rows_i8(ctx, weight)?;
        self.0.insert(
            address,
            (
                quantized.values,
                quantized.scales,
                weight.shape().dims().to_vec(),
            ),
        );
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use apxinf_cuda_new::transfers::to_cuda_on;
    use half::bf16;

    use super::*;

    #[test]
    #[ignore = "requires a CUDA device"]
    fn w8_weights_are_instance_owned() {
        let ctx = Context::new(0).unwrap();
        let host = Tensor::from_bf16(vec![32, 64], &[bf16::from_f32(1.0); 32 * 64]).unwrap();
        let weight = to_cuda_on(&ctx, &host).unwrap();
        let mut first = W8Weights::default();
        let mut second = W8Weights::default();
        first.register(&ctx, &weight).unwrap();
        assert!(second.find(&weight).is_none());
        second.register(&ctx, &weight).unwrap();
        ctx.synchronize().unwrap();
        let (values, scales) = first.find(&weight).unwrap();
        let owner =
            |tensor: &Tensor| Arc::downgrade(tensor.storage().as_gpu().unwrap().owner().unwrap());
        let first_values = owner(values);
        let first_scales = owner(scales);
        drop(first);
        assert!(first_values.upgrade().is_none());
        assert!(first_scales.upgrade().is_none());
        assert!(second.find(&weight).is_some());
    }
}
