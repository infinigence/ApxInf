//! Fused single-step K=4 depthwise convolution and 3-row history update.
//! Portions adapted from EngineTailor (MIT) and qhy991/metalinfer (Apache-2.0); see NOTICE.
use crate::{Array, MetalKernel, MlxDType, Stream, TemplateArg};
use apxinf_core::{Error, Result};

/// Applies a 4-tap depthwise convolution across a 3-row history `[1, 3, C]` and
/// the first `C` channels of a single-step projection `[1, 1, >=C]`, emitting
/// both the convolved row `[1, 1, C]` and the shifted 3-row history `[1, 3, C]`.
///
/// Compiled with `#pragma clang fp contract(off)` so the 4-tap accumulation matches
/// MLX's unfused depthwise `conv1d` without FMA contraction drift.
pub struct CausalConvWindowK4 {
    kernel: MetalKernel,
}

impl CausalConvWindowK4 {
    pub fn new(stream: &Stream) -> Result<Self> {
        Ok(Self {
            kernel: MetalKernel::new_with_options(
                stream,
                "apxinf_conv_window_k4",
                &["history", "current", "weight"],
                &["raw", "next_history"],
                include_str!("../native/conv_window_k4.metal"),
                "#pragma clang fp contract(off)\n",
                false,
            )?,
        })
    }

    pub fn call(
        &self,
        history: &Array,
        current: &Array,
        weight: &Array,
    ) -> Result<(Array, Array)> {
        let [1, 3, channels] = *history.shape() else {
            return Err(Error::Contract(
                "conv window k=4 requires history shape [1, 3, C]",
            ));
        };
        let [1, 1, current_width] = *current.shape() else {
            return Err(Error::Contract(
                "conv window k=4 requires current shape [1, 1, >=C]",
            ));
        };
        let [wc, 4, 1] = *weight.shape() else {
            return Err(Error::Contract(
                "conv window k=4 requires weight shape [C, 4, 1]",
            ));
        };
        let dtype = history.dtype();
        if wc != channels
            || current_width < channels
            || channels == 0
            || channels % 64 != 0
            || current.dtype() != dtype
            || weight.dtype() != dtype
            || !matches!(dtype, MlxDType::BF16 | MlxDType::F16)
            || channels
                .checked_mul(4)
                .is_none_or(|extent| extent > i32::MAX as usize)
        {
            return Err(Error::Contract(
                "conv window k=4 requires matching BF16/F16 tensors with C divisible by 64",
            ));
        }

        // SAFETY: grid is `[C, 1, 1]` with `C % 64 == 0`, so every lane has
        // `c < C`. History has shape `[1, 3, C]`, `current` has width `>= C`,
        // and `weight` has shape `[C, 4, 1]`; stride indexing bounds every load.
        // Output `raw` has `C` elements and `next_history` has `3 * C` elements.
        let mut out = unsafe {
            self.kernel.call(
                &[history.clone(), current.clone(), weight.clone()],
                &[(&[1, 1, channels], dtype), (&[1, 3, channels], dtype)],
                [channels, 1, 1],
                [64, 1, 1],
                &[
                    ("T", TemplateArg::DType(dtype)),
                    ("C", TemplateArg::Int(channels as i32)),
                ],
            )?
        };
        let next_history = out.pop().unwrap();
        let raw = out.pop().unwrap();
        Ok((raw, next_history))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires shared Metal qualification lock"]
    fn conv_window_k4_matches_concat_conv1d_bit_for_bit() {
        let stream = Stream::metal(0).unwrap();
        let kernel = CausalConvWindowK4::new(&stream).unwrap();
        let c = 256;
        let hist = Array::from_f32(
            &stream,
            &[1, 3, c],
            &(0..3 * c)
                .map(|i| (((i * 29) % 83) as f32 - 41.0) * 0.03)
                .collect::<Vec<_>>(),
        )
        .unwrap()
        .cast(MlxDType::BF16)
        .unwrap();
        let full = Array::from_f32(
            &stream,
            &[1, 1, c + 64],
            &(0..c + 64)
                .map(|i| (((i * 43) % 97) as f32 - 48.0) * 0.02)
                .collect::<Vec<_>>(),
        )
        .unwrap()
        .cast(MlxDType::BF16)
        .unwrap();
        let weight = Array::from_f32(
            &stream,
            &[c, 4, 1],
            &(0..4 * c)
                .map(|i| (((i * 17) % 71) as f32 - 35.0) * 0.02)
                .collect::<Vec<_>>(),
        )
        .unwrap()
        .cast(MlxDType::BF16)
        .unwrap();

        let (raw, next_hist) = kernel.call(&hist, &full, &weight).unwrap();

        let prefix = full.slice_axis(2, 0, c).unwrap();
        let conv_in = Array::concat(&[&hist, &prefix], 1).unwrap();
        let ref_raw = conv_in.conv1d(&weight, 1, 0, 1, c).unwrap();
        let ref_hist = conv_in.slice_axis(1, 1, 4).unwrap();

        assert_eq!(raw.to_bytes().unwrap(), ref_raw.to_bytes().unwrap());
        assert_eq!(next_hist.to_bytes().unwrap(), ref_hist.to_bytes().unwrap());
    }
}
