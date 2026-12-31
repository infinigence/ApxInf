//! Clamped squared-ReLU activation and MXFP4 g32 routed expert projections.
//! Portions adapted from EngineTailor (MIT) and jundot/omlx 0.8.8 (Apache-2.0); see NOTICE.
use crate::{Array, MetalKernel, MlxDType, Stream, TemplateArg};
use apxinf_core::{Error, Result};

/// Fused tanh-clamped squared ReLU: `relu(T(scale * tanh(x / scale)))^2`.
pub struct ClampedRelu2 {
    kernel: MetalKernel,
}

impl ClampedRelu2 {
    pub fn new(stream: &Stream) -> Result<Self> {
        Ok(Self {
            kernel: MetalKernel::new(
                stream,
                "apxinf_clamped_relu2",
                &["x", "clamp_scale"],
                &["out"],
                include_str!("../native/clamped_relu2.metal"),
                "",
            )?,
        })
    }

    pub fn call(&self, x: &Array, clamp_scale: f32) -> Result<Array> {
        if !clamp_scale.is_finite() || clamp_scale <= 0.0 {
            return Err(Error::Contract(
                "clamped ReLU2 scale must be finite and positive",
            ));
        }
        let dtype = x.dtype();
        if !matches!(dtype, MlxDType::BF16 | MlxDType::F16 | MlxDType::F32) {
            return Err(Error::Contract(
                "clamped ReLU2 requires floating-point input",
            ));
        }
        let total = x.numel();
        if total == 0 || total > i32::MAX as usize {
            return Err(Error::Contract("clamped ReLU2 extent invalid"));
        }
        let flat = x.reshape(&[total])?.contiguous()?;
        let sc = Array::from_f32(x.stream(), &[1], &[clamp_scale])?;
        let tg = 256usize;
        let grid_x = total.div_ceil(tg) * tg;

        // SAFETY: shader guards `idx >= total`; flat input and output both hold
        // `total` contiguous elements of `dtype`.
        let out = unsafe {
            self.kernel.call(
                &[flat, sc],
                &[(&[total], dtype)],
                [grid_x, 1, 1],
                [tg, 1, 1],
                &[("T_IO", TemplateArg::DType(dtype))],
            )?
        };
        out.into_iter().next().unwrap().reshape(x.shape())
    }
}

/// Fused MXFP4 g32 routed up-projection (768 -> 4096) with clamped squared ReLU
/// for top-10 routed experts.
///
/// Supports threadgroup-staged multi-token decode (`1..=16` tokens) and a direct
/// BF16-load single-token path (`B * T == 1`). Callers must ensure `indices`
/// values are in `0..num_experts` (for example from `argpartition` over the
/// expert axis).
pub struct Mxfp4RoutedRelu2 {
    staged: MetalKernel,
    direct: MetalKernel,
}

impl Mxfp4RoutedRelu2 {
    pub fn new(stream: &Stream) -> Result<Self> {
        let header = include_str!("../native/mxfp4_common.metal");
        Ok(Self {
            staged: MetalKernel::new(
                stream,
                "apxinf_mxfp4_relu2_staged",
                &["x", "weight", "scales", "indices", "limit"],
                &["out"],
                include_str!("../native/mxfp4_relu2_staged.metal"),
                header,
            )?,
            direct: MetalKernel::new(
                stream,
                "apxinf_mxfp4_relu2_direct",
                &["x", "weight", "scales", "indices", "limit"],
                &["out"],
                include_str!("../native/mxfp4_relu2_direct.metal"),
                header,
            )?,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn call(
        &self,
        x: &Array,
        weight: &Array,
        scales: &Array,
        indices: &Array,
        clamp_scale: f32,
        direct_single_token: bool,
    ) -> Result<Array> {
        if !clamp_scale.is_finite() || clamp_scale <= 0.0 {
            return Err(Error::Contract(
                "MXFP4 routed ReLU2 clamp scale must be finite and positive",
            ));
        }
        let [b, t, 768] = *x.shape() else {
            return Err(Error::Contract(
                "MXFP4 routed ReLU2 expects x shape [B, T, 768]",
            ));
        };
        let tokens = b
            .checked_mul(t)
            .ok_or(Error::Contract("MXFP4 routed ReLU2 token count overflow"))?;
        if tokens == 0 || tokens > 16 {
            return Err(Error::Contract(
                "MXFP4 routed ReLU2 supports 1..=16 tokens",
            ));
        }
        let [experts, 4096, 96] = *weight.shape() else {
            return Err(Error::Contract(
                "MXFP4 routed ReLU2 expects weight shape [E, 4096, 96]",
            ));
        };
        if x.dtype() != MlxDType::BF16
            || weight.dtype() != MlxDType::U32
            || scales.shape() != [experts, 4096, 24]
            || scales.dtype() != MlxDType::U8
            || indices.shape() != [b, t, 10]
            || indices.dtype() != MlxDType::U32
        {
            return Err(Error::Contract(
                "MXFP4 routed ReLU2 operand shape or dtype mismatch",
            ));
        }
        let x5 = x.reshape(&[b, t, 1, 1, 768])?.contiguous()?;
        let lim = Array::from_f32(x.stream(), &[1], &[clamp_scale])?;
        let slots = tokens * 10;

        if direct_single_token && tokens == 1 {
            // SAFETY: grid is `(128 * 128, 10, 1)` with threadgroup `(128, 1, 1)`.
            // Each threadgroup computes 32 rows (`128 * 32 = 4096`). Each lane
            // visits `g = rlane + gi * 8 < 24` over the 192 `bfloat4` elements
            // of `x` (`768` BF16). Callers supply valid `indices < experts`.
            let out = unsafe {
                self.direct.call(
                    &[x5, weight.clone(), scales.clone(), indices.clone(), lim],
                    &[(&[b, t, 10, 1, 4096], MlxDType::BF16)],
                    [(4096 / 32) * 128, 10, 1],
                    [128, 1, 1],
                    &[],
                )?
            };
            return Ok(out.into_iter().next().unwrap());
        }

        // SAFETY: grid is `(128 * 128, slots, 1)` with threadgroup `(128, 1, 1)`.
        // `slot < tokens * 10`, `tok = slot / 10 < tokens`, and `x_sh` stages
        // 192 `bfloat4` values (`768` BF16) for `tok`. Output has `slots * 4096` elements.
        let out = unsafe {
            self.staged.call(
                &[x5, weight.clone(), scales.clone(), indices.clone(), lim],
                &[(&[b, t, 10, 1, 4096], MlxDType::BF16)],
                [(4096 / 32) * 128, slots, 1],
                [128, 1, 1],
                &[],
            )?
        };
        Ok(out.into_iter().next().unwrap())
    }
}

/// Fused MXFP4 g32 routed down-projection (4096 -> 768) and weighted sum over
/// top-10 experts.
pub struct Mxfp4RoutedWeightedSum {
    kernel: MetalKernel,
}

impl Mxfp4RoutedWeightedSum {
    pub fn new(stream: &Stream) -> Result<Self> {
        Ok(Self {
            kernel: MetalKernel::new(
                stream,
                "apxinf_mxfp4_w2_weighted_sum",
                &["h", "weight", "scales", "indices", "scores"],
                &["out"],
                include_str!("../native/mxfp4_w2_weighted_sum.metal"),
                include_str!("../native/mxfp4_common.metal"),
            )?,
        })
    }

    pub fn call(
        &self,
        h: &Array,
        weight: &Array,
        scales: &Array,
        indices: &Array,
        scores: &Array,
    ) -> Result<Array> {
        let [b, t, 10, 1, 4096] = *h.shape() else {
            return Err(Error::Contract(
                "MXFP4 routed W2 expects h shape [B, T, 10, 1, 4096]",
            ));
        };
        let tokens = b
            .checked_mul(t)
            .ok_or(Error::Contract("MXFP4 routed W2 token count overflow"))?;
        if tokens == 0 || tokens > 16 {
            return Err(Error::Contract("MXFP4 routed W2 supports 1..=16 tokens"));
        }
        let [experts, 768, 512] = *weight.shape() else {
            return Err(Error::Contract(
                "MXFP4 routed W2 expects weight shape [E, 768, 512]",
            ));
        };
        if h.dtype() != MlxDType::BF16
            || weight.dtype() != MlxDType::U32
            || scales.shape() != [experts, 768, 128]
            || scales.dtype() != MlxDType::U8
            || indices.shape() != [b, t, 10]
            || indices.dtype() != MlxDType::U32
            || scores.shape() != [b, t, 10]
            || scores.dtype() != MlxDType::F32
        {
            return Err(Error::Contract(
                "MXFP4 routed W2 operand shape or dtype mismatch",
            ));
        }

        // SAFETY: grid is `((768 / 2) * 160, tokens, 1)` with threadgroup `(160, 1, 1)`.
        // Five simdgroups cover 2 expert slots each (`10` total), reading `g < 128`
        // groups (`4096` BF16) and writing `2` rows per threadgroup (`768` total).
        let out = unsafe {
            self.kernel.call(
                &[
                    h.clone(),
                    weight.clone(),
                    scales.clone(),
                    indices.clone(),
                    scores.clone(),
                ],
                &[(&[b, t, 768], MlxDType::BF16)],
                [(768 / 2) * 160, tokens, 1],
                [160, 1, 1],
                &[],
            )?
        };
        Ok(out.into_iter().next().unwrap())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::QuantMode;

    #[test]
    #[ignore = "requires shared Metal qualification lock"]
    fn mxfp4_direct_w1_matches_staged_bit_for_bit_and_w2_matches_gather_qmm() {
        let stream = Stream::metal(0).unwrap();
        let w1_kernel = Mxfp4RoutedRelu2::new(&stream).unwrap();
        let w2_kernel = Mxfp4RoutedWeightedSum::new(&stream).unwrap();
        let act = ClampedRelu2::new(&stream).unwrap();

        let experts = 12;
        let x = Array::from_f32(
            &stream,
            &[1, 1, 768],
            &(0..768)
                .map(|i| (((i * 17) % 61) as f32 - 30.0) * 0.03)
                .collect::<Vec<_>>(),
        )
        .unwrap()
        .cast(MlxDType::BF16)
        .unwrap();
        let w1_dense = Array::from_f32(
            &stream,
            &[experts, 4096, 768],
            &(0..experts * 4096 * 768)
                .map(|i| (((i * 13) % 41) as f32 - 20.0) * 0.005)
                .collect::<Vec<_>>(),
        )
        .unwrap()
        .cast(MlxDType::BF16)
        .unwrap();
        let [w1_q, w1_s] = w1_dense.quantize_mxfp4().unwrap();
        let w2_dense = Array::from_f32(
            &stream,
            &[experts, 768, 4096],
            &(0..experts * 768 * 4096)
                .map(|i| (((i * 11) % 37) as f32 - 18.0) * 0.005)
                .collect::<Vec<_>>(),
        )
        .unwrap()
        .cast(MlxDType::BF16)
        .unwrap();
        let [w2_q, w2_s] = w2_dense.quantize_mxfp4().unwrap();
        let idx_bytes: Vec<u8> = [0u32, 2, 4, 5, 7, 8, 9, 10, 11, 1]
            .iter()
            .flat_map(|v| v.to_ne_bytes())
            .collect();
        let indices = Array::from_bytes(&stream, &[1, 1, 10], MlxDType::U32, &idx_bytes).unwrap();
        let scores = Array::from_f32(&stream, &[1, 1, 10], &[0.316; 10]).unwrap();

        let h_staged = w1_kernel
            .call(&x, &w1_q, &w1_s, &indices, 16.0, false)
            .unwrap();
        let h_direct = w1_kernel
            .call(&x, &w1_q, &w1_s, &indices, 16.0, true)
            .unwrap();
        assert_eq!(h_staged.to_bytes().unwrap(), h_direct.to_bytes().unwrap());

        let y_fused = w2_kernel
            .call(&h_direct, &w2_q, &w2_s, &indices, &scores)
            .unwrap();

        let x5 = x.reshape(&[1, 1, 1, 1, 768]).unwrap();
        let h_ref = act
            .call(
                &x5.gather_qmm(
                    &w1_q,
                    &w1_s,
                    None,
                    None,
                    Some(&indices),
                    true,
                    32,
                    4,
                    QuantMode::Mxfp4,
                    false,
                )
                .unwrap(),
                16.0,
            )
            .unwrap();
        let y_ref = h_ref
            .gather_qmm(
                &w2_q,
                &w2_s,
                None,
                None,
                Some(&indices),
                true,
                32,
                4,
                QuantMode::Mxfp4,
                false,
            )
            .unwrap()
            .reshape(&[1, 1, 10, 768])
            .unwrap()
            .mul(&scores.reshape(&[1, 1, 10, 1]).unwrap().cast(MlxDType::BF16).unwrap())
            .unwrap()
            .sum(&[-2], false)
            .unwrap();

        let max_diff: f32 = y_fused
            .to_f32_vec()
            .unwrap()
            .iter()
            .zip(y_ref.to_f32_vec().unwrap())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f32::max);
        assert!(max_diff <= 0.05, "max diff {max_diff}");
    }
}
