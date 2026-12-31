//! Gated DeltaProduct (GDP) linear-attention recurrence and grouped gated RMSNorm kernels.
//! Portions adapted from EngineTailor (MIT), jundot/omlx 0.8.8 (Apache-2.0),
//! qhy991/metalinfer (Apache-2.0), and MLX-VLM 0.7.4 (MIT); see NOTICE.
use crate::{Array, MetalKernel, MlxDType, Stream, TemplateArg};
use apxinf_core::{Error, Result};

/// Gated DeltaProduct recurrence on Metal.
///
/// Updates an FP32 state `[B, HV, DV, DK]` over `T` steps with scalar decay `g`
/// and `H_STEPS` sequential rank-1 Householder updates, then reads out `y [B, T, HV, DV]`.
/// Includes a row-paired `float2` specialization for cached single-token decode
/// (`B = 1, T = 1, DK = 128, DV = 64, H_STEPS = 3`).
pub struct GatedDeltaProductRecurrence {
    general: MetalKernel,
    two_rows_k128_v64: MetalKernel,
}

impl GatedDeltaProductRecurrence {
    pub fn new(stream: &Stream) -> Result<Self> {
        Ok(Self {
            general: MetalKernel::new(
                stream,
                "apxinf_gdp_recurrence_8lane",
                &["q", "k", "v", "g", "beta", "state_in"],
                &["y", "state_out"],
                include_str!("../native/gdp_recurrence.metal"),
                "",
            )?,
            two_rows_k128_v64: MetalKernel::new(
                stream,
                "apxinf_gdp_two_rows_k128_v64",
                &["q", "k", "v", "g", "beta", "state_in"],
                &["y", "state_out"],
                include_str!("../native/gdp_two_rows_k128_v64.metal"),
                include_str!("../native/gdp_two_rows_header.metal"),
            )?,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn call(
        &self,
        q: &Array,
        k: &Array,
        v: &Array,
        g: &Array,
        beta: &Array,
        state_in: &Array,
        row_paired: bool,
    ) -> Result<(Array, Array)> {
        let [b, t, hv, dk] = *q.shape() else {
            return Err(Error::Contract("GDP recurrence expects q [B, T, HV, DK]"));
        };
        let [kb, kt, khv, h_steps, kdk] = *k.shape() else {
            return Err(Error::Contract(
                "GDP recurrence expects k [B, T, HV, H_STEPS, DK]",
            ));
        };
        let [vb, vt, vhv, vh_steps, dv] = *v.shape() else {
            return Err(Error::Contract(
                "GDP recurrence expects v [B, T, HV, H_STEPS, DV]",
            ));
        };
        let io_dtype = q.dtype();
        if (kb, kt, khv, kdk) != (b, t, hv, dk)
            || (vb, vt, vhv, vh_steps) != (b, t, hv, h_steps)
            || g.shape() != [b, t, hv]
            || beta.shape() != [b, t, hv, h_steps]
            || state_in.shape() != [b, hv, dv, dk]
            || !matches!(io_dtype, MlxDType::BF16 | MlxDType::F16 | MlxDType::F32)
            || k.dtype() != io_dtype
            || v.dtype() != io_dtype
            || state_in.dtype() != MlxDType::F32
            || b == 0
            || t == 0
            || hv == 0
            || h_steps == 0
            || dk == 0
            || dk % 32 != 0
            || dv == 0
            || dv % 4 != 0
        {
            return Err(Error::Contract(
                "GDP recurrence shape, alignment, or dtype mismatch",
            ));
        }

        let qc = q.contiguous()?;
        let kc = k.contiguous()?;
        let vc = v.contiguous()?;
        let gc = g.cast(MlxDType::F32)?.contiguous()?;
        let bc = beta.cast(MlxDType::F32)?.contiguous()?;
        let sc = state_in.contiguous()?;

        if row_paired && b == 1 && t == 1 && dk == 128 && dv == 64 && h_steps == 3 {
            // SAFETY: grid is `(32, 8, hv)` with threadgroup `(32, 1, 1)`.
            // Each threadgroup processes 4 pairs (8 rows) across `dv / 8 = 8`
            // y-blocks, covering all 64 value rows per head. Every 8-lane team
            // indexes `4 * lane + 32 * (i/4) + (i%4) < 128` for `i < 16`.
            let mut out = unsafe {
                self.two_rows_k128_v64.call(
                    &[qc, kc, vc, gc, bc, sc],
                    &[(&[1, 1, hv, 64], io_dtype), (&[1, hv, 64, 128], MlxDType::F32)],
                    [32, 8, hv],
                    [32, 1, 1],
                    &[("T_IO", TemplateArg::DType(io_dtype))],
                )?
            };
            let state_out = out.pop().unwrap();
            let y = out.pop().unwrap();
            return Ok((y, state_out));
        }

        let k_chunks = dk / 32;
        let k_per_lane = dk / 8;
        let bh = b
            .checked_mul(hv)
            .ok_or(Error::Contract("GDP batch*heads overflow"))?;
        // SAFETY: grid is `(32, dv / 4, b * hv)` with threadgroup `(32, 1, 1)`.
        // Each 8-lane group handles one value row `v_row < dv` and `k_chunks`
        // 32-element chunks covering `dk`. All inputs are row-contiguous.
        let mut out = unsafe {
            self.general.call(
                &[qc, kc, vc, gc, bc, sc],
                &[(&[b, t, hv, dv], io_dtype), (&[b, hv, dv, dk], MlxDType::F32)],
                [32, dv / 4, bh],
                [32, 1, 1],
                &[
                    ("T_IO", TemplateArg::DType(io_dtype)),
                    ("DV", TemplateArg::Int(dv as i32)),
                    ("DK", TemplateArg::Int(dk as i32)),
                    ("H_STEPS", TemplateArg::Int(h_steps as i32)),
                    ("K_PER_LANE", TemplateArg::Int(k_per_lane as i32)),
                    ("K_CHUNKS", TemplateArg::Int(k_chunks as i32)),
                ],
            )?
        };
        let state_out = out.pop().unwrap();
        let y = out.pop().unwrap();
        Ok((y, state_out))
    }
}

/// Fused grouped RMSNorm with SiLU gating before normalization (group size 64):
/// `rms_norm(x * silu(gate), group_size=64, eps) * weight`.
pub struct GatedRmsNorm64 {
    kernel: MetalKernel,
}

impl GatedRmsNorm64 {
    pub fn new(stream: &Stream) -> Result<Self> {
        Ok(Self {
            kernel: MetalKernel::new(
                stream,
                "apxinf_rms_norm_gated_64",
                &["x", "gate", "weight", "eps"],
                &["out"],
                include_str!("../native/rms_norm_gated_64.metal"),
                "",
            )?,
        })
    }

    pub fn call(&self, x: &Array, gate: &Array, weight: &Array, eps: f32) -> Result<Array> {
        if !eps.is_finite() || eps <= 0.0 {
            return Err(Error::Contract("gated RMSNorm eps must be finite and positive"));
        }
        let shape = x.shape().to_vec();
        let Some(&dim) = shape.last() else {
            return Err(Error::Contract("gated RMSNorm requires non-scalar input"));
        };
        let dtype = x.dtype();
        if gate.shape() != shape.as_slice()
            || gate.dtype() != dtype
            || weight.shape() != [dim]
            || weight.dtype() != dtype
            || !matches!(dtype, MlxDType::BF16 | MlxDType::F16)
            || dim == 0
            || dim % 64 != 0
        {
            return Err(Error::Contract(
                "gated RMSNorm requires matching BF16/F16 tensors with last axis divisible by 64",
            ));
        }
        let num_groups = dim / 64;
        let num_rows = x.numel() / dim;
        if num_rows == 0 || x.numel() > i32::MAX as usize {
            return Err(Error::Contract("gated RMSNorm extent invalid"));
        }
        let x3 = x.reshape(&[num_rows, num_groups, 64])?.contiguous()?;
        let g3 = gate.reshape(&[num_rows, num_groups, 64])?.contiguous()?;
        let w = weight.contiguous()?;
        let eps_arr = Array::from_f32(x.stream(), &[1], &[eps])?;
        let tg_y = num_groups.min(4);
        let grid_y = num_groups.div_ceil(tg_y) * tg_y;

        // SAFETY: shader guards `row >= N || g >= G`; each 32-lane simdgroup
        // reads and writes elements `lane` and `lane + 32` of one 64-element group.
        let out = unsafe {
            self.kernel.call(
                &[x3, g3, w, eps_arr],
                &[(&[num_rows, num_groups, 64], dtype)],
                [32, grid_y, num_rows],
                [32, tg_y, 1],
                &[("T_IO", TemplateArg::DType(dtype))],
            )?
        };
        out.into_iter().next().unwrap().reshape(&shape)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires shared Metal qualification lock"]
    fn gdp_two_rows_matches_general_kernel() {
        let stream = Stream::metal(0).unwrap();
        let gdp = GatedDeltaProductRecurrence::new(&stream).unwrap();
        let hv = 24;
        let dk = 128;
        let dv = 64;
        let q = Array::from_f32(
            &stream,
            &[1, 1, hv, dk],
            &(0..hv * dk)
                .map(|i| (((i * 19) % 89) as f32 - 44.0) * 0.02)
                .collect::<Vec<_>>(),
        )
        .unwrap()
        .cast(MlxDType::BF16)
        .unwrap();
        let k = Array::from_f32(
            &stream,
            &[1, 1, hv, 3, dk],
            &(0..hv * 3 * dk)
                .map(|i| (((i * 23) % 97) as f32 - 48.0) * 0.02)
                .collect::<Vec<_>>(),
        )
        .unwrap()
        .cast(MlxDType::BF16)
        .unwrap();
        let v = Array::from_f32(
            &stream,
            &[1, 1, hv, 3, dv],
            &(0..hv * 3 * dv)
                .map(|i| (((i * 31) % 79) as f32 - 39.0) * 0.02)
                .collect::<Vec<_>>(),
        )
        .unwrap()
        .cast(MlxDType::BF16)
        .unwrap();
        let g = Array::from_f32(&stream, &[1, 1, hv], &vec![0.92; hv]).unwrap();
        let beta = Array::from_f32(&stream, &[1, 1, hv, 3], &vec![0.35; hv * 3]).unwrap();
        let state = Array::from_f32(
            &stream,
            &[1, hv, dv, dk],
            &(0..hv * dv * dk)
                .map(|i| (((i * 13) % 67) as f32 - 33.0) * 0.005)
                .collect::<Vec<_>>(),
        )
        .unwrap();

        let (y_gen, s_gen) = gdp.call(&q, &k, &v, &g, &beta, &state, false).unwrap();
        let (y_pair, s_pair) = gdp.call(&q, &k, &v, &g, &beta, &state, true).unwrap();
        assert_eq!(y_gen.to_bytes().unwrap(), y_pair.to_bytes().unwrap());
        let max_state_diff: f32 = s_gen
            .to_f32_vec()
            .unwrap()
            .iter()
            .zip(s_pair.to_f32_vec().unwrap())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f32::max);
        assert!(max_state_diff <= 1e-6, "max state diff {max_state_diff}");
    }
}
