//! Wide-residual stream readout + RMSNorm and retention-discounted stream write kernels.
//! Portions adapted from EngineTailor (MIT) and jundot/omlx 0.8.8 (Apache-2.0); see NOTICE.
use crate::{Array, MetalKernel, MlxDType, Stream, TemplateArg};
use apxinf_core::{Error, Result};

/// Fused wide-residual stream readout and RMSNorm.
///
/// Mixes `S` streams with `T(sigmoid(read_logit))` weights, rounds the mixture
/// to `T`, computes RMSNorm in FP32 with `eps`, and multiplies by `weight`.
/// Supports general `[N, S, D]` (`S <= 8, D <= 4096`) and a specialized single-row
/// `S = 3, D = 3072` BF16 path.
pub struct WideResidualReadRmsNorm {
    general: MetalKernel,
    s3_d3072: MetalKernel,
}

impl WideResidualReadRmsNorm {
    pub fn new(stream: &Stream) -> Result<Self> {
        Ok(Self {
            general: MetalKernel::new(
                stream,
                "apxinf_wide_read_rms_1pass",
                &["streams", "read_logit", "weight", "eps"],
                &["out"],
                include_str!("../native/wide_read_rms_1pass.metal"),
                "",
            )?,
            s3_d3072: MetalKernel::new(
                stream,
                "apxinf_wide_read_rms_s3_d3072",
                &["streams", "read_logit", "weight", "eps"],
                &["out"],
                include_str!("../native/wide_read_rms_s3_d3072.metal"),
                "",
            )?,
        })
    }

    /// Run single-output wide-residual readout + RMSNorm.
    ///
    /// When `specialized` is true and the input is a single BF16 row of shape
    /// `[1, 1, 3, 3072]`, dispatches the unrolled 12-column-per-lane kernel.
    pub fn call(
        &self,
        streams: &Array,
        read_logit: &Array,
        weight: &Array,
        eps: f32,
        specialized: bool,
    ) -> Result<Array> {
        if !eps.is_finite() || eps <= 0.0 {
            return Err(Error::Contract("RMSNorm eps must be finite and positive"));
        }
        let [b, t, s, d] = *streams.shape() else {
            return Err(Error::Contract(
                "wide residual readout expects [B, T, S, D] streams",
            ));
        };
        let dtype = streams.dtype();
        if !matches!(dtype, MlxDType::BF16 | MlxDType::F16)
            || weight.shape() != [d]
            || weight.dtype() != dtype
            || read_logit.shape() != [s]
            || s == 0
            || s > 8
            || d == 0
            || d > 4096
        {
            return Err(Error::Contract(
                "wide residual readout requires BF16/F16 streams with 1..=8 streams and width 1..=4096",
            ));
        }
        let rows = b
            .checked_mul(t)
            .ok_or(Error::Contract("wide residual row count overflow"))?;
        if rows == 0 {
            return Err(Error::Contract("wide residual readout requires non-empty rows"));
        }
        let total = rows
            .checked_mul(s)
            .and_then(|v| v.checked_mul(d))
            .ok_or(Error::Contract("wide residual extent overflow"))?;
        if total > i32::MAX as usize {
            return Err(Error::Contract("wide residual extent exceeds i32"));
        }
        let flat = streams.reshape(&[rows, s, d])?.contiguous()?;
        let logit = read_logit.cast(MlxDType::F32)?.contiguous()?;
        let w = weight.contiguous()?;
        let eps_arr = Array::from_f32(streams.stream(), &[1], &[eps])?;

        if specialized && rows == 1 && s == 3 && d == 3072 && dtype == MlxDType::BF16 {
            // SAFETY: grid and threadgroup are both 256. Each lane accesses
            // 12 columns `tid + k * 256 < 3072` across 3 streams (`3 * 3072`
            // contiguous BF16 elements) and writes `out[col]` for `col < 3072`.
            let out = unsafe {
                self.s3_d3072.call(
                    &[flat, logit, w, eps_arr],
                    &[(&[1, 1, 3072], MlxDType::BF16)],
                    [256, 1, 1],
                    [256, 1, 1],
                    &[("T_IO", TemplateArg::DType(MlxDType::BF16))],
                )?
            };
            return Ok(out.into_iter().next().unwrap());
        }

        // SAFETY: grid is `(256, rows, 1)` with `rows` threadgroups; each lane
        // iterates `col = tid; col < D; col += 256` with at most `ceil(4096/256) = 16`
        // entries matching `m_buf[16]`. All inputs are row-contiguous with validated extents.
        let out = unsafe {
            self.general.call(
                &[flat, logit, w, eps_arr],
                &[(&[rows, d], dtype)],
                [256, rows, 1],
                [256, 1, 1],
                &[("T_IO", TemplateArg::DType(dtype))],
            )?
        };
        out.into_iter().next().unwrap().reshape(&[b, t, d])
    }
}

/// Fused dual wide-residual stream readout and RMSNorm.
///
/// Reads `streams` once per row and emits two independent normalized projections.
pub struct DualWideResidualReadRmsNorm {
    general: MetalKernel,
    s3_d3072: MetalKernel,
}

impl DualWideResidualReadRmsNorm {
    pub fn new(stream: &Stream) -> Result<Self> {
        Ok(Self {
            general: MetalKernel::new(
                stream,
                "apxinf_wide_read2_rms_1pass",
                &[
                    "streams",
                    "read_logit1",
                    "weight1",
                    "read_logit2",
                    "weight2",
                    "eps",
                ],
                &["out1", "out2"],
                include_str!("../native/wide_read2_rms_1pass.metal"),
                "",
            )?,
            s3_d3072: MetalKernel::new(
                stream,
                "apxinf_wide_read2_rms_s3_d3072",
                &[
                    "streams",
                    "read_logit1",
                    "weight1",
                    "read_logit2",
                    "weight2",
                    "eps",
                ],
                &["out1", "out2"],
                include_str!("../native/wide_read2_rms_s3_d3072.metal"),
                "",
            )?,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn call(
        &self,
        streams: &Array,
        read_logit1: &Array,
        weight1: &Array,
        read_logit2: &Array,
        weight2: &Array,
        eps: f32,
        specialized: bool,
    ) -> Result<(Array, Array)> {
        if !eps.is_finite() || eps <= 0.0 {
            return Err(Error::Contract("RMSNorm eps must be finite and positive"));
        }
        let [b, t, s, d] = *streams.shape() else {
            return Err(Error::Contract(
                "dual wide residual readout expects [B, T, S, D] streams",
            ));
        };
        let dtype = streams.dtype();
        if !matches!(dtype, MlxDType::BF16 | MlxDType::F16)
            || weight1.shape() != [d]
            || weight2.shape() != [d]
            || weight1.dtype() != dtype
            || weight2.dtype() != dtype
            || read_logit1.shape() != [s]
            || read_logit2.shape() != [s]
            || s == 0
            || s > 8
            || d == 0
            || d > 4096
        {
            return Err(Error::Contract(
                "dual wide residual readout requires matching BF16/F16 streams (S<=8, D<=4096)",
            ));
        }
        let rows = b
            .checked_mul(t)
            .ok_or(Error::Contract("wide residual row count overflow"))?;
        if rows == 0 {
            return Err(Error::Contract(
                "dual wide residual readout requires non-empty rows",
            ));
        }
        let total = rows
            .checked_mul(s)
            .and_then(|v| v.checked_mul(d))
            .ok_or(Error::Contract("wide residual extent overflow"))?;
        if total > i32::MAX as usize {
            return Err(Error::Contract("wide residual extent exceeds i32"));
        }
        let flat = streams.reshape(&[rows, s, d])?.contiguous()?;
        let l1 = read_logit1.cast(MlxDType::F32)?.contiguous()?;
        let w1 = weight1.contiguous()?;
        let l2 = read_logit2.cast(MlxDType::F32)?.contiguous()?;
        let w2 = weight2.contiguous()?;
        let eps_arr = Array::from_f32(streams.stream(), &[1], &[eps])?;

        if specialized && rows == 1 && s == 3 && d == 3072 && dtype == MlxDType::BF16 {
            // SAFETY: grid and threadgroup are 256. Each lane accesses 12
            // columns `tid + k * 256 < 3072` across 3 streams and writes both
            // 3072-element outputs without overlap.
            let mut out = unsafe {
                self.s3_d3072.call(
                    &[flat, l1, w1, l2, w2, eps_arr],
                    &[
                        (&[1, 1, 3072], MlxDType::BF16),
                        (&[1, 1, 3072], MlxDType::BF16),
                    ],
                    [256, 1, 1],
                    [256, 1, 1],
                    &[("T_IO", TemplateArg::DType(MlxDType::BF16))],
                )?
            };
            let o2 = out.pop().unwrap();
            let o1 = out.pop().unwrap();
            return Ok((o1, o2));
        }

        // SAFETY: grid is `(256, rows, 1)` with validated extents `S <= 8, D <= 4096`;
        // each lane accumulates at most 16 columns into `m1_buf`/`m2_buf`.
        let mut out = unsafe {
            self.general.call(
                &[flat, l1, w1, l2, w2, eps_arr],
                &[(&[rows, d], dtype), (&[rows, d], dtype)],
                [256, rows, 1],
                [256, 1, 1],
                &[("T_IO", TemplateArg::DType(dtype))],
            )?
        };
        let o2 = out.pop().unwrap().reshape(&[b, t, d])?;
        let o1 = out.pop().unwrap().reshape(&[b, t, d])?;
        Ok((o1, o2))
    }
}

/// Fused retention-discounted wide-residual stream write.
///
/// Computes `out[s] = T(streams[s] * (1 - max_forget * sigmoid(-retention_logit[s]))
/// + update * (2 * sigmoid(write_logit[s])))`.
pub struct WideResidualWrite {
    kernel: MetalKernel,
}

impl WideResidualWrite {
    pub fn new(stream: &Stream) -> Result<Self> {
        Ok(Self {
            kernel: MetalKernel::new(
                stream,
                "apxinf_wide_write",
                &[
                    "streams",
                    "update",
                    "write_logit",
                    "retention_logit",
                    "max_forget",
                ],
                &["out"],
                include_str!("../native/wide_write.metal"),
                "",
            )?,
        })
    }

    pub fn call(
        &self,
        streams: &Array,
        update: &Array,
        write_logit: &Array,
        retention_logit: &Array,
        max_forget: f32,
    ) -> Result<Array> {
        if !max_forget.is_finite() {
            return Err(Error::Contract("wide write max_forget must be finite"));
        }
        let [b, t, s, d] = *streams.shape() else {
            return Err(Error::Contract(
                "wide residual write expects [B, T, S, D] streams",
            ));
        };
        let dtype = streams.dtype();
        if !matches!(dtype, MlxDType::BF16 | MlxDType::F16)
            || update.shape() != [b, t, d]
            || update.dtype() != dtype
            || write_logit.shape() != [s]
            || retention_logit.shape() != [s]
            || s == 0
            || d == 0
        {
            return Err(Error::Contract(
                "wide residual write shape or dtype mismatch",
            ));
        }
        let rows = b
            .checked_mul(t)
            .ok_or(Error::Contract("wide residual write row overflow"))?;
        if rows == 0 {
            return Err(Error::Contract("wide residual write requires non-empty rows"));
        }
        let total = rows
            .checked_mul(s)
            .and_then(|v| v.checked_mul(d))
            .ok_or(Error::Contract("wide residual write extent overflow"))?;
        if total > i32::MAX as usize {
            return Err(Error::Contract("wide residual write extent exceeds i32"));
        }
        let flat_s = streams.reshape(&[rows, s, d])?.contiguous()?;
        let flat_u = update.reshape(&[rows, d])?.contiguous()?;
        let wl = write_logit.cast(MlxDType::F32)?.contiguous()?;
        let rl = retention_logit.cast(MlxDType::F32)?.contiguous()?;
        let mf = Array::from_f32(streams.stream(), &[1], &[max_forget])?;
        let tg_x = d.min(256);
        let grid_x = d.div_ceil(tg_x) * tg_x;

        // SAFETY: shader returns early when `row >= N || col >= D`. All reads
        // and writes stay within `rows * S * D` and `rows * D`.
        let out = unsafe {
            self.kernel.call(
                &[flat_s, flat_u, wl, rl, mf],
                &[(&[rows, s, d], dtype)],
                [grid_x, rows, 1],
                [tg_x, 1, 1],
                &[("T_IO", TemplateArg::DType(dtype))],
            )?
        };
        out.into_iter().next().unwrap().reshape(&[b, t, s, d])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires shared Metal qualification lock"]
    fn wide_read_and_dual_match_specialized_and_reference() {
        let stream = Stream::metal(0).unwrap();
        let read = WideResidualReadRmsNorm::new(&stream).unwrap();
        let dual = DualWideResidualReadRmsNorm::new(&stream).unwrap();
        let write = WideResidualWrite::new(&stream).unwrap();

        let d = 3072;
        let s = 3;
        let s_vals: Vec<f32> = (0..s * d)
            .map(|i| (((i * 37) % 101) as f32 - 50.0) * 0.02)
            .collect();
        let streams = Array::from_f32(&stream, &[1, 1, s, d], &s_vals)
            .unwrap()
            .cast(MlxDType::BF16)
            .unwrap();
        let l1 = Array::from_f32(&stream, &[3], &[-0.3, 0.5, 1.1]).unwrap();
        let l2 = Array::from_f32(&stream, &[3], &[0.8, -0.4, 0.2]).unwrap();
        let w1 = Array::from_f32(
            &stream,
            &[d],
            &(0..d).map(|i| 0.5 + (i % 13) as f32 * 0.05).collect::<Vec<_>>(),
        )
        .unwrap()
        .cast(MlxDType::BF16)
        .unwrap();
        let w2 = Array::from_f32(
            &stream,
            &[d],
            &(0..d).map(|i| 1.2 - (i % 11) as f32 * 0.04).collect::<Vec<_>>(),
        )
        .unwrap()
        .cast(MlxDType::BF16)
        .unwrap();

        let gen1 = read.call(&streams, &l1, &w1, 1e-5, false).unwrap();
        let spec1 = read.call(&streams, &l1, &w1, 1e-5, true).unwrap();
        assert_eq!(gen1.to_bytes().unwrap(), spec1.to_bytes().unwrap());

        let (dg1, dg2) = dual.call(&streams, &l1, &w1, &l2, &w2, 1e-5, false).unwrap();
        let (ds1, ds2) = dual.call(&streams, &l1, &w1, &l2, &w2, 1e-5, true).unwrap();
        assert_eq!(dg1.to_bytes().unwrap(), ds1.to_bytes().unwrap());
        assert_eq!(dg2.to_bytes().unwrap(), ds2.to_bytes().unwrap());
        assert_eq!(dg1.to_bytes().unwrap(), spec1.to_bytes().unwrap());

        let wl = Array::from_f32(&stream, &[3], &[0.1, -0.2, 0.4]).unwrap();
        let rl = Array::from_f32(&stream, &[3], &[0.3, 0.7, -0.5]).unwrap();
        let written = write.call(&streams, &spec1, &wl, &rl, 0.1).unwrap();
        let ww = wl.sigmoid().unwrap().mul(&Array::scalar(&stream, 2.0, MlxDType::F32).unwrap()).unwrap().reshape(&[1, 1, 3, 1]).unwrap();
        let ret = Array::scalar(&stream, 1.0, MlxDType::F32)
            .unwrap()
            .sub(&rl.neg().unwrap().sigmoid().unwrap().mul(&Array::scalar(&stream, 0.1, MlxDType::F32).unwrap()).unwrap())
            .unwrap()
            .reshape(&[1, 1, 3, 1])
            .unwrap();
        let expected = streams
            .cast(MlxDType::F32)
            .unwrap()
            .mul(&ret)
            .unwrap()
            .add(&spec1.cast(MlxDType::F32).unwrap().reshape(&[1, 1, 1, d]).unwrap().mul(&ww).unwrap())
            .unwrap()
            .cast(MlxDType::BF16)
            .unwrap();
        let diff: f32 = written
            .to_f32_vec()
            .unwrap()
            .iter()
            .zip(expected.to_f32_vec().unwrap())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f32::max);
        assert!(diff <= 0.02, "max diff {diff}");
    }
}
