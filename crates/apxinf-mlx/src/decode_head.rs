//! Affine 8-bit g64 FP32-output decode head and NoPE lightning indexer score kernels.
//! Portions adapted from jundot/omlx 0.8.8 (Apache-2.0); see NOTICE.
use crate::{Array, MetalKernel, MlxDType, Stream, TemplateArg};
use apxinf_core::{Error, Result};

/// Projects `1..=10` FP32 rows through an affine 8-bit g64 quantized head with
/// BF16 scales/biases and FP32 accumulation.
pub struct Affine8DecodeHead {
    m1: MetalKernel,
    multi: MetalKernel,
}

impl Affine8DecodeHead {
    pub fn new(stream: &Stream) -> Result<Self> {
        Ok(Self {
            m1: MetalKernel::new(
                stream,
                "apxinf_affine8_head_m1",
                &["x", "weight", "scales", "biases"],
                &["out"],
                include_str!("../native/affine8_decode_head_m1.metal"),
                "",
            )?,
            multi: MetalKernel::new(
                stream,
                "apxinf_affine8_head_multi",
                &["x", "weight", "scales", "biases"],
                &["out"],
                include_str!("../native/affine8_decode_head_multi.metal"),
                "",
            )?,
        })
    }

    pub fn call(
        &self,
        x: &Array,
        weight: &Array,
        scales: &Array,
        biases: &Array,
    ) -> Result<Array> {
        let [b, t, hidden] = *x.shape() else {
            return Err(Error::Contract(
                "affine8 decode head expects x shape [B, T, K]",
            ));
        };
        let rows = b
            .checked_mul(t)
            .ok_or(Error::Contract("affine8 decode head row overflow"))?;
        let [vocab, packed_k] = *weight.shape() else {
            return Err(Error::Contract(
                "affine8 decode head expects weight shape [V, K/4]",
            ));
        };
        if x.dtype() != MlxDType::F32
            || rows == 0
            || rows > 10
            || hidden == 0
            || hidden % 512 != 0
            || vocab == 0
            || vocab % 8 != 0
            || packed_k != hidden / 4
            || weight.dtype() != MlxDType::U32
            || scales.shape() != [vocab, hidden / 64]
            || biases.shape() != [vocab, hidden / 64]
            || scales.dtype() != MlxDType::BF16
            || biases.dtype() != MlxDType::BF16
        {
            return Err(Error::Contract(
                "affine8 decode head operand shape or dtype mismatch",
            ));
        }

        let x_flat = x.reshape(&[1, rows, hidden])?.contiguous()?;
        let grid_x = ((vocab / 2) * 32).div_ceil(128) * 128;

        let out = if rows == 1 {
            // SAFETY: shader guards `base >= vocab`. `vocab % 8 == 0` ensures
            // `base + 1 < vocab` whenever `base < vocab`. `hidden % 512 == 0`
            // guarantees `P_END = K / 16` and `N_GRP = K / 64` are exact.
            unsafe {
                self.m1.call(
                    &[x_flat, weight.clone(), scales.clone(), biases.clone()],
                    &[(&[1, 1, vocab], MlxDType::F32)],
                    [grid_x, 1, 1],
                    [128, 1, 1],
                    &[("K", TemplateArg::Int(hidden as i32))],
                )?
            }
        } else {
            // SAFETY: shader guards `base >= vocab`, `rows in 2..=10`, and all
            // packed/scale extents match `K / 8` and `K / 64`.
            unsafe {
                self.multi.call(
                    &[x_flat, weight.clone(), scales.clone(), biases.clone()],
                    &[(&[1, rows, vocab], MlxDType::F32)],
                    [grid_x, 1, 1],
                    [128, 1, 1],
                    &[
                        ("M", TemplateArg::Int(rows as i32)),
                        ("K", TemplateArg::Int(hidden as i32)),
                    ],
                )?
            }
        };
        out.into_iter().next().unwrap().reshape(&[b, t, vocab])
    }
}

/// Fused NoPE lightning indexer score kernel for `H` in `{4, 8}` heads of dimension 128.
pub struct NopeIndexerScoresD128 {
    kernel: MetalKernel,
}

impl NopeIndexerScoresD128 {
    pub fn new(stream: &Stream) -> Result<Self> {
        Ok(Self {
            kernel: MetalKernel::new(
                stream,
                "apxinf_nope_indexer_scores_d128",
                &["q", "k", "w", "q_offset", "sentinel"],
                &["out"],
                include_str!("../native/nope_indexer_scores_d128.metal"),
                "",
            )?,
        })
    }

    pub fn call(
        &self,
        q: &Array,
        k: &Array,
        w: &Array,
        q_offset: usize,
        out_dtype: MlxDType,
        sentinel: f32,
    ) -> Result<Array> {
        let [b, l, h, 128] = *q.shape() else {
            return Err(Error::Contract(
                "NoPE indexer scores expect q shape [B, L, H, 128]",
            ));
        };
        let [kb, 1, kv_len, 128] = *k.shape() else {
            return Err(Error::Contract(
                "NoPE indexer scores expect k shape [B, 1, KV, 128]",
            ));
        };
        let dtype = q.dtype();
        if kb != b
            || !matches!(h, 4 | 8)
            || !matches!(dtype, MlxDType::BF16 | MlxDType::F16)
            || k.dtype() != dtype
            || w.shape() != [b, l, h]
            || !matches!(out_dtype, MlxDType::F32 | MlxDType::BF16 | MlxDType::F16)
            || b == 0
            || l == 0
            || kv_len == 0
        {
            return Err(Error::Contract(
                "NoPE indexer scores operand shape or dtype mismatch",
            ));
        }
        let bl = b
            .checked_mul(l)
            .ok_or(Error::Contract("NoPE indexer B*L overflow"))?;
        let n_tiles = kv_len.div_ceil(16);
        let q_off = Array::from_i32(q.stream(), &[1], &[q_offset as i32])?;
        let sent = Array::from_f32(q.stream(), &[1], &[sentinel])?;

        // SAFETY: grid is `(32, ceil(kv_len/16), B * L)` with threadgroup
        // `(32, 1, 1)`. Every thread checks `bl >= B * L` and `kp < kv_len`,
        // reading 4 contiguous elements at `lane * 4 < 128`.
        let out = unsafe {
            self.kernel.call(
                &[
                    q.contiguous()?,
                    k.reshape(&[b, kv_len, 128])?.contiguous()?,
                    w.cast(MlxDType::F32)?.contiguous()?,
                    q_off,
                    sent,
                ],
                &[(&[b, l, kv_len], out_dtype)],
                [32, n_tiles, bl],
                [32, 1, 1],
                &[
                    ("T_IO", TemplateArg::DType(dtype)),
                    ("T_OUT", TemplateArg::DType(out_dtype)),
                    ("H", TemplateArg::Int(h as i32)),
                ],
            )?
        };
        Ok(out.into_iter().next().unwrap())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires shared Metal qualification lock"]
    fn affine8_decode_head_matches_quantized_matmul() {
        let stream = Stream::metal(0).unwrap();
        let head = Affine8DecodeHead::new(&stream).unwrap();
        let k = 512;
        let v = 128;
        let w = Array::from_f32(
            &stream,
            &[v, k],
            &(0..v * k)
                .map(|i| (((i * 23) % 73) as f32 - 36.0) * 0.01)
                .collect::<Vec<_>>(),
        )
        .unwrap()
        .cast(MlxDType::BF16)
        .unwrap();
        let [wq, sc, bi] = w.quantize(64, 8).unwrap();
        let x = Array::from_f32(
            &stream,
            &[1, 1, k],
            &(0..k)
                .map(|i| (((i * 19) % 53) as f32 - 26.0) * 0.02)
                .collect::<Vec<_>>(),
        )
        .unwrap();

        let fast = head.call(&x, &wq, &sc, &bi).unwrap();
        let reference = x.quantized_matmul(&wq, &sc, &bi, true, 64, 8).unwrap();
        let diff: f32 = fast
            .to_f32_vec()
            .unwrap()
            .iter()
            .zip(reference.to_f32_vec().unwrap())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f32::max);
        assert!(diff <= 1e-4, "max diff {diff}");
    }
}
