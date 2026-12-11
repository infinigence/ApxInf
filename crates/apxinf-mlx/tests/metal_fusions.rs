#![cfg(all(feature = "native", target_os = "macos", target_arch = "aarch64"))]
use apxinf_core::Result;
use apxinf_mlx::fusions::{
    GdnConvSplit, MropeHalfSplitRope, NormRounding, PackedResidualRmsNorm, QkNormRope,
    ResidualRmsNorm, RmsNormScale,
};
use apxinf_mlx::{Array, MlxDType as D, Stream};

#[test]
#[ignore = "requires shared Metal qualification lock"]
fn qk_norm_rope_respects_heads_rotation_and_rejects_bad_geometry() -> Result<()> {
    let s = Stream::metal(0)?;
    let kernel = QkNormRope::new(&s)?;
    let q = Array::from_f32(&s, &[1, 1, 16, 128], &vec![3.; 16 * 128])?.cast(D::BF16)?;
    let k = Array::from_f32(&s, &[1, 1, 8, 128], &vec![4.; 8 * 128])?.cast(D::BF16)?;
    let weights: Vec<f32> = (0..128).map(|i| if i < 64 { 0.5 } else { 2. }).collect();
    let qw = Array::from_f32(&s, &[128], &weights)?;
    let kw = Array::from_f32(&s, &[128], &vec![1.; 128])?;
    let cos = Array::zeros(&s, &[1, 1, 1, 128], D::BF16)?;
    let sin = Array::from_f32(&s, &[128], &vec![1.; 128])?.cast(D::BF16)?;
    let (qo, ko) = kernel.call(&q, &k, &qw, &kw, &cos, &sin)?;
    assert_eq!(qo.shape(), [1, 16, 1, 128]);
    assert_eq!(ko.shape(), [1, 8, 1, 128]);
    for row in qo.to_f32_vec()?.chunks_exact(128) {
        assert_eq!(&row[..64], &[-2.; 64]);
        assert_eq!(&row[64..], &[0.5; 64]);
    }
    for row in ko.to_f32_vec()?.chunks_exact(128) {
        assert_eq!(&row[..64], &[-1.; 64]);
        assert_eq!(&row[64..], &[1.; 64]);
    }
    assert!(kernel
        .call(&q.reshape(&[1, 16, 1, 128])?, &k, &qw, &kw, &cos, &sin)
        .is_err());
    assert!(kernel
        .call(&q, &k, &qw.cast(D::BF16)?, &kw, &cos, &sin)
        .is_err());
    Ok(())
}

#[test]
#[ignore = "requires shared Metal qualification lock"]
fn residual_norm_returns_both_owned_bf16_consumers() -> Result<()> {
    let s = Stream::metal(0)?;
    let kernel = ResidualRmsNorm::new(&s, 2048, 1e-6, NormRounding::BeforeWeight)?;
    let x = Array::from_f32(&s, &[1, 1, 2048], &vec![1.; 2048])?.cast(D::BF16)?;
    let weight = Array::from_f32(&s, &[2048], &vec![2.; 2048])?.cast(D::BF16)?;
    let (sum, norm) = kernel.call(&x, &x, &weight)?;
    drop(kernel);
    assert_eq!(sum.shape(), [1, 1, 2048]);
    assert_eq!(norm.shape(), [1, 1, 2048]);
    assert_eq!(sum.to_f32_vec()?, vec![2.; 2048]);
    assert_eq!(norm.to_f32_vec()?, vec![2.; 2048]);
    assert_eq!(x.to_f32_vec()?, vec![1.; 2048]);
    assert!(ResidualRmsNorm::new(&s, 2048, f32::NAN, NormRounding::BeforeWeight).is_err());
    Ok(())
}

#[test]
#[ignore = "requires shared Metal qualification lock"]
fn residual_norm_keeps_epsilon_per_kernel_instance() -> Result<()> {
    let s = Stream::metal(0)?;
    let x = Array::from_f32(&s, &[1, 1, 2048], &vec![0.5; 2048])?.cast(D::BF16)?;
    let weight = Array::from_f32(&s, &[2048], &vec![1.; 2048])?.cast(D::BF16)?;
    let small = ResidualRmsNorm::new(&s, 2048, 1e-6, NormRounding::BeforeWeight)?;
    let large = ResidualRmsNorm::new(&s, 2048, 3., NormRounding::BeforeWeight)?;
    for (kernel, expected) in [(&small, 1.), (&large, 0.5), (&small, 1.)] {
        let (sum, norm) = kernel.call(&x, &x, &weight)?;
        assert_eq!(sum.to_f32_vec()?, vec![1.; 2048]);
        assert_eq!(norm.to_f32_vec()?, vec![expected; 2048]);
    }
    Ok(())
}

fn residual_inputs(s: &Stream, rows: usize, width: usize) -> Result<(Array, Array)> {
    let n = rows * width;
    let x = Array::from_f32(s, &[1, rows, width], &data(n, 37, 0.21))?.cast(D::BF16)?;
    let delta = Array::from_f32(s, &[1, rows, width], &data(n, 23, 0.093))?.cast(D::BF16)?;
    Ok((x, delta))
}

fn norm_weight(s: &Stream, width: usize, dtype: D) -> Result<Array> {
    let values: Vec<f32> = (0..width)
        .map(|i| 0.75 + ((i * 13 + 5) % 41) as f32 / 37.)
        .collect();
    Array::from_f32(s, &[width], &values)?.cast(dtype)
}

#[test]
#[ignore = "requires shared Metal qualification lock"]
fn residual_norm_before_weight_equals_native_weighted_rms_norm() -> Result<()> {
    let s = Stream::metal(0)?;
    for width in [8, 1024, 2048] {
        let kernel = ResidualRmsNorm::new(&s, width, 1e-6, NormRounding::BeforeWeight)?;
        let after = ResidualRmsNorm::new(&s, width, 1e-6, NormRounding::AfterWeight)?;
        let weight = norm_weight(&s, width, D::BF16)?;
        for rows in [1, 3] {
            let (x, delta) = residual_inputs(&s, rows, width)?;
            let (sum, norm) = kernel.call(&x, &delta, &weight)?;
            let expected_sum = x.add(&delta)?;
            assert_eq!(sum.to_f32_vec()?, expected_sum.to_f32_vec()?);
            let native = expected_sum.fast_rms_norm(&weight, 1e-6)?.to_f32_vec()?;
            assert_eq!(norm.to_f32_vec()?, native, "width {width} rows {rows}");
            // These inputs separate the two contracts: rounding once after
            // the weight multiply does not reproduce the native result.
            let once = after.call(&x, &delta, &weight)?.1.to_f32_vec()?;
            assert_ne!(once, native, "width {width} rows {rows}");
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires shared Metal qualification lock"]
fn residual_norm_after_weight_equals_ordered_f32_norm() -> Result<()> {
    let s = Stream::metal(0)?;
    let epsilon = 1e-6;
    for width in [8, 1024] {
        let kernel = ResidualRmsNorm::new(&s, width, epsilon, NormRounding::AfterWeight)?;
        // One instance serves both weight dtypes.
        for (dtype, rows) in [(D::BF16, 1), (D::F32, 1), (D::F32, 3)] {
            let weight = norm_weight(&s, width, dtype)?;
            let (x, delta) = residual_inputs(&s, rows, width)?;
            let (sum, norm) = kernel.call(&x, &delta, &weight)?;
            let expected_sum = x.add(&delta)?;
            assert_eq!(sum.to_f32_vec()?, expected_sum.to_f32_vec()?);
            let f = expected_sum.cast(D::F32)?;
            let reciprocal = f
                .mul(&f)?
                .mean(&[-1], true)?
                .add(&Array::scalar(&s, epsilon, D::F32)?)?
                .rsqrt()?;
            let ordered = f.mul(&reciprocal)?.mul(&weight)?.cast(D::BF16)?;
            assert_eq!(
                norm.to_f32_vec()?,
                ordered.to_f32_vec()?,
                "width {width} rows {rows} {dtype:?} weight"
            );
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires shared Metal qualification lock"]
fn residual_norm_rows_match_single_row_calls_and_reject_bad_geometry() -> Result<()> {
    let s = Stream::metal(0)?;
    let width = 2048;
    let kernel = ResidualRmsNorm::new(&s, width, 1e-6, NormRounding::BeforeWeight)?;
    let weight = norm_weight(&s, width, D::BF16)?;
    let (x, delta) = residual_inputs(&s, 5, width)?;
    let (sum, norm) = kernel.call(&x, &delta, &weight)?;
    assert_eq!(
        (sum.shape(), norm.shape()),
        (&[1, 5, width][..], &[1, 5, width][..])
    );
    let (sums, norms) = (sum.to_f32_vec()?, norm.to_f32_vec()?);
    for row in 0..5 {
        let (one_sum, one_norm) = kernel.call(
            &x.slice_axis(1, row, row + 1)?,
            &delta.slice_axis(1, row, row + 1)?,
            &weight,
        )?;
        let columns = row * width..(row + 1) * width;
        assert_eq!(one_sum.to_f32_vec()?, sums[columns.clone()]);
        assert_eq!(one_norm.to_f32_vec()?, norms[columns]);
    }
    assert!(kernel
        .call(&x, &delta.slice_axis(1, 0, 4)?, &weight)
        .is_err());
    assert!(kernel.call(&x, &delta, &weight.cast(D::F16)?).is_err());
    assert!(kernel.call(&x.cast(D::F32)?, &delta, &weight).is_err());
    assert!(kernel
        .call(&x.reshape(&[5, width])?, &delta, &weight)
        .is_err());
    let narrow = ResidualRmsNorm::new(&s, 1024, 1e-6, NormRounding::BeforeWeight)?;
    assert!(narrow.call(&x, &delta, &weight).is_err());
    assert!(ResidualRmsNorm::new(&s, 0, 1e-6, NormRounding::AfterWeight).is_err());
    assert!(ResidualRmsNorm::new(
        &s,
        ResidualRmsNorm::MAX_WIDTH + 1,
        1e-6,
        NormRounding::AfterWeight
    )
    .is_err());
    Ok(())
}

fn data(n: usize, period: usize, scale: f32) -> Vec<f32> {
    (0..n)
        .map(|i| ((i * 7 + 3) % period) as f32 * scale - (period as f32 * scale / 2.))
        .collect()
}

fn assert_within(actual: &[f32], expected: &[f32], relative: f32, absolute: f32) {
    assert_eq!(actual.len(), expected.len());
    for (i, (a, e)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (a - e).abs() <= relative * e.abs() + absolute,
            "{i}: {a} vs {e}"
        );
    }
}

#[test]
#[ignore = "requires shared Metal qualification lock"]
fn q4_transpose_decode_matches_mlx_dequantize_in_both_arithmetics() -> Result<()> {
    use apxinf_mlx::fusions::{Q4DecodeArithmetic, Q4TransposeDecode};
    let s = Stream::metal(0)?;
    let (rows, k) = (96, 128);
    let w = Array::from_f32(&s, &[rows, k], &data(rows * k, 29, 0.0625))?.cast(D::BF16)?;
    let [qw, scales, biases] = w.quantize(64, 4)?;
    for (arithmetic, reference) in [
        (
            Q4DecodeArithmetic::F16,
            qw.dequantize(&scales.cast(D::F16)?, &biases.cast(D::F16)?, 64, 4)?,
        ),
        (
            Q4DecodeArithmetic::Bf16,
            qw.dequantize(&scales, &biases, 64, 4)?.cast(D::F16)?,
        ),
    ] {
        let decode = Q4TransposeDecode::new(&s, arithmetic)?;
        let full = decode.call(&qw, &scales, &biases, 0, rows)?;
        assert_eq!((full.shape(), full.dtype()), (&[k, rows][..], D::F16));
        let expected = reference.transpose(&[1, 0])?.to_f32_vec()?;
        assert_eq!(full.to_f32_vec()?, expected, "{arithmetic:?}");
        let part = decode.call(&qw, &scales, &biases, 32, 64)?;
        let expected = reference
            .slice(&[32, 0], &[96, k])?
            .transpose(&[1, 0])?
            .to_f32_vec()?;
        assert_eq!(part.to_f32_vec()?, expected, "{arithmetic:?} row offset");
        assert!(decode.call(&qw, &scales, &biases, 0, 48).is_err());
        assert!(decode.call(&qw, &scales, &biases, 64, 64).is_err());
        assert!(decode
            .call(&qw, &scales.cast(D::F16)?, &biases, 0, 32)
            .is_err());
    }
    Ok(())
}

#[test]
#[ignore = "requires shared Metal qualification lock"]
fn padded_split_f16_gemm_matches_fp32_reference_rounded_to_bf16() -> Result<()> {
    use apxinf_mlx::fusions::{padded_rows, PadRowsF16, SplitF16Gemm};
    let s = Stream::metal(0)?;
    let (tokens, k, half) = (70, 64, 64);
    let padded = padded_rows(tokens)?;
    assert_eq!(padded, 128);
    let h = Array::from_f32(&s, &[1, tokens, k], &data(tokens * k, 13, 0.125))?.cast(D::BF16)?;
    let pad = PadRowsF16::new(&s)?;
    let x = pad.call(&h)?;
    assert_eq!((x.shape(), x.dtype()), (&[1, padded, k][..], D::F16));
    let xs = x.to_f32_vec()?;
    assert_eq!(&xs[..tokens * k], &h.to_f32_vec()?[..]);
    assert!(xs[tokens * k..].iter().all(|&v| v == 0.));

    let w = Array::from_f32(&s, &[k, 2 * half], &data(k * 2 * half, 11, 0.03125))?.cast(D::F16)?;
    let (w_lo, w_hi) = (
        w.slice(&[0, 0], &[k, half])?.contiguous()?,
        w.slice(&[0, half], &[k, 2 * half])?.contiguous()?,
    );
    let reference = h
        .cast(D::F32)?
        .matmul(&w.cast(D::F32)?)?
        .cast(D::BF16)?
        .to_f32_vec()?;
    let gemm = SplitF16Gemm::new(&s)?;
    let low = gemm.low(&x, tokens, &w_lo)?;
    let out = gemm.high(&w_hi, &low, &x, tokens)?;
    assert_eq!(
        (out.shape(), out.dtype()),
        (&[1, tokens, 2 * half][..], D::BF16)
    );
    assert_within(&out.to_f32_vec()?, &reference, 1. / 128., 1e-3);
    let low_values = low.to_f32_vec()?;
    let out_values = out.to_f32_vec()?;
    for t in 0..tokens {
        assert_eq!(
            &out_values[t * 2 * half..t * 2 * half + half],
            &low_values[t * half..(t + 1) * half]
        );
    }
    assert!(gemm.low(&x, 64, &w_lo).is_err());
    assert!(gemm.low(&h, tokens, &w_lo).is_err());
    assert!(gemm.high(&w_hi, &out, &x, tokens).is_err());
    assert!(pad.call(&h.cast(D::F16)?).is_err());
    Ok(())
}

#[test]
#[ignore = "requires shared Metal qualification lock"]
fn one_pass_f16_gemm_matches_fp32_reference_rounded_to_bf16() -> Result<()> {
    use apxinf_mlx::fusions::{F16Gemm, PadRowsF16};
    let s = Stream::metal(0)?;
    let (tokens, k, n) = (70, 64, 192);
    let h = Array::from_f32(&s, &[1, tokens, k], &data(tokens * k, 13, 0.125))?.cast(D::BF16)?;
    let x = PadRowsF16::new(&s)?.call(&h)?;
    let w = Array::from_f32(&s, &[k, n], &data(k * n, 11, 0.03125))?.cast(D::F16)?;
    let out = F16Gemm::new(&s)?.call(&x, tokens, &w)?;
    assert_eq!((out.shape(), out.dtype()), (&[1, tokens, n][..], D::BF16));
    let reference = h
        .cast(D::F32)?
        .matmul(&w.cast(D::F32)?)?
        .cast(D::BF16)?
        .to_f32_vec()?;
    assert_within(&out.to_f32_vec()?, &reference, 1. / 128., 1e-3);
    assert!(F16Gemm::new(&s)?.call(&h, tokens, &w).is_err());
    Ok(())
}

/// The Neural Engine boundary kernels: the handoff writes padded FP16
/// rows and zero-padded channel-first tiles; the merge restores the tiles with
/// both per-token scales and adds the GPU share (exact values here, so any
/// FMA contraction gives the same bits).
#[test]
#[ignore = "requires shared Metal qualification lock"]
fn ane_tile_handoff_and_merge_match_host_references() -> Result<()> {
    use apxinf_mlx::fusions::{AneTileHandoff, AneTileMerge};
    let s = Stream::metal(0)?;
    let (tokens, channels, tile) = (150, 64, 128);
    let values = data(tokens * channels, 17, 0.25);
    let h = Array::from_f32(&s, &[1, tokens, channels], &values)?.cast(D::BF16)?;
    let host = h.to_f32_vec()?;
    let (x, packed) = AneTileHandoff::new(&s)?.call(&h, tile)?;
    assert_eq!((x.shape(), x.dtype()), (&[1, 192, channels][..], D::F16));
    assert_eq!(packed.shape(), [2, channels, tile]);
    let (xs, ps) = (x.to_f32_vec()?, packed.to_f32_vec()?);
    for t in 0..2 * tile {
        for c in 0..channels {
            let v = if t < tokens {
                host[t * channels + c]
            } else {
                0.
            };
            if t < 192 {
                assert_eq!(xs[t * channels + c], v, "row {t} channel {c}");
            }
            assert_eq!(
                ps[((t / tile) * channels + c) * tile + t % tile],
                v,
                "tile token {t} channel {c}"
            );
        }
    }

    let gpu: Vec<f32> = (0..tokens * channels)
        .map(|i| (i % 13) as f32 - 6.)
        .collect();
    let ane: Vec<f32> = (0..2 * channels * tile)
        .map(|i| (i % 7) as f32 - 3.)
        .collect();
    let gate: Vec<f32> = (0..2 * tile).map(|i| [0.5, 2., 0.25][i % 3]).collect();
    let up: Vec<f32> = (0..2 * tile).map(|i| [4., 0.125][i % 2]).collect();
    let f16 = |v: &[f32], shape: &[usize]| -> Result<Array> {
        Array::from_f32(&s, shape, v)?.cast(D::F16)
    };
    let out = AneTileMerge::new(&s)?.call(
        &f16(&gpu, &[1, tokens, channels])?,
        &f16(&ane, &[2, channels, tile])?,
        &f16(&gate, &[2 * tile])?,
        &f16(&up, &[2 * tile])?,
    )?;
    assert_eq!(
        (out.shape(), out.dtype()),
        (&[1, tokens, channels][..], D::BF16)
    );
    let os = out.to_f32_vec()?;
    for t in 0..tokens {
        for c in 0..channels {
            let restored = ane[((t / tile) * channels + c) * tile + t % tile] * gate[t] * up[t];
            assert_eq!(
                os[t * channels + c],
                gpu[t * channels + c] + restored,
                "token {t} channel {c}"
            );
        }
    }
    let merge = AneTileMerge::new(&s)?;
    assert!(merge
        .call(
            &f16(&gpu, &[1, tokens, channels])?,
            &f16(&ane[..channels * tile], &[1, channels, tile])?,
            &f16(&gate, &[2 * tile])?,
            &f16(&up, &[2 * tile])?
        )
        .is_err());
    assert!(AneTileHandoff::new(&s)?.call(&h, 96).is_err());
    assert!(AneTileHandoff::new(&s)?
        .call(&h.cast(D::F16)?, tile)
        .is_err());
    Ok(())
}

/// The Metal 4 MPP projections: the split pair equals the one-pass
/// GEMM on each half bit for bit, and both match an FP32 reference.
#[test]
#[ignore = "requires shared Metal qualification lock and Metal 4 tensors"]
fn mpp_f16_gemms_split_into_bitwise_halves_and_match_fp32_reference() -> Result<()> {
    use apxinf_mlx::fusions::{MppF16Gemm, PadRowsF16, SplitMppF16Gemm};
    let s = Stream::metal(0)?;
    let (tokens, k, half) = (70, 128, 64);
    let h = Array::from_f32(&s, &[1, tokens, k], &data(tokens * k, 13, 0.125))?.cast(D::BF16)?;
    let x = PadRowsF16::new(&s)?.call(&h)?;
    let w = Array::from_f32(&s, &[k, 2 * half], &data(k * 2 * half, 11, 0.03125))?.cast(D::F16)?;
    let (w_lo, w_hi) = (
        w.slice(&[0, 0], &[k, half])?.contiguous()?,
        w.slice(&[0, half], &[k, 2 * half])?.contiguous()?,
    );
    let split = SplitMppF16Gemm::new(&s)?;
    let low = split.low(&x, tokens, &w_lo)?;
    let out = split.high(&w_hi, &low, &x, tokens)?;
    assert_eq!(
        (out.shape(), out.dtype()),
        (&[1, tokens, 2 * half][..], D::BF16)
    );
    let reference = h
        .cast(D::F32)?
        .matmul(&w.cast(D::F32)?)?
        .cast(D::BF16)?
        .to_f32_vec()?;
    assert_within(&out.to_f32_vec()?, &reference, 1. / 128., 1e-3);
    let one = MppF16Gemm::new(&s)?;
    let (lo, hi) = (
        one.call(&x, tokens, &w_lo)?.to_f32_vec()?,
        one.call(&x, tokens, &w_hi)?.to_f32_vec()?,
    );
    let out_values = out.to_f32_vec()?;
    for t in 0..tokens {
        let row = &out_values[t * 2 * half..(t + 1) * 2 * half];
        assert_eq!(&row[..half], &lo[t * half..(t + 1) * half]);
        assert_eq!(&row[half..], &hi[t * half..(t + 1) * half]);
    }
    let narrow = Array::zeros(&s, &[1, 128, 80], D::F16)?;
    assert!(one
        .call(&narrow, tokens, &Array::zeros(&s, &[80, 64], D::F16)?)
        .is_err());
    assert!(split.high(&w_hi, &out, &x, tokens).is_err());
    Ok(())
}

#[test]
#[ignore = "requires shared Metal qualification lock"]
fn q4_row_decode_matches_mlx_dequantize_with_f16_scales() -> Result<()> {
    use apxinf_mlx::fusions::Q4RowDecodeF16;
    let s = Stream::metal(0)?;
    let (rows, k) = (96, 192);
    let w = Array::from_f32(&s, &[rows, k], &data(rows * k, 29, 0.0625))?.cast(D::BF16)?;
    let [qw, scales, biases] = w.quantize(64, 4)?;
    let decode = Q4RowDecodeF16::new(&s)?;
    let out = decode.call(&qw, &scales, &biases)?;
    assert_eq!((out.shape(), out.dtype()), (&[rows, k][..], D::F16));
    let expected = qw.dequantize(&scales.cast(D::F16)?, &biases.cast(D::F16)?, 64, 4)?;
    assert_eq!(out.to_f32_vec()?, expected.to_f32_vec()?);
    assert!(decode.call(&qw, &scales.cast(D::F16)?, &biases).is_err());
    Ok(())
}

#[test]
#[ignore = "requires shared Metal qualification lock"]
fn gate_swiglu_matches_fp32_gate_rounded_then_f16_activation() -> Result<()> {
    use apxinf_mlx::fusions::F16GateSwiglu;
    let s = Stream::metal(0)?;
    let (padded, k, n) = (128, 96, 64);
    let x = Array::from_f32(&s, &[1, padded, k], &data(padded * k, 13, 0.0625))?.cast(D::F16)?;
    let w = Array::from_f32(&s, &[n, k], &data(n * k, 11, 0.03125))?.cast(D::F16)?;
    let up = Array::from_f32(&s, &[1, padded, n], &data(padded * n, 17, 0.125))?.cast(D::F16)?;
    let out = F16GateSwiglu::new(&s)?.call(&x, &w, &up)?;
    assert_eq!((out.shape(), out.dtype()), (&[1, padded, n][..], D::F16));
    let gate = x
        .cast(D::F32)?
        .matmul(&w.cast(D::F32)?.transpose(&[1, 0])?)?
        .cast(D::F16)?;
    let reference = gate.mul(&gate.sigmoid()?)?.mul(&up)?.to_f32_vec()?;
    assert_within(&out.to_f32_vec()?, &reference, 1. / 256., 1e-3);
    assert!(F16GateSwiglu::new(&s)?
        .call(&x.slice(&[0, 0, 0], &[1, 64, k])?.contiguous()?, &w, &up)
        .is_err());
    Ok(())
}

#[test]
#[ignore = "requires shared Metal qualification lock"]
fn causal_depthwise_conv_matches_mlx_conv_over_zero_history() -> Result<()> {
    use apxinf_mlx::fusions::CausalDepthwiseConv;
    let s = Stream::metal(0)?;
    let (taps, channels) = (4, 96);
    let conv = CausalDepthwiseConv::new(&s)?;
    let weight = Array::from_f32(&s, &[channels, taps, 1], &data(channels * taps, 7, 0.25))?
        .cast(D::BF16)?;
    for length in [1, 3, 37] {
        let x = Array::from_f32(
            &s,
            &[1, length, channels],
            &data(length * channels, 19, 0.125),
        )?
        .cast(D::BF16)?;
        let out = conv.call(&x, &weight)?;
        assert_eq!(out.shape(), x.shape());
        let history = Array::zeros(&s, &[1, taps - 1, channels], D::BF16)?;
        let expected = Array::concat(&[&history, &x], 1)?.conv1d(&weight, 1, 0, 1, channels)?;
        assert_within(&out.to_f32_vec()?, &expected.to_f32_vec()?, 1. / 128., 1e-3);
    }
    assert!(conv
        .call(&Array::zeros(&s, &[1, 5, channels + 1], D::BF16)?, &weight)
        .is_err());
    Ok(())
}

#[test]
#[ignore = "requires shared Metal qualification lock"]
fn gated_delta_recurrence_matches_host_reference() -> Result<()> {
    use apxinf_mlx::fusions::{GatedDeltaLayout, GatedDeltaRecurrence};
    let s = Stream::metal(0)?;
    for (layout, dv) in [
        (GatedDeltaLayout::FourValues, 16),
        (GatedDeltaLayout::EightLanes, 32),
    ] {
        recurrence_matches_host_reference(&s, layout, dv)?;
    }
    let bad = GatedDeltaRecurrence::with_layout(&s, GatedDeltaLayout::EightLanes)?;
    let zeros = |shape: &[usize], dtype| Array::zeros(&s, shape, dtype);
    assert!(bad
        .call(
            &zeros(&[1, 2, 2, 32], D::BF16)?,
            &zeros(&[1, 2, 2, 32], D::BF16)?,
            &zeros(&[1, 2, 4, 16], D::BF16)?,
            &zeros(&[1, 2, 4], D::F32)?,
            &zeros(&[1, 2, 4], D::BF16)?,
            &zeros(&[1, 4, 16, 32], D::F32)?,
        )
        .is_err());
    Ok(())
}

fn recurrence_matches_host_reference(
    s: &Stream,
    layout: apxinf_mlx::fusions::GatedDeltaLayout,
    dv: usize,
) -> Result<()> {
    use apxinf_mlx::fusions::GatedDeltaRecurrence;
    let (len, hk, dk, hv) = (5, 2, 32, 4);
    let bf16 = |shape: &[usize], values: Vec<f32>| -> Result<(Array, Vec<f32>)> {
        let a = Array::from_f32(s, shape, &values)?.cast(D::BF16)?;
        let v = a.to_f32_vec()?;
        Ok((a, v))
    };
    let (q, qv) = bf16(&[1, len, hk, dk], data(len * hk * dk, 17, 0.02))?;
    let (k, kv) = bf16(&[1, len, hk, dk], data(len * hk * dk, 19, 0.02))?;
    let (v, vv) = bf16(&[1, len, hv, dv], data(len * hv * dv, 23, 0.05))?;
    let (beta, bv) = bf16(
        &[1, len, hv],
        data(len * hv, 7, 0.1).iter().map(|x| x + 0.5).collect(),
    )?;
    let gv: Vec<f32> = (0..len * hv).map(|i| 0.9 - 0.01 * (i % 5) as f32).collect();
    let g = Array::from_f32(s, &[1, len, hv], &gv)?;
    let sv = data(hv * dv * dk, 31, 0.01);
    let state = Array::from_f32(s, &[1, hv, dv, dk], &sv)?;
    let recurrence = GatedDeltaRecurrence::with_layout(s, layout)?;
    let (y, next) = recurrence.call(&q, &k, &v, &g, &beta, &state)?;

    let mut st = sv.clone();
    let mut yr = vec![0f32; len * hv * dv];
    for t in 0..len {
        for h in 0..hv {
            let kh = h / (hv / hk);
            let at = |x: &[f32], i| x[(t * hk + kh) * dk + i];
            for r in 0..dv {
                let row = &mut st[(h * dv + r) * dk..(h * dv + r + 1) * dk];
                row.iter_mut().for_each(|x| *x *= gv[t * hv + h]);
                let memory: f32 = (0..dk).map(|i| row[i] * at(&kv, i)).sum();
                let delta = (vv[(t * hv + h) * dv + r] - memory) * bv[t * hv + h];
                (0..dk).for_each(|i| row[i] += at(&kv, i) * delta);
                yr[(t * hv + h) * dv + r] = (0..dk).map(|i| row[i] * at(&qv, i)).sum();
            }
        }
    }
    let rounded = Array::from_f32(s, &[yr.len()], &yr)?
        .cast(D::BF16)?
        .to_f32_vec()?;
    assert_within(&y.to_f32_vec()?, &rounded, 1. / 64., 1e-4);
    assert_within(&next.to_f32_vec()?, &st, 1e-4, 1e-5);
    assert!(recurrence
        .call(&q, &k, &v, &g.cast(D::BF16)?, &beta, &state)
        .is_err());
    assert!(recurrence
        .call(
            &q,
            &k,
            &v.reshape(&[1, len, hv * 2, dv / 2])?,
            &g,
            &beta,
            &state
        )
        .is_err());
    Ok(())
}

#[test]
#[ignore = "requires shared Metal qualification lock"]
fn half_split_rope_rotates_leading_pairs_and_copies_the_rest() -> Result<()> {
    use apxinf_mlx::fusions::HalfSplitRope;
    let s = Stream::metal(0)?;
    let (heads, len, width, rotary) = (2, 5, 8, 4);
    let x = Array::from_f32(
        &s,
        &[1, heads, len, width],
        &data(heads * len * width, 13, 0.25),
    )?
    .cast(D::BF16)?;
    let xv = x.to_f32_vec()?;
    let positions = Array::from_i32(&s, &[1, len], &[0, 1, 2, 3, 3000])?;
    let inv = [1f32, 0.01];
    let inv_freq = Array::from_f32(&s, &[rotary / 2], &inv)?;
    let out = HalfSplitRope::new(&s, rotary)?.call(&x, &positions, &inv_freq)?;
    assert_eq!((out.shape(), out.dtype()), (x.shape(), D::BF16));
    let mut expected = xv.clone();
    for h in 0..heads {
        for (t, pos) in [0f32, 1., 2., 3., 3000.].into_iter().enumerate() {
            let base = (h * len + t) * width;
            for i in 0..rotary / 2 {
                let (c, s) = ((pos * inv[i]).cos(), (pos * inv[i]).sin());
                let (a, b) = (xv[base + i], xv[base + i + rotary / 2]);
                expected[base + i] = a * c - b * s;
                expected[base + i + rotary / 2] = b * c + a * s;
            }
        }
    }
    let expected = Array::from_f32(&s, &[expected.len()], &expected)?
        .cast(D::BF16)?
        .to_f32_vec()?;
    let actual = out.to_f32_vec()?;
    assert_within(&actual, &expected, 1. / 64., 1e-3);
    for h in 0..heads {
        for t in 0..len {
            let base = (h * len + t) * width;
            assert_eq!(
                &actual[base + rotary..base + width],
                &xv[base + rotary..base + width]
            );
        }
    }
    let rope = HalfSplitRope::new(&s, rotary)?;
    assert!(rope
        .call(&x, &positions.reshape(&[len, 1])?, &inv_freq)
        .is_err());
    assert!(rope.call(&x, &positions, &inv_freq.cast(D::BF16)?).is_err());
    assert!(HalfSplitRope::new(&s, 3).is_err());
    Ok(())
}

#[test]
#[ignore = "requires shared Metal qualification lock"]
fn interleaved_qk_norm_rope_matches_composed_operators() -> Result<()> {
    use apxinf_mlx::fusions::InterleavedQkNormRope;
    let s = Stream::metal(0)?;
    let (len, heads, dim) = (6, 2, 128);
    let width = heads * dim;
    let q = Array::from_f32(&s, &[1, len, width], &data(len * width, 37, 0.07))?.cast(D::BF16)?;
    let k = Array::from_f32(&s, &[1, len, width], &data(len * width, 41, 0.05))?.cast(D::BF16)?;
    let wq = Array::from_f32(
        &s,
        &[dim],
        &data(dim, 7, 0.25)
            .iter()
            .map(|v| v + 1.)
            .collect::<Vec<_>>(),
    )?
    .cast(D::BF16)?;
    let wk = Array::from_f32(
        &s,
        &[dim],
        &data(dim, 5, 0.2).iter().map(|v| v + 1.).collect::<Vec<_>>(),
    )?
    .cast(D::BF16)?;
    let angles: Vec<f32> = (0..len * dim / 2)
        .map(|i| (i / (dim / 2)) as f32 * 0.3f32.powi((i % (dim / 2)) as i32 % 9))
        .collect();
    let cos = Array::from_f32(
        &s,
        &[len, dim / 2],
        &angles.iter().map(|a| a.cos()).collect::<Vec<_>>(),
    )?;
    let sin = Array::from_f32(
        &s,
        &[len, dim / 2],
        &angles.iter().map(|a| a.sin()).collect::<Vec<_>>(),
    )?;
    let (fq, fk) = InterleavedQkNormRope::new(&s)?.call(&q, &k, &wq, &wk, &cos, &sin, heads)?;
    assert_eq!(
        (fq.shape(), fq.dtype()),
        (&[1, heads, len, dim][..], D::BF16)
    );

    // Composed path of mflux Qwen21Attention._project (norm, FP32 rope, transpose).
    let composed = |x: &Array, w: &Array| -> Result<Vec<f32>> {
        let x = x.reshape(&[1, len, heads, dim])?.fast_rms_norm(w, 1e-6)?;
        let pairs = x.cast(D::F32)?.reshape(&[1, len, heads, dim / 2, 2])?;
        let (re, im) = (
            pairs
                .slice_axis(4, 0, 1)?
                .reshape(&[1, len, heads, dim / 2])?,
            pairs
                .slice_axis(4, 1, 2)?
                .reshape(&[1, len, heads, dim / 2])?,
        );
        let c = cos.reshape(&[1, len, 1, dim / 2])?;
        let sn = sin.reshape(&[1, len, 1, dim / 2])?;
        let out_re = re.mul(&c)?.sub(&im.mul(&sn)?)?;
        let out_im = re.mul(&sn)?.add(&im.mul(&c)?)?;
        let shape = [1, len, heads, dim / 2, 1];
        Array::concat(&[&out_re.reshape(&shape)?, &out_im.reshape(&shape)?], 4)?
            .reshape(&[1, len, heads, dim])?
            .cast(D::BF16)?
            .transpose(&[0, 2, 1, 3])?
            .to_f32_vec()
    };
    let (rq, rk) = (composed(&q, &wq)?, composed(&k, &wk)?);
    let (aq, ak) = (fq.to_f32_vec()?, fk.to_f32_vec()?);
    let exact = aq
        .iter()
        .zip(&rq)
        .chain(ak.iter().zip(&rk))
        .filter(|(a, b)| a == b)
        .count();
    println!(
        "interleaved Q/K norm-RoPE: {exact} / {} bitwise equal",
        aq.len() * 2
    );
    assert_within(&aq, &rq, 1. / 128., 1e-3);
    assert_within(&ak, &rk, 1. / 128., 1e-3);
    let fused = InterleavedQkNormRope::new(&s)?;
    assert!(fused.call(&q, &k, &wq, &wk, &cos, &sin, 3).is_err());
    assert!(fused
        .call(&q, &k, &wq.cast(D::F32)?, &wk, &cos, &sin, heads)
        .is_err());
    assert!(fused
        .call(&q, &k, &wq, &wk, &cos.cast(D::BF16)?, &sin, heads)
        .is_err());
    Ok(())
}

#[test]
#[ignore = "requires shared Metal qualification lock"]
fn mpp_bf16_gemm_reproduces_mlx_quantized_matmul_bitwise() -> Result<()> {
    use apxinf_mlx::fusions::MppBf16GemmNt;
    let s = Stream::metal(0)?;
    let gemm = MppBf16GemmNt::new(&s)?;
    // The three Qwen-Image block projection shapes (K, N) at the 512x512 and
    // 1024x576 image token counts. Below about 64 rows MLX quantized matmul
    // takes another reduction, which the kernel does not reproduce.
    for (k, n) in [(4096, 4096), (4096, 12288), (12288, 4096)] {
        let w = Array::from_f32(&s, &[n, k], &data(n * k, 61, 0.003))?.cast(D::BF16)?;
        let [qw, scales, biases] = w.quantize(64, 4)?;
        let dense = qw.dequantize(&scales, &biases, 64, 4)?;
        for m in [1024, 2304] {
            let x = Array::from_f32(&s, &[1, m, k], &data(m * k, 53, 0.02))?.cast(D::BF16)?;
            let out = gemm.call(&x, &dense)?;
            assert_eq!((out.shape(), out.dtype()), (&[1, m, n][..], D::BF16));
            let reference = x.quantized_matmul(&qw, &scales, &biases, true, 64, 4)?;
            assert_eq!(out.to_bytes()?, reference.to_bytes()?, "K {k} N {n} M {m}");
        }
    }
    let x = Array::zeros(&s, &[1, 96, 4096], D::BF16)?;
    let w = Array::zeros(&s, &[64, 4096], D::BF16)?;
    assert!(gemm.call(&x, &w).is_err());
    assert!(gemm
        .call(&x.slice_axis(1, 0, 64)?, &w.cast(D::F32)?)
        .is_err());
    Ok(())
}

#[test]
#[ignore = "requires shared Metal qualification lock"]
fn swiglu_gemv_matches_composed_parity_swiglu() -> Result<()> {
    use apxinf_mlx::fusions::SwigluMlpGemv;
    let s = Stream::metal(0)?;
    let weight = |rows: usize, k: usize, period: usize| -> Result<Array> {
        Array::from_f32(&s, &[rows, k], &data(rows * k, period, 0.002))?.cast(D::BF16)
    };
    let (gate, up, down) = (
        weight(3072, 1024, 61)?,
        weight(3072, 1024, 53)?,
        weight(1024, 3072, 47)?,
    );
    let mlp = SwigluMlpGemv::new(&s)?;
    let w = mlp.prepare(&gate, &up, &down)?;
    for rows in [1, 2] {
        let x =
            Array::from_f32(&s, &[1, rows, 1024], &data(rows * 1024, 37, 0.05))?.cast(D::BF16)?;
        let out = mlp.call(&x, &w)?;
        assert_eq!((out.shape(), out.dtype()), (&[1, rows, 1024][..], D::BF16));
        // FP32 SiLU of the BF16 gate, rounded, times up; then down.
        let g = x.matmul(&gate.transpose(&[1, 0])?)?.cast(D::F32)?;
        let one = Array::scalar(&s, 1., D::F32)?;
        let silu = g.div(&one.add(&g.neg()?.exp()?)?)?.cast(D::BF16)?;
        let act = silu.mul(&x.matmul(&up.transpose(&[1, 0])?)?)?;
        let expected = act.matmul(&down.transpose(&[1, 0])?)?.to_f32_vec()?;
        assert_within(&out.to_f32_vec()?, &expected, 0.02, 0.02);
    }
    assert!(mlp
        .call(&Array::zeros(&s, &[1, 3, 1024], D::BF16)?, &w)
        .is_err());
    assert!(mlp.prepare(&gate.cast(D::F32)?, &up, &down).is_err());
    Ok(())
}

#[test]
#[ignore = "requires shared Metal qualification lock"]
fn rms_norm_scale_matches_the_unfused_mlx_path() -> Result<()> {
    let s = Stream::metal(0)?;
    let epsilon = 1e-6;
    let kernel = RmsNormScale::new(&s, epsilon)?;
    // Two rows of the width the kernel accepts, with mixed magnitudes so a
    // missing rounding point would show up as a mismatch.
    let mut values = Vec::with_capacity(2 * 128);
    for i in 0..2 * 128 {
        values.push(((i as f32) * 0.37).sin() * (1.0 + (i % 7) as f32));
    }
    let x = Array::from_f32(&s, &[2, 128], &values)?.cast(D::BF16)?;
    let scale = Array::from_f32(&s, &[], &[2.5])?.cast(D::BF16)?;

    let got = kernel.call(&x, &scale)?.to_f32_vec()?;
    let want = x.fast_rms_norm_unweighted(epsilon)?.mul(&scale)?.to_f32_vec()?;
    assert_eq!(got, want, "fused RMSNorm+scale must round exactly like the unfused path");

    // Geometry and type contract: only BF16 [.., 128] with one BF16 scalar.
    assert!(kernel.call(&x, &Array::from_f32(&s, &[2], &[1.0, 1.0])?.cast(D::BF16)?).is_err());
    assert!(kernel.call(&x.cast(D::F32)?, &scale).is_err());
    assert!(RmsNormScale::new(&s, 0.0).is_err());
    Ok(())
}

#[test]
#[ignore = "requires shared Metal qualification lock"]
fn gdn_conv_split_matches_slice_and_reshape() -> Result<()> {
    let s = Stream::metal(0)?;
    let kernel = GdnConvSplit::new(&s)?;
    let (hk, dk, hv, dv) = (2usize, 4usize, 3usize, 2usize);
    let (length, key_dim, value_dim) = (5usize, hk * dk, hv * dv);
    let conv_dim = 2 * key_dim + value_dim;
    let values: Vec<f32> = (0..length * conv_dim).map(|i| i as f32 * 0.25 - 3.0).collect();
    let conv = Array::from_f32(&s, &[1, length, conv_dim], &values)?.cast(D::BF16)?;
    let interleaved = conv.to_f32_vec()?;

    let (q, k, v) = kernel.call(&conv, hk, dk, hv, dv)?;
    assert_eq!(q.shape(), &[1, length, hk, dk][..]);
    assert_eq!(k.shape(), &[1, length, hk, dk][..]);
    assert_eq!(v.shape(), &[1, length, hv, dv][..]);

    // Each output is the interleaved conv output read with the same strides,
    // so the split must be bit-preserving, not approximate.
    let reference = |offset: usize, width: usize| -> Vec<f32> {
        let mut out = Vec::with_capacity(length * width);
        for t in 0..length {
            for c in 0..width {
                out.push(interleaved[t * conv_dim + offset + c]);
            }
        }
        out
    };
    assert_eq!(q.to_f32_vec()?, reference(0, key_dim));
    assert_eq!(k.to_f32_vec()?, reference(key_dim, key_dim));
    assert_eq!(v.to_f32_vec()?, reference(2 * key_dim, value_dim));

    // Reject a mismatched channel count rather than truncating.
    let bad = Array::from_f32(
        &s,
        &[1, length, conv_dim - 1],
        &values[..length * (conv_dim - 1)],
    )?
    .cast(D::BF16)?;
    assert!(kernel.call(&bad, hk, dk, hv, dv).is_err());
    Ok(())
}

#[test]
#[ignore = "requires shared Metal qualification lock"]
fn mrope_half_split_rope_with_zero_positions_copies_the_input() -> Result<()> {
    let s = Stream::metal(0)?;
    let rotary = 8;
    let kernel = MropeHalfSplitRope::new(&s, rotary)?;
    let (batch, heads, length, width) = (1usize, 2usize, 3usize, 16usize);
    let values: Vec<f32> = (0..batch * heads * length * width).map(|i| (i as f32) * 0.1 - 2.0).collect();
    let x = Array::from_f32(&s, &[batch, heads, length, width], &values)?.cast(D::BF16)?;
    let positions = Array::zeros(&s, &[3, batch, length], D::I32)?;
    let inv_freq = Array::from_f32(&s, &[rotary / 2], &vec![0.5; rotary / 2])?;
    let selector = Array::zeros(&s, &[rotary / 2], D::I32)?;

    let out = kernel.call(&x, &positions, &inv_freq, &selector)?.to_f32_vec()?;
    assert_eq!(out, x.to_f32_vec()?, "zero positions must leave every feature unchanged");
    Ok(())
}
