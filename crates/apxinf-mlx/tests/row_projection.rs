#![cfg(all(feature = "native", target_os = "macos", target_arch = "aarch64"))]

use apxinf_core::{Error, Result};
use apxinf_mlx::{Array, MlxDType, Quantized, Stream};

fn compare(stream: Stream, dtype: MlxDType) -> Result<()> {
    let weights: Vec<f32> = (0..35 * 128)
        .map(|i| ((i * 13 % 97) as f32 - 48.) / 64.)
        .collect();
    let x = Array::from_f32(&stream, &[2, 128], &weights[17..273])?.cast(dtype)?;
    let full = Array::from_f32(&stream, &[35, 128], &weights)?.cast(dtype)?;
    for bits in [4, 8] {
        let expected = Quantized::new(&full, bits)?.project(&x)?.to_f32_vec()?;
        for size in [16, 64] {
            let before = stream.counters();
            let mut seen = Vec::new();
            let out = Quantized::project_rows(&x, 35, size, bits, |range| {
                assert_eq!(stream.counters().eval_calls - before.eval_calls, seen.len());
                seen.push(range.clone());
                Array::from_f32(
                    &stream,
                    &[range.len(), 128],
                    &weights[range.start * 128..range.end * 128],
                )?
                .cast(dtype)
            })?;
            if size == 16 {
                assert_eq!(seen, [0..16, 16..32, 32..35]);
            } else {
                assert_eq!(seen.len(), 1);
                assert_eq!(seen[0], 0..35);
            }
            assert_eq!(out.shape(), [2, 35]);
            assert_eq!(stream.counters().downloads_bytes, before.downloads_bytes);
            let actual = out.to_f32_vec()?;
            for (a, b) in actual.iter().zip(&expected) {
                assert!((a - b).abs() <= 1e-4, "{dtype:?} Q{bits}: {a} versus {b}");
            }
        }
    }
    Ok(())
}

#[test]
fn matches_full_projection_with_a_short_final_block() -> Result<()> {
    compare(Stream::cpu()?, MlxDType::F32)
}

#[test]
#[ignore = "requires an Apple Metal GPU"]
fn metal_bf16_matches_full_projection() -> Result<()> {
    compare(Stream::metal(0)?, MlxDType::BF16)
}

#[test]
fn rejects_bad_layouts_and_stops_on_read_failure() -> Result<()> {
    let s = Stream::cpu()?;
    let x = Array::zeros(&s, &[1, 64], MlxDType::F32)?;
    for (out, block, bits) in [(0, 1, 4), (1, 0, 4), (4, 2, 7)] {
        assert!(
            Quantized::project_rows(&x, out, block, bits, |_| panic!("unexpected read")).is_err()
        );
    }
    let other = Stream::cpu()?;
    for wrong in [
        Array::zeros(&s, &[2, 64], MlxDType::F16)?,
        Array::zeros(&s, &[2, 32], MlxDType::F32)?,
        Array::zeros(&other, &[2, 64], MlxDType::F32)?,
    ] {
        assert!(Quantized::project_rows(&x, 4, 2, 4, |_| Ok(wrong.clone())).is_err());
    }
    let mut calls = 0;
    let err = Quantized::project_rows(&x, 8, 2, 4, |_| {
        calls += 1;
        if calls == 2 {
            return Err(Error::Contract("read failed"));
        }
        Array::zeros(&s, &[2, 64], MlxDType::F32)
    });
    assert!(matches!(err, Err(Error::Contract("read failed"))));
    assert_eq!(calls, 2);
    Ok(())
}
