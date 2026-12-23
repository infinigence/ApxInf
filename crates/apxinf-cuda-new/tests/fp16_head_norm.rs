//! FP16 head normalization keeps the original tree, rounding and in-place API.
use apxinf_core::{DType, Error, Result, Shape, Tensor};
use apxinf_cuda_new::{ops, transfers, CudaBuffer, CudaContext};
use half::f16;

fn upload(ctx: &CudaContext, shape: Vec<usize>, x: &[f16]) -> Result<Tensor> {
    transfers::to_cuda_on_stream(ctx, Tensor::from_f16(shape, x)?)
}
fn view(parent: &Tensor, rows: usize) -> Result<Tensor> {
    CudaBuffer::from_tensor(parent)
        .and_then(|b| b.view(2, rows * 256 * 2))
        .and_then(|b| b.as_tensor(Shape::new(vec![rows, 256]), DType::F16))
        .map_err(Error::Cuda)
}
fn bits(t: &Tensor) -> Result<Vec<u16>> {
    Ok(transfers::to_cpu(t)?
        .as_f16()?
        .iter()
        .map(|v| v.to_bits())
        .collect())
}
fn hash(mut x: u32) -> u32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x7feb352d);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846ca68b);
    x ^ (x >> 16)
}
fn reduce(mut x: [f32; 32]) -> f32 {
    for d in [16, 8, 4, 2, 1] {
        let old = x;
        for lane in 0..32 - d {
            x[lane] = old[lane] + old[lane + d];
        }
    }
    x[0]
}
fn ordered(x: f16) -> i32 {
    let b = x.to_bits();
    if b & 0x8000 != 0 {
        0x8000 - i32::from(b & 0x7fff)
    } else {
        0x8000 + i32::from(b)
    }
}
fn cpu(row: &[f16], w: &[f16], eps: f32, actual: &[u16]) {
    if row.iter().any(|v| !v.is_finite()) {
        return;
    }
    let mut partials = [0.; 32];
    for warp in 0..8 {
        partials[warp] = reduce(std::array::from_fn(|lane| {
            let x = row[warp * 32 + lane].to_f32();
            x * x
        }));
    }
    let scale = 1. / (reduce(partials) / 256. + eps).sqrt();
    for col in 0..256 {
        let normalized = f16::from_f32(row[col].to_f32() * scale);
        let gain = f16::from_f32(1. + w[col].to_f32());
        let reference = f16::from_f32(normalized.to_f32() * gain.to_f32());
        assert!(
            (ordered(f16::from_bits(actual[col])) - ordered(reference)).abs() <= 2,
            "CPU tree col={col}"
        );
    }
}

#[test]
#[ignore = "SM101/14 SM; external lease; full large head-norm and Graph checks"]
fn fp16_head_norm_warp_matches_old_tree() -> Result<()> {
    let ctx = CudaContext::new(0).map_err(Error::Cuda)?;
    let guard = f16::from_bits(0x3555);
    for rows in [65536_usize, 8192] {
        let count = rows * 256;
        let source_parent = upload(&ctx, vec![count + 2], &vec![guard; count + 2])?;
        let input_parent = upload(&ctx, vec![count + 2], &vec![guard; count + 2])?;
        let output_parent = upload(&ctx, vec![count + 2], &vec![guard; count + 2])?;
        let weight_parent = upload(&ctx, vec![258], &vec![guard; 258])?;
        let source = view(&source_parent, rows)?;
        let data = view(&input_parent, rows)?;
        let output = view(&output_parent, rows)?;
        let weight = CudaBuffer::from_tensor(&weight_parent)
            .and_then(|b| b.view(2, 512))
            .and_then(|b| b.as_tensor(Shape::new(vec![256]), DType::F16))
            .map_err(Error::Cuda)?;
        for eps in [1e-6_f32, 1e-3] {
            let graph =
                apxinf_cuda_new::capture(&ctx, || ops::head_rms_norm(&ctx, &data, &weight, eps))?;
            for seed in [101_u32, 797, 11031, 5] {
                let mut x = vec![guard; count + 2];
                for row in 0..rows {
                    for col in 0..256 {
                        x[1 + row * 256 + col] = match row % 257 {
                            0 => f16::from_bits(if col % 2 == 0 { 0 } else { 0x8000 }),
                            1 => f16::from_f32((col as i32 % 29 - 14) as f32 * 2_f32.powi(-24)),
                            2 => f16::from_f32(if col % 2 == 0 { 65504. } else { -65504. }),
                            _ => f16::from_f32(
                                (hash((row * 256 + col) as u32 + seed) % 2001) as f32 / 1000. - 1.,
                            ),
                        };
                    }
                    if seed == 5 && row % 509 == 0 {
                        x[1 + row * 256 + 7] =
                            f16::from_bits(if row % 2 == 0 { 0x7e11 } else { 0x7c00 });
                    }
                }
                let mut w = vec![guard; 258];
                for col in 0..256 {
                    w[col + 1] =
                        f16::from_f32((hash(col as u32 + seed + 17) % 201) as f32 / 1000. - 0.1);
                }
                let host_source = upload(&ctx, vec![count + 2], &x)?;
                let host_weight = upload(&ctx, vec![258], &w)?;
                transfers::copy_cuda_to_cuda(&ctx, &host_source, &source_parent)?;
                transfers::copy_cuda_to_cuda(&ctx, &host_weight, &weight_parent)?;
                // The adjacent row count keeps the original 256-thread kernel.
                let mut padded = x[..count + 1].to_vec();
                padded.extend_from_slice(&vec![guard; 257]);
                let old_parent = upload(&ctx, vec![(rows + 1) * 256 + 2], &padded)?;
                let old = view(&old_parent, rows + 1)?;
                ops::head_rms_norm(&ctx, &old, &weight, eps)?;
                let expected = bits(&old)?;
                for _ in 0..3 {
                    transfers::copy_cuda_to_cuda(&ctx, &source_parent, &input_parent)?;
                    graph.replay()?;
                    ctx.synchronize().map_err(Error::Cuda)?;
                    assert_eq!(
                        bits(&data)?,
                        expected[..count],
                        "in-place rows={rows} eps={eps} seed={seed}"
                    );
                }
                ops::mlp::rms_norm(&ctx, &source, &weight, &output, eps)?;
                assert_eq!(
                    bits(&output)?,
                    expected[..count],
                    "out-of-place rows={rows} eps={eps} seed={seed}"
                );
                for parent in [&input_parent, &output_parent] {
                    let x = bits(parent)?;
                    assert_eq!((x[0], x[count + 1]), (guard.to_bits(), guard.to_bits()));
                }
                assert_eq!(
                    bits(&source_parent)?,
                    x.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
                );
                assert_eq!(
                    bits(&weight_parent)?,
                    w.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
                );
                for row in [0, 1, 2, 3, 31, 127, 128, 256, 257, 509, rows - 1] {
                    cpu(
                        &x[1 + row * 256..1 + (row + 1) * 256],
                        &w[1..257],
                        eps,
                        &expected[row * 256..(row + 1) * 256],
                    );
                }
            }
        }
    }
    Ok(())
}
