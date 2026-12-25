//! Scalar-tree compatibility for the fixed FP16 zero-centered RMSNorm.
//! GPU execution requires an external exclusive board lease.
use apxinf_core::{DType, Result, Shape, Tensor};
use apxinf_cuda_new::{ops, transfers, CudaBuffer, CudaContext};
use half::f16;

fn hash(mut x: u32) -> u32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x7feb352d);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846ca68b);
    x ^ (x >> 16)
}
fn upload(ctx: &CudaContext, shape: Vec<usize>, x: &[f16]) -> Result<Tensor> {
    transfers::to_cuda_on_stream(ctx, Tensor::from_f16(shape, x)?)
}
fn output(ctx: &CudaContext, rows: usize) -> Result<Tensor> {
    CudaBuffer::alloc(rows * 2048 * 2, ctx.device_id())
        .map_err(apxinf_core::Error::Cuda)?
        .as_tensor(Shape::new(vec![rows, 2048]), DType::F16)
        .map_err(apxinf_core::Error::Cuda)
}
fn bits(t: &Tensor) -> Result<Vec<u16>> {
    Ok(transfers::to_cpu(t)?
        .as_f16()?
        .iter()
        .map(|x| x.to_bits())
        .collect())
}
fn reduce(mut v: [f32; 32]) -> f32 {
    for offset in [16, 8, 4, 2, 1] {
        let previous = v;
        for lane in 0..32 - offset {
            v[lane] = previous[lane] + previous[lane + offset];
        }
    }
    v[0]
}
fn reference_scale(row: &[f16], eps: f32) -> f32 {
    let partials = std::array::from_fn(|warp| {
        reduce(std::array::from_fn(|lane| {
            let i = warp * 32 + lane;
            let a = row[i].to_f32();
            let b = row[i + 1024].to_f32();
            b.mul_add(b, a * a)
        }))
    });
    1.0 / (reduce(partials) / 2048.0 + eps).sqrt()
}
fn ordered(bits: u16) -> i32 {
    if bits & 0x8000 != 0 {
        0x8000 - i32::from(bits & 0x7fff)
    } else {
        0x8000 + i32::from(bits)
    }
}
fn offset_view(parent: &Tensor, shape: Vec<usize>) -> Result<Tensor> {
    let elements = shape.iter().product::<usize>();
    CudaBuffer::from_tensor(parent)
        .map_err(apxinf_core::Error::Cuda)?
        .view(2, elements * 2)
        .map_err(apxinf_core::Error::Cuda)?
        .as_tensor(Shape::new(shape), DType::F16)
        .map_err(apxinf_core::Error::Cuda)
}
#[test]
#[ignore = "SM101; exact old-route, CPU, Graph and alignment checks; external lease"]
fn fp16_vector_norm_preserves_virtual_tree() -> Result<()> {
    let ctx = CudaContext::new(0).map_err(apxinf_core::Error::Cuda)?;
    let w: Vec<f16> = (0..2048)
        .map(|i| f16::from_f32((hash(i + 91) % 101) as f32 / 100.0 - 0.5))
        .collect();
    let weight = upload(&ctx, vec![2048], &w)?;
    for rows in [1, 4, 4096] {
        let count = rows * 2048;
        let mut x: Vec<f16> = (0..count)
            .map(|i| {
                let b = hash(i as u32 + 731) as u16;
                f16::from_bits(if b & 0x7c00 == 0x7c00 { 0 } else { b })
            })
            .collect();
        if rows >= 4 {
            x[4096..6144].fill(f16::ZERO);
        }
        let input = upload(&ctx, vec![rows, 2048], &x)?;
        let target = output(&ctx, rows)?;
        // M+1 is outside the specialized row counts and retains the original
        // 1024-thread kernel. Rows are independent, so its prefix is an exact
        // GPU reference without exposing a benchmark-only dispatch switch.
        let mut padded = x.clone();
        padded.resize(padded.len() + 2048, f16::ZERO);
        let old_input = upload(&ctx, vec![rows + 1, 2048], &padded)?;
        let old_output = output(&ctx, rows + 1)?;
        for eps in [1.0e-6, 1.0e-3] {
            ops::mlp::rms_norm(&ctx, &old_input, &weight, &old_output, eps)?;
            ops::mlp::rms_norm(&ctx, &input, &weight, &target, eps)?;
            let expected = bits(&old_output)?;
            let actual = bits(&target)?;
            assert_eq!(actual, expected[..count], "rows={rows} eps={eps}");
            assert!(actual.iter().all(|&b| f16::from_bits(b).is_finite()));
            for r in [0, rows / 2, rows - 1] {
                let scale = reference_scale(&x[r * 2048..(r + 1) * 2048], eps);
                for c in [0, 31, 127, 511, 1024, 2047] {
                    let normalized = f16::from_f32(x[r * 2048 + c].to_f32() * scale);
                    let gain = f16::from_f32(1.0 + w[c].to_f32());
                    let oracle = f16::from_f32(normalized.to_f32() * gain.to_f32());
                    assert!(
                        (ordered(actual[r * 2048 + c]) - ordered(oracle.to_bits())).abs() <= 2,
                        "CPU rsqrt bound rows={rows} r={r} c={c} eps={eps}"
                    );
                }
            }
            let graph = apxinf_cuda_new::capture(&ctx, || {
                ops::mlp::rms_norm(&ctx, &input, &weight, &target, eps)
            })?;
            for _ in 0..3 {
                graph.replay()?;
                ctx.synchronize().map_err(apxinf_core::Error::Cuda)?;
                assert_eq!(bits(&target)?, actual);
            }
            if rows == 4 && eps == 1.0e-6 {
                let guard = f16::from_bits(0x3555);
                let mut px = vec![guard];
                px.extend_from_slice(&x);
                px.push(guard);
                let mut pw = vec![guard];
                pw.extend_from_slice(&w);
                pw.push(guard);
                let po = vec![guard; count + 2];
                let input_parent = upload(&ctx, vec![count + 2], &px)?;
                let weight_parent = upload(&ctx, vec![2050], &pw)?;
                let output_parent = upload(&ctx, vec![count + 2], &po)?;
                let mis_input = offset_view(&input_parent, vec![rows, 2048])?;
                let mis_weight = offset_view(&weight_parent, vec![2048])?;
                let mis_output = offset_view(&output_parent, vec![rows, 2048])?;
                for which in 0..3 {
                    let a = if which == 0 { &mis_input } else { &input };
                    let w = if which == 1 { &mis_weight } else { &weight };
                    let y = if which == 2 { &mis_output } else { &target };
                    ops::mlp::rms_norm(&ctx, a, w, y, eps)?;
                    assert_eq!(bits(y)?, actual, "misaligned binding {which}");
                }
                let after = bits(&output_parent)?;
                assert_eq!(after[0], guard.to_bits());
                assert_eq!(after[count + 1], guard.to_bits());
                assert_eq!(
                    bits(&input_parent)?,
                    px.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
                );
                assert_eq!(
                    bits(&weight_parent)?,
                    pw.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
                );
            }
        }
        assert_eq!(
            bits(&input)?,
            x.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
        );
    }
    assert_eq!(
        bits(&weight)?,
        w.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
    );
    Ok(())
}

#[test]
#[ignore = "SM101; residual and norm bits, CPU, Graph, rejection boundaries; external lease"]
fn fp16_verify_residual_norm_matches_unfused() -> Result<()> {
    let ctx = CudaContext::new(0).map_err(apxinf_core::Error::Cuda)?;
    let w: Vec<f16> = (0..2048)
        .map(|i| f16::from_f32((hash(i + 91) % 101) as f32 / 100.0 - 0.5))
        .collect();
    let weight = upload(&ctx, vec![2048], &w)?;
    for rows in [1, 2, 3, 4, 4096] {
        let count = rows * 2048;
        let a: Vec<f16> = (0..count)
            .map(|i| f16::from_f32(((hash(i as u32 + 31) % 1001) as i32 - 500) as f32 / 8192.0))
            .collect();
        let r: Vec<f16> = (0..count)
            .map(|i| {
                if i / 2048 == 2 {
                    -a[i]
                } else {
                    f16::from_f32(((hash(i as u32 + 731) % 1001) as i32 - 500) as f32 / 256.0)
                }
            })
            .collect();
        let addend = upload(&ctx, vec![rows, 2048], &a)?;
        for eps in [1.0e-6, 1.0e-3] {
            let residual = upload(&ctx, vec![rows, 2048], &r)?;
            let old_residual = upload(&ctx, vec![rows, 2048], &r)?;
            let normalized = output(&ctx, rows)?;
            let old_normalized = output(&ctx, rows)?;
            let fused = || {
                ops::mlp::add_rms_norm_prefill(&ctx, &addend, &residual, &weight, &normalized, eps)
            };
            let graph = apxinf_cuda_new::capture(&ctx, fused)?;
            for replay in 0..3 {
                graph.replay()?;
                ops::add_into(&ctx, &addend, &old_residual)?;
                ops::mlp::rms_norm(&ctx, &old_residual, &weight, &old_normalized, eps)?;
                let rb = bits(&residual)?;
                let yb = bits(&normalized)?;
                assert_eq!(
                    rb,
                    bits(&old_residual)?,
                    "residual rows={rows} replay={replay}"
                );
                assert_eq!(
                    yb,
                    bits(&old_normalized)?,
                    "norm rows={rows} replay={replay}"
                );
                assert!(rb.iter().chain(&yb).all(|&x| f16::from_bits(x).is_finite()));
                if replay == 0 {
                    let rounded: Vec<f16> = r
                        .iter()
                        .zip(&a)
                        .map(|(r, a)| f16::from_f32(r.to_f32() + a.to_f32()))
                        .collect();
                    assert_eq!(rb, rounded.iter().map(|x| x.to_bits()).collect::<Vec<_>>());
                    for row in [0, rows / 2, rows - 1] {
                        let scale = reference_scale(&rounded[row * 2048..(row + 1) * 2048], eps);
                        for col in [0, 31, 127, 511, 1024, 2047] {
                            let value = f16::from_f32(rounded[row * 2048 + col].to_f32() * scale);
                            let gain = f16::from_f32(1.0 + w[col].to_f32());
                            let expected = f16::from_f32(value.to_f32() * gain.to_f32());
                            assert!(
                                (ordered(yb[row * 2048 + col]) - ordered(expected.to_bits())).abs()
                                    <= 2
                            );
                        }
                    }
                }
            }
            assert_eq!(
                bits(&addend)?,
                a.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
            );
            assert_eq!(
                bits(&weight)?,
                w.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
            );
        }
    }
    // Rejections must leave all writable bytes unchanged.
    let rows = 4;
    let count = rows * 2048;
    let guard = f16::from_bits(0x3555);
    let parent = upload(&ctx, vec![count + 16], &vec![guard; count + 16])?;
    let aligned = CudaBuffer::from_tensor(&parent)
        .map_err(apxinf_core::Error::Cuda)?
        .view(16, count * 2)
        .map_err(apxinf_core::Error::Cuda)?
        .as_tensor(Shape::new(vec![rows, 2048]), DType::F16)
        .map_err(apxinf_core::Error::Cuda)?;
    let bad = offset_view(&parent, vec![rows, 2048])?;
    let addend = upload(&ctx, vec![rows, 2048], &vec![guard; count])?;
    let residual = upload(&ctx, vec![rows, 2048], &vec![guard; count])?;
    let normalized = upload(&ctx, vec![rows, 2048], &vec![guard; count])?;
    let bad_weight = offset_view(&parent, vec![2048])?;
    let before = bits(&parent)?;
    for (a, r, w, y) in [
        (&bad, &residual, &weight, &normalized),
        (&addend, &bad, &weight, &normalized),
        (&addend, &residual, &bad_weight, &normalized),
        (&addend, &residual, &weight, &bad),
        (&addend, &residual, &weight, &residual),
        (&residual, &residual, &weight, &normalized),
        (&addend, &residual, &weight, &addend),
    ] {
        assert!(ops::mlp::add_rms_norm_prefill(&ctx, a, r, w, y, 1e-6).is_err());
    }
    for eps in [f32::NAN, f32::INFINITY, -1.0] {
        assert!(ops::mlp::add_rms_norm_prefill(
            &ctx,
            &addend,
            &residual,
            &weight,
            &normalized,
            eps
        )
        .is_err());
    }
    for rows in [0, 5] {
        let t = output(&ctx, rows)?;
        assert!(ops::mlp::add_rms_norm_prefill(&ctx, &t, &t, &weight, &t, 1e-6).is_err());
    }
    let bf16 = CudaBuffer::alloc(count * 2, ctx.device_id())
        .map_err(apxinf_core::Error::Cuda)?
        .as_tensor(Shape::new(vec![4, 2048]), DType::BF16)
        .map_err(apxinf_core::Error::Cuda)?;
    assert!(ops::mlp::add_rms_norm_prefill(&ctx, &bf16, &bf16, &weight, &bf16, 1e-6).is_err());
    assert_eq!(bits(&parent)?, before);
    for t in [&addend, &residual, &normalized] {
        assert_eq!(bits(t)?, vec![guard.to_bits(); count]);
    }
    // Aligned offset bindings exercise real guard bytes around both writes.
    let out_parent = upload(&ctx, vec![count + 16], &vec![guard; count + 16])?;
    let out_view = CudaBuffer::from_tensor(&out_parent)
        .map_err(apxinf_core::Error::Cuda)?
        .view(16, count * 2)
        .map_err(apxinf_core::Error::Cuda)?
        .as_tensor(Shape::new(vec![4, 2048]), DType::F16)
        .map_err(apxinf_core::Error::Cuda)?;
    ops::mlp::add_rms_norm_prefill(&ctx, &addend, &aligned, &weight, &out_view, 1e-6)?;
    for t in [&parent, &out_parent] {
        let b = bits(t)?;
        assert!(b[..8]
            .iter()
            .chain(&b[count + 8..])
            .all(|&x| x == guard.to_bits()));
    }
    Ok(())
}
