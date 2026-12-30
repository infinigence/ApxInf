//! Independent FP8 rows retain the scalar reduction order without aliasing or Graph writes outside their output.

#[test]
fn fp8_rows_preserve_scalar_arithmetic_guards_and_graph_replay(
) -> Result<(), Box<dyn std::error::Error>> {
    use apxinf_core::{DType, Device, Shape, Tensor};
    use apxinf_cuda_new::{capture, ops, transfers, CudaBuffer, CudaContext};
    use half::bf16;
    let ctx = CudaContext::new(0)?;
    let mut seed = 0x3548u32;
    let mut codes = |count: usize| -> Vec<u8> {
        (0..count)
            .map(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                let code = (seed >> 24) as u8;
                if code & 0x7f == 0x7f {
                    code ^ 1
                } else {
                    code
                }
            })
            .collect()
    };
    let fp8 = |code: u8| -> f64 {
        let e = ((code >> 3) & 15) as i32;
        let f = (code & 7) as f64;
        let value = if e == 0 {
            f / 512.0
        } else {
            (1.0 + f / 8.0) * 2f64.powi(e - 7)
        };
        if code & 128 == 0 {
            value
        } else {
            -value
        }
    };
    let guard = 32;
    let sentinel = bf16::from_f32(-777.0).to_bits();
    let mut cases = 0;
    for (n, k) in [
        (1usize, 16usize),
        (33, 528),
        (128, 512),
        (8192, 2048),
        (4096, 2048),
        (2048, 4096),
        (512, 2048),
    ] {
        let weight_codes = codes(n * k);
        let w = transfers::to_cuda_on_stream(
            &ctx,
            Tensor::from_raw(
                Shape::new(vec![n, k]),
                DType::F8E4M3,
                Device::Cpu,
                weight_codes.clone(),
            )?,
        )?;
        for rows in [2usize, 3, 4] {
            let activation_codes = codes(rows * k);
            let a = transfers::to_cuda_on_stream(
                &ctx,
                Tensor::from_raw(
                    Shape::new(vec![rows, k]),
                    DType::F8E4M3,
                    Device::Cpu,
                    activation_codes.clone(),
                )?,
            )?;
            for alpha in [1.0f32, 0.0625, -0.5] {
                let guard_bytes: Vec<u8> = std::iter::repeat_n(sentinel, rows * n + 2 * guard)
                    .flat_map(u16::to_le_bytes)
                    .collect();
                let guarded = transfers::to_cuda_on_stream(
                    &ctx,
                    Tensor::from_raw(
                        Shape::new(vec![rows * n + 2 * guard]),
                        DType::BF16,
                        Device::Cpu,
                        guard_bytes.clone(),
                    )?,
                )?;
                let output = CudaBuffer::from_tensor(&guarded)?
                    .view(guard * 2, rows * n * 2)?
                    .as_tensor(Shape::new(vec![rows, n]), DType::BF16)?;
                let reference = transfers::to_cuda_on_stream(
                    &ctx,
                    Tensor::from_raw(
                        Shape::new(vec![rows, n]),
                        DType::BF16,
                        Device::Cpu,
                        vec![0; rows * n * 2],
                    )?,
                )?;
                for row in 0..rows {
                    let ar = CudaBuffer::from_tensor(&a)?
                        .view(row * k, k)?
                        .as_tensor(Shape::new(vec![k]), DType::F8E4M3)?;
                    let yr = CudaBuffer::from_tensor(&reference)?
                        .view(row * n * 2, n * 2)?
                        .as_tensor(Shape::new(vec![n]), DType::BF16)?;
                    ops::scaled_gemv(&ctx, &w, &ar, &yr, alpha)?;
                }
                let expected = transfers::to_cpu(&reference)?;
                let expected_bits: Vec<_> =
                    expected.as_bf16()?.iter().map(|x| x.to_bits()).collect();
                ops::scaled_gemv(&ctx, &w, &a, &output, alpha)?;
                let check = || -> Result<(), Box<dyn std::error::Error>> {
                    let host = transfers::to_cpu(&guarded)?;
                    let bits: Vec<_> = host.as_bf16()?.iter().map(|x| x.to_bits()).collect();
                    assert!(
                        bits[..guard]
                            .iter()
                            .chain(&bits[guard + rows * n..])
                            .all(|&x| x == sentinel),
                        "FP8 row output guard"
                    );
                    assert_eq!(
                        &bits[guard..guard + rows * n],
                        expected_bits.as_slice(),
                        "FP8 row reduction mismatch M{rows}/N{n}/K{k}/alpha{alpha}"
                    );
                    assert!(host.as_bf16()?.iter().all(|x| x.is_finite()));
                    for row in [0, rows - 1] {
                        for col in [0, n - 1] {
                            let mut sum = 0f64;
                            let mut absolute = 0f64;
                            for j in 0..k {
                                let product = fp8(activation_codes[row * k + j])
                                    * fp8(weight_codes[col * k + j]);
                                sum += product;
                                absolute += product.abs();
                            }
                            let exact = sum * f64::from(alpha);
                            let t = (k + 32) as f64 * 2f64.powi(-24);
                            let gamma = t / (1.0 - t);
                            let bound = exact.abs() * 2f64.powi(-8)
                                + 2.0 * gamma * absolute * f64::from(alpha).abs()
                                + 1e-30;
                            let actual = host.as_bf16()?[guard + row * n + col].to_f64();
                            assert!(
                                (actual - exact).abs() <= bound,
                                "independent FP64 dot bound"
                            );
                        }
                    }
                    Ok(())
                };
                check()?;
                let graph = capture(&ctx, || ops::scaled_gemv(&ctx, &w, &a, &output, alpha))?;
                for _ in 0..2 {
                    transfers::copy_cpu_to_cuda_on_stream(
                        &ctx,
                        Tensor::from_raw(
                            Shape::new(vec![rows * n + 2 * guard]),
                            DType::BF16,
                            Device::Cpu,
                            guard_bytes.clone(),
                        )?,
                        &guarded,
                    )?;
                    graph.replay()?;
                    check()?;
                }
                if n == 1 && k == 16 && alpha == 1.0 && rows == 2 {
                    let aliased = CudaBuffer::from_tensor(&a)?
                        .view(0, rows * n * 2)?
                        .as_tensor(Shape::new(vec![rows, n]), DType::BF16)?;
                    assert!(ops::scaled_gemv(&ctx, &w, &a, &aliased, alpha).is_err());
                    let five = transfers::to_cuda_on_stream(
                        &ctx,
                        Tensor::from_raw(
                            Shape::new(vec![5, k]),
                            DType::F8E4M3,
                            Device::Cpu,
                            vec![0; 5 * k],
                        )?,
                    )?;
                    assert!(ops::scaled_gemv(&ctx, &w, &five, &output, alpha).is_err());
                }
                cases += 1;
            }
            assert_eq!(
                transfers::to_cpu(&a)?.storage().as_cpu().unwrap(),
                activation_codes.as_slice()
            );
        }
        assert_eq!(
            transfers::to_cpu(&w)?.storage().as_cpu().unwrap(),
            weight_codes.as_slice()
        );
    }
    assert_eq!(cases, 63);
    Ok(())
}

#[test]
fn fp8_rows_changed_inputs_keep_scalar_bits() -> Result<(), Box<dyn std::error::Error>> {
    use apxinf_core::{DType, Device, Shape, Tensor};
    use apxinf_cuda_new::{capture, ops, transfers, CudaBuffer, CudaContext};
    let ctx = CudaContext::new(0)?;
    let mut seed = 0x37ab91u32;
    let mut codes = |count: usize| -> Vec<u8> {
        (0..count)
            .map(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                let code = (seed >> 24) as u8;
                if code & 127 == 127 {
                    code ^ 1
                } else {
                    code
                }
            })
            .collect()
    };
    for (n, k) in [
        (8192usize, 2048usize),
        (4096, 2048),
        (2048, 4096),
        (512, 2048),
    ] {
        let weight_codes = codes(n * k);
        let w = transfers::to_cuda_on_stream(
            &ctx,
            Tensor::from_raw(
                Shape::new(vec![n, k]),
                DType::F8E4M3,
                Device::Cpu,
                weight_codes.clone(),
            )?,
        )?;
        let initial = codes(4 * k);
        let a = transfers::to_cuda_on_stream(
            &ctx,
            Tensor::from_raw(Shape::new(vec![4, k]), DType::F8E4M3, Device::Cpu, initial)?,
        )?;
        let output = transfers::to_cuda_on_stream(
            &ctx,
            Tensor::from_raw(
                Shape::new(vec![4, n]),
                DType::BF16,
                Device::Cpu,
                vec![0; 8 * n],
            )?,
        )?;
        let reference = transfers::to_cuda_on_stream(
            &ctx,
            Tensor::from_raw(
                Shape::new(vec![4, n]),
                DType::BF16,
                Device::Cpu,
                vec![0; 8 * n],
            )?,
        )?;
        let alpha = 0.00013;
        ops::scaled_gemv(&ctx, &w, &a, &output, alpha)?;
        let graph = capture(&ctx, || ops::scaled_gemv(&ctx, &w, &a, &output, alpha))?;
        for _ in 0..3 {
            let changed = codes(4 * k);
            transfers::copy_cpu_to_cuda_on_stream(
                &ctx,
                Tensor::from_raw(
                    Shape::new(vec![4, k]),
                    DType::F8E4M3,
                    Device::Cpu,
                    changed.clone(),
                )?,
                &a,
            )?;
            for row in 0..4 {
                let ar = CudaBuffer::from_tensor(&a)?
                    .view(row * k, k)?
                    .as_tensor(Shape::new(vec![k]), DType::F8E4M3)?;
                let yr = CudaBuffer::from_tensor(&reference)?
                    .view(row * n * 2, n * 2)?
                    .as_tensor(Shape::new(vec![n]), DType::BF16)?;
                ops::scaled_gemv(&ctx, &w, &ar, &yr, alpha)?;
            }
            graph.replay()?;
            assert_eq!(
                transfers::to_cpu(&output)?.storage().as_cpu().unwrap(),
                transfers::to_cpu(&reference)?.storage().as_cpu().unwrap()
            );
            assert_eq!(transfers::to_cpu(&a)?.storage().as_cpu().unwrap(), changed);
        }
        assert_eq!(
            transfers::to_cpu(&w)?.storage().as_cpu().unwrap(),
            weight_codes
        );
    }
    Ok(())
}
