//! Native low-bit products with FP16 boundaries. Synthetic values distinguish
//! IEEE half from BF16 pointer reinterpretation and have exact FP32 references.
use apxinf_core::{DType, Device, Error, Result, Shape, Tensor};
use apxinf_cuda_new::{ops, transfers, CudaBuffer, CudaContext};
fn host(shape: Vec<usize>, dtype: DType, value: u8) -> Result<Tensor> {
    let bytes = shape.iter().product::<usize>() * dtype.size_in_bytes();
    Tensor::from_raw(Shape::new(shape), dtype, Device::Cpu, vec![value; bytes])
}
fn output(ctx: &CudaContext, shape: Vec<usize>, dtype: DType) -> Result<Tensor> {
    let bytes = shape.iter().product::<usize>() * dtype.size_in_bytes();
    Ok(
        CudaBuffer::alloc_zeros_async(bytes, ctx.device_id(), ctx.stream())
            .map_err(Error::Cuda)?
            .as_tensor(Shape::new(shape), dtype)
            .map_err(Error::Cuda)?,
    )
}
#[test]
#[ignore = "exclusive SM101 CUDA device, explicit APXINF_FP16_TEST_RECIPES"]
fn native_low_bit_gemms_keep_half_boundaries_in_graphs() -> Result<()> {
    let path = std::path::PathBuf::from(
        std::env::var("APXINF_FP16_TEST_RECIPES").expect("explicit isolated tuning directory"),
    );
    assert!(path.is_absolute());
    let ctx = CudaContext::new_with_options(0, true, Some(&path)).map_err(Error::Cuda)?;
    assert_eq!(ctx.caps().sm, 101);
    // A non-square K/V projection catches CUTLASS B mode/stride inversion.
    let (m, n, k) = (16, 512, 2048);
    let a = transfers::to_cuda_on_stream(
        &ctx,
        Tensor::from_raw(
            Shape::new(vec![m, k]),
            DType::F8E4M3,
            Device::Cpu,
            (0..m * k)
                .map(|i| [0x38, 0x40, 0x30, 0xb8][i % k % 4])
                .collect(),
        )?,
    )?;
    let mut codes = vec![0u8; k * n];
    for (r, row) in codes.chunks_exact_mut(n).enumerate() {
        for (column, v) in row.iter_mut().enumerate() {
            *v = [0x38, 0x40, 0x30, 0xb8][(r + column) % 4];
        }
    }
    let b = transfers::to_cuda_on_stream(
        &ctx,
        Tensor::from_raw(Shape::new(vec![k, n]), DType::F8E4M3, Device::Cpu, codes)?,
    )?;
    let mut out = output(&ctx, vec![m, n], DType::F16)?;
    let session = ops::ExecutionSession::with_capacity(16 * 1024 * 1024, ctx.device_id())?;
    let mut launch = || {
        let mut args = ops::GemmArgs::new(&a, &b, &mut out);
        args.quantization = ops::GemmQuantization::Fp8UnitScale;
        args.alpha = 0.125;
        ops::gemm(&ctx, args)
    };
    ops::prepare_with_session(&session, &mut launch)?;
    let graph = apxinf_cuda_new::capture(&ctx, || ops::with_session(&session, &mut launch))?;
    for _ in 0..3 {
        graph.replay()?;
        ctx.synchronize().map_err(Error::Cuda)?;
        let h = transfers::to_cpu(&out)?;
        for (i, v) in h.as_f16()?.iter().enumerate() {
            let expected = [400.0, 96.0, -192.0, 96.0][i % n % 4];
            assert!(
                v.is_finite() && (v.to_f32() - expected).abs() <= 0.5,
                "non-square column {i}: {v}"
            );
        }
    }
    let (n, k) = (256, 256);
    let qhost = host(vec![n, k / 2], DType::E2M1Pair, 0x22)?;
    let sfhost = host(vec![n, k / 16], DType::F8E4M3, 0x38)?;
    let prepared =
        ops::PreparedBlockScaledWeight::from_checkpoint(&ctx, &qhost, &sfhost, 1024 * 1024)?;
    let global = transfers::to_cuda_on_stream(&ctx, Tensor::from_f32(vec![1], &[1.0])?)?;
    let fp8w = transfers::to_cuda_on_stream(&ctx, host(vec![k, n], DType::F8E4M3, 0x38)?)?;
    let fp4w = transfers::to_cuda_on_stream(&ctx, qhost)?;
    let weight_scales = output(
        &ctx,
        vec![ops::block_scale_buffer_bytes(n, k, 16)?],
        DType::F8E4M3,
    )?;
    let sfsource = transfers::to_cuda_on_stream(&ctx, sfhost)?;
    ops::pack_block_scales(
        &ctx,
        ops::PackBlockScalesArgs {
            source: &sfsource,
            output: &weight_scales,
            rows: n,
            k,
            block_size: 16,
        },
    )?;
    for m in [1, 4, 64] {
        let input = transfers::to_cuda_on_stream(
            &ctx,
            Tensor::from_f16(vec![m, k], &vec![half::f16::ONE; m * k])?,
        )?;
        let residual = transfers::to_cuda_on_stream(
            &ctx,
            Tensor::from_f16(vec![m, k], &vec![half::f16::from_f32(0.5); m * k])?,
        )?;
        ops::add_into(&ctx, &input, &residual)?;
        ctx.synchronize().map_err(Error::Cuda)?;
        assert!(transfers::to_cpu(&residual)?
            .as_f16()?
            .iter()
            .all(|v| v.to_f32() == 1.5));
        let gated = transfers::to_cuda_on_stream(
            &ctx,
            Tensor::from_f16(vec![m, 2 * k], &vec![half::f16::from_f32(0.5); m * 2 * k])?,
        )?;
        let activated = output(&ctx, vec![m, k], DType::F16)?;
        ops::swiglu_into(&ctx, &gated, &activated)?;
        ctx.synchronize().map_err(Error::Cuda)?;
        let expected =
            half::f16::from_f32(half::f16::from_f32(0.5 / (1.0 + (-0.5f32).exp())).to_f32() * 0.5);
        assert!(transfers::to_cpu(&activated)?
            .as_f16()?
            .iter()
            .all(|v| (v.to_f32() - expected.to_f32()).abs() < 0.00025));
        let fp8a = transfers::to_cuda_on_stream(&ctx, host(vec![m, k], DType::F8E4M3, 0x38)?)?;
        let packed =
            transfers::to_cuda_on_stream(&ctx, host(vec![m, k / 2], DType::E2M1Pair, 0x22)?)?;
        let act_scales = output(
            &ctx,
            vec![ops::block_scale_buffer_bytes(m, k, 16)?],
            DType::F8E4M3,
        )?;
        let source_scales =
            transfers::to_cuda_on_stream(&ctx, host(vec![m, k / 16], DType::F8E4M3, 0x38)?)?;
        ops::pack_block_scales(
            &ctx,
            ops::PackBlockScalesArgs {
                source: &source_scales,
                output: &act_scales,
                rows: m,
                k,
                block_size: 16,
            },
        )?;
        for kind in 0..4 {
            let mut out = output(&ctx, vec![m, n], DType::F16)?;
            let session = ops::ExecutionSession::with_capacity(16 * 1024 * 1024, ctx.device_id())?;
            let mut launch = || -> Result<()> {
                let args = match kind {
                    0 => {
                        let mut a = ops::GemmArgs::new(&fp8a, &fp8w, &mut out);
                        a.quantization = ops::GemmQuantization::Fp8UnitScale;
                        a
                    }
                    1 => ops::GemmArgs::block_quantized(
                        &packed,
                        &act_scales,
                        &fp4w,
                        &weight_scales,
                        16,
                        1.0,
                        &mut out,
                    ),
                    2 => ops::GemmArgs::prepared_weight_only(&input, &prepared, &global, &mut out),
                    _ => ops::GemmArgs::weight_only_block_quantized(
                        &input, &fp4w, &sfsource, &global, &mut out,
                    ),
                };
                ops::gemm(&ctx, args)
            };
            ops::prepare_with_session(&session, &mut launch)?;
            let graph =
                apxinf_cuda_new::capture(&ctx, || ops::with_session(&session, &mut launch))?;
            for _ in 0..3 {
                graph.replay()?;
                ctx.synchronize().map_err(Error::Cuda)?;
                let actual = transfers::to_cpu(&out)?;
                assert!(
                    actual
                        .as_f16()?
                        .iter()
                        .all(|v| v.is_finite() && (v.to_f32() - 256.0).abs() <= 0.25),
                    "m={m} kind={kind}"
                );
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "exclusive SM101 device; full-vocabulary FP16 Stage All and WMMA"]
fn fp16_full_head_specializations_match_exact_fp32_products() -> Result<()> {
    let path = std::path::PathBuf::from(
        std::env::var("APXINF_FP16_TEST_RECIPES").expect("explicit tuning directory"),
    );
    let ctx = CudaContext::new_with_options(0, true, Some(&path)).map_err(Error::Cuda)?;
    let (n, k) = (248320, 2048);
    let mut packed = vec![0u8; n * k / 2];
    for (row, values) in packed.chunks_exact_mut(k / 2).enumerate() {
        values.fill([0x22, 0x33, 0x44][row % 3]);
    }
    let weights = Tensor::from_raw(
        Shape::new(vec![n, k / 2]),
        DType::E2M1Pair,
        Device::Cpu,
        packed,
    )?;
    let scales = host(vec![n, k / 16], DType::F8E4M3, 0x38)?;
    let prepared = ops::PreparedBlockScaledWeight::from_checkpoint(
        &ctx,
        &weights,
        &scales,
        512 * 1024 * 1024,
    )?;
    let global = transfers::to_cuda_on_stream(&ctx, Tensor::from_f32(vec![1], &[0.125])?)?;
    for m in [1, 4] {
        let input_values: Vec<half::f16> = (0..m * k)
            .map(|i| half::f16::from_f32([1.0, 0.5, -1.0, 2.0][i / k]))
            .collect();
        let input =
            transfers::to_cuda_on_stream(&ctx, Tensor::from_f16(vec![m, k], &input_values)?)?;
        let mut out = output(&ctx, vec![m, n], DType::F16)?;
        let session = ops::ExecutionSession::with_capacity(16 * 1024 * 1024, ctx.device_id())?;
        let mut launch = || {
            ops::gemm(
                &ctx,
                ops::GemmArgs::prepared_weight_only(&input, &prepared, &global, &mut out),
            )
        };
        ops::prepare_with_session(&session, &mut launch)?;
        let graph = apxinf_cuda_new::capture(&ctx, || ops::with_session(&session, &mut launch))?;
        for _ in 0..3 {
            graph.replay()?;
            ctx.synchronize().map_err(Error::Cuda)?;
            let host = transfers::to_cpu(&out)?;
            for (i, value) in host.as_f16()?.iter().enumerate() {
                let expected = [256.0, 384.0, 512.0][i % n % 3] * [1.0, 0.5, -1.0, 2.0][i / n];
                assert!(
                    value.is_finite() && (value.to_f32() - expected).abs() <= 1.0,
                    "full head m={m} index={i} actual={value} expected={expected}"
                );
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "exclusive SM101 device; offline long-prefill NVFP4/F16 recipe preparation"]
fn fp16_prefill_nvfp4_offline_recipes_and_graphs() -> Result<()> {
    let path = std::path::PathBuf::from(
        std::env::var("APXINF_FP16_TEST_RECIPES").expect("explicit tuning directory"),
    );
    let ctx = CudaContext::new_with_options(0, true, Some(&path)).map_err(Error::Cuda)?;
    assert_eq!(ctx.caps().sm, 101);
    let bf16 = std::env::var("APXINF_FP16_PROBE_OUTPUT_BF16").as_deref() == Ok("1");
    let storage = if bf16 { DType::BF16 } else { DType::F16 };
    for (n, k) in [(512, 2048), (2048, 512)] {
        let weight =
            transfers::to_cuda_on_stream(&ctx, host(vec![n, k / 2], DType::E2M1Pair, 0x22)?)?;
        let ws = output(
            &ctx,
            vec![ops::block_scale_buffer_bytes(n, k, 16)?],
            DType::F8E4M3,
        )?;
        let ws_src =
            transfers::to_cuda_on_stream(&ctx, host(vec![n, k / 16], DType::F8E4M3, 0x38)?)?;
        ops::pack_block_scales(
            &ctx,
            ops::PackBlockScalesArgs {
                source: &ws_src,
                output: &ws,
                rows: n,
                k,
                block_size: 16,
            },
        )?;
        for m in [16384, 4096] {
            eprintln!("NVFP4 offline M={m} N={n} K={k}");
            let a =
                transfers::to_cuda_on_stream(&ctx, host(vec![m, k / 2], DType::E2M1Pair, 0x22)?)?;
            let scales = output(
                &ctx,
                vec![ops::block_scale_buffer_bytes(m, k, 16)?],
                DType::F8E4M3,
            )?;
            let src =
                transfers::to_cuda_on_stream(&ctx, host(vec![m, k / 16], DType::F8E4M3, 0x38)?)?;
            ops::pack_block_scales(
                &ctx,
                ops::PackBlockScalesArgs {
                    source: &src,
                    output: &scales,
                    rows: m,
                    k,
                    block_size: 16,
                },
            )?;
            let mut out = output(&ctx, vec![m, n], storage)?;
            let session = ops::ExecutionSession::with_capacity(16 * 1024 * 1024, ctx.device_id())?;
            let mut launch = || {
                ops::gemm(
                    &ctx,
                    ops::GemmArgs::block_quantized(&a, &scales, &weight, &ws, 16, 0.125, &mut out),
                )
            };
            ops::prepare_with_session(&session, &mut launch)?;
            let graph =
                apxinf_cuda_new::capture(&ctx, || ops::with_session(&session, &mut launch))?;
            for _ in 0..3 {
                graph.replay()?;
                ctx.synchronize().map_err(Error::Cuda)?;
                assert!({
                    let h = transfers::to_cpu(&out)?;
                    let v: Vec<f32> = if bf16 {
                        h.as_bf16()?.iter().map(|v| v.to_f32()).collect()
                    } else {
                        h.as_f16()?.iter().map(|v| v.to_f32()).collect()
                    };
                    v.iter().all(|v| v.is_finite() && *v == k as f32 * 0.125)
                });
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "exclusive SM101 device; offline FP16 full/suffix attention recipe preparation"]
fn fp16_prefill_attention_offline_recipes_and_graphs() -> Result<()> {
    let path = std::path::PathBuf::from(
        std::env::var("APXINF_FP16_TEST_RECIPES").expect("explicit tuning directory"),
    );
    let ctx = CudaContext::new_with_options(0, true, Some(&path)).map_err(Error::Cuda)?;
    assert_eq!(ctx.caps().sm, 101);
    for (q, k) in [(16384, 16384), (4096, 20480)] {
        eprintln!("FP16 KV offline Q={q} K={k}, causal suffix start={}", k - q);
        let query = output(&ctx, vec![1, q, 16, 256], DType::F16)?;
        let key = output(&ctx, vec![1, k, 2, 256], DType::F16)?;
        let value = transfers::to_cuda_on_stream(
            &ctx,
            Tensor::from_f16(
                vec![1, k, 2, 256],
                &vec![half::f16::from_f32(0.25); k * 2 * 256],
            )?,
        )?;
        let mut out = output(&ctx, vec![1, q, 16, 256], DType::F16)?;
        let session = ops::ExecutionSession::with_capacity(16 * 1024 * 1024, ctx.device_id())?;
        let mut launch = || {
            ops::kv_cache_attention(
                &ctx,
                ops::KvCacheAttentionArgs::new(&query, &key, &value, &mut out),
            )
        };
        ops::prepare_with_session(&session, &mut launch)?;
        let graph = apxinf_cuda_new::capture(&ctx, || ops::with_session(&session, &mut launch))?;
        for _ in 0..3 {
            graph.replay()?;
            ctx.synchronize().map_err(Error::Cuda)?;
            assert!(transfers::to_cpu(&out)?
                .as_f16()?
                .iter()
                .all(|v| v.is_finite() && (v.to_f32() - 0.25).abs() < 0.0005));
        }
    }
    Ok(())
}

#[test]
#[ignore = "exclusive SM101 device; FP16 dynamic KV correctness and short timing screen"]
fn fp16_dynamic_kv_graph_reference_and_timing_screen() -> Result<()> {
    let path = std::path::PathBuf::from(
        std::env::var("APXINF_FP16_TEST_RECIPES").expect("explicit isolated recipe directory"),
    );
    let ctx = CudaContext::new_with_options(0, true, Some(&path)).map_err(Error::Cuda)?;
    let capacity: usize = std::env::var("APXINF_FP16_KV_CAPACITY")
        .unwrap_or_else(|_| "21632".into())
        .parse()
        .unwrap();
    let (qh, kh, d) = (16, 2, 256);
    let q: Vec<half::f16> = (0..qh * d)
        .map(|i| half::f16::from_f32(((i / d * 5 + i % d * 3) % 17) as f32 / 16.0 - 0.5))
        .collect();
    let k: Vec<half::f16> = (0..capacity * kh * d)
        .map(|i| {
            half::f16::from_f32(
                ((i / (kh * d) * 7 + i / d % kh * 11 + i % d * 3) % 19) as f32 / 16.0 - 0.5625,
            )
        })
        .collect();
    let v: Vec<half::f16> = (0..capacity * kh * d)
        .map(|i| {
            half::f16::from_f32(
                ((i / (kh * d) * 13 + i / d % kh * 7 + i % d * 5) % 23) as f32 / 16.0 - 0.6875
                    + (i / d % kh) as f32 * 0.125
                    + (i % d % 5) as f32 * 0.0625,
            )
        })
        .collect();
    let query = transfers::to_cuda_on_stream(&ctx, Tensor::from_f16(vec![1, 1, qh, d], &q)?)?;
    let key = transfers::to_cuda_on_stream(&ctx, Tensor::from_f16(vec![1, capacity, kh, d], &k)?)?;
    let value =
        transfers::to_cuda_on_stream(&ctx, Tensor::from_f16(vec![1, capacity, kh, d], &v)?)?;
    let mut out = output(&ctx, vec![1, 1, qh, d], DType::F16)?;
    let meta = ops::KvCacheDecodeMeta::new(ctx.device_id(), capacity)?;
    meta.update(1, 0)?;
    let session = ops::ExecutionSession::with_capacity(16 * 1024 * 1024, ctx.device_id())?;
    let mut launch = || {
        ops::kv_cache_attention(
            &ctx,
            ops::KvCacheAttentionArgs::new(&query, &key, &value, &mut out).with_decode_meta(&meta),
        )
    };
    ops::prepare_with_session(&session, &mut launch)?;
    let graph = apxinf_cuda_new::capture(&ctx, || ops::with_session(&session, &mut launch))?;
    let mut observed = Vec::new();
    for (valid, start) in [
        (1, 0),
        (127, 126),
        (4096, 4095),
        (20481, 20480),
        (21507, 31),
    ] {
        let valid = valid.min(capacity);
        let start = start.min(valid - 1);
        meta.update(valid, start)?;
        graph.replay()?;
        ctx.synchronize().map_err(Error::Cuda)?;
        let host = transfers::to_cpu(&out)?;
        let a = host.as_f16()?;
        for v in a {
            observed.extend_from_slice(&v.to_bits().to_le_bytes());
        }
        assert!(a.iter().all(|v| v.is_finite()));
        let count = valid.min(start + 1);
        for h in 0..qh {
            let kvh = h / (qh / kh);
            let scores: Vec<f64> = (0..count)
                .map(|t| {
                    let mut dot = 0.0f32;
                    for dim in 0..d {
                        dot += q[h * d + dim].to_f32() * k[(t * kh + kvh) * d + dim].to_f32();
                    }
                    (dot / 16.0) as f64
                })
                .collect();
            let max = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let probabilities: Vec<f64> = scores.iter().map(|s| (s - max).exp()).collect();
            let z = probabilities.iter().sum::<f64>();
            for dim in [0, 7, 255] {
                let reference = (0..count)
                    .map(|t| probabilities[t] * v[(t * kh + kvh) * d + dim].to_f32() as f64)
                    .sum::<f64>()
                    / z;
                assert!(
                    (a[h * d + dim].to_f32() as f64 - reference).abs() < 0.0005,
                    "valid={valid} start={start} h={h} dim={dim}"
                );
            }
        }
    }
    if let Some(path) = std::env::var_os("APXINF_FP16_DYNAMIC_REFERENCE") {
        let path = std::path::PathBuf::from(path);
        if path.exists() {
            assert_eq!(
                std::fs::read(path)?,
                observed,
                "dynamic FP16 Graph outputs must match the original arithmetic"
            );
        } else {
            std::fs::write(path, observed)?;
        }
    }
    let time_valid = 20481.min(capacity);
    meta.update(time_valid, time_valid - 1)?;
    for _ in 0..2 {
        graph.replay()?;
        ctx.synchronize().map_err(Error::Cuda)?;
    }
    let mut ms = Vec::new();
    for _ in 0..3 {
        let begin = std::time::Instant::now();
        graph.replay()?;
        ctx.synchronize().map_err(Error::Cuda)?;
        ms.push(begin.elapsed().as_secs_f64() * 1000.0);
    }
    eprintln!("FP16_DYNAMIC_KV_SCREEN_MS={ms:?}; capacity={capacity} valid={time_valid} qh={qh} kvh={kh} d={d}; 2 warmups/3 measurements; not model performance");
    assert_eq!(transfers::to_cpu(&query)?.as_f16()?, q.as_slice());
    assert_eq!(transfers::to_cpu(&key)?.as_f16()?, k.as_slice());
    assert_eq!(transfers::to_cpu(&value)?.as_f16()?, v.as_slice());
    Ok(())
}
