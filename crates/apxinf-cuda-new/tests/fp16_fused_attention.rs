//! FP16 specializations of the existing Qwen suffix/MR attention cores.
//! These device tests require an exclusive board lease supplied by the runner.
use apxinf_core::{DType, Result, Tensor};
use apxinf_cuda_new::{ops, transfers, CudaBuffer, CudaContext};
use half::f16;
fn out(ctx: &CudaContext, shape: Vec<usize>, dtype: DType) -> Result<Tensor> {
    let n = shape.iter().product::<usize>() * dtype.size_in_bytes();
    CudaBuffer::alloc(n, ctx.device_id())
        .map_err(apxinf_core::Error::Cuda)?
        .as_tensor(apxinf_core::Shape::new(shape), dtype)
        .map_err(apxinf_core::Error::Cuda)
}
fn upload(ctx: &CudaContext, shape: Vec<usize>, data: &[f16]) -> Result<Tensor> {
    transfers::to_cuda_on_stream(ctx, Tensor::from_f16(shape, data)?)
}
fn vals(t: &Tensor) -> Result<Vec<f16>> {
    Ok(transfers::to_cpu(t)?.as_f16()?.to_vec())
}
fn fixture(n: usize, salt: usize) -> Vec<f16> {
    (0..n)
        .map(|i| {
            f16::from_f32(
                ((i * 7 + i / 256 * salt + i / 512 * 3 + salt) % 31) as f32 / 32.0 - 0.46875,
            )
        })
        .collect()
}

#[test]
#[ignore = "SM101/14SM; stream-ordered append, changing positions, exact cache/partials, retained Graph bindings; external lease"]
fn fp16_append_decode_exact_cache_and_graph_lifetime() -> Result<()> {
    use apxinf_core::{Error, Shape};
    let ctx = CudaContext::new(0).map_err(Error::Cuda)?;
    assert_eq!((ctx.caps().sm, ctx.caps().multiprocessor_count), (101, 14));
    let cap = 21632;
    let q = upload(&ctx, vec![4, 16, 256], &fixture(4 * 4096, 3))?;
    let g = upload(&ctx, vec![4, 16, 256], &fixture(4 * 4096, 5))?;
    let key = upload(&ctx, vec![4, 2, 256], &fixture(4 * 512, 7))?;
    let value = upload(&ctx, vec![4, 2, 256], &fixture(4 * 512, 11))?;
    let mut expected_k = fixture(cap * 512, 13);
    let mut expected_v = fixture(cap * 512, 17);
    let k = upload(&ctx, vec![cap, 2, 256], &expected_k)?;
    let v = upload(&ctx, vec![cap, 2, 256], &expected_v)?;
    let pos = transfers::to_cuda_on_stream(
        &ctx,
        Tensor::from_i32(vec![4], &[16380, 16381, 16382, 16383])?,
    )?;
    let ws = scratch(&ctx, 4, cap)?;
    let o = out(&ctx, vec![4, 16, 256], DType::F16)?;
    let state = ops::Qwen35Fp16AppendState::new(&ctx, cap)?.expect("supported device");
    let appended = || {
        ops::qwen35_decode_attention_append(
            &ctx,
            ops::Qwen35Fp16AppendArgs {
                query: &q,
                gate: Some(&g),
                key: &key,
                value: &value,
                positions: &pos,
                cache: ops::Qwen35Fp16KvCache { key: &k, value: &v },
                scratch: ops::Qwen35DynamicDecodeScratch {
                    partial_max: &ws.0,
                    partial_sum: &ws.1,
                    partial_output: &ws.2,
                },
                output: &o,
                state: &state,
            },
        )
    };
    appended()?;
    ctx.synchronize().map_err(Error::Cuda)?;
    let graph = apxinf_cuda_new::capture(&ctx, appended)?;
    let bytes = |t: &Tensor| -> Result<Vec<u8>> {
        let b = CudaBuffer::from_tensor(t).map_err(Error::Cuda)?;
        let mut raw = vec![0; b.len()];
        b.copy_to_host(&mut raw).map_err(Error::Cuda)?;
        Ok(raw)
    };
    let upload_existing = |t: &Tensor, data: &[f16]| -> Result<()> {
        let raw: Vec<_> = data
            .iter()
            .flat_map(|v| v.to_bits().to_ne_bytes())
            .collect();
        CudaBuffer::from_tensor(t)
            .map_err(Error::Cuda)?
            .copy_from_host_on(&raw, ctx.stream())
            .map_err(Error::Cuda)
    };
    let poison = || -> Result<()> {
        for t in [&ws.0, &ws.1, &ws.2, &o] {
            CudaBuffer::from_tensor(t)
                .map_err(Error::Cuda)?
                .fill_async(0xff, ctx.stream())
                .map_err(Error::Cuda)?;
        }
        Ok(())
    };
    // Warm-up wrote the first four rows. Keep the independent CPU cache image
    // synchronized before checking every later complete cache allocation.
    expected_k[16380 * 512..16384 * 512].copy_from_slice(&fixture(4 * 512, 7));
    expected_v[16380 * 512..16384 * 512].copy_from_slice(&fixture(4 * 512, 11));
    for (case, valid) in [
        16384usize, 16385, 20479, 20480, 20481, 20484, 20735, 20736, 20737, 20991, 20992, 20993,
        21247, 21248, 21249, 21503, 21504, 21505, 21507,
    ]
    .into_iter()
    .enumerate()
    {
        let start = valid - 4;
        let qh = fixture(4 * 4096, case * 7 + 19);
        let gh = fixture(4 * 4096, case * 11 + 23);
        let kh = fixture(4 * 512, case * 13 + 29);
        let vh = fixture(4 * 512, case * 17 + 31);
        for (t, values) in [(&q, &qh), (&g, &gh), (&key, &kh), (&value, &vh)] {
            upload_existing(t, values)?;
        }
        let positions: Vec<_> = (start as i32..start as i32 + 4)
            .flat_map(i32::to_ne_bytes)
            .collect();
        CudaBuffer::from_tensor(&pos)
            .map_err(Error::Cuda)?
            .copy_from_host_on(&positions, ctx.stream())
            .map_err(Error::Cuda)?;
        expected_k[start * 512..valid * 512].copy_from_slice(&kh);
        expected_v[start * 512..valid * 512].copy_from_slice(&vh);
        for (src, dst) in [(&key, &k), (&value, &v)] {
            let dst = CudaBuffer::from_tensor(dst)
                .map_err(Error::Cuda)?
                .view(start * 1024, 4096)
                .map_err(Error::Cuda)?
                .as_tensor(Shape::new(vec![4, 2, 256]), DType::F16)
                .map_err(Error::Cuda)?;
            transfers::copy_cuda_to_cuda(&ctx, src, &dst)?;
        }
        poison()?;
        launch(&ctx, valid, &q, Some(&g), &k, &v, None, &ws, &o)?;
        ctx.synchronize().map_err(Error::Cuda)?;
        let expected = [bytes(&o)?, bytes(&ws.0)?, bytes(&ws.1)?, bytes(&ws.2)?];
        poison()?;
        graph.replay()?;
        ctx.synchronize().map_err(Error::Cuda)?;
        assert_eq!(
            [bytes(&o)?, bytes(&ws.0)?, bytes(&ws.1)?, bytes(&ws.2)?],
            expected,
            "valid={valid}"
        );
        assert_eq!(vals(&k)?, expected_k);
        assert_eq!(vals(&v)?, expected_v);
        assert_eq!(vals(&q)?, qh);
        assert_eq!(vals(&g)?, gh);
        assert_eq!(vals(&key)?, kh);
        assert_eq!(vals(&value)?, vh);
        assert_eq!(bytes(&pos)?, positions);
        assert!(vals(&o)?.iter().all(|v| v.is_finite()));
    }
    drop(graph);
    // The captured public operator must retain all bound storage and its
    // hidden metadata when the caller releases every other owning handle.
    let (retained, expected) = {
        let state = ops::Qwen35Fp16AppendState::new(&ctx, cap)?.unwrap();
        let call = || {
            ops::qwen35_decode_attention_append(
                &ctx,
                ops::Qwen35Fp16AppendArgs {
                    query: &q,
                    gate: Some(&g),
                    key: &key,
                    value: &value,
                    positions: &pos,
                    cache: ops::Qwen35Fp16KvCache { key: &k, value: &v },
                    scratch: ops::Qwen35DynamicDecodeScratch {
                        partial_max: &ws.0,
                        partial_sum: &ws.1,
                        partial_output: &ws.2,
                    },
                    output: &o,
                    state: &state,
                },
            )
        };
        call()?;
        ctx.synchronize().map_err(Error::Cuda)?;
        let expected = bytes(&o)?;
        let graph = apxinf_cuda_new::capture(&ctx, call)?;
        (graph, expected)
    };
    drop((q, g, key, value, pos, k, v, ws, state));
    for _ in 0..3 {
        retained.replay()?;
        ctx.synchronize().map_err(Error::Cuda)?;
        assert_eq!(bytes(&o)?, expected);
    }
    Ok(())
}
fn expected(
    q: &[f16],
    k: &[f16],
    v: &[f16],
    valid: usize,
    heads: &[usize],
) -> Vec<(usize, usize, f32)> {
    let mut result = Vec::new();
    for &h in heads {
        let kh = h / 8;
        let mut scores = Vec::with_capacity(valid);
        for t in 0..valid {
            let mut s = 0f32;
            for d in 0..256 {
                s += q[h * 256 + d].to_f32() * k[(t * 2 + kh) * 256 + d].to_f32();
            }
            scores.push(s as f64 / 16.0);
        }
        let max = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let p: Vec<f64> = scores.iter().map(|s| (s - max).exp()).collect();
        let z = p.iter().sum::<f64>();
        for d in [0, 7, 129, 255] {
            let r = (0..valid)
                .map(|t| p[t] * v[(t * 2 + kh) * 256 + d].to_f32() as f64)
                .sum::<f64>()
                / z;
            result.push((h, d, r as f32));
        }
    }
    result
}
fn scratch(ctx: &CudaContext, rows: usize, cap: usize) -> Result<(Tensor, Tensor, Tensor)> {
    let s = ops::qwen35_dynamic_decode_max_splits(cap)?;
    Ok((
        out(ctx, vec![rows * 16, s], DType::F32)?,
        out(ctx, vec![rows * 16, s], DType::F32)?,
        out(ctx, vec![rows * 16, s, 256], DType::F32)?,
    ))
}
fn launch(
    ctx: &CudaContext,
    valid: usize,
    q: &Tensor,
    g: Option<&Tensor>,
    k: &Tensor,
    v: &Tensor,
    meta: Option<&ops::KvCacheDecodeMeta>,
    ws: &(Tensor, Tensor, Tensor),
    o: &Tensor,
) -> Result<()> {
    ops::qwen35_decode_attention(
        ctx,
        valid,
        q,
        g,
        ops::Qwen35Fp16KvCache { key: k, value: v },
        meta,
        ops::Qwen35DynamicDecodeScratch {
            partial_max: &ws.0,
            partial_sum: &ws.1,
            partial_output: &ws.2,
        },
        o,
    )
}
#[test]
#[ignore = "SM101; CPU reference, scalar/batch parity, tails, read-only, Graph; external lease"]
fn fp16_fused_decode_reference_and_graph() -> Result<()> {
    let ctx = CudaContext::new(0).map_err(apxinf_core::Error::Cuda)?;
    let cap = 21507;
    let kh = fixture(cap * 512, 11);
    let vh = fixture(cap * 512, 17);
    let k = upload(&ctx, vec![cap, 2, 256], &kh)?;
    let v = upload(&ctx, vec![cap, 2, 256], &vh)?;
    for valid in [1, 127, 128, 129, 255, 256, 257, 8192, 8193, 20480, 21507] {
        for rows in [1, 2, 3, 4].into_iter().filter(|r| *r <= valid) {
            let qh = fixture(rows * 4096, 5);
            let gh = fixture(rows * 4096, 9);
            let q = upload(&ctx, vec![rows, 16, 256], &qh)?;
            let g = upload(&ctx, vec![rows, 16, 256], &gh)?;
            let o = out(&ctx, vec![rows, 16, 256], DType::F16)?;
            let ws = scratch(&ctx, rows, cap)?;
            launch(&ctx, valid, &q, Some(&g), &k, &v, None, &ws, &o)?;
            let eager = vals(&o)?;
            assert!(eager.iter().all(|v| v.is_finite()));
            for row in 0..rows {
                for (h, d, reference) in expected(
                    &qh[row * 4096..(row + 1) * 4096],
                    &kh,
                    &vh,
                    valid - rows + row + 1,
                    &[0, 7, 8, 15],
                ) {
                    let index = row * 4096 + h * 256 + d;
                    let rounded = f16::from_f32(reference).to_f32();
                    let expected = rounded / (1.0 + (-gh[index].to_f32()).exp());
                    assert!(
                        (eager[index].to_f32() - expected).abs() < 0.0005,
                        "valid={valid} rows={rows} row={row} h={h} dim={d}"
                    );
                }
                let qr = upload(&ctx, vec![1, 16, 256], &qh[row * 4096..(row + 1) * 4096])?;
                let gr = upload(&ctx, vec![1, 16, 256], &gh[row * 4096..(row + 1) * 4096])?;
                let one = out(&ctx, vec![1, 16, 256], DType::F16)?;
                let w1 = scratch(&ctx, 1, cap)?;
                launch(
                    &ctx,
                    valid - rows + row + 1,
                    &qr,
                    Some(&gr),
                    &k,
                    &v,
                    None,
                    &w1,
                    &one,
                )?;
                assert_eq!(
                    &eager[row * 4096..(row + 1) * 4096],
                    vals(&one)?.as_slice(),
                    "scalar/batch valid={valid} rows={rows} row={row}"
                );
            }
            let graph = apxinf_cuda_new::capture(&ctx, || {
                launch(&ctx, valid, &q, Some(&g), &k, &v, None, &ws, &o)
            })?;
            for _ in 0..3 {
                graph.replay()?;
                ctx.synchronize().map_err(apxinf_core::Error::Cuda)?;
                assert_eq!(vals(&o)?, eager);
            }
            assert_eq!(vals(&q)?, qh);
            assert_eq!(vals(&g)?, gh);
        }
    }
    assert_eq!(vals(&k)?, kh);
    assert_eq!(vals(&v)?, vh);
    Ok(())
}
#[test]
#[ignore = "SM101; fixed-address draft metadata, earlier causal query, Graph replay, reference; external lease"]
fn fp16_fused_dynamic_metadata_graph() -> Result<()> {
    let ctx = CudaContext::new(0).map_err(apxinf_core::Error::Cuda)?;
    for cap in [127, 128, 129, 21507] {
        let qh = fixture(4096, 5);
        let kh = fixture(cap * 512, 11);
        let vh = fixture(cap * 512, 17);
        let q = upload(&ctx, vec![1, 16, 256], &qh)?;
        let k = upload(&ctx, vec![cap, 2, 256], &kh)?;
        let v = upload(&ctx, vec![cap, 2, 256], &vh)?;
        let o = out(&ctx, vec![1, 16, 256], DType::F16)?;
        let ws = scratch(&ctx, 1, cap)?;
        let meta = ops::KvCacheDecodeMeta::new(ctx.device_id(), cap)?;
        meta.update(1, 0)?;
        let graph = apxinf_cuda_new::capture(&ctx, || {
            launch(&ctx, cap, &q, None, &k, &v, Some(&meta), &ws, &o)
        })?;
        for (valid, start) in [
            (1, 0),
            (127, 126),
            (8193, 8192),
            (20481, 20480),
            (21507, 31),
        ] {
            let valid = valid.min(cap);
            let start = start.min(valid - 1);
            meta.update(valid, start)?;
            graph.replay()?;
            ctx.synchronize().map_err(apxinf_core::Error::Cuda)?;
            let actual = vals(&o)?;
            for (h, d, r) in expected(&qh, &kh, &vh, start + 1, &[0, 7, 8, 15]) {
                assert!(
                    (actual[h * 256 + d].to_f32() - r).abs() < 0.0005,
                    "cap={cap} valid={valid} start={start}"
                );
            }
        }
        assert_eq!(vals(&q)?, qh);
        assert_eq!(vals(&k)?, kh);
        assert_eq!(vals(&v)?, vh);
        assert!(meta.update(cap + 1, cap).is_err());
    }
    Ok(())
}
#[test]
#[ignore = "SM101; nonzero suffix masks and FP32 reference; external lease"]
fn fp16_suffix_fmha_reference_and_graph() -> Result<()> {
    let ctx = CudaContext::new(0).map_err(apxinf_core::Error::Cuda)?;
    for (rows, keys) in [(5, 11), (127, 257), (257, 513)] {
        let qh = fixture(rows * 4096, 5);
        let kh = fixture(keys * 512, 11);
        let vh = fixture(keys * 512, 17);
        let q = upload(&ctx, vec![1, rows, 16, 256], &qh)?;
        let k = upload(&ctx, vec![1, keys, 2, 256], &kh)?;
        let v = upload(&ctx, vec![1, keys, 2, 256], &vh)?;
        let mut o = out(&ctx, vec![1, rows, 16, 256], DType::F16)?;
        ops::qwen35_suffix_fmha(&ctx, &q, &k, &v, &mut o)?;
        let eager = vals(&o)?;
        for row in [0, rows / 2, rows - 1] {
            for (h, d, r) in expected(
                &qh[row * 4096..(row + 1) * 4096],
                &kh,
                &vh,
                keys - rows + row + 1,
                &[0, 7, 8, 15],
            ) {
                assert!(
                    (eager[row * 4096 + h * 256 + d].to_f32() - r).abs() < 0.0005,
                    "rows={rows} keys={keys} row={row}"
                );
            }
        }
        let graph =
            apxinf_cuda_new::capture(&ctx, || ops::qwen35_suffix_fmha(&ctx, &q, &k, &v, &mut o))?;
        for _ in 0..3 {
            graph.replay()?;
            ctx.synchronize().map_err(apxinf_core::Error::Cuda)?;
            assert_eq!(vals(&o)?, eager);
        }
        assert_eq!(vals(&q)?, qh);
        assert_eq!(vals(&k)?, kh);
        assert_eq!(vals(&v)?, vh);
    }
    Ok(())
}
fn view(t: &Tensor, shape: Vec<usize>) -> Result<Tensor> {
    CudaBuffer::from_tensor(t)
        .map_err(apxinf_core::Error::Cuda)?
        .as_tensor(apxinf_core::Shape::new(shape), t.dtype())
        .map_err(apxinf_core::Error::Cuda)
}
#[test]
#[ignore = "SM101; rejection must not modify output, and guarded output; external lease"]
fn fp16_fused_boundaries_and_redzones() -> Result<()> {
    let ctx = CudaContext::new(0).map_err(apxinf_core::Error::Cuda)?;
    let cap = 129;
    let q = upload(&ctx, vec![1, 16, 256], &fixture(4096, 5))?;
    let k = upload(&ctx, vec![cap, 2, 256], &fixture(cap * 512, 11))?;
    let v = upload(&ctx, vec![cap, 2, 256], &fixture(cap * 512, 17))?;
    let color = f16::from_bits(0x3555);
    let backing = upload(&ctx, vec![16 + 4096 + 16], &vec![color; 16 + 4096 + 16])?;
    let o = CudaBuffer::from_tensor(&backing)
        .map_err(apxinf_core::Error::Cuda)?
        .view(32, 8192)
        .map_err(apxinf_core::Error::Cuda)?
        .as_tensor(apxinf_core::Shape::new(vec![1, 16, 256]), DType::F16)
        .map_err(apxinf_core::Error::Cuda)?;
    let ws = scratch(&ctx, 1, cap)?;
    let wrong = ops::KvCacheDecodeMeta::new(ctx.device_id(), cap + 1)?;
    assert!(launch(&ctx, cap, &q, None, &k, &v, Some(&wrong), &ws, &o).is_err());
    assert!(launch(&ctx, 0, &q, None, &k, &v, None, &ws, &o).is_err());
    assert!(launch(&ctx, cap, &q, Some(&o), &k, &v, None, &ws, &o).is_err());
    assert!(vals(&backing)?.iter().all(|v| *v == color));
    launch(&ctx, cap, &q, None, &k, &v, None, &ws, &o)?;
    let actual = vals(&backing)?;
    assert!(actual[..16]
        .iter()
        .chain(&actual[16 + 4096..])
        .all(|v| *v == color));
    assert!(actual[16..16 + 4096].iter().all(|v| v.is_finite()));
    Ok(())
}
fn times(ctx: &CudaContext, graph: &apxinf_cuda_new::CapturedGraph) -> Result<Vec<f64>> {
    for _ in 0..2 {
        graph.replay()?;
        ctx.synchronize().map_err(apxinf_core::Error::Cuda)?;
    }
    let mut ms = Vec::new();
    for _ in 0..3 {
        let t = std::time::Instant::now();
        graph.replay()?;
        ctx.synchronize().map_err(apxinf_core::Error::Cuda)?;
        ms.push(t.elapsed().as_secs_f64() * 1000.0);
    }
    Ok(ms)
}
#[test]
#[ignore = "SM101; separate untraced recipe preparation and 2warm3 Graph timing screen; external lease"]
fn fp16_fused_attention_short_screen() -> Result<()> {
    let bank = std::path::PathBuf::from(
        std::env::var("APXINF_FP16_FUSED_RECIPES").expect("explicit isolated recipe bank"),
    );
    let prepare = std::env::var("APXINF_FP16_FUSED_PREPARE").as_deref() == Ok("1");
    let ctx =
        CudaContext::new_with_options(0, prepare, Some(&bank)).map_err(apxinf_core::Error::Cuda)?;
    for (rows, keys) in [(16384, 16384), (4096, 20480)] {
        let q = upload(&ctx, vec![1, rows, 16, 256], &fixture(rows * 4096, 5))?;
        let k = upload(&ctx, vec![1, keys, 2, 256], &fixture(keys * 512, 11))?;
        let v = upload(&ctx, vec![1, keys, 2, 256], &fixture(keys * 512, 17))?;
        let mut old = out(&ctx, vec![1, rows, 16, 256], DType::F16)?;
        let mut new = out(&ctx, vec![1, rows, 16, 256], DType::F16)?;
        let session = ops::ExecutionSession::with_capacity(16 * 1024 * 1024, ctx.device_id())?;
        let mut baseline =
            || ops::kv_cache_attention(&ctx, ops::KvCacheAttentionArgs::new(&q, &k, &v, &mut old));
        ops::prepare_with_session(&session, &mut baseline)?;
        let g0 = apxinf_cuda_new::capture(&ctx, || ops::with_session(&session, &mut baseline))?;
        ops::qwen35_suffix_fmha(&ctx, &q, &k, &v, &mut new)?;
        let g1 =
            apxinf_cuda_new::capture(&ctx, || ops::qwen35_suffix_fmha(&ctx, &q, &k, &v, &mut new))?;
        g0.replay()?;
        g1.replay()?;
        ctx.synchronize().map_err(apxinf_core::Error::Cuda)?;
        let a = vals(&old)?;
        let b = vals(&new)?;
        assert!(a.iter().zip(&b).all(|(a, b)| a.is_finite()
            && b.is_finite()
            && (a.to_f32() - b.to_f32()).abs() < 0.0005));
        if !prepare {
            eprintln!("FP16_FUSED_SCREEN prefill Q={rows} K={keys} old_fa2_graph_wall_ms={:?} suffix_graph_wall_ms={:?}; 2warm3; not model performance",times(&ctx,&g0)?,times(&ctx,&g1)?);
        }
    }
    let cap = 21507;
    let valid = 20481;
    let q = upload(&ctx, vec![1, 16, 256], &fixture(4096, 5))?;
    let gate = upload(&ctx, vec![1, 16, 256], &fixture(4096, 9))?;
    let k = upload(&ctx, vec![cap, 2, 256], &fixture(cap * 512, 11))?;
    let v = upload(&ctx, vec![cap, 2, 256], &fixture(cap * 512, 17))?;
    let old = out(&ctx, vec![1, 16, 256], DType::F16)?;
    let new = out(&ctx, vec![1, 16, 256], DType::F16)?;
    let ws = scratch(&ctx, 1, cap)?;
    let q4 = view(&q, vec![1, 1, 16, 256])?;
    let k4 = view(&k, vec![1, cap, 2, 256])?;
    let v4 = view(&v, vec![1, cap, 2, 256])?;
    let mut o4 = view(&old, vec![1, 1, 16, 256])?;
    let old2 = view(&old, vec![16, 256])?;
    let g2 = view(&gate, vec![16, 256])?;
    let meta = ops::KvCacheDecodeMeta::new(ctx.device_id(), cap)?;
    meta.update(valid, valid - 1)?;
    let session = ops::ExecutionSession::with_capacity(16 * 1024 * 1024, ctx.device_id())?;
    let mut baseline = || {
        let mut args =
            ops::KvCacheAttentionArgs::new(&q4, &k4, &v4, &mut o4).with_decode_meta(&meta);
        args.valid_key_tokens = valid;
        args.query_start = valid - 1;
        ops::kv_cache_attention(&ctx, args)?;
        ops::apply_output_gate(&ctx, ops::OutputGateArgs::new(&old2, &g2))
    };
    ops::prepare_with_session(&session, &mut baseline)?;
    let g0 = apxinf_cuda_new::capture(&ctx, || ops::with_session(&session, &mut baseline))?;
    launch(&ctx, valid, &q, Some(&gate), &k, &v, Some(&meta), &ws, &new)?;
    let g1 = apxinf_cuda_new::capture(&ctx, || {
        launch(&ctx, valid, &q, Some(&gate), &k, &v, Some(&meta), &ws, &new)
    })?;
    g0.replay()?;
    g1.replay()?;
    ctx.synchronize().map_err(apxinf_core::Error::Cuda)?;
    assert!(vals(&old)?
        .iter()
        .zip(vals(&new)?)
        .all(|(a, b)| (a.to_f32() - b.to_f32()).abs() < 0.0005));
    if !prepare {
        eprintln!("FP16_FUSED_SCREEN draft KV={cap} valid={valid} generic_graph_wall_ms={:?} fused_graph_wall_ms={:?}; 2warm3; not model performance",times(&ctx,&g0)?,times(&ctx,&g1)?);
    }
    Ok(())
}
#[test]
#[ignore = "SM101; scalar-order 2/3/4-row FP8 projection, CPU oracle, read-only and Graph; external lease"]
fn fp16_small_projection_preserves_scalar_order() -> Result<()> {
    let ctx = CudaContext::new(0).map_err(apxinf_core::Error::Cuda)?;
    for (n, k) in [
        (7, 512),
        (511, 2048),
        (512, 2048),
        (513, 2048),
        (2048, 2048),
        (4096, 2048),
        (8191, 2048),
        (8192, 2048),
        (8193, 2048),
        (2047, 4096),
        (2048, 4096),
        (2049, 4096),
    ] {
        let table = [-0.5, -0.25, -0.125, 0.0, 0.125, 0.25, 0.5, 1.0];
        let codes = table.map(ops::encode_cache_element);
        let w: Vec<u8> = (0..n * k).map(|i| codes[(i * 3 + i / k * 5) % 8]).collect();
        let weight = transfers::to_cuda_on_stream(
            &ctx,
            Tensor::from_raw(
                apxinf_core::Shape::new(vec![n, k]),
                DType::F8E4M3,
                apxinf_core::Device::Cpu,
                w.clone(),
            )?,
        )?;
        for m in [2, 3, 4] {
            for alpha in [1.0, 0.013875] {
                let a: Vec<u8> = (0..m * k)
                    .map(|i| codes[(i * 7 + i / k * 3 + i / 32) % 8])
                    .collect();
                let input = transfers::to_cuda_on_stream(
                    &ctx,
                    Tensor::from_raw(
                        apxinf_core::Shape::new(vec![m, k]),
                        DType::F8E4M3,
                        apxinf_core::Device::Cpu,
                        a.clone(),
                    )?,
                )?;
                let output = out(&ctx, vec![m, n], DType::F16)?;
                ops::scaled_gemv(&ctx, &weight, &input, &output, alpha)?;
                let batch = vals(&output)?;
                for row in 0..m {
                    let inrow = CudaBuffer::from_tensor(&input)
                        .map_err(apxinf_core::Error::Cuda)?
                        .view(row * k, k)
                        .map_err(apxinf_core::Error::Cuda)?
                        .as_tensor(apxinf_core::Shape::new(vec![1, k]), DType::F8E4M3)
                        .map_err(apxinf_core::Error::Cuda)?;
                    let single = out(&ctx, vec![1, n], DType::F16)?;
                    ops::scaled_gemv(&ctx, &weight, &inrow, &single, alpha)?;
                    assert_eq!(
                        &batch[row * n..(row + 1) * n],
                        vals(&single)?.as_slice(),
                        "m={m} n={n} k={k} row={row}"
                    );
                    for col in [0, n / 2, n - 1] {
                        let reference = (0..k)
                            .map(|x| {
                                ops::decode_cache_element(w[col * k + x])
                                    * ops::decode_cache_element(a[row * k + x])
                            })
                            .sum::<f32>()
                            * alpha;
                        assert_eq!(batch[row * n + col], f16::from_f32(reference));
                    }
                }
                let graph = apxinf_cuda_new::capture(&ctx, || {
                    ops::scaled_gemv(&ctx, &weight, &input, &output, alpha)
                })?;
                for _ in 0..3 {
                    graph.replay()?;
                    ctx.synchronize().map_err(apxinf_core::Error::Cuda)?;
                    assert_eq!(vals(&output)?, batch);
                }
                assert_eq!(
                    transfers::to_cpu(&input)?.storage().as_cpu(),
                    Some(a.as_slice())
                );
            }
        }
        assert_eq!(
            transfers::to_cpu(&weight)?.storage().as_cpu(),
            Some(w.as_slice())
        );
    }
    Ok(())
}

#[test]
#[ignore = "SM101; paired FP8 projection bits, CPU, guards, changed-input Graph; external lease"]
fn fp16_paired_projection_preserves_scalar_order() -> Result<()> {
    use apxinf_core::{Device, Shape};
    fn hash(mut x: u32) -> u32 {
        x ^= x >> 16;
        x = x.wrapping_mul(0x7feb352d);
        x ^= x >> 15;
        x = x.wrapping_mul(0x846ca68b);
        x ^ (x >> 16)
    }
    fn codes(count: usize, salt: u32) -> Vec<u8> {
        (0..count)
            .map(|i| {
                let b = hash(i as u32 + salt) as u8;
                if b & 127 == 127 {
                    0
                } else {
                    b
                }
            })
            .collect()
    }
    fn bytes(t: &Tensor) -> Result<Vec<u8>> {
        Ok(transfers::to_cpu(t)?.storage().as_cpu().unwrap().to_vec())
    }
    fn binding(parent: &Tensor, offset: usize, shape: Vec<usize>, dtype: DType) -> Result<Tensor> {
        let len = shape.iter().product::<usize>() * dtype.size_in_bytes();
        CudaBuffer::from_tensor(parent)
            .map_err(apxinf_core::Error::Cuda)?
            .view(offset, len)
            .map_err(apxinf_core::Error::Cuda)?
            .as_tensor(Shape::new(shape), dtype)
            .map_err(apxinf_core::Error::Cuda)
    }
    fn padded(ctx: &CudaContext, shape: Vec<usize>, data: &[u8]) -> Result<(Tensor, Tensor)> {
        let mut p = vec![0x35; 16];
        p.extend_from_slice(data);
        p.extend_from_slice(&[0x35; 16]);
        let parent = transfers::to_cuda_on_stream(
            ctx,
            Tensor::from_raw(Shape::new(vec![p.len()]), DType::I8, Device::Cpu, p)?,
        )?;
        let t = binding(&parent, 16, shape, DType::F8E4M3)?;
        Ok((parent, t))
    }
    fn oracle(w: &[u8], a: &[u8], row: usize, col: usize, alpha: f32) -> u16 {
        let mut sums = [0f32; 32];
        for lane in 0..32 {
            for vector in (lane..128).step_by(32) {
                for e in 0..16 {
                    sums[lane] = ops::decode_cache_element(w[col * 2048 + vector * 16 + e])
                        .mul_add(
                            ops::decode_cache_element(a[row * 2048 + vector * 16 + e]),
                            sums[lane],
                        );
                }
            }
        }
        for delta in [16, 8, 4, 2, 1] {
            let old = sums;
            for lane in 0..32 - delta {
                sums[lane] = old[lane] + old[lane + delta];
            }
        }
        f16::from_f32(sums[0] * alpha).to_bits()
    }
    let ctx = CudaContext::new(0).map_err(apxinf_core::Error::Cuda)?;
    let w0 = codes(8192 * 2048, 731);
    let w1 = codes(4096 * 2048, 931);
    let mut a = codes(4 * 2048, 91);
    let (wp0, weight0) = padded(&ctx, vec![8192, 2048], &w0)?;
    let (wp1, weight1) = padded(&ctx, vec![4096, 2048], &w1)?;
    let (ap, activation) = padded(&ctx, vec![4, 2048], &a)?;
    let output_parent0 = upload(
        &ctx,
        vec![4 * 8192 + 16],
        &vec![f16::from_bits(0x3555); 4 * 8192 + 16],
    )?;
    let output_parent1 = upload(
        &ctx,
        vec![4 * 4096 + 16],
        &vec![f16::from_bits(0x3555); 4 * 4096 + 16],
    )?;
    let output0 = binding(&output_parent0, 16, vec![4, 8192], DType::F16)?;
    let output1 = binding(&output_parent1, 16, vec![4, 4096], DType::F16)?;
    let old0 = out(&ctx, vec![4, 8192], DType::F16)?;
    let old1 = out(&ctx, vec![4, 4096], DType::F16)?;
    for alpha in [
        [0.0001220703125, 0.000244140625],
        [-0.00006103515625, 0.0001220703125],
    ] {
        let graph = apxinf_cuda_new::capture(&ctx, || {
            ops::mlp::scaled_gemv_pair(
                &ctx,
                [&weight0, &weight1],
                &activation,
                [&output0, &output1],
                alpha,
            )
        })?;
        for replay in 0..3 {
            if replay == 1 {
                a = codes(4 * 2048, 101);
                let cpu = Tensor::from_raw(
                    Shape::new(vec![4, 2048]),
                    DType::F8E4M3,
                    Device::Cpu,
                    a.clone(),
                )?;
                transfers::copy_cpu_to_cuda_on_stream(&ctx, cpu, &activation)?;
            }
            ops::scaled_gemv(&ctx, &weight0, &activation, &old0, alpha[0])?;
            ops::scaled_gemv(&ctx, &weight1, &activation, &old1, alpha[1])?;
            graph.replay()?;
            assert_eq!(bytes(&output0)?, bytes(&old0)?);
            assert_eq!(bytes(&output1)?, bytes(&old1)?);
            for (actual, w, n, scale) in [
                (&output0, &w0, 8192, alpha[0]),
                (&output1, &w1, 4096, alpha[1]),
            ] {
                let values = vals(actual)?;
                assert!(values.iter().all(|x| x.is_finite()));
                for row in 0..4 {
                    for col in [0, n / 2, n - 1] {
                        assert_eq!(
                            values[row * n + col].to_bits(),
                            oracle(w, &a, row, col, scale)
                        );
                    }
                }
            }
            for t in [&output_parent0, &output_parent1] {
                let v = vals(t)?;
                assert!(v[..8]
                    .iter()
                    .chain(&v[v.len() - 8..])
                    .all(|x| x.to_bits() == 0x3555));
            }
        }
    }
    let before = [
        bytes(&output_parent0)?,
        bytes(&output_parent1)?,
        bytes(&wp0)?,
        bytes(&wp1)?,
        bytes(&ap)?,
    ];
    let bad_w = binding(&wp0, 17, vec![8192, 2048], DType::F8E4M3)?;
    let bad_a = binding(&ap, 17, vec![4, 2048], DType::F8E4M3)?;
    let bad_o = binding(&output_parent0, 17, vec![4, 8192], DType::F16)?;
    let overlap0 = binding(&wp0, 16, vec![4, 8192], DType::F16)?;
    let overlap1 = binding(&output_parent0, 16, vec![4, 4096], DType::F16)?;
    let wrong_a = binding(&ap, 16, vec![2, 4096], DType::F8E4M3)?;
    let wrong_o = binding(&output_parent0, 16, vec![4, 8192], DType::BF16)?;
    for (w, act, o0, o1, alpha) in [
        (&bad_w, &activation, &output0, &output1, [1., 1.]),
        (&weight0, &bad_a, &output0, &output1, [1., 1.]),
        (&weight0, &activation, &bad_o, &output1, [1., 1.]),
        (&weight0, &activation, &overlap0, &output1, [1., 1.]),
        (&weight0, &activation, &output0, &overlap1, [1., 1.]),
        (&weight0, &wrong_a, &output0, &output1, [1., 1.]),
        (&weight0, &activation, &wrong_o, &output1, [1., 1.]),
        (&weight0, &activation, &output0, &output1, [f32::NAN, 1.]),
        (
            &weight0,
            &activation,
            &output0,
            &output1,
            [1., f32::INFINITY],
        ),
    ] {
        assert!(ops::mlp::scaled_gemv_pair(&ctx, [w, &weight1], act, [o0, o1], alpha).is_err());
    }
    assert_eq!(
        before,
        [
            bytes(&output_parent0)?,
            bytes(&output_parent1)?,
            bytes(&wp0)?,
            bytes(&wp1)?,
            bytes(&ap)?
        ]
    );
    assert_eq!(&bytes(&wp0)?[16..16 + w0.len()], w0.as_slice());
    assert_eq!(&bytes(&wp1)?[16..16 + w1.len()], w1.as_slice());
    assert_eq!(&bytes(&ap)?[16..16 + a.len()], a.as_slice());
    Ok(())
}

#[test]
#[ignore = "SM101; triple FP8 projection bits, CPU, guards, changed-input Graph; external lease"]
fn fp16_triple_projection_preserves_scalar_order() -> Result<()> {
    use apxinf_core::{Device, Shape};
    fn hash(mut x: u32) -> u32 {
        x ^= x >> 16;
        x = x.wrapping_mul(0x7feb352d);
        x ^= x >> 15;
        x = x.wrapping_mul(0x846ca68b);
        x ^ (x >> 16)
    }
    fn codes(count: usize, salt: u32) -> Vec<u8> {
        (0..count)
            .map(|i| {
                let b = hash(i as u32 + salt) as u8;
                if b & 127 == 127 {
                    0
                } else {
                    b
                }
            })
            .collect()
    }
    fn bytes(t: &Tensor) -> Result<Vec<u8>> {
        Ok(transfers::to_cpu(t)?.storage().as_cpu().unwrap().to_vec())
    }
    fn binding(parent: &Tensor, offset: usize, shape: Vec<usize>, dtype: DType) -> Result<Tensor> {
        let len = shape.iter().product::<usize>() * dtype.size_in_bytes();
        CudaBuffer::from_tensor(parent)
            .map_err(apxinf_core::Error::Cuda)?
            .view(offset, len)
            .map_err(apxinf_core::Error::Cuda)?
            .as_tensor(Shape::new(shape), dtype)
            .map_err(apxinf_core::Error::Cuda)
    }
    fn padded(ctx: &CudaContext, shape: Vec<usize>, data: &[u8]) -> Result<(Tensor, Tensor)> {
        let mut p = vec![0x35; 16];
        p.extend_from_slice(data);
        p.extend_from_slice(&[0x35; 16]);
        let parent = transfers::to_cuda_on_stream(
            ctx,
            Tensor::from_raw(Shape::new(vec![p.len()]), DType::I8, Device::Cpu, p)?,
        )?;
        let t = binding(&parent, 16, shape, DType::F8E4M3)?;
        Ok((parent, t))
    }
    fn oracle(w: &[u8], a: &[u8], row: usize, col: usize, alpha: f32) -> u16 {
        let mut sums = [0f32; 32];
        for lane in 0..32 {
            for vector in (lane..128).step_by(32) {
                for e in 0..16 {
                    sums[lane] = ops::decode_cache_element(w[col * 2048 + vector * 16 + e])
                        .mul_add(
                            ops::decode_cache_element(a[row * 2048 + vector * 16 + e]),
                            sums[lane],
                        );
                }
            }
        }
        for delta in [16, 8, 4, 2, 1] {
            let old = sums;
            for lane in 0..32 - delta {
                sums[lane] = old[lane] + old[lane + delta];
            }
        }
        f16::from_f32(sums[0] * alpha).to_bits()
    }
    let ctx = CudaContext::new(0).map_err(apxinf_core::Error::Cuda)?;
    let w0 = codes(8192 * 2048, 731);
    let w1 = codes(512 * 2048, 931);
    let w2 = codes(512 * 2048, 1131);
    let mut a = codes(4 * 2048, 91);
    let (wp0, weight0) = padded(&ctx, vec![8192, 2048], &w0)?;
    let (wp1, weight1) = padded(&ctx, vec![512, 2048], &w1)?;
    let (wp2, weight2) = padded(&ctx, vec![512, 2048], &w2)?;
    let (ap, activation) = padded(&ctx, vec![4, 2048], &a)?;
    let output_parent0 = upload(
        &ctx,
        vec![4 * 8192 + 16],
        &vec![f16::from_bits(0x3555); 4 * 8192 + 16],
    )?;
    let output_parent1 = upload(
        &ctx,
        vec![4 * 512 + 16],
        &vec![f16::from_bits(0x3555); 4 * 512 + 16],
    )?;
    let output_parent2 = upload(
        &ctx,
        vec![4 * 512 + 16],
        &vec![f16::from_bits(0x3555); 4 * 512 + 16],
    )?;
    let output0 = binding(&output_parent0, 16, vec![4, 8192], DType::F16)?;
    let output1 = binding(&output_parent1, 16, vec![4, 512], DType::F16)?;
    let output2 = binding(&output_parent2, 16, vec![4, 512], DType::F16)?;
    let old0 = out(&ctx, vec![4, 8192], DType::F16)?;
    let old1 = out(&ctx, vec![4, 512], DType::F16)?;
    let old2 = out(&ctx, vec![4, 512], DType::F16)?;
    for alpha in [
        [0.0001220703125, 0.000244140625, -0.00006103515625],
        [-0.00006103515625, 0.0001220703125, 0.000244140625],
    ] {
        let graph = apxinf_cuda_new::capture(&ctx, || {
            ops::mlp::scaled_gemv_triple(
                &ctx,
                [&weight0, &weight1, &weight2],
                &activation,
                [&output0, &output1, &output2],
                alpha,
            )
        })?;
        for replay in 0..3 {
            if replay == 1 {
                a = codes(4 * 2048, 101);
                let cpu = Tensor::from_raw(
                    Shape::new(vec![4, 2048]),
                    DType::F8E4M3,
                    Device::Cpu,
                    a.clone(),
                )?;
                transfers::copy_cpu_to_cuda_on_stream(&ctx, cpu, &activation)?;
            }
            ops::scaled_gemv(&ctx, &weight0, &activation, &old0, alpha[0])?;
            ops::scaled_gemv(&ctx, &weight1, &activation, &old1, alpha[1])?;
            ops::scaled_gemv(&ctx, &weight2, &activation, &old2, alpha[2])?;
            graph.replay()?;
            assert_eq!(bytes(&output0)?, bytes(&old0)?);
            assert_eq!(bytes(&output1)?, bytes(&old1)?);
            assert_eq!(bytes(&output2)?, bytes(&old2)?);
            for (actual, w, n, scale) in [
                (&output0, &w0, 8192, alpha[0]),
                (&output1, &w1, 512, alpha[1]),
                (&output2, &w2, 512, alpha[2]),
            ] {
                let values = vals(actual)?;
                assert!(values.iter().all(|x| x.is_finite()));
                for row in 0..4 {
                    for col in [0, n / 2, n - 1] {
                        assert_eq!(
                            values[row * n + col].to_bits(),
                            oracle(w, &a, row, col, scale)
                        );
                    }
                }
            }
            for t in [&output_parent0, &output_parent1, &output_parent2] {
                let v = vals(t)?;
                assert!(v[..8]
                    .iter()
                    .chain(&v[v.len() - 8..])
                    .all(|x| x.to_bits() == 0x3555));
            }
        }
    }
    let protected = [
        &output_parent0,
        &output_parent1,
        &output_parent2,
        &wp0,
        &wp1,
        &wp2,
        &ap,
    ];
    let before: Vec<Vec<u8>> = protected.iter().map(|x| bytes(x)).collect::<Result<_>>()?;
    let bad_w = binding(&wp0, 17, vec![8192, 2048], DType::F8E4M3)?;
    let bad_a = binding(&ap, 17, vec![4, 2048], DType::F8E4M3)?;
    let bad_o = binding(&output_parent2, 17, vec![4, 512], DType::F16)?;
    let overlap0 = binding(&wp0, 16, vec![4, 8192], DType::F16)?;
    let overlap1 = binding(&output_parent0, 16, vec![4, 512], DType::F16)?;
    let wrong_a = binding(&ap, 16, vec![2, 4096], DType::F8E4M3)?;
    let wrong_o = binding(&output_parent0, 16, vec![4, 8192], DType::BF16)?;
    for (w, act, o0, o1, o2, alpha) in [
        (
            &bad_w,
            &activation,
            &output0,
            &output1,
            &output2,
            [1., 1., 1.],
        ),
        (&weight0, &bad_a, &output0, &output1, &output2, [1., 1., 1.]),
        (
            &weight0,
            &activation,
            &output0,
            &output1,
            &bad_o,
            [1., 1., 1.],
        ),
        (
            &weight0,
            &activation,
            &overlap0,
            &output1,
            &output2,
            [1., 1., 1.],
        ),
        (
            &weight0,
            &activation,
            &output0,
            &overlap1,
            &output2,
            [1., 1., 1.],
        ),
        (
            &weight0,
            &activation,
            &output0,
            &output1,
            &output1,
            [1., 1., 1.],
        ),
        (
            &weight0,
            &wrong_a,
            &output0,
            &output1,
            &output2,
            [1., 1., 1.],
        ),
        (
            &weight0,
            &activation,
            &wrong_o,
            &output1,
            &output2,
            [1., 1., 1.],
        ),
        (
            &weight0,
            &activation,
            &output0,
            &output1,
            &output2,
            [f32::NAN, 1., 1.],
        ),
        (
            &weight0,
            &activation,
            &output0,
            &output1,
            &output2,
            [1., f32::INFINITY, 1.],
        ),
        (
            &weight0,
            &activation,
            &output0,
            &output1,
            &output2,
            [1., 1., f32::NEG_INFINITY],
        ),
    ] {
        assert!(ops::mlp::scaled_gemv_triple(
            &ctx,
            [w, &weight1, &weight2],
            act,
            [o0, o1, o2],
            alpha
        )
        .is_err());
    }
    assert_eq!(
        before,
        protected
            .iter()
            .map(|x| bytes(x))
            .collect::<Result<Vec<_>>>()?
    );
    assert_eq!(&bytes(&wp0)?[16..16 + w0.len()], w0.as_slice());
    assert_eq!(&bytes(&wp1)?[16..16 + w1.len()], w1.as_slice());
    assert_eq!(&bytes(&wp2)?[16..16 + w2.len()], w2.as_slice());
    assert_eq!(&bytes(&ap)?[16..16 + a.len()], a.as_slice());
    Ok(())
}

#[test]
#[ignore = "exclusive SM101; full vocabulary FP16/BF16 WMMA, finite E4M3 scales/E2M1 codes, CPU oracle and changed-input Graph"]
fn fp16_lm_head_packed_dequant_reference_and_graph() -> Result<()> {
    let ctx = CudaContext::new_with_autotune(0, false).map_err(apxinf_core::Error::Cuda)?;
    assert_eq!(ctx.caps().sm, 101);
    let n = 248320usize;
    let k = 2048usize;
    let anchors = [0, 63, 64, 2047];
    let mut packed = vec![0u8; n * k / 2];
    let mut scales = vec![0u8; n * k / 16];
    // One nonzero K component makes the complete GEMM an independent exact
    // product oracle, without depending on Tensor Core accumulation order.
    // Distinct rows cover the first tile, its last component, the next tile,
    // and the final component (no read-ahead past K). The vocabulary repeats all 16 E2M1 codes and all finite signed E4M3 codes.
    for col in 0..n {
        let code = ((col / 16) % 256) as u8;
        for inner in anchors {
            let tile_row = (col / 128 * (k / 64) + inner / 64) * 128 + col % 128;
            packed[tile_row * 32 + inner % 64 / 2] |=
                ((col & 15) as u8) << ((inner % 2) * 4);
            scales[tile_row * 4 + inner % 64 / 16] =
                if code & 127 == 127 { 0 } else { code };
        }
    }
    let weight = transfers::to_cuda_on_stream(
        &ctx,
        Tensor::from_raw(
            apxinf_core::Shape::new(vec![n / 128, k / 64, 128, 32]),
            DType::E2M1Pair,
            apxinf_core::Device::Cpu,
            packed,
        )?,
    )?;
    let scale = transfers::to_cuda_on_stream(
        &ctx,
        Tensor::from_raw(
            apxinf_core::Shape::new(vec![n / 128, k / 64, 128, 4]),
            DType::F8E4M3,
            apxinf_core::Device::Cpu,
            scales,
        )?,
    )?;
    let global = transfers::to_cuda_on_stream(&ctx, Tensor::from_f32(vec![1], &[1.0])?)?;
    // Exercise both storage instantiations: the BF16 macro is defined as 0,
    // so a check for macro presence would incorrectly enable FP16 packing.
    for storage in [DType::F16, DType::BF16] {
        let input = out(&ctx, vec![4, k], storage)?;
        let backing = out(&ctx, vec![4 * n + 32], storage)?;
        CudaBuffer::from_tensor(&backing)
            .map_err(apxinf_core::Error::Cuda)?
            .fill_async(0xa5, ctx.stream())
            .map_err(apxinf_core::Error::Cuda)?;
        let output = CudaBuffer::from_tensor(&backing)
            .map_err(apxinf_core::Error::Cuda)?
            .view(32, 4 * n * 2)
            .map_err(apxinf_core::Error::Cuda)?
            .as_tensor(apxinf_core::Shape::new(vec![4, n]), storage)
            .map_err(apxinf_core::Error::Cuda)?;
        let graph = apxinf_cuda_new::capture(&ctx, || {
            ops::block_quantized_weight_gemv(&ctx, &input, &weight, &scale, &global, &output)
        })?;
        for factors in [[1.0, -1.0, 0.5, 2.0], [-0.5, 2.0, -2.0, 0.25]] {
            let mut values = vec![0.0f32; 4 * k];
            for row in 0..4 {
                values[row * k + anchors[row]] = factors[row];
            }
            let host = if storage == DType::F16 {
                Tensor::from_f16(
                    vec![4, k],
                    &values.iter().map(|x| f16::from_f32(*x)).collect::<Vec<_>>(),
                )?
            } else {
                Tensor::from_bf16(
                    vec![4, k],
                    &values
                        .iter()
                        .map(|x| half::bf16::from_f32(*x))
                        .collect::<Vec<_>>(),
                )?
            };
            let original_input = host.storage().as_cpu().unwrap().to_vec();
            transfers::copy_cpu_to_cuda_on_stream(&ctx, host, &input)?;
            graph.replay()?;
            ctx.synchronize().map_err(apxinf_core::Error::Cuda)?;
            let result = transfers::to_cpu(&output)?;
            for row in 0..4 {
                for col in 0..n {
                    let code = ((col / 16) % 256) as u8;
                    let code = if code & 127 == 127 { 0 } else { code };
                    let exponent = ((code >> 3) & 15) as i32;
                    let mantissa = (code & 7) as f32;
                    let magnitude = if exponent == 0 {
                        mantissa * 2.0f32.powi(-9)
                    } else {
                        (1.0 + mantissa / 8.0) * 2.0f32.powi(exponent - 7)
                    };
                    let block_scale = if code & 128 != 0 {
                        -magnitude
                    } else {
                        magnitude
                    };
                    let fp4 = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0][col & 7];
                    let fp4 = if col & 8 != 0 { -fp4 } else { fp4 };
                    let expected = fp4 * block_scale * factors[row];
                    let (actual, expected) = if storage == DType::F16 {
                        (
                            result.as_f16()?[row * n + col].to_f32(),
                            f16::from_f32(expected).to_f32(),
                        )
                    } else {
                        (
                            result.as_bf16()?[row * n + col].to_f32(),
                            half::bf16::from_f32(expected).to_f32(),
                        )
                    };
                    assert!(actual.is_finite());
                    // WMMA accumulation may discard a zero multiplier's sign.
                    assert_eq!(
                        actual, expected,
                        "{storage:?} row={row} col={col} scale={code:#x}"
                    );
                }
            }
            let guarded = transfers::to_cpu(&backing)?;
            let bytes = guarded.storage().as_cpu().unwrap();
            assert!(bytes[..32]
                .iter()
                .chain(&bytes[32 + 4 * n * 2..])
                .all(|x| *x == 0xa5));
            assert_eq!(
                transfers::to_cpu(&input)?.storage().as_cpu(),
                Some(original_input.as_slice())
            );
        }
    }
    Ok(())
}

#[test]
#[ignore = "SM101/14SM; large suffix uniform-attention CPU oracle and changed-input Graph; external lease"]
fn fp16_suffix_deep_pipeline_large_graph() -> Result<()> {
    let ctx = CudaContext::new(0).map_err(apxinf_core::Error::Cuda)?;
    assert_eq!((ctx.caps().sm, ctx.caps().multiprocessor_count), (101, 14));
    for (rows, keys) in [(4096, 20480), (16384, 16384)] {
        let qh = vec![f16::ZERO; rows * 4096];
        let kh = vec![f16::ZERO; keys * 512];
        let q = upload(&ctx, vec![1, rows, 16, 256], &qh)?;
        let k = upload(&ctx, vec![1, keys, 2, 256], &kh)?;
        let vh = vec![f16::from_f32(0.25); keys * 512];
        let v = upload(&ctx, vec![1, keys, 2, 256], &vh)?;
        let mut o = out(&ctx, vec![1, rows, 16, 256], DType::F16)?;
        ops::qwen35_suffix_fmha(&ctx, &q, &k, &v, &mut o)?;
        ctx.synchronize().map_err(apxinf_core::Error::Cuda)?;
        assert!(vals(&o)?
            .iter()
            .all(|x| x.to_bits() == f16::from_f32(0.25).to_bits()));
        let graph =
            apxinf_cuda_new::capture(&ctx, || ops::qwen35_suffix_fmha(&ctx, &q, &k, &v, &mut o))?;
        for value in [0.5_f32, -0.25, 0.25] {
            let bits = f16::from_f32(value).to_bits().to_ne_bytes();
            let raw: Vec<u8> = (0..keys * 512).flat_map(|_| bits).collect();
            CudaBuffer::from_tensor(&v)
                .map_err(apxinf_core::Error::Cuda)?
                .copy_from_host_on(&raw, ctx.stream())
                .map_err(apxinf_core::Error::Cuda)?;
            graph.replay()?;
            ctx.synchronize().map_err(apxinf_core::Error::Cuda)?;
            assert!(vals(&o)?
                .iter()
                .all(|x| x.to_bits() == f16::from_f32(value).to_bits()));
            assert!(vals(&v)?
                .iter()
                .all(|x| x.to_bits() == f16::from_f32(value).to_bits()));
        }
        assert_eq!(vals(&q)?, qh);
        assert_eq!(vals(&k)?, kh);
    }
    Ok(())
}
