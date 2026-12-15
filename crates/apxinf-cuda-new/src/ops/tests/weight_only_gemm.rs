//! Unified GEMM mixed-input candidate, recipe and binding regressions.
use super::framework::{bytes_tensor, f32_tensor, tensor, values, zeros_tensor};
use super::*;
use apxinf_core::DType;

#[test]
fn weight_only_gemm_all_candidates_recipes_and_dynamic_scale() {
    // Exercise both the short-K path and multiple groups of eight K64 tiles.
    for k in [128, 1024, 2048] {
        for m in [1, 2, 17] {
            check_weight_only_gemm(m, k);
        }
    }
}

fn check_weight_only_gemm(m: usize, k: usize) {
    let ctx = crate::CudaContext::new(0).unwrap();
    if !matches!(ctx.caps().sm, 101 | 110) {
        return;
    }
    let n = 128;
    let av: Vec<f32> = (0..m * k)
        .map(|i| ((i * 7 % 17) as f32 - 8.0) / 16.0)
        .collect();
    let q: Vec<u8> = (0..n * k / 2)
        .map(|i| {
            let lo = (i * 3 + i / (k / 2)) as u8 & 15;
            let hi = (i * 7 + 5) as u8 & 15;
            lo | (hi << 4)
        })
        .collect();
    let sv: Vec<u8> = (0..n * k / 16).map(|i| [0x28, 0x38, 0x40][i % 3]).collect();
    // Independent F64 oracle on canonical checkpoint-order bytes. No CUDA
    // conversion or implementation accumulator sequence is reused here.
    let fp4 = |code: u8| {
        let x = [0., 0.5, 1., 1.5, 2., 3., 4., 6.][(code & 7) as usize];
        if code & 8 != 0 {
            -x
        } else {
            x
        }
    };
    let mut expected = vec![0f32; m * n];
    for row in 0..m {
        for col in 0..n {
            let mut sum = 0f64;
            for inner in 0..k {
                let byte = q[col * (k / 2) + inner / 2];
                let code = if inner % 2 == 0 { byte & 15 } else { byte >> 4 };
                let sf = match sv[col * (k / 16) + inner / 16] {
                    0x28 => 0.25,
                    0x38 => 1.,
                    0x40 => 2.,
                    _ => unreachable!(),
                };
                sum += av[row * k + inner] as f64 * fp4(code) * sf;
            }
            expected[row * n + col] = half::bf16::from_f32((sum / 32.) as f32).to_f32();
        }
    }
    let a = tensor(0, vec![m, k], &av);
    let b = bytes_tensor(0, vec![n, k / 2], DType::E2M1Pair, &q);
    let scales = bytes_tensor(0, vec![n, k / 16], DType::F8E4M3, &sv);
    let global = f32_tensor(0, vec![1], &[1. / 32.]);
    let output = zeros_tensor(0, vec![m, n], DType::BF16);
    let cache = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../devlocal/gemm-weight-only/recipe-tests")
        .join(format!(
            "{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
    std::fs::create_dir_all(&cache).unwrap();
    let normalize = |ctx: &crate::CudaContext, tune, fallback, alpha, output_scale| {
        let mut out = output.clone();
        let mut args = GemmArgs::weight_only_block_quantized(&a, &b, &scales, &global, &mut out);
        args.alpha = alpha;
        args.output_scale = output_scale;
        args.policy.online_tune = tune;
        args.policy.allow_fallback = fallback;
        args.policy.workspace_limit = 0;
        args.policy.cache_dir = Some(cache.to_string_lossy().into_owned());
        super::contracts::normalize(ctx, args, super::contracts::Semantic::Gemm, None).unwrap()
    };
    let normalized = normalize(&ctx, false, true, 1., 1.);
    super::execution::validate_candidates(&ctx, &normalized, &expected).unwrap();
    // A cold cache may neither tune nor fall back when both are disabled.
    assert!(super::execution::prepare(&ctx, normalize(&ctx, false, false, 1., 1.)).is_err());
    let baseline = super::execution::prepare(&ctx, normalize(&ctx, false, true, 1., 1.)).unwrap();
    assert!(baseline
        .summary()
        .contains("custom-block-scaled-weight-simt"));
    assert!(baseline.summary().contains("workspace=0"));
    baseline.enqueue().unwrap();
    ctx.synchronize().unwrap();
    assert_eq!(values(&output), expected);
    drop(baseline);
    // Fallback does not persist a tuned winner.
    let fresh = crate::CudaContext::new(0).unwrap();
    assert!(super::execution::prepare(&fresh, normalize(&fresh, false, false, 1., 1.)).is_err());
    let tuned = super::execution::prepare(&fresh, normalize(&fresh, true, false, 1., 1.)).unwrap();
    assert!(tuned.summary().contains("source=tuned"));
    drop(tuned);
    let restored_ctx = crate::CudaContext::new(0).unwrap();
    let restored = super::execution::prepare(
        &restored_ctx,
        normalize(&restored_ctx, false, false, 1., 1.),
    )
    .unwrap();
    assert!(restored.summary().contains("source=recipe"));
    let graph = crate::capture(&restored_ctx, || restored.enqueue()).unwrap();
    drop(restored);
    // The device scale remains a live binding, not a captured host constant.
    crate::CudaBuffer::from_tensor(&global)
        .unwrap()
        .copy_from_host_on(&(1f32 / 16.).to_ne_bytes(), restored_ctx.stream())
        .unwrap();
    graph.replay().unwrap();
    restored_ctx.synchronize().unwrap();
    assert_eq!(
        values(&output),
        expected.iter().map(|x| *x * 2.).collect::<Vec<_>>()
    );
    crate::CudaBuffer::from_tensor(&global)
        .unwrap()
        .copy_from_host_on(&(1f32 / 32.).to_ne_bytes(), restored_ctx.stream())
        .unwrap();
    // Without WeightVersion, packed weights and block scales remain live
    // bindings too. A captured execution must observe same-pointer writes.
    assert!(expected.iter().any(|x| *x != 0.));
    crate::CudaBuffer::from_tensor(&scales)
        .unwrap()
        .copy_from_host_on(&vec![0; sv.len()], restored_ctx.stream())
        .unwrap();
    graph.replay().unwrap();
    restored_ctx.synchronize().unwrap();
    assert!(values(&output).iter().all(|x| *x == 0.));
    crate::CudaBuffer::from_tensor(&scales)
        .unwrap()
        .copy_from_host_on(&sv, restored_ctx.stream())
        .unwrap();
    crate::CudaBuffer::from_tensor(&b)
        .unwrap()
        .copy_from_host_on(&vec![0; q.len()], restored_ctx.stream())
        .unwrap();
    graph.replay().unwrap();
    restored_ctx.synchronize().unwrap();
    assert!(values(&output).iter().all(|x| *x == 0.));
    crate::CudaBuffer::from_tensor(&b)
        .unwrap()
        .copy_from_host_on(&q, restored_ctx.stream())
        .unwrap();
    graph.replay().unwrap();
    restored_ctx.synchronize().unwrap();
    assert_eq!(values(&output), expected);
    // Exercise non-unit GEMM scalars without introducing another rounding stage.
    let scaled = super::execution::prepare(&ctx, normalize(&ctx, false, true, 2., 2.)).unwrap();
    scaled.enqueue().unwrap();
    ctx.synchronize().unwrap();
    assert_eq!(values(&output), expected);
    drop(scaled);
    drop(graph);
    // The generic validator can skip a configuration that fails preparation.
    // Force every configuration promised for these cases through a strict
    // recipe, then check eager and captured execution against the F64 oracle.
    let configurations: &[i32] = match (k, m) {
        (128, 2) => &[0, 1],
        (128, _) => &[0],
        (1024, _) => &[0, 1, 2],
        (2048, _) => &[0, 1, 2, 3],
        _ => unreachable!(),
    };
    for &configuration in configurations {
        for (alpha, output_scale) in [(1., 1.), (2., 1.), (1., 2.)] {
            // Power-of-two scaling commutes with the final BF16 rounding for
            // these finite, normal fixtures; neither scalar can be ignored.
            let scaled_expected: Vec<f32> = expected
                .iter()
                .map(|x| (*x * alpha) / output_scale)
                .collect();
            let config_ctx = crate::CudaContext::new(0).unwrap();
            let normalized = normalize(&config_ctx, false, false, alpha, output_scale);
            super::execution::seed_recipe(&config_ctx, &normalized, 4, 1, 2, configuration)
                .unwrap();
            let prepared = super::execution::prepare(&config_ctx, normalized).unwrap();
            assert!(prepared.summary().contains("source=recipe"));
            assert!(prepared
                .summary()
                .contains(&format!(" config={configuration} ")));
            let poison = || {
                crate::CudaBuffer::from_tensor(&output)
                    .unwrap()
                    .memset_async(0xff, m * n * 2, config_ctx.stream())
                    .unwrap();
            };
            poison();
            prepared.enqueue().unwrap();
            config_ctx.synchronize().unwrap();
            assert_eq!(
                values(&output),
                scaled_expected,
                "eager cfg={configuration}"
            );
            let graph = crate::capture(&config_ctx, || prepared.enqueue()).unwrap();
            drop(prepared);
            poison();
            graph.replay().unwrap();
            config_ctx.synchronize().unwrap();
            assert_eq!(
                values(&output),
                scaled_expected,
                "graph cfg={configuration}"
            );
        }
    }
    // Corrupt persisted recipes must miss; stale candidate versions/configs
    // are rejected by the same GEMM validation used for every other mode.
    for entry in std::fs::read_dir(&cache).unwrap() {
        let path = entry.unwrap().path();
        if path.extension().and_then(|s| s.to_str()) == Some("recipe") {
            std::fs::write(path, "corrupt\n").unwrap();
        }
    }
    let ctx = crate::CudaContext::new(0).unwrap();
    assert!(super::execution::prepare(&ctx, normalize(&ctx, false, false, 1., 1.)).is_err());
    let normalized = normalize(&ctx, false, false, 1., 1.);
    assert!(super::execution::seed_recipe(&ctx, &normalized, 4, 1, 1, 0).is_err());
    assert!(super::execution::seed_recipe(&ctx, &normalized, 4, 1, u32::MAX, 0).is_err());
    assert!(super::execution::seed_recipe(&ctx, &normalized, 4, 1, 2, 99).is_err());
    let retuned = super::execution::prepare(&ctx, normalize(&ctx, true, false, 1., 1.)).unwrap();
    assert!(retuned.summary().contains("source=tuned"));
    drop(retuned);
    std::fs::remove_dir_all(cache).unwrap();
}
