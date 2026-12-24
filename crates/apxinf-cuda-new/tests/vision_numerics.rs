//! Precision contracts used by vision, through safe public backend APIs.
use apxinf_core::{DType, Tensor};
use apxinf_cuda_new::{ops, transfers, CudaContext, ExecutionSession, PreparedPhase};

fn device(ctx: &CudaContext, shape: Vec<usize>, values: &[f32]) -> Tensor {
    let data: Vec<_> = values.iter().map(|&x| half::bf16::from_f32(x)).collect();
    let host = Tensor::from_bf16(shape, &data).unwrap();
    let buffer = apxinf_cuda_new::CudaBuffer::alloc(host.size_in_bytes(), ctx.device_id()).unwrap();
    buffer
        .copy_from_host_on(host.storage().as_cpu().unwrap(), ctx.stream())
        .unwrap();
    buffer
        .as_tensor(host.shape().clone(), host.dtype())
        .unwrap()
}
fn read(x: &Tensor) -> Vec<f32> {
    transfers::to_cpu(x).unwrap().to_f32_vec().unwrap()
}

#[test]
fn ordered_pairwise_dot_preserves_small_cancellation_in_graph() {
    let ctx = CudaContext::new(0).unwrap();
    let a = device(&ctx, vec![2, 4], &[1.; 8]);
    let b = device(
        &ctx,
        vec![3, 4],
        &[
            1.,
            2f32.powi(-24),
            -1.,
            0.,
            2.,
            -2.,
            3.,
            -3.,
            1.,
            2f32.powi(-100),
            -1.,
            0.,
        ],
    );
    let bias = device(&ctx, vec![3], &[0., 0.5, 0.]);
    let output = device(&ctx, vec![2, 3], &[0.; 6]);
    let run = || {
        let mut out = output.clone();
        let mut gemm = ops::GemmArgs::new(&a, &b, &mut out).with_output_major_weight();
        gemm.policy.numerics = ops::GemmNumerics::PairwiseBf16Odd;
        gemm.policy.allow_fallback = false;
        ops::gemm_bias(&ctx, ops::GemmBiasArgs { gemm, bias: &bias })
    };
    let graph = PreparedPhase::prepare_and_capture(
        &ctx,
        ExecutionSession::with_capacity(1024 * 1024, 0).unwrap(),
        run,
    )
    .unwrap();
    graph.replay().unwrap();
    ctx.synchronize().unwrap();
    assert_eq!(
        read(&output),
        [
            2f32.powi(-23),
            0.5,
            2f32.powi(-23),
            2f32.powi(-23),
            0.5,
            2f32.powi(-23)
        ]
    );
    assert_eq!(read(&a), [1.; 8]);
    assert_eq!(read(&bias), [0., 0.5, 0.]);
    let mut invalid_out = output.clone();
    let mut invalid = ops::GemmArgs::new(&a, &b, &mut invalid_out);
    invalid.policy.numerics = ops::GemmNumerics::PairwiseBf16Odd;
    assert!(ops::gemm_bias(
        &ctx,
        ops::GemmBiasArgs {
            gemm: invalid,
            bias: &bias
        }
    )
    .is_err());
    // A two-lane dot with an odd reduction extent is outside this contract.
    let odd = device(&ctx, vec![2, 3], &[1.; 6]);
    let odd_weight = device(&ctx, vec![3, 3], &[1.; 9]);
    let mut invalid_out = output.clone();
    let mut invalid =
        ops::GemmArgs::new(&odd, &odd_weight, &mut invalid_out).with_output_major_weight();
    invalid.policy.numerics = ops::GemmNumerics::PairwiseBf16Odd;
    assert!(ops::gemm_bias(
        &ctx,
        ops::GemmBiasArgs {
            gemm: invalid,
            bias: &bias
        }
    )
    .is_err());
}

#[test]
fn ordered_pairwise_projection_tiles_keep_cancellation_and_tails_in_graph() {
    let ctx = CudaContext::new(0).unwrap();
    let (n, k) = (1025, 1026);
    // Each four-term group contributes exactly +/-2^-23 under the ordered
    // pair contract, although an ordinary nearest-even sum loses the residual.
    // The final two terms cancel; all 256 groups give +/-2^-15 before BF16.
    let weights: Vec<f32> = (0..n)
        .flat_map(|column| {
            (0..k).map(move |index| {
                let value = if index >= 1024 {
                    if index == 1024 {
                        1.
                    } else {
                        -1.
                    }
                } else {
                    [1., 2f32.powi(-24), -1., 0.][index % 4]
                };
                if column % 2 == 0 {
                    value
                } else {
                    -value
                }
            })
        })
        .collect();
    let weight = device(&ctx, vec![n, k], &weights);
    let bias = device(&ctx, vec![n], &vec![0.; n]);
    // Small, medium and large dispatches, including partial M/N/K tiles.
    for m in [1, 17, 129] {
        let input = device(&ctx, vec![m, k], &vec![1.; m * k]);
        let output = device(&ctx, vec![m, n], &vec![0.; m * n]);
        let run = || {
            let mut out = output.clone();
            let mut gemm = ops::GemmArgs::new(&input, &weight, &mut out).with_output_major_weight();
            gemm.policy.numerics = ops::GemmNumerics::PairwiseBf16Odd;
            gemm.policy.allow_fallback = false;
            ops::gemm_bias(&ctx, ops::GemmBiasArgs { gemm, bias: &bias })
        };
        let graph = PreparedPhase::prepare_and_capture(
            &ctx,
            ExecutionSession::with_capacity(1024 * 1024, 0).unwrap(),
            run,
        )
        .unwrap();
        for _ in 0..2 {
            graph.replay().unwrap();
        }
        ctx.synchronize().unwrap();
        let expected: Vec<_> = (0..m * n)
            .map(|i| {
                if i % n % 2 == 0 {
                    2f32.powi(-15)
                } else {
                    -2f32.powi(-15)
                }
            })
            .collect();
        assert_eq!(read(&output), expected);
        assert_eq!(read(&input), vec![1.; m * k]);
    }
    assert_eq!(read(&weight), weights);
    assert_eq!(read(&bias), vec![0.; n]);
}

#[test]
fn transpose_padding_and_welford_norm_keep_inputs_and_graph_storage() {
    let ctx = CudaContext::new(0).unwrap();
    let input = device(
        &ctx,
        vec![2, 3, 2],
        &(1..=12).map(|x| x as f32).collect::<Vec<_>>(),
    );
    let packed = device(&ctx, vec![2, 2, 4], &[99.; 16]);
    let x = device(&ctx, vec![2, 8], &[0.; 16]);
    let gamma = device(&ctx, vec![8], &[2.; 8]);
    let beta = device(&ctx, vec![8], &[-1., 0., 1., 2., 3., 4., 5., 6.]);
    let normalized = device(&ctx, vec![2, 8], &[99.; 16]);
    let run = || {
        let mut out = packed.clone();
        ops::transpose_pad_channels(&ctx, &input, &mut out)?;
        let mut out = normalized.clone();
        let mut norm = ops::NormArgs::layer(&x, &gamma, &beta, &mut out, 1e-6);
        norm.numerics = ops::NormNumerics::Welford4F32;
        ops::norm::norm(&ctx, norm)
    };
    let graph = PreparedPhase::prepare_and_capture(
        &ctx,
        ExecutionSession::with_capacity(1024 * 1024, 0).unwrap(),
        run,
    )
    .unwrap();
    for _ in 0..2 {
        graph.replay().unwrap();
    }
    ctx.synchronize().unwrap();
    assert_eq!(
        read(&packed),
        [1., 3., 5., 0., 2., 4., 6., 0., 7., 9., 11., 0., 8., 10., 12., 0.]
    );
    assert_eq!(
        read(&normalized),
        [-1., 0., 1., 2., 3., 4., 5., 6., -1., 0., 1., 2., 3., 4., 5., 6.]
    );
    assert_eq!(read(&x), [0.; 16]);
    assert_eq!(read(&input), (1..=12).map(|x| x as f32).collect::<Vec<_>>());
    let mut alias = input.reshape(vec![2, 2, 3]).unwrap();
    assert!(ops::transpose_pad_channels(&ctx, &input, &mut alias).is_err());
    let bad = device(&ctx, vec![2, 7], &[1.; 14]);
    let mut bad_out = bad.clone();
    let mut args = ops::NormArgs::layer(&bad, &gamma, &beta, &mut bad_out, 1e-6);
    args.numerics = ops::NormNumerics::Welford4F32;
    assert!(ops::norm::norm(&ctx, args).is_err());
    assert_eq!(packed.dtype(), DType::BF16);
}

#[test]
fn staged_exp2_gelu_matches_pinned_bf16_cpu_values() {
    // PyTorch 2.14 CPU, oneDNN 3.12 SVE128, gelu(approximate="tanh").
    let values = [
        -8., -4., -3., -2., -1.5, -1., -0.5, -0.125, -0.015625, 0., 0.015625, 0.125, 0.5, 1., 1.5,
        2., 3., 4., 8.,
    ];
    let expected = [
        0.,
        -0.00007009506225585938,
        -0.003631591796875,
        -0.04541015625,
        -0.1005859375,
        -0.1591796875,
        -0.154296875,
        -0.056396484375,
        -0.007720947265625,
        0.,
        0.0079345703125,
        0.06884765625,
        0.345703125,
        0.83984375,
        1.3984375,
        1.953125,
        3.,
        4.,
        8.,
    ];
    let ctx = CudaContext::new(0).unwrap();
    let input = device(&ctx, vec![1, values.len()], &values);
    let output = device(&ctx, vec![1, values.len()], &vec![0.; values.len()]);
    let run = || {
        let mut out = output.clone();
        let mut args =
            ops::PointwiseArgs::new(ops::PointwiseSemantic::BiasActivation, &input, &mut out);
        args.activation = ops::PointwiseActivation::GeluTanhExp2;
        ops::pointwise(&ctx, args)
    };
    let graph = PreparedPhase::prepare_and_capture(
        &ctx,
        ExecutionSession::with_capacity(1024 * 1024, 0).unwrap(),
        run,
    )
    .unwrap();
    graph.replay().unwrap();
    ctx.synchronize().unwrap();
    assert_eq!(read(&output), expected);
    assert_eq!(read(&input), values);
}

#[test]
fn staged_axial_rope_matches_independent_rotation_and_preserves_values() {
    let ctx = CudaContext::new(0).unwrap();
    let values: Vec<f32> = (0..4 * 3 * 72)
        .map(|i| ((i * 13 % 127) as f32 - 63.) / 64.)
        .collect();
    let qkv = device(&ctx, vec![4, 216], &values);
    let positions_host = [[0i32, 0], [1, 0], [0, 1], [4, 7]];
    let positions_cpu = Tensor::from_i32(
        vec![4, 2],
        &positions_host.into_iter().flatten().collect::<Vec<_>>(),
    )
    .unwrap();
    let positions_buffer =
        apxinf_cuda_new::CudaBuffer::alloc(positions_cpu.size_in_bytes(), 0).unwrap();
    positions_buffer
        .copy_from_host_on(positions_cpu.storage().as_cpu().unwrap(), ctx.stream())
        .unwrap();
    let positions = positions_buffer
        .as_tensor(positions_cpu.shape().clone(), positions_cpu.dtype())
        .unwrap();
    let q = device(&ctx, vec![4, 1, 72], &vec![0.; 4 * 72]);
    // Keep distinct output allocations; exact aliases between Q/K/V are invalid.
    let k = device(&ctx, vec![4, 1, 72], &vec![0.; 4 * 72]);
    let v = device(&ctx, vec![4, 1, 72], &vec![0.; 4 * 72]);
    let run = || {
        let (mut qo, mut ko, mut vo) = (q.clone(), k.clone(), v.clone());
        ops::split_qkv_axial_rope(
            &ctx,
            ops::AxialRopeArgs {
                qkv: &qkv,
                bias: None,
                positions: &positions,
                query: &mut qo,
                key: &mut ko,
                value: &mut vo,
                theta: 10_000.,
                numerics: ops::AxialRopeNumerics::StagedFp32,
            },
        )
    };
    let phase = PreparedPhase::prepare_and_capture(
        &ctx,
        ExecutionSession::with_capacity(1 << 20, 0).unwrap(),
        run,
    )
    .unwrap();
    phase.replay().unwrap();
    ctx.synchronize().unwrap();
    let outputs = [read(&q), read(&k), read(&v)];
    let frequencies: Vec<f32> = (0..18).map(|i| 10_000f32.powf(-(i as f32) / 18.)).collect();
    let frequencies =
        transfers::to_cuda_on(&ctx, &Tensor::from_f32(vec![18], &frequencies).unwrap()).unwrap();
    let mut q_only = device(&ctx, vec![4, 1, 72], &vec![0.; 4 * 72]);
    let mut k_only = device(&ctx, vec![4, 1, 72], &vec![0.; 4 * 72]);
    ops::split_qk_axial_rope_with_frequencies(
        &ctx,
        &qkv,
        &positions,
        &mut q_only,
        &mut k_only,
        &frequencies,
    )
    .unwrap();
    ctx.synchronize().unwrap();
    let packed = [read(&q_only), read(&k_only)];
    for token in 0..4 {
        for channel in 0..72 {
            assert_eq!(
                outputs[2][token * 72 + channel],
                values[token * 216 + 144 + channel]
            );
        }
        for (part, actual) in outputs[..2].iter().enumerate() {
            for d in 0..36 {
                let axis = d / 18;
                let frequency = 1.0f64 / 10_000.0f64.powf((d % 18) as f64 / 18.);
                let angle = positions_host[token][axis] as f64 * frequency;
                let x = values[token * 216 + part * 72 + d] as f64;
                let y = values[token * 216 + part * 72 + d + 36] as f64;
                let expected = [
                    x * angle.cos() - y * angle.sin(),
                    y * angle.cos() + x * angle.sin(),
                ];
                for (index, want) in [d, d + 36].into_iter().zip(expected) {
                    // One BF16 rounding step at magnitude below2; this covers
                    // the independent f64-vs-staged-f32 trigonometric rounding.
                    assert!((actual[token * 72 + index] - want as f32).abs() <= 1. / 128.);
                    assert!((packed[part][token * 72 + index] - want as f32).abs() <= 1. / 128.);
                }
            }
        }
    }
    assert_eq!(read(&qkv), values);
}

#[test]
fn ordered_pairwise_flushes_products_and_handles_overflow_and_nan() {
    let ctx = CudaContext::new(0).unwrap();
    let tiny = 2f32.powi(-133); // Smallest positive BF16 subnormal.
    let normal = 2f32.powi(-126);
    let max = half::bf16::MAX.to_f32();
    let input = device(
        &ctx,
        vec![2, 4],
        &[1., 1., 1., 1., normal, normal, normal, normal],
    );
    let weights = device(
        &ctx,
        vec![6, 4],
        &[
            tiny,
            tiny,
            0.,
            0.,
            0.5,
            0.5,
            0.,
            0.,
            max,
            max,
            0.,
            0.,
            -max,
            -max,
            0.,
            0.,
            f32::INFINITY,
            f32::NEG_INFINITY,
            0.,
            0.,
            normal,
            -normal,
            0.,
            0.,
        ],
    );
    let bias = device(&ctx, vec![6], &[0.; 6]);
    let mut output = device(&ctx, vec![2, 6], &[42.; 12]);
    let mut gemm = ops::GemmArgs::new(&input, &weights, &mut output).with_output_major_weight();
    gemm.policy.numerics = ops::GemmNumerics::PairwiseBf16Odd;
    gemm.policy.allow_fallback = false;
    ops::gemm_bias(&ctx, ops::GemmBiasArgs { gemm, bias: &bias }).unwrap();
    ctx.synchronize().unwrap();
    let actual = read(&output);
    let expected = [
        0.,
        1.,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
        0.,
        0.,
        0.,
        7.96875,
        -7.96875,
        f32::NAN,
        0.,
    ];
    for (actual, expected) in actual.into_iter().zip(expected) {
        if expected.is_nan() {
            assert!(actual.is_nan());
        } else {
            assert_eq!(actual.to_bits(), expected.to_bits());
        }
    }
}
