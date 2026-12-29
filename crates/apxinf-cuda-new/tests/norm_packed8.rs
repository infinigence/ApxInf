//! Packed 2048-wide fused RMS must keep the scalar reduction and BF16 boundaries.
use apxinf_core::{DType, Shape, Tensor};
use apxinf_cuda_new::{
    capture, fused_add_norm, Affine, BiasOrder, CudaBuffer, CudaContext, FusedAddNormArgs,
    NormKind, NormNumerics,
};
use half::bf16;

fn tensor(shape: Vec<usize>, values: &[f32], offset: usize) -> Tensor {
    let buffer = CudaBuffer::alloc(values.len() * 2 + offset, 0)
        .unwrap()
        .view(offset, values.len() * 2)
        .unwrap();
    let bytes: Vec<_> = values
        .iter()
        .flat_map(|v| bf16::from_f32(*v).to_bits().to_ne_bytes())
        .collect();
    let t = buffer.as_tensor(Shape::new(shape), DType::BF16).unwrap();
    apxinf_cuda_new::transfers::copy_cpu_to_cuda(
        &Tensor::from_raw(t.shape().clone(), DType::BF16, apxinf_core::Device::Cpu, bytes).unwrap(),
        &t,
    )
    .unwrap();
    t
}

fn bits(t: &Tensor) -> Vec<u8> {
    let mut bytes = vec![0; t.size_in_bytes()];
    CudaBuffer::from_tensor(t)
        .unwrap()
        .copy_to_host(&mut bytes)
        .unwrap();
    bytes
}

#[test]
fn packed8_fused_rms_matches_scalar_with_bias_rounding_and_in_place_graph() {
    let ctx = CudaContext::new(0).unwrap();
    let cols = 2048;
    for rows in [1, 7, 17] {
        for bias_enabled in [false, true] {
            for eps in [1e-6, 0.125] {
                let input: Vec<_> = (0..rows * cols)
                    .map(|i| {
                        if i < cols {
                            0.
                        } else {
                            ((i * 37 % 509) as f32 - 254.) / 128.
                        }
                    })
                    .collect();
                let residual: Vec<_> = (0..rows * cols)
                    .map(|i| {
                        if i < cols {
                            0.
                        } else {
                            ((i * 13 % 257) as f32 - 128.) / 256.
                        }
                    })
                    .collect();
                let weights: Vec<_> = (0..cols).map(|i| (i % 17) as f32 / 16. - 0.5).collect();
                let biases: Vec<_> = (0..cols)
                    .map(|i| (i % 7) as f32 / 512. - 3. / 512.)
                    .collect();
                let run = |offset: usize, graph: bool| {
                    // A legal two-byte view forces the scalar dispatch without
                    // mutating the process-wide APXINF_NORM_SCALAR environment.
                    let x = tensor(vec![rows, cols], &input, offset);
                    let r = tensor(vec![rows, cols], &residual, offset);
                    let w = tensor(vec![cols], &weights, offset);
                    let b = tensor(vec![cols], &biases, offset);
                    let y = tensor(vec![rows, cols], &vec![0.; rows * cols], offset);
                    let operation = || {
                        fused_add_norm(
                            &ctx,
                            FusedAddNormArgs {
                                input: &x,
                                residual: &r,
                                bias: bias_enabled.then_some(&b),
                                gate: None,
                                hidden: &r,
                                normalized: Some(&y),
                                kind: NormKind::Rms,
                                affine: Affine::Weight {
                                    weight: &w,
                                    bias: None,
                                    offset: false,
                                },
                                quantized: None,
                                numerics: NormNumerics::Flexible,
                                bias_order: BiasOrder::SingleRound,
                                eps,
                            },
                        )
                    };
                    if graph {
                        let captured = capture(&ctx, operation).unwrap();
                        captured.replay().unwrap();
                    } else {
                        operation().unwrap();
                    }
                    ctx.synchronize().unwrap();
                    (bits(&r), bits(&y))
                };
                let expected = run(2, false);
                assert_eq!(
                    run(0, false),
                    expected,
                    "rows={rows},bias={bias_enabled},eps={eps}"
                );
                assert_eq!(
                    run(0, true),
                    expected,
                    "captured rows={rows},bias={bias_enabled},eps={eps}"
                );
            }
        }
    }
}
