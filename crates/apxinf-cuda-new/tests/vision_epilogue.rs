//! Shared BF16 bias/GELU epilogue: representative Qwen and X-VLA widths.
use apxinf_core::{DType, Shape, Tensor};
use apxinf_cuda_new::{ops, transfers, CudaBuffer, CudaContext, ExecutionSession, PreparedPhase};

fn upload(ctx: &CudaContext, shape: Vec<usize>, values: &[half::bf16]) -> Tensor {
    let host = Tensor::from_bf16(shape, values).unwrap();
    let buffer = CudaBuffer::alloc(host.size_in_bytes(), ctx.device_id()).unwrap();
    buffer
        .copy_from_host_on(host.storage().as_cpu().unwrap(), ctx.stream())
        .unwrap();
    buffer.as_tensor(host.shape().clone(), DType::BF16).unwrap()
}

#[test]
fn shared_vision_bias_gelu_preserves_reference_canaries_and_graph_replay() {
    let ctx = CudaContext::new(0).unwrap();
    let k: usize = 16;
    // Covers Qwen visual widths, X-VLA stage/text widths, and both fallback
    // reasons (non-vector width or an unaligned but valid BF16 bias view).
    for (m, n, bias_padding) in [
        (1usize, 512usize, 0usize),
        (17, 1152, 0),
        (100, 4096, 0),
        (256, 4304, 0),
        (49, 4608, 0),
        (17, 4097, 0),
        (17, 4096, 1),
    ] {
        let a: Vec<_> = (0..m * k)
            .map(|i| half::bf16::from_f32(((i / k + i % k) % 7) as f32 / 8. - 0.375))
            .collect();
        let b: Vec<_> = (0..k * n)
            .map(|i| half::bf16::from_f32(((i / n * 3 + i % n) % 11) as f32 / 16. - 0.3125))
            .collect();
        let bias: Vec<_> = (0..n + bias_padding)
            .map(|i| {
                half::bf16::from_f32((i.saturating_sub(bias_padding) % 23) as f32 / 32. - 0.34375)
            })
            .collect();
        let input = upload(&ctx, vec![m, k], &a);
        let weight = upload(&ctx, vec![k, n], &b);
        let bias_owner = upload(&ctx, vec![n + bias_padding], &bias);
        let bias_view = CudaBuffer::from_tensor(&bias_owner)
            .unwrap()
            .view(bias_padding * 2, n * 2)
            .unwrap()
            .as_tensor(Shape::new(vec![n]), DType::BF16)
            .unwrap();
        let sentinel = half::bf16::from_f32(-99.);
        let output_owner = upload(&ctx, vec![m * n + 16], &vec![sentinel; m * n + 16]);
        let output = CudaBuffer::from_tensor(&output_owner)
            .unwrap()
            .view(16, m * n * 2)
            .unwrap()
            .as_tensor(Shape::new(vec![m, n]), DType::BF16)
            .unwrap();
        let run = || {
            let mut out = output.clone();
            let gemm = ops::GemmArgs::new(&input, &weight, &mut out);
            ops::gemm_bias_gelu(
                &ctx,
                ops::GemmBiasGeluArgs {
                    gemm,
                    bias: &bias_view,
                },
            )
        };
        let phase = PreparedPhase::prepare_and_capture(
            &ctx,
            ExecutionSession::with_capacity(16 * 1024 * 1024, 0).unwrap(),
            run,
        )
        .unwrap();
        for _ in 0..2 {
            phase.replay().unwrap();
        }
        ctx.synchronize().unwrap();
        let host = transfers::to_cpu(&output_owner).unwrap();
        let actual = host.as_bf16().unwrap();
        assert!(actual[..8]
            .iter()
            .chain(&actual[m * n + 8..])
            .all(|&v| v == sentinel));
        for row in 0..m {
            for col in 0..n {
                // Dyadic inputs make this independent F64 dot exact; the
                // operator rounds the projection to BF16 before adding bias
                // in F32 and applying tanh GELU, with no bias-round step.
                let dot: f64 = (0..k)
                    .map(|j| a[row * k + j].to_f32() as f64 * b[j * n + col].to_f32() as f64)
                    .sum();
                let x = half::bf16::from_f32(dot as f32).to_f32() as f64
                    + bias[col + bias_padding].to_f32() as f64;
                let value =
                    0.5 * x * (1. + (0.7978845608028654 * (x + 0.044715 * x * x * x)).tanh());
                let want = half::bf16::from_f32(value as f32);
                let got = actual[8 + row * n + col];
                assert!(got.is_finite());
                assert!(got == want || (got.is_sign_negative() == want.is_sign_negative()
                    && got.to_bits().abs_diff(want.to_bits()) <= 1),
                    "m={m} n={n} bias_padding={bias_padding} row={row} col={col}: {got:?} vs {want:?}");
            }
        }
        for (tensor, values) in [(&input, &a), (&weight, &b), (&bias_owner, &bias)] {
            assert_eq!(
                transfers::to_cpu(tensor).unwrap().as_bf16().unwrap(),
                values
            );
        }
    }
}
