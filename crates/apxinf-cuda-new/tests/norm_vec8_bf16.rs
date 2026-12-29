//! Vectorized BF16 RMSNorm / residual-add / fused residual+RMSNorm parity tests.
use apxinf_core::{DType, Shape, Tensor};
use apxinf_cuda_new::{ops, CudaBuffer, CudaContext};
use half::bf16;

fn make_bf16(ctx: &CudaContext, shape: Vec<usize>, values: &[f32]) -> Tensor {
    let bytes: Vec<u8> = values
        .iter()
        .flat_map(|&v| bf16::from_f32(v).to_bits().to_ne_bytes())
        .collect();
    let buf = CudaBuffer::alloc(bytes.len(), ctx.device_id()).unwrap();
    buf.copy_from_host_on(&bytes, ctx.stream()).unwrap();
    buf.as_tensor(Shape::new(shape), DType::BF16).unwrap()
}

fn read_bf16(t: &Tensor) -> Vec<f32> {
    let mut bytes = vec![0u8; t.size_in_bytes()];
    CudaBuffer::from_tensor(t)
        .unwrap()
        .copy_to_host(&mut bytes)
        .unwrap();
    bytes
        .chunks_exact(2)
        .map(|b| bf16::from_bits(u16::from_ne_bytes([b[0], b[1]])).to_f32())
        .collect()
}

#[test]
fn bf16_vec8_norm_and_fused_add_norm_match_cpu_reference() {
    let ctx = CudaContext::new(0).unwrap();
    let eps = 1e-5_f32;
    for (rows, cols) in [(1, 2048), (7, 256), (9, 1024), (17, 2048), (4, 4096), (2, 8192)] {
        let proj_vals: Vec<f32> = (0..rows * cols)
            .map(|i| (((i * 29) % 307) as f32 - 153.0) / 128.0)
            .collect();
        let res_vals: Vec<f32> = (0..rows * cols)
            .map(|i| (((i * 43 + 7) % 251) as f32 - 125.0) / 128.0)
            .collect();
        let w_vals: Vec<f32> = (0..cols)
            .map(|c| 0.5 + ((c * 17 % 97) as f32) / 97.0)
            .collect();

        let proj = make_bf16(&ctx, vec![rows, cols], &proj_vals);
        let res = make_bf16(&ctx, vec![rows, cols], &res_vals);
        let res_alias = make_bf16(&ctx, vec![rows, cols], &res_vals);
        let res_add = make_bf16(&ctx, vec![rows, cols], &res_vals);
        let weight = make_bf16(&ctx, vec![cols], &w_vals);

        let plain_out = make_bf16(&ctx, vec![rows, cols], &vec![0.0; rows * cols]);
        let fused_out = make_bf16(&ctx, vec![rows, cols], &vec![0.0; rows * cols]);

        ops::norm::norm(&ctx, ops::NormArgs::rms(&proj, &weight, &plain_out, eps)).unwrap();
        ops::residual_add(
            &ctx,
            ops::ResidualAddArgs {
                input: &proj,
                bias: None,
                residual: &res_add,
                gate: None,
                hidden: &res_add,
                bias_order: ops::BiasOrder::SingleRound,
            },
        )
        .unwrap();
        ops::fused_add_norm(
            &ctx,
            ops::FusedAddNormArgs {
                input: &proj,
                bias: None,
                residual: &res_alias,
                gate: None,
                hidden: &res_alias,
                normalized: Some(&fused_out),
                kind: ops::NormKind::Rms,
                affine: ops::Affine::Weight {
                    weight: &weight,
                    bias: None,
                    offset: false,
                },
                quantized: None,
                numerics: ops::NormNumerics::Flexible,
                bias_order: ops::BiasOrder::SingleRound,
                eps,
            },
        )
        .unwrap();
        ctx.synchronize().unwrap();

        let proj_bf16 = read_bf16(&proj);
        let res_bf16 = read_bf16(&res);
        let w_bf16 = read_bf16(&weight);
        let plain_actual = read_bf16(&plain_out);
        let add_actual = read_bf16(&res_add);
        let alias_actual = read_bf16(&res_alias);
        let fused_actual = read_bf16(&fused_out);

        assert_eq!(add_actual, alias_actual, "hidden mismatch at {rows}x{cols}");
        for r in 0..rows {
            let off = r * cols;
            let p_row = &proj_bf16[off..off + cols];
            let r_row = &res_bf16[off..off + cols];
            let p_inv = 1.0
                / (p_row.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>() / cols as f64
                    + eps as f64)
                    .sqrt();

            let h_row: Vec<f32> = p_row
                .iter()
                .zip(r_row)
                .map(|(&p, &s)| bf16::from_f32(p + s).to_f32())
                .collect();
            assert_eq!(
                &alias_actual[off..off + cols],
                &h_row[..],
                "exact bf16 add mismatch at {rows}x{cols} row {r}"
            );
            let h_inv = 1.0
                / (h_row.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>() / cols as f64
                    + eps as f64)
                    .sqrt();

            for c in 0..cols {
                let p_exp = bf16::from_f32((p_row[c] as f64 * p_inv * w_bf16[c] as f64) as f32)
                    .to_f32();
                let p_act = plain_actual[off + c];
                assert!(
                    (p_act - p_exp).abs() <= 0.016 * p_exp.abs().max(1.0),
                    "plain rms {rows}x{cols} ({r},{c}): {p_act} vs {p_exp}"
                );

                let f_exp = bf16::from_f32((h_row[c] as f64 * h_inv * w_bf16[c] as f64) as f32)
                    .to_f32();
                let f_act = fused_actual[off + c];
                assert!(
                    (f_act - f_exp).abs() <= 0.016 * f_exp.abs().max(1.0),
                    "fused rms {rows}x{cols} ({r},{c}): {f_act} vs {f_exp}"
                );
            }
        }
    }
}
