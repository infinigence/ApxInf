use apxinf_core::{DType, Tensor};
use apxinf_cuda_new::{capture, norm, transfers, CudaContext, NormArgs, NormNumerics};
use half::bf16;

fn upload(shape: Vec<usize>, values: &[f32], dtype: DType) -> Tensor {
    let host = if dtype == DType::F32 {
        Tensor::from_f32(shape, values).unwrap()
    } else {
        Tensor::from_bf16(
            shape,
            &values
                .iter()
                .copied()
                .map(bf16::from_f32)
                .collect::<Vec<_>>(),
        )
        .unwrap()
    };
    transfers::to_cuda(&host, 0).unwrap()
}

#[test]
fn rms_float_statistics_staged_affine_and_captured_lifetime() {
    let context = CudaContext::new(0).unwrap();
    for (rows, columns) in [(1, 7), (17, 128), (33, 257), (297, 4096)] {
        for dtype in [DType::BF16, DType::F32] {
            let round = |value| {
                if dtype == DType::BF16 {
                    bf16::from_f32(value).to_f32()
                } else {
                    value
                }
            };
            let values = (0..rows * columns)
                .map(|index| round(((index * 37 % 1009) as f32 - 504.0) / 127.0))
                .collect::<Vec<_>>();
            let weight = (0..columns)
                .map(|index| round(0.5 + (index % 23) as f32 / 17.0))
                .collect::<Vec<_>>();
            let input = upload(vec![rows, columns], &values, dtype);
            let scale = upload(vec![columns], &weight, dtype);
            let output = upload(vec![rows, columns], &vec![0.0; values.len()], dtype);
            let run = || {
                let mut args = NormArgs::rms(&input, &scale, &output, 1e-6);
                if dtype == DType::BF16 {
                    args.numerics = NormNumerics::StagedBf16;
                }
                norm(&context, args)
            };
            run().unwrap();
            context.synchronize().unwrap();
            let actual = transfers::to_cpu(&output).unwrap().to_f32_vec().unwrap();
            for row in 0..rows {
                let source = &values[row * columns..(row + 1) * columns];
                let mean = source
                    .iter()
                    .map(|&value| (value as f64).powi(2))
                    .sum::<f64>()
                    / columns as f64;
                for column in 0..columns {
                    let normalized = round((source[column] as f64 / (mean + 1e-6).sqrt()) as f32);
                    let expected = round(normalized * weight[column]);
                    let tolerance = if dtype == DType::BF16 { 0.016 } else { 2e-5 };
                    assert!(
                        (actual[row * columns + column] - expected).abs()
                            <= tolerance * (1.0 + expected.abs())
                    );
                }
            }
            if dtype == DType::BF16 {
                let ones = upload(vec![columns], &vec![1.0; columns], dtype);
                let normalized = upload(vec![rows, columns], &vec![0.0; values.len()], dtype);
                let mut args = NormArgs::rms(&input, &ones, &normalized, 1e-6);
                args.numerics = NormNumerics::StagedBf16;
                norm(&context, args).unwrap();
                context.synchronize().unwrap();
                let normalized = transfers::to_cpu(&normalized)
                    .unwrap()
                    .to_f32_vec()
                    .unwrap();
                let expected = normalized
                    .iter()
                    .enumerate()
                    .map(|(index, &value)| round(value * weight[index % columns]))
                    .collect::<Vec<_>>();
                assert_eq!(actual, expected);
            }
            let graph = capture(&context, run).unwrap();
            drop(input);
            drop(scale);
            graph.replay().unwrap();
            context.synchronize().unwrap();
            assert_eq!(
                transfers::to_cpu(&output).unwrap().to_f32_vec().unwrap(),
                actual
            );
        }
    }
}
