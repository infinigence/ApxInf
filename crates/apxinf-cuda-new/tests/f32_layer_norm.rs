use apxinf_core::{DType, Shape, Tensor};
use apxinf_cuda_new::{capture, norm, transfers, CudaBuffer, CudaContext, NormArgs, NormNumerics};

fn tensor(shape: Vec<usize>, values: &[f32], offset: usize) -> Tensor {
    let buffer = CudaBuffer::alloc(values.len() * 4 + offset, 0).unwrap();
    let buffer = buffer.view(offset, values.len() * 4).unwrap();
    let bytes = values
        .iter()
        .flat_map(|value| value.to_ne_bytes())
        .collect::<Vec<_>>();
    buffer.copy_from_host(&bytes).unwrap();
    buffer.as_tensor(Shape::new(shape), DType::F32).unwrap()
}

fn check(input: &[f32], weight: &[f32], bias: &[f32], actual: &Tensor) {
    let actual = transfers::to_cpu(actual).unwrap().to_f32_vec().unwrap();
    let width = weight.len();
    for (row, actual) in input.chunks_exact(width).zip(actual.chunks_exact(width)) {
        let mean = row.iter().map(|&value| value as f64).sum::<f64>() / width as f64;
        let variance = row
            .iter()
            .map(|&value| (value as f64 - mean).powi(2))
            .sum::<f64>()
            / width as f64;
        for column in 0..width {
            let expected = (row[column] as f64 - mean) / (variance + 1e-6).sqrt()
                * weight[column] as f64
                + bias[column] as f64;
            assert!(
                (actual[column] as f64 - expected).abs() <= 2e-5 * (1.0 + expected.abs()),
                "column={column} actual={} expected={expected}",
                actual[column]
            );
        }
    }
}

#[test]
fn f32_layer_norm_matches_cpu_and_replays_changed_input_after_drop() {
    let context = CudaContext::new(0).unwrap();
    for (rows, columns) in [(1, 7), (3, 257), (64, 4096)] {
        let values = (0..rows * columns)
            .map(|index| ((index * 37 % 1009) as f32 - 504.0) / 127.0)
            .collect::<Vec<_>>();
        let weight = (0..columns)
            .map(|index| 0.5 + (index % 13) as f32 / 17.0)
            .collect::<Vec<_>>();
        let bias = (0..columns)
            .map(|index| (index % 19) as f32 / 23.0 - 0.4)
            .collect::<Vec<_>>();
        let input = tensor(vec![rows, columns], &values, 4);
        let scale = tensor(vec![columns], &weight, 4);
        let shift = tensor(vec![columns], &bias, 4);
        let output = tensor(vec![rows, columns], &vec![0.0; values.len()], 4);
        norm(
            &context,
            NormArgs::layer(&input, &scale, &shift, &output, 1e-6),
        )
        .unwrap();
        context.synchronize().unwrap();
        check(&values, &weight, &bias, &output);
        let graph = capture(&context, || {
            norm(
                &context,
                NormArgs::layer(&input, &scale, &shift, &output, 1e-6),
            )
        })
        .unwrap();
        let updated = values
            .iter()
            .enumerate()
            .map(|(index, &value)| value + (index % 7) as f32 / 11.0)
            .collect::<Vec<_>>();
        transfers::copy_cpu_to_cuda(
            &Tensor::from_f32(vec![rows, columns], &updated).unwrap(),
            &input,
        )
        .unwrap();
        drop(input);
        drop(scale);
        drop(shift);
        graph.replay().unwrap();
        context.synchronize().unwrap();
        check(&updated, &weight, &bias, &output);
        if columns % 4 == 0 {
            let stable_input = tensor(vec![rows, columns], &updated, 0);
            let stable_scale = tensor(vec![columns], &weight, 0);
            let stable_shift = tensor(vec![columns], &bias, 0);
            let mut args =
                NormArgs::layer(&stable_input, &stable_scale, &stable_shift, &output, 1e-6);
            args.numerics = NormNumerics::StableLayer;
            norm(&context, args).unwrap();
            context.synchronize().unwrap();
            check(&updated, &weight, &bias, &output);
        }
        graph.replay().unwrap();
        context.synchronize().unwrap();
        check(&updated, &weight, &bias, &output);
    }
}

#[test]
fn f32_layer_norm_supports_exact_alias_and_rejects_other_numerics() {
    let context = CudaContext::new(0).unwrap();
    let values = vec![1.0, 3.0, -2.0, 0.5, 4.0, 0.25];
    let weight = vec![1.0, 0.75, -0.5];
    let bias = vec![0.25, 0.0, 0.5];
    let input = tensor(vec![2, 3], &values, 0);
    let scale = tensor(vec![3], &weight, 0);
    let shift = tensor(vec![3], &bias, 0);
    norm(
        &context,
        NormArgs::layer(&input, &scale, &shift, &input, 1e-6),
    )
    .unwrap();
    context.synchronize().unwrap();
    check(&values, &weight, &bias, &input);
    let mut args = NormArgs::layer(&input, &scale, &shift, &input, 1e-6);
    args.numerics = NormNumerics::StableDecode;
    assert!(norm(&context, args).is_err());
}
