use apxinf_core::{DType, Shape, Tensor};
use apxinf_cuda_new::{capture, ops, transfers, CudaContext};
use half::bf16;

fn input(shape: Vec<usize>, seed: usize) -> Tensor {
    let values = (0..shape.iter().product())
        .map(|index| bf16::from_f32(((index * 37 + seed * 101) % 1009) as f32 / 1009.0 - 0.5))
        .collect::<Vec<_>>();
    Tensor::from_bf16(shape, &values).unwrap()
}

fn reference(query: &Tensor, key: &Tensor, value: &Tensor, causal: bool) -> Vec<f32> {
    let [batch, query_tokens, query_heads, width] =
        <[usize; 4]>::try_from(query.shape().dims()).unwrap();
    let key_tokens = key.shape().dims()[1];
    let key_heads = key.shape().dims()[2];
    let queries = query.to_f32_vec().unwrap();
    let keys = key.to_f32_vec().unwrap();
    let values = value.to_f32_vec().unwrap();
    let mut output = vec![0.0; query.numel()];
    for sample in 0..batch {
        for token in 0..query_tokens {
            let active = if causal {
                key_tokens - query_tokens + token + 1
            } else {
                key_tokens
            };
            for head in 0..query_heads {
                let key_head = head / (query_heads / key_heads);
                let query_offset = ((sample * query_tokens + token) * query_heads + head) * width;
                let scores = (0..active)
                    .map(|position| {
                        let key_offset =
                            ((sample * key_tokens + position) * key_heads + key_head) * width;
                        (0..width)
                            .map(|channel| {
                                queries[query_offset + channel] as f64
                                    * keys[key_offset + channel] as f64
                            })
                            .sum::<f64>()
                            / (width as f64).sqrt()
                    })
                    .collect::<Vec<_>>();
                let maximum = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let probabilities = scores
                    .iter()
                    .map(|score| (score - maximum).exp())
                    .collect::<Vec<_>>();
                let denominator = probabilities.iter().sum::<f64>();
                for channel in 0..width {
                    output[query_offset + channel] = probabilities
                        .iter()
                        .enumerate()
                        .map(|(position, probability)| {
                            let value_offset =
                                ((sample * key_tokens + position) * key_heads + key_head) * width;
                            probability * values[value_offset + channel] as f64
                        })
                        .sum::<f64>() as f32
                        / denominator as f32;
                }
            }
        }
    }
    output
}

#[test]
fn unfused_softmax_matches_independent_dense_and_causal_gqa_reference() {
    let context = CudaContext::new_with_autotune(0, false).unwrap();
    for (batch, tokens, key_tokens, heads, key_heads, width, causal) in
        [(2, 7, 11, 4, 4, 72, false), (1, 9, 9, 4, 2, 128, true)]
    {
        let query_host = input(vec![batch, tokens, heads, width], 1);
        let key_host = input(vec![batch, key_tokens, key_heads, width], 2);
        let value_host = input(vec![batch, key_tokens, key_heads, width], 3);
        let query = transfers::to_cuda(&query_host, 0).unwrap();
        let key = transfers::to_cuda(&key_host, 0).unwrap();
        let value = transfers::to_cuda(&value_host, 0).unwrap();
        let output = context
            .allocate_output(Shape::new(query.shape().dims().to_vec()), DType::BF16)
            .unwrap();
        let run = || {
            let mut target = output.clone();
            let mut args = ops::AttentionArgs::new(&query, &key, &value, &mut target);
            args.scale = (width as f64).powf(-0.5) as f32;
            args.numerics = ops::AttentionNumerics::UnfusedSoftmax;
            args.policy.online_tune = false;
            args.policy.cache_dir = Some(String::new());
            if causal {
                args = args.causal();
            }
            ops::attention(&context, args)
        };
        let session = ops::ExecutionSession::with_provider_workspace(
            ops::GraphWorkspace::new(64 * 1024 * 1024, 0).unwrap(),
            apxinf_cuda_new::ProviderWorkspace::default(),
        );
        session.prepare(run).unwrap();
        context.synchronize().unwrap();
        let eager = transfers::to_cpu(&output).unwrap().to_f32_vec().unwrap();
        for (actual, expected) in
            eager
                .iter()
                .zip(reference(&query_host, &key_host, &value_host, causal))
        {
            assert!((actual - expected).abs() < 0.005 + 0.005 * expected.abs());
        }
        let graph = capture(&context, || session.run(run)).unwrap();
        graph.replay().unwrap();
        context.synchronize().unwrap();
        assert_eq!(
            eager,
            transfers::to_cpu(&output).unwrap().to_f32_vec().unwrap()
        );
        let changed = Tensor::from_bf16(
            value_host.shape().dims().to_vec(),
            &value_host
                .as_bf16()
                .unwrap()
                .iter()
                .map(|value| bf16::from_f32(value.to_f32() + 0.25))
                .collect::<Vec<_>>(),
        )
        .unwrap();
        transfers::copy_cpu_to_cuda(&changed, &value).unwrap();
        graph.replay().unwrap();
        context.synchronize().unwrap();
        let updated = transfers::to_cpu(&output).unwrap().to_f32_vec().unwrap();
        assert_ne!(eager, updated);
        for (actual, expected) in
            updated
                .iter()
                .zip(reference(&query_host, &key_host, &changed, causal))
        {
            assert!((actual - expected).abs() < 0.005 + 0.005 * expected.abs());
        }
    }
}

#[test]
fn unfused_softmax_rejects_unsupported_width_without_changing_default() {
    let context = CudaContext::new_with_autotune(0, false).unwrap();
    let tensor = transfers::to_cuda(&input(vec![1, 4, 2, 64], 1), 0).unwrap();
    let mut output = context
        .allocate_output(Shape::new(vec![1, 4, 2, 64]), DType::BF16)
        .unwrap();
    let mut args = ops::AttentionArgs::new(&tensor, &tensor, &tensor, &mut output);
    assert_eq!(args.numerics, ops::AttentionNumerics::Flexible);
    args.policy.online_tune = false;
    args.policy.cache_dir = Some(String::new());
    args.numerics = ops::AttentionNumerics::UnfusedSoftmax;
    assert!(ops::attention(&context, args).is_err());
    let mut args = ops::AttentionArgs::new(&tensor, &tensor, &tensor, &mut output);
    args.policy.online_tune = false;
    ops::attention(&context, args).unwrap();
    context.synchronize().unwrap();
    assert!(transfers::to_cpu(&output)
        .unwrap()
        .to_f32_vec()
        .unwrap()
        .iter()
        .all(|value| value.is_finite()));
}
