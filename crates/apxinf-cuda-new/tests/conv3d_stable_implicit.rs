use apxinf_core::{DType, Shape, Tensor};
use apxinf_cuda_new::{capture, ops, transfers, CudaContext};
use half::bf16;

#[test]
#[ignore = "requires Thor and cuDNN9.19 development/runtime libraries"]
fn stable_nonoverlapping_convolution_matches_cpu_and_replays_changed_input() {
    let context = CudaContext::new_with_autotune(0, false).unwrap();
    let values = (0..8 * 4 * 4 * 3)
        .map(|index| bf16::from_f32((index % 31) as f32 / 32.0 - 0.5))
        .collect::<Vec<_>>();
    let weights = (0..2 * 2 * 2 * 3 * 32)
        .map(|index| bf16::from_f32((index % 19) as f32 / 32.0 - 0.25))
        .collect::<Vec<_>>();
    let input =
        transfers::to_cuda(&Tensor::from_bf16(vec![8, 4, 4, 3], &values).unwrap(), 0).unwrap();
    let weight =
        transfers::to_cuda(&Tensor::from_bf16(vec![24, 32], &weights).unwrap(), 0).unwrap();
    let output = context
        .allocate_output(Shape::new(vec![4, 2, 2, 32]), DType::BF16)
        .unwrap();
    let session = ops::ExecutionSession::with_provider_workspace(
        ops::GraphWorkspace::new(64 * 1024 * 1024, 0).unwrap(),
        apxinf_cuda_new::ProviderWorkspace::default(),
    );
    let run = || {
        let mut target = output.clone();
        let execution = ops::PreparedConv3d::stable_implicit(
            &context,
            ops::Conv3dArgs {
                input: &input,
                history: None,
                weight: &weight,
                geometry: ops::Unfold3dGeometry {
                    kernel: [2; 3],
                    stride: [2; 3],
                    padding_before: [0; 3],
                    padding_after: [0; 3],
                },
                out: &mut target,
                workspace_limit: 64 * 1024 * 1024,
            },
        )?;
        assert!(execution.summary().contains("stable-implicit"));
        execution.enqueue()
    };
    session.prepare(run).unwrap();
    context.synchronize().unwrap();
    let eager = transfers::to_cpu(&output).unwrap().to_f32_vec().unwrap();
    let check = |actual: &[f32], source: &[bf16]| {
        for time in 0..4 {
            for row in 0..2 {
                for column in 0..2 {
                    for channel in 0..32 {
                        let mut expected = 0.0_f64;
                        for temporal in 0..2 {
                            for vertical in 0..2 {
                                for horizontal in 0..2 {
                                    for component in 0..3 {
                                        let input_offset =
                                            ((((time * 2 + temporal) * 4 + row * 2 + vertical)
                                                * 4
                                                + column * 2
                                                + horizontal)
                                                * 3)
                                                + component;
                                        let weight_offset =
                                            (((temporal * 2 + vertical) * 2 + horizontal) * 3
                                                + component)
                                                * 32
                                                + channel;
                                        expected += source[input_offset].to_f32() as f64
                                            * weights[weight_offset].to_f32() as f64;
                                    }
                                }
                            }
                        }
                        let output_offset = ((time * 2 + row) * 2 + column) * 32 + channel;
                        assert!((actual[output_offset] - expected as f32).abs() < 0.005);
                    }
                }
            }
        }
    };
    check(&eager, &values);
    let graph = capture(&context, || session.run(run)).unwrap();
    graph.replay().unwrap();
    context.synchronize().unwrap();
    assert_eq!(
        eager,
        transfers::to_cpu(&output).unwrap().to_f32_vec().unwrap()
    );
    let changed = values
        .iter()
        .map(|value| bf16::from_f32(value.to_f32() + 0.25))
        .collect::<Vec<_>>();
    transfers::copy_cpu_to_cuda(
        &Tensor::from_bf16(vec![8, 4, 4, 3], &changed).unwrap(),
        &input,
    )
    .unwrap();
    graph.replay().unwrap();
    context.synchronize().unwrap();
    let updated = transfers::to_cpu(&output).unwrap().to_f32_vec().unwrap();
    assert_ne!(eager, updated);
    check(&updated, &changed);
}
