use apxinf_core::{DType, Shape, Tensor};
use apxinf_cuda_new::{
    CudaBuffer, CudaContext, KvCacheDecodeMeta, capture,
    ops::sampling::{GreedyAudioArgs, greedy_audio, publish_audio_frame},
    transfers,
};

#[test]
fn greedy_audio_replays_with_history_eos_and_reset() {
    let ctx = CudaContext::new(0).unwrap();
    let alloc = |count, dtype| ctx.allocate_output(Shape::new(vec![count]), dtype).unwrap();
    let logits = alloc(3072, DType::BF16);
    let state = alloc(2, DType::I32);
    let seen = alloc(2048, DType::I8);
    let token = alloc(1, DType::I32);
    let reset = || {
        for tensor in [&state, &seen] {
            CudaBuffer::from_tensor(tensor)
                .unwrap()
                .zero_async(ctx.stream())
                .unwrap();
        }
    };
    let select = || {
        greedy_audio(
            &ctx,
            GreedyAudioArgs {
                logits: &logits,
                seen: &seen,
                state: &state,
                token: &token,
                eos: 2150,
                min_frames_for_eos: 2,
                repetition_penalty: 2.0,
            },
        )
    };
    let upload = |entries: &[(usize, f32)]| {
        let mut values = vec![half::bf16::NEG_INFINITY; 3072];
        for &(idx, value) in entries {
            values[idx] = half::bf16::from_f32(value);
        }
        let bytes = values
            .iter()
            .flat_map(|value| value.to_bits().to_ne_bytes())
            .collect();
        let cpu = Tensor::from_raw(
            Shape::new(vec![3072]),
            DType::BF16,
            apxinf_core::Device::Cpu,
            bytes,
        )
        .unwrap();
        transfers::copy_cpu_to_cuda_on(&ctx, &cpu, &logits).unwrap();
    };
    let check = |expected_token, expected_state: [i32; 2]| {
        ctx.synchronize().unwrap();
        assert_eq!(
            transfers::to_cpu(&token).unwrap().as_i32().unwrap(),
            &[expected_token]
        );
        assert_eq!(
            transfers::to_cpu(&state).unwrap().as_i32().unwrap(),
            &expected_state
        );
    };
    upload(&[(2, 4.0), (256, 4.0), (2048, 80.0), (2150, 8.0)]);
    reset();
    let graph = capture(&ctx, select).unwrap();
    graph.replay().unwrap();
    check(2, [1, 0]);
    graph.replay().unwrap();
    check(256, [2, 0]);
    graph.replay().unwrap();
    check(0, [2, 1]);
    graph.replay().unwrap();
    check(0, [2, 1]);
    reset();
    graph.replay().unwrap();
    check(2, [1, 0]);
    upload(&[(2048, 80.0)]);
    graph.replay().unwrap();
    check(0, [1, 2]);
}

#[test]
fn publish_audio_frame_replays_budget_and_stop_boundaries() {
    let ctx = CudaContext::new(0).unwrap();
    let alloc = |shape: Vec<usize>| ctx.allocate_output(shape.into(), DType::I32).unwrap();
    let frame = alloc(vec![3]);
    let state = alloc(vec![2]);
    let codes = alloc(vec![2, 3]);
    let predicate = alloc(vec![1]);
    let decode = KvCacheDecodeMeta::new_device(&ctx, 8).unwrap();
    let position = decode.device_position().unwrap();
    let write = |dst: &Tensor, values: &[i32]| {
        let host = Tensor::from_i32(dst.shape().clone(), values).unwrap();
        transfers::copy_cpu_to_cuda_on(&ctx, &host, dst).unwrap();
    };
    let read = |src: &Tensor| transfers::to_cpu(src).unwrap().as_i32().unwrap().to_vec();
    let graph = capture(&ctx, || {
        publish_audio_frame(&ctx, &frame, &state, &codes, &decode, &predicate, 7)
    })
    .unwrap();
    let trials = [
        ([0, 0], [91, 92, 93], [-1; 6], 0, 0),
        ([1, 0], [11, 12, 13], [11, 12, 13, -1, -1, -1], 1, 7),
        ([2, 0], [21, 22, 23], [11, 12, 13, 21, 22, 23], 0, 7),
        ([3, 0], [91, 92, 93], [11, 12, 13, 21, 22, 23], 0, 7),
        ([1, 1], [91, 92, 93], [11, 12, 13, 21, 22, 23], 0, 7),
        ([1, 0], [31, 32, 33], [31, 32, 33, 21, 22, 23], 1, 7),
        ([1, 2], [91, 92, 93], [31, 32, 33, 21, 22, 23], 0, 7),
    ];
    write(&codes, &[-1; 6]);
    for (words, values, history, more, row) in trials {
        write(&state, &words);
        write(&frame, &values);
        graph.replay().unwrap();
        ctx.synchronize().unwrap();
        assert_eq!(read(&codes), history);
        assert_eq!(read(&predicate), [more]);
        assert_eq!(read(&position), [row]);
    }
    assert!(publish_audio_frame(&ctx, &frame, &state, &codes, &decode, &position, 7).is_err());
    assert!(publish_audio_frame(&ctx, &frame, &state, &codes, &decode, &predicate, 8).is_err());
}
