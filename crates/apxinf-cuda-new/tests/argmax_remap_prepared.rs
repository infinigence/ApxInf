use apxinf_core::{DType, Shape, Tensor};
use apxinf_cuda_new::{capture, ops, transfers, CudaBuffer, CudaContext, ExecutionSession};
use half::bf16;

fn read_index(t: &Tensor) -> i32 {
    transfers::to_cpu(t).unwrap().as_i32().unwrap()[0]
}
fn data(n: usize, pattern: usize) -> Vec<bf16> {
    let mut values: Vec<_> = (0..n)
        .map(|i| bf16::from_f32(((i * 37 % 65521) as f32 - 32760.) / 1024.))
        .collect();
    match pattern {
        1 => values.fill(bf16::ONE),
        2 => values
            .iter_mut()
            .enumerate()
            .for_each(|(i, x)| *x = bf16::from_bits(if i % 2 == 0 { 0 } else { 0x8000 })),
        3 => values.fill(bf16::from_bits(0x7fc1)),
        4 => values.fill(bf16::NEG_INFINITY),
        5 => values.fill(bf16::INFINITY),
        6 => {
            values.fill(bf16::from_f32(-1.));
            for i in [255, 511, 8191, 8447, 131071] {
                if i < n {
                    values[i] = bf16::from_f32(10.);
                }
            }
        }
        _ => {}
    }
    values
}
fn upload(ctx: &CudaContext, values: &[bf16]) -> Tensor {
    let tensor = transfers::to_cuda(
        &Tensor::from_bf16(vec![values.len()], values).unwrap(),
        ctx.device_id(),
    )
    .unwrap();
    ctx.synchronize().unwrap();
    tensor
}
fn output(ctx: &CudaContext) -> Tensor {
    CudaBuffer::alloc(4, ctx.device_id())
        .unwrap()
        .as_tensor(Shape::new(vec![1]), DType::I32)
        .unwrap()
}

#[test]
fn prepared_remap_matches_legacy_ieee_ties_and_graph_lifetimes() {
    let ctx = CudaContext::new(0).unwrap();
    for n in [65536, 131712, 248320] {
        let mapping: Vec<i32> = (0..n).map(|i| (i ^ 0x23456) as i32).collect();
        let remap = transfers::to_cuda(&Tensor::from_i32(vec![n], &mapping).unwrap(), 0).unwrap();
        ctx.synchronize().unwrap();
        for pattern in 0..7 {
            let values = data(n, pattern);
            let logits = upload(&ctx, &values);
            let expected = output(&ctx);
            let actual = output(&ctx);
            ops::argmax(
                &ctx,
                ops::ArgmaxArgs::new(&logits, &expected).with_remap(&remap),
            )
            .unwrap();
            let want = read_index(&expected);
            match pattern {
                1 | 5 => assert_eq!(want, mapping[255]),
                2 => assert_eq!(want, mapping[254]),
                3 | 4 => assert_eq!(want, mapping[0]),
                _ => {}
            }
            let session = ExecutionSession::with_capacity(256, 0).unwrap();
            let run = || {
                ops::argmax(
                    &ctx,
                    ops::ArgmaxArgs::new(&logits, &actual).with_remap(&remap),
                )
            };
            ops::prepare_with_session(&session, run).unwrap();
            ops::with_session(&session, run).unwrap();
            assert_eq!(read_index(&actual), want, "N={n} pattern={pattern}");
            let graph = capture(&ctx, || ops::with_session(&session, run)).unwrap();
            for _ in 0..3 {
                graph.replay().unwrap();
            }
            assert_eq!(read_index(&actual), want);
            assert_eq!(
                transfers::to_cpu(&logits)
                    .unwrap()
                    .as_bf16()
                    .unwrap()
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>(),
                values.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
            );
            if ctx.caps().sm == 110
                && ctx.caps().multiprocessor_count == 20
                && ctx.library_versions().cuda.starts_with("13.2")
            {
                // The prepared native profile retains every captured binding.
                drop(session);
                drop(logits);
                graph.replay().unwrap();
                assert_eq!(read_index(&actual), want);
            }
            graph.replay().unwrap();
            drop(graph);
            ctx.synchronize().unwrap();
            assert_eq!(read_index(&actual), want);
        }
        // Rebind one session while an older graph remains alive. Both graphs
        // share prepared scratch but enqueue serially on this stream.
        let session = ExecutionSession::with_capacity(256, 0).unwrap();
        let a = upload(&ctx, &data(n, 1));
        let b = upload(&ctx, &data(n, 2));
        let oa = output(&ctx);
        let ob = output(&ctx);
        ops::prepare_with_session(&session, || {
            ops::argmax(&ctx, ops::ArgmaxArgs::new(&a, &oa).with_remap(&remap))
        })
        .unwrap();
        let ga = capture(&ctx, || {
            ops::with_session(&session, || {
                ops::argmax(&ctx, ops::ArgmaxArgs::new(&a, &oa).with_remap(&remap))
            })
        })
        .unwrap();
        ops::prepare_with_session(&session, || {
            ops::argmax(&ctx, ops::ArgmaxArgs::new(&b, &ob).with_remap(&remap))
        })
        .unwrap();
        let gb = capture(&ctx, || {
            ops::with_session(&session, || {
                ops::argmax(&ctx, ops::ArgmaxArgs::new(&b, &ob).with_remap(&remap))
            })
        })
        .unwrap();
        ga.replay().unwrap();
        gb.replay().unwrap();
        ga.replay().unwrap();
        assert_eq!(read_index(&oa), mapping[255]);
        assert_eq!(read_index(&ob), mapping[254]);
        transfers::copy_cpu_to_cuda_on_stream(
            &ctx,
            Tensor::from_bf16(vec![n], &data(n, 2)).unwrap(),
            &a,
        )
        .unwrap();
        ga.replay().unwrap();
        assert_eq!(read_index(&oa), mapping[254]);
        drop((ga, gb));
        ctx.synchronize().unwrap();
    }
}
