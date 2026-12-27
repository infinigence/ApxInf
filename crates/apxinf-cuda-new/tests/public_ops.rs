//! Public-API integration tests from an external executor's point of view.
//!
//! Adding an L3 operator normally does not require editing this file. Extend it
//! only when the operator changes the public preparation, capture, replay,
//! stream, or lifetime contract exposed to downstream crates.

use apxinf_core::{DType, Shape, Tensor};
use apxinf_cuda_new::{
    CudaBuffer, CudaContext, PreparedPhase, capture,
    ops::{ExecutionSession, GemmArgs, gemm, prepare_with_session, with_session},
};
use half::bf16;

fn bf16_tensor(device: usize, shape: Vec<usize>, values: &[f32]) -> Tensor {
    let words: Vec<u16> = values
        .iter()
        .map(|&value| bf16::from_f32(value).to_bits())
        .collect();
    let bytes: Vec<u8> = words.iter().flat_map(|word| word.to_ne_bytes()).collect();
    apxinf_cuda_new::transfers::to_cuda(
        &Tensor::from_raw(Shape::new(shape), DType::BF16, apxinf_core::Device::Cpu, bytes).unwrap(),
        device,
    )
    .unwrap()
}

fn values(tensor: &Tensor) -> Vec<f32> {
    let buffer = CudaBuffer::from_tensor(tensor).unwrap();
    let mut bytes = vec![0; buffer.len()];
    buffer.copy_to_host(&mut bytes).unwrap();
    bytes
        .chunks_exact(2)
        .map(|bytes| bf16::from_bits(u16::from_ne_bytes([bytes[0], bytes[1]])).to_f32())
        .collect()
}

fn run_gemm(
    ctx: &CudaContext,
    a: &Tensor,
    b: &Tensor,
    out: &mut Tensor,
) -> apxinf_core::Result<()> {
    let mut args = GemmArgs::new(a, b, out);
    args.policy.online_tune = false;
    gemm(ctx, args)
}

#[test]
fn same_public_l3_forward_prepares_captures_and_replays() {
    let ctx = CudaContext::new(0).unwrap();
    let a = bf16_tensor(0, vec![2, 3], &[1.0; 6]);
    let b = bf16_tensor(0, vec![3, 4], &[1.0; 12]);
    let mut out = bf16_tensor(0, vec![2, 4], &[0.0; 8]);
    let observed = CudaBuffer::from_tensor(&out).unwrap();
    let session = ExecutionSession::with_capacity(4096, 0).unwrap();

    prepare_with_session(&session, || run_gemm(&ctx, &a, &b, &mut out)).unwrap();
    let graph = capture(&ctx, || {
        with_session(&session, || run_gemm(&ctx, &a, &b, &mut out))
    })
    .unwrap();

    drop(session);
    drop(a);
    drop(b);

    let sentinel: Vec<u8> = (0..8)
        .flat_map(|_| bf16::from_f32(-123.0).to_bits().to_ne_bytes())
        .collect();
    observed.copy_from_host_on(&sentinel, ctx.stream()).unwrap();
    graph.replay().unwrap();
    ctx.synchronize().unwrap();

    assert!(values(&out).iter().all(|&value| value == 3.0));
    drop(graph);
}

#[test]
fn prepared_phase_runs_the_same_forward_for_prepare_and_capture() {
    let ctx = CudaContext::new(0).unwrap();
    let a = bf16_tensor(0, vec![2, 3], &[1.0; 6]);
    let b = bf16_tensor(0, vec![3, 4], &[1.0; 12]);
    let mut out = bf16_tensor(0, vec![2, 4], &[0.0; 8]);
    let observed = CudaBuffer::from_tensor(&out).unwrap();
    let mut traversals = 0;

    let phase = PreparedPhase::prepare_and_capture(
        &ctx,
        ExecutionSession::with_capacity(4096, 0).unwrap(),
        || {
            traversals += 1;
            run_gemm(&ctx, &a, &b, &mut out)
        },
    )
    .unwrap();

    assert_eq!(traversals, 2);
    let sentinel: Vec<u8> = (0..8)
        .flat_map(|_| bf16::from_f32(-123.0).to_bits().to_ne_bytes())
        .collect();
    observed.copy_from_host_on(&sentinel, ctx.stream()).unwrap();
    phase.replay().unwrap();
    ctx.synchronize().unwrap();

    assert!(values(&out).iter().all(|&value| value == 3.0));
}

#[test]
fn public_l3_capture_rejects_cached_instance_from_another_stream() {
    let capture_ctx = CudaContext::new(0).unwrap();
    let execution_ctx = CudaContext::new(0).unwrap();
    let a = bf16_tensor(0, vec![2, 3], &[1.0; 6]);
    let b = bf16_tensor(0, vec![3, 4], &[1.0; 12]);
    let mut out = bf16_tensor(0, vec![2, 4], &[0.0; 8]);
    let session = ExecutionSession::with_capacity(4096, 0).unwrap();

    prepare_with_session(&session, || run_gemm(&execution_ctx, &a, &b, &mut out)).unwrap();
    let error = match capture(&capture_ctx, || {
        with_session(&session, || run_gemm(&execution_ctx, &a, &b, &mut out))
    }) {
        Ok(_) => panic!("capture accepted an execution bound to another stream"),
        Err(error) => error,
    };
    assert!(
        error
            .to_string()
            .contains("multi-stream capture is not supported"),
        "unexpected error: {error}"
    );

    // A failed mismatched capture must not poison later capture on the bound
    // stream.
    let graph = capture(&execution_ctx, || {
        with_session(&session, || run_gemm(&execution_ctx, &a, &b, &mut out))
    })
    .unwrap();
    graph.replay().unwrap();
    execution_ctx.synchronize().unwrap();
    assert!(values(&out).iter().all(|&value| value == 3.0));
}

#[test]
fn public_l3_capture_rejects_an_unprepared_cache_miss() {
    let ctx = CudaContext::new(0).unwrap();
    let a = bf16_tensor(0, vec![2, 3], &[1.0; 6]);
    let b = bf16_tensor(0, vec![3, 4], &[1.0; 12]);
    let mut out = bf16_tensor(0, vec![2, 4], &[0.0; 8]);
    let session = ExecutionSession::with_capacity(4096, 0).unwrap();

    let error = match capture(&ctx, || {
        with_session(&session, || run_gemm(&ctx, &a, &b, &mut out))
    }) {
        Ok(_) => panic!("capture unexpectedly prepared a GEMM instance"),
        Err(error) => error,
    };
    assert!(
        error.to_string().contains("cache miss during capture"),
        "unexpected error: {error}"
    );
}

#[test]
fn public_l3_capture_rejects_a_different_operator_order() {
    let ctx = CudaContext::new(0).unwrap();
    let a = bf16_tensor(0, vec![2, 3], &[1.0; 6]);
    let b = bf16_tensor(0, vec![3, 4], &[1.0; 12]);
    let mut first_out = bf16_tensor(0, vec![2, 4], &[0.0; 8]);
    let mut second_out = bf16_tensor(0, vec![2, 4], &[0.0; 8]);
    let session = ExecutionSession::with_capacity(4096, 0).unwrap();

    prepare_with_session(&session, || {
        run_gemm(&ctx, &a, &b, &mut first_out)?;
        run_gemm(&ctx, &a, &b, &mut second_out)
    })
    .unwrap();

    let error = match capture(&ctx, || {
        with_session(&session, || {
            run_gemm(&ctx, &a, &b, &mut second_out)?;
            run_gemm(&ctx, &a, &b, &mut first_out)
        })
    }) {
        Ok(_) => panic!("capture accepted a different operator order"),
        Err(error) => error,
    };
    assert!(
        error.to_string().contains("operator sequence mismatch"),
        "unexpected error: {error}"
    );
}

#[test]
fn qk_pair_matches_single_and_rejects_shared_output() {
    use apxinf_cuda_new::ops::{qk_norm_rope, qk_norm_rope_pair};
    let ctx = CudaContext::new(0).unwrap();
    let q = bf16_tensor(0, vec![2, 64], &[1.0; 128]);
    let k = bf16_tensor(0, vec![2, 64], &[2.0; 128]);
    let w = bf16_tensor(0, vec![64], &[0.5; 64]);
    let positions = ctx
        .allocate_output(Shape::new(vec![2]), DType::I32)
        .unwrap();
    let mut position_bytes = Vec::new();
    for position in [1_i32, 19] {
        position_bytes.extend(position.to_ne_bytes());
    }
    CudaBuffer::from_tensor(&positions)
        .unwrap()
        .copy_from_host_on(&position_bytes, ctx.stream())
        .unwrap();
    let out = || {
        ctx.allocate_output(Shape::new(vec![2, 64]), DType::BF16)
            .unwrap()
    };
    let (mut q_ref, mut k_ref, mut q_out, mut k_out) = (out(), out(), out(), out());
    qk_norm_rope(
        &ctx, &q, &w, &mut q_ref, &positions, 1, 64, 64, 10000.0, 1e-5,
    )
    .unwrap();
    qk_norm_rope(
        &ctx, &k, &w, &mut k_ref, &positions, 1, 64, 64, 10000.0, 1e-5,
    )
    .unwrap();
    qk_norm_rope_pair(
        &ctx, &q, &k, &w, &w, &mut q_out, &mut k_out, &positions, 1, 1, 64, 64, 10000.0, 1e-5,
    )
    .unwrap();
    ctx.synchronize().unwrap();
    assert_eq!(values(&q_out), values(&q_ref));
    assert_eq!(values(&k_out), values(&k_ref));
    let mut alias = q_out.clone();
    assert!(
        qk_norm_rope_pair(
            &ctx, &q, &k, &w, &w, &mut q_out, &mut alias, &positions, 1, 1, 64, 64, 10000.0, 1e-5
        )
        .is_err()
    );
}

#[test]
fn dynamic_fa2_graph_retains_decode_metadata() {
    use apxinf_cuda_new::ops::{
        KvCacheDecodeMeta, decode_attention_dynamic, decode_attention_dynamic_workspace_bytes,
    };
    let ctx = CudaContext::new(0).unwrap();
    let upload = |shape: Vec<usize>, value: f32| {
        let word = bf16::from_f32(value).to_bits().to_ne_bytes();
        let bytes = word.repeat(shape.iter().product());
        let tensor = ctx.allocate_output(Shape::new(shape), DType::BF16).unwrap();
        CudaBuffer::from_tensor(&tensor)
            .unwrap()
            .copy_from_host_on(&bytes, ctx.stream())
            .unwrap();
        tensor
    };
    let query = upload(vec![1, 1, 16, 128], 0.0);
    let key = upload(vec![1, 4, 8, 128], 0.0);
    let value = upload(vec![1, 4, 8, 128], 2.0);
    let output = upload(vec![1, 1, 16, 128], 0.0);
    let workspace = ctx
        .allocate_output(
            Shape::new(vec![decode_attention_dynamic_workspace_bytes().div_ceil(4)]),
            DType::F32,
        )
        .unwrap();
    let meta = KvCacheDecodeMeta::new(0, 4).unwrap();
    meta.update(2, 1).unwrap();
    let graph = PreparedPhase::prepare_and_capture(
        &ctx,
        ExecutionSession::with_capacity(4096, 0).unwrap(),
        || {
            decode_attention_dynamic(
                &ctx, &query, &key, &value, &output, &workspace, &meta, 0.125,
            )
        },
    )
    .unwrap();
    meta.update(4, 3).unwrap();
    drop(meta);
    let churn: Vec<_> = (0..8)
        .map(|_| KvCacheDecodeMeta::new(0, 4).unwrap())
        .collect();
    for other in &churn {
        other.update(1, 0).unwrap();
    }
    CudaBuffer::from_tensor(&output)
        .unwrap()
        .copy_from_host_on(&[0; 4096], ctx.stream())
        .unwrap();
    graph.replay().unwrap();
    ctx.synchronize().unwrap();
    assert!(values(&output).iter().all(|&x| x == 2.0));
}

#[test]
fn fixed_decode_graph_publishes_positions_on_stream() {
    use apxinf_cuda_new::ops::attention::{
        KvCacheAttentionArgs, KvCacheDecodeMeta, KvCacheDecodePositions, decode_attention_dynamic,
        decode_attention_dynamic_workspace_bytes, kv_cache_attention,
    };
    let ctx = CudaContext::new(0).unwrap();
    let query = bf16_tensor(0, vec![1, 1, 16, 128], &vec![0.0; 16 * 128]);
    let key = bf16_tensor(0, vec![1, 4, 8, 128], &vec![0.0; 4 * 8 * 128]);
    let data = [2.0, 4.0, 6.0, 8.0]
        .into_iter()
        .flat_map(|value| std::iter::repeat_n(value, 8 * 128))
        .collect::<Vec<_>>();
    let value = bf16_tensor(0, vec![1, 4, 8, 128], &data);
    let alloc = |shape, dtype| ctx.allocate_output(Shape::new(shape), dtype).unwrap();
    let first = alloc(vec![1, 1, 16, 128], DType::BF16);
    let last = alloc(vec![1, 1, 16, 128], DType::BF16);
    let position = alloc(vec![1], DType::I32);
    let workspace = alloc(
        vec![decode_attention_dynamic_workspace_bytes().div_ceil(4)],
        DType::F32,
    );
    let meta = KvCacheDecodeMeta::new_device(&ctx, 4).unwrap();
    let table = KvCacheDecodePositions::new(&ctx, 4, 0, 4).unwrap();
    assert!(meta.update(2, 1).is_err());
    assert!(meta.publish_fixed(&ctx, &table, 4, &position).is_err());
    let capture = |fa2| {
        PreparedPhase::prepare_and_capture(
            &ctx,
            ExecutionSession::with_capacity(1024 * 1024, 0).unwrap(),
            || {
                for (index, out) in [(0, &first), (3, &last)] {
                    meta.publish_fixed(&ctx, &table, index, &position)?;
                    if fa2 {
                        decode_attention_dynamic(
                            &ctx, &query, &key, &value, out, &workspace, &meta, 0.125,
                        )?;
                    } else {
                        let mut out = out.clone();
                        kv_cache_attention(
                            &ctx,
                            KvCacheAttentionArgs::new(&query, &key, &value, &mut out)
                                .with_decode_meta(&meta),
                        )?;
                    }
                }
                Ok(())
            },
        )
        .unwrap()
    };
    let graphs = [capture(true), capture(false)];
    drop(table);
    drop(meta);
    for graph in graphs.iter().cycle().take(4) {
        for output in [&first, &last, &position] {
            CudaBuffer::from_tensor(output)
                .unwrap()
                .zero_async(ctx.stream())
                .unwrap();
        }
        graph.replay().unwrap();
        ctx.synchronize().unwrap();
        assert!(values(&first).iter().all(|&x| x == 2.0));
        assert!(values(&last).iter().all(|&x| x == 5.0));
        assert_eq!(
            apxinf_cuda_new::transfers::to_cpu(&position)
                .unwrap()
                .as_i32()
                .unwrap(),
            &[3]
        );
    }
}

#[test]
fn code2wav_scalar_covers_rows_past_grid_y_limit() {
    let ctx = CudaContext::new(0).unwrap();
    let rows = 65_535 * 8 + 1;
    let input = bf16_tensor(0, vec![rows, 1], &vec![2.0; rows]);
    let gain = bf16_tensor(0, vec![1], &[3.0]);
    let output = ctx
        .allocate_output(Shape::new(vec![rows, 1]), DType::BF16)
        .unwrap();
    ctx.synchronize().unwrap();
    apxinf_cuda_new::ops::channel_scale(&ctx, &input, &gain, &output).unwrap();
    ctx.synchronize().unwrap();
    assert!(values(&output).iter().all(|&value| value == 6.0));
}

#[cfg(feature = "ultrafast")]
#[test]
fn ultrafast_prepare_and_rebind_on_one_stream() -> apxinf_core::Result<()> {
    use apxinf_cuda_new::ultrafast::{Args, Library, Op};

    let ctx = CudaContext::new(0).unwrap();
    let lib = Library::new(&ctx)?;
    let spec = Op::StateBias.spec(0)?;
    let alloc = |index: usize| {
        let arg = &spec.args[index];
        arg.bind(CudaBuffer::alloc_zeros(arg.bytes()?, 0).unwrap())
    };
    let x = alloc(0)?;
    let b = alloc(1)?;
    let first = alloc(2)?;
    let second = alloc(2)?;
    let ones = bf16::ONE.to_le_bytes().repeat(1536);
    x.storage().copy_from_host_on(&ones, ctx.stream()).unwrap();
    let run = || {
        lib.execute(Args {
            spec,
            arrays: &[&x, &b, &second],
        })
    };
    assert!(capture(&ctx, run).is_err());
    lib.launch(Op::StateBias, 0, &[&x, &b, &first])?;
    let graph = capture(&ctx, run)?;
    b.storage().copy_from_host_on(&ones, ctx.stream()).unwrap();
    drop(lib);
    drop(x);
    drop(b);
    graph.replay()?;
    let mut result = vec![0; ones.len()];
    first
        .storage()
        .copy_to_host_on(&mut result, ctx.stream())
        .unwrap();
    assert_eq!(result, ones);
    second
        .storage()
        .copy_to_host_on(&mut result, ctx.stream())
        .unwrap();
    assert_eq!(result, bf16::from_f32(2.0).to_le_bytes().repeat(1536));
    Ok(())
}
