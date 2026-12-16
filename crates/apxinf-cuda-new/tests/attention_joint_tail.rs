//! Joint GQA must mask key tails and preserve mutable values across Graph replay.
use apxinf_core::{DType, Shape, Tensor};
use apxinf_cuda_new::{
    ops::{attention, AttentionArgs, ExecutionSession},
    CudaBuffer, CudaContext, PreparedPhase,
};
use half::bf16;

fn tensor(shape: Vec<usize>, values: &[f32]) -> Tensor {
    let bytes: Vec<_> = values
        .iter()
        .flat_map(|v| bf16::from_f32(*v).to_bits().to_ne_bytes())
        .collect();
    apxinf_cuda_new::transfers::to_cuda(
        &Tensor::from_raw(Shape::new(shape), DType::BF16, apxinf_core::Device::Cpu, bytes).unwrap(),
        0,
    )
    .unwrap()
}

fn read(t: &Tensor) -> Vec<f32> {
    let mut bytes = vec![0; t.size_in_bytes()];
    CudaBuffer::from_tensor(t)
        .unwrap()
        .copy_to_host(&mut bytes)
        .unwrap();
    bytes
        .chunks_exact(2)
        .map(|v| bf16::from_bits(u16::from_ne_bytes(v.try_into().unwrap())).to_f32())
        .collect()
}

#[test]
fn joint_gqa_tail_mask_matches_host_softmax_and_captured_rebinding() {
    check_joint_gqa_tail(1971, 2097);
}

fn check_joint_gqa_tail(nq: usize, nk: usize) {
    let ctx = CudaContext::new(0).unwrap();
    let (heads, kv_heads, d) = (16, 8, 128);
    let tail_start = nk / 128 * 128;
    // Four nonzero score coordinates make the host oracle cheap while keeping
    // every query/head distinct. Tail keys deliberately carry larger values,
    // so losing the final key or changing the softmax denominator is visible.
    let q: Vec<_> = (0..nq * heads * d)
        .map(|i| {
            let c = i % d;
            if c < 4 {
                ((i / d * 17 + c * 7) % 13) as f32 / 16. - 0.375
            } else {
                0.
            }
        })
        .collect();
    let k: Vec<_> = (0..nk * kv_heads * d)
        .map(|i| {
            let c = i % d;
            if c < 4 {
                ((i / d * 13 + c * 5) % 17) as f32 / 16. - 0.5
            } else {
                0.
            }
        })
        .collect();
    let values = |rebound: bool| -> Vec<f32> {
        (0..nk * kv_heads * d)
            .map(|i| {
                let token = i / (kv_heads * d);
                let head = i / d % kv_heads;
                let c = i % d;
                if token >= tail_start {
                    4. + head as f32 / 8. + c as f32 / 128. + if rebound { 4. } else { 0. }
                } else {
                    ((token * 3 + head * 17 + c * 7) % 31) as f32 / 16. - 0.9375
                }
            })
            .map(|x| bf16::from_f32(x).to_f32())
            .collect()
    };
    let qt = tensor(vec![1, nq, heads, d], &q);
    let kt = tensor(vec![1, nk, kv_heads, d], &k);
    let vt = tensor(vec![1, nk, kv_heads, d], &values(false));
    let mut out = tensor(vec![1, nq, heads, d], &vec![0.; q.len()]);
    let scale = 1. / (d as f32).sqrt();
    let phase = PreparedPhase::prepare_and_capture(
        &ctx,
        ExecutionSession::with_capacity(256 * 1024 * 1024, 0).unwrap(),
        || {
            let mut args = AttentionArgs::new(&qt, &kt, &vt, &mut out);
            args.policy.online_tune = true;
            args.policy.allow_fallback = false;
            args.policy.cache_dir = Some(String::new());
            attention(&ctx, args)
        },
    )
    .unwrap();
    let check = |actual: &[f32], v: &[f32]| {
        // Sample the query-tile boundaries and last row, but every head and
        // value coordinate. The reference consumes every valid key.
        for row in [0, 63, 64, 127, 128, nq - 2, nq - 1] {
            for head in 0..heads {
                let kv = head / (heads / kv_heads);
                let mut scores: Vec<f64> = (0..nk)
                    .map(|token| {
                        (0..4)
                            .map(|c| {
                                q[(row * heads + head) * d + c] as f64
                                    * k[(token * kv_heads + kv) * d + c] as f64
                            })
                            .sum::<f64>()
                            * scale as f64
                    })
                    .collect();
                let max = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                scores.iter_mut().for_each(|x| *x = (*x - max).exp());
                let sum: f64 = scores.iter().sum();
                for c in 0..d {
                    let expected = scores
                        .iter()
                        .enumerate()
                        .map(|(token, score)| score * v[(token * kv_heads + kv) * d + c] as f64)
                        .sum::<f64>()
                        / sum;
                    let got = actual[(row * heads + head) * d + c] as f64;
                    assert!(
                        (got - expected).abs() <= 0.003,
                        "row={row},head={head},c={c},got={got},expected={expected}"
                    );
                }
            }
        }
    };
    phase.replay().unwrap();
    ctx.synchronize().unwrap();
    let initial = read(&out);
    check(&initial, &values(false));
    let changed = values(true);
    let bytes: Vec<_> = changed
        .iter()
        .flat_map(|v| bf16::from_f32(*v).to_bits().to_ne_bytes())
        .collect();
    CudaBuffer::from_tensor(&vt)
        .unwrap()
        .copy_from_host_on(&bytes, ctx.stream())
        .unwrap();
    drop(qt);
    drop(kt);
    drop(vt);
    phase.replay().unwrap();
    ctx.synchronize().unwrap();
    let rebound = read(&out);
    check(&rebound, &changed);
    assert!(
        rebound
            .iter()
            .zip(initial)
            .any(|(x, y)| (x - y).abs() > 0.03),
        "the valid tail must affect the result after rebinding"
    );
}
