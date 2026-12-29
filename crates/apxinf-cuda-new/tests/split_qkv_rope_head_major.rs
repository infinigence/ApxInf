//! Packed QKV split + RoPE + head-major K/V cache append against a host
//! reference, with MiniCPM5 geometry and long-context positions.

use apxinf_core::{DType, Shape, Tensor};
use apxinf_cuda_new::{ops, CudaBuffer, CudaContext};

const SENTINEL: f32 = -7.0;

fn upload_bf16(ctx: &CudaContext, values: &[f32], dims: Vec<usize>) -> Tensor {
    let bytes: Vec<u8> = values
        .iter()
        .flat_map(|value| half::bf16::from_f32(*value).to_bits().to_le_bytes())
        .collect();
    let buffer = CudaBuffer::alloc(bytes.len(), ctx.device_id()).unwrap();
    buffer.copy_from_host_on(&bytes, ctx.stream()).unwrap();
    buffer.as_tensor(Shape::new(dims), DType::BF16).unwrap()
}

fn read_bf16(tensor: &Tensor) -> Vec<f32> {
    let buffer = CudaBuffer::from_tensor(tensor).unwrap();
    let mut bytes = vec![0u8; buffer.len()];
    buffer.copy_to_host(&mut bytes).unwrap();
    bytes
        .chunks_exact(2)
        .map(|v| half::bf16::from_bits(u16::from_le_bytes([v[0], v[1]])).to_f32())
        .collect()
}

fn check(q_heads: usize, kv_heads: usize, head_dim: usize, position_offset: usize) {
    let ctx = CudaContext::new(0).unwrap();
    let tokens = 37usize;
    let max_seq = 64usize;
    let cache_offset = 5usize;
    let theta = 5.0e6f32;
    let fused = (q_heads + 2 * kv_heads) * head_dim;
    let values: Vec<f32> = (0..tokens * fused)
        .map(|index| half::bf16::from_f32(((index * 37 % 101) as f32 - 50.0) / 25.0).to_f32())
        .collect();
    let qkv = upload_bf16(&ctx, &values, vec![tokens, fused]);
    let mut q = upload_bf16(
        &ctx,
        &vec![SENTINEL; tokens * q_heads * head_dim],
        vec![tokens, q_heads, head_dim],
    );
    let cache_dims = vec![1, kv_heads, max_seq, head_dim];
    let cache_init = vec![SENTINEL; kv_heads * max_seq * head_dim];
    let mut key_cache = upload_bf16(&ctx, &cache_init, cache_dims.clone());
    let mut value_cache = upload_bf16(&ctx, &cache_init, cache_dims);

    ops::rope::split_qkv_rope_append(
        &ctx,
        ops::rope::SplitQkvRopeAppendArgs {
            qkv: &qkv,
            q: &mut q,
            key_cache: &mut key_cache,
            value_cache: &mut value_cache,
            q_heads,
            kv_heads,
            head_dim,
            max_seq_len: max_seq,
            theta,
            position_offset,
            cache_offset,
        },
    )
    .unwrap();
    ctx.synchronize().unwrap();
    let q_out = read_bf16(&q);
    let k_out = read_bf16(&key_cache);
    let v_out = read_bf16(&value_cache);

    let half = head_dim / 2;
    let rotate = |row: &[f32], position: usize, index: usize| -> (f64, f64) {
        let frequency = (theta as f64).powf(-2.0 * index as f64 / head_dim as f64);
        let angle = position as f64 * frequency;
        let (low, high) = (row[index] as f64, row[half + index] as f64);
        (
            low * angle.cos() - high * angle.sin(),
            high * angle.cos() + low * angle.sin(),
        )
    };
    let mut worst = 0.0f64;
    for token in 0..tokens {
        let row = &values[token * fused..(token + 1) * fused];
        let position = position_offset + token;
        for head in 0..q_heads + kv_heads {
            let source = &row[head * head_dim..(head + 1) * head_dim];
            for index in 0..half {
                let (low, high) = rotate(source, position, index);
                let base = if head < q_heads {
                    (token * q_heads + head) * head_dim
                } else {
                    ((head - q_heads) * max_seq + cache_offset + token) * head_dim
                };
                let produced = if head < q_heads { &q_out } else { &k_out };
                for (got, want) in [
                    (produced[base + index] as f64, low),
                    (produced[base + half + index] as f64, high),
                ] {
                    worst = worst.max((got - want).abs());
                }
            }
        }
        for head in 0..kv_heads {
            let source = (q_heads + kv_heads + head) * head_dim;
            let base = (head * max_seq + cache_offset + token) * head_dim;
            assert_eq!(
                &v_out[base..base + head_dim],
                &row[source..source + head_dim],
                "V copy mismatch token={token} head={head}"
            );
        }
    }
    for head in 0..kv_heads {
        for slot in (0..cache_offset).chain(cache_offset + tokens..max_seq) {
            let base = (head * max_seq + slot) * head_dim;
            for cache in [&k_out, &v_out] {
                assert!(
                    cache[base..base + head_dim].iter().all(|&x| x == SENTINEL),
                    "cache slot {slot} outside the append range was written"
                );
            }
        }
    }
    println!("q={q_heads} kv={kv_heads} d={head_dim} pos0={position_offset} worst={worst:.4}");
    assert!(worst < 0.04, "rotation drifted by {worst}");
}

#[test]
fn minicpm5_geometry_matches_host_reference() {
    check(16, 2, 128, 0);
}

#[test]
fn long_context_positions_match_host_reference() {
    check(16, 2, 128, 65_000);
}

#[test]
fn head_dim_64_and_wider_groups_match_host_reference() {
    check(8, 4, 64, 300);
}

#[test]
fn append_rejects_cache_span_past_capacity() {
    let ctx = CudaContext::new(0).unwrap();
    let tokens = 8usize;
    let max_seq = 16usize;
    let fused = (16 + 2 * 2) * 128;
    let qkv = upload_bf16(&ctx, &vec![0.0; tokens * fused], vec![tokens, fused]);
    let mut q = upload_bf16(
        &ctx,
        &vec![SENTINEL; tokens * 16 * 128],
        vec![tokens, 16, 128],
    );
    let cache_dims = vec![1, 2, max_seq, 128];
    let mut key_cache = upload_bf16(&ctx, &vec![SENTINEL; 2 * max_seq * 128], cache_dims.clone());
    let mut value_cache = upload_bf16(&ctx, &vec![SENTINEL; 2 * max_seq * 128], cache_dims);
    let error = ops::rope::split_qkv_rope_append(
        &ctx,
        ops::rope::SplitQkvRopeAppendArgs {
            qkv: &qkv,
            q: &mut q,
            key_cache: &mut key_cache,
            value_cache: &mut value_cache,
            q_heads: 16,
            kv_heads: 2,
            head_dim: 128,
            max_seq_len: max_seq,
            theta: 5.0e6,
            position_offset: 0,
            cache_offset: 12,
        },
    )
    .unwrap_err();
    assert!(
        error.to_string().contains("append would overflow cache"),
        "{error}"
    );
}
