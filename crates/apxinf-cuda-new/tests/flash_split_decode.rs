use apxinf_cuda_new::{capture, runtime::attention, CudaBuffer, CudaContext, HostMappedBuffer};
use half::bf16;

const HEADS: usize = 16;
const MAX_SEQ: usize = 2304;

fn upload(ctx: &CudaContext, values: &[f32]) -> CudaBuffer {
    let bytes: Vec<u8> = values
        .iter()
        .flat_map(|value| bf16::from_f32(*value).to_bits().to_le_bytes())
        .collect();
    let buffer = CudaBuffer::alloc(bytes.len(), ctx.device_id()).unwrap();
    buffer.copy_from_host_on(&bytes, ctx.stream()).unwrap();
    buffer
}

fn download(buffer: &CudaBuffer, elements: usize) -> Vec<f32> {
    let mut bytes = vec![0_u8; elements * 2];
    buffer.view(0, elements * 2).unwrap().copy_to_host(&mut bytes).unwrap();
    bytes
        .chunks_exact(2)
        .map(|value| bf16::from_bits(u16::from_le_bytes([value[0], value[1]])).to_f32())
        .collect()
}

fn reference(
    query: &[f32],
    keys: &[f32],
    values: &[f32],
    kv_heads: usize,
    head_dim: usize,
    valid: usize,
) -> Vec<f64> {
    let group = HEADS / kv_heads;
    let scale = 1.0 / (head_dim as f64).sqrt();
    let mut out = vec![0.0; HEADS * head_dim];
    for head in 0..HEADS {
        let base = (head / group) * MAX_SEQ * head_dim;
        let mut scores: Vec<f64> = (0..valid)
            .map(|t| {
                (0..head_dim)
                    .map(|d| query[head * head_dim + d] as f64 * keys[base + t * head_dim + d] as f64)
                    .sum::<f64>()
                    * scale
            })
            .collect();
        let maximum = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        for score in &mut scores {
            *score = (*score - maximum).exp();
        }
        let sum: f64 = scores.iter().sum();
        for d in 0..head_dim {
            out[head * head_dim + d] = scores
                .iter()
                .enumerate()
                .map(|(t, p)| p * values[base + t * head_dim + d] as f64)
                .sum::<f64>()
                / sum;
        }
    }
    out
}

fn rel_l2(actual: &[f32], expected: &[f64]) -> (f64, f64) {
    let mut error = 0.0;
    let mut norm = 0.0;
    let mut max_error: f64 = 0.0;
    for (a, e) in actual.iter().zip(expected) {
        assert!(a.is_finite());
        let diff = *a as f64 - e;
        error += diff * diff;
        norm += e * e;
        max_error = max_error.max(diff.abs());
    }
    ((error / norm).sqrt(), max_error)
}

#[test]
fn split_kv_flash_decode_matches_fp64_reference_and_replays_across_positions() {
    let ctx = CudaContext::new(0).unwrap();
    let mut state = 91_u32;
    let mut data = |size: usize| -> Vec<f32> {
        (0..size)
            .map(|_| {
                state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                bf16::from_f32(((state >> 16) as i32 - 32768) as f32 / 16384.0).to_f32()
            })
            .collect()
    };
    for (kv_heads, head_dim) in [(2_usize, 64_usize), (2, 128), (4, 128)] {
        let query_host = data(HEADS * head_dim);
        let key_host = data(kv_heads * MAX_SEQ * head_dim);
        let value_host = data(kv_heads * MAX_SEQ * head_dim);
        let query = upload(&ctx, &query_host);
        let keys = upload(&ctx, &key_host);
        let values = upload(&ctx, &value_host);
        let split_out = upload(&ctx, &vec![f32::NAN; HEADS * head_dim]);
        let legacy_out = upload(&ctx, &vec![f32::NAN; HEADS * head_dim]);
        let workspace = CudaBuffer::alloc_zeros(
            attention::flash_split_workspace_bytes(kv_heads, head_dim),
            0,
        )
        .unwrap();
        let position = HostMappedBuffer::alloc(4, 0).unwrap();
        let scale = 1.0 / (head_dim as f32).sqrt();
        let auto_splits =
            attention::flash_split_num_splits(MAX_SEQ, kv_heads, ctx.caps().multiprocessor_count);
        for num_splits in [1, auto_splits, attention::FLASH_SPLITKV_MAX_SPLITS] {
            let run_split = || {
                attention::flash_split_into(
                    &ctx,
                    &query,
                    &keys,
                    &values,
                    &split_out,
                    &workspace,
                    HEADS,
                    kv_heads,
                    head_dim,
                    MAX_SEQ,
                    MAX_SEQ,
                    num_splits,
                    scale,
                    position.address(),
                )
            };
            let case = format!("kv_heads={kv_heads} head_dim={head_dim} splits={num_splits}");

            for valid in [1_usize, 15, 16, 17, 128, 300, 1025, 2048, MAX_SEQ] {
                position.write_u32(valid as u32 - 1).unwrap();
                run_split().unwrap();
                attention::flash_into(
                    &ctx,
                    &query,
                    &keys,
                    &values,
                    &legacy_out,
                    HEADS,
                    kv_heads,
                    head_dim,
                    MAX_SEQ,
                    MAX_SEQ,
                    scale,
                    position.address(),
                )
                .unwrap();
                ctx.synchronize().unwrap();
                let expected =
                    reference(&query_host, &key_host, &value_host, kv_heads, head_dim, valid);
                let split = download(&split_out, HEADS * head_dim);
                let legacy = download(&legacy_out, HEADS * head_dim);
                let (split_l2, split_max) = rel_l2(&split, &expected);
                let (legacy_l2, _) = rel_l2(&legacy, &expected);
                assert!(
                    split_l2 < 0.006 && split_max < 0.02,
                    "{case} valid={valid} split rel_l2={split_l2} max={split_max}"
                );
                assert!(
                    split_l2 <= legacy_l2 * 1.5 + 1e-4,
                    "{case} valid={valid} split {split_l2} legacy {legacy_l2}"
                );
                println!("PASS {case} valid={valid} split={split_l2:.2e} legacy={legacy_l2:.2e}");
            }

            let graph = capture(&ctx, run_split).unwrap();
            for valid in [2048_usize, 7, 513] {
                position.write_u32(valid as u32 - 1).unwrap();
                graph.replay().unwrap();
                ctx.synchronize().unwrap();
                let expected =
                    reference(&query_host, &key_host, &value_host, kv_heads, head_dim, valid);
                let (graph_l2, _) = rel_l2(&download(&split_out, HEADS * head_dim), &expected);
                assert!(graph_l2 < 0.006, "graph {case} valid={valid} rel_l2={graph_l2}");
            }
        }
    }
}
