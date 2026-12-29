//! Direct head-major causal prefill against the token-major reference.
//!
//! Chunked prefill (and every non-SM110 device) runs head-major FA2 and must
//! match token-major FA2 bit for bit. A cold d128 prefill on SM110 runs the
//! CUTLASS SM100 FMHA instead, whose accumulation order differs, so it is held
//! to a cosine / max-error gate against the same FA2 reference.

use apxinf_core::{Backend, DType, KvCache, Shape, Tensor};
use apxinf_cuda_new::{ops, CudaBuffer, CudaContext, CudaKvCache, CudaNewBackend};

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

fn check_case(seq: usize, cache_offset: usize, max_seq: usize) {
    if !apxinf_cuda_new::FA2_DECODE {
        return;
    }
    let backend = CudaNewBackend::new(0).unwrap();
    let ctx = backend.context();
    let q_heads = 16usize;
    let kv_heads = 2usize;
    let head_dim = 128usize;
    let kv_len = cache_offset + seq;

    let q_vals: Vec<f32> = (0..seq * q_heads * head_dim)
        .map(|i| half::bf16::from_f32((((i * 17) % 89) as f32 - 44.0) / 40.0).to_f32())
        .collect();
    let k_vals: Vec<f32> = (0..kv_len * kv_heads * head_dim)
        .map(|i| half::bf16::from_f32((((i * 23) % 97) as f32 - 48.0) / 40.0).to_f32())
        .collect();
    let v_vals: Vec<f32> = (0..kv_len * kv_heads * head_dim)
        .map(|i| half::bf16::from_f32((((i * 31) % 83) as f32 - 41.0) / 40.0).to_f32())
        .collect();

    let q = upload_bf16(ctx, &q_vals, vec![seq, q_heads, head_dim]);
    let k_tok = upload_bf16(ctx, &k_vals, vec![kv_len, kv_heads, head_dim]);
    let v_tok = upload_bf16(ctx, &v_vals, vec![kv_len, kv_heads, head_dim]);

    let mut kv_box = backend.create_kv_cache(1, kv_heads, head_dim, max_seq);
    if cache_offset > 0 {
        let prefix_elems = cache_offset * kv_heads * head_dim;
        let k_pre = upload_bf16(ctx, &k_vals[..prefix_elems], vec![cache_offset, kv_heads, head_dim]);
        let v_pre = upload_bf16(ctx, &v_vals[..prefix_elems], vec![cache_offset, kv_heads, head_dim]);
        kv_box
            .as_any()
            .downcast_ref::<CudaKvCache>()
            .unwrap()
            .append(ctx, 0, &k_pre, &v_pre, cache_offset)
            .unwrap();
        kv_box.advance(cache_offset);
    }
    let suffix_start = cache_offset * kv_heads * head_dim;
    let k_suf = upload_bf16(ctx, &k_vals[suffix_start..], vec![seq, kv_heads, head_dim]);
    let v_suf = upload_bf16(ctx, &v_vals[suffix_start..], vec![seq, kv_heads, head_dim]);
    kv_box
        .as_any()
        .downcast_ref::<CudaKvCache>()
        .unwrap()
        .append(ctx, 0, &k_suf, &v_suf, seq)
        .unwrap();

    let mut out_ref = upload_bf16(
        ctx,
        &vec![0.0f32; seq * q_heads * head_dim],
        vec![seq, q_heads, head_dim],
    );
    let mut out_hm = upload_bf16(
        ctx,
        &vec![0.0f32; seq * q_heads * head_dim],
        vec![seq, q_heads, head_dim],
    );

    apxinf_cuda_new::runtime::attention::causal_prefill_into(
        ctx,
        &q,
        &k_tok,
        &v_tok,
        &mut out_ref,
    )
    .unwrap();

    let session = apxinf_cuda_new::ExecutionSession::with_capacity(4 * 1024 * 1024, 0).unwrap();
    let dummy = CudaBuffer::alloc(32, 0).unwrap();
    ops::prepare_with_session(&session, || {
        apxinf_cuda_new::runtime::attention::sdpa_prefill_into(
            ctx,
            &q,
            kv_box.as_ref(),
            0,
            q_heads,
            kv_heads,
            head_dim,
            kv_len,
            max_seq,
            cache_offset as u32,
            None,
            &dummy,
            &dummy,
            &mut out_hm,
        )
    })
    .unwrap();
    ctx.synchronize().unwrap();

    let ref_v = read_bf16(&out_ref);
    let hm_v = read_bf16(&out_hm);
    let mut worst = 0.0f32;
    for (a, b) in ref_v.iter().zip(hm_v.iter()) {
        worst = worst.max((a - b).abs());
    }
    let (mut dot, mut ref_sq, mut hm_sq) = (0.0f64, 0.0f64, 0.0f64);
    for (a, b) in ref_v.iter().zip(hm_v.iter()) {
        dot += f64::from(*a) * f64::from(*b);
        ref_sq += f64::from(*a) * f64::from(*a);
        hm_sq += f64::from(*b) * f64::from(*b);
    }
    let cosine = dot / (ref_sq.sqrt() * hm_sq.sqrt()).max(f64::MIN_POSITIVE);
    let sm110_fmha = ctx.caps().sm == 110
        && cache_offset == 0
        && std::env::var("APXINF_PREFILL_FMHA_SM110").as_deref() != Ok("0");
    println!(
        "seq={seq} cache_offset={cache_offset} max_seq={max_seq} worst={worst} \
         cosine={cosine:.7} sm110_fmha={sm110_fmha}"
    );
    if sm110_fmha {
        assert!(hm_v.iter().all(|v| v.is_finite()), "SM110 FMHA produced non-finite output");
        assert!(cosine >= 0.9999, "SM110 FMHA cosine {cosine} vs FA2 (worst={worst})");
        assert!(worst <= 3.0e-2, "SM110 FMHA max abs error {worst} vs FA2");
    } else {
        assert_eq!(ref_v, hm_v, "head-major FA2 drifted from token-major FA2 (worst={worst})");
    }
}

#[test]
fn cold_prefill_matches_token_major_fa2() {
    check_case(128, 0, 256);
    check_case(193, 0, 512);
    // Capacity well above seq: exercises the head stride (capacity * head_dim)
    // independently of the token count.
    check_case(2048, 0, 4096);
    check_case(1000, 0, 8192);
}

#[test]
fn chunked_prefill_matches_token_major_fa2() {
    check_case(97, 37, 256);
    check_case(129, 256, 512);
}
