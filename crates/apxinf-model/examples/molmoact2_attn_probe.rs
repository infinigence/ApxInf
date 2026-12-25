//! Attribute MolmoAct2's text-prefill cost to its attention kernel.
//!
//! The prefill needs MolmoAct2's query-type mask (causal **or** image-to-image),
//! which only the scalar native kernel implements: CK's instances have
//! `mask_top_left`, `mask_bottom_right` and no-mask, and none of them is this
//! rule. This probe times, at the exact prefill geometry, the scalar masked
//! kernel against the CK kernels on the same shapes, so "attention is 80% of
//! prefill" is a measurement rather than an inference from the kernel list.
//!
//! ```text
//! cargo run -p apxinf-model --features hip --release --example molmoact2_attn_probe
//! ```

use std::sync::Arc;
use std::time::Instant;

use apxinf_core::{DType, Tensor};
use half::bf16;
use apxinf_hip::native::{
    self, AttentionGeometry, AttentionKernel, HipArena, HipDeviceBytes,
};
use apxinf_hip::HipContext;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let ctx = Arc::new(HipContext::new(0)?);
    let (tokens, heads, kv_heads, head_dim, layers) = (492usize, 32usize, 8usize, 128usize, 36usize);
    let arch = ctx.caps().base_arch().to_string();
    println!("MolmoAct2 text prefill attention   {tokens} tokens, {heads}/{kv_heads} heads, d={head_dim}, {layers} layers");

    let arena = HipArena::new(&ctx, 1 << 30)?;
    let q = arena.tensor(vec![tokens, heads * head_dim], DType::BF16)?;
    let k = arena.tensor(vec![tokens, kv_heads * head_dim], DType::BF16)?;
    let v = arena.tensor(vec![tokens, kv_heads * head_dim], DType::BF16)?;
    let out = arena.tensor(vec![tokens, heads * head_dim], DType::BF16)?;

    // The prompt's real layout: image spans at [4,202) and [205,403).
    let image: Vec<u8> = (0..tokens)
        .map(|i| u8::from((4..202).contains(&i) || (205..403).contains(&i)))
        .collect();
    let bitmap = HipDeviceBytes::new(&ctx, tokens)?;
    bitmap.upload(&image)?;

    let causal = AttentionGeometry {
        batch: 1,
        q_tokens: tokens,
        q_heads: heads,
        kv_heads,
        head_dim,
        kv_tokens: tokens,
        causal_query_start: Some(0),
    };
    let unmasked = AttentionGeometry { causal_query_start: None, ..causal };

    let timed = |label: &str, mut run: Box<dyn FnMut() -> Result<(), apxinf_core::Error>>| {
        // Warm first: CK picks an instance on first touch.
        let _ = run();
        let _ = ctx.synchronize();
        let mut best = f64::INFINITY;
        for _ in 0..3 {
            let start = Instant::now();
            match run() {
                Ok(()) => {}
                Err(error) => {
                    println!("  {label:<34} failed: {error}");
                    return;
                }
            }
            let _ = ctx.synchronize();
            best = best.min(start.elapsed().as_secs_f64() * 1e3);
        }
        println!(
            "  {label:<34} {best:8.2} ms / layer   {:8.2} ms / 36 layers",
            best * layers as f64
        );
    };

    let scratch_elems = native::attention_scratch_elements(
        &unmasked,
        native::attention_kernel(&arch, &unmasked),
    );
    let scratch = (scratch_elems > 0).then(|| arena.tensor(vec![scratch_elems], DType::F32).unwrap());

    {
        let (ctx, q, k, v, out) = (ctx.clone(), q.clone(), k.clone(), v.clone(), out.clone());
        let bg = HipDeviceBytes::new(&ctx, tokens)?;
        bg.upload(&image)?;
        timed(
            "native masked, one row per block",
            Box::new(move || native::attention_masked(&ctx, &q, &k, &v, &causal, Some(&bg), None, &out)),
        );
    }
    {
        let (ctx, q, k, v, out) = (ctx.clone(), q.clone(), k.clone(), v.clone(), out.clone());
        let kernel = native::attention_kernel(&arch, &causal);
        println!("  (CK causal instance: {kernel:?})");
        timed(
            "CK causal (wrong mask, upper bound)",
            Box::new(move || native::attention(&ctx, &q, &k, &v, &causal, kernel, None, &out)),
        );
    }
    {
        let (ctx, q, k, v, out) = (ctx.clone(), q.clone(), k.clone(), v.clone(), out.clone());
        let kernel = native::attention_kernel(&arch, &unmasked);
        timed(
            "CK unmasked (wrong mask, upper bound)",
            Box::new(move || native::attention(&ctx, &q, &k, &v, &unmasked, kernel, scratch.as_ref(), &out)),
        );
    }

    timed(
        "wmma masked (XGH4-style)", Box::new(|| {
            let out_w = arena.tensor(vec![1, tokens, heads, head_dim], DType::BF16).unwrap();
            native::attention_masked_wmma(&ctx, &q, &k, &v, &causal, &bitmap, kv_heads * head_dim, &out_w)
        }),
    );

    // Strided v: the model's fused-qkv layout — v as a column section of a
    // [492, 6144] packed tensor, read through a pointer-offset view. The
    // A/B that decides whether the split-kill pays for itself in the wmma
    // kernel.
    {
        use apxinf_core::storage::{GpuStorageHandle, Storage};
        let row = heads * head_dim + 2 * kv_heads * head_dim;
        let kv_width = kv_heads * head_dim;
        let v_host = ctx.to_cpu(&v)?;
        let v_f32 = v_host.to_f32_vec()?;
        let mut host = vec![bf16::from_f32(0.0); tokens * row];
        for (t, chunk) in v_f32.chunks(kv_width).enumerate() {
            for (c, &val) in chunk.iter().enumerate() {
                host[t * row + heads * head_dim + kv_width + c] = bf16::from_f32(val);
            }
        }
        let packed = ctx.to_device(&Tensor::from_bf16(vec![tokens, row], &host)?)?;
        let device = packed.device();
        let Storage::Gpu { handle, .. } = packed.storage() else { unreachable!() };
        // SAFETY: the v section [q_width + kv_width, +kv_width) of every row
        // lies inside the parent allocation, which the cloned handle keeps
        // alive.
        let v_view = unsafe {
            let view = GpuStorageHandle::from_raw_parts(
                handle.ptr() + (heads * head_dim + kv_width) * 2,
                tokens * kv_width * 2,
                handle.owner().cloned(),
            );
            Tensor::from_raw_parts_unchecked(
                apxinf_core::Shape::new(vec![tokens, kv_width]),
                DType::BF16,
                device,
                Storage::Gpu { device, handle: view },
            )
        };
        let q_c = q.clone();
        let k_c = k.clone();
        let ctx_c = ctx.clone();
        let bg = HipDeviceBytes::new(&ctx, tokens)?;
        bg.upload(&image)?;
        let causal_c = causal;
        let arena_ref = &arena;
        timed(
            "wmma masked, strided v (qkv section)",
            Box::new(move || {
                let out_w = arena_ref.tensor(vec![1, tokens, heads, head_dim], DType::BF16).unwrap();
                native::attention_masked_wmma(&ctx_c, &q_c, &k_c, &v_view, &causal_c, &bg, row, &out_w)
            }),
        );
    }
    timed(
        "native masked tiled (what ships)",
        Box::new(|| {
            native::attention_masked_tiled(&ctx, &q, &k, &v, &causal, Some(&bitmap), None, &out)
        }),
    );

    // The composite: CK causal (A) + past-only image tail (B) + merge,
    // verified against the masked oracle in the native test suite.
    // The composite: CK causal (A) + past-only image tail (B) + merge,
    // verified against the masked oracle in the native test suite. Timed with
    // the shared sync closure over a cloned context.
    {
        let sync_ctx = ctx.clone();
        let mut timed = |label: &str, mut run: Box<dyn FnMut() -> Result<(), apxinf_core::Error>>| {
            let _ = run(); let _ = sync_ctx.synchronize();
            let mut best = f64::INFINITY;
            for _ in 0..3 {
                let start = Instant::now();
                match run() { Ok(()) => {} Err(e) => { println!("  {label} failed: {e}"); return; } }
                let _ = sync_ctx.synchronize();
                best = best.min(start.elapsed().as_secs_f64() * 1e3);
            }
            println!("  {label:<34} {best:8.2} ms / layer   {:8.2} ms / 36 layers", best * 36.0);
        };
        let (qc, kc, vc, bitmapc, gc) = (q.clone(), k.clone(), v.clone(), bitmap, causal);
        let out = arena.tensor(vec![1, tokens, heads, head_dim], DType::BF16).unwrap();
        let out_b = arena.tensor(vec![tokens, heads, head_dim], DType::BF16).unwrap();
        let lse_a = arena.tensor(vec![heads, tokens], DType::F32).unwrap();
        let lse_b = arena.tensor(vec![heads, tokens], DType::F32).unwrap();
        let ctx_arg = ctx.clone();
        timed("composite (CK A + past B + merge)", Box::new(move || {
            native::attention_masked_ck_composite(
                &ctx_arg, &qc, &kc, &vc, &gc, &bitmapc, &out_b, &lse_a, &lse_b, &out,
            )
        }));
    }

    // The GEMM-shaped floor for reference: QK^T and PV are the same FLOPs.
    let flops = 2.0 * 2.0 * heads as f64 * (tokens * tokens) as f64 * head_dim as f64;
    println!(
        "\n  attention FLOPs per layer {:.1} GFLOP; at the 59.4 TF/s spec roof that is {:.2} ms/layer",
        flops / 1e9,
        flops / 59.4e12 * 1e3
    );
    Ok(())
}
