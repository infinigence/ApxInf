//! Benchmark and numerically verify the new prefix WMMA kernels against
//! CK fused (unmasked) and the reference kernel (with a key gap).
//!
//! ```text
//! cargo run -p apxinf-model --features hip --release --example pi05_prefix_attn_probe
//! ```

use std::sync::Arc;
use std::time::Instant;

use apxinf_core::{DType, Error, Tensor};
use apxinf_hip::native::{self, AttentionGeometry, AttentionKernel, HipArena};
use apxinf_hip::HipContext;

fn timed<F: FnMut() -> Result<(), Error>>(ctx: &HipContext, mut run: F) -> f64 {
    let _ = run();
    let _ = ctx.synchronize();
    let mut best = f64::INFINITY;
    for _ in 0..10 {
        let start = Instant::now();
        let _ = run();
        let _ = ctx.synchronize();
        best = best.min(start.elapsed().as_secs_f64() * 1e3);
    }
    best
}

fn diff_stats(reference: &[f32], got: &[f32]) -> (f32, f64) {
    let mut max_abs = 0.0f32;
    let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
    for (a, b) in reference.iter().zip(got) {
        max_abs = max_abs.max((a - b).abs());
        dot += (*a as f64) * (*b as f64);
        na += (*a as f64) * (*a as f64);
        nb += (*b as f64) * (*b as f64);
    }
    (max_abs, dot / (na.sqrt() * nb.sqrt() + 1e-12))
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let ctx = Arc::new(HipContext::new(0)?);
    let arch = ctx.caps().base_arch().to_string();
    let (tokens, heads, kv_heads, head_dim) = (712usize, 8usize, 1usize, 256usize);
    let layers = 17usize;
    println!(
        "pi05 prefix attention   {tokens} tokens, {heads}/{kv_heads} heads, d={head_dim}, {layers} layers, arch {arch}"
    );

    let geometry = AttentionGeometry {
        batch: 1,
        q_tokens: tokens,
        q_heads: heads,
        kv_heads,
        head_dim,
        kv_tokens: tokens,
        causal_query_start: None,
    };

    let arena = HipArena::new(&ctx, 1 << 30)?;
    let q = arena.tensor(vec![tokens, heads * head_dim], DType::BF16)?;
    let k = arena.tensor(vec![tokens, kv_heads * head_dim], DType::BF16)?;
    let v = arena.tensor(vec![tokens, kv_heads * head_dim], DType::BF16)?;
    let out = arena.tensor(vec![tokens, heads * head_dim], DType::BF16)?;

    let fill = |rows: usize, width: usize| -> Tensor {
        let values: Vec<half::bf16> = (0..rows * width)
            .map(|i| half::bf16::from_f32(((i * 37 % 97) as f32) / 97.0 - 0.5))
            .collect();
        Tensor::from_bf16(vec![rows, width], &values).unwrap()
    };
    native::upload(&ctx, &fill(tokens, heads * head_dim), &q)?;
    native::upload(&ctx, &fill(tokens, kv_heads * head_dim), &k)?;
    native::upload(&ctx, &fill(tokens, kv_heads * head_dim), &v)?;

    let ck = timed(&ctx, || {
        native::attention(&ctx, &q, &k, &v, &geometry, AttentionKernel::Ck, None, &out)
    });
    native::attention(&ctx, &q, &k, &v, &geometry, AttentionKernel::Ck, None, &out)?;
    ctx.synchronize()?;
    let reference = ctx.to_cpu(&out)?.to_f32_vec()?;
    println!(
        "  CK fused (no mask)      {ck:8.3} ms/call   x{layers} layers = {:7.2} ms",
        ck * layers as f64
    );

    for (variant, name) in [(0usize, "prefix WMMA bm128"), (1usize, "prefix WMMA bm64")] {
        let ms = timed(&ctx, || {
            native::attention_prefix_wmma(&ctx, &q, &k, &v, &geometry, &out, None, variant)
        });
        native::attention_prefix_wmma(&ctx, &q, &k, &v, &geometry, &out, None, variant)?;
        ctx.synchronize()?;
        let got = ctx.to_cpu(&out)?.to_f32_vec()?;
        let (max_abs, cos) = diff_stats(&reference, &got);
        println!(
            "  {name:22}  {ms:8.3} ms/call   x{layers} layers = {:7.2} ms   ({:.2}x CK)   max|diff|={max_abs:.3e}  cos={cos:.8}",
            ms * layers as f64,
            ms / ck
        );
    }

    // Check key_gap correctness against folded_wide oracle on a non-aligned gap [558, 712)
    // (46 real language tokens after 512 vision tokens -> 558 real keys, 154 padded keys).
    let q_rows = tokens * heads;
    let scratch = arena.tensor(vec![q_rows * 2 * 258], DType::F32)?;
    let gap = Some((558usize, 712usize));
    native::attention_folded_wide(&ctx, &q, &k, &v, &geometry, &scratch, &out, 32, 2, gap)?;
    ctx.synchronize()?;
    let oracle_gap = ctx.to_cpu(&out)?.to_f32_vec()?;
    for (variant, name) in [(0usize, "bm128 gap[558,712)"), (1usize, "bm64 gap[558,712)")] {
        let ms = timed(&ctx, || {
            native::attention_prefix_wmma(&ctx, &q, &k, &v, &geometry, &out, gap, variant)
        });
        native::attention_prefix_wmma(&ctx, &q, &k, &v, &geometry, &out, gap, variant)?;
        ctx.synchronize()?;
        let got = ctx.to_cpu(&out)?.to_f32_vec()?;
        let (max_abs, cos) = diff_stats(&oracle_gap, &got);
        println!(
            "  {name:22}  {ms:8.3} ms/call   x{layers} layers = {:7.2} ms   ({:.2}x CK)   max|diff|={max_abs:.3e}  cos={cos:.8}",
            ms * layers as f64,
            ms / ck
        );
    }

    Ok(())
}
