//! Achieved BF16 TFLOPS for the π0.5 prefix GEMM shapes, next to a large
//! square GEMM's, so a slow shape can be told from one already at the limit.
//!
//! ```text
//! cargo run --release -p apxinf-hip --example gemm_probe --features hip
//! ```
//!
//! `down` is measured as a plain GEMM even though the model issues it through
//! `gemm_nt`; the transposed-activation path exists to avoid a copy, not to
//! run a different multiplication, so its TFLOPS is the number to compare.

use apxinf_hip::native::gemm_probe;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let ctx = apxinf_hip::HipContext::new(0)?;
    eprintln!("device: {} ({})", ctx.caps().name, ctx.caps().arch);

    let iters = 20usize;
    // (m, n, k, label). The first four are the 17 prefix layers of Gemma 2B
    // with a 576-row activation (512 vision + 64 text); the last two are the
    // reference points that show what the device does when a shape is large.
    let shapes = [
        (576usize, 2560usize, 2048usize, "qkv"),
        (576, 2048, 2048, "o"),
        (576, 32768, 2048, "gate_up"),
        (576, 2048, 16384, "down"),
        (2048, 2048, 2048, "ref 2048^3"),
        (4096, 4096, 4096, "ref 4096^3"),
    ];

    let mut peak = 0.0f64;
    let mut results = Vec::new();
    let mut per_layer_flops = 0.0f64;
    for (m, n, k, label) in shapes {
        let rows = gemm_probe::bench(&ctx, m, n, k, iters)?;
        if !label.starts_with("ref") {
            per_layer_flops += 2.0 * m as f64 * n as f64 * k as f64;
        }
        for row in rows {
            if let Some(best) = row.tflops {
                peak = peak.max(best);
            }
            results.push((label, m, n, k, row));
        }
    }

    println!(
        "{:<16} {:>22} {:>10} {:>9} {:>8} {:>8}",
        "shape", "(M x K x N)", "provider", "ms", "TFLOPS", "% peak"
    );
    for (label, m, n, k, row) in &results {
        let dims = format!("{m} x {k} x {n}");
        match (row.ms, row.tflops) {
            (Some(ms), Some(tf)) => println!(
                "{label:<16} {dims:>22} {:>10} {ms:>9.3} {tf:>8.1} {:>7.0}%",
                row.provider,
                tf / peak * 100.0
            ),
            _ => println!(
                "{label:<16} {dims:>22} {:>10} {:>9} {:>8} {:>7}  (status {})",
                row.provider, "-", "-", "-", row.status
            ),
        }
    }
    // `down` as the model issues it: k-major activation, no transpose copy.
    let nt = gemm_probe::bench_nt(&ctx, 576, 2048, 16384, iters)?;
    match (nt.ms, nt.tflops) {
        (Some(ms), Some(tf)) => println!(
            "{:<16} {:>22} {:>10} {ms:>9.3} {tf:>8.1} {:>7.0}%",
            "down (as used)",
            "576 x 16384 x 2048",
            nt.provider,
            tf / peak * 100.0
        ),
        _ => println!(
            "{:<16} {:>22} {:>10} {:>9} {:>8} {:>7}  (status {})",
            "down (as used)", "576 x 16384 x 2048", nt.provider, "-", "-", "-", nt.status
        ),
    }

    let ideal_ms = per_layer_flops * 17.0 / peak / 1e9;
    println!("\npeak observed {peak:.1} TFLOPS (BF16)");
    println!(
        "17 prefix layers ({:.0} GFLOP) at peak: {ideal_ms:.1} ms",
        per_layer_flops * 17.0 / 1e9
    );
    Ok(())
}
