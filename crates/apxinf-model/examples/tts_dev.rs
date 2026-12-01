//! Qwen3-TTS talker smoke/bench example (P0-A: skeleton + weights + smoke
//! run, no numeric gates).
//!
//! Feeds a fixed-seed random `inputs_embeds` (the embedding pipeline is not
//! wired yet), runs prefill + N decode steps, and prints per-layer hidden
//! statistics plus per-step codes/timings. This is a NaN/shape/crash smoke,
//! not an accuracy gate.
//!
//! ```text
//! cargo run -p apxinf-model --features cuda --release --example tts_dev -- \
//!     <checkpoint-dir> [--prompt-len N] [--steps N]
//! ```

use std::time::Instant;

use apxinf_core::{Device, Shape, Tensor};
use apxinf_cuda_new::transfers;
use apxinf_model::cuda_qwen3_tts::decoder::DecoderStages;
use apxinf_model::cuda_qwen3_tts::model::Qwen3TtsModel;
use half::bf16;

/// Deterministic LCG (same scheme as qwen38_bench): reproducible, values in
/// [-0.02, 0.02] so hidden magnitudes stay in a sane band for a smoke run.
fn deterministic_embeds(seed: u64, tokens: usize, hidden: usize) -> Vec<bf16> {
    let mut state = 0x2545_F491_4F6C_DD1Du64 ^ seed.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    (0..tokens * hidden)
        .map(|_| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let unit = ((state >> 16) as f64 / (u64::MAX >> 16) as f64) * 2.0 - 1.0;
            bf16::from_f32((unit * 0.02) as f32)
        })
        .collect()
}

/// Device BF16 tensor -> host values.
fn host_bf16(tensor: &Tensor) -> Result<Vec<bf16>, Box<dyn std::error::Error>> {
    let host = transfers::to_cpu(tensor)?;
    Ok(host.as_bf16()?.to_vec())
}

/// max |x| and mean |x| of a host BF16 slice.
fn stats(values: &[bf16]) -> (f32, f32) {
    let mut max_abs = 0.0f32;
    let mut sum_abs = 0.0f64;
    for value in values {
        let abs = value.to_f32().abs();
        max_abs = max_abs.max(abs);
        sum_abs += abs as f64;
    }
    (max_abs, (sum_abs / values.len().max(1) as f64) as f32)
}

fn arg_value(args: &[String], name: &str, default: usize) -> usize {
    args.iter()
        .position(|arg| arg == name)
        .and_then(|index| args.get(index + 1))
        .map(|value| value.parse().expect(name))
        .unwrap_or(default)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    let checkpoint = args
        .get(1)
        .filter(|arg| !arg.starts_with("--"))
        .expect("usage: tts_dev <checkpoint-dir> [--prompt-len N] [--steps N]");
    let prompt_len = arg_value(&args, "--prompt-len", 64);
    let steps = arg_value(&args, "--steps", 16);

    let load_start = Instant::now();
    let model = Qwen3TtsModel::load(std::path::Path::new(checkpoint), 0, true)?;
    let stats0 = model.weight_stats();
    eprintln!(
        "[qwen3-tts] load={:?} bytes={} tensors={} consumed_hf_keys={} skipped={}",
        load_start.elapsed(),
        stats0.bytes,
        stats0.tensors,
        stats0.consumed_keys,
        stats0.skipped
    );

    // Prefill: random embeds -> device tensor.
    let t0 = Instant::now();
    let data = deterministic_embeds(0, prompt_len, 2048);
    let embeds = Tensor::from_bf16(Shape::new(vec![prompt_len, 2048]), &data)?;
    let embeds_dev = transfers::to_cuda(&embeds, 0)?;
    if embeds_dev.device() != Device::Cuda(0) {
        return Err("embeds upload failed".into());
    }
    let mut stages = DecoderStages::new();
    let first = model.prefill(&embeds_dev, Some(&mut stages))?;
    let stats1 = model.weight_stats();
    eprintln!(
        "[qwen3-tts] prefill={:?} first_code={first} uploaded={}/{} upload={:?}",
        t0.elapsed(),
        stats1.uploaded,
        stats1.tensors,
        std::time::Duration::from_micros(stats1.upload_us as u64)
    );
    for (layer, hidden) in stages.layers.iter().enumerate() {
        let host = host_bf16(hidden)?;
        let (max_abs, mean_abs) = stats(&host);
        eprintln!(
            "[qwen3-tts] layer {layer:02} max|hidden|={max_abs:.6} mean|hidden|={mean_abs:.6}"
        );
    }
    if let Some(final_norm) = &stages.final_norm {
        let host = host_bf16(final_norm)?;
        let (max_abs, mean_abs) = stats(&host);
        eprintln!("[qwen3-tts] final_norm max|.|={max_abs:.6} mean|.|={mean_abs:.6}");
    }

    // Decode: N steps, each step a deterministic frame embedding (step-varying
    // seed). Greedy loop over the talker only: P0 has no EOS semantics, so
    // this runs the full step budget.
    let decode_start = Instant::now();
    let mut codes = Vec::with_capacity(steps);
    let mut per_step_us: Vec<u128> = Vec::with_capacity(steps);
    for step in 0..steps {
        let position = prompt_len + step;
        let frame = deterministic_embeds(step as u64 + 1, 1, 2048);
        let t_step = Instant::now();
        let code = model.decode_step(&frame, position)?;
        per_step_us.push(t_step.elapsed().as_micros());
        codes.push(code);
        eprintln!(
            "[qwen3-tts] step {step} pos={position} code={code} {:?}",
            t_step.elapsed()
        );
    }
    let decode_total = decode_start.elapsed();
    per_step_us.sort();
    let p50 = per_step_us[per_step_us.len() / 2];
    let idx95 = ((per_step_us.len() as f64) * 0.95).ceil() as usize;
    let p95 = per_step_us[(idx95.max(1) - 1).min(per_step_us.len() - 1)];
    eprintln!("[qwen3-tts] decode_total={decode_total:?} p50={p50}us p95={p95}us codes={codes:?}");
    Ok(())
}
