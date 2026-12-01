//! Decode-timing probe: warm up the clock (200 steps, rising position), read
//! the GPU devfreq, then time fixed-position replays (50 steps each) at the
//! positions given on the command line. Timing is the production path
//! (`decode_step`: graph replay + the one 4-byte D2H sync for the greedy
//! code); no logits D2H anywhere.
//!
//! ```text
//! cargo run -p apxinf-model --features cuda --release --example tts_perf -- \
//!     <checkpoint-dir> <bins-dir> 72 128 200 300 400
//! ```

use std::time::Instant;

use apxinf_core::{Shape, Tensor};
use apxinf_cuda_new::transfers;
use apxinf_model::cuda_qwen3_tts::model::Qwen3TtsModel;
use half::bf16;

const TXT_HIDDEN: usize = 2048;
const PREFILL_TOKENS: usize = 114;
const WARM_STEPS: usize = 200;
const REPEATS: usize = 50;

const GPU_DEVFREQ: &str = "/sys/class/devfreq/gpu-gpc-0/cur_freq";

fn read_devfreq() -> u64 {
    std::fs::read_to_string(GPU_DEVFREQ)
        .ok()
        .and_then(|s| s.trim().parse().ok())
        .unwrap_or(0)
}

fn read_bits(path: &str) -> Vec<u16> {
    let raw = std::fs::read(path).unwrap_or_else(|e| panic!("{path}: {e}"));
    raw.chunks_exact(2)
        .map(|c| u16::from_le_bytes([c[0], c[1]]))
        .collect()
}

fn bf16_rows(bits: &[u16], rows: usize, cols: usize) -> Vec<Vec<f32>> {
    assert_eq!(bits.len(), rows * cols);
    (0..rows)
        .map(|r| {
            (0..cols)
                .map(|c| bf16::from_bits(bits[r * cols + c]).to_f32())
                .collect()
        })
        .collect()
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    let checkpoint = args
        .get(1)
        .filter(|arg| !arg.starts_with("--"))
        .expect("usage: tts_perf <checkpoint-dir> <bins-dir> <position...>");
    let bins = args
        .get(2)
        .filter(|arg| !arg.starts_with("--"))
        .expect("usage: tts_perf <checkpoint-dir> <bins-dir> <position...>");
    let positions: Vec<usize> = args[3..]
        .iter()
        .map(|v| v.parse().expect("position"))
        .collect();

    let warm_steps: usize = std::env::var("APXINF_TTS_PERF_WARM")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(WARM_STEPS);
    let repeats: usize = std::env::var("APXINF_TTS_PERF_REPEATS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(REPEATS);

    let step_embeds = bf16_rows(&read_bits(&format!("{bins}/step_embeds.bf16")), 48, TXT_HIDDEN);

    let model = Qwen3TtsModel::load(std::path::Path::new(checkpoint), 0, true)?;
    let flat: Vec<bf16> = (0..PREFILL_TOKENS)
        .flat_map(|row| step_embeds[row % 48].iter().map(|v| bf16::from_f32(*v)))
        .collect();
    // 114 rows: row 0 repeated, then the 48 step rows cycled, then row 0
    // padding to length. Only shapes matter here.
    let embeds = Tensor::from_bf16(
        Shape::new(vec![PREFILL_TOKENS, TXT_HIDDEN]),
        &flat[..PREFILL_TOKENS * TXT_HIDDEN],
    )?;
    let embeds_dev = transfers::to_cuda(&embeds, 0)?;
    let first = model.prefill(&embeds_dev, None)?;
    eprintln!("[perf] prefill first_code={first}");

    // Warm-up: WARM_STEPS rising positions (also where the graph captures,
    // on the first step).
    let mut per_step_us = Vec::with_capacity(warm_steps);
    for step in 0..warm_steps {
        let frame = (step % 48) as usize;
        let flat: Vec<bf16> = step_embeds[frame].iter().map(|v| bf16::from_f32(*v)).collect();
        let position = PREFILL_TOKENS + step;
        let t = Instant::now();
        let _ = model.decode_step(&flat, position)?;
        per_step_us.push(t.elapsed().as_micros());
    }
    per_step_us.sort();
    eprintln!(
        "[perf] warm {} steps p50={}us p95={}us freq_before_probe={}Hz",
        warm_steps,
        per_step_us[warm_steps / 2],
        per_step_us[(warm_steps * 19) / 20],
        read_devfreq()
    );

    // Fixed-position replays: 50 steps each, same kv_len every step.
    for &position in &positions {
        let flat: Vec<bf16> = step_embeds[0].iter().map(|v| bf16::from_f32(*v)).collect();
        let mut times = Vec::with_capacity(repeats);
        for _ in 0..repeats {
            let t = Instant::now();
            let _ = model.decode_step(&flat, position)?;
            times.push(t.elapsed().as_micros());
        }
        times.sort();
        let p50 = times[repeats / 2];
        let p95 = times[(repeats * 19) / 20];
        eprintln!(
            "[perf] position={position} kv_len={} p50={p50}us p95={p95}us",
            position + 1
        );
    }
    eprintln!("[perf] freq_after_probe={}Hz", read_devfreq());
    Ok(())
}
