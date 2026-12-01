//! Code-predictor timing probe on a real checkpoint.
//!
//! ```text
//! cargo run -p apxinf-model --features cuda --release --example tts_predictor_perf -- \
//!     <checkpoint-dir> <bins-dir>
//! ```
//!
//! Steps: talker prefill + 48 probe steps to collect each frame's
//! `final_norm` row and talker code; first predictor frame (captures the
//! graph, prints node count and workspace); memory-clock warm-up until
//! `bwmgr` reaches its ceiling; 10 x 48 replay frames with wall-clock
//! per-frame timing (first round discarded); one eager profiling frame with
//! a synchronize after the 2-row prefix and after each single-row step.
//!
//! Wall clock includes the per-frame `codes` D2H copy that a real pipeline
//! needs to decide the next frame, and none of the graph's internal syncs
//! (there are none).

use std::path::Path;
use std::time::{Duration, Instant};

use apxinf_core::{Shape, Tensor};
use apxinf_cuda_new::transfers;
use apxinf_model::cuda_qwen3_tts::config::{
    PRED_GROUPS, PRED_HEADS, PRED_HEAD_DIM, PRED_HIDDEN, PRED_INTER, PRED_KV_HEADS, PRED_LAYERS,
    PRED_ROWS, PRED_VOCAB, TXT_HIDDEN,
};
use apxinf_model::cuda_qwen3_tts::model::Qwen3TtsModel;
use half::bf16;

const PREFILL_TOKENS: usize = 114;
const FRAMES: usize = 48;
const ROUNDS: usize = 10;
const BWMGR_PATH: &str = "/sys/class/devfreq/bwmgr/cur_freq";
const GPU_PATH: &str = "/sys/class/devfreq/gpu-gpc-0/cur_freq";
/// `bwmgr` ceiling on this part (Hz): 4266 MHz.
const BWMGR_TARGET_HZ: u64 = 4_266_000_000;

fn read_u64(path: &str) -> u64 {
    std::fs::read_to_string(path)
        .ok()
        .and_then(|text| text.trim().parse().ok())
        .unwrap_or(0)
}

fn read_bits(path: &str) -> Vec<u16> {
    let raw = std::fs::read(path).unwrap_or_else(|e| panic!("{path}: {e}"));
    raw.chunks_exact(2)
        .map(|c| u16::from_le_bytes([c[0], c[1]]))
        .collect()
}

fn read_i32(path: &str) -> Vec<i32> {
    let raw = std::fs::read(path).unwrap_or_else(|e| panic!("{path}: {e}"));
    raw.chunks_exact(4)
        .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn row(bits: &[u16], index: usize) -> Vec<bf16> {
    bits[index * TXT_HIDDEN..(index + 1) * TXT_HIDDEN]
        .iter()
        .map(|b| bf16::from_bits(*b))
        .collect()
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return f64::NAN;
    }
    let rank = (p / 100.0 * sorted.len() as f64).ceil() as usize;
    sorted[rank.clamp(1, sorted.len()) - 1]
}

fn median(values: &mut [f64]) -> f64 {
    if values.is_empty() {
        return f64::NAN;
    }
    values.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    values[values.len() / 2]
}

/// Per-frame weight traffic if every tensor a step touches is read whole.
/// Reported as computed (no hardware counters on this path). The 15 layers
/// are crossed 15 times per frame (one 2-row prefix + 14 single-row steps),
/// so the layer stack alone is 15x its size; heads and the input projection
/// are likewise read once per step. Table 14 is loaded for the checkpoint's
/// 15 codebook tables but no step embeds its code (code 15 is terminal), so
/// only 14 table rows are read.
fn weights_per_frame() -> Vec<(&'static str, u64, u64)> {
    let layer = (PRED_HEADS * PRED_HEAD_DIM * PRED_HIDDEN
        + 2 * PRED_KV_HEADS * PRED_HEAD_DIM * PRED_HIDDEN
        + PRED_HIDDEN * PRED_HEADS * PRED_HEAD_DIM
        + PRED_HIDDEN * 2 * PRED_INTER
        + PRED_HIDDEN * PRED_INTER
        + 2 * PRED_HIDDEN
        + 2 * PRED_HEAD_DIM) as u64
        * 2;
    let layer_pass = PRED_LAYERS as u64 * layer;
    let smtp = (PRED_HIDDEN * TXT_HIDDEN + PRED_HIDDEN) as u64 * 2;
    let head = (PRED_VOCAB * PRED_HIDDEN) as u64 * 2;
    let table_row = TXT_HIDDEN as u64 * 2;
    let norm = PRED_HIDDEN as u64 * 2;
    vec![
        ("predictor.layers (5 layers x 15 passes)", layer_pass, 15),
        ("smtp", smtp, 15),
        ("head (one per step)", head, 15),
        ("embed table rows (codes 1..14)", table_row, 14),
        ("talker codec embed row", table_row, 1),
        ("predictor.norm.w", norm, 15),
    ]
}

/// Per-frame KV/activation traffic of the same pass, computed.
fn state_per_frame() -> Vec<(&'static str, u64, u64)> {
    let kv_row = (PRED_KV_HEADS * PRED_HEAD_DIM) as u64 * 2;
    let kv_write = kv_row * PRED_ROWS as u64 * 2 * PRED_LAYERS as u64;
    let mut kv_rows_read = 2u64;
    for group in 1..PRED_GROUPS {
        kv_rows_read += (group + 2) as u64;
    }
    let kv_read = kv_row * kv_rows_read * 2 * PRED_LAYERS as u64;
    let frame_in = TXT_HIDDEN as u64 * 2;
    vec![
        ("kv write (16 rows x 5 layers, k+v)", kv_write, 1),
        ("kv attention read (135 rows x 5 layers, k+v)", kv_read, 1),
        ("frame hidden h2d + graph copy", frame_in, 2),
    ]
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    let checkpoint = args
        .get(1)
        .filter(|arg| !arg.starts_with("--"))
        .expect("usage: tts_predictor_perf <checkpoint-dir> <bins-dir>");
    let bins = args
        .get(2)
        .filter(|arg| !arg.starts_with("--"))
        .expect("usage: tts_predictor_perf <checkpoint-dir> <bins-dir>");

    let prefill = read_bits(&format!("{bins}/prefill_embeds.bf16"));
    assert_eq!(prefill.len(), PREFILL_TOKENS * TXT_HIDDEN);
    let steps = read_bits(&format!("{bins}/step_embeds.bf16"));
    assert_eq!(steps.len(), FRAMES * TXT_HIDDEN);
    let col0 = read_i32(&format!("{bins}/codes_col0.i32"));
    assert_eq!(col0.len(), FRAMES);

    let model = Qwen3TtsModel::load(Path::new(checkpoint), 0, true)?;
    let stats = model.weight_stats();
    eprintln!(
        "[cp-perf] weights: {} bytes, {} tensors, consumed {} keys",
        stats.bytes, stats.tensors, stats.consumed_keys
    );

    let flat: Vec<bf16> = prefill.iter().map(|b| bf16::from_bits(*b)).collect();
    let embeds = Tensor::from_bf16(Shape::new(vec![PREFILL_TOKENS, TXT_HIDDEN]), &flat)?;
    let embeds_dev = transfers::to_cuda(&embeds, 0)?;
    model.prefill(&embeds_dev, None)?;

    let mut hiddens = Vec::with_capacity(FRAMES);
    let mut first_codes = Vec::with_capacity(FRAMES);
    for frame in 0..FRAMES {
        let input = row(&steps, frame);
        let (code, hidden, _logits) = model.decode_step_probe(&input, PREFILL_TOKENS + frame)?;
        if frame + 1 < FRAMES && code != col0[frame + 1] {
            eprintln!(
                "[cp-perf] note: talker code differs from dump at frame {} (ours={code} ref={})",
                frame + 1,
                col0[frame + 1]
            );
        }
        hiddens.push(hidden);
        first_codes.push(code);
    }
    eprintln!(
        "[cp-perf] collected {FRAMES} frames; before warm-up bwmgr={} gpu={}",
        read_u64(BWMGR_PATH),
        read_u64(GPU_PATH)
    );

    let start = Instant::now();
    model.predictor_step(&hiddens[0], first_codes[0])?;
    let capture_ms = start.elapsed().as_secs_f64() * 1e3;
    eprintln!("[cp-perf] first frame (upload + capture + run): {capture_ms:.1} ms");

    let warm_start = Instant::now();
    let mut warm_frames = 0usize;
    while read_u64(BWMGR_PATH) < BWMGR_TARGET_HZ && warm_start.elapsed() < Duration::from_secs(20) {
        for frame in 0..FRAMES {
            model.predictor_step(&hiddens[frame], first_codes[frame])?;
        }
        warm_frames += FRAMES;
    }
    eprintln!(
        "[cp-perf] warm-up: {warm_frames} frames in {:.2} s, bwmgr={} (target {BWMGR_TARGET_HZ}), gpu={}",
        warm_start.elapsed().as_secs_f64(),
        read_u64(BWMGR_PATH),
        read_u64(GPU_PATH)
    );

    let mut all: Vec<f64> = Vec::with_capacity(ROUNDS * FRAMES);
    let mut kept: Vec<f64> = Vec::with_capacity((ROUNDS - 1) * FRAMES);
    let mut bwmgr: Vec<f64> = Vec::with_capacity(ROUNDS * FRAMES);
    let mut gpu: Vec<f64> = Vec::with_capacity(ROUNDS * FRAMES);
    for round in 0..ROUNDS {
        for frame in 0..FRAMES {
            let frame_start = Instant::now();
            model.predictor_step(&hiddens[frame], first_codes[frame])?;
            let ms = frame_start.elapsed().as_secs_f64() * 1e3;
            bwmgr.push(read_u64(BWMGR_PATH) as f64);
            gpu.push(read_u64(GPU_PATH) as f64);
            all.push(ms);
            if round > 0 {
                kept.push(ms);
            }
        }
    }
    let total: f64 = kept.iter().sum();
    let mut sorted = kept.clone();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    println!(
        "[cp-perf] steady replay: {} frames (rounds 2..{ROUNDS}), total {:.1} ms, {:.3} ms/frame, p50 {:.3}, p95 {:.3}, min {:.3}, max {:.3}",
        kept.len(),
        total,
        total / kept.len() as f64,
        percentile(&sorted, 50.0),
        percentile(&sorted, 95.0),
        sorted[0],
        sorted[sorted.len() - 1],
    );
    println!(
        "[cp-perf] bwmgr median {:.0} Hz, gpu median {:.0}",
        median(&mut bwmgr),
        median(&mut gpu)
    );
    let first_round: f64 = all[..FRAMES].iter().sum::<f64>() / FRAMES as f64;
    println!("[cp-perf] round 1 (post warm-up) mean {first_round:.3} ms/frame");

    let (codes, segments) = model.predictor_profile(&hiddens[0], first_codes[0])?;
    println!("[cp-perf] profile frame 0 codes: {codes:?}");
    for (index, ms) in segments.iter().enumerate() {
        let label = if index == 0 {
            "prefix (2 rows)".to_string()
        } else {
            format!("step {} (row {})", index, index + 1)
        };
        println!("[cp-perf] segment {index:>2} {label:<16} {ms:8.3} ms");
    }
    println!(
        "[cp-perf] segment total {:.3} ms (eager, one sync per segment; not comparable 1:1 with replay)",
        segments.iter().sum::<f64>()
    );

    let per_frame = weights_per_frame();
    let mut total_bytes = 0u64;
    for (name, bytes, passes) in &per_frame {
        let subtotal = bytes * passes;
        total_bytes += subtotal;
        println!(
            "[cp-perf] weight traffic {name:<40} {bytes:>10} B x {passes:>2} = {subtotal:>12} B"
        );
    }
    println!(
        "[cp-perf] weight traffic total {total_bytes} B/frame = {:.3} GiB/frame (computed from layer count x width; no hardware counters)",
        total_bytes as f64 / (1024.0 * 1024.0 * 1024.0)
    );
    let mut state_bytes = 0u64;
    for (name, bytes, passes) in &state_per_frame() {
        let subtotal = bytes * passes;
        state_bytes += subtotal;
        println!("[cp-perf] state traffic {name:<44} {subtotal:>12} B");
    }
    println!("[cp-perf] state traffic total {state_bytes} B/frame");
    println!(
        "[cp-perf] roofline at 257 GB/s: {:.2} ms/frame for weights alone, {:.2} ms/frame including state",
        total_bytes as f64 / 257e9 * 1e3,
        (total_bytes + state_bytes) as f64 / 257e9 * 1e3
    );
    println!("[cp-perf] groups {PRED_GROUPS}, layers {PRED_LAYERS}");
    Ok(())
}
