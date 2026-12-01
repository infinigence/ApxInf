//! Oracle cross-check for the Qwen3-TTS talker against a real HF dump
//! (teacher-forcing, no sampling).
//!
//! Inputs are flat binary files produced by
//! `qwen3-tts-apxinf/oracle/prepare_bins.py` (orin): bf16 raw bits for model
//! inputs, little-endian f32 for references.
//!
//! ```text
//! cargo run -p apxinf-model --features cuda --release --example tts_oracle -- \
//!     <checkpoint-dir> <bins-dir>
//! ```
//!
//! Checks, in order:
//! 1. prefill row0 (embedding output == inputs_embeds) vs ref hidden row0;
//! 2. per-layer last-row hidden (rows 1..28) vs ref hidden rows 1..28;
//! 3. prefill codec-head logits vs ref logits row 0; first code vs 439;
//! 4. 48 teacher-forced frames: our greedy logits vs ref logits rows 1..=48
//!    (max|d|, cos, top-1 agreement; top1/top2 gap for disagreement frames);
//! 5. our 48-frame top-1 sequence vs oracle codes column 0;
//! 6. steady-state decode timing (200 steps, own argmax loop only, no
//!    D2H logits path).

use std::time::Instant;

use apxinf_core::{Shape, Tensor};
use apxinf_cuda_new::transfers;
use apxinf_model::cuda_qwen3_tts::decoder::DecoderStages;
use apxinf_model::cuda_qwen3_tts::model::Qwen3TtsModel;
use half::bf16;

const TXT_HIDDEN: usize = 2048;
const CODEC_VOCAB: usize = 3072;
const LAYERS: usize = 28;
const FRAMES: usize = 48;
const PREFILL_TOKENS: usize = 114;
const STEADY_STEPS: usize = 200;

fn read_bits(path: &str) -> Vec<u16> {
    let raw = std::fs::read(path).unwrap_or_else(|e| panic!("{path}: {e}"));
    raw.chunks_exact(2)
        .map(|c| u16::from_le_bytes([c[0], c[1]]))
        .collect()
}

fn read_f32(path: &str) -> Vec<f32> {
    let raw = std::fs::read(path).unwrap_or_else(|e| panic!("{path}: {e}"));
    raw.chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn read_i32(path: &str) -> Vec<i32> {
    let raw = std::fs::read(path).unwrap_or_else(|e| panic!("{path}: {e}"));
    raw.chunks_exact(4)
        .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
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

fn f32_rows(data: &[f32], rows: usize, cols: usize) -> Vec<Vec<f32>> {
    assert_eq!(data.len(), rows * cols);
    (0..rows).map(|r| data[r * cols..(r + 1) * cols].to_vec()).collect()
}

/// max |a-b| and cosine similarity of two equal-length rows.
fn compare(a: &[f32], b: &[f32]) -> (f32, f32) {
    let mut max_diff = 0.0f32;
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for i in 0..a.len() {
        let d = (a[i] - b[i]).abs();
        max_diff = max_diff.max(d);
        dot += (a[i] as f64) * (b[i] as f64);
        na += (a[i] as f64) * (a[i] as f64);
        nb += (b[i] as f64) * (b[i] as f64);
    }
    let cos = if na == 0.0 && nb == 0.0 {
        1.0
    } else {
        (dot / (na.sqrt() * nb.sqrt())) as f32
    };
    (max_diff, cos)
}

fn argmax_f32(row: &[f32]) -> (usize, f32) {
    let mut best = 0usize;
    for i in 1..row.len() {
        if row[i] > row[best] {
            best = i;
        }
    }
    (best, row[best])
}

/// Second-largest logit of the row (strictly scanning all entries).
fn second_max(row: &[f32]) -> f32 {
    let (best_idx, best) = argmax_f32(row);
    let mut second = f32::NEG_INFINITY;
    for (i, &v) in row.iter().enumerate() {
        if i != best_idx && v > second {
            second = v;
        }
    }
    if second == f32::NEG_INFINITY {
        best
    } else {
        second
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    let checkpoint = args
        .get(1)
        .filter(|arg| !arg.starts_with("--"))
        .expect("usage: tts_oracle <checkpoint-dir> <bins-dir>");
    let bins = args
        .get(2)
        .filter(|arg| !arg.starts_with("--"))
        .expect("usage: tts_oracle <checkpoint-dir> <bins-dir>");

    // ---- references ----
    let prefill_embeds = bf16_rows(&read_bits(&format!("{bins}/prefill_embeds.bf16")), PREFILL_TOKENS, TXT_HIDDEN);
    let step_embeds = bf16_rows(&read_bits(&format!("{bins}/step_embeds.bf16")), FRAMES, TXT_HIDDEN);
    let ref_logits = f32_rows(&read_f32(&format!("{bins}/ref_logits.f32")), FRAMES + 1, CODEC_VOCAB);
    let ref_hidden = f32_rows(&read_f32(&format!("{bins}/ref_hidden_step0.f32")), LAYERS + 1, TXT_HIDDEN);
    let ref_codes = read_i32(&format!("{bins}/codes_col0.i32"));
    assert_eq!(ref_codes.len(), FRAMES);

    // ---- model + prefill ----
    let model = Qwen3TtsModel::load(std::path::Path::new(checkpoint), 0, true)?;
    let flat: Vec<bf16> = prefill_embeds
        .iter()
        .flatten()
        .map(|v| bf16::from_f32(*v))
        .collect();
    let embeds = Tensor::from_bf16(Shape::new(vec![PREFILL_TOKENS, TXT_HIDDEN]), &flat)?;
    let embeds_dev = transfers::to_cuda(&embeds, 0)?;
    let mut stages = DecoderStages::new();
    let first = model.prefill(&embeds_dev, Some(&mut stages))?;
    eprintln!("[oracle] prefill first_code={first} (ref 439)");

    // ---- row0: embedding output == inputs_embeds (ours) vs ref row0 ----
    {
        let ours_last = &prefill_embeds[PREFILL_TOKENS - 1];
        let (max_diff, cos) = compare(ours_last, &ref_hidden[0]);
        eprintln!("[oracle] prefill row0(embed out) max|d|={max_diff:.6e} cos={cos:.6}");
    }

    // ---- final-norm last row vs ref row 28 (discriminates whether the
    // oracle tuple's last entry is post-norm) ----
    if let Some(final_norm) = &stages.final_norm {
        let host = transfers::to_cpu(final_norm)?;
        let vals = host.as_bf16()?;
        let cols = final_norm.shape().dims()[1];
        let start = (PREFILL_TOKENS - 1) * cols;
        let ours: Vec<f32> = vals[start..start + cols].iter().map(|v| v.to_f32()).collect();
        let (max_diff, cos) = compare(&ours, &ref_hidden[LAYERS]);
        let mean_abs =
            ours.iter().map(|x| x.abs() as f64).sum::<f64>() / ours.len() as f64;
        eprintln!(
            "[oracle] final_norm row vs ref_row28 max|d|={max_diff:.6e} cos={cos:.6} ours_mean|x|={mean_abs:.4} ref_mean|x|=1.6103"
        );
    }

    // ---- per-layer last row: ours layers[i] row (T-1) vs ref row i+1 ----
    for (layer, hidden) in stages.layers.iter().enumerate() {
        let host = transfers::to_cpu(hidden)?;
        let vals = host.as_bf16()?;
        let cols = hidden.shape().dims()[1];
        let start = (PREFILL_TOKENS - 1) * cols;
        let ours: Vec<f32> = vals[start..start + cols].iter().map(|v| v.to_f32()).collect();
        let (max_diff, cos) = compare(&ours, &ref_hidden[layer + 1]);
        eprintln!("[oracle] layer {layer:02} max|d|={max_diff:.6e} cos={cos:.6}");
        // Layer-27 detail probe: magnitude profile, top-5 delta positions,
        // and the best single-scale ratio (is ours a scaled copy of ref?).
        if layer == LAYERS - 1 {
            let ref_row = &ref_hidden[layer + 1];
            let max_of = |v: &[f32]| v.iter().fold(0.0f32, |m, x| m.max(x.abs()));
            let mean_of = |v: &[f32]| {
                v.iter().map(|x| x.abs() as f64).sum::<f64>() / v.len() as f64
            };
            eprintln!(
                "[oracle] L27 detail: ours max|.|={} mean|.|={:.4} ref max|.|={} mean|.|={:.4}",
                max_of(&ours),
                mean_of(&ours),
                max_of(ref_row),
                mean_of(ref_row)
            );
            let mut idx: Vec<usize> = (0..ours.len()).collect();
            idx.sort_by(|&a, &b| {
                let da = (ours[a] - ref_row[a]).abs();
                let db = (ours[b] - ref_row[b]).abs();
                db.partial_cmp(&da).unwrap()
            });
            for &i in idx.iter().take(5) {
                eprintln!(
                    "[oracle] L27 top-diff[{i}] ours={:.4} ref={:.4}",
                    ours[i], ref_row[i]
                );
            }
            let dot: f64 = (0..ours.len())
                .map(|i| (ours[i] as f64) * (ref_row[i] as f64))
                .sum();
            let ref_dot: f64 = ref_row.iter().map(|x| (*x as f64) * (*x as f64)).sum();
            let scale = (dot / ref_dot) as f32;
            let scaled: Vec<f32> = ref_row.iter().map(|x| x * scale).collect();
            let (scaled_diff, scaled_cos) = compare(&ours, &scaled);
            eprintln!(
                "[oracle] L27 best_scale={scale:.6} scaled max|d|={scaled_diff:.4e} scaled cos={scaled_cos:.6}"
            );
        }
    }

    // ---- prefill codec-head logits vs ref logits row 0 ----
    {
        let prefill_logits = stages.logits.as_ref().expect("stages.logits");
        let host = transfers::to_cpu(prefill_logits)?;
        let vals = host.as_bf16()?;
        let ours: Vec<f32> = vals.iter().map(|v| v.to_f32()).collect();
        let (max_diff, cos) = compare(&ours, &ref_logits[0]);
        let (top, _) = argmax_f32(&ours);
        let (ref_top, _) = argmax_f32(&ref_logits[0]);
        eprintln!("[oracle] prefill logits max|d|={max_diff:.6e} cos={cos:.6} top1={top} ref_top1={ref_top}");
    }

    // ---- 48 teacher-forced frames ----
    let mut agreed = 0usize;
    let mut mismatch = Vec::new();
    let mut our_codes = Vec::with_capacity(FRAMES);
    let mut frame_max_diff = 0.0f32;
    let mut frame_min_cos = 1.0f32;
    for frame in 0..FRAMES {
        let position = PREFILL_TOKENS + frame;
        let flat: Vec<bf16> = step_embeds[frame].iter().map(|v| bf16::from_f32(*v)).collect();
        let (code, logits_bf16) = model.decode_step_with_logits(&flat, position)?;
        our_codes.push(code);
        let ours: Vec<f32> = logits_bf16.iter().map(|v| v.to_f32()).collect();
        let (max_diff, cos) = compare(&ours, &ref_logits[frame + 1]);
        frame_max_diff = frame_max_diff.max(max_diff);
        frame_min_cos = frame_min_cos.min(cos);
        let (top, top_val) = argmax_f32(&ours);
        let (ref_top, ref_top_val) = argmax_f32(&ref_logits[frame + 1]);
        if top == ref_top {
            agreed += 1;
        } else {
            let gap_ours = top_val - second_max(&ours);
            let gap_ref = ref_top_val - second_max(&ref_logits[frame + 1]);
            mismatch.push((frame, top, ref_top, gap_ours, gap_ref, max_diff, cos));
        }
    }
    eprintln!(
        "[oracle] 48 frames: top1_agree={agreed}/48 frames_max|d|={frame_max_diff:.6e} frames_min_cos={frame_min_cos:.6}"
    );
    for (frame, top, ref_top, gap_ours, gap_ref, max_diff, cos) in &mismatch {
        eprintln!(
            "[oracle] frame {frame}: ours_top1={top} ref_top1={ref_top} ours_top1-top2_gap={gap_ours:.6e} ref_gap={gap_ref:.6e} max|d|={max_diff:.3e} cos={cos:.6}"
        );
    }

    // ---- our 48 top-1 sequence vs oracle codes column 0 ----
    let mut codes_agree = 0usize;
    for i in 0..FRAMES {
        if our_codes[i] == ref_codes[i] {
            codes_agree += 1;
        } else {
            eprintln!("[oracle] codes frame {i}: ours={} ref={}", our_codes[i], ref_codes[i]);
        }
    }
    eprintln!("[oracle] codes col0 agree={codes_agree}/48");

    // ---- steady-state timing: 200 steps, own loop, no logits D2H ----
    let mut per_step_us = Vec::with_capacity(STEADY_STEPS);
    for step in 0..STEADY_STEPS {
        let frame = (step % FRAMES) as usize;
        let flat: Vec<bf16> = step_embeds[frame].iter().map(|v| bf16::from_f32(*v)).collect();
        let position = PREFILL_TOKENS + FRAMES + step;
        let t = Instant::now();
        let _ = model.decode_step(&flat, position)?;
        per_step_us.push(t.elapsed().as_micros());
    }
    let mut sorted = per_step_us.clone();
    sorted.sort();
    let p50 = sorted[sorted.len() / 2];
    let idx95 = ((sorted.len() as f64) * 0.95).ceil() as usize;
    let p95 = sorted[(idx95.max(1) - 1).min(sorted.len() - 1)];
    let first16: Vec<u128> = per_step_us[..16].to_vec();
    let last100: Vec<u128> = per_step_us[STEADY_STEPS - 100..].to_vec();
    let med = |mut v: Vec<u128>| -> u128 { v.sort(); v[v.len() / 2] };
    eprintln!(
        "[oracle] steady {STEADY_STEPS} steps: p50={p50}us p95={p95}us first16_p50={}us last100_p50={}us",
        med(first16),
        med(last100)
    );
    Ok(())
}
