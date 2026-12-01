//! Attention-path A/B for the talker decode step: greedy-fallback KV
//! attention (`naive`) against the FA2 dynamic-length decode
//! (`fa2`). Both run in one process on one GPU; the switch drops the
//! captured graph so the next step re-captures with the chosen path.
//!
//! ```text
//! cargo run -p apxinf-model --features cuda --release --example tts_attn_ab -- \
//!     <checkpoint-dir> <bins-dir>
//! ```
//!
//! Checks, in order:
//! 1. 48 teacher-forced frames per path on the pristine prefill cache:
//!    per-frame top-1 vs the oracle logits, code sequence agreement against
//!    oracle column 0, and a per-frame logits cross-check naive vs fa2;
//! 2. single-step probes at kv 73 / 137 / 301 (positions 72 / 136 / 300):
//!    naive -> fa2 -> naive, comparing final-norm row and logits
//!    (max|d|, cos, top-1) and checking naive reproduces bitwise.

use std::error::Error;

use apxinf_core::{Shape, Tensor};
use apxinf_cuda_new::transfers;
use apxinf_model::cuda_qwen3_tts::model::Qwen3TtsModel;
use half::bf16;

const TXT_HIDDEN: usize = 2048;
const CODEC_VOCAB: usize = 3072;
const FRAMES: usize = 48;
const PREFILL_TOKENS: usize = 114;
const PROBES: [usize; 3] = [72, 136, 300];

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

fn compare(a: &[f32], b: &[f32]) -> (f32, f32) {
    assert_eq!(a.len(), b.len());
    let mut max_diff = 0.0f32;
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for i in 0..a.len() {
        max_diff = max_diff.max((a[i] - b[i]).abs());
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

fn argmax(row: &[f32]) -> usize {
    let mut best = 0usize;
    for i in 1..row.len() {
        if row[i] > row[best] {
            best = i;
        }
    }
    best
}

fn tail(row: &[bf16], cols: usize) -> Vec<f32> {
    let start = row.len() - cols;
    row[start..].iter().map(|v| v.to_f32()).collect()
}

fn bits_equal(a: &[bf16], b: &[bf16]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

struct Probe {
    code: i32,
    hidden: Vec<bf16>,
    logits: Vec<bf16>,
}

fn probe(model: &Qwen3TtsModel, embeds: &[Vec<f32>], frame: usize, position: usize) -> Result<Probe, Box<dyn Error>> {
    let flat: Vec<bf16> = embeds[frame].iter().map(|v| bf16::from_f32(*v)).collect();
    let (code, hidden, logits) = model.decode_step_probe(&flat, position)?;
    Ok(Probe { code, hidden, logits })
}

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<String> = std::env::args().collect();
    let checkpoint = args
        .get(1)
        .filter(|arg| !arg.starts_with("--"))
        .expect("usage: tts_attn_ab <checkpoint-dir> <bins-dir>");
    let bins = args
        .get(2)
        .filter(|arg| !arg.starts_with("--"))
        .expect("usage: tts_attn_ab <checkpoint-dir> <bins-dir>");

    let prefill_embeds =
        bf16_rows(&read_bits(&format!("{bins}/prefill_embeds.bf16")), PREFILL_TOKENS, TXT_HIDDEN);
    let step_embeds = bf16_rows(&read_bits(&format!("{bins}/step_embeds.bf16")), FRAMES, TXT_HIDDEN);
    let ref_logits = f32_rows(&read_f32(&format!("{bins}/ref_logits.f32")), FRAMES + 1, CODEC_VOCAB);
    let ref_codes = read_i32(&format!("{bins}/codes_col0.i32"));
    assert_eq!(ref_codes.len(), FRAMES);

    let model = Qwen3TtsModel::load(std::path::Path::new(checkpoint), 0, true)?;
    let flat: Vec<bf16> = prefill_embeds
        .iter()
        .flatten()
        .map(|v| bf16::from_f32(*v))
        .collect();
    let embeds = Tensor::from_bf16(Shape::new(vec![PREFILL_TOKENS, TXT_HIDDEN]), &flat)?;
    let embeds_dev = transfers::to_cuda(&embeds, 0)?;
    let first = model.prefill(&embeds_dev, None)?;
    eprintln!("[ab] prefill first_code={first}");

    // ---- 1. 48 teacher-forced frames per path ----
    let mut per_mode: Vec<(&str, Vec<i32>, Vec<Vec<f32>>)> = Vec::new();
    for mode in ["naive", "fa2"] {
        model.set_attn_mode(mode)?;
        let mut codes = Vec::with_capacity(FRAMES);
        let mut logits: Vec<Vec<f32>> = Vec::with_capacity(FRAMES);
        for frame in 0..FRAMES {
            let position = PREFILL_TOKENS + frame;
            let flat: Vec<bf16> =
                step_embeds[frame].iter().map(|v| bf16::from_f32(*v)).collect();
            let (code, row) = model.decode_step_with_logits(&flat, position)?;
            codes.push(code);
            logits.push(row.iter().map(|v| v.to_f32()).collect());
        }
        let mut agree = 0usize;
        for frame in 0..FRAMES {
            if argmax(&logits[frame]) == argmax(&ref_logits[frame + 1]) {
                agree += 1;
            }
        }
        // codes_col0.i32 holds the prefill head code at row 0, so our frame i
        // corresponds to row i + 1 and the last frame has no reference row.
        let mut codes_agree = 0usize;
        for i in 0..FRAMES - 1 {
            if codes[i] == ref_codes[i + 1] {
                codes_agree += 1;
            } else {
                eprintln!(
                    "[ab] {mode} codes frame {i}: ours={} ref_row{}={}",
                    codes[i],
                    i + 1,
                    ref_codes[i + 1]
                );
            }
        }
        eprintln!(
            "[ab] {mode} 48 frames: top1_agree={agree}/48 codes_agree={codes_agree}/{}",
            FRAMES - 1
        );
        per_mode.push((mode, codes, logits));
    }

    let (_, naive_codes, naive_logits) = &per_mode[0];
    let (_, fa2_codes, fa2_logits) = &per_mode[1];
    let mut code_agree = 0usize;
    for i in 0..FRAMES {
        if naive_codes[i] == fa2_codes[i] {
            code_agree += 1;
        } else {
            eprintln!(
                "[ab] code frame {i}: naive={} fa2={}",
                naive_codes[i], fa2_codes[i]
            );
        }
    }
    let mut worst_max = 0.0f32;
    let mut worst_cos = 1.0f32;
    let mut worst_frame = 0usize;
    for i in 0..FRAMES {
        let (max_diff, cos) = compare(&naive_logits[i], &fa2_logits[i]);
        if max_diff > worst_max {
            worst_max = max_diff;
            worst_frame = i;
        }
        worst_cos = worst_cos.min(cos);
    }
    eprintln!(
        "[ab] codes naive vs fa2 agree={code_agree}/48; logits worst max|d|={worst_max:.6e} \
         at frame {worst_frame}, min cos={worst_cos:.6}"
    );

    // Full per-frame trace of both paths, for a line-by-line code diff.
    for i in 0..FRAMES {
        let (max_diff, cos) = compare(&naive_logits[i], &fa2_logits[i]);
        eprintln!(
            "[ab] frame {i}: naive_code={} fa2_code={} ref_row{}=nil max|d|={max_diff:.3e} cos={cos:.6}",
            naive_codes[i], fa2_codes[i], i + 1
        );
    }

    // ---- 2. single-step probes, on the cache the frames left behind ----
    run_probes(&model, &step_embeds)?;
    Ok(())
}

/// Same input token, same cache state, three attention paths in a row:
/// the two implementations must land on the same code, and repeating the
/// naive path must reproduce it bit for bit.
fn run_probes(model: &Qwen3TtsModel, step_embeds: &[Vec<f32>]) -> Result<(), Box<dyn Error>> {
    for &position in &PROBES {
        let kv_len = position + 1;
        let frame = position % FRAMES;
        model.set_attn_mode("naive")?;
        let naive = probe(model, step_embeds, frame, position)?;
        model.set_attn_mode("fa2")?;
        let fa2 = probe(model, step_embeds, frame, position)?;
        model.set_attn_mode("naive")?;
        let naive2 = probe(model, step_embeds, frame, position)?;

        let hidden_a = tail(&naive.hidden, TXT_HIDDEN);
        let hidden_b = tail(&fa2.hidden, TXT_HIDDEN);
        let logits_a = tail(&naive.logits, CODEC_VOCAB);
        let logits_b = tail(&fa2.logits, CODEC_VOCAB);
        let (h_max, h_cos) = compare(&hidden_a, &hidden_b);
        let (l_max, l_cos) = compare(&logits_a, &logits_b);
        let top_a = argmax(&logits_a);
        let top_b = argmax(&logits_b);
        eprintln!(
            "[ab] kv={kv_len} hidden max|d|={h_max:.6e} cos={h_cos:.6} \
             logits max|d|={l_max:.6e} cos={l_cos:.6} top1 naive={top_a} fa2={top_b} \
             code naive={} fa2={}",
            naive.code, fa2.code
        );
        let stable_h = bits_equal(&naive.hidden, &naive2.hidden);
        let stable_l = bits_equal(&naive.logits, &naive2.logits);
        eprintln!(
            "[ab] kv={kv_len} naive repeat: code={} hidden_bitwise={stable_h} \
             logits_bitwise={stable_l}",
            naive2.code
        );
    }
    Ok(())
}
