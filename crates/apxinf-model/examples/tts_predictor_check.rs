//! Code-predictor cross-check against a real HF dump.
//!
//! ```text
//! cargo run -p apxinf-model --features cuda --release --example tts_predictor_check -- \
//!     <checkpoint-dir> smoke <oracle-dir>
//! cargo run -p apxinf-model --features cuda --release --example tts_predictor_check -- \
//!     <checkpoint-dir> frames <bins-dir>
//! ```
//!
//! `smoke` reads a 3-frame anchor that is independent of this talker build
//! (`hidden_rows.bf16` 3 x 2048 bf16, `first_codes.i32` 3, `ref_codes.i32`
//! 3 x 15) and requires every one of the 45 predicted codes to match.
//!
//! `parity` reads the same anchor but reports, per frame, the three paths
//! side by side: the first call (graph capture, whose prepare traversal runs
//! the frame for real), a replay of the captured graph, and the eager body.
//! Eager takes the rope table the capture published; the capture call always
//! runs first.
//!
//! `margins` reads the same anchor and, per frame and group, prints the code
//! this build picks, the reference code, the top-1/top-2 logits and the
//! reference code's logit value, so a mismatch can be told apart from a
//! reference code that sits inside the bf16 tie band. Eager path only.
//!
//! `frames` aligns the talker first: prefill yields frame 0's normed hidden
//! row and greedy code, then 47 teacher-forced steps yield frames 1..47.
//! Each frame's hidden row and talker code feed the predictor, whose 15
//! codes are compared with columns 1..15 of `codes_all.i32` (48 x 16).
//! Talker codes are checked against `codes_col0.i32` per frame; a mismatch
//! stops the run at that frame, unless the reference logits row
//! (`ref_logits.f32`, top-1 == top-2 in f32) is an exact tie — the dump
//! itself drifts on such rows across machines — in which case the frame is
//! reported as excluded from the predictor gate and alignment continues.
//!
//! `--dump <path>` writes this run's `[48, 16]` frame-major little-endian
//! i32 codes (column 0 = the talker code, columns 1..15 = the predictor's).
//! Excluded frames still run the predictor so the dump is complete; they
//! stay out of the mismatch count.

use std::path::Path;

use apxinf_core::{Shape, Tensor};
use apxinf_cuda_new::transfers;
use apxinf_model::cuda_qwen3_tts::decoder::DecoderStages;
use apxinf_model::cuda_qwen3_tts::model::Qwen3TtsModel;
use half::bf16;

const TXT_HIDDEN: usize = 2048;
const CODEC_VOCAB: usize = 3072;
const PREFILL_TOKENS: usize = 114;
const FRAMES: usize = 48;
const GROUPS: usize = 15;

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

fn read_f32(path: &str) -> Vec<f32> {
    let raw = std::fs::read(path).unwrap_or_else(|e| panic!("{path}: {e}"));
    raw.chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn hidden_row(bits: &[u16], row: usize) -> Vec<bf16> {
    bits[row * TXT_HIDDEN..(row + 1) * TXT_HIDDEN]
        .iter()
        .map(|b| bf16::from_bits(*b))
        .collect()
}

/// Top-1 minus top-2 of one logits row; exactly 0.0 means a true tie.
fn top_gap(row: &[f32]) -> f32 {
    let mut best = f32::NEG_INFINITY;
    let mut best_index = 0usize;
    for (index, value) in row.iter().enumerate() {
        if *value > best {
            best = *value;
            best_index = index;
        }
    }
    let mut second = f32::NEG_INFINITY;
    for (index, value) in row.iter().enumerate() {
        if index != best_index && *value > second {
            second = *value;
        }
    }
    if second == f32::NEG_INFINITY {
        0.0
    } else {
        best - second
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    let checkpoint = args
        .get(1)
        .filter(|arg| !arg.starts_with("--"))
        .expect("usage: tts_predictor_check <checkpoint-dir> smoke|parity|frames <dir>");
    let mode = args
        .get(2)
        .filter(|arg| !arg.starts_with("--"))
        .expect("usage: tts_predictor_check <checkpoint-dir> smoke|parity|frames <dir>");
    let dir = args
        .get(3)
        .filter(|arg| !arg.starts_with("--"))
        .expect("usage: tts_predictor_check <checkpoint-dir> smoke|parity|frames <dir>");

    let dump = args
        .iter()
        .position(|arg| arg == "--dump")
        .and_then(|index| args.get(index + 1))
        .cloned();

    let model = Qwen3TtsModel::load(Path::new(checkpoint), 0, true)?;
    match mode.as_str() {
        "smoke" => smoke(&model, dir)?,
        "parity" => parity(&model, dir)?,
        "margins" => margins(&model, dir)?,
        "frames" => frames(&model, dir, dump.as_deref())?,
        other => return Err(format!("unknown mode {other}").into()),
    }
    Ok(())
}

fn smoke(model: &Qwen3TtsModel, dir: &str) -> Result<(), Box<dyn std::error::Error>> {
    const SMOKE_FRAMES: usize = 3;
    let bits = read_bits(&format!("{dir}/hidden_rows.bf16"));
    assert_eq!(
        bits.len(),
        SMOKE_FRAMES * TXT_HIDDEN,
        "hidden_rows.bf16 size"
    );
    let first = read_i32(&format!("{dir}/first_codes.i32"));
    assert_eq!(first.len(), SMOKE_FRAMES, "first_codes.i32 size");
    let reference = read_i32(&format!("{dir}/ref_codes.i32"));
    assert_eq!(reference.len(), SMOKE_FRAMES * GROUPS, "ref_codes.i32 size");

    let mut bad = 0usize;
    for frame in 0..SMOKE_FRAMES {
        let row = hidden_row(&bits, frame);
        let codes = model.predictor_step(&row, first[frame])?;
        for group in 0..GROUPS {
            let expected = reference[frame * GROUPS + group];
            if codes[group] != expected {
                bad += 1;
                eprintln!(
                    "[cp-smoke] frame {frame} group {group}: ours={} ref={expected}",
                    codes[group]
                );
            }
        }
        eprintln!(
            "[cp-smoke] frame {frame} first_code={} codes={codes:?}",
            first[frame]
        );
    }
    if bad != 0 {
        return Err(format!("{bad} code(s) of {SMOKE_FRAMES}x{GROUPS} differ").into());
    }
    eprintln!("[cp-smoke] PASS: {SMOKE_FRAMES} frames x {GROUPS} codes bit-identical");
    Ok(())
}

/// Report one path's 15 codes against the anchor row, group by group.
fn report(label: &str, codes: &[i32], expected: &[i32]) {
    let bad = (0..GROUPS).filter(|g| codes[*g] != expected[*g]).count();
    eprintln!(
        "[cp-parity] {label:<16} {bad}/{} differ codes={codes:?}",
        GROUPS
    );
    for group in 0..GROUPS {
        if codes[group] != expected[group] {
            eprintln!(
                "[cp-parity]   {label} group {group}: ours={} ref={}",
                codes[group], expected[group]
            );
        }
    }
}

/// The same 3-frame anchor through the capture run, a replay and the eager
/// body, per frame.
fn parity(model: &Qwen3TtsModel, dir: &str) -> Result<(), Box<dyn std::error::Error>> {
    const SMOKE_FRAMES: usize = 3;
    let bits = read_bits(&format!("{dir}/hidden_rows.bf16"));
    assert_eq!(bits.len(), SMOKE_FRAMES * TXT_HIDDEN, "hidden_rows.bf16 size");
    let first = read_i32(&format!("{dir}/first_codes.i32"));
    assert_eq!(first.len(), SMOKE_FRAMES, "first_codes.i32 size");
    let reference = read_i32(&format!("{dir}/ref_codes.i32"));
    assert_eq!(reference.len(), SMOKE_FRAMES * GROUPS, "ref_codes.i32 size");
    let expected = |frame: usize| reference[frame * GROUPS..(frame + 1) * GROUPS].to_vec();

    let capture = model.predictor_step(&hidden_row(&bits, 0), first[0])?;
    let replay = model.predictor_step(&hidden_row(&bits, 0), first[0])?;
    let (eager, segments) = model.predictor_profile(&hidden_row(&bits, 0), first[0])?;
    report("frame 0 capture", &capture, &expected(0));
    report("frame 0 replay", &replay, &expected(0));
    report("frame 0 eager", &eager, &expected(0));
    eprintln!("[cp-parity] eager segments {segments:?}");

    for frame in 1..SMOKE_FRAMES {
        let replay = model.predictor_step(&hidden_row(&bits, frame), first[frame])?;
        let (eager, _) = model.predictor_profile(&hidden_row(&bits, frame), first[frame])?;
        report(&format!("frame {frame} replay"), &replay, &expected(frame));
        report(&format!("frame {frame} eager"), &eager, &expected(frame));
    }
    Ok(())
}

fn margins(model: &Qwen3TtsModel, dir: &str) -> Result<(), Box<dyn std::error::Error>> {
    const SMOKE_FRAMES: usize = 3;
    let bits = read_bits(&format!("{dir}/hidden_rows.bf16"));
    assert_eq!(bits.len(), SMOKE_FRAMES * TXT_HIDDEN, "hidden_rows.bf16 size");
    let first = read_i32(&format!("{dir}/first_codes.i32"));
    assert_eq!(first.len(), SMOKE_FRAMES, "first_codes.i32 size");
    let reference = read_i32(&format!("{dir}/ref_codes.i32"));
    assert_eq!(reference.len(), SMOKE_FRAMES * GROUPS, "ref_codes.i32 size");
    let mut mismatched = 0usize;
    let mut outside = 0usize;
    for frame in 0..SMOKE_FRAMES {
        let expected = &reference[frame * GROUPS..(frame + 1) * GROUPS];
        let row = hidden_row(&bits, frame);
        let steps = model.predictor_step_margins(&row, first[frame], expected)?;
        for (group, step) in steps.iter().enumerate() {
            let (device, top1, top1_val, top2, ref_val, device_val, ties) = *step;
            let ok = device == expected[group];
            if !ok {
                mismatched += 1;
                if ref_val < top2 {
                    outside += 1;
                }
            }
            eprintln!(
                "[cp-margins] frame {frame} group {group:>2} ours={device:>4} ref={:>4} ok={ok} top1={top1:>4} top1_val={top1_val:.6} top2={top2:.6} ref_val={ref_val:.6} gap={:.3e} ref_gap={:.3e} ties={ties} device_val={device_val:.6}",
                expected[group],
                top1_val - top2,
                top1_val - ref_val,
            );
        }
    }
    eprintln!(
        "[cp-margins] mismatches {mismatched}/{}, of which ref below top2: {outside}",
        SMOKE_FRAMES * GROUPS
    );
    Ok(())
}

fn frames(
    model: &Qwen3TtsModel,
    bins: &str,
    dump: Option<&str>,
) -> Result<(), Box<dyn std::error::Error>> {
    let prefill = read_bits(&format!("{bins}/prefill_embeds.bf16"));
    assert_eq!(prefill.len(), PREFILL_TOKENS * TXT_HIDDEN, "prefill size");
    let steps = read_bits(&format!("{bins}/step_embeds.bf16"));
    assert_eq!(steps.len(), FRAMES * TXT_HIDDEN, "step_embeds size");
    let col0 = read_i32(&format!("{bins}/codes_col0.i32"));
    assert_eq!(col0.len(), FRAMES, "codes_col0 size");
    let all = read_i32(&format!("{bins}/codes_all.i32"));
    assert_eq!(all.len(), FRAMES * (GROUPS + 1), "codes_all size");
    let ref_logits = read_f32(&format!("{bins}/ref_logits.f32"));
    assert_eq!(
        ref_logits.len(),
        (FRAMES + 1) * CODEC_VOCAB,
        "ref_logits size"
    );

    let flat: Vec<bf16> = prefill.iter().map(|b| bf16::from_bits(*b)).collect();
    let embeds = Tensor::from_bf16(Shape::new(vec![PREFILL_TOKENS, TXT_HIDDEN]), &flat)?;
    let embeds_dev = transfers::to_cuda(&embeds, 0)?;
    let mut stages = DecoderStages::new();
    let first = model.prefill(&embeds_dev, Some(&mut stages))?;

    let mut talker_codes: Vec<i32> = Vec::with_capacity(FRAMES);
    let mut hiddens: Vec<Vec<bf16>> = Vec::with_capacity(FRAMES);
    let mut our_gaps: Vec<f32> = Vec::with_capacity(FRAMES);
    {
        let final_norm = stages.final_norm.as_ref().ok_or("prefill: no final_norm")?;
        let host = transfers::to_cpu(final_norm)?;
        let normed = host.as_bf16()?;
        let cols = final_norm.shape().dims()[1];
        hiddens.push(normed[(PREFILL_TOKENS - 1) * cols..PREFILL_TOKENS * cols].to_vec());
        let logits = stages.logits.as_ref().ok_or("prefill: no logits")?;
        let host = transfers::to_cpu(logits)?;
        let row: Vec<f32> = host.as_bf16()?.iter().map(|v| v.to_f32()).collect();
        our_gaps.push(top_gap(&row));
        talker_codes.push(first);
    }
    for frame in 0..FRAMES - 1 {
        let input = hidden_row(&steps, frame);
        let (code, hidden, logits) = model.decode_step_probe(&input, PREFILL_TOKENS + frame)?;
        let row: Vec<f32> = logits.iter().map(|v| v.to_f32()).collect();
        our_gaps.push(top_gap(&row));
        talker_codes.push(code);
        hiddens.push(hidden);
    }

    let mut excluded: Vec<usize> = Vec::new();
    for frame in 0..FRAMES {
        if talker_codes[frame] == col0[frame] {
            continue;
        }
        let reference = &ref_logits[frame * CODEC_VOCAB..(frame + 1) * CODEC_VOCAB];
        let ref_gap = top_gap(reference);
        if ref_gap == 0.0 {
            excluded.push(frame);
            eprintln!(
                "[cp-frames] talker code frame {frame}: ours={} ref={} our_gap={:.3e} ref_gap={ref_gap:.3e} -- reference top-1 tie, frame excluded from the predictor gate",
                talker_codes[frame], col0[frame], our_gaps[frame]
            );
            continue;
        }
        return Err(format!(
            "talker first code mismatch at frame {frame}: ours={} ref={} our_gap={:.3e} ref_gap={ref_gap:.3e} -- stopping before the predictor pass",
            talker_codes[frame], col0[frame], our_gaps[frame]
        )
        .into());
    }
    eprintln!(
        "[cp-frames] talker codes {}/{} match, excluded {excluded:?}",
        FRAMES - excluded.len(),
        FRAMES
    );

    let mut bad = 0usize;
    let mut compared = 0usize;
    let mut dumped = vec![0i32; FRAMES * (GROUPS + 1)];
    for frame in 0..FRAMES {
        let codes = model.predictor_step(&hiddens[frame], talker_codes[frame])?;
        dumped[frame * (GROUPS + 1)] = talker_codes[frame];
        dumped[frame * (GROUPS + 1) + 1..(frame + 1) * (GROUPS + 1)].copy_from_slice(&codes);
        if excluded.contains(&frame) {
            continue;
        }
        compared += 1;
        for group in 0..GROUPS {
            let expected = all[frame * (GROUPS + 1) + group + 1];
            if codes[group] != expected {
                bad += 1;
                eprintln!(
                    "[cp-frames] frame {frame} group {group}: ours={} ref={expected}",
                    codes[group]
                );
            }
        }
    }
    if let Some(path) = dump {
        let bytes: Vec<u8> = dumped.iter().flat_map(|v| v.to_le_bytes()).collect();
        std::fs::write(path, &bytes)?;
        eprintln!("[cp-frames] dumped {} codes -> {path}", dumped.len());
    }
    if bad != 0 {
        return Err(format!("{bad} predicted code(s) of {compared}x{GROUPS} differ").into());
    }
    eprintln!(
        "[cp-frames] PASS: {compared} frames x {GROUPS} codes identical; talker codes {}/{FRAMES} matched",
        FRAMES - excluded.len()
    );
    Ok(())
}
