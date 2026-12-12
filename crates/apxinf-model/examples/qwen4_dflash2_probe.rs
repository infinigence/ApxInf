//! Phase 0 / Phase 1 probe for Qwen4-35B-A3B-Dflash2.
//!
//! Subcommands:
//!   dump-taps <model_dir> <prompt_ids.json> <window> <max_new> <out_dir>
//!     Runs default lossless Qwen4Model greedy decode on <window> (e.g. e1k),
//!     checks exact parity against frozen `reference_ids`, and dumps both:
//!       - shifted taps  [20, 24, 28, 32, 36] (SGLang val+1 convention)
//!       - unshifted taps [19, 23, 27, 31, 35] (negative control)
//!     for empirical AL verification on CPU before full Metal integration.

use apxinf_mlx::Stream;
use apxinf_model::metal_qwen4::{Config, Qwen4Model};
use serde_json::Value;
use std::path::Path;
use std::time::Instant;

fn usage() -> ! {
    eprintln!(
        "usage:\n  qwen4_dflash2_probe dump-taps <model_dir> <prompt_ids.json> <window> <max_new> <out_dir>"
    );
    std::process::exit(2);
}

fn split_10_to_two_5(arr: &apxinf_mlx::Array, h: usize) -> apxinf_core::Result<(Vec<u8>, Vec<u8>)> {
    // Capture order is [19, 20, 23, 24, 27, 28, 31, 32, 35, 36]
    // unshifted = indices 0, 2, 4, 6, 8  (layers 19, 23, 27, 31, 35)
    // shifted   = indices 1, 3, 5, 7, 9  (layers 20, 24, 28, 32, 36)
    let mut unshifted = Vec::with_capacity(5);
    let mut shifted = Vec::with_capacity(5);
    for k in 0..5 {
        let u_start = (2 * k) * h;
        let s_start = (2 * k + 1) * h;
        unshifted.push(arr.slice_axis(2, u_start, u_start + h)?);
        shifted.push(arr.slice_axis(2, s_start, s_start + h)?);
    }
    let u_refs: Vec<&_> = unshifted.iter().collect();
    let s_refs: Vec<&_> = shifted.iter().collect();
    let u_cat = apxinf_mlx::Array::concat(&u_refs, 2)?.contiguous()?;
    let s_cat = apxinf_mlx::Array::concat(&s_refs, 2)?.contiguous()?;
    Ok((u_cat.to_bytes()?, s_cat.to_bytes()?))
}

fn cmd_dump_taps(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    if args.len() != 5 {
        usage();
    }
    let model_dir = Path::new(&args[0]);
    let prompt_json_path = Path::new(&args[1]);
    let window = &args[2];
    let max_new: usize = args[3].parse()?;
    let out_dir = Path::new(&args[4]);
    std::fs::create_dir_all(out_dir)?;

    let frozen: Value = serde_json::from_str(&std::fs::read_to_string(prompt_json_path)?)?;
    let prompt_ids: Vec<u32> = frozen[window]["prompt_ids"]
        .as_array()
        .ok_or("missing prompt_ids")?
        .iter()
        .map(|v| v.as_u64().unwrap() as u32)
        .collect();
    let ref_ids: Vec<u32> = frozen[window]["reference_ids"]
        .as_array()
        .ok_or("missing reference_ids")?
        .iter()
        .map(|v| v.as_u64().unwrap() as u32)
        .collect();

    let t_load = Instant::now();
    let stream = Stream::metal(0)?;
    let cfg = Config::from_json(&std::fs::read_to_string(model_dir.join("config.json"))?)?;
    let h = cfg.text.hidden_size;
    let mut model = Qwen4Model::load(stream, model_dir, cfg)?;
    eprintln!("Loaded Qwen4Model lossless in {:.2}s", t_load.elapsed().as_secs_f64());

    // Capture both unshifted and shifted layers in a single pass!
    model.set_tap_layers(vec![19, 20, 23, 24, 27, 28, 31, 32, 35, 36], None)?;

    let t_pre = Instant::now();
    let first = model.step(&prompt_ids)?;
    let prefill_taps = model
        .take_captured_taps()?
        .ok_or("missing prefill taps")?;
    eprintln!(
        "Prefill {} tokens in {:.3}s -> first_tok={} (ref={}), taps shape={:?}",
        prompt_ids.len(),
        t_pre.elapsed().as_secs_f64(),
        first,
        ref_ids[0],
        prefill_taps.shape()
    );
    let (u_pre_bytes, s_pre_bytes) = split_10_to_two_5(&prefill_taps, h)?;
    let u_pre_name = format!("taps_{window}_unshifted_prefill.bin");
    let s_pre_name = format!("taps_{window}_shifted_prefill.bin");
    std::fs::write(out_dir.join(&u_pre_name), &u_pre_bytes)?;
    std::fs::write(out_dir.join(&s_pre_name), &s_pre_bytes)?;

    let mut greedy_tokens = Vec::with_capacity(max_new);
    greedy_tokens.push(first);
    let mut decode_tap_chunks = Vec::with_capacity(max_new.saturating_sub(1));
    let t_dec = Instant::now();
    for _ in 1..max_new {
        let prev = *greedy_tokens.last().unwrap();
        let next = model.step(&[prev])?;
        let tap = model
            .take_captured_taps()?
            .ok_or("missing decode tap")?;
        decode_tap_chunks.push(tap);
        greedy_tokens.push(next);
    }
    let dec_s = t_dec.elapsed().as_secs_f64();
    let matches = greedy_tokens
        .iter()
        .zip(ref_ids.iter())
        .filter(|(a, b)| a == b)
        .count();
    let first_diff = greedy_tokens
        .iter()
        .zip(ref_ids.iter())
        .position(|(a, b)| a != b);
    eprintln!(
        "Decoded {} tokens in {:.3}s ({:.2} ms/tok): parity={}/{} first_diff={:?}",
        greedy_tokens.len() - 1,
        dec_s,
        dec_s * 1000.0 / (greedy_tokens.len() - 1) as f64,
        matches,
        max_new.min(ref_ids.len()),
        first_diff
    );

    let refs: Vec<&_> = decode_tap_chunks.iter().collect();
    let dec_all = apxinf_mlx::Array::concat(&refs, 1)?;
    let (u_dec_bytes, s_dec_bytes) = split_10_to_two_5(&dec_all, h)?;
    let u_dec_name = format!("taps_{window}_unshifted_decode.bin");
    let s_dec_name = format!("taps_{window}_shifted_decode.bin");
    std::fs::write(out_dir.join(&u_dec_name), &u_dec_bytes)?;
    std::fs::write(out_dir.join(&s_dec_name), &s_dec_bytes)?;

    let meta = serde_json::json!({
        "window": window,
        "prompt_len": prompt_ids.len(),
        "decode_steps": decode_tap_chunks.len(),
        "max_new": max_new,
        "parity_matches": matches,
        "parity_total": max_new.min(ref_ids.len()),
        "first_diff": first_diff,
        "greedy_tokens": greedy_tokens,
        "shifted_layers": [20, 24, 28, 32, 36],
        "unshifted_layers": [19, 23, 27, 31, 35],
        "shifted_prefill_bin": s_pre_name,
        "shifted_decode_bin": s_dec_name,
        "unshifted_prefill_bin": u_pre_name,
        "unshifted_decode_bin": u_dec_name,
    });
    let meta_path = out_dir.join(format!("taps_{window}_meta.json"));
    std::fs::write(&meta_path, serde_json::to_string_pretty(&meta)?)?;
    eprintln!("Wrote {}", meta_path.display());
    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() {
        usage();
    }
    match args[0].as_str() {
        "dump-taps" => cmd_dump_taps(&args[1..]),
        _ => usage(),
    }
}
