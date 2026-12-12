//! Phase 0 / Phase 1 probe for Qwen4-35B-A3B-Dflash2.
//!
//! Subcommands:
//!   dump-taps <model_dir> <prompt_ids.json> <window> <max_new> <out_dir>
//!     Runs default lossless Qwen4Model greedy decode on <window> (e.g. e1k),
//!     checks exact parity against frozen `reference_ids`, and dumps both:
//!       - shifted taps  [20, 24, 28, 32, 36] (SGLang val+1 convention)
//!       - unshifted taps [19, 23, 27, 31, 35] (negative control)
//!     for empirical AL verification on CPU before full Metal integration.
//!
//!   baseline <model_dir> <prompt_ids.json> <windows_csv> <max_new> <rounds> <out_json>
//!     Verifies default no-draft, no-taps Qwen4Model bit-exact parity against
//!     frozen `reference_ids` (e.g. e1k,e4k,e16k -> 384/384) and measures
//!     min/median/max TTFT, decode ms/tok, tok/s, MLX peak memory, RSS, and swap.

use apxinf_mlx::{Array, MlxDType, Stream};
use apxinf_model::metal_qwen4::{Config, DFlash2Draft, Qwen4Model};
use serde_json::Value;
use std::path::Path;
use std::process::Command;
use std::time::Instant;

fn usage() -> ! {
    eprintln!(
        "usage:\n  \
         qwen4_dflash2_probe dump-taps <model_dir> <prompt_ids.json> <window> <max_new> <out_dir>\n  \
         qwen4_dflash2_probe baseline <model_dir> <prompt_ids.json> <windows_csv> <max_new> <rounds> <out_json>\n  \
         qwen4_dflash2_probe golden-check <model_dir> <draft_dir> <golden_dir>\n  \
         qwen4_dflash2_probe dflash2-bench <model_dir> <draft_dir> <prompt_ids.json> <window> <max_new> <rounds> <out_json>"
    );
    std::process::exit(2);
}

fn current_rss_bytes() -> Option<u64> {
    let pid = std::process::id().to_string();
    let out = Command::new("ps")
        .args(["-o", "rss=", "-p", &pid])
        .output()
        .ok()?;
    let kb: u64 = String::from_utf8_lossy(&out.stdout).trim().parse().ok()?;
    Some(kb * 1024)
}

fn swap_usage_string() -> String {
    Command::new("sysctl")
        .args(["-n", "vm.swapusage"])
        .output()
        .ok()
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .unwrap_or_else(|| "unknown".into())
}

fn min_median_max(vals: &[f64]) -> (f64, f64, f64) {
    let mut s = vals.to_vec();
    s.sort_by(|a, b| a.total_cmp(b));
    let n = s.len();
    let median = if n % 2 == 1 {
        s[n / 2]
    } else {
        0.5 * (s[n / 2 - 1] + s[n / 2])
    };
    (s[0], median, s[n - 1])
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

fn cmd_baseline(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    if args.len() != 6 {
        usage();
    }
    let model_dir = Path::new(&args[0]);
    let prompt_json_path = Path::new(&args[1]);
    let windows: Vec<String> = args[2]
        .split(',')
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .collect();
    let max_new: usize = args[3].parse()?;
    let rounds: usize = args[4].parse()?;
    let out_json_path = Path::new(&args[5]);
    if windows.is_empty() || max_new < 2 || rounds == 0 {
        return Err("invalid windows/max_new/rounds".into());
    }
    if let Some(parent) = out_json_path.parent() {
        std::fs::create_dir_all(parent)?;
    }

    let quant_mode = std::env::var("QWEN4_DENSE_QUANT").unwrap_or_else(|_| "lossless".into());
    let frozen: Value = serde_json::from_str(&std::fs::read_to_string(prompt_json_path)?)?;

    let swap_init = swap_usage_string();
    let t_load = Instant::now();
    let stream = Stream::metal(0)?;
    let cfg = Config::from_json(&std::fs::read_to_string(model_dir.join("config.json"))?)?;
    let mut model = Qwen4Model::load(stream, model_dir, cfg)?;
    let load_s = t_load.elapsed().as_secs_f64();
    eprintln!(
        "Loaded Qwen4Model (mode={quant_mode}, no-draft, no-taps) in {load_s:.2}s | swap: {swap_init}"
    );

    // Untimed short warmup on the first window to compile Metal pipelines.
    {
        let w0 = &windows[0];
        let prompt_ids: Vec<u32> = frozen[w0]["prompt_ids"]
            .as_array()
            .ok_or("missing prompt_ids")?
            .iter()
            .map(|v| v.as_u64().unwrap() as u32)
            .collect();
        model.reset();
        let mut tok = model.step(&prompt_ids)?;
        for _ in 0..8 {
            tok = model.step(&[tok])?;
        }
        model.reset();
        apxinf_mlx::clear_cache()?;
    }

    let mut total_matches = 0usize;
    let mut total_expected = 0usize;
    let mut window_reports = Vec::new();

    for window in &windows {
        let prompt_ids: Vec<u32> = frozen[window]["prompt_ids"]
            .as_array()
            .ok_or_else(|| format!("missing prompt_ids for {window}"))?
            .iter()
            .map(|v| v.as_u64().unwrap() as u32)
            .collect();
        let ref_ids: Vec<u32> = frozen[window]["reference_ids"]
            .as_array()
            .ok_or_else(|| format!("missing reference_ids for {window}"))?
            .iter()
            .map(|v| v.as_u64().unwrap() as u32)
            .collect();
        let check_len = max_new.min(ref_ids.len());

        let mut ttft_vals = Vec::with_capacity(rounds);
        let mut ms_per_tok_vals = Vec::with_capacity(rounds);
        let mut tok_per_s_vals = Vec::with_capacity(rounds);
        let mut round_entries = Vec::with_capacity(rounds);
        let mut window_peak_mlx_bytes = 0usize;
        let mut window_peak_rss_bytes = 0u64;
        let mut all_rounds_exact = true;
        let mut last_matches = 0usize;
        let mut last_first_diff: Option<usize> = None;

        for r in 0..rounds {
            model.reset();
            apxinf_mlx::clear_cache()?;
            apxinf_mlx::reset_peak_memory()?;
            let swap_before = swap_usage_string();

            let t_pre = Instant::now();
            let first = model.step(&prompt_ids)?;
            let ttft_ms = t_pre.elapsed().as_secs_f64() * 1000.0;

            let mut gen = Vec::with_capacity(max_new);
            gen.push(first);
            let t_dec = Instant::now();
            for _ in 1..max_new {
                let prev = *gen.last().unwrap();
                let next = model.step(&[prev])?;
                gen.push(next);
            }
            let decode_ms = t_dec.elapsed().as_secs_f64() * 1000.0;
            let decode_steps = max_new - 1;
            let ms_per_tok = decode_ms / decode_steps as f64;
            let tok_per_s = (decode_steps as f64) / (decode_ms / 1000.0);

            let matches = gen
                .iter()
                .zip(ref_ids.iter())
                .take(check_len)
                .filter(|(a, b)| a == b)
                .count();
            let first_diff = gen
                .iter()
                .zip(ref_ids.iter())
                .take(check_len)
                .position(|(a, b)| a != b);
            if matches != check_len {
                all_rounds_exact = false;
            }
            last_matches = matches;
            last_first_diff = first_diff;

            let mem = apxinf_mlx::memory_stats()?;
            let rss = current_rss_bytes().unwrap_or(0);
            let swap_after = swap_usage_string();
            window_peak_mlx_bytes = window_peak_mlx_bytes.max(mem.peak_bytes);
            window_peak_rss_bytes = window_peak_rss_bytes.max(rss);

            ttft_vals.push(ttft_ms);
            ms_per_tok_vals.push(ms_per_tok);
            tok_per_s_vals.push(tok_per_s);

            eprintln!(
                "[{window} r{}/{}] prompt={} decode={} | TTFT={:.1}ms decode={:.3}ms/tok ({:.2} tok/s) | parity={}/{} first_diff={:?} | mlx_peak={:.2}GB rss={:.2}GB",
                r + 1,
                rounds,
                prompt_ids.len(),
                decode_steps,
                ttft_ms,
                ms_per_tok,
                tok_per_s,
                matches,
                check_len,
                first_diff,
                mem.peak_bytes as f64 / 1e9,
                rss as f64 / 1e9,
            );

            round_entries.push(serde_json::json!({
                "round": r + 1,
                "ttft_ms": ttft_ms,
                "decode_ms": decode_ms,
                "decode_steps": decode_steps,
                "ms_per_tok": ms_per_tok,
                "tok_per_s": tok_per_s,
                "parity_matches": matches,
                "parity_total": check_len,
                "first_diff": first_diff,
                "mlx_peak_bytes": mem.peak_bytes,
                "mlx_active_bytes": mem.active_bytes,
                "mlx_cache_bytes": mem.cache_bytes,
                "rss_bytes": rss,
                "swap_before": swap_before,
                "swap_after": swap_after,
            }));
        }

        total_matches += last_matches;
        total_expected += check_len;

        let (ttft_min, ttft_med, ttft_max) = min_median_max(&ttft_vals);
        let (ms_min, ms_med, ms_max) = min_median_max(&ms_per_tok_vals);
        let (tps_min, tps_med, tps_max) = min_median_max(&tok_per_s_vals);

        window_reports.push(serde_json::json!({
            "window": window,
            "prompt_len": prompt_ids.len(),
            "max_new": max_new,
            "decode_steps": max_new - 1,
            "rounds": rounds,
            "all_rounds_exact": all_rounds_exact,
            "parity_matches": last_matches,
            "parity_total": check_len,
            "first_diff": last_first_diff,
            "ttft_ms": { "min": ttft_min, "median": ttft_med, "max": ttft_max },
            "ms_per_tok": { "min": ms_min, "median": ms_med, "max": ms_max },
            "tok_per_s": { "min": tps_min, "median": tps_med, "max": tps_max },
            "peak_mlx_bytes": window_peak_mlx_bytes,
            "peak_rss_bytes": window_peak_rss_bytes,
            "round_details": round_entries,
        }));
    }

    let report = serde_json::json!({
        "mode": quant_mode,
        "draft": "none",
        "tap_layers": [],
        "load_s": load_s,
        "swap_init": swap_init,
        "swap_end": swap_usage_string(),
        "total_parity_matches": total_matches,
        "total_parity_expected": total_expected,
        "windows": window_reports,
    });
    std::fs::write(out_json_path, serde_json::to_string_pretty(&report)?)?;
    eprintln!(
        "TOTAL PARITY: {total_matches}/{total_expected} | wrote {}",
        out_json_path.display()
    );
    Ok(())
}

fn cmd_golden_check(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    if args.len() != 3 {
        usage();
    }
    let model_dir = Path::new(&args[0]);
    let draft_dir = Path::new(&args[1]);
    let golden_dir = Path::new(&args[2]);

    let golden: Value =
        serde_json::from_str(&std::fs::read_to_string(golden_dir.join("golden_cpu_ref.json"))?)?;
    let anchor_id = golden["anchor_id"].as_u64().ok_or("missing anchor_id")? as u32;
    let ctx_len = golden["ctx_len"].as_u64().ok_or("missing ctx_len")? as usize;
    let block_pos = golden["block_pos"].as_u64().ok_or("missing block_pos")? as usize;
    let exp_sel: Vec<u32> = golden["proposals_selector"]
        .as_array()
        .ok_or("missing proposals_selector")?
        .iter()
        .map(|v| v.as_u64().unwrap() as u32)
        .collect();
    let exp_unary: Vec<u32> = golden["proposals_unary"]
        .as_array()
        .ok_or("missing proposals_unary")?
        .iter()
        .map(|v| v.as_u64().unwrap() as u32)
        .collect();

    let ctx_bytes = std::fs::read(golden_dir.join("golden_ctx_bf16.bin"))?;
    let stream = Stream::metal(0)?;
    let cfg = Config::from_json(&std::fs::read_to_string(model_dir.join("config.json"))?)?;
    let target = Qwen4Model::load(stream.clone(), model_dir, cfg)?;
    let mut draft = DFlash2Draft::load(stream.clone(), draft_dir)?;

    let ctx_arr = Array::from_bytes(&stream, &[1, ctx_len, 10240], MlxDType::BF16, &ctx_bytes)?;
    draft.append_target_taps(&ctx_arr, 0)?;

    let got_sel = draft.propose(&target, anchor_id, block_pos, true)?;
    let got_unary = draft.propose(&target, anchor_id, block_pos, false)?;

    eprintln!("Golden selector expected: {exp_sel:?}");
    eprintln!("Golden selector got:      {got_sel:?}");
    eprintln!("Golden unary    expected: {exp_unary:?}");
    eprintln!("Golden unary    got:      {got_unary:?}");

    if got_sel != exp_sel || got_unary != exp_unary {
        return Err("DFlash2 Metal golden check MISMATCH vs CPU ref".into());
    }
    eprintln!("GOLDEN CHECK PASS: Metal DFlash2 proposals match CPU reference 100%");
    Ok(())
}

fn cmd_dflash2_bench(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    if args.len() != 7 {
        usage();
    }
    let model_dir = Path::new(&args[0]);
    let draft_dir = Path::new(&args[1]);
    let prompt_json_path = Path::new(&args[2]);
    let window = &args[3];
    let max_new: usize = args[4].parse()?;
    let rounds: usize = args[5].parse()?;
    let out_json_path = Path::new(&args[6]);
    if max_new < 2 || rounds == 0 {
        return Err("invalid max_new/rounds".into());
    }
    if let Some(parent) = out_json_path.parent() {
        std::fs::create_dir_all(parent)?;
    }

    let quant_mode = std::env::var("QWEN4_DENSE_QUANT").unwrap_or_else(|_| "lossless".into());
    let frozen: Value = serde_json::from_str(&std::fs::read_to_string(prompt_json_path)?)?;
    let prompt_ids: Vec<u32> = frozen[window]["prompt_ids"]
        .as_array()
        .ok_or_else(|| format!("missing prompt_ids for {window}"))?
        .iter()
        .map(|v| v.as_u64().unwrap() as u32)
        .collect();
    let ref_ids: Vec<u32> = frozen[window]["reference_ids"]
        .as_array()
        .ok_or_else(|| format!("missing reference_ids for {window}"))?
        .iter()
        .map(|v| v.as_u64().unwrap() as u32)
        .collect();
    let check_len = max_new.min(ref_ids.len());

    let swap_init = swap_usage_string();
    let t_load = Instant::now();
    let stream = Stream::metal(0)?;
    let cfg = Config::from_json(&std::fs::read_to_string(model_dir.join("config.json"))?)?;
    let mut target = Qwen4Model::load(stream.clone(), model_dir, cfg)?;
    let target_load_s = t_load.elapsed().as_secs_f64();

    let t_dload = Instant::now();
    let mut draft = DFlash2Draft::load(stream, draft_dir)?;
    let draft_load_s = t_dload.elapsed().as_secs_f64();
    eprintln!(
        "Loaded Qwen4Model (mode={quant_mode}) in {target_load_s:.2}s + DFlash2Draft in {draft_load_s:.2}s | swap: {swap_init}"
    );

    // Optional untimed golden check if golden_cpu_ref.json exists beside out_json.
    if let Some(parent) = out_json_path.parent() {
        let gjson = parent.join("golden_cpu_ref.json");
        let gbin = parent.join("golden_ctx_bf16.bin");
        if gjson.is_file() && gbin.is_file() {
            let golden: Value = serde_json::from_str(&std::fs::read_to_string(&gjson)?)?;
            let anchor_id = golden["anchor_id"].as_u64().unwrap() as u32;
            let ctx_len = golden["ctx_len"].as_u64().unwrap() as usize;
            let block_pos = golden["block_pos"].as_u64().unwrap() as usize;
            let exp_sel: Vec<u32> = golden["proposals_selector"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_u64().unwrap() as u32)
                .collect();
            let ctx_bytes = std::fs::read(&gbin)?;
            let ctx_arr = Array::from_bytes(
                target.stream(),
                &[1, ctx_len, 10240],
                MlxDType::BF16,
                &ctx_bytes,
            )?;
            draft.reset();
            draft.append_target_taps(&ctx_arr, 0)?;
            let got_sel = draft.propose(&target, anchor_id, block_pos, true)?;
            eprintln!(
                "Inline golden check: match={} (got={got_sel:?}, exp={exp_sel:?})",
                got_sel == exp_sel
            );
            draft.reset();
        }
    }

    // Untimed short warmup (16 tokens) to compile Metal pipelines (including row_states & draft).
    {
        let _ = draft.generate_greedy(&mut target, &prompt_ids, 16)?;
        target.reset();
        draft.reset();
        apxinf_mlx::clear_cache()?;
    }

    let mut ttft_vals = Vec::with_capacity(rounds);
    let mut ms_per_tok_vals = Vec::with_capacity(rounds);
    let mut tok_per_s_vals = Vec::with_capacity(rounds);
    let mut al_vals = Vec::with_capacity(rounds);
    let mut draft_ms_vals = Vec::with_capacity(rounds);
    let mut draft_ctx_ms_vals = Vec::with_capacity(rounds);
    let mut verify_ms_vals = Vec::with_capacity(rounds);
    let mut rollback_ms_vals = Vec::with_capacity(rounds);
    let mut round_entries = Vec::with_capacity(rounds);
    let mut peak_mlx_bytes = 0usize;
    let mut peak_rss_bytes = 0u64;
    let mut all_rounds_exact = true;

    for r in 0..rounds {
        target.reset();
        draft.reset();
        apxinf_mlx::clear_cache()?;
        apxinf_mlx::reset_peak_memory()?;
        let swap_before = swap_usage_string();

        let m = draft.generate_greedy(&mut target, &prompt_ids, max_new)?;
        let decode_steps = m.emitted_spec_tokens;
        let ms_per_tok = m.decode_wall_ms / decode_steps as f64;
        let tok_per_s = (decode_steps as f64) / (m.decode_wall_ms / 1000.0);

        let matches = m
            .generated_tokens
            .iter()
            .zip(ref_ids.iter())
            .take(check_len)
            .filter(|(a, b)| a == b)
            .count();
        let first_diff = m
            .generated_tokens
            .iter()
            .zip(ref_ids.iter())
            .take(check_len)
            .position(|(a, b)| a != b);
        if matches != check_len {
            all_rounds_exact = false;
        }

        let mem = apxinf_mlx::memory_stats()?;
        let rss = current_rss_bytes().unwrap_or(0);
        let swap_after = swap_usage_string();
        peak_mlx_bytes = peak_mlx_bytes.max(mem.peak_bytes);
        peak_rss_bytes = peak_rss_bytes.max(rss);

        ttft_vals.push(m.ttft_ms);
        ms_per_tok_vals.push(ms_per_tok);
        tok_per_s_vals.push(tok_per_s);
        al_vals.push(m.mean_al);
        draft_ms_vals.push(m.draft_ms);
        draft_ctx_ms_vals.push(m.draft_ctx_ms);
        verify_ms_vals.push(m.verify_ms);
        rollback_ms_vals.push(m.rollback_ms);

        eprintln!(
            "[dflash2 {window} r{}/{}] prompt={} decode={} steps={} AL={:.4} | TTFT={:.1}ms (+ctx {:.1}ms) | decode={:.3}ms/tok ({:.2} tok/s) | draft={:.1}ms ctx={:.1}ms verify={:.1}ms rollback={:.1}ms | parity={}/{} first_diff={:?} | mlx_peak={:.2}GB rss={:.2}GB",
            r + 1,
            rounds,
            prompt_ids.len(),
            decode_steps,
            m.steps,
            m.mean_al,
            m.ttft_ms,
            m.prefill_ctx_ms,
            ms_per_tok,
            tok_per_s,
            m.draft_ms,
            m.draft_ctx_ms,
            m.verify_ms,
            m.rollback_ms,
            matches,
            check_len,
            first_diff,
            mem.peak_bytes as f64 / 1e9,
            rss as f64 / 1e9,
        );

        round_entries.push(serde_json::json!({
            "round": r + 1,
            "ttft_ms": m.ttft_ms,
            "prefill_ctx_ms": m.prefill_ctx_ms,
            "decode_wall_ms": m.decode_wall_ms,
            "decode_steps": decode_steps,
            "ms_per_tok": ms_per_tok,
            "tok_per_s": tok_per_s,
            "spec_steps": m.steps,
            "accepted_proposals": m.accepted_proposals,
            "mean_al": m.mean_al,
            "accept_hist": m.accept_hist,
            "draft_ms": m.draft_ms,
            "draft_ctx_ms": m.draft_ctx_ms,
            "verify_ms": m.verify_ms,
            "rollback_ms": m.rollback_ms,
            "parity_matches": matches,
            "parity_total": check_len,
            "first_diff": first_diff,
            "mlx_peak_bytes": mem.peak_bytes,
            "mlx_active_bytes": mem.active_bytes,
            "mlx_cache_bytes": mem.cache_bytes,
            "rss_bytes": rss,
            "swap_before": swap_before,
            "swap_after": swap_after,
        }));
    }

    let (ttft_min, ttft_med, ttft_max) = min_median_max(&ttft_vals);
    let (ms_min, ms_med, ms_max) = min_median_max(&ms_per_tok_vals);
    let (tps_min, tps_med, tps_max) = min_median_max(&tok_per_s_vals);
    let (al_min, al_med, al_max) = min_median_max(&al_vals);
    let (d_min, d_med, d_max) = min_median_max(&draft_ms_vals);
    let (dc_min, dc_med, dc_max) = min_median_max(&draft_ctx_ms_vals);
    let (v_min, v_med, v_max) = min_median_max(&verify_ms_vals);
    let (rb_min, rb_med, rb_max) = min_median_max(&rollback_ms_vals);

    let report = serde_json::json!({
        "mode": quant_mode,
        "draft": "DFlash2",
        "tap_layers": draft.config().shifted_tap_layers(),
        "is_causal": draft.config().is_causal,
        "use_selector": true,
        "window": window,
        "prompt_len": prompt_ids.len(),
        "max_new": max_new,
        "decode_steps": max_new - 1,
        "rounds": rounds,
        "target_load_s": target_load_s,
        "draft_load_s": draft_load_s,
        "all_rounds_exact": all_rounds_exact,
        "ttft_ms": { "min": ttft_min, "median": ttft_med, "max": ttft_max },
        "ms_per_tok": { "min": ms_min, "median": ms_med, "max": ms_max },
        "tok_per_s": { "min": tps_min, "median": tps_med, "max": tps_max },
        "mean_al": { "min": al_min, "median": al_med, "max": al_max },
        "draft_ms": { "min": d_min, "median": d_med, "max": d_max },
        "draft_ctx_ms": { "min": dc_min, "median": dc_med, "max": dc_max },
        "verify_ms": { "min": v_min, "median": v_med, "max": v_max },
        "rollback_ms": { "min": rb_min, "median": rb_med, "max": rb_max },
        "peak_mlx_bytes": peak_mlx_bytes,
        "peak_rss_bytes": peak_rss_bytes,
        "swap_init": swap_init,
        "swap_end": swap_usage_string(),
        "round_details": round_entries,
    });
    std::fs::write(out_json_path, serde_json::to_string_pretty(&report)?)?;
    eprintln!("Wrote {}", out_json_path.display());
    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() {
        usage();
    }
    match args[0].as_str() {
        "dump-taps" => cmd_dump_taps(&args[1..]),
        "baseline" => cmd_baseline(&args[1..]),
        "golden-check" => cmd_golden_check(&args[1..]),
        "dflash2-bench" => cmd_dflash2_bench(&args[1..]),
        _ => usage(),
    }
}
