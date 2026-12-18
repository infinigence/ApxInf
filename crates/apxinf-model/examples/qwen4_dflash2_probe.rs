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
use apxinf_model::metal_qwen4::{Config, DFlash2Draft, DFlash2VerifyMode, Qwen4Model};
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
         qwen4_dflash2_probe dflash2-bench <model_dir> <draft_dir> <prompt_ids.json> <window> <max_new> <rounds> <out_json>\n  \
         qwen4_dflash2_probe verify-diag <model_dir> <prompt_ids.json> <window> <out_json>\n  \
         qwen4_dflash2_probe compare-b4 <model_dir> <draft_dir> <prompt_ids.json> <windows_csv> <max_new> <rounds> <out_json>\n  \
         qwen4_dflash2_probe dflash2-sweep <model_dir> <draft_dir> <prompt_ids.json> <window> <max_new> <rounds> <out_dir>"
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

fn top2_from_logits(logits: &Array) -> Result<(u32, f32, u32, f32), Box<dyn std::error::Error>> {
    let f32_arr = logits.cast(MlxDType::F32)?.contiguous()?;
    let bytes = f32_arr.to_bytes()?;
    let mut best1 = (0u32, f32::NEG_INFINITY);
    let mut best2 = (0u32, f32::NEG_INFINITY);
    for (idx, chunk) in bytes.chunks_exact(4).enumerate() {
        let v = f32::from_ne_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        if v > best1.1 {
            best2 = best1;
            best1 = (idx as u32, v);
        } else if v > best2.1 {
            best2 = (idx as u32, v);
        }
    }
    Ok((best1.0, best1.1, best2.0, best2.1))
}

fn diff_summary(gen: &[u32], ref_ids: &[u32]) -> (usize, Option<usize>, Vec<Value>) {
    let n = gen.len().min(ref_ids.len());
    let mut matches = 0usize;
    let mut first_diff = None;
    let mut diffs = Vec::new();
    for i in 0..n {
        if gen[i] == ref_ids[i] {
            matches += 1;
        } else {
            if first_diff.is_none() {
                first_diff = Some(i);
            }
            if diffs.len() < 20 {
                diffs.push(serde_json::json!({
                    "pos": i,
                    "got": gen[i],
                    "expected": ref_ids[i],
                }));
            }
        }
    }
    (matches, first_diff, diffs)
}

fn cmd_verify_diag(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    if args.len() != 4 {
        usage();
    }
    let model_dir = Path::new(&args[0]);
    let prompt_json_path = Path::new(&args[1]);
    let window = &args[2];
    let out_json_path = Path::new(&args[3]);
    if let Some(parent) = out_json_path.parent() {
        std::fs::create_dir_all(parent)?;
    }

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
    let max_new = 128usize.min(ref_ids.len());

    let swap_init = swap_usage_string();
    let t_load = Instant::now();
    let stream = Stream::metal(0)?;
    let cfg = Config::from_json(&std::fs::read_to_string(model_dir.join("config.json"))?)?;
    let mut model = Qwen4Model::load(stream, model_dir, cfg)?;
    let load_s = t_load.elapsed().as_secs_f64();
    eprintln!("Loaded Qwen4Model for verify-diag in {load_s:.2}s | swap: {swap_init}");

    // Test 0: M=1 forward_logits margins for tokens 1..=20
    let mut m1_margins = Vec::new();
    {
        model.reset();
        let first = model.step(&prompt_ids)?;
        eprintln!("[T0] prefill first={first} ref={}", ref_ids[0]);
        for i in 0..20.min(max_new - 1) {
            let logits = model.forward_logits(&[ref_ids[i]])?;
            let (id1, v1, id2, v2) = top2_from_logits(&logits)?;
            let margin = v1 - v2;
            let pos = i + 1;
            if pos <= 16 || margin < 0.5 || id1 != ref_ids[pos] {
                eprintln!(
                    "[T0] pos={pos:2} ref={} got={} match={} top1=({id1},{v1:.4}) top2=({id2},{v2:.4}) margin={margin:.4}",
                    ref_ids[pos],
                    id1,
                    id1 == ref_ids[pos]
                );
            }
            m1_margins.push(serde_json::json!({
                "pos": pos,
                "ref": ref_ids[pos],
                "top1_id": id1,
                "top1_logit": v1,
                "top2_id": id2,
                "top2_logit": v2,
                "margin": margin,
            }));
        }
    }

    // Test 1: M=1 verify_rows_greedy_with_taps + rollback(keep=1) across all 127 tokens
    let t1_res = {
        model.reset();
        let first = model.step(&prompt_ids)?;
        let mut gen = vec![first];
        for i in 0..(max_new - 1) {
            let (preds, _, cap) = model.verify_rows_greedy_with_taps(&[ref_ids[i]])?;
            model.rollback_rows(cap, 1)?;
            gen.push(preds[0]);
        }
        let (matches, first_diff, diffs) = diff_summary(&gen, &ref_ids[..max_new]);
        eprintln!("[T1] M=1 verify_rows: parity={matches}/{max_new} first_diff={first_diff:?}");
        serde_json::json!({
            "matches": matches,
            "total": max_new,
            "first_diff": first_diff,
            "diffs": diffs,
        })
    };

    // Test 2: M=2 verify_rows_greedy_with_taps([ref[i], 999]) + rollback(keep=1) every step
    let t2_res = {
        model.reset();
        let first = model.step(&prompt_ids)?;
        let mut gen = vec![first];
        for i in 0..(max_new - 1) {
            let (preds, _, cap) = model.verify_rows_greedy_with_taps(&[ref_ids[i], 999])?;
            model.rollback_rows(cap, 1)?;
            gen.push(preds[0]);
        }
        let (matches, first_diff, diffs) = diff_summary(&gen, &ref_ids[..max_new]);
        eprintln!("[T2] M=2 verify_rows + rollback(1): parity={matches}/{max_new} first_diff={first_diff:?} diffs={diffs:?}");
        serde_json::json!({
            "matches": matches,
            "total": max_new,
            "first_diff": first_diff,
            "diffs": diffs,
        })
    };

    // Test 3: M=8 verify_rows_greedy_with_taps NO rollback (teacher-forced 8-token chunks of ref_ids)
    let t3_res = {
        model.reset();
        let first = model.step(&prompt_ids)?;
        let mut gen = vec![first];
        let mut pos = 0usize;
        while pos < max_new - 1 {
            let end = (pos + 8).min(max_new - 1);
            let chunk = &ref_ids[pos..end];
            let (preds, _, cap) = model.verify_rows_greedy_with_taps(chunk)?;
            model.rollback_rows(cap, chunk.len())?;
            gen.extend_from_slice(&preds);
            pos = end;
        }
        let (matches, first_diff, diffs) = diff_summary(&gen, &ref_ids[..max_new]);
        eprintln!("[T3] M=8 verify_rows NO rollback: parity={matches}/{max_new} first_diff={first_diff:?} diffs={diffs:?}");
        serde_json::json!({
            "matches": matches,
            "total": max_new,
            "first_diff": first_diff,
            "diffs": diffs,
        })
    };

    // Test 4: M=8 verify_rows_greedy_with_taps WITH rollback(keep=3) every step (padded with 999)
    let t4_res = {
        model.reset();
        let first = model.step(&prompt_ids)?;
        let mut gen = vec![first];
        let mut pos = 0usize;
        while pos < max_new - 1 {
            let k = 3usize.min((max_new - 1) - pos);
            let mut batch = Vec::with_capacity(8);
            batch.extend_from_slice(&ref_ids[pos..pos + k]);
            batch.resize(8, 999);
            let (preds, _, cap) = model.verify_rows_greedy_with_taps(&batch)?;
            model.rollback_rows(cap, k)?;
            gen.extend_from_slice(&preds[..k]);
            pos += k;
        }
        let (matches, first_diff, diffs) = diff_summary(&gen, &ref_ids[..max_new]);
        eprintln!("[T4] M=8 verify_rows + rollback(3): parity={matches}/{max_new} first_diff={first_diff:?} diffs={diffs:?}");
        serde_json::json!({
            "matches": matches,
            "total": max_new,
            "first_diff": first_diff,
            "diffs": diffs,
        })
    };

    // Test 5: One M=8 verify + rollback(3), then standard M=1 step for the rest
    let t5_res = {
        model.reset();
        let first = model.step(&prompt_ids)?;
        let mut gen = vec![first];
        let batch = vec![ref_ids[0], ref_ids[1], ref_ids[2], 999, 999, 999, 999, 999];
        let (preds, _, cap) = model.verify_rows_greedy_with_taps(&batch)?;
        model.rollback_rows(cap, 3)?;
        gen.extend_from_slice(&preds[..3]);
        for i in 3..(max_new - 1) {
            let next = model.step(&[ref_ids[i]])?;
            gen.push(next);
        }
        let (matches, first_diff, diffs) = diff_summary(&gen, &ref_ids[..max_new]);
        eprintln!("[T5] 1x M=8 rollback(3) then M=1 step: parity={matches}/{max_new} first_diff={first_diff:?} diffs={diffs:?}");
        serde_json::json!({
            "matches": matches,
            "total": max_new,
            "first_diff": first_diff,
            "diffs": diffs,
        })
    };

    // Test 6: Exact M=1 step up to prefix_len, then single M-row verify_rows_greedy_with_taps
    let mut t6_results = Vec::new();
    for &(prefix_len, ms) in &[
        (8usize, &[1usize, 2, 4, 8, 16, 32][..]),
        (10usize, &[1usize, 2, 4, 8][..]),
    ] {
        for &m in ms {
            model.reset();
            let _ = model.step(&prompt_ids)?;
            for i in 0..prefix_len {
                let _ = model.step(&[ref_ids[i]])?;
            }
            let chunk = &ref_ids[prefix_len..prefix_len + m];
            let (preds, _, cap) = model.verify_rows_greedy_with_taps(chunk)?;
            model.rollback_rows(cap, m)?;
            let expected = &ref_ids[prefix_len + 1..prefix_len + 1 + m];
            let mut diffs = Vec::new();
            for j in 0..m {
                if preds[j] != expected[j] {
                    diffs.push(serde_json::json!({
                        "row": j,
                        "pos": prefix_len + 1 + j,
                        "got": preds[j],
                        "expected": expected[j],
                    }));
                }
            }
            eprintln!(
                "[T6] exact M=1 prefix={prefix_len} -> verify M={m}: matches={}/{m} diffs={diffs:?}",
                m - diffs.len()
            );
            t6_results.push(serde_json::json!({
                "prefix_len": prefix_len,
                "m": m,
                "matches": m - diffs.len(),
                "diffs": diffs,
            }));
        }
    }

    // Test 7: Target-only verify_rows_greedy_with_taps scaling curve (M = 1, 2, 4, 8, 16, 32)
    // With tap capture enabled on shifted DFlash2 layers [20, 24, 28, 32, 36].
    model.set_tap_layers(vec![20, 24, 28, 32, 36], Some(2048))?;
    let mut t7_scaling = Vec::new();
    for &m in &[1usize, 2, 4, 8, 16, 32] {
        model.reset();
        apxinf_mlx::clear_cache()?;
        apxinf_mlx::reset_peak_memory()?;
        let _ = model.step(&prompt_ids)?;
        let _ = model.take_captured_taps()?;
        // 2 warmup steps
        for w in 0..2 {
            let chunk = &ref_ids[w..w + m];
            let (_, _, cap) = model.verify_rows_greedy_with_taps(chunk)?;
            model.rollback_rows(cap, 1)?;
        }
        // 5 timed steps
        let mut verify_ms_vals = Vec::with_capacity(5);
        let mut rollback_ms_vals = Vec::with_capacity(5);
        for s in 0..5 {
            let chunk = &ref_ids[(2 + s)..(2 + s + m)];
            let tv = Instant::now();
            let (_, _, cap) = model.verify_rows_greedy_with_taps(chunk)?;
            let vms = tv.elapsed().as_secs_f64() * 1000.0;
            let tr = Instant::now();
            model.rollback_rows(cap, 1)?;
            let rms = tr.elapsed().as_secs_f64() * 1000.0;
            verify_ms_vals.push(vms);
            rollback_ms_vals.push(rms);
        }
        let (v_min, v_med, v_max) = min_median_max(&verify_ms_vals);
        let (r_min, r_med, r_max) = min_median_max(&rollback_ms_vals);
        let mem = apxinf_mlx::memory_stats()?;
        let rss = current_rss_bytes().unwrap_or(0);
        eprintln!(
            "[T7] target verify M={m:2}: verify_ms min/med/max = {v_min:.2}/{v_med:.2}/{v_max:.2} | rollback_ms med={r_med:.2} | mlx_peak={:.2}GB rss={:.2}GB",
            mem.peak_bytes as f64 / 1e9,
            rss as f64 / 1e9,
        );
        t7_scaling.push(serde_json::json!({
            "rows": m,
            "verify_ms": { "min": v_min, "median": v_med, "max": v_max, "samples": verify_ms_vals },
            "rollback_ms": { "min": r_min, "median": r_med, "max": r_max, "samples": rollback_ms_vals },
            "peak_mlx_bytes": mem.peak_bytes,
            "rss_bytes": rss,
        }));
    }
    let _ = model.set_tap_layers(Vec::new(), None);

    let report = serde_json::json!({
        "window": window,
        "prompt_len": prompt_ids.len(),
        "load_s": load_s,
        "swap_init": swap_init,
        "swap_end": swap_usage_string(),
        "t0_m1_margins": m1_margins,
        "t1_m1_verify_rows": t1_res,
        "t2_m2_verify_rollback_keep1": t2_res,
        "t3_m8_verify_norollback": t3_res,
        "t4_m8_verify_rollback_keep3": t4_res,
        "t5_m8_rollback_once_then_m1": t5_res,
        "t6_exact_m1_then_verify_m": t6_results,
        "t7_target_verify_scaling": t7_scaling,
    });
    std::fs::write(out_json_path, serde_json::to_string_pretty(&report)?)?;
    eprintln!("Wrote {}", out_json_path.display());
    Ok(())
}

fn run_dflash2_arm(
    target: &mut Qwen4Model,
    draft: &mut DFlash2Draft,
    prompt_ids: &[u32],
    ref_ids: &[u32],
    window: &str,
    quant_mode: &str,
    max_new: usize,
    rounds: usize,
    block_size: usize,
    verify_mode: DFlash2VerifyMode,
    target_load_s: f64,
    draft_load_s: f64,
    swap_init: &str,
    out_json_path: &Path,
) -> Result<(), Box<dyn std::error::Error>> {
    let check_len = max_new.min(ref_ids.len());
    let mode_str = match verify_mode {
        DFlash2VerifyMode::PerPositionExact => "per_position_exact",
        DFlash2VerifyMode::BatchedDiagnostic => "batched_diagnostic",
    };

    // Untimed warmup (32 tokens) for this block_size + verify_mode.
    {
        let _ = draft.generate_greedy_with_options(
            target,
            prompt_ids,
            32.min(max_new),
            block_size,
            verify_mode,
        )?;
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
    let mut draft_ms_step_vals = Vec::with_capacity(rounds);
    let mut draft_ctx_ms_step_vals = Vec::with_capacity(rounds);
    let mut verify_ms_step_vals = Vec::with_capacity(rounds);
    let mut rollback_ms_step_vals = Vec::with_capacity(rounds);
    let mut round_entries = Vec::with_capacity(rounds);
    let mut peak_mlx_bytes = 0usize;
    let mut peak_rss_bytes = 0u64;
    let mut all_rounds_exact = true;
    let mut last_steps = 0usize;
    let mut last_accepted = 0usize;
    let mut last_matches = 0usize;
    let mut last_first_diff: Option<usize> = None;

    for r in 0..rounds {
        target.reset();
        draft.reset();
        apxinf_mlx::clear_cache()?;
        apxinf_mlx::reset_peak_memory()?;
        let swap_before = swap_usage_string();

        let m = draft.generate_greedy_with_options(
            target,
            prompt_ids,
            max_new,
            block_size,
            verify_mode,
        )?;
        let decode_steps = m.emitted_spec_tokens;
        let ms_per_tok = m.decode_wall_ms / decode_steps as f64;
        let tok_per_s = (decode_steps as f64) / (m.decode_wall_ms / 1000.0);
        let s_f = m.steps.max(1) as f64;
        let d_step = m.draft_ms / s_f;
        let dc_step = m.draft_ctx_ms / s_f;
        let v_step = m.verify_ms / s_f;
        let rb_step = m.rollback_ms / s_f;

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
        last_steps = m.steps;
        last_accepted = m.accepted_proposals;
        last_matches = matches;
        last_first_diff = first_diff;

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
        draft_ms_step_vals.push(d_step);
        draft_ctx_ms_step_vals.push(dc_step);
        verify_ms_step_vals.push(v_step);
        rollback_ms_step_vals.push(rb_step);

        eprintln!(
            "[{mode_str} {window} B={block_size:2} r{}/{}] steps={:2} acc={:3} AL={:.4} | decode={:.3}ms/tok ({:.2} tok/s) | v={:.2} d={:.2} ctx={:.2} rb={:.2} ms/step | parity={}/{} first_diff={:?} | mlx={:.2}GB rss={:.2}GB",
            r + 1,
            rounds,
            m.steps,
            m.accepted_proposals,
            m.mean_al,
            ms_per_tok,
            tok_per_s,
            v_step,
            d_step,
            dc_step,
            rb_step,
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
            "draft_ms_per_step": d_step,
            "draft_ctx_ms_per_step": dc_step,
            "verify_ms_per_step": v_step,
            "rollback_ms_per_step": rb_step,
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

    let mmm = |v: &[f64]| {
        let (mn, md, mx) = min_median_max(v);
        serde_json::json!({ "min": mn, "median": md, "max": mx })
    };

    let report = serde_json::json!({
        "lane": quant_mode,
        "draft": "DFlash2",
        "verify_mode": mode_str,
        "qualified": all_rounds_exact && check_len == max_new && matches!(verify_mode, DFlash2VerifyMode::PerPositionExact),
        "block_size": block_size,
        "proposals_per_step": block_size - 1,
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
        "parity_matches": last_matches,
        "parity_total": check_len,
        "first_diff": last_first_diff,
        "steps": last_steps,
        "accepted_proposals": last_accepted,
        "ttft_ms": mmm(&ttft_vals),
        "ms_per_tok": mmm(&ms_per_tok_vals),
        "tok_per_s": mmm(&tok_per_s_vals),
        "mean_al": mmm(&al_vals),
        "draft_ms": mmm(&draft_ms_vals),
        "draft_ctx_ms": mmm(&draft_ctx_ms_vals),
        "verify_ms": mmm(&verify_ms_vals),
        "rollback_ms": mmm(&rollback_ms_vals),
        "draft_ms_per_step": mmm(&draft_ms_step_vals),
        "draft_ctx_ms_per_step": mmm(&draft_ctx_ms_step_vals),
        "verify_ms_per_step": mmm(&verify_ms_step_vals),
        "rollback_ms_per_step": mmm(&rollback_ms_step_vals),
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

fn cmd_dflash2_sweep(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    if args.len() != 7 {
        usage();
    }
    let model_dir = Path::new(&args[0]);
    let draft_dir = Path::new(&args[1]);
    let prompt_json_path = Path::new(&args[2]);
    let window = &args[3];
    let max_new: usize = args[4].parse()?;
    let rounds: usize = args[5].parse()?;
    let out_dir = Path::new(&args[6]);
    std::fs::create_dir_all(out_dir)?;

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
        "Loaded Qwen4Model ({quant_mode}) in {target_load_s:.2}s + DFlash2Draft in {draft_load_s:.2}s | swap: {swap_init}"
    );

    // 1. Qualified (PerPositionExact, bit-exact 128/128) arms across block_size = 4, 8, 16, 32
    for &bs in &[4usize, 8, 16, 32] {
        let out_path = out_dir.join(format!(
            "dflash2_{quant_mode}_{window}_b{bs}_qualified.json"
        ));
        run_dflash2_arm(
            &mut target,
            &mut draft,
            &prompt_ids,
            &ref_ids,
            window,
            &quant_mode,
            max_new,
            rounds,
            bs,
            DFlash2VerifyMode::PerPositionExact,
            target_load_s,
            draft_load_s,
            &swap_init,
            &out_path,
        )?;
    }

    // 2. Batched (BatchedDiagnostic, UNQUALIFIED) arms across block_size = 4, 8, 16, 32
    for &bs in &[4usize, 8, 16, 32] {
        let out_path = out_dir.join(format!(
            "dflash2_{quant_mode}_{window}_b{bs}_batched_unqualified.json"
        ));
        run_dflash2_arm(
            &mut target,
            &mut draft,
            &prompt_ids,
            &ref_ids,
            window,
            &quant_mode,
            max_new,
            rounds,
            bs,
            DFlash2VerifyMode::BatchedDiagnostic,
            target_load_s,
            draft_load_s,
            &swap_init,
            &out_path,
        )?;
    }

    // 3. Target-only batched verify_rows_greedy_with_taps + rollback_rows scaling curve
    //    over 3 timed rounds (each round = 10 steps after warmup) for M = 1, 2, 4, 8, 16, 32.
    target.set_tap_layers(
        draft.config().shifted_tap_layers(),
        Some(draft.config().sliding_window),
    )?;
    let mut scaling_arms = Vec::new();
    for &rows in &[1usize, 2, 4, 8, 16, 32] {
        // Warmup round
        {
            target.reset();
            let _ = target.step(&prompt_ids)?;
            let _ = target.take_captured_taps()?;
            for w in 0..3 {
                let (_, _, cap) = target.verify_rows_greedy_with_taps(&ref_ids[w..w + rows])?;
                target.rollback_rows(cap, 1)?;
            }
            target.reset();
            apxinf_mlx::clear_cache()?;
        }

        let mut round_v_meds = Vec::with_capacity(rounds);
        let mut round_rb_meds = Vec::with_capacity(rounds);
        let mut round_details = Vec::with_capacity(rounds);
        let mut peak_mlx = 0usize;
        let mut peak_rss = 0u64;
        let steps_per_round = 10usize;
        for r in 0..rounds {
            target.reset();
            apxinf_mlx::clear_cache()?;
            apxinf_mlx::reset_peak_memory()?;
            let swap_before = swap_usage_string();
            let _ = target.step(&prompt_ids)?;
            let _ = target.take_captured_taps()?;

            let mut v_samples = Vec::with_capacity(steps_per_round);
            let mut rb_samples = Vec::with_capacity(steps_per_round);
            for s in 0..steps_per_round {
                let chunk = &ref_ids[s..s + rows];
                let tv = Instant::now();
                let (_, _, cap) = target.verify_rows_greedy_with_taps(chunk)?;
                let vms = tv.elapsed().as_secs_f64() * 1000.0;
                let tr = Instant::now();
                target.rollback_rows(cap, 1)?;
                let rms = tr.elapsed().as_secs_f64() * 1000.0;
                v_samples.push(vms);
                rb_samples.push(rms);
            }
            let (vmin, vmed, vmax) = min_median_max(&v_samples);
            let (rmin, rmed, rmax) = min_median_max(&rb_samples);
            let mem = apxinf_mlx::memory_stats()?;
            let rss = current_rss_bytes().unwrap_or(0);
            let swap_after = swap_usage_string();
            peak_mlx = peak_mlx.max(mem.peak_bytes);
            peak_rss = peak_rss.max(rss);
            round_v_meds.push(vmed);
            round_rb_meds.push(rmed);
            round_details.push(serde_json::json!({
                "round": r + 1,
                "steps": steps_per_round,
                "verify_ms_per_step": { "min": vmin, "median": vmed, "max": vmax },
                "rollback_ms_per_step": { "min": rmin, "median": rmed, "max": rmax },
                "mlx_peak_bytes": mem.peak_bytes,
                "rss_bytes": rss,
                "swap_before": swap_before,
                "swap_after": swap_after,
            }));
        }
        let (v_min, v_med, v_max) = min_median_max(&round_v_meds);
        let (rb_min, rb_med, rb_max) = min_median_max(&round_rb_meds);
        eprintln!(
            "[scaling {window} M={rows:2}] verify_ms/step min/med/max = {v_min:.2}/{v_med:.2}/{v_max:.2} | rollback_ms/step med={rb_med:.2} | mlx={:.2}GB rss={:.2}GB",
            peak_mlx as f64 / 1e9,
            peak_rss as f64 / 1e9,
        );
        scaling_arms.push(serde_json::json!({
            "rows": rows,
            "qualified": rows == 1,
            "verify_ms_per_step": { "min": v_min, "median": v_med, "max": v_max },
            "rollback_ms_per_step": { "min": rb_min, "median": rb_med, "max": rb_max },
            "peak_mlx_bytes": peak_mlx,
            "peak_rss_bytes": peak_rss,
            "round_details": round_details,
        }));
    }
    let _ = target.set_tap_layers(Vec::new(), None);
    let scaling_path = out_dir.join(format!("verify_scaling_{quant_mode}_{window}_batched.json"));
    std::fs::write(
        &scaling_path,
        serde_json::to_string_pretty(&serde_json::json!({
            "lane": quant_mode,
            "window": window,
            "prompt_len": prompt_ids.len(),
            "rounds": rounds,
            "tap_layers": draft.config().shifted_tap_layers(),
            "swap_init": swap_init,
            "swap_end": swap_usage_string(),
            "arms": scaling_arms,
        }))?,
    )?;
    eprintln!("Wrote {}", scaling_path.display());

    // 4. Quick 3-round no-draft baseline sanity recheck on <window> (no taps)
    {
        target.reset();
        let mut tok = target.step(&prompt_ids)?;
        for _ in 0..8 {
            tok = target.step(&[tok])?;
        }
        target.reset();
        apxinf_mlx::clear_cache()?;

        let check_len = max_new.min(ref_ids.len());
        let mut ms_vals = Vec::with_capacity(rounds);
        let mut tps_vals = Vec::with_capacity(rounds);
        let mut exact_all = true;
        let mut peak_mlx = 0usize;
        let mut peak_rss = 0u64;
        for r in 0..rounds {
            target.reset();
            apxinf_mlx::clear_cache()?;
            apxinf_mlx::reset_peak_memory()?;
            let first = target.step(&prompt_ids)?;
            let mut gen = Vec::with_capacity(max_new);
            gen.push(first);
            let t_dec = Instant::now();
            for _ in 1..max_new {
                let prev = *gen.last().unwrap();
                gen.push(target.step(&[prev])?);
            }
            let decode_ms = t_dec.elapsed().as_secs_f64() * 1000.0;
            let ds = max_new - 1;
            let ms_tok = decode_ms / ds as f64;
            let tps = ds as f64 / (decode_ms / 1000.0);
            let matches = gen
                .iter()
                .zip(ref_ids.iter())
                .take(check_len)
                .filter(|(a, b)| a == b)
                .count();
            if matches != check_len {
                exact_all = false;
            }
            let mem = apxinf_mlx::memory_stats()?;
            let rss = current_rss_bytes().unwrap_or(0);
            peak_mlx = peak_mlx.max(mem.peak_bytes);
            peak_rss = peak_rss.max(rss);
            ms_vals.push(ms_tok);
            tps_vals.push(tps);
            eprintln!(
                "[baseline-recheck {window} r{}/{}] decode={ms_tok:.3}ms/tok ({tps:.2} tok/s) parity={matches}/{check_len} | mlx={:.2}GB rss={:.2}GB",
                r + 1,
                rounds,
                mem.peak_bytes as f64 / 1e9,
                rss as f64 / 1e9,
            );
        }
        let (ms_min, ms_med, ms_max) = min_median_max(&ms_vals);
        let (tps_min, tps_med, tps_max) = min_median_max(&tps_vals);
        let base_path = out_dir.join(format!("baseline_{quant_mode}_{window}_recheck.json"));
        std::fs::write(
            &base_path,
            serde_json::to_string_pretty(&serde_json::json!({
                "lane": quant_mode,
                "window": window,
                "all_rounds_exact": exact_all,
                "ms_per_tok": { "min": ms_min, "median": ms_med, "max": ms_max },
                "tok_per_s": { "min": tps_min, "median": tps_med, "max": tps_max },
                "peak_mlx_bytes": peak_mlx,
                "peak_rss_bytes": peak_rss,
                "swap_init": swap_init,
                "swap_end": swap_usage_string(),
            }))?,
        )?;
        eprintln!("Wrote {}", base_path.display());
    }
    Ok(())
}

fn cmd_compare_b4(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    let [model, draft, prompts, windows, length, count, output] = args else {
        usage();
    };
    let max_new = length.parse::<usize>()?;
    let rounds = count.parse::<usize>()?;
    if max_new < 2 || rounds == 0 || windows.split(',').any(str::is_empty) {
        return Err("compare-b4 requires windows, max_new >= 2 and rounds >= 1".into());
    }
    let frozen: Value = serde_json::from_slice(&std::fs::read(prompts)?)?;
    let stream = Stream::metal(0)?;
    let model = Path::new(model);
    let config = Config::from_json(&std::fs::read_to_string(model.join("config.json"))?)?;
    let mut target = Qwen4Model::load(stream.clone(), model, config)?;
    let mut original = DFlash2Draft::load(stream.clone(), Path::new(draft))?;
    let mut optimized = DFlash2Draft::load_w4(stream, Path::new(draft))?;
    let mut records = Vec::new();
    let mut exact = true;
    for window in windows.split(',') {
        let input: Vec<u32> = serde_json::from_value(frozen[window]["prompt_ids"].clone())?;
        let mut reference = Vec::new();
        for iteration in 0..=rounds {
            let mut arms = ["no_draft", "bf16", "w4"];
            if iteration > 0 && iteration % 2 == 0 {
                arms.reverse();
            }
            for arm in arms {
                target.reset();
                original.reset();
                optimized.reset();
                apxinf_mlx::clear_cache()?;
                let (tokens, decode_ms, details) = if arm == "no_draft" {
                    let mut generated = Vec::with_capacity(max_new);
                    generated.push(target.step(&input)?);
                    let started = Instant::now();
                    for _ in 1..max_new {
                        generated.push(target.step(&[*generated.last().unwrap()])?);
                    }
                    (generated, started.elapsed().as_secs_f64() * 1000., Value::Null)
                } else {
                    let proposal = if arm == "w4" { &mut optimized } else { &mut original };
                    let run = proposal.generate_greedy_with_options(
                        &mut target, &input, max_new, 4, DFlash2VerifyMode::BatchedDiagnostic,
                    )?;
                    let timings = serde_json::json!({
                        "steps": run.steps, "accepted": run.accepted_proposals,
                        "draft_ms": run.draft_ms, "draft_ctx_ms": run.draft_ctx_ms,
                        "verify_ms": run.verify_ms, "rollback_ms": run.rollback_ms,
                    });
                    (run.generated_tokens, run.decode_wall_ms, timings)
                };
                if tokens.len() != max_new {
                    return Err(format!("{arm} produced {} of {max_new} tokens", tokens.len()).into());
                }
                if iteration == 0 && arm == "no_draft" {
                    reference = tokens.clone();
                }
                let (matched, first_diff, _) = diff_summary(&tokens, &reference);
                exact &= matched == max_new;
                let tps = (max_new - 1) as f64 * 1000. / decode_ms;
                eprintln!("{window} {iteration} {arm}: {matched}/{max_new}, first={first_diff:?}, {tps:.2} tok/s");
                records.push(serde_json::json!({
                    "window": window, "iteration": iteration, "warmup": iteration == 0,
                    "arm": arm, "matches": matched, "first_diff": first_diff, "tokens": tokens,
                    "decode_ms": decode_ms, "tok_per_s": tps, "details": details,
                }));
            }
        }
    }
    let report = serde_json::json!({
        "lane": std::env::var("QWEN4_DENSE_QUANT").unwrap_or_else(|_| "lossless".into()),
        "block_size": 4, "max_new": max_new, "rounds": rounds,
        "all_rounds_exact": exact, "records": records,
    });
    std::fs::write(output, serde_json::to_vec_pretty(&report)?)?;
    if !exact {
        return Err("compare-b4: output differs from same-preset greedy decoding".into());
    }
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
        "verify-diag" => cmd_verify_diag(&args[1..]),
        "compare-b4" => cmd_compare_b4(&args[1..]),
        "dflash2-sweep" => cmd_dflash2_sweep(&args[1..]),
        _ => usage(),
    }
}
