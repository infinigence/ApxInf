#![cfg(feature = "mlx")]

use apxinf_core::Device;
use apxinf_mlx::MlxBackend;
use apxinf_model::metal_inkling2::MetalInkling2;
use serde::Deserialize;
use std::path::PathBuf;
use std::time::Instant;

#[derive(Deserialize)]
struct PromptCase {
    id: String,
    prompt_ids: Vec<u32>,
    max_new_tokens: usize,
}

fn fnv1a_hex(tokens: &[u32]) -> String {
    let mut h: u64 = 0xcbf29ce484222325;
    for &t in tokens {
        for b in t.to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
    }
    format!("{h:016x}")
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let prompts_path = PathBuf::from(
        args.get(1)
            .expect("usage: inkling2_prod_bench <prod_prompts.json> [mtp_on=1|0] [--profile]"),
    );
    let use_mtp = args.get(2).map(|s| s != "0").unwrap_or(true);
    let model_dir = PathBuf::from(
        std::env::var("INKLING2_MODEL_DIR")
            .unwrap_or_else(|_| "/Users/infini-studio/ApxInf-Model/Inkling-2-Mini".to_string()),
    );

    let cases: Vec<PromptCase> =
        serde_json::from_str(&std::fs::read_to_string(&prompts_path).expect("read prompts"))
            .expect("parse prompts");

    let backend = MlxBackend::new(0).expect("init MlxBackend");
    let t_load = Instant::now();
    let mut model =
        MetalInkling2::load(&model_dir, Device::Metal(0), backend, None).expect("load model");
    println!(
        "Loaded apxinf MetalInkling2 in {:.2}s | mtp={} | ADAPTIVE={} | DEPTH={} | NGRAM={} | HEAD_BITS={} | DEDUP={}",
        t_load.elapsed().as_secs_f64(),
        use_mtp,
        std::env::var("APXINF_INKLING2_ADAPTIVE").unwrap_or_else(|_| "default(1)".into()),
        std::env::var("APXINF_INKLING2_MTP_DEPTH").unwrap_or_else(|_| "default(7)".into()),
        std::env::var("APXINF_INKLING2_NGRAM").unwrap_or_else(|_| "default(7)".into()),
        std::env::var("APXINF_INKLING2_DRAFT_HEAD_BITS").unwrap_or_else(|_| "default(8)".into()),
        std::env::var("APXINF_INKLING2_EXPERT_DEDUP").unwrap_or_else(|_| "default(1,L>=6)".into()),
    );

    if args.iter().any(|a| a == "--profile") {
        if let Ok(ctx_str) = std::env::var("PROFILE_CTX") {
            let ctx: usize = ctx_str.parse().expect("parse PROFILE_CTX");
            model
                .profile_verify_breakdown(ctx, &[2, 3, 4, 5, 6, 7, 8, 10])
                .expect("profile custom ctx");
        } else {
            model
                .profile_verify_breakdown(8192, &[3, 4, 6, 8])
                .expect("profile 8k");
            model
                .profile_verify_breakdown(15360, &[3, 4, 6, 8])
                .expect("profile 15k");
        }
        return;
    }

    if std::env::var_os("APXINF_INKLING2_WARM").is_some_and(|v| v == "0") {
        let tw = Instant::now();
        model
            .warm_verify_shapes(&[2, 3, 4, 5, 6, 7, 8, 10])
            .expect("warm_verify_shapes");
        println!(
            "Warmed verify shapes [2..8,10] in {:.2}s",
            tw.elapsed().as_secs_f64()
        );
    }
    let warm_prompt = &cases[0].prompt_ids[..cases[0].prompt_ids.len().min(1088)];
    let _ = model
        .generate_greedy_benchmark(warm_prompt, 16, &[], use_mtp)
        .expect("warmup");

    let mut summary = Vec::new();
    for c in &cases {
        let run = model
            .generate_greedy_benchmark(&c.prompt_ids, c.max_new_tokens, &[], use_mtp)
            .expect("bench case");
        let ttft_ms = run.ttft_s * 1e3;
        let prefill_tps = c.prompt_ids.len() as f64 / run.ttft_s.max(1e-9);
        let dec_tps = if run.tpot_ms > 0.0 {
            1000.0 / run.tpot_ms
        } else {
            0.0
        };
        let (cyc, tpc, rpc, med_ms, fallbacks) = if let Some(m) = &run.mtp {
            let cyc = m.cycles.len();
            let tpc = m.tokens_per_cycle().unwrap_or(0.0);
            let total_rows: usize = m.cycles.iter().map(|x| x.k + 1).sum();
            let rpc = if cyc > 0 {
                total_rows as f64 / cyc as f64
            } else {
                0.0
            };
            let med_ms = m.median_cycle_ms().unwrap_or(0.0);
            (cyc, tpc, rpc, med_ms, m.screen_fallbacks)
        } else {
            (0, 1.0, 1.0, run.tpot_ms, 0)
        };
        let hash = fnv1a_hex(&run.tokens);
        let first12: Vec<u32> = run.tokens.iter().take(12).copied().collect();
        println!(
            "{:18} ctx={:5} gen={:4} ttft={:6.1}ms ({:6.0} tok/s) tpot={:5.3}ms ({:5.1} tok/s) cyc={:3} tpc={:.3} rpc={:.2} med_cyc={:.2}ms fb={} fnv={}",
            c.id,
            c.prompt_ids.len(),
            run.tokens.len(),
            ttft_ms,
            prefill_tps,
            run.tpot_ms,
            dec_tps,
            cyc,
            tpc,
            rpc,
            med_ms,
            fallbacks,
            hash,
        );
        if let Some(m) = &run.mtp {
            let (mut d_ms, mut b_ms, mut e_ms, mut v_ms, mut g_ms, mut cnt) =
                (0.0, 0.0, 0.0, 0.0, 0.0, 0usize);
            for p in m.cycles.iter().filter_map(|x| x.phases) {
                d_ms += p.draft_ms;
                b_ms += p.build_ms;
                e_ms += p.encode_ms;
                v_ms += p.verify_ms;
                g_ms += p.gap_ms;
                cnt += 1;
            }
            if cnt > 0 {
                let c = cnt as f64;
                println!(
                    "  phases/cyc ({cnt}): draft={:.2}ms build={:.2}ms (enc={:.2}ms) verify+chain_wait={:.2}ms gap={:.2}ms",
                    d_ms / c,
                    b_ms / c,
                    e_ms / c,
                    v_ms / c,
                    g_ms / c,
                );
            }
        }
        summary.push(serde_json::json!({
            "id": c.id,
            "prompt_tokens": c.prompt_ids.len(),
            "gen_tokens": run.tokens.len(),
            "ttft_ms": (ttft_ms * 10.0).round() / 10.0,
            "prefill_tps": prefill_tps.round(),
            "tpot_ms": (run.tpot_ms * 1000.0).round() / 1000.0,
            "decode_tps": (dec_tps * 10.0).round() / 10.0,
            "cycles": cyc,
            "tpc": (tpc * 1000.0).round() / 1000.0,
            "rows_per_cycle": (rpc * 100.0).round() / 100.0,
            "med_cycle_ms": (med_ms * 100.0).round() / 100.0,
            "screen_fallbacks": fallbacks,
            "fnv": hash,
            "first12": first12,
        }));
    }
    println!("JSON_SUMMARY:{}", serde_json::to_string(&summary).unwrap());
}
