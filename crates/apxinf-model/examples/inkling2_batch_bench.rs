#![cfg(feature = "mlx")]

use apxinf_core::Device;
use apxinf_mlx::MlxBackend;
use apxinf_model::metal_inkling2::{BatchRequestState, MetalInkling2};
use serde::Deserialize;
use std::path::PathBuf;
use std::time::Instant;

#[derive(Deserialize)]
struct PromptCase {
    id: String,
    prompt_ids: Vec<u32>,
    _max_new_tokens: usize,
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
            .expect("usage: inkling2_batch_bench <prod_prompts.json> [gen_tokens=64]"),
    );
    let gen_tokens: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(64);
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
        "Loaded MetalInkling2 in {:.2}s | DENSE_QUANT={} | KV_QUANT={}",
        t_load.elapsed().as_secs_f64(),
        std::env::var("APXINF_INKLING2_DENSE_QUANT").unwrap_or_else(|_| "bf16".into()),
        std::env::var("APXINF_INKLING2_KV_QUANT").unwrap_or_else(|_| "bf16".into()),
    );

    // 1. Reference B=1 greedy hashes for all 4 ragged prompts
    let mut ref_hashes = Vec::new();
    println!("=== B=1 Reference (each ragged prompt individually, gen={gen_tokens}) ===");
    for c in &cases {
        let mut slot = model.new_batch_slot();
        let first = model
            .prefill_batch_slot(&mut slot, &c.prompt_ids, gen_tokens)
            .expect("prefill b1");
        let mut out = vec![first];
        let mut cur = vec![first];
        let mut slots = vec![slot];
        // Warm 1 step + time remaining
        let t0 = Instant::now();
        for _ in 1..gen_tokens {
            cur = model.decode_batch_step(&mut slots, &cur).expect("b1 step");
            out.push(cur[0]);
        }
        let dt = t0.elapsed().as_secs_f64();
        let tps = ((gen_tokens - 1) as f64) / dt;
        let h = fnv1a_hex(&out);
        println!(
            "  B=1 {:18} ctx={:5} dec={:6.1} tok/s ({:.2} ms/step) fnv={}",
            c.id,
            c.prompt_ids.len(),
            tps,
            dt * 1000.0 / ((gen_tokens - 1) as f64),
            h
        );
        ref_hashes.push(h);
    }

    // 2. Continuous Batching B = 2, 4, 8 across ragged OpenCode prompts
    for &b in &[2usize, 4, 8] {
        let mut slots: Vec<BatchRequestState> = (0..b).map(|_| model.new_batch_slot()).collect();
        let mut outs: Vec<Vec<u32>> = Vec::with_capacity(b);
        let mut cur: Vec<u32> = Vec::with_capacity(b);
        for i in 0..b {
            let c = &cases[i % cases.len()];
            let first = model
                .prefill_batch_slot(&mut slots[i], &c.prompt_ids, gen_tokens)
                .expect("prefill batch");
            outs.push(vec![first]);
            cur.push(first);
        }
        // Warm 2 steps to compile batch_ind envelopes before steady-state timing
        let warm = 2usize.min(gen_tokens.saturating_sub(1));
        for _ in 0..warm {
            cur = model.decode_batch_step(&mut slots, &cur).expect("warm step");
            for i in 0..b {
                outs[i].push(cur[i]);
            }
        }
        let timed_steps = gen_tokens - 1 - warm;
        let t0 = Instant::now();
        for _ in 0..timed_steps {
            cur = model.decode_batch_step(&mut slots, &cur).expect("batch step");
            for i in 0..b {
                outs[i].push(cur[i]);
            }
        }
        let dt = t0.elapsed().as_secs_f64();
        let ms_per_step = dt * 1000.0 / (timed_steps as f64);
        let agg_tps = ((b * timed_steps) as f64) / dt;
        let per_req_tps = (timed_steps as f64) / dt;
        let mut all_exact = true;
        for i in 0..b {
            let h = fnv1a_hex(&outs[i]);
            let want = &ref_hashes[i % cases.len()];
            if &h != want {
                all_exact = false;
                println!("  MISMATCH slot {i}: got {h} vs ref {want}");
            }
        }
        println!(
            "=== B={b} Ragged Continuous Batch === agg={agg_tps:6.1} tok/s | per_req={per_req_tps:5.1} tok/s | {ms_per_step:.2} ms/step | bit_exact={all_exact}"
        );
    }
}
