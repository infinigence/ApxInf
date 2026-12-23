//! MiniCPM5-2B nsys/ncu harness: separate prefill and decode capture windows.
//!
//! ```text
//! cargo run -p apxinf-model --features cuda --release --example minicpm5_profile -- \
//!     <checkpoint> --phase bench|prefill|decode \
//!     [--prompt-len 128] [--max-new 8]
//! ```
//!
//! `--phase prefill|decode` brackets that region with `cudaProfilerStart/Stop`
//! for `nsys profile --capture-range=cudaProfilerApi --capture-range-end=stop`
//! (and ncu `--profile-from-start off`). Set `APXINF_NO_GRAPH=1` to expand
//! decode into per-kernel launches.
use std::time::Instant;

use apxinf_core::Device;
use apxinf_model::llm_trait::{LlmInput, LlmTrait};
use apxinf_model::{AutoModel, LoadOptions};

const VOCAB: usize = 130_560;

fn deterministic_prompt(n: usize) -> Vec<u32> {
    let mut state = 0x2545_F491_4F6C_DD1Du64;
    (0..n)
        .map(|_| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((state >> 16) as usize % (VOCAB - 1000)) as u32
        })
        .collect()
}

fn arg_value(args: &[String], name: &str, default: usize) -> usize {
    args.iter()
        .position(|arg| arg == name)
        .and_then(|index| args.get(index + 1))
        .map(|value| value.parse().expect(name))
        .unwrap_or(default)
}

fn arg_flag(args: &[String], name: &str) -> bool {
    args.iter().any(|arg| arg == name)
}

fn greedy_id(model: &dyn LlmTrait, logits: &apxinf_core::Tensor) -> apxinf_core::Result<u32> {
    let cpu = model.backend().to_cpu(logits)?;
    let values = cpu.to_f32_vec()?;
    let mut best = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (index, &value) in values.iter().enumerate() {
        if value > best_v {
            best_v = value;
            best = index;
        }
    }
    Ok(best as u32)
}

fn profiler_start() {
    if let Err(error) = apxinf_cuda_new::profiler::start() {
        eprintln!("cudaProfilerStart: {error}");
    }
}

fn profiler_stop() {
    if let Err(error) = apxinf_cuda_new::profiler::stop() {
        eprintln!("cudaProfilerStop: {error}");
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    let checkpoint = args
        .get(1)
        .filter(|arg| !arg.starts_with("--"))
        .expect(
            "usage: minicpm5_profile <checkpoint-dir> --phase bench|prefill|decode [--prompt-len N] [--max-new N]",
        );
    let phase = args
        .iter()
        .position(|arg| arg == "--phase")
        .and_then(|index| args.get(index + 1))
        .map(String::as_str)
        .unwrap_or("bench");
    let prompt_len = arg_value(&args, "--prompt-len", 128);
    let max_new = arg_value(&args, "--max-new", 8);
    let skip_warmup = arg_flag(&args, "--skip-warmup");
    let no_graph = arg_flag(&args, "--no-graph")
        || std::env::var("APXINF_NO_GRAPH")
            .map(|value| !value.is_empty())
            .unwrap_or(false);
    if no_graph {
        std::env::set_var("APXINF_NO_GRAPH", "1");
    }

    let load_start = Instant::now();
    let mut loaded = AutoModel::load_model(
        Device::Cuda(0),
        checkpoint,
        &LoadOptions {
            model_name: Some("minicpm5".into()),
            autotune: true,
            ..LoadOptions::default()
        },
    )?;
    let load_s = load_start.elapsed().as_secs_f64();
    let prompt = deterministic_prompt(prompt_len);
    println!(
        "{{\"schema\":\"apxinf.minicpm5.profile.v1\",\"checkpoint\":{checkpoint:?},\"phase\":{phase:?},\
         \"prompt_len\":{prompt_len},\"max_new\":{max_new},\"no_graph\":{no_graph},\"load_s\":{load_s:.1}}}"
    );

    if !skip_warmup {
        let model = loaded.text_mut()?;
        let _warmup = apxinf_model::profiling::trace::range("minicpm5.warmup");
        model.reset();
        model.prewarm_decode(prompt.len(), max_new.max(1));
        let logits = model.prefill(LlmInput::text(&prompt))?;
        model.backend().synchronize()?;
        let mut token = greedy_id(model, &logits)?;
        let warmup_decode = max_new.max(1).min(2);
        for step in 0..warmup_decode {
            let logits = model.forward(&[token], (prompt.len() + step) as u32)?;
            model.backend().synchronize()?;
            token = greedy_id(model, &logits)?;
        }
        println!("{{\"warmup\":true,\"last_token\":{token}}}");
    }

    match phase {
        "bench" => {
            loaded.reset()?;
            let (tokens, profile) = loaded.generate_streaming(
                LlmInput::text(&prompt),
                max_new,
                |_| {},
                None,
            )?;
            let ttft = profile.ttft_ms().unwrap_or(f64::NAN);
            let tpot = profile.tpot_ms().unwrap_or(f64::NAN);
            let tps = if tpot > 0.0 { 1e3 / tpot } else { f64::NAN };
            println!(
                "{{\"phase\":\"bench\",\"generated\":{},\"ttft_ms\":{ttft:.2},\
                 \"decode_ms_per_token\":{tpot:.3},\"decode_tokens_per_second\":{tps:.2}}}",
                tokens.len()
            );
        }
        "prefill" => {
            let model = loaded.text_mut()?;
            model.reset();
            model.prewarm_decode(prompt.len(), 1);
            model.backend().synchronize()?;
            let _range = apxinf_model::profiling::trace::range("minicpm5.prefill");
            profiler_start();
            let start = Instant::now();
            let logits = model.prefill(LlmInput::text(&prompt))?;
            model.backend().synchronize()?;
            let ms = start.elapsed().as_secs_f64() * 1e3;
            profiler_stop();
            let token = greedy_id(model, &logits)?;
            println!(
                "{{\"phase\":\"prefill\",\"prompt_len\":{prompt_len},\"prefill_ms\":{ms:.2},\
                 \"tok_s\":{:.1},\"first_token\":{token}}}",
                prompt_len as f64 / (ms / 1e3)
            );
        }
        "decode" => {
            let model = loaded.text_mut()?;
            model.reset();
            model.prewarm_decode(prompt.len(), max_new.max(1));
            let logits = model.prefill(LlmInput::text(&prompt))?;
            model.backend().synchronize()?;
            let mut token = greedy_id(model, &logits)?;
            // Capture must not D2H the vocab row: production sampling stays on
            // device, and a 261 KiB logits download would fake host gaps.
            let _range = apxinf_model::profiling::trace::range("minicpm5.decode");
            profiler_start();
            let start = Instant::now();
            for step in 0..max_new {
                let _token_range = apxinf_model::profiling::trace::range("minicpm5.decode.token");
                let _logits = model.forward(&[token], (prompt.len() + step) as u32)?;
            }
            model.backend().synchronize()?;
            let ms = start.elapsed().as_secs_f64() * 1e3;
            profiler_stop();
            let per = ms / max_new as f64;
            println!(
                "{{\"phase\":\"decode\",\"prompt_len\":{prompt_len},\"tokens\":{max_new},\
                 \"decode_ms\":{ms:.2},\"ms_per_token\":{per:.3},\"tok_s\":{:.2},\
                 \"last_token\":{token}}}",
                1e3 / per
            );
        }
        other => return Err(format!("unknown --phase {other}").into()),
    }
    Ok(())
}
