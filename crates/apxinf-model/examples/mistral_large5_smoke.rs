//! Public-entry Mistral Large 5 Metal smoke and decode timing driver.
//!
//! Usage:
//! `cargo run -p apxinf-model --release --features mlx --example mistral_large5_smoke -- MODEL_DIR --prompt-ids 1,2,3 [--variant auto|reference|optimized] [--max-tokens 64] [--warmup 1] [--runs 3] [--eos-id 2]`

use std::path::PathBuf;
use std::time::Instant;

use apxinf_core::Device;
use apxinf_model::{
    AutoModel, GenerationOptions, LlmInput, LoadOptions, SamplingMode,
};

fn parse_ids(value: &str) -> Result<Vec<u32>, std::num::ParseIntError> {
    value.split(',').map(str::parse::<u32>).collect()
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let model_dir = args
        .next()
        .map(PathBuf::from)
        .ok_or("missing Mistral Large 5 model directory")?;

    let mut prompts: Vec<Vec<u32>> = Vec::new();
    let mut variant: Option<String> = None;
    let mut max_tokens: usize = 64;
    let mut warmup: usize = 0;
    let mut runs: usize = 1;
    let mut eos_id: Option<u32> = None;

    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--prompt-ids" => {
                let raw = args.next().ok_or("--prompt-ids requires comma-separated IDs")?;
                prompts.push(parse_ids(&raw)?);
            }
            "--variant" => {
                variant = Some(args.next().ok_or("--variant requires auto|reference|optimized")?);
            }
            "--max-tokens" => {
                max_tokens = args.next().ok_or("--max-tokens requires a number")?.parse()?;
            }
            "--warmup" => {
                warmup = args.next().ok_or("--warmup requires a number")?.parse()?;
            }
            "--runs" => {
                runs = args.next().ok_or("--runs requires a number")?.parse()?;
            }
            "--eos-id" => {
                eos_id = Some(args.next().ok_or("--eos-id requires a token ID")?.parse()?);
            }
            other => return Err(format!("unknown argument: {other}").into()),
        }
    }
    if prompts.is_empty() {
        return Err("provide at least one --prompt-ids argument".into());
    }

    let options = LoadOptions {
        model_variant: variant.clone(),
        ..LoadOptions::default()
    };
    let t_load = Instant::now();
    let mut model = AutoModel::load_model(Device::Metal(0), &model_dir, &options)?;
    let load_s = t_load.elapsed().as_secs_f64();
    println!(
        "loaded variant={} load_s={:.3}",
        variant.as_deref().unwrap_or("auto"),
        load_s
    );

    let mut gen_opts = GenerationOptions::default();
    gen_opts.sampling_mode = Some(SamplingMode::Greedy);
    gen_opts.max_new_tokens = Some(max_tokens);
    if let Some(eos) = eos_id {
        gen_opts.eos_token_ids = Some(vec![eos]);
    }

    for (p_idx, prompt) in prompts.iter().enumerate() {
        for _ in 0..warmup {
            model.reset()?;
            let _ = model.generate_streaming_with_options(
                LlmInput::text(prompt),
                &gen_opts,
                |_| {},
            )?;
        }

        let mut last_tokens: Vec<u32> = Vec::new();
        for run in 0..runs {
            model.reset()?;
            let mut token_times_ms: Vec<f64> = Vec::with_capacity(max_tokens);
            let t0 = Instant::now();
            let out = model.generate_streaming_with_options(
                LlmInput::text(prompt),
                &gen_opts,
                |_| {
                    token_times_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
                },
            )?;
            let total_ms = t0.elapsed().as_secs_f64() * 1000.0;
            let tokens = out.token_ids();
            let ttft_ms = token_times_ms.first().copied().unwrap_or(total_ms);
            let decode_tokens = tokens.len().saturating_sub(1);
            let decode_ms = if decode_tokens > 0 {
                token_times_ms.last().copied().unwrap_or(total_ms) - ttft_ms
            } else {
                0.0
            };
            let tpot_ms = if decode_tokens > 0 {
                decode_ms / (decode_tokens as f64)
            } else {
                0.0
            };
            let tok_s = if tpot_ms > 0.0 {
                1000.0 / tpot_ms
            } else {
                0.0
            };
            println!(
                "prompt={p_idx} run={run} prompt_len={} gen_len={} ttft_ms={:.3} decode_ms={:.3} tpot_ms={:.3} tok_s={:.2}",
                prompt.len(),
                tokens.len(),
                ttft_ms,
                decode_ms,
                tpot_ms,
                tok_s
            );
            last_tokens = tokens;
        }
        let ids_str = last_tokens
            .iter()
            .map(u32::to_string)
            .collect::<Vec<_>>()
            .join(",");
        println!("prompt={p_idx} tokens={ids_str}");
    }

    Ok(())
}
