//! Inspect an Inkling-2-Small oQ4e checkpoint or run one short greedy request.
//! See the Metal Inkling-2 README for build instructions and memory caveats.

#[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
fn main() {
    eprintln!("inkling2_stream_run requires Apple Silicon");
    std::process::exit(1);
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use apxinf_core::Device;
    use apxinf_model::{llm_trait::LlmInput, metal_inkling2, AutoModel, LoadOptions};
    use apxinf_tokenizer::{ChatMessage, Tokenizer};
    use std::{io::Write, path::Path, time::Instant};

    const USAGE: &str = "inkling2_stream_run (--inspect | --run) CHECKPOINT [PROMPT]\n\
        --inspect checks headers and tokenization only\n\
        --run starts a single greedy Metal request with up to 32 output tokens";
    const PROMPT: &str = "Write a detailed essay about the history of the Roman Empire.";
    let args: Vec<_> = std::env::args().skip(1).collect();
    if matches!(args.as_slice(), [help] if help == "--help" || help == "-h") {
        println!("{USAGE}");
        return Ok(());
    }
    if !(2..=3).contains(&args.len()) || !matches!(args[0].as_str(), "--inspect" | "--run") {
        return Err(USAGE.into());
    }
    let dir = Path::new(&args[1]);
    let prompt = args.get(2).map(String::as_str).unwrap_or(PROMPT);
    if prompt.trim().is_empty() {
        return Err("empty prompt".into());
    }
    let info = metal_inkling2::inspect_streaming(dir)?;
    let config =
        metal_inkling2::Config::from_json(&std::fs::read_to_string(dir.join("config.json"))?)?;
    println!(
        "{} shards, {} resident text bytes, {} routed expert bytes",
        info.shards, info.resident_bytes, info.expert_bytes
    );
    let tokenizer = Tokenizer::from_file(dir.join("tokenizer.json"))?;
    let options = serde_json::Map::from_iter([("reasoning_effort".into(), "none".into())]);
    let mut text =
        tokenizer.apply_chat_template_with_options(&[ChatMessage::user(prompt)], &options)?;
    // The checkpoint template ends at the user message. Select a direct
    // text answer explicitly so decode starts outside the thinking channel.
    text.push_str("<|message_model|><|content_text|>");
    let input = tokenizer.encode_with_special_tokens(&text, true)?;
    println!("Input ({} tokens) {prompt}", input.len());
    if args[0] == "--inspect" {
        return Ok(());
    }
    if input.len() > 128 {
        return Err("this short example accepts at most 128 input tokens".into());
    }
    let mut model = AutoModel::load_model(
        Device::Metal(0),
        dir,
        &LoadOptions {
            model_variant: Some("oq4e-stream".into()),
            ..LoadOptions::default()
        },
    )?;
    let mut seen = Vec::new();
    let mut emitted = String::new();
    let mut first = None;
    let mut last = None;
    let start = Instant::now();
    let (ids, _) = model.generate_streaming(
        LlmInput::text(&input),
        32,
        |id| {
            let now = start.elapsed();
            first.get_or_insert(now);
            last = Some(now);
            seen.push(id);
            if let Ok(decoded) = tokenizer.decode(&seen) {
                let complete = decoded.trim_end_matches('\u{fffd}');
                if let Some(suffix) = complete.strip_prefix(&emitted) {
                    print!("{suffix}");
                    let _ = std::io::stdout().flush();
                    emitted.push_str(suffix);
                }
            }
        },
        Some(config.eos_token_id),
    )?;
    let answer = tokenizer.decode(&ids)?;
    if let Some(rest) = answer.strip_prefix(&emitted) {
        println!("{rest}");
    } else {
        println!("\n{answer}");
    }
    eprintln!("{} output tokens {ids:?}", ids.len());
    if let (Some(first), Some(last)) = (first, last) {
        eprintln!(
            "First token in {:.3} s (load excluded)",
            first.as_secs_f64()
        );
        let elapsed = (last - first).as_secs_f64();
        if ids.len() > 1 && elapsed > 0.0 {
            eprintln!(
                "Decode {:.2} tokens/s over {} intervals",
                (ids.len() - 1) as f64 / elapsed,
                ids.len() - 1
            );
        }
    }
    Ok(())
}
