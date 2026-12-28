//! Generate a raw text completion with Muse Glimmer on Apple silicon.

use apxinf_core::Device;
use apxinf_model::{AutoModel, GenerationOptions, LlmInput, LoadOptions};
use apxinf_tokenizer::Tokenizer;
use std::{env, path::PathBuf};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = env::args().skip(1);
    let usage = "usage: muse_glimmer_greedy MODEL PROMPT [MAX_NEW_TOKENS]";
    let path = PathBuf::from(args.next().ok_or(usage)?);
    let text = args.next().ok_or(usage)?;
    let limit = args
        .next()
        .map(|s| s.parse::<usize>())
        .transpose()?
        .unwrap_or(128);
    if args.next().is_some() || limit == 0 || text.is_empty() {
        return Err(usage.into());
    }
    let tokenizer = Tokenizer::from_file(path.join("tokenizer.json"))?;
    let prompt = tokenizer.encode(&text)?;
    let mut model = AutoModel::load_model(Device::Metal(0), &path, &LoadOptions::default())?;
    let options = GenerationOptions::greedy(limit, None);
    let output =
        model.generate_streaming_with_options(LlmInput::text(&prompt), &options, |_| {})?;
    let tokens = output.token_ids();
    println!("{}", tokenizer.decode_with_options(&tokens, false)?);
    Ok(())
}
