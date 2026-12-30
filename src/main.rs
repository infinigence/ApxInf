//! ApxInf LLM inference engine CLI.

use std::io::Write;
use std::path::PathBuf;

use apxinf_core::Backend;
use apxinf_core::{DType, Device, Tensor};
use apxinf_model::{
    AutoModel, DecisionInput, GenerationConfigSource, GenerationOptions, ImageInput, ImageRequest,
    LlmInput, LoadOptions, SamplingMode, TtsRequest, TtsSampling,
};
use apxinf_tokenizer::{ChatMessage, Tokenizer};
use clap::{Parser, Subcommand};

#[derive(Parser)]
#[command(name = "apxinf")]
#[command(about = "LLM inference engine", long_about = None)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Generate text from a prompt
    Generate {
        /// Path to HuggingFace model directory (contains model.safetensors and tokenizer.json)
        #[arg(short, long)]
        model: PathBuf,

        /// Explicit registry family. Official MiniCPM5-2B is auto-detected; this override remains for aliases.
        #[arg(long)]
        model_name: Option<String>,

        /// Family-local implementation variant; unsupported choices are rejected by its loader
        #[arg(long)]
        model_variant: Option<String>,

        /// Auxiliary checkpoint asset as NAME=PATH (for example draft=/path/to/DSpark)
        #[arg(long, value_parser = parse_asset)]
        asset: Vec<(String, PathBuf)>,

        /// JSON chat-template options, rendered with exact checkpoint whitespace
        #[arg(long)]
        chat_options: Option<String>,

        /// Preserve semantic control tokens such as tool-call XML tags.
        /// Also enabled automatically when chat options supply tools.
        #[arg(long)]
        keep_special_tokens: bool,

        /// Input prompt (treated as user message in chat mode, or raw text if no chat template)
        #[arg(short, long, required_unless_present = "prompt_file")]
        prompt: Option<String>,

        /// Read input prompt from a UTF-8 file (avoids shell/ARG_MAX limits for long prompts)
        #[arg(long, conflicts_with = "prompt")]
        prompt_file: Option<PathBuf>,

        /// Override runtime KV context capacity (supported on backends like MiniCPM5 HTP)
        #[arg(long)]
        max_context: Option<usize>,

        /// Path to an image file (for Qwen3-VL/Qwen3.5 multimodal). When set, the
        /// image is preprocessed by a Python helper and fed alongside the
        /// prompt.
        #[arg(long)]
        image: Option<PathBuf>,

        /// Maximum new tokens to generate
        #[arg(long)]
        max_tokens: Option<usize>,

        /// Prompt plus generation capacity for Llama, Qwen3-VL and CUDA Qwen38
        /// (default: 4096 or the smaller checkpoint limit).
        #[arg(long)]
        max_kv_cache_capacity: Option<usize>,

        /// Explicitly enable random categorical sampling.
        #[arg(long, conflicts_with = "greedy")]
        sample: bool,

        /// Explicitly use greedy token selection.
        #[arg(long, conflicts_with = "sample")]
        greedy: bool,

        /// Sampling temperature. Zero selects greedy generation.
        #[arg(long)]
        temperature: Option<f32>,

        /// Retain only the highest-k logits; zero or negative disables top-k.
        #[arg(long)]
        top_k: Option<i64>,

        /// Nucleus probability mass.
        #[arg(long)]
        top_p: Option<f32>,

        /// Repetition penalty; 1 disables it.
        #[arg(long)]
        repetition_penalty: Option<f32>,

        /// Frequency penalty applied per token occurrence.
        #[arg(long)]
        frequency_penalty: Option<f32>,

        /// Presence penalty applied once to previously seen tokens.
        #[arg(long)]
        presence_penalty: Option<f32>,

        /// Counter-based sampling seed.
        #[arg(long)]
        seed: Option<u64>,

        /// Generation defaults: auto, apxinf, or a JSON file/directory path.
        #[arg(long, default_value = "auto")]
        generation_config: String,

        /// JSON object applied over model defaults and under request flags.
        #[arg(long)]
        override_generation_config: Option<String>,

        /// Disable EOS-based early stopping (generate until max_tokens)
        #[arg(long)]
        no_eos_stop: bool,

        /// System prompt for chat mode
        #[arg(long)]
        system: Option<String>,

        /// Device to run inference on (cpu, cuda[:N], dcu[:N], metal[:N], or htp)
        #[arg(short, long, default_value = "cpu")]
        device: String,

        /// Weight dtype ("fp32" or "bf16"). On CUDA, "bf16" halves weight-
        /// bandwidth and enables the bf16 fast path. Omit on HTP.
        #[arg(long)]
        dtype: Option<String>,
    },

    /// Run a decision model and print scored codes
    Decide {
        /// Path to HuggingFace model directory
        #[arg(short, long)]
        model: PathBuf,

        /// Explicit registry family
        #[arg(long)]
        model_name: Option<String>,

        /// Input prompt, scored over the package code table
        #[arg(short, long, required_unless_present = "request")]
        prompt: Option<String>,

        /// JSON file with a schema request {"state", "questions"}, for models
        /// that encode their own prompt
        #[arg(long, conflicts_with_all = ["prompt", "system", "candidates"])]
        request: Option<PathBuf>,

        /// System prompt for chat mode
        #[arg(long)]
        system: Option<String>,

        /// Device to run inference on (cuda[:N] or metal[:N])
        #[arg(short, long, default_value = "cuda:0")]
        device: String,

        /// Number of leading codes to score (default: all codes in package)
        #[arg(short, long)]
        candidates: Option<usize>,

        /// Enable online autotuning
        #[arg(long)]
        autotune: bool,

        /// Directory to persist tuning recipes
        #[arg(long)]
        tuning_dir: Option<PathBuf>,
    },

    /// Generate an image from a text prompt and write it as binary PPM
    GenerateImage {
        /// Path to the image model directory
        #[arg(short, long)]
        model: PathBuf,

        /// Explicit registry family
        #[arg(long)]
        model_name: Option<String>,

        /// Family execution variant (Qwen-Image: auto or reference)
        #[arg(long)]
        model_variant: Option<String>,

        /// Text prompt
        #[arg(short, long)]
        prompt: String,

        /// Image width in pixels
        #[arg(long, default_value_t = 1024)]
        width: usize,

        /// Image height in pixels
        #[arg(long, default_value_t = 1024)]
        height: usize,

        /// Noise seed
        #[arg(long, default_value_t = 0)]
        seed: u64,

        /// Denoising steps; families reject counts they do not support
        #[arg(long, default_value_t = 40)]
        steps: usize,

        /// Output file (binary PPM, P6)
        #[arg(short, long)]
        output: PathBuf,

        /// Device to run inference on (metal[:N])
        #[arg(short, long, default_value = "metal")]
        device: String,
    },

    /// Synthesize speech from text and write it as 32-bit float WAV
    Speak {
        /// Path to the tts model directory
        #[arg(short, long)]
        model: PathBuf,

        /// Explicit registry family
        #[arg(long)]
        model_name: Option<String>,

        /// Family-local implementation variant; unsupported choices are rejected by its loader
        #[arg(long)]
        model_variant: Option<String>,

        /// Text to speak
        #[arg(short, long)]
        text: String,

        /// Voice name (families list the voices they support)
        #[arg(long)]
        voice: String,

        /// Language name, or "auto"
        #[arg(long, default_value = "auto")]
        language: String,

        /// Optional speaking-style instruction
        #[arg(long, default_value = "")]
        instruction: String,

        /// Sampling seed
        #[arg(long, default_value_t = 0)]
        seed: u64,

        /// Output WAV file
        #[arg(short, long)]
        output: PathBuf,

        /// Device to run inference on (metal[:N])
        #[arg(short, long, default_value = "metal")]
        device: String,
    },

    /// Serve an LLM/VLM through OpenAI/Anthropic-compatible HTTP APIs
    #[cfg(feature = "server")]
    Serve {
        /// Path to a Hugging Face checkpoint directory
        #[arg(short, long)]
        model: PathBuf,

        /// Explicit registry family; omitted to use config.json:model_type
        #[arg(long)]
        model_name: Option<String>,

        /// Family-local implementation variant
        #[arg(long)]
        model_variant: Option<String>,

        /// Qwen38 retained encoder feature budget in bytes; 0 disables reuse
        #[arg(long)]
        encoder_cache_budget_bytes: Option<usize>,

        /// Auxiliary checkpoint asset as NAME=PATH
        #[arg(long, value_parser = parse_asset)]
        asset: Vec<(String, PathBuf)>,

        /// Model name exposed by /v1/models and accepted in requests
        #[arg(long)]
        served_model_name: Option<String>,

        /// Bind address. Use 0.0.0.0 only on a trusted network.
        #[arg(long, default_value = "127.0.0.1")]
        host: std::net::IpAddr,

        #[arg(long, default_value_t = 8000)]
        port: u16,

        /// Device to run inference on
        #[arg(short, long, default_value = "cuda:0")]
        device: String,

        /// Text weight dtype: auto, fp32, or bf16
        #[arg(long, default_value = "auto")]
        dtype: String,

        /// Maximum queued requests behind the active batch-one request
        #[arg(long, default_value_t = 16)]
        queue_capacity: usize,

        /// Maximum HTTP request bytes
        #[arg(long, default_value_t = 12*1024*1024)]
        max_body_bytes: usize,
        /// Maximum encoded file bytes per image
        #[arg(long, default_value_t = 4*1024*1024)]
        max_image_bytes: usize,
        /// Maximum decoded image side for container admission
        #[arg(long, default_value_t = 4096)]
        max_image_dimension: u32,
        /// Maximum total decoded image pixels per request
        #[arg(long, default_value_t = 16*1024*1024)]
        max_decoded_pixels: usize,
        /// Log worker request timings
        #[arg(long)]
        log_timing: bool,

        /// Maximum prompt tokens accepted by the HTTP layer
        #[arg(long, default_value_t = 4096)]
        max_input_tokens: usize,

        /// Maximum generated tokens accepted per request
        #[arg(long, default_value_t = 2048)]
        max_output_tokens: usize,

        /// Prompt plus generation capacity for Llama, Qwen3-VL and CUDA Qwen38
        /// (default: 4096 or the smaller checkpoint limit).
        #[arg(long)]
        max_kv_cache_capacity: Option<usize>,

        /// Enable measured operator autotuning on recipe misses. Use only for
        /// an explicit warmup pass, then restart serving without this flag.
        #[arg(long)]
        autotune: bool,

        /// Absolute directory containing persistent operator tuning recipes
        #[arg(long)]
        tuning_dir: Option<PathBuf>,
    },

    /// Run a quick test of the engine
    Test,
}

fn main() {
    let cli = Cli::parse();

    match cli.command {
        Commands::Generate {
            model,
            model_name,
            model_variant,
            asset,
            chat_options,
            keep_special_tokens,
            prompt,
            prompt_file,
            max_context,
            image,
            max_tokens,
            max_kv_cache_capacity,
            sample,
            greedy,
            temperature,
            top_k,
            top_p,
            repetition_penalty,
            frequency_penalty,
            presence_penalty,
            seed,
            generation_config,
            override_generation_config,
            no_eos_stop,
            system,
            device,
            dtype,
        } => {
            let device = match parse_device(&device) {
                Ok(device) => device,
                Err(error) => {
                    eprintln!("{error}");
                    std::process::exit(1);
                }
            };
            let prompt_text = match (prompt, prompt_file) {
                (Some(text), None) => text,
                (None, Some(path)) => match std::fs::read_to_string(&path) {
                    Ok(text) => text,
                    Err(error) => {
                        eprintln!("Failed to read --prompt-file {:?}: {error}", path);
                        std::process::exit(1);
                    }
                },
                _ => {
                    eprintln!("Provide exactly one of --prompt or --prompt-file");
                    std::process::exit(1);
                }
            };
            // Report a failed generation through the exit status; a CLI that
            // printed an error and still exited 0 reads as success to any caller.
            if let Err(error) = run_generate(
                &model,
                model_name.as_deref(),
                model_variant.as_deref(),
                &asset,
                chat_options.as_deref(),
                keep_special_tokens,
                &prompt_text,
                max_context,
                image.as_ref(),
                max_tokens,
                max_kv_cache_capacity,
                !no_eos_stop,
                system.as_deref(),
                device,
                dtype.as_deref(),
                sample,
                greedy,
                temperature,
                top_k,
                top_p,
                repetition_penalty,
                frequency_penalty,
                presence_penalty,
                seed,
                &generation_config,
                override_generation_config.as_deref(),
            ) {
                eprintln!("{error}");
                std::process::exit(1);
            }
        }
        Commands::Decide {
            model,
            model_name,
            prompt,
            request,
            system,
            device,
            candidates,
            autotune,
            tuning_dir,
        } => {
            let device = match parse_device(&device) {
                Ok(device) => device,
                Err(error) => {
                    eprintln!("{error}");
                    std::process::exit(1);
                }
            };
            let options = LoadOptions {
                model_name,
                autotune,
                tuning_path: tuning_dir,
                ..LoadOptions::default()
            };
            let result = match (request, prompt) {
                (Some(request), _) => run_decide_schema(
                    &model,
                    &request,
                    device,
                    options,
                    |device, path, options| AutoModel::load_model(device, path, options),
                    &mut std::io::stdout().lock(),
                ),
                (None, Some(prompt)) => run_decide(
                    &model,
                    &prompt,
                    system.as_deref(),
                    device,
                    candidates,
                    options,
                ),
                (None, None) => Err("decide needs --prompt or --request".into()),
            };
            if let Err(error) = result {
                eprintln!("{error}");
                std::process::exit(1);
            }
        }
        Commands::GenerateImage {
            model,
            model_name,
            model_variant,
            prompt,
            width,
            height,
            seed,
            steps,
            output,
            device,
        } => {
            let request = ImageRequest {
                prompt: &prompt,
                width,
                height,
                seed,
                steps,
            };
            let result = parse_device(&device).and_then(|device| {
                run_generate_image(
                    &model,
                    model_name.as_deref(),
                    model_variant.as_deref(),
                    device,
                    &request,
                    &output,
                )
            });
            if let Err(error) = result {
                eprintln!("{error}");
                std::process::exit(1);
            }
        }
        Commands::Speak {
            model,
            model_name,
            model_variant,
            text,
            voice,
            language,
            instruction,
            seed,
            output,
            device,
        } => {
            let request = TtsRequest {
                text: &text,
                seed,
                sampling: TtsSampling {
                    voice: Some(&voice),
                    language: Some(&language),
                    instruction: Some(&instruction),
                    ..Default::default()
                },
                ..Default::default()
            };
            let result = parse_device(&device).and_then(|device| {
                run_speak(
                    &model,
                    model_name.as_deref(),
                    model_variant.as_deref(),
                    device,
                    &request,
                    &output,
                )
            });
            if let Err(error) = result {
                eprintln!("{error}");
                std::process::exit(1);
            }
        }
        #[cfg(feature = "server")]
        Commands::Serve {
            model,
            model_name,
            model_variant,
            encoder_cache_budget_bytes,
            asset,
            served_model_name,
            host,
            port,
            device,
            dtype,
            queue_capacity,
            max_body_bytes,
            max_image_bytes,
            max_image_dimension,
            max_decoded_pixels,
            log_timing,
            max_input_tokens,
            max_output_tokens,
            max_kv_cache_capacity,
            autotune,
            tuning_dir,
        } => {
            if queue_capacity == 0
                || max_input_tokens == 0
                || max_output_tokens == 0
                || max_kv_cache_capacity == Some(0)
            {
                eprintln!("queue and token limits must be positive");
                std::process::exit(1);
            }
            let device = match parse_device(&device) {
                Ok(device) => device,
                Err(error) => {
                    eprintln!("{error}");
                    std::process::exit(1);
                }
            };
            let text_weight_dtype = match dtype.to_ascii_lowercase().as_str() {
                "auto" => None,
                "fp32" | "f32" => Some(DType::F32),
                "bf16" => Some(DType::BF16),
                other => {
                    eprintln!("unsupported text weight dtype '{other}'; use auto, fp32, or bf16");
                    std::process::exit(1);
                }
            };
            let mut assets = std::collections::BTreeMap::new();
            for (name, path) in asset {
                if assets.insert(name.clone(), path).is_some() {
                    eprintln!("duplicate auxiliary asset: {name}");
                    std::process::exit(1);
                }
            }
            if tuning_dir.as_ref().is_some_and(|path| !path.is_absolute()) {
                eprintln!("--tuning-dir must be an absolute path");
                std::process::exit(1);
            }
            if autotune && tuning_dir.is_none() {
                eprintln!("--autotune requires an explicit absolute --tuning-dir");
                std::process::exit(1);
            }
            let alias = served_model_name.unwrap_or_else(|| {
                model
                    .file_name()
                    .and_then(|name| name.to_str())
                    .unwrap_or("apxinf-model")
                    .to_owned()
            });
            let load_options = LoadOptions {
                model_name,
                model_variant,
                encoder_cache_budget_bytes,
                text_weight_dtype,
                max_kv_cache_capacity,
                assets,
                autotune,
                tuning_path: tuning_dir,
                ..LoadOptions::default()
            };
            let config = apxinf_serving::ServeConfig {
                host,
                port,
                queue_capacity,
                media_limits: apxinf_serving::MediaLimits {
                    body_bytes: max_body_bytes,
                    image_bytes: max_image_bytes,
                    image_dimension: max_image_dimension,
                    decoded_pixels: max_decoded_pixels,
                },
                log_timing,
                api: apxinf_serving::ApiConfig {
                    served_model_name: alias,
                    max_output_tokens,
                },
                engine: apxinf_serving::ApxInfEngineConfig {
                    model_path: model,
                    device,
                    load_options,
                    default_max_tokens: max_output_tokens,
                    max_input_tokens,
                },
            };
            if let Err(error) = apxinf_serving::serve_blocking(config) {
                eprintln!("{error}");
                std::process::exit(1);
            }
        }
        Commands::Test => {
            run_test();
        }
    }
}

fn parse_asset(value: &str) -> Result<(String, PathBuf), String> {
    let (name, path) = value
        .split_once('=')
        .ok_or("expected auxiliary asset NAME=PATH")?;
    if name.is_empty() || path.is_empty() || name.chars().any(char::is_whitespace) {
        return Err("expected nonempty asset name and path".into());
    }
    Ok((name.to_owned(), PathBuf::from(path)))
}

fn parse_device(spec: &str) -> Result<Device, String> {
    let normalized = spec.to_ascii_lowercase();
    let (kind, index) = match normalized.split_once(':') {
        Some((kind, index)) => {
            let index = index.parse::<usize>().map_err(|_| {
                format!("Invalid device index in '{spec}'; use cpu, cuda:N, dcu:N, or metal:N")
            })?;
            (kind, index)
        }
        None => (normalized.as_str(), 0),
    };
    match kind {
        "cpu" if index == 0 => Ok(Device::Cpu),
        "cuda" | "gpu" => Ok(Device::Cuda(index)),
        "dcu" => Ok(Device::Dcu(index)),
        "metal" | "mlx" => Ok(Device::Metal(index)),
        "htp" if index == 0 => Ok(Device::Htp),
        _ => Err(format!(
            "Unknown device '{spec}'; use cpu, cuda:N, dcu:N, metal:N (mlx:N is an alias), or htp"
        )),
    }
}

/// Whether generation ended because it ran out of budget rather than because
/// it produced a stop token.
///
/// The generated count includes EOS: the streaming loop pushes the sampled
/// token and fires the callback before the next iteration's EOS check, so a
/// stop token occupying the final budgeted slot still makes the count reach
/// the budget. Testing the count alone therefore reports a complete answer as
/// truncated. `resolved_eos` is empty when `--no-eos-stop` suppresses stopping,
/// in which case reaching the budget is always real truncation.
fn truncated_at_budget(generated: &[u32], budget: usize, resolved_eos: &[u32]) -> bool {
    generated.len() >= budget
        && !generated
            .last()
            .is_some_and(|last| resolved_eos.contains(last))
}

#[cfg(test)]
mod truncation_tests {
    use super::truncated_at_budget;

    #[test]
    fn a_stop_token_on_the_last_budgeted_slot_is_not_truncation() {
        // --max-tokens 1 with an immediate configured EOS: the count reaches
        // the budget, but generation finished.
        assert!(!truncated_at_budget(&[2], 1, &[2]));
        assert!(!truncated_at_budget(&[7, 8, 2], 3, &[2]));
        // Several configured stop tokens, any of which completes generation.
        assert!(!truncated_at_budget(&[7, 3], 2, &[2, 3]));
    }

    #[test]
    fn reaching_the_budget_without_a_stop_token_is_truncation() {
        assert!(truncated_at_budget(&[7, 8], 2, &[2]));
        // --no-eos-stop leaves the set empty, so the budget is the only end.
        assert!(truncated_at_budget(&[7, 2], 2, &[]));
    }

    #[test]
    fn stopping_under_budget_is_never_truncation() {
        assert!(!truncated_at_budget(&[7, 2], 50, &[2]));
        assert!(!truncated_at_budget(&[], 50, &[2]));
    }
}

#[cfg(test)]
mod device_tests {
    use super::{parse_device, run_generate_image, Cli, Commands, ImageRequest};
    use apxinf_core::Device;
    use clap::Parser;

    #[cfg(feature = "server")]
    #[test]
    fn serve_accepts_zero_encoder_feature_budget() {
        let cli = Cli::try_parse_from([
            "apxinf",
            "serve",
            "--model",
            "unused",
            "--encoder-cache-budget-bytes",
            "0",
        ])
        .unwrap();
        let Commands::Serve {
            encoder_cache_budget_bytes,
            ..
        } = cli.command
        else {
            panic!("expected serve")
        };
        assert_eq!(encoder_cache_budget_bytes, Some(0));
    }

    #[test]
    fn parses_explicit_accelerator_devices() {
        assert_eq!(parse_device("cpu").unwrap(), Device::Cpu);
        assert_eq!(parse_device("gpu").unwrap(), Device::Cuda(0));
        assert_eq!(parse_device("cuda:2").unwrap(), Device::Cuda(2));
        assert_eq!(parse_device("dcu:1").unwrap(), Device::Dcu(1));
        assert!(parse_device("dcu:-1").is_err());
        assert_eq!(parse_device("metal").unwrap(), Device::Metal(0));
        assert_eq!(parse_device("MLX:1").unwrap(), Device::Metal(1));
    }

    #[test]
    fn malformed_devices_do_not_fall_back_to_cpu() {
        for spec in [
            "tpu",
            "",
            "metal:",
            "mlx:-1",
            "cuda:x",
            "cpu:1",
            "metal:0:1",
        ] {
            assert!(parse_device(spec).is_err(), "accepted {spec}");
        }
    }

    #[test]
    fn generate_distinguishes_kv_capacity_from_output_limit() {
        for capacity in [None, Some(8192)] {
            let mut args = vec![
                "apxinf", "generate", "--model", "/checkpoint", "--prompt", "hello",
                "--max-tokens", "4100",
            ];
            if capacity.is_some() {
                args.extend(["--max-kv-cache-capacity", "8192"]);
            }
            let Commands::Generate {
                max_kv_cache_capacity,
                max_tokens,
                ..
            } = Cli::try_parse_from(args).unwrap().command
            else {
                panic!("expected generate command");
            };
            assert_eq!(max_kv_cache_capacity, capacity);
            assert_eq!(max_tokens, Some(4100));
        }
    }

    #[test]
    fn accepts_explicit_family_and_variant() {
        let cli = Cli::try_parse_from([
            "apxinf",
            "generate",
            "--model",
            "/checkpoint",
            "--prompt",
            "hello",
            "--device",
            "metal",
            "--model-name",
            "minicpm5",
            "--model-variant",
            "bf16-compiled",
        ])
        .unwrap();
        let Commands::Generate {
            model_name,
            model_variant,
            ..
        } = cli.command
        else {
            panic!("expected generate command");
        };
        assert_eq!(model_name.as_deref(), Some("minicpm5"));
        assert_eq!(model_variant.as_deref(), Some("bf16-compiled"));
    }

    #[cfg(feature = "server")]
    #[test]
    fn serving_default_output_limit() {
        let cli = Cli::try_parse_from(["apxinf", "serve", "--model", "/checkpoint"]).unwrap();
        let Commands::Serve {
            max_output_tokens, ..
        } = cli.command
        else {
            panic!("expected serve command");
        };
        assert_eq!(max_output_tokens, 2048);
    }

    #[cfg(feature = "server")]
    #[test]
    fn serving_cli_keeps_generic_model_loading_options() {
        let cli = Cli::try_parse_from([
            "apxinf",
            "serve",
            "--model",
            "/checkpoint",
            "--device",
            "cpu",
            "--model-name",
            "llama",
            "--model-variant",
            "reference",
            "--asset",
            "aux=/asset",
            "--served-model-name",
            "local",
            "--queue-capacity",
            "2",
            "--max-input-tokens",
            "32",
            "--max-output-tokens",
            "4",
            "--max-kv-cache-capacity",
            "8192",
            "--autotune",
            "--tuning-dir",
            "/recipes",
        ])
        .unwrap();
        let Commands::Serve {
            device,
            model_name,
            model_variant,
            asset,
            served_model_name,
            queue_capacity,
            max_input_tokens,
            max_output_tokens,
            max_kv_cache_capacity,
            autotune,
            tuning_dir,
            ..
        } = cli.command
        else {
            panic!("expected serve command");
        };
        assert_eq!(device, "cpu");
        assert_eq!(model_name.as_deref(), Some("llama"));
        assert_eq!(model_variant.as_deref(), Some("reference"));
        assert_eq!(
            asset,
            vec![("aux".into(), std::path::PathBuf::from("/asset"))]
        );
        assert_eq!(served_model_name.as_deref(), Some("local"));
        assert_eq!(
            (queue_capacity, max_input_tokens, max_output_tokens),
            (2, 32, 4)
        );
        assert_eq!(max_kv_cache_capacity, Some(8192));
        assert!(autotune);
        assert_eq!(tuning_dir, Some(std::path::PathBuf::from("/recipes")));
    }

    #[test]
    fn image_cli_accepts_reference_variant() {
        let result = Cli::try_parse_from([
            "apxinf",
            "generate-image",
            "--model",
            "/checkpoint",
            "--prompt",
            "a red bicycle",
            "--output",
            "image.ppm",
            "--model-variant",
            "reference",
        ]);
        let cli = result.unwrap_or_else(|error| panic!("reference variant rejected: {error}"));
        let Commands::GenerateImage {
            model_variant,
            width,
            height,
            steps,
            ..
        } = cli.command
        else {
            panic!("expected generate-image command");
        };
        assert_eq!(model_variant.as_deref(), Some("reference"));
        assert_eq!((width, height, steps), (1024, 1024, 40));
    }

    #[test]
    fn image_cli_preserves_default_and_auto_variants() {
        for variant in [None, Some("auto")] {
            let mut arguments = vec![
                "apxinf",
                "generate-image",
                "--model",
                "/checkpoint",
                "--prompt",
                "a red bicycle",
                "--output",
                "image.ppm",
            ];
            if let Some(variant) = variant {
                arguments.extend(["--model-variant", variant]);
            }
            let cli = Cli::try_parse_from(arguments).unwrap();
            let Commands::GenerateImage { model_variant, .. } = cli.command else {
                panic!("expected generate-image command");
            };
            assert_eq!(model_variant.as_deref(), variant);
        }
    }

    #[test]
    fn image_command_forwards_variant_to_loader_before_checkpoint_io() {
        let request = ImageRequest {
            prompt: "a red bicycle",
            width: 512,
            height: 512,
            seed: 7,
            steps: 40,
        };
        let error = run_generate_image(
            &"/missing-qwen-image-checkpoint".into(),
            Some("qwen_image"),
            Some("reference"),
            Device::Cpu,
            &request,
            &"/unused-image.ppm".into(),
        )
        .unwrap_err();
        assert!(
            error.contains("model qwen_image does not yet support model_variant"),
            "{error}"
        );
    }

    #[test]
    fn decide_takes_a_prompt_or_a_schema_request() {
        let parse = |extra: &[&str]| {
            let mut args = vec!["apxinf", "decide", "--model", "/m"];
            args.extend_from_slice(extra);
            Cli::try_parse_from(args)
        };
        let cli = parse(&["--request", "/r.json", "--device", "metal"]).unwrap();
        let Commands::Decide {
            prompt, request, ..
        } = cli.command
        else {
            panic!("expected decide command");
        };
        assert_eq!(
            (prompt, request),
            (None, Some(std::path::PathBuf::from("/r.json")))
        );
        assert!(parse(&["--prompt", "p"]).is_ok());
        assert!(parse(&[]).is_err());
        assert!(parse(&["--prompt", "p", "--request", "/r.json"]).is_err());
        assert!(parse(&["--request", "/r.json", "--candidates", "2"]).is_err());
    }
}

#[cfg(test)]
mod schema_decision_tests {
    use super::*;
    use apxinf_core::{Error, Result};
    use apxinf_model::{
        DecisionModel, DecisionSchema, LlmCapabilities, LoadedModel, SchemaDecisionAnswer,
        SchemaDecisionOutput, SchemaDecisionRuntime, SchemaDecisionScore,
    };

    const REQUEST: &str = include_str!("../verification/fixtures/decision/schema.json");

    struct StubDecisionRuntime {
        output: Option<Result<SchemaDecisionOutput>>,
    }

    impl SchemaDecisionRuntime for StubDecisionRuntime {
        fn capabilities(&self) -> LlmCapabilities {
            LlmCapabilities::TEXT_ONLY
        }

        fn decide_schema(&mut self, schema: &DecisionSchema) -> Result<SchemaDecisionOutput> {
            assert_eq!(*schema, DecisionSchema::from_json(REQUEST).unwrap());
            assert_eq!(
                schema
                    .questions
                    .iter()
                    .map(|question| question.id.as_str())
                    .collect::<Vec<_>>(),
                ["zeta", "alpha"]
            );
            self.output.take().expect("unexpected inference call")
        }
    }

    fn run_schema(
        extra: &[&str],
        load_model: impl FnOnce(Device, &std::path::Path, &LoadOptions) -> Result<LoadedModel>,
    ) -> (std::result::Result<(), String>, String) {
        let mut args = vec![
            "apxinf",
            "decide",
            "--model",
            "/unused-checkpoint",
            "--model-name",
            "clef",
            "--device",
            "metal:1",
            "--request",
            concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/verification/fixtures/decision/schema.json"
            ),
        ];
        args.extend_from_slice(extra);
        let Commands::Decide {
            model,
            model_name,
            request,
            device,
            autotune,
            tuning_dir,
            ..
        } = Cli::try_parse_from(args).unwrap().command
        else {
            panic!("expected decide command");
        };
        let mut stdout = Vec::new();
        let result = run_decide_schema(
            &model,
            &request.unwrap(),
            parse_device(&device).unwrap(),
            LoadOptions {
                model_name,
                autotune,
                tuning_path: tuning_dir,
                ..LoadOptions::default()
            },
            load_model,
            &mut stdout,
        );
        (result, String::from_utf8(stdout).unwrap())
    }

    #[test]
    fn schema_forwards_tuning_options_and_loader_errors() {
        for (flags, autotune, tuning_path) in [
            (vec!["--autotune"], true, None),
            (vec!["--tuning-dir", "/recipes"], false, Some("/recipes")),
            (
                vec!["--autotune", "--tuning-dir", "/recipes"],
                true,
                Some("/recipes"),
            ),
        ] {
            let (result, stdout) = run_schema(&flags, |device, path, options| {
                assert_eq!(device, Device::Metal(1));
                assert_eq!(path, std::path::Path::new("/unused-checkpoint"));
                assert_eq!(options.model_name.as_deref(), Some("clef"));
                assert_eq!(options.autotune, autotune);
                assert_eq!(
                    options.tuning_path.as_deref(),
                    tuning_path.map(std::path::Path::new)
                );
                Err(Error::Other("family rejects tuning options".into()))
            });
            assert_eq!(
                result.unwrap_err(),
                "Failed to load model: family rejects tuning options"
            );
            assert!(!stdout.contains("Model ready"));
        }
    }

    #[test]
    fn schema_dispatch_prints_grouped_answers_in_order() {
        let (result, stdout) = run_schema(&[], |_, _, options| {
            assert!(!options.autotune);
            assert!(options.tuning_path.is_none());
            let answers = [
                ("zeta", vec![("go", 0.25), ("stay", 0.75)]),
                (
                    "alpha",
                    vec![("low", 0.125), ("medium", 0.5), ("high", 0.375)],
                ),
            ]
            .into_iter()
            .map(|(question_id, scores)| SchemaDecisionAnswer {
                question_id: question_id.into(),
                selected_index: 1,
                scores: scores
                    .into_iter()
                    .map(|(code, probability)| SchemaDecisionScore {
                        code: code.into(),
                        probability,
                    })
                    .collect(),
            })
            .collect();
            Ok(LoadedModel::Decision(DecisionModel::Schema(Box::new(
                StubDecisionRuntime {
                    output: Some(Ok(SchemaDecisionOutput { answers })),
                },
            ))))
        });
        result.unwrap();
        let lines: Vec<Vec<_>> = stdout
            .lines()
            .skip(3)
            .map(|line| line.split_whitespace().collect())
            .collect();
        assert_eq!(
            lines,
            vec![
                vec!["zeta:", "selected", "stay", "probability", "0.75000000"],
                vec!["go", "probability=0.25000000"],
                vec!["stay", "probability=0.75000000"],
                vec!["alpha:", "selected", "medium", "probability", "0.50000000"],
                vec!["low", "probability=0.12500000"],
                vec!["medium", "probability=0.50000000"],
                vec!["high", "probability=0.37500000"],
            ]
        );
    }

    #[test]
    fn schema_dispatch_propagates_runtime_and_output_errors() {
        for (output, expected) in [
            (
                Err(Error::Other("schema unsupported by runtime".into())),
                "Decision failed: schema unsupported by runtime",
            ),
            (
                Ok(SchemaDecisionOutput {
                    answers: vec![SchemaDecisionAnswer {
                        question_id: "zeta".into(),
                        selected_index: 0,
                        scores: vec![],
                    }],
                }),
                "Invalid decision output: decision output: selected index 0 outside 0 scores",
            ),
        ] {
            let (result, stdout) = run_schema(&[], |_, _, _| {
                Ok(LoadedModel::Decision(DecisionModel::Schema(Box::new(
                    StubDecisionRuntime {
                        output: Some(output),
                    },
                ))))
            });
            assert_eq!(result.unwrap_err(), expected);
            assert!(!stdout.contains("selected"));
        }
    }
}

fn run_decide_schema(
    model_dir: &PathBuf,
    request: &PathBuf,
    device: Device,
    mut options: LoadOptions,
    load_model: impl FnOnce(
        Device,
        &std::path::Path,
        &LoadOptions,
    ) -> apxinf_core::Result<apxinf_model::LoadedModel>,
    writer: &mut impl Write,
) -> Result<(), String> {
    let text = std::fs::read_to_string(request)
        .map_err(|error| format!("Failed to read {request:?}: {error}"))?;
    let schema =
        apxinf_model::DecisionSchema::from_json(&text).map_err(|error| error.to_string())?;
    let model_name = match options.model_name.as_ref() {
        Some(name) => name.clone(),
        None => AutoModel::detect_model_name(model_dir)
            .map_err(|error| format!("Failed to detect model type: {error}"))?,
    };
    options.model_name = Some(model_name.clone());
    #[cfg(all(feature = "mlx", target_os = "macos", target_arch = "aarch64"))]
    if matches!(device, Device::Metal(_)) {
        apxinf_mlx::set_cache_limit(1 << 30)
            .map_err(|error| format!("Failed to set the decision process cache limit: {error}"))?;
    }
    writeln!(writer, "Loading {model_name} from {:?}...", model_dir)
        .map_err(|error| error.to_string())?;
    let mut model = load_model(device, model_dir, &options)
        .map_err(|error| format!("Failed to load model: {error}"))?;
    writeln!(writer, "Model ready.\n").map_err(|error| error.to_string())?;
    let output = model
        .decide_schema(&schema)
        .map_err(|error| format!("Decision failed: {error}"))?;
    for answer in &output.answers {
        let selected = answer
            .selected()
            .map_err(|error| format!("Invalid decision output: {error}"))?;
        writeln!(
            writer,
            "{}: selected {}  probability {:.8}",
            answer.question_id, selected.code, selected.probability
        )
        .map_err(|error| error.to_string())?;
        for score in &answer.scores {
            writeln!(
                writer,
                "  {:<20}  probability={:.8}",
                score.code, score.probability
            )
            .map_err(|error| error.to_string())?;
        }
    }
    Ok(())
}

fn run_generate(
    model_dir: &PathBuf,
    model_name_override: Option<&str>,
    model_variant: Option<&str>,
    assets: &[(String, PathBuf)],
    chat_options: Option<&str>,
    keep_special_tokens: bool,
    prompt: &str,
    max_context: Option<usize>,
    image_path: Option<&PathBuf>,
    max_tokens: Option<usize>,
    max_kv_cache_capacity: Option<usize>,
    eos_stop: bool,
    system_prompt: Option<&str>,
    device: Device,
    dtype: Option<&str>,
    sample: bool,
    greedy: bool,
    temperature: Option<f32>,
    top_k: Option<i64>,
    top_p: Option<f32>,
    repetition_penalty: Option<f32>,
    frequency_penalty: Option<f32>,
    presence_penalty: Option<f32>,
    seed: Option<u64>,
    generation_config: &str,
    override_generation_config: Option<&str>,
) -> Result<(), String> {
    println!("apxinf — LLM/VLM inference engine");
    println!();

    if max_kv_cache_capacity == Some(0) {
        return Err("--max-kv-cache-capacity must be positive".into());
    }
    let mut asset_map = std::collections::BTreeMap::new();
    for (name, path) in assets {
        if asset_map.insert(name.clone(), path.clone()).is_some() {
            return Err(format!("duplicate auxiliary asset: {name}"));
        }
    }
    let template_options = chat_options
        .map(|raw| {
            serde_json::from_str::<serde_json::Map<String, serde_json::Value>>(raw)
                .map_err(|e| format!("invalid --chat-options object: {e}"))
        })
        .transpose()?;
    let skip_special_tokens = !(keep_special_tokens
        || template_options
            .as_ref()
            .is_some_and(|options| options.contains_key("tools")));
    let htp = device == Device::Htp;
    if htp {
        if !cfg!(all(
            feature = "android-htp",
            target_os = "android",
            target_arch = "aarch64"
        )) {
            return Err("HTP requires an Android arm64 build with --features android-htp".into());
        }
        if model_name_override != Some("minicpm5")
            || model_dir.extension().and_then(|s| s.to_str()) != Some("gguf")
        {
            return Err(
                "HTP requires --model-name minicpm5 and a MiniCPM5 Q4_K_M .gguf file".into(),
            );
        }
        if dtype.is_some() {
            return Err("omit --dtype for HTP; the GGUF supplies the packed weight types".into());
        }
    }
    let model_name = match model_name_override {
        Some(name) => name.to_owned(),
        None => AutoModel::detect_model_name(model_dir)
            .map_err(|error| format!("Failed to detect model type: {error}"))?,
    };
    if image_path.is_some()
        && !matches!(
            model_name.as_str(),
            "qwen3_vl" | "qwen3vl" | "qwen38" | "qwen3_8" | "qwen3_5" | "qwen3_5_text"
        )
    {
        return Err(format!("Model `{model_name}` does not support image input"));
    }

    let tokenizer_root = if htp {
        model_dir.parent().unwrap_or_else(|| std::path::Path::new("."))
    } else {
        model_dir.as_path()
    };
    let tokenizer_path = tokenizer_root.join("tokenizer.json");
    println!("Loading tokenizer from {:?}...", tokenizer_path);
    let tok = Tokenizer::from_file(&tokenizer_path)
        .map_err(|error| format!("Failed to load tokenizer: {error}"))?;
    println!("Vocab size: {}", tok.vocab_size());

    let eos_token_id = tok.eos_token_id();
    if let Some(eos) = eos_token_id {
        println!("EOS token ID: {eos}");
    }

    // Model-specific processors turn raw media into tensors, while generation
    // itself always receives the model-neutral LlmInput request.
    let (tokens, prepared_image) = if let Some(image_path) = image_path {
        println!("Preprocessing image via the Hugging Face processor...");
        let (data, shape, grid, tokens) = preprocess_image(
            model_dir,
            image_path,
            prompt,
            system_prompt,
            template_options.as_ref(),
        )
        .map_err(|error| format!("Preprocessing failed: {error}"))?;
        println!(
            "pixel_values: {:?}, grid_thw: {:?}, prompt tokens: {}",
            shape,
            grid,
            tokens.len()
        );
        let pixels = Tensor::from_bf16(shape, &data)
            .map_err(|error| format!("Invalid processor output: {error}"))?;
        (tokens, Some((pixels, vec![grid])))
    } else {
        let tokens = if htp {
            encode_minicpm5_prompt(&tok, prompt, system_prompt, template_options.as_ref())?
        } else {
            encode_prompt(&tok, prompt, system_prompt, template_options.as_ref())
                .map_err(|error| format!("Failed to encode prompt: {error}"))?
        };
        (tokens, None)
    };

    let dtype_label = if htp {
        "checkpoint-native"
    } else {
        dtype.unwrap_or("fp32")
    };
    let text_weight_dtype = if htp {
        None
    } else {
        match dtype_label.to_ascii_lowercase().as_str() {
            "fp32" | "f32" => Some(DType::F32),
            "bf16" => Some(DType::BF16),
            other => {
                return Err(format!(
                    "Unsupported text weight dtype `{other}`; use fp32 or bf16"
                ))
            }
        }
    };
    let generation_overrides = override_generation_config
        .map(GenerationOptions::from_json_str)
        .transpose()
        .map_err(|error| format!("Invalid --override-generation-config: {error}"))?
        .unwrap_or_default();
    let options = LoadOptions {
        model_name: Some(model_name.clone()),
        model_variant: model_variant.map(str::to_owned),
        assets: asset_map,
        max_kv_cache_capacity,
        text_weight_dtype,
        generation_config: GenerationConfigSource::from_cli_value(generation_config),
        generation_overrides,
        max_context,
        ..LoadOptions::default()
    };

    println!(
        "Loading {model_name} from {:?}... (dtype: {dtype_label}, device: {device})",
        model_dir
    );
    let mut model = AutoModel::load_model(device, model_dir, &options)
        .map_err(|error| format!("Failed to load model: {error}"))?;
    if prepared_image.is_some() {
        match model.text_capabilities() {
            Ok(capabilities) if capabilities.image => {}
            Ok(_) => return Err(format!("Model `{model_name}` does not support image input")),
            Err(error) => return Err(format!("Cannot generate with this model: {error}")),
        }
    }
    println!("Model ready.");

    let input = match prepared_image.as_ref() {
        Some((pixels, grids)) => LlmInput::with_image(&tokens, ImageInput::new(pixels, grids)),
        None => LlmInput::text(&tokens),
    };

    let configured_eos = model
        .generation_defaults()
        .map_err(|error| format!("Cannot read generation defaults: {error}"))?
        .eos_token_ids
        .is_some();
    let effective_max_tokens = max_tokens
        .or(model
            .generation_defaults()
            .ok()
            .and_then(|defaults| defaults.max_new_tokens))
        .unwrap_or(GenerationOptions::DEFAULT_MAX_NEW_TOKENS);
    // Resolved the same way as `generation_options.eos_token_ids` below, so the
    // truncation note can tell budget exhaustion from a stop token. The
    // generated count includes EOS -- the loop pushes the sampled token and
    // fires the callback before the next iteration's EOS check -- so a stop
    // token landing on the final budgeted slot reaches `effective_max_tokens`
    // and a count-only test would call that truncated.
    let resolved_eos: Vec<u32> = if !eos_stop {
        Vec::new()
    } else if configured_eos {
        model
            .generation_defaults()
            .ok()
            .and_then(|defaults| defaults.eos_token_ids.clone())
            .unwrap_or_default()
    } else {
        eos_token_id.map(|id| vec![id]).unwrap_or_default()
    };

    println!();
    println!("Generating up to {effective_max_tokens} tokens...");
    // A Qwen-style template that opens a reasoning block leaves `<think>`
    // unterminated in the prompt. If the budget runs out before the model
    // closes it the visible output is reasoning with no answer, which reads as
    // a broken model rather than a truncated one, so say which it was.
    let prompt_opens_reasoning = tok
        .decode_with_options(&tokens, false)
        .map(
            |text| match (text.rfind("<think>"), text.rfind("</think>")) {
                (Some(open), Some(close)) => close < open,
                (Some(_), None) => true,
                _ => false,
            },
        )
        .unwrap_or(false);
    let stdout = std::io::stdout();
    let mut out = stdout.lock();
    let mut all_tokens = tokens.clone();

    let generation_options = GenerationOptions {
        max_new_tokens: max_tokens,
        eos_token_ids: if !eos_stop {
            Some(Vec::new())
        } else if configured_eos {
            None
        } else {
            eos_token_id.map(|id| vec![id])
        },
        sampling_mode: if sample {
            Some(SamplingMode::Random)
        } else if greedy {
            Some(SamplingMode::Greedy)
        } else {
            None
        },
        temperature,
        top_k,
        top_p,
        repetition_penalty,
        frequency_penalty,
        presence_penalty,
        seed,
        return_logprob: Some(false),
    };
    let output = model
        .generate_streaming_with_options(input, &generation_options, |token| {
            let token_id = token.token_id;
            all_tokens.push(token_id);
            if let Ok(text) = tok.decode_with_options(&all_tokens, skip_special_tokens) {
                let previous = tok
                    .decode_with_options(&all_tokens[..all_tokens.len() - 1], skip_special_tokens)
                    .unwrap_or_default();
                let delta = text.strip_prefix(&previous).unwrap_or(&text);
                print!("{delta}");
                out.flush().ok();
            }
        })
        .map_err(|error| format!("Generation failed: {error}"))?;

    println!();
    println!();
    // Hitting the budget is not the same as finishing, and the difference is
    // invisible in the printed text. Say which one happened, and when the
    // reasoning block is what consumed the budget, say that too.
    let generated = &all_tokens[tokens.len()..];
    if truncated_at_budget(generated, effective_max_tokens, &resolved_eos) {
        let closed_reasoning = tok
            .decode_with_options(generated, false)
            .map(|text| text.contains("</think>"))
            .unwrap_or(true);
        println!(
            "note: generation stopped at the {effective_max_tokens}-token budget rather than at \
             a stop token, so the output above is truncated. Raise --max-tokens."
        );
        if prompt_opens_reasoning && !closed_reasoning {
            println!(
                "      the budget ran out inside the reasoning block, so no answer was reached \
                 at all; --chat-options '{{\"enable_thinking\": false}}' answers directly."
            );
        }
        println!();
    }
    println!("{}", output.profile.summary());
    Ok(())
}

fn run_generate_image(
    model_dir: &PathBuf,
    model_name_override: Option<&str>,
    model_variant: Option<&str>,
    device: Device,
    request: &ImageRequest<'_>,
    output: &PathBuf,
) -> Result<(), String> {
    let model_name = match model_name_override {
        Some(name) => name.to_owned(),
        None => AutoModel::detect_model_name(model_dir)
            .map_err(|error| format!("Failed to detect model type: {error}"))?,
    };
    let options = LoadOptions {
        model_name: Some(model_name.clone()),
        model_variant: model_variant.map(str::to_owned),
        ..LoadOptions::default()
    };
    eprintln!("Loading {model_name} from {:?}...", model_dir);
    let started = std::time::Instant::now();
    let mut model = AutoModel::load_model(device, model_dir, &options)
        .map_err(|error| format!("Failed to load model: {error}"))?;
    eprintln!("Loaded in {:.2}s", started.elapsed().as_secs_f64());
    let started = std::time::Instant::now();
    let image = model
        .generate_image(request)
        .map_err(|error| format!("Image generation failed: {error}"))?;
    eprintln!("Generated in {:.2}s", started.elapsed().as_secs_f64());
    let mut ppm = format!("P6\n{} {}\n255\n", image.width, image.height).into_bytes();
    ppm.extend_from_slice(&image.rgb);
    std::fs::write(output, ppm)
        .map_err(|error| format!("Failed to write {}: {error}", output.display()))?;
    println!("{}", output.display());
    Ok(())
}

fn run_speak(
    model_dir: &PathBuf,
    model_name_override: Option<&str>,
    model_variant: Option<&str>,
    device: Device,
    request: &TtsRequest<'_>,
    output: &PathBuf,
) -> Result<(), String> {
    let model_name = match model_name_override {
        Some(name) => name.to_owned(),
        None => AutoModel::detect_model_name(model_dir)
            .map_err(|error| format!("Failed to detect model type: {error}"))?,
    };
    let options = LoadOptions {
        model_name: Some(model_name.clone()),
        model_variant: model_variant.map(str::to_owned),
        ..LoadOptions::default()
    };
    eprintln!("Loading {model_name} from {:?}...", model_dir);
    let started = std::time::Instant::now();
    let mut model = AutoModel::load_model(device, model_dir, &options)
        .map_err(|error| format!("Failed to load model: {error}"))?;
    eprintln!("Loaded in {:.2}s", started.elapsed().as_secs_f64());
    let started = std::time::Instant::now();
    let audio = model
        .synthesize(request)
        .map_err(|error| format!("TTS synthesis failed: {error}"))?;
    let seconds = audio.samples.len() as f64 / audio.channels as f64 / audio.sample_rate as f64;
    eprintln!(
        "Synthesized {seconds:.2}s of audio in {:.2}s{}",
        started.elapsed().as_secs_f64(),
        if audio.complete {
            ""
        } else {
            " (stopped at the length limit)"
        }
    );
    std::fs::write(output, float_wav(&audio))
        .map_err(|error| format!("Failed to write {}: {error}", output.display()))?;
    println!("{}", output.display());
    Ok(())
}

/// RIFF WAVE with IEEE float samples (format 3), so samples are stored exactly.
fn float_wav(audio: &apxinf_model::GeneratedAudio) -> Vec<u8> {
    let data = (audio.samples.len() * 4) as u32;
    let channels = audio.channels as u16;
    let mut out = Vec::with_capacity(44 + data as usize);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(36 + data).to_le_bytes());
    out.extend_from_slice(b"WAVEfmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&3u16.to_le_bytes());
    out.extend_from_slice(&channels.to_le_bytes());
    out.extend_from_slice(&audio.sample_rate.to_le_bytes());
    out.extend_from_slice(&(audio.sample_rate * 4 * channels as u32).to_le_bytes());
    out.extend_from_slice(&(4 * channels).to_le_bytes());
    out.extend_from_slice(&32u16.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data.to_le_bytes());
    for sample in &audio.samples {
        out.extend_from_slice(&sample.to_le_bytes());
    }
    out
}

#[cfg(test)]
mod wav_tests {
    use super::float_wav;
    use apxinf_model::GeneratedAudio;

    #[test]
    fn float_wav_header_describes_the_samples() {
        let audio = GeneratedAudio {
            sample_rate: 24000,
            channels: 1,
            samples: vec![0.5, -0.25, 1.0],
            complete: true,
        };
        let wav = float_wav(&audio);
        let u32_at = |i: usize| u32::from_le_bytes(wav[i..i + 4].try_into().unwrap());
        let u16_at = |i: usize| u16::from_le_bytes(wav[i..i + 2].try_into().unwrap());
        assert_eq!(
            (&wav[0..4], &wav[8..16], &wav[36..40]),
            (&b"RIFF"[..], &b"WAVEfmt "[..], &b"data"[..])
        );
        assert_eq!(
            (u32_at(4), u16_at(20), u16_at(22), u32_at(24)),
            (36 + 12, 3, 1, 24000)
        );
        assert_eq!(
            (u32_at(28), u16_at(32), u16_at(34), u32_at(40)),
            (96000, 4, 32, 12)
        );
        assert_eq!(f32::from_le_bytes(wav[48..52].try_into().unwrap()), -0.25);
    }
}

fn run_decide(
    model_dir: &PathBuf,
    prompt: &str,
    system_prompt: Option<&str>,
    device: Device,
    candidates: Option<usize>,
    mut options: LoadOptions,
) -> Result<(), String> {
    println!("apxinf — decision inference engine");
    println!();

    let model_name = match options.model_name.as_ref() {
        Some(name) => name.clone(),
        None => AutoModel::detect_model_name(model_dir)
            .map_err(|error| format!("Failed to detect model type: {error}"))?,
    };

    let tokenizer_path = model_dir.join("tokenizer.json");
    println!("Loading tokenizer from {:?}...", tokenizer_path);
    let tok = Tokenizer::from_file(&tokenizer_path)
        .map_err(|error| format!("Failed to load tokenizer: {error}"))?;
    println!("Vocab size: {}", tok.vocab_size());

    // d3_format.py requires exact Hugging Face chat-template bytes and disables
    // the Qwen thinking preamble. The legacy no-options path normalizes blank
    // lines, which changes the Decision 3 prompt contract.
    let template_options = serde_json::Map::from_iter([(
        "enable_thinking".to_string(),
        serde_json::Value::Bool(false),
    )]);
    let tokens = encode_prompt(&tok, prompt, system_prompt, Some(&template_options))
        .map_err(|error| format!("Failed to encode prompt: {error}"))?;
    println!("Prompt tokens: {}", tokens.len());

    options.model_name = Some(model_name.clone());

    println!("Loading {model_name} from {:?}...", model_dir);
    let mut model = AutoModel::load_model(device, model_dir, &options)
        .map_err(|error| format!("Failed to load model: {error}"))?;

    let code_names = model
        .decision_code_names()
        .map_err(|error| format!("Not a decision model: {error}"))?;
    let candidate_count = candidates.unwrap_or(code_names.len());
    if candidate_count == 0 || candidate_count > code_names.len() {
        return Err(format!(
            "--candidates {candidate_count} is outside 1..={}",
            code_names.len()
        ));
    }
    println!(
        "Codes: {} (scoring top {candidate_count})",
        code_names.len()
    );
    println!("Model ready.");
    println!();

    let output = model
        .decide(DecisionInput::text(&tokens, candidate_count))
        .map_err(|error| format!("Decision failed: {error}"))?;

    let selected = output
        .selected()
        .map_err(|error| format!("Invalid decision output: {error}"))?;
    println!(
        "selected: {}  token_id: {}  probability: {:.8}",
        selected.code, selected.token_id, selected.probability
    );
    println!();
    println!("top-5:");
    let mut top = output.scores;
    top.sort_by(|left, right| right.probability.total_cmp(&left.probability));
    for score in top.iter().take(5) {
        println!(
            "  {:<20}  token_id={:>6}  probability={:.8}",
            score.code, score.token_id, score.probability
        );
    }
    Ok(())
}

fn encode_minicpm5_prompt(
    tokenizer: &Tokenizer,
    prompt: &str,
    system: Option<&str>,
    options: Option<&serde_json::Map<String, serde_json::Value>>,
) -> Result<Vec<u32>, String> {
    if !tokenizer.has_chat_template() {
        return Err(
            "MiniCPM5 HTP CLI requires the official chat_template.jinja beside tokenizer.json"
                .into(),
        );
    }
    let mut messages = Vec::new();
    if let Some(system) = system {
        messages.push(ChatMessage::system(system));
    }
    messages.push(ChatMessage::user(prompt));
    let empty = serde_json::Map::new();
    let rendered = tokenizer
        .apply_chat_template_with_options(&messages, options.unwrap_or(&empty))
        .map_err(|error| format!("MiniCPM5 chat template: {error}"))?;
    // The template includes BOS; do not run the HF BOS postprocessor again.
    let ids = tokenizer
        .encode_with_special_tokens(&rendered, false)
        .map_err(|error| format!("MiniCPM5 tokenizer: {error}"))?;
    if ids.first() != Some(&0) || ids.get(1) == Some(&0) {
        return Err("MiniCPM5 chat template must emit one leading BOS (ID 0)".into());
    }
    Ok(ids)
}

fn encode_prompt(
    tokenizer: &Tokenizer,
    prompt: &str,
    system_prompt: Option<&str>,
    template_options: Option<&serde_json::Map<String, serde_json::Value>>,
) -> Result<Vec<u32>, String> {
    if tokenizer.has_chat_template() {
        let mut messages = Vec::new();
        if let Some(system) = system_prompt {
            messages.push(ChatMessage::system(system));
        }
        messages.push(ChatMessage::user(prompt));
        match template_options {
            Some(options) => tokenizer
                .apply_chat_template_with_options(&messages, options)
                .and_then(|text| tokenizer.encode(&text))
                .map_err(|error| error.to_string()),
            None => tokenizer
                .encode_chat(&messages)
                .map_err(|error| error.to_string()),
        }
    } else {
        tokenizer.encode(prompt).map_err(|error| error.to_string())
    }
}
/// Preprocess an image with the model's Hugging Face processor. Raw image
/// decoding and chat templating stay outside the model runtime; the resulting
/// borrowed tensor is attached to LlmInput for unified generation.
///
/// `template_options` are the `--chat-options` entries. They reach the
/// processor's own `apply_chat_template`, so template variables such as
/// `enable_thinking` and `tools` behave the same here as on the text path.
fn preprocess_image(
    model_dir: &PathBuf,
    image_path: &PathBuf,
    prompt: &str,
    system_prompt: Option<&str>,
    template_options: Option<&serde_json::Map<String, serde_json::Value>>,
) -> Result<(Vec<half::bf16>, Vec<usize>, [u32; 3], Vec<u32>), String> {
    use std::process::Command;

    let suffix = std::process::id();
    let pixel_path = std::env::temp_dir().join(format!("apxinf-cli-{suffix}-pixels.npy"));
    let metadata_path = std::env::temp_dir().join(format!("apxinf-cli-{suffix}-metadata.json"));
    let script = r#"
import json
import sys
import numpy as np
from transformers import AutoProcessor
from PIL import Image

model_dir, image_path, prompt, system, options_raw, pixel_path, metadata_path = sys.argv[1:]
processor = AutoProcessor.from_pretrained(model_dir, local_files_only=True)
image = Image.open(image_path).convert("RGB")
messages = []
if system:
    messages.append({
        "role": "system",
        "content": [{"type": "text", "text": system}],
    })
messages.append({
    "role": "user",
    "content": [
        {"type": "image", "image": image},
        {"type": "text", "text": prompt},
    ],
})
# Template variables only. The call's own structural arguments stay fixed,
# because this script depends on their exact values to read the outputs back.
options = json.loads(options_raw) if options_raw else {}
reserved = {"add_generation_prompt", "tokenize", "return_dict", "return_tensors"}
conflicts = sorted(reserved & set(options))
if conflicts:
    raise SystemExit(f"--chat-options cannot override {conflicts}")
inputs = processor.apply_chat_template(
    messages,
    add_generation_prompt=True,
    tokenize=True,
    return_dict=True,
    return_tensors="pt",
    **options,
)
pixels = inputs["pixel_values"].cpu().numpy().astype(np.float32)
grid = inputs["image_grid_thw"][0].cpu().numpy().tolist()
tokens = inputs["input_ids"][0].cpu().numpy().astype(np.int64).tolist()
np.save(pixel_path, pixels)
with open(metadata_path, "w") as output:
    json.dump({"grid": grid, "tokens": tokens}, output)
"#;
    let options_raw = match template_options {
        Some(options) => serde_json::to_string(options)
            .map_err(|error| format!("serialize chat options: {error}"))?,
        None => String::new(),
    };
    let python = std::env::var("APXINF_PYTHON").unwrap_or_else(|_| "python3".to_string());
    let output = Command::new(&python)
        .arg("-c")
        .arg(script)
        .arg(model_dir)
        .arg(image_path)
        .arg(prompt)
        .arg(system_prompt.unwrap_or(""))
        .arg(&options_raw)
        .arg(&pixel_path)
        .arg(&metadata_path)
        .output()
        .map_err(|error| format!("{python}: {error}"))?;
    if !output.status.success() {
        return Err(format!(
            "python preprocessing failed: {}",
            String::from_utf8_lossy(&output.stderr)
        ));
    }

    let metadata_raw = std::fs::read_to_string(&metadata_path)
        .map_err(|error| format!("read {}: {error}", metadata_path.display()))?;
    let metadata: serde_json::Value = serde_json::from_str(&metadata_raw)
        .map_err(|error| format!("parse {}: {error}", metadata_path.display()))?;
    let grid_values = metadata
        .get("grid")
        .and_then(serde_json::Value::as_array)
        .ok_or_else(|| "processor metadata has no grid array".to_string())?;
    if grid_values.len() != 3 {
        return Err(format!(
            "processor grid must have three values, got {}",
            grid_values.len()
        ));
    }
    let grid = [
        grid_values[0]
            .as_u64()
            .ok_or_else(|| "processor grid T is not an integer".to_string())? as u32,
        grid_values[1]
            .as_u64()
            .ok_or_else(|| "processor grid H is not an integer".to_string())? as u32,
        grid_values[2]
            .as_u64()
            .ok_or_else(|| "processor grid W is not an integer".to_string())? as u32,
    ];
    let tokens = metadata
        .get("tokens")
        .and_then(serde_json::Value::as_array)
        .ok_or_else(|| "processor metadata has no tokens array".to_string())?
        .iter()
        .map(|value| {
            value
                .as_u64()
                .map(|token| token as u32)
                .ok_or_else(|| "processor returned a non-integer token".to_string())
        })
        .collect::<Result<Vec<_>, _>>()?;
    let (pixel_shape, pixel_data) = read_npy_f32_to_bf16(&pixel_path)?;

    let _ = std::fs::remove_file(&pixel_path);
    let _ = std::fs::remove_file(&metadata_path);
    Ok((pixel_data, pixel_shape, grid, tokens))
}

/// Read a NumPy v1 f32 array and convert it to bf16.
fn read_npy_f32_to_bf16(path: &std::path::Path) -> Result<(Vec<usize>, Vec<half::bf16>), String> {
    use std::io::Read;

    let mut file =
        std::fs::File::open(path).map_err(|error| format!("open {}: {error}", path.display()))?;
    let mut buffer = Vec::new();
    file.read_to_end(&mut buffer)
        .map_err(|error| format!("read {}: {error}", path.display()))?;
    if buffer.len() < 10 || &buffer[..6] != b"\x93NUMPY" {
        return Err(format!("{} is not a NumPy array", path.display()));
    }
    if buffer[6] != 1 {
        return Err(format!(
            "{} uses unsupported NumPy format version {}",
            path.display(),
            buffer[6]
        ));
    }
    let header_len = u16::from_le_bytes([buffer[8], buffer[9]]) as usize;
    let data_start = 10usize
        .checked_add(header_len)
        .ok_or_else(|| "NumPy header length overflow".to_string())?;
    if data_start > buffer.len() {
        return Err("NumPy header exceeds file length".to_string());
    }
    let header = std::str::from_utf8(&buffer[10..data_start])
        .map_err(|error| format!("invalid NumPy header: {error}"))?;
    if !header.contains("<f4") {
        return Err("processor pixel array is not little-endian f32".to_string());
    }
    let shape = parse_npy_shape(header)?;
    let raw = &buffer[data_start..];
    let expected_bytes = shape.iter().product::<usize>() * std::mem::size_of::<f32>();
    if raw.len() != expected_bytes {
        return Err(format!(
            "NumPy payload has {} bytes, expected {expected_bytes}",
            raw.len()
        ));
    }
    let data = raw
        .chunks_exact(4)
        .map(|bytes| half::bf16::from_f32(f32::from_le_bytes(bytes.try_into().unwrap())))
        .collect();
    Ok((shape, data))
}

fn parse_npy_shape(header: &str) -> Result<Vec<usize>, String> {
    let shape_offset = header
        .find("shape")
        .ok_or_else(|| "NumPy header has no shape".to_string())?;
    let open_offset = header[shape_offset..]
        .find('(')
        .ok_or_else(|| "NumPy shape has no opening parenthesis".to_string())?;
    let shape_start = shape_offset + open_offset + 1;
    let close_offset = header[shape_start..]
        .find(')')
        .ok_or_else(|| "NumPy shape has no closing parenthesis".to_string())?;
    let shape_text = &header[shape_start..shape_start + close_offset];
    let shape = shape_text
        .split(',')
        .filter(|part| !part.trim().is_empty())
        .map(|part| {
            part.trim()
                .parse::<usize>()
                .map_err(|error| format!("invalid NumPy shape: {error}"))
        })
        .collect::<Result<Vec<_>, _>>()?;
    if shape.is_empty() {
        return Err("NumPy array has an empty shape".to_string());
    }
    Ok(shape)
}
fn run_test() {
    println!("apxinf — LLM inference engine (test mode)");
    println!();

    // ── CPU matmul smoke test ───────────────────────────────────────
    use apxinf_core::Tensor;

    let a = Tensor::from_f32(vec![2, 3], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
    let b = Tensor::from_f32(vec![3, 2], &[7.0, 8.0, 9.0, 10.0, 11.0, 12.0]).unwrap();
    let c_cpu = apxinf_cpu::CpuBackend.matmul(&a, &b).unwrap();
    println!("[CPU] A: {a}");
    println!("[CPU] B: {b}");
    println!("[CPU] C = A @ B: {c_cpu}");
    println!("[CPU] C data: {:?}", c_cpu.as_f32().unwrap());
    println!();

    #[cfg(feature = "cuda")]
    cuda_test();
}

#[cfg(feature = "cuda")]
fn cuda_test() {
    use apxinf_core::Tensor;
    use apxinf_cuda_new::{ops, transfers, CudaContext};
    use half::bf16;

    let ctx = match CudaContext::new(0) {
        Ok(ctx) => ctx,
        Err(e) => {
            println!("[CUDA] Not available: {e}");
            return;
        }
    };
    println!("[CUDA] Device: {}", ctx.device_id());

    // BF16 matmul smoke through the cuda-new L3 surface.
    let to_bf16 = |values: &[f32]| {
        values
            .iter()
            .map(|v| bf16::from_f32(*v))
            .collect::<Vec<_>>()
    };
    let a = Tensor::from_bf16(vec![2, 3], &to_bf16(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0])).unwrap();
    let b = Tensor::from_bf16(vec![3, 2], &to_bf16(&[7.0, 8.0, 9.0, 10.0, 11.0, 12.0])).unwrap();
    let a_gpu = transfers::to_cuda(&a, 0).unwrap();
    let b_gpu = transfers::to_cuda(&b, 0).unwrap();
    let c_gpu = ops::gemm::matmul(&ctx, &a_gpu, &b_gpu).unwrap();
    let c_cpu = transfers::to_cpu(&c_gpu).unwrap();
    println!("[CUDA] matmul (bf16): {:?}", c_cpu.to_f32_vec().unwrap());

    // SiLU
    let x = Tensor::from_bf16(vec![1, 4], &to_bf16(&[1.0, -1.0, 0.0, 2.0])).unwrap();
    let x_gpu = transfers::to_cuda(&x, 0).unwrap();
    let silu_gpu = ctx
        .allocate_output(x_gpu.shape().clone(), x_gpu.dtype())
        .unwrap();
    ops::elementwise_activation(&ctx, &x_gpu, &silu_gpu, ops::ElementwiseActivation::Silu).unwrap();
    let silu_cpu = transfers::to_cpu(&silu_gpu).unwrap();
    println!("[CUDA] silu: {:?}", silu_cpu.to_f32_vec().unwrap());

    // Add
    let a2 = Tensor::from_bf16(vec![1, 4], &to_bf16(&[1.0, 2.0, 3.0, 4.0])).unwrap();
    let b2 = Tensor::from_bf16(vec![1, 4], &to_bf16(&[5.0, 6.0, 7.0, 8.0])).unwrap();
    let a2_gpu = transfers::to_cuda(&a2, 0).unwrap();
    let b2_gpu = transfers::to_cuda(&b2, 0).unwrap();
    let add_gpu = ctx
        .allocate_output(a2_gpu.shape().clone(), a2_gpu.dtype())
        .unwrap();
    ops::elementwise::add(&ctx, &a2_gpu, &b2_gpu, &add_gpu).unwrap();
    let add_cpu = transfers::to_cpu(&add_gpu).unwrap();
    println!("[CUDA] add: {:?}", add_cpu.to_f32_vec().unwrap());

    // RMSNorm
    let input = Tensor::from_bf16(vec![1, 4], &to_bf16(&[1.0, 2.0, 3.0, 4.0])).unwrap();
    let weight = Tensor::from_bf16(vec![4], &to_bf16(&[1.0, 1.0, 1.0, 1.0])).unwrap();
    let input_gpu = transfers::to_cuda(&input, 0).unwrap();
    let weight_gpu = transfers::to_cuda(&weight, 0).unwrap();
    let norm_gpu = ctx
        .allocate_output(input_gpu.shape().clone(), input_gpu.dtype())
        .unwrap();
    ops::norm::norm(
        &ctx,
        ops::NormArgs::rms(&input_gpu, &weight_gpu, &norm_gpu, 1e-5),
    )
    .unwrap();
    let norm_cpu = transfers::to_cpu(&norm_gpu).unwrap();
    println!("[CUDA] rms_norm: {:?}", norm_cpu.to_f32_vec().unwrap());

    println!("[CUDA] All kernel tests completed.");
}
