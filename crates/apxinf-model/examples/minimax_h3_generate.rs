//! Generate one MiniMax-H3 clip (video and audio) from a prompt and write it as raw files, timing each request.
//!
//! ```text
//! cargo run --release -p apxinf-model --features cuda --example minimax_h3_generate -- \
//!     --package /models/h3-pkg --prompt "A red fox trotting through a snowy pine forest, birds singing." \
//!     --width 768 --height 448 --frames 22 --steps 4 --seed 42 --repeat 2 --output fox
//! ```
//! For native Metal use `--metal --package /models/MiniMax-H3` with the original FL2VA partition.
//! Optional `--turbo-lora FILE` selects four steps. Add `--lora FILE --lora-scale 0.5` for a style.
//! `--output fox` writes `fox.rgb` (RGB8 frames, `frames x height x width x 3`), `fox.pcm` (little-endian `f32`, interleaved stereo) and
//! `fox.json` with the geometry. The CUDA package directory holds `apxinf_h3.json` (see `cuda_minimax_h3::package`). To make a playable file:
//! `ffmpeg -f rawvideo -pix_fmt rgb24 -s WxH -r 24 -i fox.rgb -f f32le -ar 32000 -ac 2 -i fox.pcm -c:v libx264 -pix_fmt yuv420p -c:a aac fox.mp4`.
use std::io::Write;
use std::path::PathBuf;
use std::time::Instant;

use apxinf_core::Device;
use apxinf_model::{AutoModel, LoadOptions, VideoRequest};

struct Arguments {
    package: PathBuf,
    /// One or more prompts; request `i` uses prompt `i % len`, so several prompts measure a cold text stage after the first round.
    prompts: Vec<String>,
    width: usize,
    height: usize,
    frames: usize,
    steps: Option<usize>,
    seed: u64,
    repeat: usize,
    device: usize,
    metal: bool,
    turbo_lora: Option<PathBuf>,
    lora: Option<PathBuf>,
    lora_scale: Option<f32>,
    lora_layout: Option<String>,
    cache_dit: bool,
    first_rgb: Option<PathBuf>,
    last_rgb: Option<PathBuf>,
    autotune: bool,
    output: Option<PathBuf>,
}

fn parse_arguments(input: impl IntoIterator<Item = String>) -> Result<Arguments, String> {
    let mut args = Arguments {
        package: PathBuf::new(),
        prompts: Vec::new(),
        width: 768,
        height: 448,
        frames: 22,
        steps: None,
        seed: 42,
        repeat: 1,
        device: 0,
        metal: false,
        turbo_lora: None,
        lora: None,
        lora_scale: None,
        lora_layout: None,
        cache_dit: false,
        first_rgb: None,
        last_rgb: None,
        autotune: true,
        output: None,
    };
    let mut it = input.into_iter();
    while let Some(flag) = it.next() {
        let mut value = |name: &str| it.next().ok_or_else(|| format!("{name} needs a value"));
        let number = |name: &str, text: String| {
            text.parse::<usize>()
                .map_err(|_| format!("{name}: `{text}` is not a number"))
        };
        match flag.as_str() {
            "--package" => args.package = PathBuf::from(value("--package")?),
            "--prompt" => args.prompts.push(value("--prompt")?),
            "--width" => args.width = number("--width", value("--width")?)?,
            "--height" => args.height = number("--height", value("--height")?)?,
            "--frames" => args.frames = number("--frames", value("--frames")?)?,
            "--steps" => args.steps = Some(number("--steps", value("--steps")?)?),
            "--seed" => {
                args.seed = value("--seed")?
                    .parse()
                    .map_err(|_| "--seed must be an integer".to_string())?
            }
            "--repeat" => args.repeat = number("--repeat", value("--repeat")?)?.max(1),
            "--device" => args.device = number("--device", value("--device")?)?,
            "--metal" => args.metal = true,
            "--cache-dit" => args.cache_dit = true,
            "--lora-layout" if args.lora_layout.is_none() => {
                let layout = value("--lora-layout")?;
                if !matches!(layout.as_str(), "comfyui" | "native") {
                    return Err("--lora-layout must be comfyui or native".into());
                }
                args.lora_layout = Some(layout);
            }
            "--turbo-lora" if args.turbo_lora.is_none() => {
                args.turbo_lora = Some(value("--turbo-lora")?.into())
            }
            "--lora" if args.lora.is_none() => args.lora = Some(value("--lora")?.into()),
            "--lora-scale" if args.lora_scale.is_none() => {
                let scale = value("--lora-scale")?
                    .parse::<f32>()
                    .map_err(|_| "invalid --lora-scale")?;
                if !scale.is_finite() {
                    return Err("--lora-scale must be finite".into());
                }
                args.lora_scale = Some(scale);
            }
            "--lora" | "--lora-scale" | "--lora-layout" | "--turbo-lora" => {
                return Err(format!("duplicate {flag}"))
            }
            "--first-rgb" => args.first_rgb = Some(value("--first-rgb")?.into()),
            "--last-rgb" => args.last_rgb = Some(value("--last-rgb")?.into()),
            "--no-autotune" => args.autotune = false,
            "--output" => args.output = Some(PathBuf::from(value("--output")?)),
            other => return Err(format!("unknown argument `{other}`")),
        }
    }
    if args.package.as_os_str().is_empty() {
        return Err("--package <dir> is required".into());
    }
    if args.last_rgb.is_some() && args.first_rgb.is_none() {
        return Err("--last-rgb requires --first-rgb".into());
    }
    if args.first_rgb.is_some() && !args.metal {
        return Err("frame conditioning requires --metal".into());
    }
    if args.cache_dit && !args.metal {
        return Err("--cache-dit requires --metal".into());
    }
    if args.lora_layout.is_some() && args.lora.is_none() {
        return Err("--lora-layout requires --lora".into());
    }
    if args.turbo_lora.is_some() && !args.metal {
        return Err("--turbo-lora requires --metal".into());
    }
    if args.metal {
        let expected = if args.turbo_lora.is_some() { 4 } else { 20 };
        if args.steps.is_some_and(|value| value != expected) {
            return Err(format!(
                "selected Metal adapters require --steps {expected}"
            ));
        }
        args.steps = Some(expected);
    }
    if args.lora.is_some() && !args.metal {
        return Err("--lora requires --metal".into());
    }
    if args.lora_scale.is_some() && args.lora.is_none() {
        return Err("--lora-scale requires --lora".into());
    }
    if args.prompts.is_empty() {
        args.prompts
            .push("A red fox trotting through a snowy pine forest, birds singing.".into());
    }
    Ok(args)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = parse_arguments(std::env::args().skip(1)).map_err(|e| {
        format!("{e}\nusage: minimax_h3_generate --package DIR [--metal [--cache-dit] [--turbo-lora FILE] [--lora FILE [--lora-scale S] [--lora-layout comfyui|native]]] [--device INDEX] [--prompt TEXT (repeatable)] [--width W --height H] [--frames N] [--steps N] [--seed N] [--first-rgb FILE [--last-rgb FILE]] [--repeat N] [--output PREFIX]")
    })?;
    let device = if args.metal {
        Device::Metal(args.device)
    } else {
        Device::Cuda(args.device)
    };
    let first = args.first_rgb.as_ref().map(std::fs::read).transpose()?;
    let last_frame = args.last_rgb.as_ref().map(std::fs::read).transpose()?;
    let mut options = LoadOptions {
        weight_layout_budget_bytes: args.cache_dit.then_some(18 << 30),
        model_variant: args.lora_scale.map(|s| format!("lora:{s}")),
        autotune: args.autotune && !args.metal,
        ..LoadOptions::default()
    };
    if let Some(path) = args.turbo_lora {
        options.assets.insert("turbo_lora".into(), path);
    }
    if let Some(path) = args.lora {
        let slot = if args.lora_layout.as_deref() == Some("native") {
            "lora_native"
        } else {
            "lora"
        };
        options.assets.insert(slot.into(), path);
    }
    let started = Instant::now();
    let mut model = AutoModel::load_model(device, &args.package, &options)?;
    println!("load {:.1} s", started.elapsed().as_secs_f64());
    let mut last = None;
    for repeat in 0..args.repeat {
        let prompt = &args.prompts[repeat % args.prompts.len()];
        let request = VideoRequest {
            prompt,
            width: args.width,
            height: args.height,
            frames: args.frames,
            seed: args.seed,
            steps: args.steps.unwrap_or(4),
        };
        let started = Instant::now();
        let clip = if let Some(rgb) = first.as_deref() {
            let mut conditioned = request.with_first_frame(rgb)?;
            if let Some(last_rgb) = last_frame.as_deref() {
                conditioned = conditioned.with_last_frame(last_rgb)?;
            }
            model.generate_conditioned_video(&conditioned)?
        } else {
            model.generate_video(&request)?
        };
        println!(
            "request {repeat}: {}x{} x {} frames + {:.2} s of {}-channel audio in {:.2} s",
            clip.width,
            clip.height,
            clip.frames,
            clip.audio.len() as f64 / clip.audio_channels as f64 / clip.audio_sample_rate as f64,
            clip.audio_channels,
            started.elapsed().as_secs_f64()
        );
        last = Some(clip);
    }
    if let (Some(prefix), Some(clip)) = (&args.output, last) {
        let with = |ext: &str| {
            let mut name = prefix.clone().into_os_string();
            name.push(ext);
            PathBuf::from(name)
        };
        std::fs::File::create(with(".rgb"))?.write_all(&clip.rgb)?;
        let pcm: Vec<u8> = clip.audio.iter().flat_map(|v| v.to_le_bytes()).collect();
        std::fs::File::create(with(".pcm"))?.write_all(&pcm)?;
        std::fs::write(
            with(".json"),
            format!(
                "{{\"width\":{},\"height\":{},\"frames\":{},\"frame_rate\":{},\"audio_sample_rate\":{},\"audio_channels\":{}}}\n",
                clip.width, clip.height, clip.frames, clip.frame_rate, clip.audio_sample_rate, clip.audio_channels
            ),
        )?;
        println!("wrote {0}.rgb, {0}.pcm and {0}.json", prefix.display());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(flags: &[&str]) -> Result<Arguments, String> {
        let args = ["--package", "model"]
            .into_iter()
            .chain(flags.iter().copied());
        parse_arguments(args.map(str::to_owned))
    }

    #[test]
    fn metal_selects_the_schedule_by_adapter() {
        assert_eq!(parse(&["--metal"]).unwrap().steps, Some(20));
        assert_eq!(
            parse(&["--metal", "--lora", "vhs"]).unwrap().steps,
            Some(20)
        );
        let args = parse(&[
            "--metal",
            "--lora",
            "vhs",
            "--lora-scale",
            "0.5",
            "--turbo-lora",
            "fast",
            "--cache-dit",
        ])
        .unwrap();
        assert_eq!(args.steps, Some(4));
        assert_eq!(args.lora_scale, Some(0.5));
        assert!(args.cache_dit);
        assert_eq!(parse(&["--steps", "8"]).unwrap().steps, Some(8));
    }

    #[test]
    fn rejects_incompatible_options_before_opening_files() {
        for flags in [
            &["--metal", "--steps", "4"][..],
            &["--metal", "--turbo-lora", "fast", "--steps", "20"],
            &["--metal", "--turbo-lora", "one", "--turbo-lora", "two"],
            &["--metal", "--lora-layout", "native"],
            &["--metal", "--lora", "style", "--lora-layout", "guess"],
            &["--metal", "--turbo-lora", "fast", "--lora-scale", "0.5"],
            &["--metal", "--lora", "vhs", "--lora-scale", "NaN"],
            &["--turbo-lora", "fast"],
            &["--cache-dit"],
        ] {
            assert!(parse(flags).is_err(), "{flags:?}");
        }
    }
}
