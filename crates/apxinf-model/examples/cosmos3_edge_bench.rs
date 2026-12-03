//! Checkpoint-free Cosmos3-Edge BF16 request benchmark.
//!
//! cosmos3_edge_bench OUTPUT_JSON [--seed N] [--device N] [--recipes DIR]
//!     [--autotune] [--warmup N] [--iterations N] [--eager] [--profile]
//!
//! RGB, cached-prompt ID and standard-normal joint noise are generated
//! deterministically from the seed and validated against the loaded runtime's
//! contract. Trained weights are not read: latency depends only on the pinned
//! geometry and dtype, so the declared workload can be timed without assets.
//! Timings cover request upload, Graph replay, output publication and
//! synchronization; input generation, loading, and preparation are outside.
//! --profile brackets the timed region with cudaProfilerStart/Stop for nsys.
use apxinf_core::{standard_normal_f32, uniform_f32, DType, Device, Error, Result, RngKey, Tensor};
use apxinf_cuda_new::CudaBuffer;
use apxinf_model::{
    AutoModel, ExecutionPolicy, ImageLayout, LoadOptions, Observation, SyntheticWeights,
    VisionObservation, VlaContract, VlaMetadata, VlaRequest,
};
use std::{path::PathBuf, time::Instant};

type BenchResult<T> = std::result::Result<T, Box<dyn std::error::Error>>;

const USAGE: &str = "usage: cosmos3_edge_bench OUTPUT_JSON [--seed N] [--device N] [--recipes DIR] [--autotune] [--warmup N] [--iterations N] [--eager] [--profile]";

struct Arguments {
    output: PathBuf,
    seed: u64,
    device: usize,
    warmup: usize,
    iterations: usize,
    autotune: bool,
    eager: bool,
    profile: bool,
    recipes: Option<PathBuf>,
}

impl Arguments {
    fn parse(values: impl IntoIterator<Item = String>) -> BenchResult<Self> {
        let mut values = values.into_iter();
        let mut args = Self {
            output: PathBuf::from(values.next().ok_or(USAGE)?),
            seed: 0,
            device: 0,
            warmup: 5,
            iterations: 20,
            autotune: false,
            eager: false,
            profile: false,
            recipes: None,
        };
        while let Some(value) = values.next() {
            match value.as_str() {
                "--seed" => args.seed = values.next().ok_or(USAGE)?.parse()?,
                "--device" => args.device = values.next().ok_or(USAGE)?.parse()?,
                "--recipes" => args.recipes = Some(PathBuf::from(values.next().ok_or(USAGE)?)),
                "--warmup" => args.warmup = values.next().ok_or(USAGE)?.parse()?,
                "--iterations" => args.iterations = values.next().ok_or(USAGE)?.parse()?,
                "--autotune" => args.autotune = true,
                "--eager" => args.eager = true,
                "--profile" => args.profile = true,
                other => return Err(format!("unknown argument {other}; {USAGE}").into()),
            }
        }
        if args.warmup == 0 || args.iterations == 0 {
            return Err("warmup and iterations must be positive".into());
        }
        Ok(args)
    }
}

struct Inputs {
    observation: Observation,
    noise: Tensor,
}

/// Deterministic inputs checked against the runtime's own contract, so a
/// geometry change in the model cannot silently change what is being timed.
fn generated_inputs(contract: VlaContract, latent_shape: Vec<usize>, seed: u64) -> Result<Inputs> {
    // The profile is rectangular, so the pinned config — not the square
    // `image_size` summary — is the geometry source.
    let config = apxinf_model::cuda_cosmos3_edge::Cosmos3EdgeConfig::benchmark_config();
    let (height, width) = (config.image_size[0], config.image_size[1]);
    let pixels = contract.num_views * height * width;
    if !contract.accepts_rgb_u8
        || contract.num_views != 1
        || contract.patch_size != 1
        || contract.patch_shape != [pixels, 3]
        || contract.max_token_len != 1
        || latent_shape.is_empty()
        || latent_shape.contains(&0)
    {
        return Err(Error::Other(
            "loaded runtime does not match the pinned Cosmos3-Edge RGB profile".into(),
        ));
    }
    // Independent streams keep a geometry change from changing the noise.
    let rgb = RngKey::new(seed, 0, 0);
    let bytes = (0..pixels * 3)
        .map(|index| (uniform_f32(rgb, index as u64) * 256.0) as u8)
        .collect();
    let noise = Tensor::from_f32(
        latent_shape.clone(),
        &standard_normal_f32(latent_shape.iter().product(), RngKey::new(seed, 2, 0)),
    )?;
    Ok(Inputs {
        observation: Observation {
            vision: VisionObservation::RgbU8 {
                bytes,
                layout: ImageLayout::Nhwc,
            },
            token_ids: vec![0],
            state: None,
            action_mask: None,
        },
        noise,
    })
}

fn host(tensor: &Tensor) -> Result<Vec<f32>> {
    if tensor.dtype() != DType::F32 {
        return Err(Error::Other(
            "Cosmos3-Edge benchmark expects FP32 actions".into(),
        ));
    }
    let mut bytes = vec![0; tensor.size_in_bytes()];
    CudaBuffer::from_tensor(tensor)
        .map_err(Error::Cuda)?
        .copy_to_host(&mut bytes)
        .map_err(Error::Cuda)?;
    Ok(bytes
        .chunks_exact(4)
        .map(|value| f32::from_ne_bytes(value.try_into().unwrap()))
        .collect())
}

fn percentile(sorted: &[f64], q: f64) -> f64 {
    let position = (sorted.len() - 1) as f64 * q;
    let lower = position.floor() as usize;
    let upper = position.ceil() as usize;
    sorted[lower] + (sorted[upper] - sorted[lower]) * (position - lower as f64)
}

fn main() -> BenchResult<()> {
    let args = Arguments::parse(std::env::args().skip(1))?;
    let loaded = AutoModel::load_model(
        Device::Cuda(args.device),
        &PathBuf::from("synthetic"),
        &LoadOptions {
            model_name: Some("cosmos3-edge".into()),
            model_variant: Some("bf16".into()),
            synthetic: Some(SyntheticWeights { seed: args.seed }),
            autotune: args.autotune,
            tuning_path: args.recipes.clone(),
            ..Default::default()
        },
    )?;
    let runtime = loaded.vla()?;
    let inputs = generated_inputs(
        runtime.contract(),
        runtime.initial_latent_shape(),
        args.seed,
    )?;
    let request = VlaRequest::provided_with_metadata(
        &inputs.observation,
        &inputs.noise,
        VlaMetadata::default(),
    );
    let policy = if args.eager {
        ExecutionPolicy::Eager
    } else {
        ExecutionPolicy::RequireGraph
    };
    let plan = runtime.prepare_for(&request, policy)?;
    let action_shape = runtime.action_shape();
    let first_action = plan.run(&request)?;
    let first = host(first_action.tensor())?;
    if first_action.tensor().shape().dims() != action_shape
        || first.len() != action_shape.iter().product::<usize>()
        || first.iter().any(|value| !value.is_finite())
    {
        return Err("runtime returned an invalid action shape or nonfinite actions".into());
    }
    for _ in 0..args.warmup {
        plan.run(&request)?;
    }
    if args.profile {
        apxinf_cuda_new::profiler::start()?;
    }
    let mut milliseconds = Vec::with_capacity(args.iterations);
    let mut last = None;
    for _ in 0..args.iterations {
        let start = Instant::now();
        last = Some(plan.run(&request)?);
        milliseconds.push(start.elapsed().as_secs_f64() * 1000.0);
    }
    if args.profile {
        apxinf_cuda_new::profiler::stop()?;
    }
    let final_action = host(last.as_ref().unwrap().tensor())?;
    if final_action.len() != first.len()
        || final_action
            .iter()
            .zip(&first)
            .any(|(a, b)| a.to_bits() != b.to_bits())
    {
        return Err("fixed-input graph replay changed actions".into());
    }
    let mut sorted = milliseconds.clone();
    sorted.sort_by(f64::total_cmp);
    let result = serde_json::json!({
        "schema": "apxinf.cosmos3-edge.benchmark.v1",
        "model_type": "cosmos3-edge",
        "model_variant": "bf16",
        "weights": "synthetic",
        "workload": "pinned-droid-pbr-geometry",
        "device": args.device,
        "input_source": "deterministic-random",
        "seed": args.seed,
        "accuracy_claim": false,
        "scope": "request binding, model Graph, independent Action publication and synchronization; excludes input generation, loading, preparation and D2H conversion",
        "preparation_status": format!("{:?}", plan.status()),
        "input": {"rgb_shape": [1, 544, 736, 3],
                  "noise_shape": inputs.noise.shape().dims()},
        "action_shape": action_shape,
        "warmup": args.warmup,
        "iterations": args.iterations,
        "milliseconds": milliseconds,
        "median_ms": percentile(&sorted, 0.5),
        "p95_ms": percentile(&sorted, 0.95),
        "fixed_replay_bitwise": true,
        "actions": first,
    });
    if let Some(parent) = args.output.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(&args.output, serde_json::to_vec_pretty(&result)?)?;
    println!("{}", serde_json::to_string(&result)?);
    Ok(())
}
