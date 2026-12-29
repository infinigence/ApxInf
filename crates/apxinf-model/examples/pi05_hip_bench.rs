//! π0.5 on HIP against fixture inputs: accuracy against a reference, latency
//! under the graph policy (with an eager fallback and a graph-vs-eager
//! bit-identity check), and optionally every intermediate stage for comparison
//! with CUDA.
//!
//! Inference goes through the same path AutoModel and Python use —
//! `hip_pi05::load_runner`, a prepared plan, `run` — so what is measured and
//! gated here is what a policy gets. The gate is `pi05_bench`'s BF16 one:
//! cosine >= 0.999 and relative L2 <= 0.05 against `--reference`.
//!
//! ```text
//! pi05_hip_bench <checkpoint> [--views N] [--action-horizon N] [--token-count T]
//!     [--iterations N] [--image-input nhwc|patches]
//!     [--images-u8 <raw>] [--token-ids-u32le <raw>] [--noise-bf16-u16le <raw>]
//!     [--reference <json>] [--dump-stages <dir>]
//! ```
//!
//! `--dump-stages` additionally runs the model's stage methods, synchronizing
//! after each to time it, and writes the files `pi05_stage_dump` writes on CUDA
//! (compare them with `scripts/compare_pi05_stages.py`).

#[path = "support/pi05_fixtures.rs"]
mod fixtures;

use std::path::{Path, PathBuf};
use std::time::Instant;

use apxinf_core::{DType, RngKey, Tensor};
use apxinf_hip::native::{self, HipArena, HipDeviceBytes};
use apxinf_model::hip_pi05::{load_runner, Config, HipPi05Model};
use apxinf_model::vla::{
    ExecutionPolicy, ImageLayout, Observation, PreparedInference, VisionObservation, VlaRequest,
};
use apxinf_model::LoadOptions;
use fixtures::{
    latency_json, metrics, passes_bf16_gate, reference_actions, write_npy, AnyResult, Fixture,
    Geometry,
};

fn bf16_tensor(shape: Vec<usize>, values: &[f32]) -> AnyResult<Tensor> {
    let values: Vec<half::bf16> = values.iter().map(|&v| half::bf16::from_f32(v)).collect();
    Ok(Tensor::from_bf16(shape, &values)?)
}

fn main() -> AnyResult<()> {
    let args: Vec<String> = std::env::args().collect();
    let flag = |name: &str| {
        args.iter()
            .position(|a| a == name)
            .and_then(|i| args.get(i + 1))
            .cloned()
    };
    let usage = "usage: pi05_hip_bench <checkpoint> [--views N] [--action-horizon N] [--token-count T] \
                 [--iterations N] [--image-input nhwc|patches] [--images-u8 <raw>] \
                 [--token-ids-u32le <raw>] [--noise-bf16-u16le <raw>] [--reference <json>] [--dump-stages <dir>]";
    let checkpoint = args.get(1).filter(|a| !a.starts_with("--")).ok_or(usage)?;
    let token_count: usize = flag("--token-count").map_or(Ok(10), |v| v.parse())?;
    let iterations: usize = flag("--iterations").map_or(Ok(30), |v| v.parse())?;
    let rgb = match flag("--image-input").as_deref() {
        None | Some("nhwc") => true,
        Some("patches") => false,
        Some(other) => {
            return Err(format!("--image-input must be nhwc or patches, got {other}").into())
        }
    };

    let source = Path::new(checkpoint);
    let root = if source.is_dir() {
        source
    } else {
        source.parent().unwrap_or(Path::new("."))
    };
    // Resolve the checkpoint config with the view/horizon overrides, as the
    // port reads it, and hand it to the loader.
    let mut config = match root.join("config.json") {
        path if path.is_file() => Config::from_json_file(&path)?,
        _ => Config::default(),
    };
    if let Some(views) = flag("--views") {
        config.num_views = views.parse()?;
    }
    if let Some(horizon) = flag("--action-horizon") {
        config.action_horizon = horizon.parse()?;
    }
    config.validate()?;

    let ctx = std::sync::Arc::new(apxinf_hip::HipContext::new(0)?);
    eprintln!(
        "loading π0.5 checkpoint onto {} ({})...",
        ctx.caps().name,
        ctx.caps().arch
    );
    let started = Instant::now();
    let runner = load_runner(
        source,
        std::sync::Arc::clone(&ctx),
        &LoadOptions::default(),
        Some(config),
    )?;
    let load_seconds = started.elapsed().as_secs_f64();
    let config: &Config = runner.model().config();
    let geometry = Geometry {
        views: config.num_views,
        image_size: config.image_size,
        patch_size: config.patch_size,
        action_horizon: config.action_horizon,
        action_dim: config.action_dim,
    };

    let fixture = Fixture::load(
        geometry,
        token_count,
        flag("--images-u8").as_deref(),
        flag("--token-ids-u32le").as_deref(),
        flag("--noise-bf16-u16le").as_deref(),
    )?;
    let noise_shape = vec![config.action_horizon, config.action_dim];
    let patch_shape = vec![config.patch_rows(), config.patch_width()];
    let noise = bf16_tensor(noise_shape.clone(), &fixture.noise)?;
    let observation = Observation {
        vision: if rgb {
            VisionObservation::RgbU8 {
                bytes: fixture.images.clone(),
                layout: ImageLayout::Nhwc,
            }
        } else {
            VisionObservation::Patches(Tensor::from_bf16(
                patch_shape.clone(),
                &fixture.patches(geometry),
            )?)
        },
        token_ids: fixture.token_ids.clone(),
        state: None,
        action_mask: None,
    };
    let request = VlaRequest::provided(&observation, &noise);

    let prepared = runner.prepare_plan(&observation.inference_spec(), ExecutionPolicy::PreferGraph)?;
    let started = Instant::now();
    let first = ctx.to_cpu(prepared.run(&request)?.tensor())?.to_f32_vec()?;
    let first_ms = started.elapsed().as_secs_f64() * 1e3;

    // Same-process, interleaved A/B against an eager plan: on this machine a
    // cross-run comparison is worthless (compute-bound families drift with
    // the core-clock state within a day), so each iteration runs the graph
    // replay and the eager forward back to back in the same window.
    let eager = runner.prepare_plan(&observation.inference_spec(), ExecutionPolicy::Eager)?;
    // A streaming plan carries a buffer across inferences, so the extra run
    // above leaves the graph plan one step ahead of the eager one, and the
    // bit-identity check below would compare two different chunks. Put both
    // back at a cold start so they advance in lockstep.
    if config.streaming() {
        prepared.reset_state(RngKey::new(0, 0, 0))?;
    }
    let mut samples = Vec::with_capacity(iterations);
    let mut eager_samples = Vec::with_capacity(iterations);
    let mut actions = first.clone();
    // Require exact bit-identity (`to_bits()`) across every measured graph vs
    // eager pair: `iterations == 0` has no pair to falsify it, and any single
    // non-identical iteration latches false for the whole run.
    let mut graph_vs_eager_bit_identical = true;
    for _ in 0..iterations {
        let started = Instant::now();
        let action = prepared.run(&request)?;
        ctx.synchronize()?;
        samples.push(started.elapsed().as_secs_f64() * 1e3);
        actions = ctx.to_cpu(action.tensor())?.to_f32_vec()?;
        let started = Instant::now();
        let action = eager.run(&request)?;
        ctx.synchronize()?;
        eager_samples.push(started.elapsed().as_secs_f64() * 1e3);
        let eager_actions = ctx.to_cpu(action.tensor())?.to_f32_vec()?;
        graph_vs_eager_bit_identical &=
            same_f32_bits(&actions, &eager_actions);
    }
    // A streaming plan's first inference is a cold start that emits zeros by
    // contract, so every later chunk scores cosine 0 against it. Say nothing
    // rather than report a number that reads like a failure.
    let repeat = if config.streaming() {
        None
    } else {
        Some(metrics(&actions, &first)?)
    };

    let (replays, nodes) = prepared.graph_usage();
    if nodes > 0 {
        eprintln!(
            "HIP graph: {nodes} nodes, {replays} of the runs replayed from it, \
             graph-vs-eager bit-identical: {graph_vs_eager_bit_identical}"
        );
    } else {
        eprintln!(
            "HIP graph: NOT captured; preparation fell back to eager. The forward is \
             host-submission-bound; see the apxinf-hip message above."
        );
    }

    let reference = flag("--reference")
        .map(|path| reference_actions(&path, geometry))
        .transpose()?;
    let reference = reference
        .as_ref()
        .map(|expected| metrics(&actions, expected))
        .transpose()?;
    let passed = reference.as_ref().is_none_or(passes_bf16_gate)
        && actions.iter().all(|v| v.is_finite())
        && graph_vs_eager_bit_identical;

    let stages = match flag("--dump-stages") {
        Some(dir) => Some(dump_stages(
            runner.model(),
            &fixture,
            token_count,
            &PathBuf::from(dir),
        )?),
        None => None,
    };

    println!(
        "{}",
        serde_json::to_string_pretty(&serde_json::json!({
            "passed": passed,
            "device": format!("{} ({})", ctx.caps().name, ctx.caps().arch),
            "model_variant": "bf16",
            "execution": if nodes > 0 { "graph" } else { "eager" },
            "graph_nodes": nodes,
            "graph_replays": replays,
            "graph_vs_eager_bit_identical": graph_vs_eager_bit_identical,
            "streaming": config.streaming(),
            "buffer_rows": config.buffer_rows(),
            "views": config.num_views,
            "action_horizon": config.action_horizon,
            "token_count": token_count,
            "image_input": if rgb { "rgb_u8_nhwc" } else { "patches" },
            "load_seconds": load_seconds,
            "first_run_ms": first_ms,
            "latency_ms": latency_json(&samples),
            "latency_ms_eager": latency_json(&eager_samples),
            "repeat_vs_first": repeat,
            "reference": reference,
            "stages": stages,
            "output_abs_checksum": actions.iter().map(|v| f64::from(v.abs())).sum::<f64>(),
        }))?
    );
    if !passed {
        std::process::exit(1);
    }
    Ok(())
}

/// Run the stages one at a time, synchronizing after each to time it, and
/// write each stage's output.
fn dump_stages(
    model: &HipPi05Model,
    fixture: &Fixture,
    token_count: usize,
    out: &Path,
) -> AnyResult<serde_json::Value> {
    let ctx = model.context();
    let config = model.config();
    let arena = HipArena::new(ctx, HipPi05Model::arena_bytes(config, token_count))?;
    let images = HipDeviceBytes::new(ctx, fixture.images.len())?;
    images.upload(&fixture.images)?;
    let token_ids = HipDeviceBytes::new(ctx, token_count * 4)?;
    token_ids.upload_u32(&fixture.token_ids)?;
    let noise_shape = vec![config.action_horizon, config.action_dim];
    let noise = ctx.to_device(&bf16_tensor(noise_shape.clone(), &fixture.noise)?)?;
    let host = |t: &Tensor| -> AnyResult<Vec<f32>> { Ok(ctx.to_cpu(t)?.to_f32_vec()?) };

    let mut timings = serde_json::Map::new();
    let mut timed = |name: &str, started: Instant| -> AnyResult<()> {
        ctx.synchronize()?;
        timings.insert(name.into(), (started.elapsed().as_secs_f64() * 1e3).into());
        Ok(())
    };
    ctx.synchronize()?;
    let started = Instant::now();
    let patches = arena.tensor(vec![config.patch_rows(), config.patch_width()], DType::BF16)?;
    native::rgb_to_patches(
        ctx,
        &images,
        native::ImageLayout::Nhwc,
        config.num_views,
        config.image_size,
        config.patch_size,
        &patches,
    )?;
    timed("rgb_to_patches_ms", started)?;
    let started = Instant::now();
    let vision = model.encode_vision(&arena, &patches)?;
    timed("vision_ms", started)?;
    let started = Instant::now();
    let prefix = model.embed_prefix(&arena, &vision, &token_ids, token_count)?;
    timed("embed_prefix_ms", started)?;
    let started = Instant::now();
    let cache = model.prefix_forward(&arena, &prefix)?;
    timed("prefix_forward_ms", started)?;
    let started = Instant::now();
    let mut state = noise;
    let mut first_step = None;
    for step in 0..config.num_flow_steps {
        state = model.denoise_step(&arena, &state, step, &cache)?;
        if step == 0 {
            first_step = Some(state.clone());
        }
    }
    timed("denoise_ms", started)?;

    write_npy(out, "patches", patches.shape().dims(), &host(&patches)?)?;
    write_npy(out, "vision", vision.shape().dims(), &host(&vision)?)?;
    write_npy(out, "prefix", prefix.shape().dims(), &host(&prefix)?)?;
    let kv_width = config.language.num_kv_heads * config.language.head_dim;
    for (layer, (key, value)) in cache.keys.iter().zip(&cache.values).enumerate() {
        let rows = cache.tokens * kv_width;
        write_npy(
            out,
            &format!("k_{layer:02}"),
            &[cache.tokens, kv_width],
            &host(key)?[..rows],
        )?;
        write_npy(
            out,
            &format!("v_{layer:02}"),
            &[cache.tokens, kv_width],
            &host(value)?[..rows],
        )?;
    }
    write_npy(
        out,
        "state_step00",
        &noise_shape,
        &host(first_step.as_ref().unwrap())?,
    )?;
    write_npy(out, "actions", &noise_shape, &host(&state)?)?;
    eprintln!("wrote HIP BF16 stages to {}", out.display());
    timings.insert(
        "arena_peak_mib".into(),
        (arena.peak() as f64 / (1 << 20) as f64).into(),
    );
    timings.insert(
        "arena_capacity_mib".into(),
        (arena.capacity() as f64 / (1 << 20) as f64).into(),
    );
    Ok(serde_json::Value::Object(timings))
}

fn same_f32_bits(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

#[cfg(test)]
mod tests {
    use super::same_f32_bits;

    #[test]
    fn same_f32_bits_distinguishes_signed_zero_and_nans() {
        assert!(same_f32_bits(&[1.0, -0.0], &[1.0, -0.0]));
        // `==` treats +0.0 and -0.0 as equal, while bit-identity does not.
        assert!(!same_f32_bits(&[0.0], &[-0.0]));
        assert!(!same_f32_bits(&[1.0, 2.0], &[1.0, 2.0001]));
        assert!(same_f32_bits(&[f32::NAN], &[f32::NAN]));
    }
}
