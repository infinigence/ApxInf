//! Streaming action decoding, checked step by step.
//!
//! Two plans over one checkpoint — one replaying a captured HIP graph, one
//! eager — advanced in lockstep on the same request. Every step's action is
//! compared bit for bit, so a divergence names the step it starts at instead
//! of returning one verdict for a whole run. `pi05_hip_bench` cannot do this:
//! it warms its graph plan with one extra run, so the two plans it compares
//! sit one step apart in the buffer cycle.
//!
//! The cold start is checked too: while the buffer fills, a `zero_delta`
//! plan emits exact zeros.
//!
//! ```text
//! pi05_flashvla_check <checkpoint> [--token-count T] [--steps N]
//! ```

#[path = "support/pi05_fixtures.rs"]
mod fixtures;

use std::path::Path;

use apxinf_core::{DType, Tensor};
use apxinf_model::hip_pi05::{load_runner, Config};
use apxinf_model::vla::{
    ExecutionPolicy, ImageLayout, Observation, PreparedInference, VisionObservation, VlaRequest,
};
use apxinf_model::LoadOptions;
use fixtures::{AnyResult, Fixture, Geometry};

fn main() -> AnyResult<()> {
    let args: Vec<String> = std::env::args().collect();
    let flag = |name: &str| {
        args.iter()
            .position(|a| a == name)
            .and_then(|i| args.get(i + 1))
            .cloned()
    };
    let usage = "usage: pi05_flashvla_check <checkpoint> [--token-count T] [--steps N]";
    let checkpoint = args.get(1).filter(|a| !a.starts_with("--")).ok_or(usage)?;
    let token_count: usize = flag("--token-count").map_or(Ok(10), |v| v.parse())?;
    let steps: usize = flag("--steps").map_or(Ok(12), |v| v.parse())?;

    let source = Path::new(checkpoint);
    let root = if source.is_dir() {
        source
    } else {
        source.parent().unwrap_or_else(|| Path::new("."))
    };
    let mut config = match root.join("config.json") {
        path if path.is_file() => Config::from_json_file(&path)?,
        _ => Config::default(),
    };
    config.validate()?;
    if !config.streaming() {
        return Err(format!(
            "{checkpoint} is not a streaming checkpoint: config.json has no num_buffer_slots"
        )
        .into());
    }
    let slots = config.num_buffer_slots.expect("streaming");

    let ctx = std::sync::Arc::new(apxinf_hip::HipContext::new(0)?);
    eprintln!(
        "loading {} onto {} ({})...",
        checkpoint,
        ctx.caps().name,
        ctx.caps().arch
    );
    let runner = load_runner(
        source,
        std::sync::Arc::clone(&ctx),
        &LoadOptions::default(),
        Some(config),
    )?;
    let config: &Config = runner.model().config();
    let geometry = Geometry {
        views: config.num_views,
        image_size: config.image_size,
        patch_size: config.patch_size,
        action_horizon: config.action_horizon,
        action_dim: config.action_dim,
    };
    let fixture = Fixture::load(geometry, token_count, None, None, None)?;
    let noise_values: Vec<half::bf16> = fixture
        .noise
        .iter()
        .map(|&v| half::bf16::from_f32(v))
        .collect();
    let noise = Tensor::from_bf16(
        vec![config.action_horizon, config.action_dim],
        &noise_values,
    )?;
    let observation = Observation {
        vision: VisionObservation::RgbU8 {
            bytes: fixture.images.clone(),
            layout: ImageLayout::Nhwc,
        },
        token_ids: fixture.token_ids.clone(),
        state: None,
        action_mask: None,
    };
    let request = VlaRequest::provided(&observation, &noise);
    let spec = observation.inference_spec();

    let graph = runner.prepare_plan(&spec, ExecutionPolicy::RequireGraph)?;
    let eager = runner.prepare_plan(&spec, ExecutionPolicy::Eager)?;
    eprintln!(
        "plans ready: slots={slots} chunk={} rows={} graph_nodes={}",
        config.action_horizon,
        config.buffer_rows(),
        graph.graph_usage().1
    );

    let mut first_divergence: Option<usize> = None;
    let mut cold_zero_violations = 0usize;
    let mut rows = Vec::new();
    for step in 0..steps {
        let a = ctx.to_cpu(graph.run(&request)?.tensor())?.to_f32_vec()?;
        let b = ctx.to_cpu(eager.run(&request)?.tensor())?.to_f32_vec()?;
        let identical = a == b;
        let all_zero = a.iter().all(|&v| v == 0.0);
        let max_abs = a.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        let max_diff = a
            .iter()
            .zip(&b)
            .fold(0.0f32, |m, (x, y)| m.max((x - y).abs()));
        let cold = step + 1 < slots;
        if cold && !all_zero {
            cold_zero_violations += 1;
        }
        if !identical && first_divergence.is_none() {
            first_divergence = Some(step);
        }
        rows.push(serde_json::json!({
            "step": step,
            "phase": if cold { "cold" } else { "steady" },
            "graph_vs_eager_identical": identical,
            "output_all_zero": all_zero,
            "output_max_abs": max_abs,
            "max_abs_diff": max_diff,
            "output_abs_checksum": a.iter().map(|v| f64::from(v.abs())).sum::<f64>(),
        }));
    }

    let (replays, nodes) = graph.graph_usage();
    println!(
        "{}",
        serde_json::to_string_pretty(&serde_json::json!({
            "checkpoint": checkpoint,
            "slots": slots,
            "chunk": config.action_horizon,
            "buffer_rows": config.buffer_rows(),
            "steps": steps,
            "graph_nodes": nodes,
            "graph_replays": replays,
            "first_divergence_step": first_divergence,
            "cold_start_zero_violations": cold_zero_violations,
            "per_step": rows,
        }))?
    );
    if first_divergence.is_some() || cold_zero_violations > 0 {
        std::process::exit(1);
    }
    Ok(())
}
