//! Load the real MolmoAct2 checkpoint on HIP and run one inference.
//!
//! The smoke tests use synthetic weights, which prove shapes and capture but
//! not that the shipped checkpoint maps. This exercises the streaming reader
//! and holds the result to the two properties a load can be checked against
//! without the accuracy gate: every key resolved, and the output is finite.
//!
//! ```text
//! cargo run -p apxinf-model --features hip --release --example molmoact2_hip_load -- <checkpoint-dir>
//! ```

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use apxinf_core::{DType, RngKey, Tensor};
use apxinf_hip::HipContext;
use apxinf_model::auto::LoadOptions;
use apxinf_model::hip_molmoact2::load_runner;
use apxinf_model::vla::{Observation, VisionObservation, VlaRequest, VlaRuntime};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let path: PathBuf = std::env::args()
        .nth(1)
        .ok_or("usage: molmoact2_hip_load <checkpoint-dir>")?
        .into();
    println!("checkpoint: {}", path.display());

    let ctx = Arc::new(HipContext::new(0)?);
    let options = LoadOptions::default();
    let start = Instant::now();
    let runner = load_runner(&path, Arc::clone(&ctx), &options)?;
    ctx.synchronize()?;
    println!("loaded in {:.1} s", start.elapsed().as_secs_f64());

    let config = runner.model().config().clone();
    let token_ids = prompt(&config);
    println!(
        "prompt: {} tokens, {} views, {} image tokens",
        token_ids.len(),
        config.num_views,
        config.image_tokens()
    );

    let patches = Tensor::zeros(
        vec![config.total_patches(), config.vit.patch_width()],
        DType::BF16,
    );
    let observation = Observation {
        vision: VisionObservation::Patches(patches),
        token_ids,
        state: None,
        action_mask: None,
    };
    // Inject a deterministic nonzero noise vector: if the result is zero even
    // here, the fault is downstream of the input.
    let mut noise_values = Vec::with_capacity(config.action_horizon * config.action_dim);
    for index in 0..config.action_horizon * config.action_dim {
        noise_values.push(((index as f32 * 0.37).sin()) * 0.5);
    }
    let noise = Tensor::from_bf16(
        vec![config.action_horizon, config.action_dim],
        &noise_values
            .iter()
            .map(|v| half::bf16::from_f32(*v))
            .collect::<Vec<_>>(),
    )?;
    let request = VlaRequest::provided(&observation, &noise);

    let start = Instant::now();
    let action = runner.infer(&request)?;
    ctx.synchronize()?;
    let elapsed = start.elapsed().as_secs_f64() * 1e3;
    let values = ctx.to_cpu(action.tensor())?.to_f32_vec()?;
    let finite = values.iter().all(|v| v.is_finite());
    let sum: f64 = values.iter().map(|v| *v as f64).sum();
    let abs_sum: f64 = values.iter().map(|v| (*v as f64).abs()).sum();
    let max_abs = values.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    println!(
        "infer (first, includes plan) {elapsed:.1} ms\n  action[{}, {}] finite={finite} sum={sum:.6} abs_sum={abs_sum:.6} max_abs={max_abs:.6}",
        config.action_horizon, config.action_dim
    );
    // The same plan run eagerly: if this differs, the graph is at fault; if it
    // matches, the forward itself is.
    let spec = apxinf_model::vla::InferenceSpec {
        token_count: request.observation.token_ids.len(),
        image_layout: None,
    };
    let eager = runner.prepare_plan(&spec, apxinf_model::vla::ExecutionPolicy::Eager)?;
    let eager_action = eager.run(&request)?;
    let eager_values = ctx.to_cpu(eager_action.tensor())?.to_f32_vec()?;
    let eager_abs: f64 = eager_values.iter().map(|v| (*v as f64).abs()).sum();
    println!("eager abs_sum={eager_abs:.6}  identical_to_graph={}", eager_values == values);

    // Steady state: the first call built and captured the plan.
    let start = Instant::now();
    let _ = runner.infer(&request)?;
    ctx.synchronize()?;
    println!("infer (steady) {:.1} ms", start.elapsed().as_secs_f64() * 1e3);
    if !finite {
        return Err("the real checkpoint produced a non-finite action".into());
    }
    // A second run must reuse the plan and produce the same chunk: the noise is
    // regenerated from the same key, so any difference would be a cache bug.
    let again = runner.infer(&request)?;
    let repeated = ctx.to_cpu(again.tensor())?.to_f32_vec()?;
    println!(
        "repeat identical: {}",
        repeated == values,
        );
    Ok(())
}

/// The processor's prompt shape: one span per view, patch markers inside.
fn prompt(config: &apxinf_model::hip_molmoact2::Config) -> Vec<u32> {
    let mut ids = vec![151_645u32];
    for view in 0..config.num_views {
        ids.push(1906);
        ids.push(220);
        ids.push(16 + view as u32);
        ids.push(config.image_start_token_id);
        for _ in 0..config.tokens_per_view() {
            ids.push(config.image_patch_token_id);
        }
        ids.push(config.image_end_token_id);
    }
    ids.push(151_644);
    ids.push(872);
    ids.push(198);
    while ids.len() < 492 {
        ids.push(1000 + (ids.len() as u32 % 900));
    }
    ids.truncate(492);
    ids
}
