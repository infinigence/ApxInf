//! MolmoAct2 on HIP: latency at the checkpoint's real geometry with synthetic
//! weights, per stage and against the roofline floor.
//!
//! Synthetic weights let this run on a machine that cannot hold the 21.8 GB
//! F32 checkpoint: the numbers are the real kernel set at the real shapes,
//! which is what a roofline comparison needs. They say nothing about accuracy —
//! that is the accuracy gate's job.
//!
//! ```text
//! cargo run -p apxinf-model --features hip --release --example molmoact2_hip_bench -- --iterations 20
//! ```

use std::rc::Rc;
use std::sync::Arc;
use std::time::Instant;

use apxinf_core::{DType, RngKey, Tensor};
use apxinf_hip::HipContext;
use apxinf_model::hip_molmoact2::config::Config;
use apxinf_model::hip_molmoact2::model_runner::HipMolmoAct2Runner;
use apxinf_model::hip_molmoact2::weights::HipMolmoAct2Weights;
use apxinf_model::hip_molmoact2::HipMolmoAct2Model;
use apxinf_model::vla::{
    ExecutionPolicy, InferenceSpec, Observation, VisionObservation, VlaRequest,
    VlaRuntime,
};

/// The roofline floors from `devlocal/molmoact2-hip/roofline-20261123.md`, in
/// milliseconds per plan at `flow_matching_num_steps = 4`, token count 492.
struct Floor {
    spec: f64,
    library: f64,
}

const FLOOR: Floor = Floor {
    // 59.39 TF/s, 256 GB/s: the hardware's own ceiling.
    spec: 98.5,
    // 30.9 TF/s, 241.5 GB/s: what hipBLASLt and the HIP streams actually reach
    // on this part, measured in the pi05 campaign.
    library: 177.0,
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let iterations: usize = std::env::args()
        .position(|a| a == "--iterations")
        .and_then(|i| std::env::args().nth(i + 1))
        .and_then(|v| v.parse().ok())
        .unwrap_or(10);
    let steps: usize = std::env::args()
        .position(|a| a == "--steps")
        .and_then(|i| std::env::args().nth(i + 1))
        .and_then(|v| v.parse().ok())
        // The checkpoint's own default: the delivery configuration.
        .unwrap_or(10);

    let ctx = Arc::new(HipContext::new(0)?);
    let mut config = Config::MOLMOACT2_LIBERO;
    config.num_flow_steps = steps;
    let token_count = 492;

    println!(
        "MolmoAct2-Think-LIBERO  gfx1151  bf16  steps={steps}  tokens={token_count}  views={}",
        config.num_views
    );

    let load = Instant::now();
    let weights = HipMolmoAct2Weights::synthetic(&config, &ctx, 17)?;
    let model = HipMolmoAct2Model::new(Arc::clone(&ctx), Arc::new(config.clone()), weights)?;
    let runner = HipMolmoAct2Runner::new(Rc::new(model));
    ctx.synchronize()?;
    println!("weights+model: {:.2} s", load.elapsed().as_secs_f64());

    let patches = Tensor::zeros(
        vec![config.total_patches(), config.vit.patch_width()],
        DType::BF16,
    );
    let observation = Observation {
        vision: VisionObservation::Patches(patches),
        token_ids: prompt(&config, token_count),
        state: None,
        action_mask: None,
    };
    let request = VlaRequest::generated(&observation, RngKey::new(7, 0, 0));

    // Prepare (this includes the warmup forward and the capture).
    let prepare = Instant::now();
    let spec = InferenceSpec {
        token_count,
        image_layout: None,
    };
    // `--eager` builds the plan without capture: rocprofv3 cannot trace a
    // graph replay (it crashes), so a kernel-level profile runs this way.
    let eager = std::env::args().any(|a| a == "--eager");
    let policy = if eager {
        ExecutionPolicy::Eager
    } else {
        ExecutionPolicy::PreferGraph
    };
    let plan = runner.prepare_plan(&spec, policy)?;
    ctx.synchronize()?;
    let prepare_s = prepare.elapsed().as_secs_f64();
    let (_, nodes) = plan.graph_usage();
    println!(
        "prepare: {prepare_s:.2} s   capture: {}   graph nodes: {nodes}   arena peak: {} MiB",
        plan.status_line(),
        plan.arena_peak() >> 20
    );

    // Warm the plan at steady state, then measure.
    for _ in 0..3 {
        let _ = plan.run(&request)?;
    }
    ctx.synchronize()?;
    let mut samples = Vec::with_capacity(iterations);
    for _ in 0..iterations {
        let start = Instant::now();
        let action = plan.run(&request)?;
        // The action is a device tensor; the read below is what makes the
        // sample include the work rather than the launch.
        ctx.synchronize()?;
        let _ = action;
        samples.push(start.elapsed().as_secs_f64() * 1e3);
    }
    samples.sort_by(|a, b| a.partial_cmp(b).expect("finite samples"));
    let p50 = samples[samples.len() / 2];
    let p95 = samples[(samples.len() * 95 / 100).min(samples.len() - 1)];
    let best = samples[0];
    let replays = plan.graph_replays();

    {
        let probe = plan.run(&request)?;
        let values = ctx.to_cpu(probe.tensor())?.to_f32_vec()?;
        let abs_sum: f64 = values.iter().map(|v| (*v as f64).abs()).sum();
        println!("action abs_sum {abs_sum:.6}  (zero would mean the forward writes nothing)");
    }

    // Graph replay vs eager forward on the same request, bit for bit: the
    // graph records the kernels the eager path issues, so a mismatch means the
    // replay read a buffer the upload did not fill -- the quiet failure mode of
    // capture -- and the run must not report a pass.
    let graph_values = {
        let probe = plan.run(&request)?;
        ctx.to_cpu(probe.tensor())?.to_f32_vec()?
    };
    let eager_plan = runner.prepare_plan(&spec, ExecutionPolicy::Eager)?;
    let eager_values = {
        let probe = eager_plan.run(&request)?;
        ctx.to_cpu(probe.tensor())?.to_f32_vec()?
    };
    let graph_vs_eager_bit_identical = graph_values.len() == eager_values.len()
        && graph_values
            .iter()
            .zip(&eager_values)
            .all(|(graph, eager)| graph.to_bits() == eager.to_bits());
    println!("graph-vs-eager bit-identical: {graph_vs_eager_bit_identical}");
    if !graph_vs_eager_bit_identical {
        eprintln!("graph replay and eager forward disagree; refusing to report a pass");
        std::process::exit(1);
    }
    println!("\nper plan over {iterations} runs (graph replays: {replays})");
    println!("  P50 {p50:7.2} ms   P95 {p95:7.2} ms   min {best:7.2} ms");
    println!(
        "  vs roofline: spec floor {:.1} ms ({:.2}x)   library floor {:.1} ms ({:.2}x)",
        FLOOR.spec,
        p50 / FLOOR.spec,
        FLOOR.library,
        p50 / FLOOR.library
    );

    // Per stage, from the model directly: a plan runs the whole forward as one
    // graph, so the split has to come from calling the stages in order.
    println!("\nper stage (best of 3, own arena)");
    let model = Rc::clone(runner.model());
    let arena = apxinf_hip::native::HipArena::new(&ctx, HipMolmoAct2Model::arena_bytes(&config, token_count) * 2)?;
    let patches = ctx.to_device(&Tensor::zeros(
        vec![config.total_patches(), config.vit.patch_width()],
        DType::BF16,
    ))?;
    let noise_tensor = noise(&ctx, &config)?;
    let schedule = {
        let arena = apxinf_hip::native::HipArena::new(&ctx, 64 << 20)?;
        model.prepare_modulations(&arena, config.num_flow_steps)?
    };
    let ids = prompt(&config, token_count);
    let token_bytes = apxinf_hip::native::HipDeviceBytes::new(&ctx, ids.len() * 4)?;
    token_bytes.upload_u32(&ids)?;
    let rows: Vec<usize> = (0..config.image_tokens()).collect();
    let image_rows = apxinf_hip::native::PreparedRowIndices::new(&ctx, &rows, token_count)?;
    let mut bitmap = vec![0u8; token_count];
    for (index, &id) in ids.iter().enumerate() {
        if id == config.image_start_token_id || id == config.image_patch_token_id
            || id == config.image_end_token_id
        {
            bitmap[index] = 1;
        }
    }
    let image_bitmap = apxinf_hip::native::HipDeviceBytes::new(&ctx, token_count)?;
    image_bitmap.upload(&bitmap)?;
    let text_positions = positions(&ctx, token_count)?;
    let action_positions = positions(&ctx, config.action_horizon)?;

    let mut best = std::collections::BTreeMap::<&str, f64>::new();
    let mut record = |label: &'static str, elapsed: f64| {
        let entry = best.entry(label).or_insert(f64::INFINITY);
        *entry = entry.min(elapsed);
    };
    for _ in 0..3 {
        arena.reset();
        let start = Instant::now();
        let image_tokens = model.encode_vision(&arena, &patches)?;
        ctx.synchronize()?;
        record("vision+adapter", start.elapsed().as_secs_f64() * 1e3);

        let start = Instant::now();
        let prefill = model.text_prefill(
            &arena,
            &token_bytes,
            &image_tokens,
            &image_rows,
            &image_bitmap,
            &text_positions,
            token_count,
        )?;
        ctx.synchronize()?;
        record("text prefill", start.elapsed().as_secs_f64() * 1e3);

        let start = Instant::now();
        let context = model.prepare_context(&arena, &prefill.kv, token_count)?;
        ctx.synchronize()?;
        record("context", start.elapsed().as_secs_f64() * 1e3);

        let start = Instant::now();
        let _ = model.flow(
            &arena,
            &noise_tensor,
            config.num_flow_steps,
            &schedule.0,
            &schedule.1,
            &context,
            &action_positions,
            None,
        )?;
        ctx.synchronize()?;
        record("flow", start.elapsed().as_secs_f64() * 1e3);
        record("arena peak MiB", arena.peak() as f64 / (1024.0 * 1024.0));
    }
    let mut total = 0.0;
    for (label, ms) in &best {
        if *ms < 1e6 {
            total += *ms;
        }
        println!("  {label:<20} {ms:8.2} ms");
    }
    println!("  {:<20} {total:8.2} ms (stages above, excluding peak)", "sum");

    Ok(())
}

fn noise(ctx: &HipContext, config: &Config) -> Result<Tensor, Box<dyn std::error::Error>> {
    Ok(ctx.to_device(&Tensor::zeros(
        vec![config.action_horizon, config.action_dim],
        DType::BF16,
    ))?)
}

fn positions(
    ctx: &Arc<HipContext>,
    tokens: usize,
) -> Result<apxinf_hip::native::HipDeviceBytes, Box<dyn std::error::Error>> {
    let bytes = apxinf_hip::native::HipDeviceBytes::new(ctx, tokens * 3 * 4)?;
    let mut values = Vec::with_capacity(tokens * 3);
    for index in 0..tokens as u32 {
        values.extend_from_slice(&[index, 0, 0]);
    }
    bytes.upload_u32(&values)?;
    Ok(bytes)
}

/// The prompt the reference processor emits for two views, with `<|image|>`
/// placeholders standing in for the pooled tokens.
fn prompt(config: &Config, token_count: usize) -> Vec<u32> {
    let mut ids = vec![15_1645u32];
    for view in 0..config.num_views {
        ids.push(15_1644 + view as u32 % 2);
        ids.push(config.image_start_token_id);
        for _ in 0..config.tokens_per_view() {
            ids.push(config.image_patch_token_id);
        }
        ids.push(config.image_end_token_id);
    }
    while ids.len() < token_count {
        ids.push(1000 + (ids.len() as u32 % 900));
    }
    ids.truncate(token_count);
    ids
}
