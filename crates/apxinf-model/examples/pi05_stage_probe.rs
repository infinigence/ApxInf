//! Per-stage latency for π0.5 on HIP, without building an inference plan.
//!
//! `pi05_hip_bench --dump-stages` drives the model's own `denoise_step` loop,
//! which a streaming checkpoint does not run (it advances all slots in one
//! pass instead of `num_flow_steps` steps). This example runs the same stage
//! methods the model's own forward runs, in the same order, and builds no
//! plan at all.
//!
//! ```text
//! pi05_stage_probe <checkpoint> [--token-count 64] [--action-horizon 10]
//!     [--iterations 10]
//! ```
//!
//! Reported stages are the four that make up one inference before the action
//! expert: `rgb_to_patches`, `vision`, `embed_prefix`, `prefix_forward`. The
//! action expert is `bench_total - (sum of the four)`, because the plan's
//! single run is exactly these four plus the flow step, and measuring it here
//! would need the plan this example exists to avoid.
//!
//! A streaming checkpoint's prefix goes through `prefix_forward_masked`, which
//! is the WMMA kernel; a non-streaming one goes through `prefix_forward`, which
//! is `attention()`. Reporting them under the same name would hide the
//! difference, so the streaming form is reported as `prefix_forward_masked`.

#[path = "support/pi05_fixtures.rs"]
mod fixtures;

use std::path::Path;
use std::time::Instant;

use apxinf_core::DType;
use apxinf_hip::native::{self, HipArena, HipDeviceBytes};
use apxinf_model::hip_pi05::{load_runner, Config, HipPi05Model, PrefixMask};
use apxinf_model::LoadOptions;
use fixtures::{AnyResult, Fixture, Geometry};

fn summarize(values: &mut [f64]) -> serde_json::Value {
    values.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    serde_json::json!({
        "min": values[0],
        "p50": values[values.len() / 2],
        "mean": values.iter().sum::<f64>() / values.len() as f64,
        "samples": values.len(),
    })
}

fn main() -> AnyResult<()> {
    let args: Vec<String> = std::env::args().collect();
    let flag = |name: &str| {
        args.iter()
            .position(|a| a == name)
            .and_then(|i| args.get(i + 1))
            .cloned()
    };
    let usage = "usage: pi05_stage_probe <checkpoint> [--token-count T] \
                 [--action-horizon N] [--iterations N]";
    let checkpoint = args.get(1).filter(|a| !a.starts_with("--")).ok_or(usage)?;
    let token_count: usize = flag("--token-count").map_or(Ok(64), |v| v.parse())?;
    let iterations: usize = flag("--iterations").map_or(Ok(10), |v| v.parse())?;

    let source = Path::new(checkpoint);
    let mut config = Config::from_json_file(&source.join("config.json"))?;
    if let Some(horizon) = flag("--action-horizon") {
        config.action_horizon = horizon.parse()?;
    }
    config.validate()?;

    let ctx = std::sync::Arc::new(apxinf_hip::HipContext::new(0)?);
    let runner = load_runner(
        source,
        std::sync::Arc::clone(&ctx),
        &LoadOptions::default(),
        Some(config),
    )?;
    let model = runner.model();
    let config = model.config();
    let streaming = config.streaming();

    let geometry = Geometry {
        views: config.num_views,
        image_size: config.image_size,
        patch_size: config.patch_size,
        action_horizon: config.action_horizon,
        action_dim: config.action_dim,
    };
    let fixture = Fixture::load(geometry, token_count, None, None, None)?;

    let arena = HipArena::new(&ctx, HipPi05Model::arena_bytes(config, token_count))?;
    let images = HipDeviceBytes::new(&ctx, fixture.images.len())?;
    images.upload(&fixture.images)?;
    let token_ids = HipDeviceBytes::new(&ctx, token_count * 4)?;
    token_ids.upload_u32(&fixture.token_ids)?;

    let to_patches = |arena: &HipArena| -> AnyResult<apxinf_core::Tensor> {
        let patches = arena.tensor(
            vec![config.patch_rows(), config.patch_width()],
            DType::BF16,
        )?;
        native::rgb_to_patches(
            &ctx,
            &images,
            native::ImageLayout::Nhwc,
            config.num_views,
            config.image_size,
            config.patch_size,
            &patches,
        )?;
        Ok(patches)
    };

    // Warm-up: kernel caches, and the prefix row count the mask's action
    // position offset needs. The streaming path's offset is
    // `vision_rows + token_count`, which is the prefix's row count.
    arena.reset();
    let patches = to_patches(&arena)?;
    let vision = model.encode_vision(&arena, &patches)?;
    let prefix = model.embed_prefix(&arena, &vision, &token_ids, token_count)?;
    let prefix_tokens = prefix.shape().dims()[0];
    ctx.synchronize()?;
    let mask_gap = HipDeviceBytes::new(&ctx, 2 * std::mem::size_of::<i32>())?;
    mask_gap.upload_i32(&[0, 0])?;
    let mask_offset = HipDeviceBytes::new(&ctx, std::mem::size_of::<i32>())?;
    let offset = i32::try_from(prefix_tokens).map_err(|_| format!("prefix too long: {prefix_tokens}"))?;
    mask_offset.upload_i32(&[offset])?;

    let mut rgb = Vec::with_capacity(iterations);
    let mut vis = Vec::with_capacity(iterations);
    let mut emb = Vec::with_capacity(iterations);
    let mut pre = Vec::with_capacity(iterations);
    for _ in 0..iterations {
        arena.reset();
        ctx.synchronize()?;

        let started = Instant::now();
        let patches = to_patches(&arena)?;
        ctx.synchronize()?;
        rgb.push(started.elapsed().as_secs_f64() * 1e3);

        let started = Instant::now();
        let vision = model.encode_vision(&arena, &patches)?;
        ctx.synchronize()?;
        vis.push(started.elapsed().as_secs_f64() * 1e3);

        let started = Instant::now();
        let prefix = model.embed_prefix(&arena, &vision, &token_ids, token_count)?;
        ctx.synchronize()?;
        emb.push(started.elapsed().as_secs_f64() * 1e3);

        let started = Instant::now();
        if streaming {
            let mask = PrefixMask {
                gap_pair: &mask_gap,
                action_pos_offset: &mask_offset,
            };
            model.prefix_forward_masked(&arena, &prefix, Some(&mask))?;
        } else {
            model.prefix_forward(&arena, &prefix)?;
        }
        ctx.synchronize()?;
        pre.push(started.elapsed().as_secs_f64() * 1e3);
    }

    let prefix_key = if streaming {
        "prefix_forward_masked"
    } else {
        "prefix_forward"
    };
    let mean = |values: &[f64]| values.iter().sum::<f64>() / values.len() as f64;
    let rgb_p50 = {
        let mut v = rgb.clone();
        v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        v[v.len() / 2]
    };
    let vis_p50 = {
        let mut v = vis.clone();
        v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        v[v.len() / 2]
    };
    let emb_p50 = {
        let mut v = emb.clone();
        v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        v[v.len() / 2]
    };
    let pre_p50 = {
        let mut v = pre.clone();
        v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        v[v.len() / 2]
    };

    println!(
        "{}",
        serde_json::to_string_pretty(&serde_json::json!({
            "checkpoint": checkpoint,
            "streaming": streaming,
            "token_count": token_count,
            "action_horizon": config.action_horizon,
            "buffer_rows": config.buffer_rows(),
            "prefix_tokens": prefix_tokens,
            "stages": {
                "rgb_to_patches": summarize(&mut rgb),
                "vision": summarize(&mut vis),
                "embed_prefix": summarize(&mut emb),
                prefix_key: summarize(&mut pre),
            },
            "p50_sum_ms": rgb_p50 + vis_p50 + emb_p50 + pre_p50,
            "mean_sum_ms": mean(&rgb) + mean(&vis) + mean(&emb) + mean(&pre),
            "arena_peak_mib": arena.peak() as f64 / (1u64 << 20) as f64,
        }))?
    );
    Ok(())
}
