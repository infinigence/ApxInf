//! π0.5 on Ascend NPU: end-to-end latency through the same path a policy
//! gets (`AutoModel` → `VlaRuntime::infer_host_f32`).
//!
//! The measured span is host inputs → RGB preprocessing → vision tower →
//! language prefix → 10-step flow-matching denoise → device-to-host actions,
//! i.e. the same span a serving caller pays per request. The
//! BF16 path reports the actual prepared execution mode in the result.
//!
//! ```text
//! pi05_ascend_bench <checkpoint> [--token-count T] [--iterations N] [--warmup N]
//!     [--image-input nhwc|patches]
//!     [--images-u8 <raw>] [--token-ids-u32le <raw>] [--noise-bf16-u16le <raw>]
//!     [--dump-actions-f32 <raw>]
//! ```
//!
//! The optional fixture flags accept the cross-backend bundle written by
//! `bench_pi05_torch_npu.py --dump-fixtures`, so the NPU and torch runs can be
//! judged on byte-identical inputs.

#[path = "support/pi05_fixtures.rs"]
mod fixtures;

use std::path::Path;
use std::time::Instant;

use apxinf_core::{Device, Tensor};
use apxinf_model::{
    AscendPi05Overrides, AutoModel, ExecutionMode, ExecutionPolicy, ImageLayout, LoadOptions,
    Observation,
    PreparationStatus, VisionObservation, VlaRequest,
};
use fixtures::{AnyResult, Fixture, Geometry};

fn percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return f64::NAN;
    }
    let rank = (p / 100.0 * sorted.len() as f64).ceil() as usize;
    sorted[rank.saturating_sub(1).min(sorted.len() - 1)]
}

fn main() -> AnyResult<()> {
    let args: Vec<String> = std::env::args().collect();
    let flag = |name: &str| {
        args.iter()
            .position(|a| a == name)
            .and_then(|i| args.get(i + 1))
            .cloned()
    };
    let usage = "usage: pi05_ascend_bench <checkpoint> [--token-count T] [--iterations N] \
                 [--warmup N] [--image-input nhwc|patches] [--images-u8 <raw>] \
                 [--token-ids-u32le <raw>] [--noise-bf16-u16le <raw>] \
                 [--dump-actions-f32 <raw>] [--device N] [--model-variant V] \
                 [--num-flow-steps N] [--denoise-solver euler|ab2] [--flow-start-time F] \
                 [--reference-actions-f32 <raw>] [--max-rel-l2 R] [--max-abs-error A]";
    let checkpoint = args.get(1).filter(|a| !a.starts_with("--")).ok_or(usage)?;
    let token_count: usize = flag("--token-count").map_or(Ok(10), |v| v.parse())?;
    let device: usize = flag("--device").map_or(Ok(0), |v| v.parse())?;
    let reference = flag("--reference-actions-f32");
    let max_rel_l2 = flag("--max-rel-l2").map(|v| v.parse::<f64>()).transpose()?;
    let max_abs_error = flag("--max-abs-error").map(|v| v.parse::<f64>()).transpose()?;
    if reference.is_some() && (max_rel_l2.is_none() || max_abs_error.is_none()) {
        return Err("reference validation requires --max-rel-l2 and --max-abs-error".into());
    }
    if [max_rel_l2, max_abs_error].into_iter().flatten().any(|v| !v.is_finite() || v < 0.0) {
        return Err("action error limits must be finite and nonnegative".into());
    }
    let iterations: usize = flag("--iterations").map_or(Ok(30), |v| v.parse())?;
    if iterations == 0 {
        return Err("--iterations must be positive".into());
    }
    let warmup: usize = flag("--warmup").map_or(Ok(5), |v| v.parse())?;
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

    // Denoising schedule overrides, mirroring the 910B loader contract: the
    // solver and the step count are independent fields (no `_ab2_6` variant
    // suffix), and both take precedence over the checkpoint's `config.json`.
    let options = LoadOptions {
        model_name: Some("pi05".to_owned()),
        model_variant: Some(flag("--model-variant").unwrap_or_else(|| "bf16".into())),
        ascend_pi05: AscendPi05Overrides {
            num_flow_steps: flag("--num-flow-steps").map(|v| v.parse::<usize>()).transpose()?,
            denoise_solver: flag("--denoise-solver"),
            flow_start_time: flag("--flow-start-time").map(|v| v.parse::<f32>()).transpose()?,
            ..AscendPi05Overrides::default()
        },
        ..LoadOptions::default()
    };
    let started = Instant::now();
    let loaded = AutoModel::load_model(Device::Npu(device), source, &options)?;
    let load_seconds = started.elapsed().as_secs_f64();
    let vla = loaded.vla()?;
    let contract = vla.contract();
    let geometry = Geometry {
        views: contract.num_views,
        image_size: contract.image_size,
        patch_size: contract.patch_size,
        action_horizon: contract.action_shape[0],
        action_dim: contract.action_shape[1],
    };

    let fixture = Fixture::load(
        geometry,
        token_count,
        flag("--images-u8").as_deref(),
        flag("--token-ids-u32le").as_deref(),
        flag("--noise-bf16-u16le").as_deref(),
    )?;
    let noise_shape = vec![contract.action_shape[0], contract.action_shape[1]];
    let noise = Tensor::from_f32(noise_shape, &fixture.noise)?;
    let observation = Observation {
        vision: if rgb {
            VisionObservation::RgbU8 {
                bytes: fixture.images.clone(),
                layout: ImageLayout::Nhwc,
            }
        } else {
            VisionObservation::Patches(Tensor::from_bf16(
                vec![contract.patch_shape[0], contract.patch_shape[1]],
                &fixture.patches(geometry),
            )?)
        },
        token_ids: fixture.token_ids.clone(),
        state: None,
        action_mask: None,
    };
    let request = VlaRequest::provided(&observation, &noise);

    // Measure one explicit eager preparation before warming the runner-owned
    // PreferGraph plan. Report the actual mode of each path.
    let prepared = vla.prepare_for(&request, ExecutionPolicy::Eager)?;
    let prepared_mode = match prepared.status() {
        PreparationStatus::Ready { mode, .. } => match mode {
            ExecutionMode::Graph => "graph",
            ExecutionMode::Eager => "eager",
        },
        _ => "runtime-managed",
    };
    let started = Instant::now();
    let first = prepared.run(&request)?;
    let first_ms = started.elapsed().as_secs_f64() * 1e3;
    drop(first);
    drop(prepared);

    // Warm the runner-owned cached plan; every sample below re-runs the full
    // request through the public path including the device-to-host copy.
    let warm_started = Instant::now();
    let warm_actions = vla.infer_host_f32(&request)?;
    let warm_ms = warm_started.elapsed().as_secs_f64() * 1e3;
    for _ in 0..warmup {
        let _ = vla.infer_host_f32(&request)?;
    }

    let mut samples = Vec::with_capacity(iterations);
    let mut actions = warm_actions;
    for _ in 0..iterations {
        let started = Instant::now();
        actions = vla.infer_host_f32(&request)?;
        samples.push(started.elapsed().as_secs_f64() * 1e3);
    }
    let mut sorted = samples.clone();
    sorted.sort_by(f64::total_cmp);
    let mean = samples.iter().sum::<f64>() / samples.len() as f64;

    if let Some(path) = flag("--dump-actions-f32") {
        let mut bytes = Vec::with_capacity(actions.len() * 4);
        for value in &actions {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        std::fs::write(&path, bytes)?;
        eprintln!("[apxinf] wrote {} actions to {path}", actions.len());
    }

    let validation = reference
        .map(|path| -> AnyResult<_> {
            let bytes = std::fs::read(path)?;
            if bytes.len() != std::mem::size_of_val(actions.as_slice()) {
                return Err("reference action count differs from benchmark output".into());
            }
            let mut squared_error = 0.0;
            let mut squared_reference = 0.0;
            let mut max_abs: f64 = 0.0;
            for (actual, bytes) in actions.iter().zip(bytes.chunks_exact(4)) {
                let expected = f64::from(f32::from_le_bytes(bytes.try_into()?));
                let actual = f64::from(*actual);
                if !expected.is_finite() || !actual.is_finite() {
                    return Ok(serde_json::json!({"correct": false, "finite": false}));
                }
                let error = actual - expected;
                squared_error += error * error;
                squared_reference += expected * expected;
                max_abs = max_abs.max(error.abs());
            }
            let rel_l2 = if squared_reference > 0.0 {
                Some((squared_error / squared_reference).sqrt())
            } else if squared_error == 0.0 {
                Some(0.0)
            } else {
                None
            };
            let correct = rel_l2.is_some_and(|error| error <= max_rel_l2.unwrap())
                && max_abs <= max_abs_error.unwrap();
            Ok(serde_json::json!({
                "correct": correct, "finite": true, "rel_l2": rel_l2, "max_abs": max_abs,
            }))
        })
        .transpose()?;

    println!(
        "{}",
        serde_json::to_string_pretty(&serde_json::json!({
            "device": format!("Ascend NPU:{device}"),
            "runtime": "apxinf_native",
            "validation": validation,
            "model_variant": vla.model_variant(),
            "execution": vla.execution_mode(),
            "initial_prepared_execution": prepared_mode,
            "checkpoint": root.display().to_string(),
            "views": contract.num_views,
            "action_horizon": contract.action_shape[0],
            "action_dim": contract.action_shape[1],
            "token_count": token_count,
            "image_input": if rgb { "rgb_u8_nhwc" } else { "patches" },
            "load_seconds": load_seconds,
            "first_run_ms": first_ms,
            "warm_run_ms": warm_ms,
            "warmup": warmup,
            "iterations": iterations,
            // Raw per-iteration host span, in order. A paired measurement
            // adapter consumes these; percentiles alone cannot be re-audited.
            "latencies_ms": &samples,
            "latency_ms": {
                "mean": mean,
                "p50": percentile(&sorted, 50.0),
                "p90": percentile(&sorted, 90.0),
                "p95": percentile(&sorted, 95.0),
                "min": sorted.first().copied().unwrap_or(f64::NAN),
                "max": sorted.last().copied().unwrap_or(f64::NAN),
            },
            "output_abs_checksum": actions.iter().map(|v| f64::from(v.abs())).sum::<f64>(),
        }))?
    );
    Ok(())
}
