//! Load a π0.5 checkpoint onto a HIP device.

use std::path::Path;
use std::rc::Rc;
use std::sync::Arc;

use apxinf_core::{Device, Error, Result};
use apxinf_hip::HipContext;

use super::config::Config;
use super::model::HipPi05Model;
use super::model_runner::HipPi05Runner;
use super::weights::Checkpoint;
use apxinf_model_api::auto::{LoadOptions, LoadedModel, ModelPrecision};

pub fn load(
    path: &Path,
    device: Device,
    options: &LoadOptions,
    config: Option<Config>,
) -> Result<LoadedModel> {
    options.reject_family_overrides("pi05")?;
    let Device::Hip(device_id) = device else {
        return Err(Error::Other("π0.5 HIP loader requires a HIP device".into()));
    };
    let ctx = Arc::new(HipContext::new(device_id)?);
    Ok(LoadedModel::Action(Box::new(load_runner(
        path, ctx, options, config,
    )?)))
}

/// `config` is the caller's when given — AutoModel converts a frontend's
/// `LoadOptions::config` into it — else the checkpoint's `config.json`, else
/// the default. `LoadOptions::config` itself is not read here: it is another
/// family's type. Weights are synthetic when requested, else the SafeTensors
/// at `path`.
pub fn load_runner(
    path: &Path,
    ctx: Arc<HipContext>,
    options: &LoadOptions,
    config: Option<Config>,
) -> Result<HipPi05Runner> {
    if options.precision != ModelPrecision::Auto {
        return Err(Error::Other(
            "π0.5 uses model_variant instead of precision".into(),
        ));
    }
    match options.model_variant.as_deref().unwrap_or("auto") {
        "auto" | "bf16" => {}
        other => {
            return Err(Error::Other(format!(
                "π0.5 on HIP supports model_variant auto or bf16, got {other}"
            )))
        }
    }
    let root = if path.is_dir() {
        path
    } else {
        path.parent().unwrap_or_else(|| Path::new("."))
    };
    let config_path = root.join("config.json");
    let config = Arc::new(match config {
        Some(config) => {
            config.validate()?;
            config
        }
        None if config_path.is_file() => Config::from_json_file(&config_path)?,
        None => Config::default(),
    });
    let checkpoint = match options.synthetic {
        Some(synthetic) => Checkpoint::synthetic(&config, synthetic.seed)?,
        None => Checkpoint::from_safetensors(&config, path)?,
    };
    eprintln!("[apxinf] PI0.5 model_variant=bf16 (hip)");
    let model = HipPi05Model::new(ctx, config, &checkpoint)?;
    Ok(HipPi05Runner::new(Rc::new(model)))
}

pub fn hip_pi05_config(frontend: &apxinf_model_api::Pi05Config) -> Config {
    let gemma = |g: &apxinf_model_api::GemmaVariantConfig| super::config::GemmaConfig {
        width: g.width,
        depth: g.depth,
        mlp_dim: g.mlp_dim,
        num_heads: g.num_heads,
        num_kv_heads: g.num_kv_heads,
        head_dim: g.head_dim,
    };
    Config {
        action_dim: frontend.action_dim,
        action_horizon: frontend.action_horizon,
        max_token_len: frontend.max_token_len,
        num_flow_steps: frontend.num_flow_steps,
        flow_start_time: frontend.flow_start_time,
        num_views: frontend.num_views,
        image_size: frontend.image_size,
        patch_size: frontend.patch_size,
        vision_width: frontend.vision_width,
        vision_depth: frontend.vision_depth,
        vision_mlp_dim: frontend.vision_mlp_dim,
        vision_heads: frontend.vision_heads,
        vision_head_dim: frontend.vision_head_dim,
        vocab_size: frontend.vocab_size,
        rms_norm_eps: frontend.rms_norm_eps,
        layer_norm_eps: frontend.layer_norm_eps,
        rope_theta: frontend.rope_theta,
        time_min_period: frontend.time_min_period,
        time_max_period: frontend.time_max_period,
        language: gemma(&frontend.language),
        action_expert: gemma(&frontend.action_expert),
    }
}

pub fn load_direct(path: &Path, device: Device, options: &LoadOptions) -> Result<LoadedModel> {
    let config = options.config.as_ref().map(hip_pi05_config);
    load(path, device, options, config)
}

#[cfg(test)]
mod config_convert_tests {
    use super::*;

    #[test]
    fn hip_pi05_config_converts_frontend_overrides_field_for_field() {
        let frontend = apxinf_model_api::Pi05Config {
            num_views: 2,
            action_horizon: 10,
            flow_start_time: 0.5,
            ..apxinf_model_api::Pi05Config::default()
        };
        let config = hip_pi05_config(&frontend);
        assert_eq!(
            (config.num_views, config.action_horizon, config.flow_start_time),
            (2, 10, 0.5)
        );
        assert_eq!(config.language, super::super::config::GemmaConfig::GEMMA_2B);
        assert_eq!(config.vocab_size, frontend.vocab_size);
        config.validate().unwrap();
    }
}
