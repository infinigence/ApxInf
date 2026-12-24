//! CPU asset selection and assembly; no CUDA context is created.
use super::config::Config;
use super::model::CpuPi05Model;
use super::runner::CpuPi05Runner;
use super::weights::Weights;
use apxinf_model_api::auto::{LoadOptions, LoadedModel, ModelPrecision};
use apxinf_core::{DType, Error, Result};
use std::path::Path;
use std::rc::Rc;

pub fn load(
    path: &Path,
    options: &LoadOptions,
    config: Option<Config>,
) -> Result<LoadedModel> {
    if options.precision != ModelPrecision::Auto {
        return Err(Error::Other(
            "PI0.5 CPU uses model_variant=fp32_reference instead of precision".into(),
        ));
    }
    if !matches!(
        options.model_variant.as_deref(),
        None | Some("auto") | Some("fp32_reference")
    ) {
        return Err(Error::Other(
            "PI0.5 CPU supports only auto or fp32_reference".into(),
        ));
    }
    if options.calibration_path.is_some()
        || options.uniform_fp8_scale.is_some()
        || options.tuning_path.is_some()
        || options.autotune
    {
        return Err(Error::Other(
            "PI0.5 CPU reference does not support CUDA tuning or quantization calibration".into(),
        ));
    }
    if options
        .text_weight_dtype
        .is_some_and(|dtype| dtype != DType::F32)
        || options.weight_layout_budget_bytes.is_some()
        || options.d3_text_profile_limit.is_some()
        || options.d3_text_profile_token_budget.is_some()
        || !options.assets.is_empty()
    {
        return Err(Error::Other(
            "PI0.5 CPU reference does not support text_weight_dtype overrides, CUDA layout budgets, D3 text profile budgets, or extra assets".into(),
        ));
    }
    let root = if path.is_dir() {
        path
    } else {
        path.parent().unwrap_or(Path::new("."))
    };
    let mut config = if let Some(c) = config {
        c
    } else if root.join("config.json").is_file() {
        Config::from_json_file(&root.join("config.json"))?
    } else {
        Config::default()
    };
    if let Some(views) = options.num_views {
        if views == 0 || views > config.num_views {
            return Err(Error::Other(
                "PI0.5 CPU num_views must be within the configured view count".into(),
            ));
        }
        config.num_views = views;
    }
    config.validate()?;
    let weights = match options.synthetic {
        Some(s) => Weights::synthetic(&config, s.seed)?,
        None => Weights::from_safetensors(&config, path)?,
    };
    let model = Rc::new(CpuPi05Model::new(config.clone(), weights)?);
    options.reject_family_overrides("pi05")?;
    Ok(LoadedModel::Action(Box::new(CpuPi05Runner::new(
        config, model,
    )?)))
}

pub fn cpu_pi05_config(frontend: &apxinf_model_api::Pi05Config) -> Config {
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

pub fn load_direct(path: &Path, _device: apxinf_core::Device, options: &LoadOptions) -> Result<LoadedModel> {
    let config = options.config.as_ref().map(cpu_pi05_config);
    load(path, options, config)
}
