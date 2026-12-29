//! Load a π0.5 checkpoint onto an Iluvatar CoreX device.

use std::path::Path;
use std::rc::Rc;
use std::sync::Arc;

use apxinf_core::{Device, Error, Result};
use apxinf_iluvatar::IluvatarContext;

use super::checkpoint::Checkpoint;
use super::config::Config;
use super::model::IluvatarPi05Model;
use super::runner::IluvatarPi05Runner;
use crate::auto::{LoadOptions, LoadedModel, ModelPrecision};

pub(crate) fn load(
    path: &Path,
    device: Device,
    options: &LoadOptions,
    config: Option<Config>,
) -> Result<LoadedModel> {
    let Device::Iluvatar(device_id) = device else {
        return Err(Error::Other(
            "π0.5 Iluvatar loader requires an Iluvatar device".into(),
        ));
    };
    let ctx = Arc::new(IluvatarContext::new(device_id)?);
    Ok(LoadedModel::Vla(Box::new(load_runner(
        path, ctx, options, config,
    )?)))
}

/// AutoModel converts an explicit frontend config into this port's type.
/// Otherwise use the checkpoint configuration or PI0.5 defaults.
pub fn load_runner(
    path: &Path,
    ctx: Arc<IluvatarContext>,
    options: &LoadOptions,
    config: Option<Config>,
) -> Result<IluvatarPi05Runner> {
    if options.precision != ModelPrecision::Auto {
        return Err(Error::Other(
            "π0.5 uses model_variant instead of precision".into(),
        ));
    }
    match options.model_variant.as_deref().unwrap_or("auto") {
        "auto" | "bf16" => {}
        other => {
            return Err(Error::Other(format!(
                "π0.5 on Iluvatar supports model_variant auto or bf16, got {other}"
            )))
        }
    }
    if options.calibration_path.is_some()
        || options.uniform_fp8_scale.is_some()
        || options.tuning_path.is_some()
        || options.autotune
        || options.weight_layout_budget_bytes.is_some()
    {
        return Err(Error::Other(
            "PI0.5 Iluvatar BF16 does not support calibration, CUDA tuning or weight layout overrides"
                .into(),
        ));
    }
    let root = if path.is_dir() {
        path
    } else {
        path.parent().unwrap_or_else(|| Path::new("."))
    };
    let config_path = root.join("config.json");
    let mut config = match config {
        Some(config) => config,
        None if config_path.is_file() => Config::from_json_file(&config_path)?,
        None => Config::default(),
    };
    if let Some(views) = options.num_views {
        if views == 0 || views > config.num_views {
            return Err(Error::Other(
                "PI0.5 Iluvatar num_views must be within the configured view count".into(),
            ));
        }
        config.num_views = views;
    }
    let checkpoint = match options.synthetic {
        Some(synthetic) => Checkpoint::synthetic(&config, synthetic.seed)?,
        None => Checkpoint::from_safetensors(&config, path)?,
    };
    let model = IluvatarPi05Model::new(ctx, Arc::new(config), &checkpoint)?;
    Ok(IluvatarPi05Runner::new(Rc::new(model)))
}
