//! Load a MolmoAct2 checkpoint onto a HIP device.
//!
//! Registered as `molmoact2-hip` (plus the `molmoact` and `MolmoAct2` aliases),
//! so `AutoModel`'s `config.json:model_type` detection — the checkpoint says
//! `molmoact2` — reaches it through the registry, the way the GR00T HIP port is
//! reached.

use std::path::Path;
use std::rc::Rc;
use std::sync::Arc;

use apxinf_core::{Backend, Device, Error, Result};
use apxinf_hip::{HipBackend, HipContext};

use super::config::Config;
use super::model::HipMolmoAct2Model;
use super::model_runner::HipMolmoAct2Runner;
use super::weights::{Checkpoint, HipMolmoAct2Weights};
use crate::auto::{LoadOptions, LoadedModel, ModelPrecision};

/// Apply the family-neutral `LoadOptions` knobs over the checkpoint's config.
/// Field by field: an unset knob keeps the checkpoint's own value.
fn apply_runtime_overrides(config: &mut Config, options: &LoadOptions) -> Result<()> {
    if let Some(steps) = options.num_flow_steps {
        config.num_flow_steps = steps;
    }
    if let Some(views) = options.num_views {
        config.num_views = views;
    }
    if let Some(horizon) = options.action_horizon {
        config.action_horizon = horizon;
    }
    // `validate` is the family's own range check: flow steps non-zero,
    // horizon in 1..=64, views non-zero, geometry consistent.
    config.validate()
}

pub fn register_builtin() {
    for name in ["molmoact2-hip", "molmoact2", "molmoact"] {
        crate::registry::register(name, load_registered);
    }
}

fn load_registered(
    path: &Path,
    device: Device,
    backend: Arc<dyn Backend>,
    options: &LoadOptions,
) -> Result<LoadedModel> {
    // Reuse the context the registry already opened: two contexts on one device
    // would allocate and synchronize independently.
    let hip = backend
        .as_any()
        .downcast_ref::<HipBackend>()
        .ok_or_else(|| {
            Error::Other(format!(
                "MolmoAct2 on HIP was given a non-HIP backend for {device}"
            ))
        })?;
    Ok(LoadedModel::Vla(Box::new(load_runner(
        path,
        Arc::clone(hip.context()),
        options,
    )?)))
}

/// Build the runner directly, for benches and tests that already own a context
/// and do not want to go through `AutoModel`.
///
/// `options.config` is another family's type and is not read here; the
/// checkpoint's own `config.json` is the source of truth.
pub fn load_runner(
    path: &Path,
    ctx: Arc<HipContext>,
    options: &LoadOptions,
) -> Result<HipMolmoAct2Runner> {
    if options.precision != ModelPrecision::Auto {
        return Err(Error::Other(
            "MolmoAct2 uses model_variant instead of precision".into(),
        ));
    }
    match options.model_variant.as_deref().unwrap_or("auto") {
        "auto" | "bf16" => {}
        other => {
            return Err(Error::Other(format!(
                "MolmoAct2 on HIP supports model_variant auto or bf16, got {other}"
            )))
        }
    }
    let root = if path.is_dir() {
        path
    } else {
        path.parent().unwrap_or_else(|| Path::new("."))
    };
    let config_path = root.join("config.json");
    let mut config = if config_path.is_file() {
        Config::from_json_file(&config_path)?
    } else {
        Config::MOLMOACT2_LIBERO
    };
    // The family-neutral knobs a frontend can request. Only the explicitly
    // set ones apply: unlike `options.config` (a PI0.5-shaped schema that this
    // family deliberately does not read), these fields carry exactly what the
    // caller passed, so an override can never smuggle in parsed defaults.
    apply_runtime_overrides(&mut config, options)?;
    let config = Arc::new(config);
    let checkpoint = match options.synthetic {
        Some(synthetic) => Checkpoint::synthetic(&config, synthetic.seed)?,
        // The shipped checkpoint is 21.8 GB in F32; the streaming reader keeps
        // one shard resident and accumulates BF16, which is what lets it load
        // beside the device tree it becomes.
        None => Checkpoint::from_safetensors_streaming(&config, path)?,
    };
    let weights = HipMolmoAct2Weights::from_checkpoint(checkpoint, &ctx, &config)?;
    eprintln!("[apxinf] MolmoAct2 model_variant=bf16 (hip)");
    let model = HipMolmoAct2Model::new(ctx, config, weights)?;
    Ok(HipMolmoAct2Runner::new(Rc::new(model)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn runtime_overrides_apply_only_the_explicit_knobs() {
        let mut config = Config::MOLMOACT2_LIBERO;
        assert_eq!(config.num_flow_steps, 10);
        assert_eq!(config.num_views, 2);

        let options = LoadOptions {
            num_flow_steps: Some(4),
            ..Default::default()
        };
        apply_runtime_overrides(&mut config, &options).unwrap();
        assert_eq!(config.num_flow_steps, 4);
        // Unset knobs keep the checkpoint's values, not a frontend default.
        assert_eq!(config.num_views, 2);
        assert_eq!(config.action_horizon, 10);
    }

    #[test]
    fn runtime_overrides_reject_an_invalid_step_count() {
        let mut config = Config::MOLMOACT2_LIBERO;
        let options = LoadOptions {
            num_flow_steps: Some(0),
            ..Default::default()
        };
        assert!(apply_runtime_overrides(&mut config, &options).is_err());
    }
}
