//! Registry entry for the qwen3-asr family.

use std::path::Path;
use std::sync::Arc;

use apxinf_core::{Backend, Device, Error, Result};

use apxinf_model_api::auto::{LoadOptions, LoadedModel, ModelPrecision};

use super::model::Qwen3AsrModel;

/// Registry entry for the qwen3-asr family.
pub fn load(
    path: &Path,
    device: Device,
    _backend: Arc<dyn Backend>,
    options: &LoadOptions,
) -> Result<LoadedModel> {
    if options.model_variant.is_some() {
        return Err(Error::Other(
            "model qwen3-asr does not yet support model_variant".into(),
        ));
    }
    options.reject_family_overrides("qwen3-asr")?;
    if options.precision != ModelPrecision::Auto {
        return Err(Error::Other(
            "qwen3-asr requires the BF16 converted checkpoint; use precision=auto".into(),
        ));
    }
    let device_id = match device {
        Device::Cuda(device_id) => device_id,
        other => return Err(Error::UnsupportedDevice(other)),
    };
    let recipe = apxinf_model_api::auto::cuda_recipe_options(options)?;
    let model = Qwen3AsrModel::load_with_recipe_options(
        path,
        device_id,
        recipe.online_tune,
        recipe.cache_dir,
    )?;
    Ok(LoadedModel::Asr(Box::new(model)))
}
