//! Checkpoint discovery, validation, and the loading entry point.

use std::path::Path;
use std::sync::Arc;

use apxinf_core::{Backend, Device, Error, Result};

use apxinf_model_api::auto::{LoadOptions, LoadedModel, ModelPrecision};

use super::model_runner::GptSovitsTts;

/// Registry entry for the GPT-SoVITS V5 family.
pub fn load(
    path: &Path,
    device: Device,
    _backend: Arc<dyn Backend>,
    options: &LoadOptions,
) -> Result<LoadedModel> {
    if options.model_variant.is_some() {
        return Err(Error::Other(
            "model gpt_sovits does not yet support model_variant".into(),
        ));
    }
    options.reject_family_overrides("gpt_sovits")?;
    if options.precision != ModelPrecision::Auto {
        return Err(Error::Other(
            "gpt_sovits v5 requires an FP16 converted checkpoint; use precision=auto".into(),
        ));
    }
    let device_id = match device {
        Device::Cuda(device_id) => device_id,
        other => return Err(Error::UnsupportedDevice(other)),
    };
    let model = GptSovitsTts::load_with_autotune(path, device_id, options.autotune)?;
    Ok(LoadedModel::Tts(Box::new(model)))
}
