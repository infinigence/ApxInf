//! Registry entry for the Whisper family.

use std::path::Path;
use std::sync::Arc;

use apxinf_core::{Backend, Device, Error, Result};

use crate::auto::{LoadOptions, LoadedModel, ModelPrecision};

use super::model::WhisperModel;

/// Registry entry for the Whisper family.
pub fn load(
    path: &Path,
    device: Device,
    _backend: Arc<dyn Backend>,
    options: &LoadOptions,
) -> Result<LoadedModel> {
    if options.precision != ModelPrecision::Auto {
        return Err(Error::Other(
            "whisper requires the FP16 converted checkpoint; use precision=auto".into(),
        ));
    }
    let device_id = match device {
        Device::Cuda(device_id) => device_id,
        other => return Err(Error::UnsupportedDevice(other)),
    };
    let recipe_dir = match options.tuning_path.as_deref() {
        Some(tuning) => {
            if !tuning.is_absolute() {
                return Err(Error::Other(
                    "whisper tuning directory must be an absolute path".into(),
                ));
            }
            let text = tuning.to_str().ok_or_else(|| {
                Error::Other("whisper tuning directory is not valid UTF-8".into())
            })?;
            Some(text.to_owned())
        }
        None => Some(String::new()),
    };
    let model = WhisperModel::load(path, device_id, options.autotune, recipe_dir)?;
    Ok(LoadedModel::Asr(Box::new(model)))
}
