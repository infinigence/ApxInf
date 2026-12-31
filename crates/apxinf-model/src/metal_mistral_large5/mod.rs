//! Native Mistral Large 5 text inference on Apple Metal.

mod config;
mod model;
#[cfg(test)]
mod tests;
mod weights;

pub use config::{Config, FfnKind, LayerSpec, TextConfig, Variant};
pub use model::MistralLarge5Model;

use crate::{LoadOptions, LoadedModel, ModelPrecision};
use apxinf_core::{Backend, Device, Error, Result};
use apxinf_mlx::MlxBackend;
use std::{path::Path, sync::Arc};

pub fn load(
    path: &Path,
    device: Device,
    backend: Arc<dyn Backend>,
    options: &LoadOptions,
) -> Result<LoadedModel> {
    if !matches!(device, Device::Metal(_)) {
        return Err(Error::UnsupportedDevice(device));
    }
    let variant = admit(options)?;
    let native = backend
        .as_any()
        .downcast_ref::<MlxBackend>()
        .ok_or(Error::Contract(
            "Mistral Large 5 Metal runtime requires the native MLX backend",
        ))?
        .clone();
    if native.device() != device {
        return Err(Error::DeviceMismatch {
            expected: device,
            got: native.device(),
        });
    }
    let directory = if path.is_dir() {
        path
    } else {
        path.parent()
            .ok_or(Error::Contract("checkpoint file has no parent"))?
    };
    let config = Config::from_json(&std::fs::read_to_string(directory.join("config.json"))?)?;
    let weights = weights::Weights::load(&config, native.stream(), path)?;
    let model = MistralLarge5Model::new(config, weights, native, variant)?;
    Ok(LoadedModel::text(Box::new(model)))
}

/// Device-independent option admission.
fn admit(options: &LoadOptions) -> Result<Variant> {
    if options.precision != ModelPrecision::Auto
        || options.text_weight_dtype.is_some()
        || options.config.is_some()
        || options.synthetic.is_some()
        || options.calibration_path.is_some()
        || options.tuning_path.is_some()
        || options.autotune
        || options.uniform_fp8_scale.is_some()
        || !options.assets.is_empty()
    {
        return Err(Error::Contract(
            "Mistral Large 5 Metal preserves native checkpoint quantization and accepts no CUDA or auxiliary asset options",
        ));
    }
    Variant::parse(options.model_variant.as_deref())
}

#[cfg(test)]
mod admission_tests {
    use super::*;

    #[test]
    fn admission_needs_no_device_or_checkpoint() {
        assert_eq!(admit(&LoadOptions::default()).unwrap(), Variant::Auto);
        assert_eq!(
            admit(&LoadOptions {
                model_variant: Some("reference".into()),
                ..LoadOptions::default()
            })
            .unwrap(),
            Variant::Reference
        );
        assert_eq!(
            admit(&LoadOptions {
                model_variant: Some("optimized".into()),
                ..LoadOptions::default()
            })
            .unwrap(),
            Variant::Optimized
        );
        assert!(admit(&LoadOptions {
            model_variant: Some("unsupported".into()),
            ..LoadOptions::default()
        })
        .is_err());
        assert!(admit(&LoadOptions {
            precision: ModelPrecision::Fp8,
            ..LoadOptions::default()
        })
        .is_err());
        assert!(admit(&LoadOptions {
            autotune: true,
            ..LoadOptions::default()
        })
        .is_err());
    }
}
