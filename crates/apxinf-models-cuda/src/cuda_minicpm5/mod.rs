//! Native MiniCPM5-2B on CUDA (`apxinf-cuda-new`).
//!
//! Copied from `llama/{general,weights,decode_graph}.rs` and renamed. The
//! official checkpoint identifies itself as `llama`. `AutoModel` maps that
//! official 2B geometry to `minicpm5`; aliases `cuda_minicpm5` /
//! `minicpm5-cuda` still work.
mod backend;
mod config;
mod decode_graph;
mod model;
mod prefill;
mod weights;

pub use config::{Config, CONTEXT_CAPACITY, EOS_TOKEN_IDS};
pub use model::MiniCpm5;

#[cfg(test)]
pub(crate) use config::official_config_json;

/// Registry name for the official MiniCPM5-2B checkpoint, which stores
/// `model_type=llama`. Ordinary Llama configs return `None`.
pub fn official_checkpoint_registry_name(config: &serde_json::Value) -> Option<&'static str> {
    if Config::from_json(&config.to_string()).is_ok() {
        Some("minicpm5")
    } else {
        None
    }
}

use apxinf_model_api::{LoadOptions, LoadedModel, ModelPrecision};
use apxinf_core::{Backend, DType, Device, Error, Result};
use std::{path::Path, sync::Arc};

pub fn load(
    path: &Path,
    device: Device,
    backend: Arc<dyn Backend>,
    options: &LoadOptions,
) -> Result<LoadedModel> {
    Ok(LoadedModel::text(Box::new(load_native(
        path, device, backend, options,
    )?)))
}

pub fn load_native(
    path: &Path,
    device: Device,
    backend: Arc<dyn Backend>,
    options: &LoadOptions,
) -> Result<MiniCpm5> {
    if !matches!(device, Device::Cuda(_)) {
        return Err(Error::UnsupportedDevice(device));
    }
    admit(options)?;
    if backend.device() != device {
        return Err(Error::DeviceMismatch {
            expected: device,
            got: backend.device(),
        });
    }
    let directory = if path.is_dir() {
        path
    } else {
        path.parent()
            .ok_or(Error::Contract("checkpoint file has no parent"))?
    };
    let config = Config::from_json(&std::fs::read_to_string(directory.join("config.json"))?)?;
    let (map, _) = apxinf_loader::safetensors::load_native_path(path).map_err(Error::Other)?;
    let weights = weights::Weights::load(&config, map)?;
    MiniCpm5::new(config, weights, backend)
}

fn admit(options: &LoadOptions) -> Result<()> {
    if !matches!(
        options.precision,
        ModelPrecision::Auto | ModelPrecision::Bf16
    ) || options.text_weight_dtype.is_some_and(|d| d != DType::BF16)
        || options.config.is_some()
        || options.synthetic.is_some()
        || options.calibration_path.is_some()
        || options.uniform_fp8_scale.is_some()
    {
        return Err(Error::Contract(
            "MiniCPM5 CUDA requires native checkpoint BF16 and no VLA/calibration overrides",
        ));
    }
    match options.model_variant.as_deref() {
        None | Some("auto") | Some("bf16") => {}
        Some(name) => {
            return Err(Error::Other(format!(
                "unsupported MiniCPM5 CUDA variant: {name}"
            )))
        }
    }
    if !options.assets.is_empty() {
        return Err(Error::Contract(
            "MiniCPM5 CUDA does not accept auxiliary assets",
        ));
    }
    Ok(())
}

#[cfg(test)]
mod golden;

#[cfg(test)]
mod admission_tests {
    use super::*;

    fn options(variant: Option<&str>) -> LoadOptions {
        LoadOptions {
            model_variant: variant.map(str::to_owned),
            ..LoadOptions::default()
        }
    }

    #[test]
    fn admission_needs_no_device_or_checkpoint() {
        assert!(admit(&options(None)).is_ok());
        assert!(admit(&options(Some("bf16"))).is_ok());
        assert!(admit(&options(Some("auto"))).is_ok());
        assert!(admit(&options(Some("bf16-compiled"))).is_err());
        assert!(admit(&options(Some("dspark"))).is_err());
        assert!(admit(&options(Some("mixed-w8"))).is_err());
    }
}

#[cfg(test)]
mod detection_tests {
    #[test]
    fn official_minicpm5_config_is_not_detected_as_llama() {
        crate::register();
        let directory = std::env::temp_dir().join(format!(
            "apxinf-minicpm5-detection-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&directory).unwrap();
        std::fs::write(
            directory.join("config.json"),
            super::official_config_json(),
        )
        .unwrap();
        assert_eq!(
            apxinf_model_api::AutoModel::detect_model_name(&directory).unwrap(),
            "minicpm5"
        );
        std::fs::write(
            directory.join("config.json"),
            r#"{"model_type":"llama","hidden_size":4096,"num_hidden_layers":32}"#,
        )
        .unwrap();
        assert_eq!(
            apxinf_model_api::AutoModel::detect_model_name(&directory).unwrap(),
            "llama"
        );
        std::fs::remove_dir_all(directory).unwrap();
    }
}
