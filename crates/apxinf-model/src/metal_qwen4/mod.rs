//! Hybrid MoE text model: gated-delta linear attention interleaved with sparse
//! full attention, routed experts, per-layer hyper-connections and a hashed
//! per-layer embedding.

pub mod config;
mod model;
mod weights;

pub use config::{Config, DenseQuantMode, QuantLaneConfig};
pub use model::{ModelSnapshot, Qwen4Model, StateInventoryBytes};

use crate::auto::{LoadOptions, LoadedModel};
use apxinf_core::{Backend, Device, Error, Result};
use apxinf_mlx::{MlxBackend, Stream};
use std::{path::Path, sync::Arc};

/// Registry loader. The family owns its own weight preparation and state, so
/// the loader only resolves the device and the checkpoint directory.
pub fn load(
    path: &Path,
    device: Device,
    backend: Arc<dyn Backend>,
    options: &LoadOptions,
) -> Result<LoadedModel> {
    if !matches!(device, Device::Metal(_)) {
        return Err(Error::UnsupportedDevice(device));
    }
    let native = backend
        .as_any()
        .downcast_ref::<MlxBackend>()
        .ok_or(Error::Contract("this family requires the native MLX backend"))?
        .clone();
    if native.device() != device {
        return Err(Error::DeviceMismatch {
            expected: device,
            got: native.device(),
        });
    }
    admit(options)?;
    let directory = if path.is_dir() {
        path
    } else {
        path.parent()
            .ok_or(Error::Contract("checkpoint file has no parent directory"))?
    };
    let json = std::fs::read_to_string(directory.join("config.json"))
        .map_err(|e| Error::Other(format!("cannot read checkpoint config: {e}")))?;
    let config = Config::from_json(&json)?;
    let index = device_index(device);
    let stream = Stream::metal(index)?;
    let model = Qwen4Model::load(stream, directory, config)?;
    Ok(LoadedModel::text(Box::new(TextAdapter { model, backend })))
}

fn device_index(device: Device) -> usize {
    match device {
        Device::Metal(index) => index,
        _ => 0,
    }
}

/// Reject every option this family does not implement, before the checkpoint
/// is read.
fn admit(options: &LoadOptions) -> Result<()> {
    if options.synthetic.is_some()
        || options.config.is_some()
        || !options.assets.is_empty()
        || options.calibration_path.is_some()
        || options.tuning_path.is_some()
        || options.uniform_fp8_scale.is_some()
        || options.autotune
    {
        return Err(Error::Other(
            "this family serves the original checkpoint only; synthetic, calibration, tuning and asset options are unsupported".into(),
        ));
    }
    if options
        .model_variant
        .as_deref()
        .is_some_and(|variant| !matches!(variant, "auto" | "reference"))
    {
        return Err(Error::Contract(
            "this family serves only the 'reference' path (default 'auto')",
        ));
    }
    Ok(())
}

/// Text-generation surface over the family's own decode loop.
struct TextAdapter {
    model: Qwen4Model,
    backend: Arc<dyn Backend>,
}

impl crate::llm_trait::LlmTrait for TextAdapter {
    fn load(
        _config: apxinf_loader::ModelConfig,
        _weights: std::collections::HashMap<String, apxinf_core::Tensor>,
        _device: Device,
    ) -> Result<Self> {
        Err(Error::Other(
            "this family needs its checkpoint directory and config; load it through the registry".into(),
        ))
    }

    fn forward(&mut self, token_ids: &[u32], start_pos: u32) -> Result<apxinf_core::Tensor> {
        if start_pos == 0 && self.model.position() != 0 {
            self.model.reset();
        }
        let mut rows = Vec::with_capacity(token_ids.len());
        for chunk in token_ids.chunks(1) {
            rows.push(self.model.step(chunk)?);
        }
        let _ = rows;
        Err(Error::Other(
            "full-sequence logits are not produced by the reference decode path".into(),
        ))
    }

    fn backend(&self) -> &dyn Backend {
        self.backend.as_ref()
    }

    fn sequence_capacity(&self) -> Option<usize> {
        Some(self.model.config().request_capacity())
    }

    fn reset(&mut self) {
        self.model.reset();
    }

    fn vocab_size(&self) -> usize {
        self.model.config().text.vocab_size
    }
}

#[cfg(test)]
mod tests {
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
        assert!(admit(&options(Some("auto"))).is_ok());
        assert!(admit(&options(Some("reference"))).is_ok());
        assert!(admit(&options(Some("quantized"))).is_err());
        let mut tuned = options(None);
        tuned.autotune = true;
        assert!(admit(&tuned).is_err());
        let mut with_asset = options(None);
        with_asset.assets.insert("draft".into(), "draft".into());
        assert!(admit(&with_asset).is_err());
    }
}
