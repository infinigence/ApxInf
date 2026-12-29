//! Muse Glimmer 1.5 text generation on Metal. Vision tensors stay on disk.
//!
//! The math follows `mlx_vlm.models.muse_glimmer.language`: centered RMSNorm
//! `(1 + weight)` in fp32, unscaled QK RMSNorm, Q scaled by `qk_scale_factor`,
//! RoPE only where `layer_rope_theta` is non-zero, a sigmoid attention gate,
//! SwiGLU, and `tanh` logit softcapping after `output_multiplier`.

mod config;
mod dflash;
mod model;
mod proposal;
mod weights;

pub use dflash::SpeculativeDecoder;

use crate::auto::{LoadOptions, LoadedModel, ModelPrecision};
use apxinf_core::{Backend, DType, Device, Error, Result};
use config::MuseConfig;
use model::MuseModel;
use std::path::Path;
use std::sync::Arc;

pub fn load(
    path: &Path,
    device: Device,
    backend: Arc<dyn Backend>,
    options: &LoadOptions,
) -> Result<LoadedModel> {
    if !matches!(device, Device::Metal(_)) || backend.device() != device {
        return Err(Error::UnsupportedDevice(device));
    }
    admit(options)?;
    let json = std::fs::read_to_string(path.join("config.json"))
        .map_err(|e| Error::Other(format!("cannot read Muse Glimmer config: {e}")))?;
    let config = MuseConfig::from_json(&json)?;
    let backend = backend
        .as_any()
        .downcast_ref::<apxinf_mlx::MlxBackend>()
        .ok_or_else(|| Error::Other("metal_muse_glimmer requires an MLX backend".into()))?
        .clone();
    Ok(LoadedModel::text(Box::new(MuseModel::new(
        config, path, backend,
    )?)))
}

/// The checkpoint is stored affine Q4. The CLI's default dtype flag does not
/// recast those tensors; F32 and BF16 are accepted as "use the stored weights".
fn admit(options: &LoadOptions) -> Result<()> {
    if options.synthetic.is_some()
        || options.config.is_some()
        || !options.assets.is_empty()
        || options.calibration_path.is_some()
        || options.tuning_path.is_some()
        || options.uniform_fp8_scale.is_some()
        || options.autotune
        || !matches!(
            options.precision,
            ModelPrecision::Auto | ModelPrecision::Bf16
        )
        || options
            .text_weight_dtype
            .is_some_and(|dtype| !matches!(dtype, DType::F32 | DType::BF16))
        || !matches!(options.model_variant.as_deref(), None | Some("auto"))
    {
        return Err(Error::Other(
            "metal_muse_glimmer loads the stored affine Q4 text checkpoint only. CUDA tuning, synthetic weights, and non-auto variants are unsupported".into(),
        ));
    }
    Ok(())
}
