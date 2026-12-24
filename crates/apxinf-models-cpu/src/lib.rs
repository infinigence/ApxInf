//! Portable CPU and `dyn Backend` model implementations (`cpu_pi05`, `llama`, `qwen3vl`).

#![cfg_attr(not(test), deny(unsafe_code))]

use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

use apxinf_core::{Backend, DType, Device, Error, Result, Tensor};
use apxinf_model_api::registry::{self, DeviceKind};
use apxinf_model_api::{LoadOptions, LoadedModel};

pub mod cpu_pi05;
pub mod llama;
pub mod qwen3vl;

pub mod trace {
    #[cfg(feature = "cuda")]
    pub use apxinf_cuda_new::nvtx::{range, Range};

    #[cfg(not(feature = "cuda"))]
    pub struct Range;

    #[cfg(not(feature = "cuda"))]
    #[inline]
    pub fn range(_name: &str) -> Range {
        Range
    }
}

#[cfg(feature = "cuda")]
pub(crate) fn downcast_cuda_new(backend: &dyn Backend) -> Option<&apxinf_cuda_new::CudaNewBackend> {
    backend
        .as_any()
        .downcast_ref::<apxinf_cuda_new::CudaNewBackend>()
}

/// Register the CPU backend factory and all models owned by this crate.
pub fn register() {
    registry::register_backend(DeviceKind::Cpu, |_device, _online_tune, _cache_dir| {
        Ok(Arc::new(apxinf_cpu::CpuBackend))
    });
    registry::register_direct(DeviceKind::Cpu, "pi05", cpu_pi05::load_direct);
    registry::register("llama", load_llama);
    registry::register("qwen3_vl", load_qwen3vl);
    registry::register("qwen3vl", load_qwen3vl);
}

fn load_llama(
    path: &Path,
    device: Device,
    backend: Arc<dyn Backend>,
    options: &LoadOptions,
) -> Result<LoadedModel> {
    if options.model_variant.is_some() {
        return Err(Error::Other(
            "model llama does not yet support model_variant".into(),
        ));
    }
    options.reject_family_overrides("llama")?;
    let (mut tensors, metadata) = apxinf_loader::safetensors::load_native_path(path)
        .map_err(|error| Error::Other(format!("load {}: {error}", path.display())))?;
    if let Some(dtype) = options.text_weight_dtype {
        if !matches!(dtype, DType::F32 | DType::BF16) {
            return Err(Error::Other(format!(
                "Llama text weights support f32 or bf16, not {dtype}"
            )));
        }
    }
    if matches!(device, Device::Cpu) || options.text_weight_dtype == Some(DType::F32) {
        upcast_bf16_weights(&mut tensors)?;
    }
    let config = apxinf_loader::safetensors::config_from_metadata(&metadata);
    let weights = llama::LlamaWeights::from_map(&config, tensors)?;
    Ok(LoadedModel::text(Box::new(llama::GeneralLlama::new(
        config, weights, backend,
    )?)))
}

fn load_qwen3vl(
    path: &Path,
    _device: Device,
    backend: Arc<dyn Backend>,
    options: &LoadOptions,
) -> Result<LoadedModel> {
    if options.model_variant.is_some() {
        return Err(Error::Other(
            "model qwen3vl does not yet support model_variant".into(),
        ));
    }
    options.reject_family_overrides("qwen3vl")?;
    let model_dir = if path.is_dir() {
        path
    } else {
        path.parent().unwrap_or_else(|| Path::new("."))
    };
    let config = qwen3vl::Qwen3VLConfig::from_json_file(&model_dir.join("config.json"))?;
    let contract = apxinf_model_api::vision_preprocess::VisionContract::from_dir(
        model_dir,
        "qwen3vl",
        1,
        DType::BF16,
    )?;
    let (tensors, _) = apxinf_loader::safetensors::load_native_path(path)
        .map_err(|error| Error::Other(format!("load {}: {error}", path.display())))?;
    let mut model = qwen3vl::GeneralQwen3VL::from_weights_with_backend(config, tensors, backend)?;
    model.set_vision_contract(contract);
    Ok(LoadedModel::text(Box::new(model)))
}

fn upcast_bf16_weights(tensors: &mut HashMap<String, Tensor>) -> Result<()> {
    for tensor in tensors.values_mut() {
        if tensor.dtype() != DType::BF16 {
            continue;
        }
        let shape = tensor.shape().dims().to_vec();
        *tensor = Tensor::from_f32(shape, &tensor.to_f32_vec()?)?;
    }
    Ok(())
}
