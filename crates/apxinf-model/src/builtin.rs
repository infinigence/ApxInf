//! Built-in model registrations used by [`crate::AutoModel`].

use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

use apxinf_core::{Backend, DType, Device, Error, Result, Tensor};

use crate::auto::{LoadOptions, LoadedModel};
use crate::llama::{GeneralLlama, LlamaWeights};
use crate::qwen3vl::{GeneralQwen3VL, Qwen3VLConfig};
use crate::registry;

/// Register every implementation shipped in this crate. Re-registering is
/// harmless and keeps `AutoModel::load_model` self-contained for users.
pub fn register_builtin_models() {
    #[cfg(all(feature = "mlx", target_os = "macos", target_arch = "aarch64"))]
    registry::register("metal_clef", crate::metal_clef::load);
    #[cfg(all(feature = "mlx", target_os = "macos", target_arch = "aarch64"))]
    registry::register("metal_d3", crate::metal_d3::load);
    #[cfg(all(feature = "mlx", target_os = "macos", target_arch = "aarch64"))]
    registry::register("metal_minicpm5", crate::metal_minicpm5::load);
    #[cfg(all(feature = "mlx", target_os = "macos", target_arch = "aarch64"))]
    registry::register("metal_qwen3", crate::metal_qwen3::load);
    #[cfg(all(feature = "mlx", target_os = "macos", target_arch = "aarch64"))]
    registry::register("metal_qwen_image", crate::metal_qwen_image::load);
    #[cfg(all(feature = "mlx", target_os = "macos", target_arch = "aarch64"))]
    registry::register("metal_qwen3_tts", crate::metal_qwen3_tts::load);
    registry::register("llama", load_llama);
    registry::register("qwen3_vl", load_qwen3vl);
    registry::register("qwen3vl", load_qwen3vl);
    registry::register("qwen_drive", load_qwen_drive);
    #[cfg(feature = "cuda")]
    registry::register("qwen38", load_qwen38);
    #[cfg(feature = "cuda")]
    registry::register("qwen3_8", load_qwen38);
    // The NVFP4 checkpoint's config.json says model_type "qwen3_5" /
    // "qwen3_5_text"; register both so AutoModel's detection works on the
    // unmodified checkpoint directory.
    #[cfg(feature = "cuda")]
    registry::register("qwen3_5", load_qwen38);
    #[cfg(feature = "cuda")]
    registry::register("qwen3_5_text", load_qwen38);

    #[cfg(feature = "cuda")]
    crate::walloss::register_builtin();
    #[cfg(feature = "cuda")]
    crate::pi0fast::register_builtin();
    #[cfg(feature = "cuda")]
    crate::gr00t::register_builtin();
    #[cfg(feature = "hip")]
    crate::hip_gr00t::register_builtin();
    #[cfg(feature = "cuda")]
    crate::smolvla::register_builtin();
    #[cfg(feature = "cuda")]
    crate::cuda_cosmos_policy::register_builtin();
    #[cfg(feature = "cuda")]
    crate::cuda_cosmos3_edge::register_builtin();
    #[cfg(feature = "cuda")]
    crate::cuda_minimax_h3_image::register_builtin();
    #[cfg(feature = "cuda")]
    #[cfg(feature = "cuda")]
    crate::cuda_minimax_h3::register_builtin();
    #[cfg(feature = "cuda")]
    registry::register("gpt_sovits", crate::cuda_gpt_sovits::load::load);
    #[cfg(feature = "cuda")]
    crate::cuda_xvla::register_builtin();
}
fn load_llama(
    path: &Path,
    device: Device,
    backend: Arc<dyn Backend>,
    options: &LoadOptions,
) -> Result<LoadedModel> {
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
    let weights = LlamaWeights::from_map(&config, tensors)?;
    Ok(LoadedModel::text(Box::new(GeneralLlama::new(
        config, weights, backend,
    )?)))
}

fn load_qwen3vl(
    path: &Path,
    _device: Device,
    backend: Arc<dyn Backend>,
    _options: &LoadOptions,
) -> Result<LoadedModel> {
    let model_dir = if path.is_dir() {
        path
    } else {
        path.parent().unwrap_or_else(|| Path::new("."))
    };
    let config = Qwen3VLConfig::from_json_file(&model_dir.join("config.json"))?;
    let contract = crate::vision_preprocess::VisionContract::from_dir(model_dir, "qwen3vl", 1, DType::BF16)?;
    let (tensors, _) = apxinf_loader::safetensors::load_native_path(path)
        .map_err(|error| Error::Other(format!("load {}: {error}", path.display())))?;
    let mut model = GeneralQwen3VL::from_weights_with_backend(config, tensors, backend)?;
    model.set_vision_contract(contract);
    Ok(LoadedModel::text(Box::new(model)))
}

fn load_qwen_drive(
    path: &Path,
    device: Device,
    backend: Arc<dyn Backend>,
    options: &LoadOptions,
) -> Result<LoadedModel> {
    #[cfg(feature = "cuda")]
    {
        crate::qwen_drive::load::load_registered(path, device, backend, options)
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (path, device, backend, options);
        Err(Error::Other(
            "qwen_drive planning requires the CUDA feature and a CUDA device".into(),
        ))
    }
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

/// Qwen3.8-27B-NVFP4 on CUDA: safetensors shards in the checkpoint directory,
/// validated default execution (FlashInfer-GDN prefill, CUDA-graph decode,
/// split-KV attention).
#[cfg(feature = "cuda")]
fn load_qwen38(
    path: &Path,
    device: Device,
    _backend: Arc<dyn Backend>,
    options: &LoadOptions,
) -> Result<LoadedModel> {
    let cuda_images = match options.model_variant.as_deref() {
        None | Some("auto") => true,
        Some("cpu_preprocess") => false,
        Some(other) => return Err(Error::Other(format!("qwen38 unsupported model variant '{other}'; use auto or cpu_preprocess"))),
    };
    let model_dir = if path.is_dir() { path } else { path.parent().unwrap_or(Path::new(".")) };
    // Resolve explicit context admission before reading multi-GB shards. The
    // generic metadata parser currently misses nested VLM text configuration.
    let capacity = options.max_model_len.map(|requested| {
        let config_path = model_dir.join("config.json");
        let raw = std::fs::read_to_string(&config_path)
            .map_err(|error| Error::Other(format!("read {}: {error}", config_path.display())))?;
        let config = serde_json::from_str(&raw)
            .map_err(|error| Error::Other(format!("parse {}: {error}", config_path.display())))?;
        qwen38_context_capacity(&config, requested)
    }).transpose()?;
    let (tensors, metadata) = apxinf_loader::safetensors::load_native_path(path)
        .map_err(|error| Error::Other(format!("load {}: {error}", path.display())))?;
    let config = apxinf_loader::safetensors::config_from_metadata(&metadata);
    let recipe = crate::auto::cuda_recipe_options(options)?;
    let contract = if tensors.contains_key("model.visual.patch_embed.proj.weight") {
        let contract = crate::vision_preprocess::VisionContract::from_dir(model_dir, "qwen38", 16, DType::BF16)?;
        // The maintained Qwen38 kernel surface supports this checkpoint geometry.
        if (contract.patch_size, contract.temporal_patch_size, contract.spatial_merge_size) != (16, 2, 2) {
            return Err(Error::Other("preprocessor_config.json: unsupported patch_size/temporal_patch_size/merge_size for qwen38".into()));
        }
        Some(contract)
    } else { None };
    let mut model = crate::qwen38::Qwen38::load_with_recipe_options(
        config,
        tensors,
        device,
        recipe.online_tune,
        recipe.cache_dir,
        capacity,
    )?;
    model.set_cuda_image_preprocessing(cuda_images);
    if let Some(contract) = contract { model.set_vision_contract(contract); }
    Ok(LoadedModel::text(Box::new(model)))
}

#[cfg(any(feature = "cuda", test))]
fn qwen38_context_capacity(config: &serde_json::Value, requested: usize) -> Result<usize> {
    if requested == 0 || requested.checked_next_power_of_two().is_none() {
        return Err(Error::Other("qwen38 max_model_len is zero or overflows KV allocation".into()));
    }
    let declared = config.get("text_config")
        .and_then(|text| text.get("max_position_embeddings"))
        .or_else(|| config.get("max_position_embeddings"))
        .and_then(serde_json::Value::as_u64)
        .and_then(|value| usize::try_from(value).ok())
        .filter(|&value| value > 0)
        .ok_or_else(|| Error::Other("qwen38 config.json lacks a positive max_position_embeddings".into()))?;
    if requested > declared {
        return Err(Error::Other(format!(
            "qwen38 max_model_len={requested} exceeds checkpoint limit={declared}"
        )));
    }
    Ok(requested)
}

#[cfg(test)]
mod context_tests {
    use super::*;

    #[test]
    fn qwen38_capacity_uses_nested_text_limit_and_checks_boundaries() {
        let nested = serde_json::json!({"max_position_embeddings": 4096,
            "text_config": {"max_position_embeddings": 262144}});
        assert_eq!(qwen38_context_capacity(&nested, 73728).unwrap(), 73728);
        assert_eq!(qwen38_context_capacity(&nested, 262144).unwrap(), 262144);
        assert!(qwen38_context_capacity(&nested, 262145).is_err());
        assert!(qwen38_context_capacity(&nested, 0).is_err());
        assert!(qwen38_context_capacity(&nested, usize::MAX).is_err());
        assert!(qwen38_context_capacity(&serde_json::json!({}), 8192).is_err());
        assert!(qwen38_context_capacity(&serde_json::json!({"text_config": {
            "max_position_embeddings": -1}}), 8192).is_err());
        assert_eq!(qwen38_context_capacity(&serde_json::json!({
            "max_position_embeddings": 16384}), 16384).unwrap(), 16384);
    }
}
