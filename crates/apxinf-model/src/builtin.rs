//! Built-in model registrations used by [`crate::AutoModel`].

use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

use apxinf_core::{Backend, DType, Device, Error, Result, Tensor};

use crate::auto::{LoadOptions, LoadedModel};
use crate::llama::{GeneralLlama, LlamaWeights};
use crate::llm_trait::DEFAULT_KV_CACHE_CAPACITY;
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
    registry::register("metal_mistral_large5", crate::metal_mistral_large5::load);
    #[cfg(all(feature = "mlx", target_os = "macos", target_arch = "aarch64"))]
    registry::register("metal_nemochonk", crate::metal_mistral_large5::load);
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
    crate::cuda_minimax_h3::register_builtin();
    #[cfg(feature = "cuda")]
    registry::register("gpt_sovits", crate::cuda_gpt_sovits::load::load);
    #[cfg(feature = "cuda")]
    registry::register("qwen3_tts", crate::cuda_qwen3_tts::load::load);
    #[cfg(feature = "cuda")]
    registry::register("cuda_qwen3_tts", crate::cuda_qwen3_tts::load::load);
    #[cfg(feature = "cuda")]
    registry::register("qwen3_asr", crate::cuda_qwen3_asr::load::load);
    #[cfg(feature = "cuda")]
    crate::cuda_xvla::register_builtin();
    #[cfg(feature = "cuda")]
    crate::cuda_molmoact2::register_builtin();
    #[cfg(feature = "cuda")]
    registry::register("cuda_minicpm5", crate::cuda_minicpm5::load);
    #[cfg(feature = "cuda")]
    registry::register("minicpm5-cuda", crate::cuda_minicpm5::load);
}
fn load_llama(
    path: &Path,
    device: Device,
    backend: Arc<dyn Backend>,
    options: &LoadOptions,
) -> Result<LoadedModel> {
    let (mut tensors, metadata, kv_capacity) = load_fixed_kv_checkpoint(path, options)?;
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
    let mut config = apxinf_loader::safetensors::config_from_metadata(&metadata);
    config.max_seq_len = kv_capacity;
    let weights = LlamaWeights::from_map(&config, tensors)?;
    Ok(LoadedModel::text(Box::new(GeneralLlama::new(
        config, weights, backend,
    )?)))
}

fn load_qwen3vl(
    path: &Path,
    _device: Device,
    backend: Arc<dyn Backend>,
    options: &LoadOptions,
) -> Result<LoadedModel> {
    let model_dir = if path.is_dir() {
        path
    } else {
        path.parent().unwrap_or_else(|| Path::new("."))
    };
    let config = Qwen3VLConfig::from_json_file(&model_dir.join("config.json"))?;
    let kv_capacity = resolve_kv_capacity(
        options.max_kv_cache_capacity,
        Some(config.text.max_position_embeddings),
    )?;
    let contract =
        crate::vision_preprocess::VisionContract::from_dir(model_dir, "qwen3vl", 1, DType::BF16)?;
    let (tensors, _) = apxinf_loader::safetensors::load_native_path(path)
        .map_err(|error| Error::Other(format!("load {}: {error}", path.display())))?;
    let mut model =
        GeneralQwen3VL::from_weights_with_backend(config, tensors, backend, kv_capacity)?;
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
        Some(other) => {
            return Err(Error::Other(format!(
                "qwen38 unsupported model variant '{other}'; use auto or cpu_preprocess"
            )))
        }
    };
    let model_dir = if path.is_dir() {
        path
    } else {
        path.parent().unwrap_or(Path::new("."))
    };
    let (tensors, _, kv_capacity) = load_fixed_kv_checkpoint(path, options)?;
    let recipe = crate::auto::cuda_recipe_options(options)?;
    let contract = if tensors.contains_key("model.visual.patch_embed.proj.weight") {
        let contract = crate::vision_preprocess::VisionContract::from_dir(
            model_dir,
            "qwen38",
            16,
            DType::BF16,
        )?;
        // The maintained Qwen38 kernel surface supports this checkpoint geometry.
        if (
            contract.patch_size,
            contract.temporal_patch_size,
            contract.spatial_merge_size,
        ) != (16, 2, 2)
        {
            return Err(Error::Other("preprocessor_config.json: unsupported patch_size/temporal_patch_size/merge_size for qwen38".into()));
        }
        Some(contract)
    } else {
        None
    };
    let mut model = crate::qwen38::Qwen38::new_with_recipe_options(
        tensors,
        device,
        kv_capacity,
        recipe.online_tune,
        recipe.cache_dir,
    )?;
    model.set_cuda_image_preprocessing(cuda_images);
    if let Some(max_bytes) = options.encoder_cache_budget_bytes {
        model.set_encoder_cache_limits(crate::bounded_cache::CacheLimits {
            max_bytes,
            ..crate::qwen38::DEFAULT_ENCODER_CACHE_LIMITS
        })?;
    }
    if let Some(contract) = contract {
        model.set_vision_contract(contract);
    }
    Ok(LoadedModel::text(Box::new(model)))
}

fn resolve_kv_capacity(requested: Option<usize>, declared: Option<usize>) -> Result<usize> {
    let limit = declared.unwrap_or(i32::MAX as usize).min(i32::MAX as usize);
    let capacity = requested.unwrap_or_else(|| DEFAULT_KV_CACHE_CAPACITY.min(limit));
    if capacity == 0 || capacity > limit {
        return Err(Error::Other(format!(
            "max_kv_cache_capacity must be in 1..={limit}, got {capacity}"
        )));
    }
    Ok(capacity)
}

fn config_context_limit(config: &serde_json::Value) -> Result<Option<usize>> {
    config
        .get("text_config")
        .and_then(|text| text.get("max_position_embeddings"))
        .or_else(|| config.get("max_position_embeddings"))
        .map(|limit| {
            limit
                .as_u64()
                .and_then(|value| usize::try_from(value).ok())
                .filter(|&value| value > 0)
                .ok_or_else(|| Error::Other("invalid max_position_embeddings".into()))
        })
        .transpose()
}

fn checkpoint_context_limit(directory: &Path) -> Result<Option<usize>> {
    let path = directory.join("config.json");
    match std::fs::read_to_string(&path) {
        Ok(raw) => {
            let config = serde_json::from_str(&raw)
                .map_err(|error| Error::Other(format!("parse {}: {error}", path.display())))?;
            config_context_limit(&config)
        }
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(error) => Err(Error::Other(format!("read {}: {error}", path.display()))),
    }
}

fn embedded_context_limit(metadata: &HashMap<String, String>) -> Result<Option<usize>> {
    if let Some(config) = metadata
        .get("config")
        .and_then(|raw| serde_json::from_str(raw).ok())
    {
        if let Some(limit) = config_context_limit(&config)? {
            return Ok(Some(limit));
        }
    }
    metadata
        .get("max_position_embeddings")
        .map(|raw| {
            raw.parse()
                .map_err(|_| Error::Other("invalid max_position_embeddings".into()))
        })
        .transpose()
}

fn load_fixed_kv_checkpoint(
    path: &Path,
    options: &LoadOptions,
) -> Result<(HashMap<String, Tensor>, HashMap<String, String>, usize)> {
    // A directory or shard index identifies a checkpoint package. Validate its
    // config before reading the weights. A standalone file owns its metadata.
    let is_dir = path.is_dir();
    let directory = if is_dir {
        path
    } else {
        path.parent().unwrap_or(Path::new("."))
    };
    let standalone = !is_dir && path.extension().is_none_or(|ext| ext != "json");
    let requested = options.max_kv_cache_capacity;
    let package_capacity = if standalone {
        None
    } else {
        checkpoint_context_limit(directory)?
            .map(|limit| resolve_kv_capacity(requested, Some(limit)))
            .transpose()?
    };
    let (tensors, metadata) = apxinf_loader::safetensors::load_native_path(path)
        .map_err(|error| Error::Other(format!("load {}: {error}", path.display())))?;
    let capacity = match package_capacity {
        Some(capacity) => capacity,
        None => {
            let limit = match embedded_context_limit(&metadata)? {
                None if standalone => checkpoint_context_limit(directory)?,
                limit => limit,
            };
            resolve_kv_capacity(requested, limit)?
        }
    };
    Ok((tensors, metadata, capacity))
}
