//! NVIDIA CUDA model implementations built against `apxinf-model-api` and
//! `apxinf-cuda-new`.

#![cfg_attr(not(test), deny(unsafe_code))]

use std::path::Path;
use std::sync::Arc;

use apxinf_core::{Backend, Device, Error, Result};
use apxinf_model_api::registry::{self, DeviceKind};
use apxinf_model_api::{LoadOptions, LoadedModel};

#[cfg(feature = "cuda")]
mod accelerator;
pub mod cuda_cosmos3_edge;
pub mod cuda_cosmos_policy;
#[cfg(feature = "cuda")]
mod cuda_encoder_cache;
#[cfg(feature = "cuda")]
pub mod cuda_gpt_sovits;
#[cfg(feature = "cuda")]
pub mod cuda_minicpm5;
pub mod cuda_minimax_h3;
pub mod cuda_minimax_h3_image;
pub mod cuda_molmoact2;
#[cfg(feature = "cuda")]
pub mod cuda_qwen35moe;
#[cfg(feature = "cuda")]
pub mod cuda_qwen3_asr;
#[cfg(feature = "cuda")]
pub mod cuda_qwen3_tts;
#[cfg(feature = "cuda")]
pub mod cuda_vision_preprocess;
#[cfg(feature = "cuda")]
pub mod cuda_xvla;
pub mod d3;
pub mod gr00t;
pub mod pi05;
pub mod pi0fast;
#[cfg(feature = "cuda")]
pub mod qwen38;
pub mod qwen_drive;
#[cfg(feature = "cuda")]
pub mod smolvla;
pub mod walloss;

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

/// Register CUDA package detectors and (when `feature = "cuda"` is enabled)
/// the CUDA backend factory, config detectors, execution-policy support,
/// direct loaders, and registry entries. When CUDA is disabled, register
/// fail-closed stubs matching the documented error contracts.
pub fn register() {
    registry::register_package_detector("minimax-h3-image", |model_dir| {
        Ok(cuda_minimax_h3_image::is_package(model_dir).then(|| "minimax-h3-image".to_owned()))
    });
    registry::register_package_detector("minimax-h3", |model_dir| {
        Ok(cuda_minimax_h3::is_package(model_dir).then(|| "minimax-h3".to_owned()))
    });

    #[cfg(feature = "cuda")]
    {
        registry::register_backend(
            DeviceKind::Cuda,
            accelerator::create_cuda_new_backend_with_recipe_options,
        );
        registry::register_config_detector(
            "minicpm5",
            cuda_minicpm5::official_checkpoint_registry_name,
        );
        for name in [
            "molmoact2",
            "molmoact2-cuda",
            "cuda_molmoact2",
            "cosmos3-edge",
            "cuda_cosmos3_edge",
        ] {
            registry::register_execution_policy_support(DeviceKind::Cuda, name);
        }
    }

    for name in ["pi05", "pi05-cuda"] {
        registry::register_direct(DeviceKind::Cuda, name, load_cuda_pi05);
    }
    for name in ["d3", "d3-cuda"] {
        registry::register_direct(DeviceKind::Cuda, name, load_cuda_d3);
    }
    registry::register_direct(DeviceKind::Cpu, "d3", load_cuda_d3);
    registry::register_direct(DeviceKind::Hip, "d3", load_cuda_d3);
    for name in ["cosmos-policy", "cosmos-policy-cuda", "cuda_cosmos_policy"] {
        registry::register_direct(DeviceKind::Cuda, name, load_cosmos_policy);
        registry::register_direct(DeviceKind::Cpu, name, load_cosmos_policy);
        registry::register_direct(DeviceKind::Hip, name, load_cosmos_policy);
    }
    for name in ["minimax-h3", "minimax-h3-cuda", "cuda_minimax_h3"] {
        registry::register_direct(DeviceKind::Cuda, name, load_minimax_h3);
        registry::register_direct(DeviceKind::Cpu, name, load_minimax_h3);
        registry::register_direct(DeviceKind::Hip, name, load_minimax_h3);
    }
    for name in [
        "minimax-h3-image",
        "minimax-h3-image-cuda",
        "cuda_minimax_h3_image",
    ] {
        registry::register_direct(DeviceKind::Cuda, name, load_minimax_h3_image);
        registry::register_direct(DeviceKind::Cpu, name, load_minimax_h3_image);
        registry::register_direct(DeviceKind::Hip, name, load_minimax_h3_image);
    }
    for name in ["molmoact2", "molmoact2-cuda", "cuda_molmoact2"] {
        registry::register_direct(DeviceKind::Cuda, name, load_molmoact2);
        registry::register_direct(DeviceKind::Cpu, name, load_molmoact2);
        registry::register_direct(DeviceKind::Hip, name, load_molmoact2);
    }

    registry::register("qwen_drive", load_qwen_drive);
    #[cfg(feature = "cuda")]
    {
        registry::register("qwen38", load_qwen38);
        registry::register("qwen3_8", load_qwen38);
        // The NVFP4 checkpoint's config.json says model_type "qwen3_5" /
        // "qwen3_5_text"; register both so AutoModel's detection works on the
        // unmodified checkpoint directory.
        registry::register("qwen3_5", load_qwen38);
        registry::register("qwen3_5_text", load_qwen38);

        walloss::register_builtin();
        pi0fast::register_builtin();
        gr00t::register_builtin();
        smolvla::register_builtin();
        cuda_cosmos_policy::register_builtin();
        cuda_cosmos3_edge::register_builtin();
        cuda_minimax_h3_image::register_builtin();
        cuda_minimax_h3::register_builtin();
        registry::register("gpt_sovits", cuda_gpt_sovits::load::load);
        registry::register("qwen3_tts", cuda_qwen3_tts::load::load);
        registry::register("cuda_qwen3_tts", cuda_qwen3_tts::load::load);
        registry::register("qwen3_asr", cuda_qwen3_asr::load::load);
        cuda_xvla::register_builtin();
        cuda_molmoact2::register_builtin();
        registry::register("cuda_minicpm5", cuda_minicpm5::load);
        registry::register("minicpm5-cuda", cuda_minicpm5::load);
    }
}

fn load_cuda_pi05(path: &Path, device: Device, options: &LoadOptions) -> Result<LoadedModel> {
    #[cfg(feature = "cuda")]
    {
        pi05::load_with_cuda_new(path, device, options)
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (path, device, options);
        Err(Error::Other(
            "PI0.5 requires CPU, CUDA, HIP, DCU or MACA support".into(),
        ))
    }
}

fn load_cuda_d3(path: &Path, device: Device, options: &LoadOptions) -> Result<LoadedModel> {
    #[cfg(feature = "cuda")]
    {
        d3::load::load_with_cuda_new(path, device, options)
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (path, device, options);
        Err(Error::Other("d3-mini requires CUDA support".into()))
    }
}

fn load_cosmos_policy(path: &Path, device: Device, options: &LoadOptions) -> Result<LoadedModel> {
    #[cfg(feature = "cuda")]
    {
        cuda_cosmos_policy::load::load_with_cuda_new(path, device, options)
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (path, device, options);
        Err(Error::Other("Cosmos Policy requires CUDA support".into()))
    }
}

fn load_minimax_h3(path: &Path, device: Device, options: &LoadOptions) -> Result<LoadedModel> {
    #[cfg(feature = "cuda")]
    {
        cuda_minimax_h3::load::load_with_cuda_new(path, device, options)
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (path, device, options);
        Err(Error::Other("MiniMax-H3 requires CUDA support".into()))
    }
}

fn load_minimax_h3_image(
    path: &Path,
    device: Device,
    options: &LoadOptions,
) -> Result<LoadedModel> {
    #[cfg(feature = "cuda")]
    {
        cuda_minimax_h3_image::load::load_with_cuda_new(path, device, options)
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (path, device, options);
        Err(Error::Other(
            "MiniMax-H3-Image requires CUDA support".into(),
        ))
    }
}

fn load_molmoact2(path: &Path, device: Device, options: &LoadOptions) -> Result<LoadedModel> {
    #[cfg(feature = "cuda")]
    {
        cuda_molmoact2::load::load_with_cuda_new(path, device, options)
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (path, device, options);
        Err(Error::Other("MolmoAct2 requires CUDA support".into()))
    }
}

fn load_qwen_drive(
    path: &Path,
    device: Device,
    backend: Arc<dyn Backend>,
    options: &LoadOptions,
) -> Result<LoadedModel> {
    #[cfg(feature = "cuda")]
    {
        qwen_drive::load::load_registered(path, device, backend, options)
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (path, device, backend, options);
        Err(Error::Other(
            "qwen_drive planning requires the CUDA feature and a CUDA device".into(),
        ))
    }
}

#[cfg(feature = "cuda")]
fn load_qwen38(
    path: &Path,
    device: Device,
    _backend: Arc<dyn Backend>,
    options: &LoadOptions,
) -> Result<LoadedModel> {
    use apxinf_core::DType;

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
        path.parent().unwrap_or_else(|| Path::new("."))
    };
    let (tensors, metadata) = apxinf_loader::safetensors::load_native_path(path)
        .map_err(|error| Error::Other(format!("load {}: {error}", path.display())))?;
    let config = apxinf_loader::safetensors::config_from_metadata(&metadata);
    let recipe = apxinf_model_api::auto::cuda_recipe_options(options)?;
    let contract = if tensors.contains_key("model.visual.patch_embed.proj.weight") {
        let contract = apxinf_model_api::vision_preprocess::VisionContract::from_dir(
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
            return Err(Error::Other(
                "preprocessor_config.json: unsupported patch_size/temporal_patch_size/merge_size for qwen38".into(),
            ));
        }
        Some(contract)
    } else {
        None
    };
    let mut model = qwen38::Qwen38::load_with_recipe_options(
        config,
        tensors,
        device,
        recipe.online_tune,
        recipe.cache_dir,
    )?;
    model.set_cuda_image_preprocessing(cuda_images);
    if let Some(max_bytes) = options.encoder_cache_budget_bytes {
        model.set_encoder_cache_limits(apxinf_model_api::bounded_cache::CacheLimits {
            max_bytes,
            ..qwen38::DEFAULT_ENCODER_CACHE_LIMITS
        })?;
    }
    if let Some(contract) = contract {
        model.set_vision_contract(contract);
    }
    Ok(LoadedModel::text(Box::new(model)))
}
