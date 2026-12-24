//! Built-in model registrations used by [`crate::AutoModel`].

use std::path::Path;
use std::sync::Arc;

use apxinf_core::{Backend, Device, Error, Result};
#[cfg(feature = "cuda")]
use apxinf_core::DType;

use crate::auto::{LoadOptions, LoadedModel};
use crate::registry::{self, DeviceKind};

/// Register every implementation shipped in this crate. Re-registering is
/// harmless and keeps `AutoModel::load_model` self-contained for users.
pub fn register_builtin_models() {
    apxinf_models_cpu::register();
    #[cfg(feature = "hip")]
    apxinf_models_hip::register();
    #[cfg(feature = "dcu")]
    apxinf_models_dcu::register();
    #[cfg(feature = "maca")]
    apxinf_models_maca::register();
    #[cfg(feature = "mlx")]
    apxinf_models_mlx::register();

    #[cfg(feature = "cuda")]
    registry::register_backend(DeviceKind::Cuda, |device, allow_online_tune, recipe_cache_dir| {
        crate::accelerator::create_backend_with_recipe_options(
            device,
            allow_online_tune,
            recipe_cache_dir,
        )
    });

    registry::register_package_detector("minimax-h3-image", |model_dir| {
        Ok(crate::cuda_minimax_h3_image::is_package(model_dir)
            .then(|| "minimax-h3-image".to_owned()))
    });
    registry::register_package_detector("minimax-h3", |model_dir| {
        Ok(crate::cuda_minimax_h3::is_package(model_dir).then(|| "minimax-h3".to_owned()))
    });
    #[cfg(feature = "cuda")]
    registry::register_config_detector(
        "minicpm5",
        crate::cuda_minicpm5::official_checkpoint_registry_name,
    );

    #[cfg(feature = "cuda")]
    for name in [
        "molmoact2",
        "molmoact2-cuda",
        "cuda_molmoact2",
        "cosmos3-edge",
        "cuda_cosmos3_edge",
    ] {
        registry::register_execution_policy_support(DeviceKind::Cuda, name);
    }

    // Disabled-feature stubs preserve explicit error messages for non-enabled backends.
    #[cfg(not(feature = "dcu"))]
    {
        registry::register_direct(DeviceKind::Dcu, "pi05", |_path, _device, _options| {
            Err(Error::Other(
                "DCU support not compiled in; enable the dcu feature".into(),
            ))
        });
        registry::register_direct(DeviceKind::Dcu, "pi05-dcu", |_path, _device, _options| {
            Err(Error::Other(
                "DCU support not compiled in; enable the dcu feature".into(),
            ))
        });
    }
    #[cfg(not(feature = "maca"))]
    registry::register_direct(DeviceKind::Maca, "pi05", |_path, _device, _options| {
        Err(Error::Other(
            "MACA support not compiled in; enable the maca feature".into(),
        ))
    });
    #[cfg(not(feature = "hip"))]
    {
        registry::register_direct(DeviceKind::Hip, "pi05", |_path, _device, _options| {
            Err(Error::Other(
                "PI0.5 requires CPU, CUDA, HIP, DCU or MACA support".into(),
            ))
        });
        registry::register_direct(DeviceKind::Hip, "pi05-hip", |_path, _device, _options| {
            Err(Error::Other(
                "PI0.5 requires CPU, CUDA, HIP, DCU or MACA support".into(),
            ))
        });
    }

    // Direct CUDA loaders (bypassing create_backend).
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
    registry::register("qwen38", load_qwen38);
    #[cfg(feature = "cuda")]
    registry::register("qwen3_8", load_qwen38);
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
    let (tensors, metadata) = apxinf_loader::safetensors::load_native_path(path)
        .map_err(|error| Error::Other(format!("load {}: {error}", path.display())))?;
    let config = apxinf_loader::safetensors::config_from_metadata(&metadata);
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
    let mut model = crate::qwen38::Qwen38::load_with_recipe_options(
        config,
        tensors,
        device,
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







fn load_cuda_pi05(path: &Path, device: Device, options: &LoadOptions) -> Result<LoadedModel> {
    #[cfg(feature = "cuda")]
    {
        crate::pi05::load_with_cuda_new(path, device, options)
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
        crate::d3::load::load_with_cuda_new(path, device, options)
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
        crate::cuda_cosmos_policy::load::load_with_cuda_new(path, device, options)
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
        crate::cuda_minimax_h3::load::load_with_cuda_new(path, device, options)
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
        crate::cuda_minimax_h3_image::load::load_with_cuda_new(path, device, options)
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
        crate::cuda_molmoact2::load::load_with_cuda_new(path, device, options)
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (path, device, options);
        Err(Error::Other("MolmoAct2 requires CUDA support".into()))
    }
}
