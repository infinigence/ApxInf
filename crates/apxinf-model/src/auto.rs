//! Re-export `apxinf-model-api` loading contracts with built-in model
//! registrations performed automatically before detection or loading.

use std::path::Path;

use apxinf_core::{Device, Result};

pub use apxinf_model_api::auto::{
    cuda_recipe_options, metal_registry_name, CudaRecipeOptions, LoadOptions, LoadedModel,
    ModelPrecision, SyntheticWeights,
};

/// Stateless unified frontend that ensures all built-in models compiled into
/// this crate are registered before delegating to [`apxinf_model_api::AutoModel`].
pub struct AutoModel;

impl AutoModel {
    pub fn detect_model_name(path: impl AsRef<Path>) -> Result<String> {
        crate::builtin::register_builtin_models();
        apxinf_model_api::AutoModel::detect_model_name(path)
    }

    pub fn load_model(
        device: Device,
        path: impl AsRef<Path>,
        options: &LoadOptions,
    ) -> Result<LoadedModel> {
        crate::builtin::register_builtin_models();
        apxinf_model_api::AutoModel::load_model(device, path, options)
    }
}

pub(crate) fn cpu_pi05_config(frontend: &crate::pi05::Pi05Config) -> crate::cpu_pi05::Config {
    let gemma = |g: &crate::pi05::GemmaVariantConfig| crate::cpu_pi05::config::GemmaConfig {
        width: g.width,
        depth: g.depth,
        mlp_dim: g.mlp_dim,
        num_heads: g.num_heads,
        num_kv_heads: g.num_kv_heads,
        head_dim: g.head_dim,
    };
    crate::cpu_pi05::Config {
        action_dim: frontend.action_dim,
        action_horizon: frontend.action_horizon,
        max_token_len: frontend.max_token_len,
        num_flow_steps: frontend.num_flow_steps,
        flow_start_time: frontend.flow_start_time,
        num_views: frontend.num_views,
        image_size: frontend.image_size,
        patch_size: frontend.patch_size,
        vision_width: frontend.vision_width,
        vision_depth: frontend.vision_depth,
        vision_mlp_dim: frontend.vision_mlp_dim,
        vision_heads: frontend.vision_heads,
        vision_head_dim: frontend.vision_head_dim,
        vocab_size: frontend.vocab_size,
        rms_norm_eps: frontend.rms_norm_eps,
        layer_norm_eps: frontend.layer_norm_eps,
        rope_theta: frontend.rope_theta,
        time_min_period: frontend.time_min_period,
        time_max_period: frontend.time_max_period,
        language: gemma(&frontend.language),
        action_expert: gemma(&frontend.action_expert),
    }
}

/// A frontend's PI0.5 overrides (`LoadOptions::config`, the CUDA family's
/// type) as the HIP port's own config. Lives here, outside both families, so
/// neither imports the other.
#[cfg(feature = "hip")]
pub(crate) fn hip_pi05_config(frontend: &crate::pi05::Pi05Config) -> crate::hip_pi05::Config {
    let gemma = |g: &crate::pi05::GemmaVariantConfig| crate::hip_pi05::config::GemmaConfig {
        width: g.width,
        depth: g.depth,
        mlp_dim: g.mlp_dim,
        num_heads: g.num_heads,
        num_kv_heads: g.num_kv_heads,
        head_dim: g.head_dim,
    };
    crate::hip_pi05::Config {
        action_dim: frontend.action_dim,
        action_horizon: frontend.action_horizon,
        max_token_len: frontend.max_token_len,
        num_flow_steps: frontend.num_flow_steps,
        flow_start_time: frontend.flow_start_time,
        num_views: frontend.num_views,
        image_size: frontend.image_size,
        patch_size: frontend.patch_size,
        vision_width: frontend.vision_width,
        vision_depth: frontend.vision_depth,
        vision_mlp_dim: frontend.vision_mlp_dim,
        vision_heads: frontend.vision_heads,
        vision_head_dim: frontend.vision_head_dim,
        vocab_size: frontend.vocab_size,
        rms_norm_eps: frontend.rms_norm_eps,
        layer_norm_eps: frontend.layer_norm_eps,
        rope_theta: frontend.rope_theta,
        time_min_period: frontend.time_min_period,
        time_max_period: frontend.time_max_period,
        language: gemma(&frontend.language),
        action_expert: gemma(&frontend.action_expert),
    }
}

#[cfg(feature = "dcu")]
pub(crate) fn dcu_pi05_config(frontend: &crate::pi05::Pi05Config) -> crate::dcu_pi05::Config {
    let gemma = |g: &crate::pi05::GemmaVariantConfig| crate::dcu_pi05::config::GemmaConfig {
        width: g.width,
        depth: g.depth,
        mlp_dim: g.mlp_dim,
        num_heads: g.num_heads,
        num_kv_heads: g.num_kv_heads,
        head_dim: g.head_dim,
    };
    crate::dcu_pi05::Config {
        action_dim: frontend.action_dim,
        action_horizon: frontend.action_horizon,
        max_token_len: frontend.max_token_len,
        num_flow_steps: frontend.num_flow_steps,
        flow_start_time: frontend.flow_start_time,
        num_views: frontend.num_views,
        image_size: frontend.image_size,
        patch_size: frontend.patch_size,
        vision_width: frontend.vision_width,
        vision_depth: frontend.vision_depth,
        vision_mlp_dim: frontend.vision_mlp_dim,
        vision_heads: frontend.vision_heads,
        vision_head_dim: frontend.vision_head_dim,
        vocab_size: frontend.vocab_size,
        rms_norm_eps: frontend.rms_norm_eps,
        layer_norm_eps: frontend.layer_norm_eps,
        rope_theta: frontend.rope_theta,
        time_min_period: frontend.time_min_period,
        time_max_period: frontend.time_max_period,
        language: gemma(&frontend.language),
        action_expert: gemma(&frontend.action_expert),
    }
}

#[cfg(feature = "maca")]
pub(crate) fn maca_pi05_config(frontend: &crate::pi05::Pi05Config) -> crate::maca_pi05::Config {
    let gemma = |g: &crate::pi05::GemmaVariantConfig| crate::maca_pi05::config::GemmaConfig {
        width: g.width,
        depth: g.depth,
        mlp_dim: g.mlp_dim,
        num_heads: g.num_heads,
        num_kv_heads: g.num_kv_heads,
        head_dim: g.head_dim,
    };
    crate::maca_pi05::Config {
        action_dim: frontend.action_dim,
        action_horizon: frontend.action_horizon,
        max_token_len: frontend.max_token_len,
        num_flow_steps: frontend.num_flow_steps,
        flow_start_time: frontend.flow_start_time,
        num_views: frontend.num_views,
        image_size: frontend.image_size,
        patch_size: frontend.patch_size,
        vision_width: frontend.vision_width,
        vision_depth: frontend.vision_depth,
        vision_mlp_dim: frontend.vision_mlp_dim,
        vision_heads: frontend.vision_heads,
        vision_head_dim: frontend.vision_head_dim,
        vocab_size: frontend.vocab_size,
        rms_norm_eps: frontend.rms_norm_eps,
        layer_norm_eps: frontend.layer_norm_eps,
        rope_theta: frontend.rope_theta,
        time_min_period: frontend.time_min_period,
        time_max_period: frontend.time_max_period,
        language: gemma(&frontend.language),
        action_expert: gemma(&frontend.action_expert),
    }
}


#[cfg(test)]
mod tests {
    use super::*;
    use crate::builtin::register_builtin_models;
    use crate::registry;
    use crate::vla::ExecutionPolicy;
    use apxinf_core::Error;
    use std::path::PathBuf;

    #[test]
    fn encoder_cache_option_rejects_unsupported_families_and_devices() {
        for (name, device) in [
            ("llama", Device::Cuda(0)),
            ("qwen38", Device::Cpu),
            ("qwen38", Device::Metal(0)),
        ] {
            let options = LoadOptions {
                model_name: Some(name.into()),
                encoder_cache_budget_bytes: Some(0),
                ..Default::default()
            };
            let error = AutoModel::load_model(device, "missing-checkpoint", &options)
                .err()
                .unwrap()
                .to_string();
            assert!(
                error.contains("does not support encoder_cache_budget_bytes"),
                "{error}"
            );
        }
    }

    #[test]
    fn qwen38_preprocessing_variants_reach_the_family_loader() {
        let path = temporary_directory("qwen38-admission");
        for name in ["qwen38", "qwen3_8", "qwen3_5", "qwen3_5_text"] {
            let options = LoadOptions {
                model_name: Some(name.into()),
                model_variant: Some("auto".into()),
                ..LoadOptions::default()
            };
            let error = match AutoModel::load_model(Device::Cuda(0), &path, &options) {
                Ok(_) => panic!("empty directory must not load {name}"),
                Err(error) => error.to_string(),
            };
            assert!(
                !error.contains("does not yet support model_variant"),
                "{name}: {error}"
            );
        }
        std::fs::remove_dir_all(path).unwrap();
    }

    #[cfg(not(feature = "mlx"))]
    #[test]
    fn image_variants_reach_device_admission_without_mlx() {
        for family in ["qwen_image", "metal_qwen_image", "qwen_image-mlx"] {
            for variant in ["auto", "reference"] {
                let options = LoadOptions {
                    model_name: Some(family.into()),
                    model_variant: Some(variant.into()),
                    ..LoadOptions::default()
                };
                let error = AutoModel::load_model(
                    Device::Metal(0),
                    Path::new("checkpoint-must-not-be-opened"),
                    &options,
                )
                .err()
                .expect("MLX is unavailable");
                assert!(
                    matches!(error, Error::UnsupportedDevice(Device::Metal(0))),
                    "{family}/{variant}: {error}"
                );
            }
        }
    }

    #[test]
    fn explicit_execution_policy_is_rejected_before_unsupported_load() {
        for (name, device) in [
            ("pi05", Device::Cpu),
            ("pi05", Device::Cuda(0)),
            ("pi05-cuda", Device::Cuda(0)),
            ("pi05-hip", Device::Hip(0)),
            ("pi05", Device::Dcu(0)),
            ("pi05-dcu", Device::Dcu(0)),
            ("molmoact2", Device::Cpu),
            ("cosmos3-edge", Device::Metal(0)),
        ] {
            for policy in [ExecutionPolicy::Eager, ExecutionPolicy::PreferGraph, ExecutionPolicy::RequireGraph] {
                let options = LoadOptions {
                    model_name: Some(name.into()),
                    execution_policy: Some(policy),
                    ..LoadOptions::default()
                };
                let error = AutoModel::load_model(device, "checkpoint-must-not-be-opened", &options)
                    .err()
                    .expect("unsupported explicit execution policy must fail");
                assert_eq!(error.to_string(), Error::Other(format!(
                    "model {name} does not support execution_policy on {device}"
                )).to_string());
            }
        }
    }

    #[test]
    fn cuda_execution_policy_admission_matches_consuming_loaders() {
        for name in ["molmoact2", "molmoact2-cuda", "cuda_molmoact2", "cosmos3-edge", "cuda_cosmos3_edge"] {
            crate::builtin::register_builtin_models();
            assert_eq!(crate::registry::supports_execution_policy(name, Device::Cuda(0)), cfg!(feature = "cuda"), "{name}");
        }
    }

    #[test]
    fn cuda_recipe_tuning_is_explicit_and_independent_of_directory() {
        let mut options = LoadOptions::default();
        let recipe = cuda_recipe_options(&options).unwrap();
        assert_eq!(recipe.cache_dir, None);
        assert!(!recipe.online_tune);
        options.autotune = true;
        assert!(cuda_recipe_options(&options).unwrap().online_tune);
        options.tuning_path = Some(PathBuf::from("custom-recipes"));
        let recipe = cuda_recipe_options(&options).unwrap();
        assert_eq!(recipe.cache_dir.as_deref(), Some("custom-recipes"));
        assert!(recipe.online_tune);
        options.autotune = false;
        assert!(!cuda_recipe_options(&options).unwrap().online_tune);
    }

    #[test]
    fn source_hardware_tactics_defer_to_the_native_toolkit_directory() {
        let options = LoadOptions {
            tuning_path: Some(PathBuf::from(
                "/checkout/configs/tuning/nvidia/thor-sm110/tactics.json",
            )),
            ..LoadOptions::default()
        };
        assert_eq!(cuda_recipe_options(&options).unwrap().cache_dir, None);

        let options = LoadOptions {
            tuning_path: Some(PathBuf::from("/checkpoint/tactics.json")),
            ..LoadOptions::default()
        };
        assert_eq!(
            cuda_recipe_options(&options).unwrap().cache_dir.as_deref(),
            Some("/checkpoint/tactics.recipes")
        );
    }

    #[test]
    fn metal_rejects_legacy_registry_before_device_or_checkpoint_access() {
        fn legacy_factory(
            _path: &Path,
            _device: Device,
            _backend: std::sync::Arc<dyn apxinf_core::Backend>,
            _options: &LoadOptions,
        ) -> Result<LoadedModel> {
            Err(Error::Contract("legacy test factory reached"))
        }
        registry::register("test_metal_admission_legacy", legacy_factory);
        let path = Path::new("checkpoint-must-not-be-opened");
        let options = LoadOptions {
            model_name: Some("test_metal_admission_legacy".into()),
            ..LoadOptions::default()
        };
        // The existing CPU generic-registry route remains callable.
        assert!(matches!(
            AutoModel::load_model(Device::Cpu, path, &options),
            Err(Error::Contract("legacy test factory reached"))
        ));
        for name in ["test_metal_admission_legacy", "llama", "qwen3_vl"] {
            let options = LoadOptions {
                model_name: Some(name.into()),
                ..LoadOptions::default()
            };
            assert!(
                matches!(
                    AutoModel::load_model(Device::Metal(0), path, &options),
                    Err(Error::UnsupportedDevice(Device::Metal(0)))
                ),
                "accepted {name}"
            );
        }
        // A variant neither bypasses the family requirement nor reaches a device.
        for name in ["llama", "qwen3_vl"] {
            let options = LoadOptions {
                model_name: Some(name.into()),
                model_variant: Some("bf16-compiled".into()),
                ..LoadOptions::default()
            };
            assert!(
                matches!(
                    AutoModel::load_model(Device::Metal(0), path, &options),
                    Err(Error::UnsupportedDevice(Device::Metal(0)))
                ),
                "accepted {name} with a variant"
            );
        }
    }

    #[cfg(feature = "hip")]
    #[test]
    fn hip_pi05_config_converts_frontend_overrides_field_for_field() {
        let frontend = crate::pi05::Pi05Config {
            num_views: 2,
            action_horizon: 10,
            flow_start_time: 0.5,
            ..crate::pi05::Pi05Config::default()
        };
        let config = hip_pi05_config(&frontend);
        assert_eq!(
            (
                config.num_views,
                config.action_horizon,
                config.flow_start_time
            ),
            (2, 10, 0.5)
        );
        assert_eq!(
            config.language,
            crate::hip_pi05::config::GemmaConfig::GEMMA_2B
        );
        assert_eq!(config.vocab_size, frontend.vocab_size);
        config.validate().unwrap();
    }

    /// The MiniMax-H3 and MiniMax-H3-Image loaders own their `model_variant` validation;
    /// `AutoModel::load_model` forwards variants directly to the family loader.
    #[test]
    fn minimax_h3_families_admit_their_model_variants() {
        let path = temporary_directory("minimax-h3-admission");
        for name in [
            "minimax-h3-image",
            "minimax-h3-image-cuda",
            "cuda_minimax_h3_image",
            "minimax-h3",
            "minimax-h3-cuda",
            "cuda_minimax_h3",
        ] {
            let options = LoadOptions {
                model_name: Some(name.into()),
                model_variant: Some("int8_convrot".into()),
                ..LoadOptions::default()
            };
            let error = match AutoModel::load_model(Device::Cuda(0), &path, &options) {
                Ok(_) => panic!("empty directory must not load {name}"),
                Err(error) => error.to_string(),
            };
            assert!(
                !error.contains("does not yet support model_variant"),
                "{name}: {error}"
            );
        }
        std::fs::remove_dir_all(path).unwrap();
    }

    #[test]
    fn unported_families_reject_model_variant_fail_closed() {
        let path = temporary_directory("unported-variant-rejection");
        for name in ["llama", "qwen3_vl"] {
            let options = LoadOptions {
                model_name: Some(name.into()),
                model_variant: Some("bf16".into()),
                ..LoadOptions::default()
            };
            let error = match AutoModel::load_model(Device::Cpu, &path, &options) {
                Ok(_) => panic!("{name} must reject unsupported model_variant"),
                Err(error) => error.to_string(),
            };
            assert!(
                error.contains("does not yet support model_variant"),
                "{name}: {error}"
            );
        }
        std::fs::remove_dir_all(path).unwrap();
    }

    /// Cosmos Policy answers under both the family name and the name it
    /// registers its factory as, and `cosmos-policy-cuda` reaches it through
    /// the stripped qualifier rather than an entry of its own.
    #[test]
    fn cosmos_policy_admits_every_spelling_of_its_family() {
        let path = temporary_directory("cosmos-policy-admission");
        for name in ["cosmos-policy", "cosmos-policy-cuda", "cuda_cosmos_policy"] {
            let options = LoadOptions {
                model_name: Some(name.into()),
                model_variant: Some("bf16".into()),
                ..LoadOptions::default()
            };
            let error = match AutoModel::load_model(Device::Cuda(0), &path, &options) {
                Ok(_) => panic!("empty directory must not load {name}"),
                Err(error) => error.to_string(),
            };
            assert!(
                !error.contains("does not yet support model_variant"),
                "{name}: {error}"
            );
        }
        std::fs::remove_dir_all(path).unwrap();
    }

    /// MolmoAct2 answers under every spelling of its family, and an explicit `model_variant`
    /// reaches the family loader directly without a central allowlist.
    #[test]
    fn molmoact2_admits_every_spelling_and_leaves_the_variant_to_its_loader() {
        for name in ["molmoact2", "molmoact2-cuda", "cuda_molmoact2"] {
            let path = temporary_directory("molmoact2-admission");
            for (variant, family_error) in [("bf16", "MolmoAct2 config:"), ("fp16", "only the BF16 profile")] {
                let options = LoadOptions {
                    model_name: Some(name.into()),
                    model_variant: Some(variant.into()),
                    ..LoadOptions::default()
                };
                let error = match AutoModel::load_model(Device::Cuda(0), &path, &options) {
                    Ok(_) => panic!("an empty directory cannot load as MolmoAct2"),
                    Err(error) => error.to_string(),
                };
                assert!(
                    !error.contains("does not yet support model_variant"),
                    "model_name={name} model_variant={variant} was rejected before the family loader: {error}"
                );
                let expected = if cfg!(feature = "cuda") { family_error } else { "requires CUDA support" };
                assert!(error.contains(expected), "model_name={name} model_variant={variant}: {error}");
            }
            std::fs::remove_dir_all(path).unwrap();
        }
    }

    /// `Pi05Policy.from_pretrained(model_name="pi05-hip")` always sends a
    /// model_variant (`"auto"` by default). Both must pass admission and reach
    /// the PI0.5 loader; here that loader then fails for lack of a device or a
    /// checkpoint, which is fine — only the admission rejection is the bug.
    #[test]
    fn pi05_hip_alias_admits_auto_and_bf16_model_variants() {
        let path = temporary_directory("pi05-hip-admission");
        for variant in ["auto", "bf16"] {
            let options = LoadOptions {
                model_name: Some("pi05-hip".into()),
                model_variant: Some(variant.into()),
                ..LoadOptions::default()
            };
            let error = match AutoModel::load_model(Device::Hip(0), &path, &options) {
                Ok(_) => panic!("an empty directory cannot load as PI0.5"),
                Err(error) => error.to_string(),
            };
            assert!(
                !error.contains("does not yet support model_variant"),
                "model_variant={variant} was rejected before the PI0.5 loader: {error}"
            );
        }
        std::fs::remove_dir_all(path).unwrap();
    }

    /// `Gr00tN1d7` on HIP must resolve through the registry: detection reads
    /// `config.json:model_type`, the device suffix picks `Gr00tN1d7-hip`, and
    /// an `auto` or `bf16` model_variant passes admission so the request
    /// reaches this port's loader, which then rejects the empty directory --
    /// a rejection from routing instead is the bug this test catches.
    #[test]
    fn gr00t_hip_resolves_from_config_json_through_the_registry() {
        let path = temporary_directory("gr00t-hip-routing");
        std::fs::write(path.join("config.json"), r#"{"model_type": "Gr00tN1d7"}"#).unwrap();
        assert_eq!(
            AutoModel::detect_model_name(&path).unwrap(),
            "Gr00tN1d7",
            "detection must name the family from config.json"
        );
        #[cfg(feature = "hip")]
        {
            register_builtin_models();
            for name in ["Gr00tN1d7-hip", "gr00t-hip", "gr00t_n1_7-hip"] {
                assert!(registry::get(name).is_some(), "{name} is not registered");
            }
            for variant in ["auto", "bf16"] {
                let options = LoadOptions {
                    model_variant: Some(variant.into()),
                    ..LoadOptions::default()
                };
                let error = match AutoModel::load_model(Device::Hip(0), &path, &options) {
                    Ok(_) => panic!("an empty directory cannot load as GR00T"),
                    Err(error) => error.to_string(),
                };
                assert!(
                    !error.contains("does not yet support model_variant"),
                    "model_variant={variant} was rejected before the GR00T loader: {error}"
                );
                assert!(
                    !error.contains("no model implementation"),
                    "Gr00tN1d7 on HIP did not resolve to the registered factory: {error}"
                );
            }
        }
        std::fs::remove_dir_all(path).unwrap();
    }

    #[test]
    fn metal_variants_do_not_bypass_family_registration() {
        for family in ["llama", "qwen3_vl", "test_missing_metal_family"] {
            let options = LoadOptions {
                model_name: Some(family.into()),
                model_variant: Some("auto".into()),
                ..LoadOptions::default()
            };
            assert!(matches!(
                AutoModel::load_model(
                    Device::Metal(0),
                    Path::new("checkpoint-must-not-be-opened"),
                    &options,
                ),
                Err(Error::UnsupportedDevice(Device::Metal(0)))
            ));
        }
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn minicpm5_cuda_is_registered_and_admits_bf16() {
        register_builtin_models();
        assert!(registry::get("cuda_minicpm5").is_some());
        assert!(registry::get("minicpm5-cuda").is_some());
        let path = temporary_directory("minicpm5-admission");
        for name in ["minicpm5", "cuda_minicpm5", "minicpm5-cuda"] {
            let options = LoadOptions {
                model_name: Some(name.into()),
                model_variant: Some("bf16".into()),
                ..LoadOptions::default()
            };
            let error = match AutoModel::load_model(Device::Cuda(0), &path, &options) {
                Ok(_) => panic!("empty directory must not load {name}"),
                Err(error) => error.to_string(),
            };
            assert!(
                !error.contains("does not yet support model_variant"),
                "{name}: {error}"
            );
        }
        std::fs::remove_dir_all(path).unwrap();
    }

    #[test]
    fn metal_names_resolve_without_double_prefixes() {
        for family in ["qwen3", "minicpm5"] {
            let expected = format!("metal_{family}");
            assert_eq!(metal_registry_name(family), expected);
            assert_eq!(metal_registry_name(&expected), expected);
            assert_eq!(metal_registry_name(&format!("{family}-mlx")), expected);
            #[cfg(all(feature = "mlx", target_os = "macos", target_arch = "aarch64"))]
            {
                register_builtin_models();
                assert!(registry::get(&expected).is_some());
            }
        }
        assert_eq!(metal_registry_name("llama"), "metal_llama");
    }

    fn temporary_directory(label: &str) -> PathBuf {
        let path = std::env::temp_dir().join(format!(
            "apxinf-auto-{label}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&path).unwrap();
        path
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn official_minicpm5_config_is_not_detected_as_llama() {
        let directory = temporary_directory("minicpm5-detection");
        std::fs::write(
            directory.join("config.json"),
            crate::cuda_minicpm5::official_config_json(),
        )
        .unwrap();
        assert_eq!(
            AutoModel::detect_model_name(&directory).unwrap(),
            "minicpm5"
        );

        std::fs::write(
            directory.join("config.json"),
            r#"{"model_type":"llama","hidden_size":4096,"num_hidden_layers":32}"#,
        )
        .unwrap();
        assert_eq!(AutoModel::detect_model_name(&directory).unwrap(), "llama");
        std::fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn pi05_backend_names_do_not_cross_devices() {
        let dir = temporary_directory("dcu-pi05");
        let config = dir.join("config.json");
        std::fs::write(&config, r#"{"type":"pi05"}"#).unwrap();
        assert_eq!(AutoModel::detect_model_name(&dir).unwrap(), "pi05");
        std::fs::write(&config, r#"{"type":"pi05","model_type":"qwen3_5"}"#).unwrap();
        assert_eq!(AutoModel::detect_model_name(&dir).unwrap(), "qwen3_5");
        for (device, name) in [
            (Device::Dcu(0), "pi05-hip"),
            (Device::Dcu(0), "pi05-cuda"),
            (Device::Dcu(0), "gr00t"),
            (Device::Hip(0), "pi05-dcu"),
            (Device::Maca(0), "pi05-dcu"),
            (Device::Maca(0), "pi05-hip"),
            (Device::Maca(0), "gr00t"),
        ] {
            let options = LoadOptions {
                model_name: Some(name.into()),
                ..Default::default()
            };
            assert!(matches!(AutoModel::load_model(device, &dir, &options),
                Err(Error::UnsupportedDevice(d)) if d == device));
        }
        #[cfg(not(feature = "dcu"))]
        for name in ["pi05", "pi05-dcu"] {
            let options = LoadOptions {
                model_name: Some(name.into()),
                model_variant: Some("bf16".into()),
                ..Default::default()
            };
            assert!(
                matches!(AutoModel::load_model(Device::Dcu(0), &dir, &options),
                Err(Error::Other(message)) if message.contains("enable the dcu feature"))
            );
        }
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn d3_package_is_not_misdetected_as_generic_qwen3_5() {
        let directory = temporary_directory("d3-detection");
        std::fs::write(directory.join("config.json"), r#"{"model_type":"qwen3_5"}"#).unwrap();
        std::fs::write(
            directory.join("decision_config.json"),
            r#"{"format_id":"d3-code-readout-v1"}"#,
        )
        .unwrap();

        assert_eq!(AutoModel::detect_model_name(&directory).unwrap(), "d3");
        std::fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn mflux_qwen_image_export_is_detected_without_config_json() {
        let directory = temporary_directory("qwen-image-detection");
        std::fs::create_dir(directory.join("transformer")).unwrap();
        std::fs::write(
            directory.join("transformer/model.safetensors.index.json"),
            r#"{"weight_map":{"txt_in.text_norm.weight":"0.safetensors",
                "modulation.layers.1.weight":"1.safetensors"}}"#,
        )
        .unwrap();

        assert_eq!(
            AutoModel::detect_model_name(&directory).unwrap(),
            "qwen_image"
        );
        std::fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn minimax_h3_image_package_is_detected_by_its_manifest() {
        let directory = temporary_directory("h3-image-detection");
        assert!(
            AutoModel::detect_model_name(&directory).is_err(),
            "no manifest and no config.json"
        );
        std::fs::write(directory.join(crate::cuda_minimax_h3_image::MANIFEST), "{}").unwrap();
        assert_eq!(
            AutoModel::detect_model_name(&directory).unwrap(),
            "minimax-h3-image"
        );
        std::fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn minimax_h3_package_is_detected_by_its_manifest_and_not_as_the_image_family() {
        let directory = temporary_directory("h3-detection");
        assert!(
            AutoModel::detect_model_name(&directory).is_err(),
            "no manifest and no config.json"
        );
        std::fs::write(directory.join(crate::cuda_minimax_h3::MANIFEST), "{}").unwrap();
        assert_eq!(
            AutoModel::detect_model_name(&directory).unwrap(),
            "minimax-h3"
        );
        std::fs::remove_dir_all(directory).unwrap();
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn minimax_h3_names_reach_the_h3_loader_and_not_the_image_loader() {
        // An empty directory has no manifest, so each loader stops at its own package check before any device is opened.
        let directory = temporary_directory("h3-explicit");
        for (name, mentions) in [
            ("minimax-h3", "apxinf_h3.json"),
            ("minimax-h3-cuda", "apxinf_h3.json"),
            ("cuda_minimax_h3", "apxinf_h3.json"),
            ("minimax-h3-image", "apxinf_h3_image.json"),
        ] {
            let options = LoadOptions {
                model_name: Some(name.into()),
                ..LoadOptions::default()
            };
            let error = AutoModel::load_model(Device::Cuda(0), &directory, &options)
                .err()
                .unwrap_or_else(|| panic!("{name}: an empty directory must not load"))
                .to_string();
            assert!(error.contains(mentions), "{name}: {error}");
        }
        std::fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn non_d3_qwen3_5_detection_is_unchanged() {
        let directory = temporary_directory("qwen35-detection");
        std::fs::write(directory.join("config.json"), r#"{"model_type":"qwen3_5"}"#).unwrap();

        assert_eq!(AutoModel::detect_model_name(&directory).unwrap(), "qwen3_5");
        std::fs::remove_dir_all(directory).unwrap();
    }
}
