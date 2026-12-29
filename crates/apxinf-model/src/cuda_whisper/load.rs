//! Registry entry for the Whisper family.

use std::path::Path;
use std::sync::Arc;

use apxinf_core::{Backend, Device, Error, Result};

use crate::auto::{LoadOptions, LoadedModel, ModelPrecision};
use crate::generation_config::{GenerationConfigSource, GenerationOptions};

use super::model::WhisperModel;

/// Validate every load option instead of silently ignoring unsupported ones.
fn validate_options(options: &LoadOptions) -> Result<()> {
    if options.precision != ModelPrecision::Auto {
        return Err(Error::Other(
            "whisper requires the FP16 converted checkpoint; use precision=auto".into(),
        ));
    }
    if options.model_variant.is_some() {
        return Err(Error::Other(
            "whisper does not support model_variant".into(),
        ));
    }
    if options.execution_policy.is_some() {
        return Err(Error::Other(
            "whisper does not support execution_policy".into(),
        ));
    }
    if options.text_weight_dtype.is_some() {
        return Err(Error::Other(
            "whisper does not support text_weight_dtype".into(),
        ));
    }
    if options.calibration_path.is_some() {
        return Err(Error::Other(
            "whisper does not support calibration_path".into(),
        ));
    }
    if options.weight_layout_budget_bytes.is_some() {
        return Err(Error::Other(
            "whisper does not support weight_layout_budget_bytes".into(),
        ));
    }
    if options.encoder_cache_budget_bytes.is_some() {
        return Err(Error::Other(
            "whisper does not support encoder_cache_budget_bytes".into(),
        ));
    }
    if !options.assets.is_empty() {
        return Err(Error::Other(
            "whisper does not support named assets".into(),
        ));
    }
    if options.d3_text_profile_limit.is_some() || options.d3_text_profile_token_budget.is_some() {
        return Err(Error::Other(
            "whisper does not support d3 text profile options".into(),
        ));
    }
    if options.num_views.is_some() {
        return Err(Error::Other("whisper does not support num_views".into()));
    }
    if options.config.is_some() {
        return Err(Error::Other(
            "whisper does not support config overrides".into(),
        ));
    }
    if options.synthetic.is_some() {
        return Err(Error::Other(
            "whisper does not support synthetic weights".into(),
        ));
    }
    if options.uniform_fp8_scale.is_some() {
        return Err(Error::Other(
            "whisper does not support uniform_fp8_scale".into(),
        ));
    }
    if !matches!(options.generation_config, GenerationConfigSource::Auto) {
        return Err(Error::Other(
            "whisper does not support generation_config overrides".into(),
        ));
    }
    if options.generation_overrides != GenerationOptions::default() {
        return Err(Error::Other(
            "whisper does not support generation_overrides".into(),
        ));
    }
    if let Some(tuning) = options.tuning_path.as_deref() {
        if !tuning.is_absolute() {
            return Err(Error::Other(
                "whisper tuning directory must be an absolute path".into(),
            ));
        }
    }
    Ok(())
}

/// Registry entry for the Whisper family.
pub fn load(
    path: &Path,
    device: Device,
    _backend: Arc<dyn Backend>,
    options: &LoadOptions,
) -> Result<LoadedModel> {
    validate_options(options)?;
    let device_id = match device {
        Device::Cuda(device_id) => device_id,
        other => return Err(Error::UnsupportedDevice(other)),
    };
    let recipe = crate::auto::cuda_recipe_options(options)?;
    let model = WhisperModel::load(path, device_id, recipe.online_tune, recipe.cache_dir)?;
    Ok(LoadedModel::Asr(Box::new(model)))
}

#[cfg(test)]
mod tests {
    use super::validate_options;
    use crate::auto::{LoadOptions, ModelPrecision, SyntheticWeights};
    use crate::generation_config::{GenerationConfigSource, GenerationOptions};
    use crate::vla::ExecutionPolicy;
    use apxinf_core::DType;
    use std::collections::BTreeMap;
    use std::path::PathBuf;

    #[test]
    fn default_options_are_accepted() {
        validate_options(&LoadOptions::default()).unwrap();
    }

    #[test]
    fn unsupported_options_are_rejected_explicitly() {
        let mut assets = BTreeMap::new();
        assets.insert("extra".to_string(), PathBuf::from("extra.bin"));
        let cases = vec![
            (
                "precision",
                LoadOptions {
                    precision: ModelPrecision::Bf16,
                    ..LoadOptions::default()
                },
                "precision=auto",
            ),
            (
                "model_variant",
                LoadOptions {
                    model_variant: Some("auto".into()),
                    ..LoadOptions::default()
                },
                "model_variant",
            ),
            (
                "execution_policy",
                LoadOptions {
                    execution_policy: Some(ExecutionPolicy::Eager),
                    ..LoadOptions::default()
                },
                "execution_policy",
            ),
            (
                "text_weight_dtype",
                LoadOptions {
                    text_weight_dtype: Some(DType::F16),
                    ..LoadOptions::default()
                },
                "text_weight_dtype",
            ),
            (
                "calibration_path",
                LoadOptions {
                    calibration_path: Some(PathBuf::from("calibration.json")),
                    ..LoadOptions::default()
                },
                "calibration_path",
            ),
            (
                "weight_layout_budget_bytes",
                LoadOptions {
                    weight_layout_budget_bytes: Some(0),
                    ..LoadOptions::default()
                },
                "weight_layout_budget_bytes",
            ),
            (
                "assets",
                LoadOptions {
                    assets,
                    ..LoadOptions::default()
                },
                "named assets",
            ),
            (
                "d3_text_profile_limit",
                LoadOptions {
                    d3_text_profile_limit: Some(1),
                    ..LoadOptions::default()
                },
                "d3 text profile",
            ),
            (
                "d3_text_profile_token_budget",
                LoadOptions {
                    d3_text_profile_token_budget: Some(1),
                    ..LoadOptions::default()
                },
                "d3 text profile",
            ),
            (
                "num_views",
                LoadOptions {
                    num_views: Some(1),
                    ..LoadOptions::default()
                },
                "num_views",
            ),
            (
                "config",
                LoadOptions {
                    config: Some(Default::default()),
                    ..LoadOptions::default()
                },
                "config",
            ),
            (
                "synthetic",
                LoadOptions {
                    synthetic: Some(SyntheticWeights { seed: 1 }),
                    ..LoadOptions::default()
                },
                "synthetic",
            ),
            (
                "uniform_fp8_scale",
                LoadOptions {
                    uniform_fp8_scale: Some(1.0),
                    ..LoadOptions::default()
                },
                "uniform_fp8_scale",
            ),
            (
                "generation_config",
                LoadOptions {
                    generation_config: GenerationConfigSource::ApxInf,
                    ..LoadOptions::default()
                },
                "generation_config",
            ),
            (
                "generation_overrides",
                LoadOptions {
                    generation_overrides: GenerationOptions {
                        max_new_tokens: Some(1),
                        ..GenerationOptions::default()
                    },
                    ..LoadOptions::default()
                },
                "generation_overrides",
            ),
            (
                "encoder_cache_budget_bytes",
                LoadOptions {
                    encoder_cache_budget_bytes: Some(0),
                    ..LoadOptions::default()
                },
                "encoder_cache_budget_bytes",
            ),
            (
                "tuning_path",
                LoadOptions {
                    tuning_path: Some(PathBuf::from("relative-recipes")),
                    ..LoadOptions::default()
                },
                "absolute path",
            ),
        ];
        for (name, options, needle) in cases {
            let message = validate_options(&options).unwrap_err().to_string();
            assert!(message.contains(needle), "{name}: {message}");
        }
    }

    #[test]
    fn absolute_tuning_path_is_accepted() {
        validate_options(&LoadOptions {
            tuning_path: Some(PathBuf::from("/tmp/whisper-recipes")),
            autotune: true,
            ..LoadOptions::default()
        })
        .unwrap();
    }

    #[test]
    fn automodel_rejects_whisper_variant_and_policy_before_loading() {
        for (name, options) in [
            (
                "model_variant",
                LoadOptions {
                    model_name: Some("whisper".into()),
                    model_variant: Some("auto".into()),
                    ..LoadOptions::default()
                },
            ),
            (
                "execution_policy",
                LoadOptions {
                    model_name: Some("whisper".into()),
                    execution_policy: Some(ExecutionPolicy::Eager),
                    ..LoadOptions::default()
                },
            ),
        ] {
            let error = crate::AutoModel::load_model(
                apxinf_core::Device::Cuda(0),
                std::path::Path::new("checkpoint-must-not-be-opened"),
                &options,
            )
            .err()
            .expect("unsupported whisper option must fail admission")
            .to_string();
            assert!(error.contains("whisper"), "{name}: {error}");
            assert!(error.contains(name), "{name}: {error}");
        }
    }
}
