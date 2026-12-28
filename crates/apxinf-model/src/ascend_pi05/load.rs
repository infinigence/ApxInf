//! Load PI0.5 assets and assemble the Ascend model runner (BF16 residuals and selective INT8).

use super::model::{build_bf16_model, ModelVariant};
use super::*;
use crate::auto::{LoadOptions, LoadedModel, ModelPrecision};
use apxinf_core::Result;
use apxinf_core::{Device, Error};
use std::path::{Path, PathBuf};
use std::sync::Arc;

pub(crate) fn load(
    path: &Path,
    device: Device,
    options: &LoadOptions,
) -> Result<LoadedModel> {
    let Device::Npu(device_id) = device else {
        return Err(Error::Other("PI0.5 Ascend requires Device::Npu".into()));
    };
    let config = resolve_config(path, options)?;
    let context = Arc::new(backend::Context::new(device_id)?);
    backend::ops::validate_device(&context)?;
    Ok(LoadedModel::Vla(Box::new(load_model_runner(
        path, context, options, config,
    )?)))
}

fn resolve_config(path: &Path, options: &LoadOptions) -> Result<Pi05Config> {
    let overrides = &options.ascend_pi05;
    let config_path = artifact_root(path).join("config.json");
    let mut config = match overrides.config_json.as_deref() {
        Some(raw) => Pi05Config::parse_json(raw)?,
        None if config_path.is_file() => {
            let raw = std::fs::read_to_string(&config_path)
                .map_err(|err| Error::Other(format!("read {}: {err}", config_path.display())))?;
            Pi05Config::parse_json(&raw)?
        }
        None => Pi05Config::default(),
    };
    if let Some(horizon) = overrides.action_horizon {
        config.action_horizon = horizon;
    }
    if let Some(views) = options.num_views {
        if views == 0 || views > config.num_views {
            return Err(Error::Other(format!(
                "PI0.5 num_views={views} must be in 1..={}",
                config.num_views
            )));
        }
        config.num_views = views;
    }
    if let Some(steps) = overrides.num_flow_steps {
        config.num_flow_steps = steps;
    }
    if let Some(start_time) = overrides.flow_start_time {
        config.flow_start_time = start_time;
    }
    if let Some(solver) = overrides.denoise_solver.as_deref() {
        config.denoise_solver = solver.parse()?;
    }
    config.validate()?;
    Ok(config)
}

fn load_model_runner(
    path: &Path,
    backend: Arc<backend::Context>,
    options: &LoadOptions,
    config: Pi05Config,
) -> Result<Pi05ModelRunner> {
    let config = Arc::new(config);
    if options.precision != ModelPrecision::Auto {
        return Err(Error::Other(
            "PI0.5 uses model_variant instead of precision".into(),
        ));
    }

    let model_variant = options
        .model_variant
        .as_deref()
        .unwrap_or("bf16")
        .parse::<ModelVariantChoice>()?;
    let int8 = match model_variant {
        ModelVariantChoice::Auto | ModelVariantChoice::Bf16 => false,
        #[cfg(feature = "ascend-910b-selective-int8")]
        ModelVariantChoice::Int8Dynamic => true,
        _ => false,
    };
    // Offline FP8 (`fp8-mixed6`): the language backbone runs W8A8 with
    // pre-quantized F8E4M3 codes and per-output-channel scales, while vision and
    // the action expert stay BF16. Available on every dedicated 950 build; the
    // 910B packed path has no FP8 blocks.
    let fp8 = match model_variant {
        ModelVariantChoice::Fp8Static => {
            #[cfg(feature = "ascend-910b-bf16")]
            return Err(Error::Other(
                "PI0.5 Ascend model_variant=fp8_static requires a 950 build".into(),
            ));
            #[cfg(not(feature = "ascend-910b-bf16"))]
            true
        }
        ModelVariantChoice::Auto
        | ModelVariantChoice::Bf16
        | ModelVariantChoice::Int8Dynamic => false,
    };
    if int8 && fp8 {
        return Err(Error::Other(
            "PI0.5 Ascend model_variant cannot select int8 and fp8 at once".into(),
        ));
    }
    eprintln!(
        "[apxinf] PI0.5 Ascend model_variant={}",
        if fp8 {
            "fp8_static"
        } else if int8 {
            "int8_dynamic"
        } else {
            "bf16"
        }
    );

    let synthetic = options.synthetic;
    let gen_start = std::time::Instant::now();
    let host_weights = match synthetic {
        Some(synthetic) => Pi05Weights::synthetic(&config, synthetic.seed)?,
        None => Pi05Weights::from_safetensors_with_recipe(&config, path, int8, fp8)?,
    };
    eprintln!(
        "[apxinf] host_weights generation: {:.3}s",
        gen_start.elapsed().as_secs_f64()
    );
    backend::reset_h2d_diagnostics();
    let weights_start = std::time::Instant::now();
    #[cfg(feature = "ascend-910b-bf16")]
    let weights = Arc::new(Bf16Weights::from_host(&host_weights, &backend)?);
    #[cfg(not(feature = "ascend-910b-bf16"))]
    let weights = Arc::new(if fp8 {
        Bf16Weights::from_host_fp8_static(&host_weights, &backend)?
    } else if int8 {
        Bf16Weights::from_host_selective_int8(&host_weights, &backend)?
    } else {
        Bf16Weights::from_host(&host_weights, &backend)?
    });
    let weights_enqueue = weights_start.elapsed();
    // Synchronize stream once — all weight H2D copies were async.
    backend::synchronize(&backend)?;
    let weights_sync = weights_start.elapsed();
    eprintln!(
        "[apxinf] Bf16Weights::from_host: enqueue={:.3}s sync={:.3}s total={:.3}s",
        weights_enqueue.as_secs_f64(),
        (weights_sync - weights_enqueue).as_secs_f64(),
        weights_sync.as_secs_f64()
    );
    backend::print_h2d_diagnostics();

    backend::reset_h2d_diagnostics();
    let time_start = std::time::Instant::now();
    let time_embeddings = Arc::new(upload_time_embeddings_bf16(&config, &*backend)?);
    let time_enqueue = time_start.elapsed();
    // Synchronize stream once — time embedding H2D copies were async.
    backend::synchronize(&backend)?;
    let time_sync = time_start.elapsed();
    eprintln!(
        "[apxinf] upload_time_embeddings: enqueue={:.3}s sync={:.3}s total={:.3}s",
        time_enqueue.as_secs_f64(),
        (time_sync - time_enqueue).as_secs_f64(),
        time_sync.as_secs_f64()
    );
    backend::print_h2d_diagnostics();
    let model_start = std::time::Instant::now();
    let computation = build_bf16_model(Arc::clone(&backend), Arc::clone(&config), weights)?;
    let model = ModelVariant::new(computation, time_embeddings, int8, fp8)?;
    eprintln!(
        "[apxinf] build_bf16_model: {:.3}s",
        model_start.elapsed().as_secs_f64()
    );

    Ok(Pi05ModelRunner::new(backend, config, model))
}

fn artifact_root(path: &Path) -> &Path {
    if path.is_dir() {
        path
    } else {
        path.parent().unwrap_or_else(|| Path::new("."))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ascend_pi05::DenoiseSolver, AscendPi05Overrides};

    #[test]
    fn explicit_overrides_take_precedence_over_ascend_config_json() {
        let options = LoadOptions {
            num_views: Some(2),
            ascend_pi05: AscendPi05Overrides {
                config_json: Some(
                    r#"{"num_views":3,"chunk_size":50,"num_inference_steps":1,"flow_start_time":1.0,"denoise_solver":"ab2"}"#
                        .into(),
                ),
                action_horizon: Some(30),
                num_flow_steps: Some(7),
                flow_start_time: Some(0.75),
                ..AscendPi05Overrides::default()
            },
            ..LoadOptions::default()
        };
        let cfg = resolve_config(Path::new("model.safetensors"), &options).unwrap();
        assert_eq!(cfg.num_views, 2);
        assert_eq!(cfg.action_horizon, 30);
        assert_eq!(cfg.num_flow_steps, 7);
        assert_eq!(cfg.flow_start_time, 0.75);
        assert_eq!(cfg.denoise_solver, DenoiseSolver::Ab2);
    }

    #[test]
    fn final_solver_override_controls_minimum_step_count() {
        let mut options = LoadOptions {
            ascend_pi05: AscendPi05Overrides {
                config_json: Some(r#"{"num_flow_steps":1,"denoise_solver":"ab2"}"#.into()),
                ..AscendPi05Overrides::default()
            },
            ..LoadOptions::default()
        };
        let path = Path::new("model.safetensors");
        let err = resolve_config(path, &options).unwrap_err();
        assert!(err.to_string().contains("at least two flow steps"));

        options.ascend_pi05.denoise_solver = Some("euler".into());
        let cfg = resolve_config(path, &options).unwrap();
        assert_eq!(cfg.num_flow_steps, 1);
        assert_eq!(cfg.denoise_solver, DenoiseSolver::Euler);
    }
}
