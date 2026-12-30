//! Load PI0.5 assets and assemble the Ascend model runner (BF16 residuals and selective INT8).

use super::model::{build_bf16_model_with_policies, L3Policies, ModelVariant};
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
    config: Option<Pi05Config>,
) -> Result<LoadedModel> {
    let Device::Npu(device_id) = device else {
        return Err(Error::Other("PI0.5 Ascend requires Device::Npu".into()));
    };
    let context = Arc::new(backend::Context::new(device_id)?);
    backend::ops::validate_device(&context)?;
    Ok(LoadedModel::Vla(Box::new(load_model_runner(
        path, context, options, config,
    )?)))
}

pub(super) fn load_model_runner(
    path: &Path,
    backend: Arc<backend::Context>,
    options: &LoadOptions,
    config: Option<Pi05Config>,
) -> Result<Pi05ModelRunner> {
    let policies = L3Policies::default();
    load_model_runner_with_policies(path, backend, options, config, policies)
}

/// Build the PI0.5 configuration for one load, honouring the denoising-schedule
/// overrides the 910B loader exposes.
///
/// Precedence: explicit [`AscendPi05Overrides`] keywords (and
/// `options.num_views`) win over the checkpoint's `config.json`, which wins over
/// [`Pi05Config::default`]. `num_flow_steps` and `denoise_solver` are
/// independent fields: the solver is never derived from a variant suffix.
fn resolve_config(path: &Path, options: &LoadOptions) -> Result<Pi05Config> {
    let overrides = &options.ascend_pi05;
    let config_path = artifact_root(path).join("config.json");
    let mut config = match overrides.config_json.as_deref() {
        Some(raw) => Pi05Config::parse_json(raw)?,
        None if config_path.is_file() => Pi05Config::from_json_file(&config_path)?,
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

fn load_model_runner_with_policies(
    path: &Path,
    backend: Arc<backend::Context>,
    options: &LoadOptions,
    config: Option<Pi05Config>,
    policies: L3Policies,
) -> Result<Pi05ModelRunner> {
    let config = Arc::new(match config {
        Some(config) => config,
        None => resolve_config(path, options)?,
    });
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
    let mxfp4 = matches!(model_variant, ModelVariantChoice::Mxfp4);
    let int8 = match model_variant {
        ModelVariantChoice::Auto | ModelVariantChoice::Bf16 | ModelVariantChoice::Mxfp4 => false,
        #[cfg(not(feature = "ascend-910b-bf16"))]
        ModelVariantChoice::Int8Dynamic => true,
        _ => false,
    };
    // Offline FP8 (`fp8-mixed6`) consumes a checkpoint whose language linears
    // are pre-quantized (qweight/weight_scale) while vision and the expert keep
    // canonical BF16 weights. Only the ACLNN provider carries the FP8 W8A8
    // dispatch (aclnnQuantMatmulV4), so the packed 910B4 build rejects it.
    let fp8 = match model_variant {
        #[cfg(not(feature = "ascend-910b-bf16"))]
        ModelVariantChoice::Fp8Static => true,
        ModelVariantChoice::Fp8Static => {
            return Err(Error::Other(
                "PI0.5 Ascend model_variant=fp8_static requires the ACLNN build \
                 (features `ascend` or `ascend-910b-fusions`)"
                    .into(),
            ))
        }
        ModelVariantChoice::Auto
        | ModelVariantChoice::Bf16
        | ModelVariantChoice::Int8Dynamic
        | ModelVariantChoice::Mxfp4 => false,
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
        } else if mxfp4 {
            "mxfp4"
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
        None => Pi05Weights::from_safetensors_with_recipe(&config, path, int8, fp8, mxfp4)?,
    };
    eprintln!(
        "[apxinf] host_weights generation: {:.3}s",
        gen_start.elapsed().as_secs_f64()
    );
    apxinf_ascend::l3::reset_h2d_diagnostics();
    let weights_start = std::time::Instant::now();
    #[cfg(feature = "ascend-910b-bf16")]
    let weights = Arc::new(Bf16Weights::from_host(&host_weights, &backend)?);
    #[cfg(not(feature = "ascend-910b-bf16"))]
    let weights = Arc::new(if mxfp4 {
        #[cfg(feature = "ascend-950-mxfp4")]
        {
            Bf16Weights::from_host_mxfp4(&host_weights, &backend)?
        }
        #[cfg(not(feature = "ascend-950-mxfp4"))]
        {
            return Err(Error::Other(
                "PI0.5 Ascend model_variant=mxfp4 requires the `ascend-950-mxfp4` build".into(),
            ));
        }
    } else if fp8 {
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
    apxinf_ascend::l3::print_h2d_diagnostics();

    apxinf_ascend::l3::reset_h2d_diagnostics();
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
    apxinf_ascend::l3::print_h2d_diagnostics();
    let model_start = std::time::Instant::now();
    let computation = build_bf16_model_with_policies(
        Arc::clone(&backend),
        Arc::clone(&config),
        weights,
        policies,
    )?;
    let model = if fp8 {
        ModelVariant::Fp8Static {
            model: computation,
            time_embeddings,
        }
    } else if int8 {
        ModelVariant::Int8Dynamic {
            model: computation,
            time_embeddings,
        }
    } else if mxfp4 {
        ModelVariant::Mxfp4 {
            model: computation,
            time_embeddings,
        }
    } else {
        ModelVariant::bf16(computation, time_embeddings)?
    };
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
