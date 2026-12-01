use std::{path::Path, rc::Rc, sync::Arc};

use apxinf_core::{Backend, Device, Error, Result};

use super::{
    config,
    model::RldxModel,
    model_runner::RldxModelRunner,
    weights::{bf16, host::HostWeights},
};
use crate::auto::{LoadOptions, LoadedModel, ModelPrecision};
use crate::vla::ExecutionPolicy;

pub(crate) fn load(
    path: &Path,
    device: Device,
    backend: Arc<dyn Backend>,
    options: &LoadOptions,
) -> Result<LoadedModel> {
    if device != Device::Cuda(0) {
        return Err(Error::Other(
            "RLDX RC365 currently supports CUDA device 0 on Thor".into(),
        ));
    }
    if !matches!(
        options.model_variant.as_deref(),
        None | Some("auto" | "bf16")
    ) {
        return Err(Error::Other(
            "RLDX supports model_variant=auto or bf16".into(),
        ));
    }
    if options.config.is_some()
        || options.calibration_path.is_some()
        || options.uniform_fp8_scale.is_some()
        || options.synthetic.is_some()
        || options.num_views.is_some_and(|views| views != 12)
        || !matches!(
            options.precision,
            ModelPrecision::Auto | ModelPrecision::Bf16
        )
    {
        return Err(Error::Other(
            "RLDX does not support shape overrides or FP8 calibration".into(),
        ));
    }
    let root = if path.is_dir() {
        path
    } else {
        path.parent().unwrap_or(Path::new("."))
    };
    config::validate(root)?;
    let backend = crate::accelerator::downcast_cuda_new_arc(backend)
        .ok_or_else(|| Error::Other("RLDX requires the CUDA backend".into()))?;
    if backend.context().caps().sm != 110 {
        return Err(Error::Other(
            "RLDX BF16 is currently qualified only for Thor SM110".into(),
        ));
    }
    let host = HostWeights::load(path)?;
    let weights = bf16::upload(&host, 0)?;
    let recipe = crate::auto::cuda_recipe_options(options)?;
    let gemm_policy = apxinf_cuda_new::ops::GemmPolicy {
        online_tune: recipe.online_tune,
        cache_dir: recipe.cache_dir,
        ..Default::default()
    };
    let model = Rc::new(RldxModel::new(
        Arc::clone(backend.shared_context()),
        host,
        weights,
        gemm_policy,
    )?);
    Ok(LoadedModel::Vla(Box::new(RldxModelRunner::new(
        model,
        options
            .execution_policy
            .unwrap_or(ExecutionPolicy::PreferGraph),
    ))))
}
