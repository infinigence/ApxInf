// SPDX-License-Identifier: Apache-2.0
//! UltraFast GR00T N1.7 for LIBERO-10 on SM89. Uses the standard CUDA backend.

mod model;
mod model_runner;
mod weights;

use std::path::Path;
use std::sync::Arc;

use apxinf_core::{Backend, Device, Error, Result};
use apxinf_cuda_new::ops::ultrafast::Library;

use crate::accelerator::downcast_cuda_new_arc;
use crate::auto::{LoadOptions, LoadedModel, ModelPrecision};
use crate::vla::ExecutionPolicy;

const MODEL_TYPE: &str = "ultrafast_cuda_gr00t";
const VARIANT: &str = "4090_best";

pub(crate) fn register_builtin() {
    crate::registry::register("ultrafast_cuda_gr00t-cuda", load);
}

fn load(
    path: &Path,
    device: Device,
    backend: Arc<dyn Backend>,
    options: &LoadOptions,
) -> Result<LoadedModel> {
    if !matches!(device, Device::Cuda(_)) {
        return Err(Error::UnsupportedDevice(device));
    }
    if !matches!(
        options.model_variant.as_deref(),
        None | Some("auto") | Some(VARIANT)
    ) || !matches!(options.precision, ModelPrecision::Auto)
    {
        return Err(Error::Other(
            "ultrafast_cuda_gr00t uses the 4090_best mixed BF16/INT8/FP8 variant".into(),
        ));
    }
    if options.synthetic.is_some()
        || options.config.is_some()
        || !options.assets.is_empty()
        || options.uniform_fp8_scale.is_some()
        || options.calibration_path.is_some()
        || options.text_weight_dtype.is_some()
    {
        return Err(Error::Other("ultrafast_cuda_gr00t requires a complete converted pack without runtime weight overrides".into()));
    }
    let backend = downcast_cuda_new_arc(backend).ok_or(Error::UnsupportedDevice(device))?;
    let ctx = backend.context();
    let ops = Library::new(ctx)?;
    let weights = weights::Weights::load(ctx, path)?;
    let model = model::Model {
        backend,
        ops,
        weights,
    };
    let policy = options
        .execution_policy
        .unwrap_or(ExecutionPolicy::RequireGraph);
    Ok(LoadedModel::Vla(Box::new(model_runner::ModelRunner::new(
        model, policy,
    ))))
}
