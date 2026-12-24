//! PyO3 bindings for the ApxInf VLA runtime.
//!
//! This crate is the **binding layer** of the ApxInf Python frontend. It exposes
//! bare-model inference (no processor) directly to Python, `import`-ready, and
//! removes the subprocess + stdio hop the old serving path relied on.
//!
//! The public inference tier is numpy-in / numpy-out (host):
//!
//! * **L1** [`ActionRunner::infer`] — caller supplies resized RGB `uint8` images;
//!   the selected Rust runtime converts RGB to patches.
//!
//! **L0** diagnostics (pre-computed `patches`, preprocessed grids, checkpoint-free
//! synthetic models) live on [`ActionDiagnostics`] (`_ActionDiagnostics`), and
//! offline FP8 activation probes live on [`Calibrator`] (`_Calibrator`), keeping
//! the production [`ActionRunner`] surface narrow (`load`, `contract`, `prepare`,
//! `infer`).
//!
//! Both return the **normalized-domain** action as a `float32` numpy array of
//! shape `[action_horizon, action_dim]`. Inference accepts optional exact
//! caller-provided noise. When it is omitted, a model-owned counter-based stream
//! generates the initial latent through the selected runtime. The
//! `*_seeded` variants remain available for explicitly keyed replay. No processor
//! lives here.
//!
//! PI0.5 supports CPU inference with its FP32 reference variant and optional
//! OpenBLAS GEMM. CUDA model variants require the `cuda` feature
//! and a CUDA device.
//!


mod action;
mod asr;
mod decision;
mod speech;
mod tokenizer;

pub use action::{ActionContract, ActionDiagnostics, ActionRunner, Calibrator};
pub use asr::AsrRunner;
pub use decision::DecisionRunner;
pub use speech::SpeechRunner;
pub use tokenizer::{HfTokenizer, PySentencePieceTokenizer};

use action::PackedRgbU8;

use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;

use apxinf_core::Device;
use apxinf_model::{ExecutionPolicy, ImageLayout, ModelPrecision};

/// Map any Rust error into a Python `RuntimeError`.
pub(crate) fn runtime_err<E: std::fmt::Display>(error: E) -> PyErr {
    PyRuntimeError::new_err(error.to_string())
}

pub(crate) fn parse_device(spec: &str) -> PyResult<Device> {
    let (kind, index) = match spec.split_once(':') {
        Some((kind, index)) => {
            let index = index.parse::<usize>().map_err(|_| {
                PyValueError::new_err(format!(
                    "apxinf_py.load: invalid device index in `{spec}` (expected e.g. `cuda:0` or `metal:0`)"
                ))
            })?;
            (kind, index)
        }
        None => (spec, 0),
    };
    match kind {
        "cuda" => Ok(Device::Cuda(index)),
        "hip" => Ok(Device::Hip(index)),
        "dcu" => Ok(Device::Dcu(index)),
        "maca" => Ok(Device::Maca(index)),
        "metal" | "mlx" => Ok(Device::Metal(index)),
        "cpu" => Ok(Device::Cpu),
        other => Err(PyValueError::new_err(format!(
            "apxinf_py.load: unknown device `{other}` (expected cuda|hip|dcu|maca|metal|mlx|cpu)"
        ))),
    }
}

pub(crate) fn parse_precision(spec: &str) -> PyResult<ModelPrecision> {
    match spec {
        "auto" => Ok(ModelPrecision::Auto),
        "fp8" => Ok(ModelPrecision::Fp8),
        "bf16" => Ok(ModelPrecision::Bf16),
        "int8" | "w8a8" => Ok(ModelPrecision::W8A8),
        other => Err(PyValueError::new_err(format!(
            "apxinf_py.load: unknown precision `{other}` (expected auto|fp8|bf16|int8)"
        ))),
    }
}

pub(crate) fn parse_execution_policy(spec: &str) -> PyResult<ExecutionPolicy> {
    match spec {
        "eager" => Ok(ExecutionPolicy::Eager),
        "prefer-graph" => Ok(ExecutionPolicy::PreferGraph),
        "require-graph" => Ok(ExecutionPolicy::RequireGraph),
        other => Err(PyValueError::new_err(format!(
            "apxinf_py.load: unknown execution `{other}` (expected eager|prefer-graph|require-graph)"
        ))),
    }
}

pub(crate) fn parse_layout(spec: &str) -> PyResult<ImageLayout> {
    match spec {
        "nhwc" => Ok(ImageLayout::Nhwc),
        "nchw" => Ok(ImageLayout::Nchw),
        other => Err(PyValueError::new_err(format!(
            "apxinf_py.infer_rgb: layout must be nhwc|nchw, got `{other}`"
        ))),
    }
}

#[pymodule]
fn apxinf_py(module: &Bound<'_, PyModule>) -> PyResult<()> {
    #[cfg(feature = "cuda")]
    module.add(
        "QWEN_DRIVE_FIXED_SCENE_TOKENS",
        apxinf_model::qwen_drive::FIXED_SCENE_TOKENS,
    )?;
    module.add_class::<ActionRunner>()?;
    module.add_class::<ActionContract>()?;
    module.add_class::<Calibrator>()?;
    module.add_class::<ActionDiagnostics>()?;
    module.add_class::<SpeechRunner>()?;
    module.add_class::<AsrRunner>()?;
    module.add_class::<DecisionRunner>()?;
    module.add_class::<PackedRgbU8>()?;
    module.add_class::<HfTokenizer>()?;
    module.add_class::<PySentencePieceTokenizer>()?;
    module.add("__version__", env!("CARGO_PKG_VERSION"))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_device_forms() {
        assert!(matches!(parse_device("cuda").unwrap(), Device::Cuda(0)));
        assert!(matches!(parse_device("hip").unwrap(), Device::Hip(0)));
        assert!(matches!(parse_device("hip:2").unwrap(), Device::Hip(2)));
        assert_eq!(parse_device("dcu").unwrap(), Device::Dcu(0));
        assert_eq!(parse_device("dcu:2").unwrap(), Device::Dcu(2));
        assert!(parse_device("dcu:-1").is_err());
        assert_eq!(parse_device("maca").unwrap(), Device::Maca(0));
        assert_eq!(parse_device("maca:2").unwrap(), Device::Maca(2));
        assert!(parse_device("maca:-1").is_err());
        assert!(matches!(parse_device("cuda:1").unwrap(), Device::Cuda(1)));
        assert!(matches!(parse_device("cpu").unwrap(), Device::Cpu));
        assert_eq!(parse_device("metal").unwrap(), Device::Metal(0));
        assert_eq!(parse_device("metal:1").unwrap(), Device::Metal(1));
        assert_eq!(parse_device("mlx:0").unwrap(), Device::Metal(0));
        assert!(parse_device("metal:").is_err());
        assert!(parse_device("mlx:-1").is_err());
        assert!(parse_device("tpu").is_err());
        assert!(parse_device("cuda:x").is_err());
    }

    #[test]
    fn parses_precision_forms() {
        assert_eq!(parse_precision("auto").unwrap(), ModelPrecision::Auto);
        assert_eq!(parse_precision("fp8").unwrap(), ModelPrecision::Fp8);
        assert_eq!(parse_precision("bf16").unwrap(), ModelPrecision::Bf16);
        assert_eq!(parse_precision("int8").unwrap(), ModelPrecision::W8A8);
        assert_eq!(parse_precision("w8a8").unwrap(), ModelPrecision::W8A8);
        assert!(parse_precision("fp4").is_err());
    }

    #[test]
    fn parses_layout_forms() {
        assert_eq!(parse_layout("nhwc").unwrap(), ImageLayout::Nhwc);
        assert_eq!(parse_layout("nchw").unwrap(), ImageLayout::Nchw);
        assert!(parse_layout("hwcn").is_err());
    }

}
