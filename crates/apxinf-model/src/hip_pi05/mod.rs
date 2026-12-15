//! π0.5 on AMD GPUs, written directly against HIP (`apxinf_hip::native`) the
//! way `pi05/` is written against `apxinf-cuda-new`.
//!
//! A self-contained port: it owns its config ([`config`]), checkpoint reader
//! ([`weights::host`]), device weights, layer computations, inference plan and
//! loader, and imports no other model module. Agreement with the CUDA
//! implementation comes from both passing the same accuracy fixtures, not from
//! shared code. Frontend config overrides (`LoadOptions::config`, typed as
//! `pi05::Pi05Config`) are converted by `AutoModel`, outside this module, and
//! arrive here as this port's own [`Config`].
//!
//! The module layout mirrors PI0.5: `model/` owns the forward math,
//! `model_runner/` owns request validation, the plan cache, execution and
//! graph capture, `weights/` owns checkpoint mapping and the device weight
//! tree. BF16 only; see [`model_runner`] for the execution policies.

pub mod config;
mod load;
pub mod math;
pub mod rtc_approx;
mod model;
mod model_runner;
mod weights;

pub use config::Config;
pub(crate) use load::load;
pub use load::load_runner;
pub use model::{HipPi05Model, PrefixKvCache, PrefixMask};
pub use model_runner::{HipPi05Prepared, HipPi05Runner};

/// The pre-restructure path of the checkpoint module. Every item lives in
/// `weights::host` now; this keeps `hip_pi05::checkpoint::…` compiling for
/// callers that were written against the old layout.
pub mod checkpoint {
    pub use super::weights::host::{
        ActionLayer, Attention, Checkpoint, LanguageLayer, LayerNorm, Linear, Mlp, VisionBlock,
    };
}

/// The pre-restructure path of the runner module; the types are
/// `model_runner`'s, re-exported here under their old spelling.
pub mod runner {
    pub use super::model_runner::{HipPi05Prepared, HipPi05Runner};
}
