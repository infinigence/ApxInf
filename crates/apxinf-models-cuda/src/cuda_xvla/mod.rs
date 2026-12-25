//! X-VLA 0.9B: DaViT vision tower + Florence-2 BART encoder + soft-prompted
//! action transformer.
//!
//! Port target: 2toINF/X-VLA @ 6bc2513, checkpoint `X-VLA-Libero` (ee6d action
//! space, 30-step horizon, 10 linear flow steps). Semantics, operator choices and
//! validation gates are documented in `doc/xvla.md`.

#[cfg(feature = "cuda")]
pub(crate) mod backend;
pub mod config;
pub mod math;

pub use config::XvlaConfig;

#[cfg(feature = "cuda")]
pub(crate) mod load;

#[cfg(feature = "cuda")]
pub(crate) mod model;

#[cfg(feature = "cuda")]
pub(crate) mod runtime;

#[cfg(feature = "cuda")]
pub(crate) use runtime::register_builtin;

#[cfg(feature = "cuda")]
pub(crate) mod weights;
