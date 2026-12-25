//! Qwen3.6-35B-A3B mixed-precision checkpoint and scalar text and image runtime.
pub mod architecture;
#[cfg(feature = "cuda")]
mod attention_backend;
pub mod config;
#[cfg(feature = "cuda")]
mod decoder;
#[cfg(feature = "cuda")]
mod device_weights;
#[cfg(feature = "cuda")]
mod execution;
#[cfg(feature = "cuda")]
mod forward;
pub mod loader;
pub mod runtime_weights;
pub mod weights;
#[cfg(feature = "cuda")]
const MAX_BATCH_ROWS: usize = 4;
#[cfg(feature = "cuda")]
mod scalar;
#[cfg(feature = "cuda")]
mod session;
#[cfg(feature = "cuda")]
pub(crate) use scalar::load;
#[cfg(feature = "cuda")]
mod vision_input;
#[cfg(feature = "cuda")]
pub mod vision;
