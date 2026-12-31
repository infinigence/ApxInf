//! Ascend device weights for PI0.5.
//!
//! BF16 residual storage with optional Selective-99 INT8 projections, or the
//! offline FP8 (`fp8-mixed6`) recipe.

#[cfg(not(feature = "ascend-910b-bf16"))]
mod bf16;
#[cfg(feature = "ascend-910b-bf16")]
#[path = "bf16_packed.rs"]
mod bf16;
#[cfg(not(feature = "ascend-910b-bf16"))]
mod fp8_static;
mod fp8_static_calibration;
mod host;
#[cfg(not(feature = "ascend-910b-bf16"))]
mod int8_dynamic;
#[cfg(feature = "ascend-950-mxfp4")]
mod mxfp4;
mod packing;

pub use bf16::*;
#[cfg(not(feature = "ascend-910b-bf16"))]
pub use fp8_static::*;
pub use fp8_static_calibration::*;
pub use host::*;
pub use packing::*;

use crate::ascend_pi05::{backend, sinusoidal_time_embedding, Pi05Config};
use apxinf_core::{Result, Tensor};

pub fn upload_time_embeddings_bf16(config: &Pi05Config, context: &backend::Context) -> Result<Vec<Tensor>> {
    (0..config.num_flow_steps)
        .map(|step| {
            let time = config.flow_start_time * (1.0 - step as f32 / config.num_flow_steps as f32);
            let values = sinusoidal_time_embedding(
                time,
                config.action_expert.width,
                config.time_min_period,
                config.time_max_period,
            )
            .into_iter()
            .map(half::bf16::from_f32)
            .collect::<Vec<_>>();
            backend::to_device(
                context,
                &Tensor::from_bf16(vec![1, config.action_expert.width], &values)?,
            )
        })
        .collect()
}
