//! Private Nano blocks over the standard 910 operators and the shared patch projection.

#[cfg(feature = "ascend-910b-bf16-cann")]
mod action;
#[cfg(feature = "ascend-910b-bf16-cann")]
mod math;
#[cfg(feature = "ascend-910b-bf16-cann")]
mod prefill;
mod vision;

pub(in crate::ascend_walloss) use vision::PatchEmbedding;

#[cfg(feature = "ascend-910b-bf16-cann")]
mod bf16_cann;
#[cfg(feature = "ascend-910b-bf16-cann")]
use super::Inputs;
#[cfg(feature = "ascend-910b-bf16-cann")]
pub(super) use bf16_cann::PreparedBlocks;

#[cfg(feature = "ascend-910b-bf16-cann")]
pub(in crate::ascend_walloss) use vision::{
    supports_vision_frame_batching, supports_vision_half_rotation,
};
