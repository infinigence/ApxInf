//! Qwen3.5/3.6-35B-A3B BF16/FP16 visual component.
//!
//! Owns checkpoint validation, the original Final vision equations, CUDA Graph
//! profiles and 2048-wide per-image features. Cache policy is model-neutral;
//! checkpoint/device keys and payload validity remain local. No language model,
//! chat serving, KV reuse or MTP is registered by this component.
mod image_encoder;
mod vision;
pub(crate) use vision::{embed_and_replace, validate_input};
pub(crate) use vision_input::image_patch_offsets;
pub(crate) const IMAGE_TOKEN_ID: u32 = 248056;
pub(super) const MAX_IMAGES: usize = 16;
pub(super) use vision_weights::validate_manifest;
mod vision_config;
mod vision_input;
mod vision_weights;

pub use image_encoder::{EncoderCacheInfo, Qwen35VisionEncoder, DEFAULT_ENCODER_CACHE_LIMITS};
pub use vision_input::VisionConfig;

#[cfg(test)]
mod tests;
