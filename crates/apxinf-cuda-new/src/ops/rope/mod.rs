pub(crate) mod contracts;
mod decode;
mod fixed;
pub(crate) mod launch;
mod multimodal;
mod partial;
mod prefill;
mod qkv;
mod rms_precomputed;
mod rope;
pub use rms_precomputed::{rms_norm_apply_precomputed, staged_rms_rope_128};

pub use contracts::{RopeArgs, RopeSemantic};
pub use decode::{
    decode_rope, decode_rotation, DecodeRopeArgs, DecodeRotationArgs, DecodeRotationPosition,
};
pub use prefill::{split_qkv_rope_append, SplitQkvRopeAppendArgs};
pub use fixed::*;
pub use multimodal::{
    multimodal_rope, split_qk_axial_rope_with_frequencies, split_qkv_axial_rope,
    split_qkv_mrope_cache, AxialRopeArgs, AxialRopeNumerics, MropeCacheArgs, MultimodalRopeArgs,
};
pub use partial::{partial_rope, rotary_dim};
pub use qkv::{split_grouped_qkv, split_qkv_cache, GroupedQkvRopeArgs, QkvCacheRopeArgs};
pub(crate) use rope::apply_precomputed;
pub use rope::{
    apply_batched as execute_batched, apply_fractional_mrope as execute_fractional_mrope,
    apply_fractional_mrope_into as execute_fractional_mrope_into, apply_mrope as execute_mrope,
    apply_vision_2d, rope,
};

#[cfg(test)]
pub(crate) const DOC_IDS: &[&str] = &["RmsNormPrecomputedRoPE"];
