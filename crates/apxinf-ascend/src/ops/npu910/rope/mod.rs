#[cfg(feature = "910b-bf16")]
mod packed_bf16;
#[cfg(not(feature = "910b-bf16"))]
mod standard;

#[cfg(feature = "910b-bf16")]
pub use packed_bf16::*;
#[cfg(not(feature = "910b-bf16"))]
pub use standard::*;

#[cfg(feature = "910b-selective-int8")]
pub(super) mod native;

#[cfg(feature = "910b-bf16-native")]
mod cast_partial_rope;
#[cfg(feature = "910b-bf16-native")]
pub use cast_partial_rope::try_cast_partial_rope_bf16;

#[cfg(feature = "910b-bf16-native")]
mod split_qkv_rope;
#[cfg(feature = "910b-bf16-native")]
pub use split_qkv_rope::try_split_qkv_rope_bf16;

#[cfg(feature = "910b-bf16-native")]
mod packed_qkv_rms_partial_rope;
#[cfg(feature = "910b-bf16-native")]
pub use packed_qkv_rms_partial_rope::try_packed_qkv_rms_partial_rope_bf16;
