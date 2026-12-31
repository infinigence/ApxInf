#[cfg(feature = "910b-bf16")]
mod packed_bf16;
#[cfg(not(feature = "910b-bf16"))]
mod standard;

#[cfg(feature = "910b-bf16")]
pub use packed_bf16::*;
#[cfg(not(feature = "910b-bf16"))]
pub use standard::*;

#[cfg(feature = "910b-bf16-native")]
mod packed_self_attention;
#[cfg(feature = "910b-bf16-native")]
pub use packed_self_attention::*;

#[cfg(all(feature = "910b-bf16-native", not(feature = "910b-bf16")))]
mod prefill_attention;
#[cfg(all(feature = "910b-bf16-native", not(feature = "910b-bf16")))]
mod short_gqa;

#[cfg(all(feature = "910b-bf16-native", not(feature = "910b-bf16")))]
mod pack_kv;
#[cfg(all(feature = "910b-bf16-native", not(feature = "910b-bf16")))]
pub use pack_kv::*;

#[cfg(feature = "910b-selective-int8")]
pub(super) mod native;

mod visibility;
pub use visibility::AttentionVisibility;

use apxinf_core::Tensor;

/// Reusable handoff storage for the native 868-token vision attention path.
#[derive(Default)]
pub struct PackedSelfAttentionScratch {
    #[cfg(feature = "910b-bf16-native")]
    vision: Option<(Tensor, Tensor)>,
}
