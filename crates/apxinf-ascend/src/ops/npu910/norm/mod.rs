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
mod add_layer_norm;
#[cfg(feature = "910b-bf16-native")]
mod add_rms;
#[cfg(feature = "910b-bf16-native")]
mod gated_residual;
#[cfg(feature = "910b-bf16-native")]
pub use add_layer_norm::try_add_layer_norm_bf16;
#[cfg(feature = "910b-bf16-native")]
pub use add_rms::try_add_rms_bf16;
#[cfg(feature = "910b-bf16-int8")]
pub use add_rms::{try_add_rms_quant_bf16, AddRmsQuantOutput};
#[cfg(feature = "910b-bf16-native")]
pub use gated_residual::{
    try_action_adarms_initial_bf16, try_action_adarms_pair_bf16,
    try_gated_residual_adaptive_rms_bf16,
};
