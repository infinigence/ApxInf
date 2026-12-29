mod candidates;
pub(crate) mod contracts;
pub(crate) mod launch;
mod indexed_context;
mod norm;
mod rms_modulation;

pub use indexed_context::{indexed_context_rms, supports_indexed_context};
pub use rms_modulation::{rms_modulate, supports_rms_modulation};

pub use contracts::{BiasOrder, NormNumerics};
pub use norm::{
    channel_l2_norm, channel_l2_norm_silu, fused_add_channel_l2_norm_silu, fused_add_norm, norm,
    residual_add, Affine, ChannelL2NormArgs, FusedAddChannelL2NormArgs, FusedAddNormArgs, NormArgs,
    NormKind, QuantOut, ResidualAddArgs, ResidualGate,
};
