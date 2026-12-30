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

pub mod arithmetic;

#[cfg(feature = "910b-bf16-native")]
mod causal_conv;
#[cfg(feature = "910b-bf16-native")]
pub use causal_conv::try_causal_conv4_silu_bf16;

#[cfg(feature = "910b-bf16-native")]
mod sigmoid_mul;
#[cfg(feature = "910b-bf16-native")]
pub use sigmoid_mul::try_sigmoid_mul_bf16;

#[cfg(feature = "910b-bf16-native")]
mod swiglu;
#[cfg(feature = "910b-bf16-native")]
pub use swiglu::swiglu_bf16;
