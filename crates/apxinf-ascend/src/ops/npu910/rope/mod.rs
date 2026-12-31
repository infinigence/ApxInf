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

mod replay_tables;
pub use replay_tables::{rope_coefficients, ReplayRopeTables};
