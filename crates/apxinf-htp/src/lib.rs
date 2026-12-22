//! Model-neutral, synchronous cDSP graph execution. No CPU inference path.

mod plan;
pub use plan::{Graph, Op, WeightKind, WeightSpan, MAX_BATCH, WIDE_BATCH};

#[cfg(all(feature = "native", target_os = "android", target_arch = "aarch64"))]
mod runtime;
#[cfg(all(feature = "native", target_os = "android", target_arch = "aarch64"))]
pub use runtime::{Runtime, Timing};
