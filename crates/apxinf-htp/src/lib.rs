//! Model-neutral, synchronous cDSP graph execution. No CPU inference path.

#[cfg_attr(
    not(all(feature = "native", target_os = "android", target_arch = "aarch64")),
    allow(dead_code)
)]
mod plan;
pub use plan::{Graph, Op, WeightKind, WeightSpan, MAX_BATCH, WIDE_BATCH};

#[cfg(all(feature = "native", target_os = "android", target_arch = "aarch64"))]
mod runtime;
#[cfg(all(feature = "native", target_os = "android", target_arch = "aarch64"))]
pub use runtime::{Runtime, Timing};
