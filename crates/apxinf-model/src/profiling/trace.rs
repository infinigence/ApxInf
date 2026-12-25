//! Profiler trace ranges delegating to the active backend model crate.

#[cfg(feature = "cuda")]
pub use apxinf_models_cuda::trace::{range, Range};

#[cfg(all(feature = "mlx-signpost", not(feature = "cuda")))]
pub use apxinf_models_mlx::trace::{range, Range};

#[cfg(not(any(feature = "cuda", feature = "mlx-signpost")))]
pub struct Range;

#[cfg(not(any(feature = "cuda", feature = "mlx-signpost")))]
#[inline]
pub fn range(_name: &str) -> Range {
    Range
}
