pub(crate) mod core;
mod fixed;
mod l2_warm;

pub use core::reserve_prefix;
pub use l2_warm::{l2_prefetch_prefix, l2_warm, l2_warm_join};
pub use fixed::*;
