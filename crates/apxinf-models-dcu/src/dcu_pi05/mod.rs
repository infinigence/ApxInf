//! Native BF16 PI0.5 on Hygon BW, adapted from the HIP implementation.
//! Checkpoint mapping, device weights, blocks and prepared plans belong to
//! this family. AutoModel converts frontend configuration at the boundary.

pub mod config;
mod load;
mod model;
mod model_runner;
mod weights {
    pub(super) mod bf16;
    pub mod host;
}

pub use config::Config;
pub use load::{dcu_pi05_config, load, load_direct};
pub use load::load_runner;
pub use model::{DcuPi05Model, PrefixKvCache};
pub use model_runner::{DcuPi05Prepared, DcuPi05Runner};
pub use weights::host::Checkpoint;
