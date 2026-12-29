//! Native BF16 PI0.5 for Iluvatar CoreX, mirroring the backend-native PI0.5
//! port layout. Checkpoint mapping, model math and prepared execution are local
//! to this family. The public API is the existing AutoModel and VlaRuntime path.

pub mod checkpoint;
pub mod config;
mod load;
mod model;
pub mod runner;
mod weights;

pub use config::Config;
pub(crate) use load::load;
pub use load::load_runner;
pub use model::{IluvatarPi05Model, PrefixKvCache};
pub use runner::{IluvatarPi05Prepared, IluvatarPi05Runner};
