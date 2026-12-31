//! WALL-OSS-1.0-Nano BF16 on Ascend.

mod backend;
mod config;
#[cfg(feature = "ascend-910b-bf16-cann")]
mod load;
mod model;
mod model_runner;
mod weights;

pub use config::{
    ActionConfig, CheckpointGeometry, LayerKind, RopeConfig, TextConfig, VisionConfig, VisionTokens,
};
pub use model::flow::FlowStep;
pub use model_runner::ActionVisibility;
pub use model_runner::VisionPatchProjection;
pub use weights::CheckpointWeights;

#[cfg(feature = "ascend-910b-bf16-cann")]
pub use model_runner::{NanoBf16Request, NanoBf16Runner, PreparedNanoBf16, VisionPatchPosition};
