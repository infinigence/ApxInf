//! Model-facing Ascend operator and execution interfaces.

pub mod ops {
    pub use crate::ops::*;
}
pub use crate::runtime::execution::*;

pub use crate::runtime::{
    print_diagnostics, print_h2d_diagnostics, reset_diagnostics, reset_h2d_diagnostics,
};

pub use ops::{
    AttentionArgs, AttentionMask, AttentionPolicy,
    GemmArgs, GemmGegluArgs, GemmPolicy, GemmQuantization, WeightVersion,
    GatherArgs, GatherPatchGeometry, GatherSemantic,
    LayerNormArgs, RmsNormArgs, AdaptiveRmsNormArgs,
    BiasResidualArgs, BiasResidualRmsNormArgs, BiasResidualLayerNormArgs,
    AdaGateResidualArgs, AdaGateResidualRmsNormArgs, BiasThenResidualArgs,
    PointwiseArgs, PointwiseActivation, PointwiseSemantic,
    RopeArgs, RopeSemantic,
};
