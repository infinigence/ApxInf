//! Checkpoint mapping and the device weight tree.
//!
//! `host` reads the SafeTensors checkpoint into host tensors with the layout
//! inference consumes; the device tree is assembled from it by the model.

mod bf16;
mod host;

pub use bf16::HipMolmoAct2Weights;
pub use host::{
    ActionBlock, ActionWeights, Checkpoint, ImagePooling, LayerNorm, Linear, NormScale, Projector,
    TextLayer, VisionBlock,
};
