//! Checkpoint access both families use: the safetensors reader, the ConvRot weight mapping and the streamed text encoder.
//! The DiT weight trees themselves differ per family and live in each family's `weights/bf16.rs`.
pub(crate) mod bf16;
pub(crate) mod host;
pub(crate) mod text;

pub(crate) use bf16::*;
pub(crate) use text::*;
