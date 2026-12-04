//! Device weights of this family: the video and audio VAE weights here, the DiT tree in `bf16`, and the checkpoint
//! scaffolding both MiniMax-H3 families share under `cuda_minimax_h3_shared::weights`.
mod audio_vae;
mod bf16;
mod vae;

pub(super) use crate::cuda_minimax_h3_shared::weights::*;
pub(super) use audio_vae::*;
pub(super) use bf16::*;
pub(super) use vae::*;
