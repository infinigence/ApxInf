//! Operator composition of the DiT and token refiner. Everything that names a device tensor or an operator lives here.
mod audio_vae;
mod int8;
mod vae;

// Shared compositions: the streamed text-encoder layers and the token refiner run unchanged in both families, so they
// live in `cuda_minimax_h3_shared::model::blocks` and are reached through the paths the family's modules already use.
pub(super) use crate::cuda_minimax_h3_shared::model::blocks::{refiner, util};

pub(in crate::cuda_minimax_h3) use crate::cuda_minimax_h3_shared::model::blocks::{
    alloc_like, refine_text, rows, Refiner, TextBlocks,
};
pub(in crate::cuda_minimax_h3) use audio_vae::AudioVaeBlocks;
pub(in crate::cuda_minimax_h3) use int8::{Int8Blocks, StepTimes};
pub(in crate::cuda_minimax_h3) use vae::VideoVaeBlocks;
