//! Prepared host tables and the DiT composition. Tensor representations and operators live in `blocks`.
pub(super) mod blocks;
pub(super) mod host;
pub(super) mod layout;
/// The torch-compatible noise of both MiniMax-H3 families.
pub(super) use crate::cuda_minimax_h3_shared::noise;
pub(super) mod vae_host;
