//! Family-agnostic scaffolding of the two MiniMax-H3 packages.
//!
//! `cuda_minimax_h3` (video and audio) and `cuda_minimax_h3_image` run checkpoints of the same
//! Comfy-Org INT8 ConvRot DiT and the same Qwen3-VL 32B text encoder, so everything that does not
//! depend on what one family generates is owned here: the safetensors reader, the ConvRot weight
//! mapping, the streamed text encoder, the text-encoder and token-refiner compositions, the
//! torch-compatible noise, the small device helpers, the DiT geometry and the manifest reader.
//!
//! Each family keeps what it alone decides: its config (canvas, VAE, schedule), its `DitWeights`
//! loader and final layer, its VAE weights and blocks, and its runner. This module must not
//! reference either family; the families import it through their own modules, so their public
//! paths (`crate::cuda_minimax_h3::weights::…`) are unchanged.
#[cfg(feature = "cuda")]
pub(crate) mod backend;
#[cfg(feature = "cuda")]
pub(crate) mod geometry;
#[cfg(feature = "cuda")]
pub(crate) mod model;
#[cfg(feature = "cuda")]
pub(crate) mod noise;
#[cfg(feature = "cuda")]
pub(crate) mod package;
#[cfg(feature = "cuda")]
pub(crate) mod profile;
#[cfg(feature = "cuda")]
pub(crate) mod weights;
