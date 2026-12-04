//! Geometry of the released MiniMax-H3 DiT and its Qwen3-VL text encoder, shared by both packages.
//!
//! The video-and-audio and image releases are the same architecture over different generated
//! modalities, so their DiT and text-encoder dimensions are one set of constants: every module of
//! either family takes these from here, and each family's weight loader rejects a checkpoint that
//! disagrees, so a different model never runs under these shapes by accident. Values that one
//! package alone has (its VAE, its schedule, its canvas bounds) stay in that family's `config.rs`.

pub(crate) const HIDDEN: usize = 5376;
pub(crate) const BLOCKS: usize = 50;
pub(crate) const HEADS: usize = 56;
pub(crate) const HEAD_DIM: usize = 128;
pub(crate) const INNER: usize = HEADS * HEAD_DIM;
pub(crate) const FFN: usize = 14336;
pub(crate) const TEXT_DIM: usize = 5120;
pub(crate) const REFINER_BLOCKS: usize = 2;
pub(crate) const LATENT_CHANNELS: usize = 24;
pub(crate) const PATCH: usize = 2;
pub(crate) const PATCH_DIM: usize = LATENT_CHANNELS * PATCH * PATCH;
/// Pixels per latent pixel along each side.
pub(crate) const VAE_RATIO: usize = 16;
/// Canvas sides are multiples of this (latent patch of 2 times the VAE ratio).
pub(crate) const CANVAS_MULTIPLE: usize = PATCH * VAE_RATIO;
/// Rotated channels of every head are `2 * 3 * ROPE_FREQS = 96`: three axes of `ROPE_FREQS` frequencies, duplicated.
/// The frequencies themselves (theta 10000) come from the checkpoint's `rope.inv_freq` buffer.
pub(crate) const ROPE_FREQS: usize = 16;
pub(crate) const NORM_EPS: f32 = 1e-5;
/// Rows of the AdaLN curve table and its rank.
pub(crate) const ADALN_GRID: usize = 1025;
pub(crate) const ADALN_RANK: usize = 8;
/// Modalities that address AdaLN rows: index 0 is the generated modality (visual in the
/// video-and-audio package, image in the image one), text is 1; audio (video-and-audio only) is 2.
pub(crate) const MODALITIES: usize = 3;
pub(crate) const MODALITY_TEXT: usize = 1;
/// ConvRot group size shared by activation rotation and the weight files.
pub(crate) const CONVROT_GROUP: usize = 256;

/// RGB channels of the decoded output.
pub(crate) const PIXEL_CHANNELS: usize = 3;
/// ImageNet statistics the decoder output is denormalised with.
pub(crate) const PIXEL_MEAN: [f32; PIXEL_CHANNELS] = [0.485, 0.456, 0.406];
pub(crate) const PIXEL_STD: [f32; PIXEL_CHANNELS] = [0.229, 0.224, 0.225];

/// Longest prompt, in tokens, a request may carry. A deployment bound (it limits the packed sequence and the text stream's
/// scratch), not a property of the checkpoint: longer prompts are rejected rather than truncated.
pub(crate) const MAX_TEXT_TOKENS: usize = 512;

/// Text encoder (Qwen3-VL 32B language stack, first 50 of 64 layers) geometry.
pub(crate) const TE_DIM: usize = 5120;
pub(crate) const TE_LAYERS: usize = 50;
pub(crate) const TE_HEADS: usize = 64;
pub(crate) const TE_KV_HEADS: usize = 8;
pub(crate) const TE_HEAD_DIM: usize = 128;
pub(crate) const TE_Q: usize = TE_HEADS * TE_HEAD_DIM;
pub(crate) const TE_KV: usize = TE_KV_HEADS * TE_HEAD_DIM;
pub(crate) const TE_FFN: usize = 25600;
pub(crate) const TE_VOCAB: usize = 151_936;
pub(crate) const TE_EPS: f32 = 1e-6;
pub(crate) const TE_ROPE_THETA: f32 = 5_000_000.0;
/// Prompt rows are padded up to a multiple of this so the INT8 GEMMs see few distinct shapes; the model is causal,
/// so padding rows at the end never influence the real rows.
pub(crate) const TE_ROW_BUCKET: usize = 64;
