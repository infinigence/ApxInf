//! Request geometry and checkpoint-fixed values of the MiniMax-H3 (video and audio) family.
//!
//! The DiT and text-encoder dimensions this family shares with the image package come from
//! [`crate::cuda_minimax_h3_shared::geometry`] and are re-exported here, so every module of this family keeps taking
//! its dimensions from `config::*`. What only this family has — the audio stream, the two flow shifts, the frame grid,
//! the video and audio VAE decoders and the request bounds — is defined below.
pub(crate) use crate::cuda_minimax_h3_shared::geometry::*;

/// Audio latent: 32 channels, 2 stereo channels, `AUDIO_LATENT_FPS` latent frames per second.
pub(crate) const AUDIO_CHANNELS: usize = 32;
pub(crate) const AUDIO_STEREO: usize = 2;
pub(crate) const AUDIO_LATENT_FPS: usize = 40;
/// Video frame rate; the frame count lies on the `17 k + 5` grid.
pub(crate) const FPS: usize = 24;
pub(crate) const MODALITY_VISUAL: usize = 0;
pub(crate) const MODALITY_AUDIO: usize = 2;

/// Flow shifts of the two target streams (`MiniMaxH3Model` defaults, set by ComfyUI's `ModelSamplingMiniMaxH3`).
pub(crate) const SIGMA_SHIFT_VIDEO: f32 = 12.0;
pub(crate) const SIGMA_SHIFT_AUDIO: f32 = 3.0;
/// Temporal position advance per latent step: five-step cycle of frame counts per token, rescaled.
pub(crate) const FRAME_PER_TOKEN: [f64; 5] = [1.0, 4.0, 4.0, 4.0, 4.0];
pub(crate) const FRAME_RESCALE: f64 = 5.0 / 3.0;

/// Video VAE decoder (`minimax_h3_video_vae_fp16.safetensors`): a ViT over 16x16-pixel, 4-frame patches of the latent grid.
pub(crate) const VV_DIM: usize = 2048;
pub(crate) const VV_HEADS: usize = 32;
pub(crate) const VV_HEAD_DIM: usize = 64;
pub(crate) const VV_FFN: usize = 8192;
pub(crate) const VV_BLOCKS: usize = 36;
pub(crate) const VV_REGISTERS: usize = 4;
/// Register tokens plus one zero token follow the latent tokens of every tile.
pub(crate) const VV_SUFFIX: usize = VV_REGISTERS + 1;
pub(crate) const VV_ROPE_THETA: f32 = 100.0;
/// Rotated channels of a head (`0.75 * VV_HEAD_DIM`): three axes of `VV_ROPE_FREQS` frequencies, split-half pairs `(i, i + 24)`.
pub(crate) const VV_ROPE_DIM: usize = 48;
pub(crate) const VV_ROPE_FREQS: usize = 8;
/// Pixel frames per latent step.
pub(crate) const VV_RATIO_T: usize = 4;
/// Decoder outputs per token: `PIXEL_CHANNELS * VV_RATIO_T * VAE_RATIO^2`.
pub(crate) const VV_OUT_DIM: usize = PIXEL_CHANNELS * VV_RATIO_T * VAE_RATIO * VAE_RATIO;
pub(crate) const VV_TILE_PIXELS: usize = 256;
pub(crate) const VV_TILE_OVERLAP: usize = 64;
pub(crate) const VV_TILE_LATENT: usize = VV_TILE_PIXELS / VAE_RATIO;
/// Temporal chunking: a chunk decodes `VV_CHUNK_LATENT` latent steps (5 new + 2 of overlap) into 28 frames, of which 17 are kept.
pub(crate) const VV_CLIP_FRAMES: usize = 17;
pub(crate) const VV_TOKEN_DROP: usize = 3;
pub(crate) const VV_CHUNK_TOKENS: usize = 5;
pub(crate) const VV_TOKEN_OVERLAP: usize = 2;
pub(crate) const VV_CHUNK_LATENT: usize = VV_CHUNK_TOKENS + VV_TOKEN_OVERLAP;
pub(crate) const VV_FRAME_PRE_PADDING: usize = 3;
pub(crate) const VV_FRAME_OVERLAP: usize = 5;

/// Audio VAE decoder (`minimax_h3_audio_vae_fp32.safetensors`): `dec_in_proj` lifts the 32 latent channels to `AUDIO_MEL_DIM`, a BigVGAN
/// vocoder upsamples seven stages (stride, kernel) to 32 kHz audio, each followed by three anti-aliased residual blocks.
pub(crate) const AUDIO_MEL_DIM: usize = 2048;
pub(crate) const AUDIO_BASE_CHANNELS: usize = 1024;
pub(crate) const AUDIO_UPSAMPLE: [(usize, usize); 7] =
    [(5, 9), (5, 9), (2, 4), (2, 4), (2, 4), (2, 4), (2, 4)];
pub(crate) const AUDIO_RESBLOCK_KERNELS: [usize; 3] = [3, 7, 11];
pub(crate) const AUDIO_RESBLOCK_DILATIONS: [usize; 3] = [1, 3, 5];
/// Taps of the Kaiser-windowed sinc filters of the x2 up/down sampling inside every activation.
pub(crate) const AUDIO_FILTER: usize = 12;
/// Waveform samples per latent frame (the product of the upsample strides); a test checks it against `AUDIO_UPSAMPLE`.
#[cfg(test)]
pub(crate) const AUDIO_SAMPLES_PER_LATENT: usize = 800;
pub(crate) const AUDIO_SAMPLE_RATE: usize = 32_000;

/// Frame rate of the generated clip, and the bounds a request may ask for. The lower bound is the shortest clip the model's frame grid
/// allows; the upper bound is a deployment limit (the model was trained on roughly 124-362 frames; longer clips are untested here), not a
/// property of the checkpoint, and keeps the packed sequence and the decoder's temporal plan inside the sizes that were measured. It is
/// the largest count on the `17 k + 5` grid that a request may be snapped to: a bound off the grid would let 363 to 365 frames snap to 379.
pub(crate) const FRAME_RATE: u32 = FPS as u32;
pub const MIN_FRAMES: usize = 5;
pub const MAX_FRAMES: usize = 362;
/// Canvas sides in pixels: at least one VAE tile (so the tile plan is the full-tile case the decoder implements) and at most this long.
pub const MIN_SIDE: usize = VV_TILE_PIXELS;
pub const MAX_SIDE: usize = 1920;
/// Steps a request may ask for. The sigma grid is the `simple` scheduler over the flow-shifted 1000-point table, so any positive count is
/// defined; 4 is the count the parity traces use.
pub const MAX_STEPS: usize = 50;
