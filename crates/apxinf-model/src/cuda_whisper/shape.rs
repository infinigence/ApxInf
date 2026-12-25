//! The one place the whisper kernel geometry lives on the Rust side.
//!
//! Each constant here must equal the macro of the same name in
//! `native/include/apxinf_cuda/whisper_shape.h`. Rather than trusting that by
//! inspection, [`compiled`] reads the geometry the linked library was actually
//! built with (`apxinf_whisper_geometry()`) and [`verify`] rejects a mismatch at
//! model load. That is what makes a checkpoint/geometry disagreement a clean
//! error instead of a silent buffer overrun.
//!
//! Kernel-side numbers (`shared` array sizes, block shapes) come from the same
//! header, so there is exactly one definition per dimension per language and a
//! `static_assert` on the C++ side.

use apxinf_core::{Error, Result};

/// Encoder hidden width (`d_model`).
pub const D_MODEL: usize = 1280;
/// Encoder transformer layers.
pub const ENCODER_LAYERS: usize = 32;
/// Decoder transformer layers.
pub const DECODER_LAYERS: usize = 4;
/// Attention heads (encoder and decoder share the profile).
pub const HEADS: usize = 20;
/// Per-head width; `HEADS * HEAD_DIM == D_MODEL`.
pub const HEAD_DIM: usize = 64;
/// Encoder sequence length after the stride-2 conv2 (`max_source_positions`).
pub const ENC_FRAMES: usize = 1500;
/// Decoder `max_target_positions` and the greedy-loop token cap.
pub const MAX_TARGET_POSITIONS: usize = 448;
/// Partial-softmax CTAs per head in the split-KV decode cross-attention.
pub const CROSS_SPLITS: usize = 8;

/// Canonical 30 s window in samples.
pub const SAMPLES: usize = 480_000;
/// STFT window length.
pub const N_FFT: usize = 400;
/// STFT hop.
pub const HOP: usize = 160;
/// Mel bins.
pub const MELS: usize = 128;
/// Mel frames for one canonical window.
pub const FRAMES: usize = 3000;

/// Vocabulary size.
pub const VOCAB: usize = 51866;
/// Start-of-transcript token.
pub const SOT: i32 = 50258;
/// `<|zh|>` control token id (the verified oracle profile; runtime requests
/// resolve their language through the checkpoint's `lang_to_id` table).
pub const LANG_ZH: i32 = 50260;
/// `<|transcribe|>` control token id (requests resolve their task through the
/// checkpoint's `task_to_id` table).
pub const TASK_TRANSCRIBE: i32 = 50360;
/// `<|notimestamps|>`.
pub const NOTIMESTAMPS: i32 = 50364;
/// End-of-sequence token.
pub const EOS: i32 = 50257;

/// Control-block header words (`start_position, limit, count, stop`) that
/// precede the token run in the host-mapped decode control block.
pub const CTRL_WORDS: usize = 4;

/// Geometry the linked native library reports.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Geometry {
    pub d_model: usize,
    pub encoder_layers: usize,
    pub decoder_layers: usize,
    pub heads: usize,
    pub head_dim: usize,
    pub enc_frames: usize,
    pub max_target_positions: usize,
    pub cross_splits: usize,
    pub samples: usize,
    pub n_fft: usize,
    pub hop: usize,
    pub mels: usize,
    pub frames: usize,
    pub vocab: usize,
    pub frontend_version: u32,
}

impl Geometry {
    /// The geometry these constants describe.
    pub fn expected() -> Self {
        Self {
            d_model: D_MODEL,
            encoder_layers: ENCODER_LAYERS,
            decoder_layers: DECODER_LAYERS,
            heads: HEADS,
            head_dim: HEAD_DIM,
            enc_frames: ENC_FRAMES,
            max_target_positions: MAX_TARGET_POSITIONS,
            cross_splits: CROSS_SPLITS,
            samples: SAMPLES,
            n_fft: N_FFT,
            hop: HOP,
            mels: MELS,
            frames: FRAMES,
            vocab: VOCAB,
            frontend_version: 1,
        }
    }
}

/// Geometry reported by the compiled native library.
pub fn compiled() -> Geometry {
    let raw = apxinf_cuda_new::whisper_geometry();
    Geometry {
        d_model: raw.d_model as usize,
        encoder_layers: raw.encoder_layers as usize,
        decoder_layers: raw.decoder_layers as usize,
        heads: raw.heads as usize,
        head_dim: raw.head_dim as usize,
        enc_frames: raw.enc_frames as usize,
        max_target_positions: raw.max_target_positions as usize,
        cross_splits: raw.cross_splits as usize,
        samples: raw.samples as usize,
        n_fft: raw.n_fft as usize,
        hop: raw.hop as usize,
        mels: raw.mels as usize,
        frames: raw.frames as usize,
        vocab: raw.vocab as usize,
        frontend_version: raw.frontend_version,
    }
}

/// Fail if the native library was built for a different geometry than this
/// crate's constants describe. Called once at model load.
pub fn verify() -> Result<()> {
    let compiled = compiled();
    let expected = Geometry::expected();
    if compiled != expected {
        return Err(Error::Other(format!(
            "whisper native geometry mismatch: library reports {compiled:?}, \
             this build expects {expected:?}; rebuild the native kernels and the \
             model crate together"
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn heads_times_head_dim_is_d_model() {
        assert_eq!(HEADS * HEAD_DIM, D_MODEL);
    }

    #[test]
    fn control_block_words_plus_a_full_token_run_fit_the_cap() {
        assert_eq!(CTRL_WORDS + MAX_TARGET_POSITIONS, 452);
    }

    #[test]
    fn constants_match_the_default_whisper_large_v3_turbo_profile() {
        // These are the values in the converted checkpoint's config.json; the
        // loader checks the parsed config against them (`config::validate`).
        assert_eq!(D_MODEL, 1280);
        assert_eq!(ENCODER_LAYERS, 32);
        assert_eq!(DECODER_LAYERS, 4);
        assert_eq!(ENC_FRAMES, 1500);
        assert_eq!(MAX_TARGET_POSITIONS, 448);
        assert_eq!(SAMPLES, 480_000);
        assert_eq!(FRAMES, 3000);
        assert_eq!(VOCAB, 51866);
    }
}
