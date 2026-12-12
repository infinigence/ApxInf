//! Fixed geometry of the speech tokenizer's code2wav decoder, read from
//! `speech_tokenizer/config.json` of the 12Hz 1.7B base checkpoint.

pub const LATENT_DIM: usize = 1024;
pub const CODEBOOK_DIM: usize = 512;
pub const CB_DIM: usize = 256;
pub const CB_SIZE: usize = 2048;
pub const CB_EPSILON: f32 = 1e-5;

pub const N_Q: usize = 16;
pub const N_Q_SEMANTIC: usize = 1;
pub const N_Q_REST: usize = N_Q - N_Q_SEMANTIC;

pub const HIDDEN: usize = 512;
pub const INTER: usize = 1024;
pub const HEADS: usize = 16;
pub const HEAD_DIM: usize = 64;
pub const LAYERS: usize = 8;
pub const RMS_EPS: f32 = 1e-5;
pub const ROPE_THETA: f32 = 10_000.0;
pub const WINDOW: usize = 72;
pub const ATTENTION_SCALE: f32 = 0.125;

pub const DECODER_DIM: usize = 1536;
pub const UPSAMPLE_RATES: [usize; 4] = [8, 5, 4, 3];
pub const UPSAMPLING_RATIOS: [usize; 2] = [2, 2];
pub const RESIDUAL_DILATIONS: [usize; 3] = [1, 3, 9];
pub const CONV_KERNEL: usize = 7;
pub const LAYER_NORM_EPS: f32 = 1e-6;
pub const SNAKE_NO_DIV_BY_ZERO: f32 = 1e-9;

pub const CHUNK_SIZE: usize = 300;
pub const LEFT_CONTEXT: usize = 25;
pub const TOTAL_UPSAMPLE: usize = 1920;

pub const CLAMP_LOW: f32 = -1.0;
pub const CLAMP_HIGH: f32 = 1.0;

pub const fn decoder_in_dim(block: usize) -> usize {
    DECODER_DIM >> block
}

pub const fn decoder_out_dim(block: usize) -> usize {
    DECODER_DIM >> (block + 1)
}
