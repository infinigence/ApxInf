//! Qwen3-TTS-12Hz-1.7B-Base talker: fixed checkpoint geometry (validated at
//! load by shapes).

/// Text-side vocabulary of `talker.model.text_embedding` (rows
/// `[TEXT_VOCAB, TXT_HIDDEN]`); the talker never decodes back into text ids.
pub const TEXT_VOCAB: usize = 151_936;
/// Codec vocabulary the codec head classifies into.
pub const CODEC_VOCAB: usize = 3_072;
pub const TXT_HIDDEN: usize = 2_048;
pub const TXT_LAYERS: usize = 28;
pub const TXT_HEADS: usize = 16;
pub const TXT_KV_HEADS: usize = 8;
pub const TXT_HEAD_DIM: usize = 128;
pub const TXT_INTER: usize = 6_144;
pub const RMS_EPS: f32 = 1e-6;
pub const ROPE_THETA: f32 = 1e6;
/// KV cache capacity: prefill (text + reference codes) + generated frames.
pub const KV_CAPACITY: usize = 1_024;

/// Code predictor: 5 layers, hidden 1024, GQA 16 q / 8 kv heads, head_dim
/// 128, MLP 1024 -> 3072 -> 1024, per-codebook vocabulary 2048.
pub const PRED_LAYERS: usize = 5;
pub const PRED_HIDDEN: usize = 1_024;
pub const PRED_HEADS: usize = 16;
pub const PRED_KV_HEADS: usize = 8;
pub const PRED_HEAD_DIM: usize = 128;
pub const PRED_INTER: usize = 3_072;
pub const PRED_VOCAB: usize = 2_048;
/// Predicted codes per frame beyond the talker's own (columns 1..15).
pub const PRED_GROUPS: usize = 15;
/// Code predictor KV rows per frame: a 2-row prefix (talker hidden + the
/// frame's first code) plus 14 single-row steps. The cache is rewritten from
/// row 0 on every frame; nothing depends on a host-side clear.
pub const PRED_ROWS: usize = 16;
/// Codec codes per frame: the talker's own plus the 15 predicted ones.
pub const FRAME_CODES: usize = PRED_GROUPS + 1;
