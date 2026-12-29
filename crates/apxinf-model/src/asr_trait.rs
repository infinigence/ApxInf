//! Common model interface for automatic speech recognition.
//!
//! The contract is deliberately narrower than a general ASR framework: it
//! carries the canonical model inputs a family needs and returns generated
//! token ids plus stop metadata. Text decoding (tokenizer inverse) belongs to
//! the policy layer; the native runtime owns every neural computation from
//! waveform upload to token ids.

use apxinf_core::Result;

/// Fixed capabilities of a loaded ASR runtime.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AsrContract {
    /// Canonical model family identifier (for example `"whisper"` or `"qwen3_asr"`).
    pub model_type: String,
    /// Decoder vocabulary size of the loaded checkpoint.
    pub vocab_size: usize,
    /// Default upper bound on generated tokens when a caller omits `max_new_tokens`.
    pub default_max_new_tokens: usize,
    /// Sample rate the runtime's canonical waveform input uses.
    pub sample_rate: u32,
    /// Mel bins the acoustic frontend produces (checkpoint-driven).
    pub num_mel_bins: usize,
    /// Maximum waveform samples accepted by one request.
    pub max_audio_samples: usize,
    /// Maximum decoder positions the model can address.
    pub max_decoder_positions: usize,
    /// Whether the checkpoint family is multilingual (accepts a language
    /// selector). A multilingual family may still expose only a subset of
    /// accepted request languages; see [`Self::languages`].
    pub multilingual: bool,
    /// Language codes accepted by [`AsrRequest::language`], when known and
    /// sorted deterministically. CUDA Qwen3-ASR v1 accepts `["Chinese"]`;
    /// Whisper advertises the bare codes from its checkpoint's `lang_to_id`
    /// table. Families without auto-detection reject a `None` language.
    pub languages: Vec<String>,
}

/// One transcription request in the family's canonical input representation.
///
/// The waveform must already be the runtime's canonical representation
/// (16 kHz mono F32 in `[-1, 1]` for the Whisper family); resampling and
/// channel downmix belong to the policy layer. The waveform must be
/// non-empty and finite (NaN/Inf samples are rejected). Shorter inputs than
/// the contract's window are zero-padded by the runtime; longer inputs are
/// rejected explicitly rather than silently truncated. A prepared plan
/// instead requires the exact length declared in its
/// [`AsrSpec::audio_samples`].
#[derive(Clone, Copy, Debug)]
pub struct AsrRequest<'a> {
    /// Canonical mono waveform.
    ///
    /// When a prepared plan is active, the length must match
    /// `AsrSpec::audio_samples` exactly; changing the length requires
    /// re-preparing or clearing the prepared plan. Direct (`transcribe`)
    /// execution accepts variable lengths within the runtime contract.
    pub waveform: &'a [f32],
    /// Explicit language understood by the family (for example `"Chinese"` for
    /// CUDA Qwen3-ASR, or a bare checkpoint code such as `"zh"` for Whisper;
    /// see [`AsrContract::languages`]). `None` performs language
    /// auto-detection when the family supports it; families without detection
    /// reject it.
    pub language: Option<&'a str>,
    /// Task name; `None` defaults to `"transcribe"`. Both `whisper-large-v3-turbo`
    /// and `qwen3-asr` support `"transcribe"` only (`"translate"` is rejected).
    pub task: Option<&'a str>,
    /// Complete decoder prefix token ids, including the decoder start token,
    /// language and task tokens as applicable. The policy layer constructs it.
    ///
    /// The Python `AsrRunner.transcribe` binding does not expose this
    /// parameter and always passes `&[]`. Families that build their prompt
    /// internally (Qwen3-ASR and Whisper) reject non-empty prompt ids.
    pub prompt_token_ids: &'a [u32],
    /// Upper bound on generated tokens (the prefix is not counted). Must be
    /// at least 1.
    ///
    /// Generation may stop earlier when the model emits EOS or reaches its
    /// decoder position limit; [`AsrStopReason::MaxTokens`] reports the
    /// request bound, [`AsrStopReason::PositionCap`] the decoder position
    /// limit (which can be the binding constraint when `max_new_tokens` asks
    /// for more positions than the model has). A prepared plan also rejects
    /// values larger than `AsrSpec::max_new_tokens`.
    pub max_new_tokens: usize,
}

/// Why generation stopped.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AsrStopReason {
    /// The model produced its end-of-sequence token.
    Eos,
    /// `max_new_tokens` generated tokens were produced.
    MaxTokens,
    /// The model's decoder position limit was reached.
    PositionCap,
}

/// Transcription result: generated token ids plus stop metadata.
///
/// `token_ids` excludes the request's prompt prefix and includes the
/// end-of-sequence token when [`AsrStopReason::Eos`] stopped generation.
/// Text decoding from these ids belongs to the policy layer.
#[derive(Clone, Debug)]
pub struct AsrTranscription {
    pub token_ids: Vec<u32>,
    pub stopped_reason: AsrStopReason,
    /// Number of valid generated tokens (== `token_ids.len()`).
    pub valid_tokens: usize,
}

/// Fixed request profile for explicit preparation.
///
/// Every field which changes allocation, kernel dispatch, or graph topology is
/// part of the profile. The prepared plan matches the profile's input shape
/// exactly: each replay's waveform length must equal `audio_samples` and the
/// request's `max_new_tokens` must not exceed the prepared bound (generation
/// may still stop earlier on EOS or the decoder position limit). Runtime
/// values (waveform samples) may change between replays; changing the audio
/// length requires preparing a new plan or clearing the active prepared plan.
///
/// Family constraints:
/// - CUDA Qwen3-ASR accepts `audio_samples` in `1..=480000`, derives
///   `prompt_tokens` from `audio_samples` (must match the expected prompt
///   length) and does not cap `max_new_tokens` beyond the KV room.
/// - Whisper accepts `audio_samples` in `1..=480000` (the runtime zero-pads
///   each replay to its 480000-sample canonical window), requires
///   `prompt_tokens == 4` (the internal `[SOT, lang, task, notimestamps]`
///   prefix) and `max_new_tokens` in `1..=444` (448 decoder positions minus
///   the 4-token prefix).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct AsrSpec {
    /// Exact waveform sample count admitted by the prepared plan. A different
    /// replay length is rejected.
    pub audio_samples: usize,
    /// Exact prompt prefix length admitted by the prepared plan. For families
    /// that build the prompt internally (Qwen3-ASR and Whisper) this must
    /// equal the prompt length the family builds; Python callers do not supply
    /// prompt token ids.
    pub prompt_tokens: usize,
    /// Upper bound on generated tokens per replay. EOS or the decoder position
    /// limit may stop generation earlier.
    pub max_new_tokens: usize,
}

/// A prepared, fixed-shape transcription plan.
pub trait PreparedAsr {
    fn spec(&self) -> &AsrSpec;

    /// Execute a request against the prepared profile.
    ///
    /// Requests that do not match the prepared shape (for example a different
    /// waveform sample count or `max_new_tokens` above the prepared bound)
    /// must fail explicitly. Generation may stop before `max_new_tokens` when
    /// EOS is produced.
    fn run(&self, request: &AsrRequest<'_>) -> Result<AsrTranscription>;
}

/// Common interface for ASR implementations, owned by `LoadedModel::Asr`.
///
/// Like `LlmTrait` and `TtsTrait`, this contract exposes model capabilities
/// and inference. The implementation owns request state and prepared
/// resources; tokenizer loading and text decoding remain in the policy layer.
pub trait AsrTrait {
    fn contract(&self) -> AsrContract;

    /// Direct (non-prepared) transcription. Implementations keep all model
    /// computation on the declared device after the waveform upload. Variable
    /// non-empty input lengths are accepted within the runtime contract;
    /// CUDA Qwen3-ASR's ad-hoc stage `ExecutionSession` retains only the
    /// single most recent `(padded_samples, valid_frames)` profile, replacing
    /// it when the input length changes, and uses the captured `DecodeGraph`
    /// by default (`APXINF_QWEN3ASR_GRAPH=0` selects the eager per-op
    /// fallback). Whisper zero-pads shorter waveforms to its canonical 30 s
    /// window, captures its decode graph by default (`APXINF_WHISPER_GRAPH=0`
    /// selects the eager loop; `APXINF_WHISPER_WS=0` disables per-stage
    /// workspaces and implies graph-off; `APXINF_WHISPER_SESSION=0` selects
    /// the session-less path).
    fn transcribe(&self, request: &AsrRequest<'_>) -> Result<AsrTranscription>;

    /// Prepare a fixed profile. Implementations that have not adopted explicit
    /// preparation fail clearly instead of pretending readiness. A prepared
    /// plan is tied to its exact `AsrSpec`; changing audio length requires
    /// preparing a new plan or clearing the active plan. Preparation has its
    /// own one-time capture cost (CUDA Graph capture and operator
    /// preparation); per-replay cost excludes it. CUDA Qwen3-ASR captures its
    /// stage (frontend + audio tower + prefill) and decode graphs; Whisper
    /// captures a stage graph (frontend + encoder + cross-attention bind) and
    /// the decode graph, while the per-request language/task prefix prelude
    /// stays eager because it needs a host-visible first token.
    fn prepare(&self, _spec: &AsrSpec) -> Result<Box<dyn PreparedAsr>> {
        Err(apxinf_core::Error::Other(
            "explicit ASR preparation is not supported by this runtime".into(),
        ))
    }
}
