//! AsrTrait contract and request validation for the qwen3-asr family, plus
//! the decode-side execution strategies (graph replay and the eager loop).

pub(crate) mod decode;

use apxinf_core::{Error, Result};

use crate::asr_trait::{AsrContract, AsrRequest, AsrSpec, AsrTrait, AsrTranscription, PreparedAsr};

use crate::cuda_qwen3_asr::config::*;
use crate::cuda_qwen3_asr::model::{SUPPORTED_LANGUAGES, Qwen3AsrModel};

pub(crate) fn validate_request<'a>(request: &'a AsrRequest<'_>) -> Result<&'a str> {
    if !request.prompt_token_ids.is_empty() {
        return Err(Error::Other(
            "qwen3-asr builds its prompt internally; pass an empty prompt_token_ids".into(),
        ));
    }
    let language = request.language.ok_or_else(|| {
        Error::Other("qwen3-asr needs an explicit language (no auto-detection)".into())
    })?;
    if !SUPPORTED_LANGUAGES.contains(&language) {
        return Err(Error::Other(format!(
            "qwen3-asr supports the languages {SUPPORTED_LANGUAGES:?}, got {language:?}"
        )));
    }
    if let Some(task) = request.task {
        if task != "transcribe" {
            return Err(Error::Other(format!(
                "qwen3-asr supports task \"transcribe\", got {task:?}"
            )));
        }
    }
    if request.max_new_tokens == 0 {
        return Err(Error::Other(
            "qwen3-asr max_new_tokens must be at least 1".into(),
        ));
    }
    Ok(language)
}

impl AsrTrait for Qwen3AsrModel {
    fn contract(&self) -> AsrContract {
        AsrContract {
            model_type: "qwen3_asr".to_string(),
            vocab_size: VOCAB,
            default_max_new_tokens: MAX_NEW_TOKENS,
            sample_rate: SAMPLE_RATE,
            num_mel_bins: MEL_BINS,
            max_audio_samples: SAMPLES,
            max_decoder_positions: KV_CAPACITY,
            multilingual: true,
            languages: SUPPORTED_LANGUAGES.iter().map(|s| s.to_string()).collect(),
        }
    }

    fn transcribe(&self, request: &AsrRequest<'_>) -> Result<AsrTranscription> {
        let language = validate_request(request)?;
        self.transcribe_internal(request.waveform, language, request.max_new_tokens)
    }

    fn prepare(&self, spec: &AsrSpec) -> Result<Box<dyn PreparedAsr>> {
        self.prepare_internal(spec)
    }
}
