//! Whisper checkpoint configuration and its load-time validation.
//!
//! The kernels are compiled for exactly one geometry (`shape.rs` mirrors the
//! macros in `native/include/apxinf_cuda/whisper_shape.h`). `config.json` is
//! therefore *checked* against that geometry rather than trusted: a checkpoint
//! whose dimensions disagree is rejected with a message naming the field, the
//! value it declares and the value the kernels were built for. Silently
//! ignoring a parsed dimension is what turns a misload into a buffer overrun.
//!
//! The generation masks come from the checkpoint too (`suppress_tokens`,
//! `begin_suppress_tokens`), so the vocabulary and control tokens the decode
//! loop uses are exactly the ones the model shipped with.

use std::path::Path;

use apxinf_core::{Error, Result};
use serde::Deserialize;

use super::shape;

#[derive(Debug, Clone, Deserialize)]
pub struct WhisperConfig {
    pub model_type: String,
    pub architecture: String,
    pub source_revision: String,
    pub dtype: String,
    pub d_model: usize,
    pub encoder_layers: usize,
    pub decoder_layers: usize,
    pub encoder_attention_heads: usize,
    pub decoder_attention_heads: usize,
    pub encoder_ffn_dim: usize,
    pub decoder_ffn_dim: usize,
    pub vocab_size: usize,
    pub max_source_positions: usize,
    pub max_target_positions: usize,
    pub num_mel_bins: usize,
    pub scale_embedding: bool,
    pub activation_function: String,
    pub sampling_rate: u32,
    pub n_fft: usize,
    pub hop_length: usize,
    pub n_samples: usize,
    pub nb_max_frames: usize,
    pub decoder_start_token_id: u32,
    pub eos_token_id: u32,
    pub no_timestamps_token_id: u32,
    pub suppress_tokens: Vec<i32>,
    pub begin_suppress_tokens: Vec<i32>,
    pub task_to_id: std::collections::HashMap<String, u32>,
    pub lang_to_id: std::collections::HashMap<String, u32>,
    pub max_length: usize,
}

impl WhisperConfig {
    pub fn from_dir(directory: &Path) -> Result<Self> {
        let path = directory.join("config.json");
        let raw = std::fs::read_to_string(&path)
            .map_err(|error| Error::Other(format!("read {}: {error}", path.display())))?;
        let config: Self = serde_json::from_str(&raw)
            .map_err(|error| Error::Other(format!("parse {}: {error}", path.display())))?;
        config.validate(directory)?;
        Ok(config)
    }

    /// Reject a checkpoint this build cannot serve.
    ///
    /// Every dimension the kernels hard-code is compared against the parsed
    /// value, and every generation constant the loop uses is checked for
    /// internal consistency. No field is parsed and then ignored: either it is
    /// validated here or it is genuinely unused and documented as such.
    pub fn validate(&self, directory: &Path) -> Result<()> {
        let fail = |message: String| Err(Error::Other(format!("{}: {message}", directory.display())));

        if self.model_type != "whisper" {
            return fail(format!("not a whisper checkpoint (model_type={})", self.model_type));
        }
        if self.architecture != "whisper-large-v3-turbo" {
            return fail(format!(
                "unsupported whisper architecture {}; this build supports whisper-large-v3-turbo",
                self.architecture
            ));
        }
        if self.dtype != "float16" {
            return fail(format!(
                "unsupported converted dtype {}; this build expects the float16 checkpoint",
                self.dtype
            ));
        }
        if self.source_revision.trim().is_empty() {
            return fail("source_revision is empty; the checkpoint metadata must name its source revision".into());
        }

        // Geometry the kernels were compiled for.
        for (field, declared, expected) in [
            ("d_model", self.d_model, shape::D_MODEL),
            ("encoder_layers", self.encoder_layers, shape::ENCODER_LAYERS),
            ("decoder_layers", self.decoder_layers, shape::DECODER_LAYERS),
            (
                "encoder_attention_heads",
                self.encoder_attention_heads,
                shape::HEADS,
            ),
            (
                "decoder_attention_heads",
                self.decoder_attention_heads,
                shape::HEADS,
            ),
            ("vocab_size", self.vocab_size, shape::VOCAB),
            (
                "max_source_positions",
                self.max_source_positions,
                shape::ENC_FRAMES,
            ),
            (
                "max_target_positions",
                self.max_target_positions,
                shape::MAX_TARGET_POSITIONS,
            ),
            ("num_mel_bins", self.num_mel_bins, shape::MELS),
            ("n_fft", self.n_fft, shape::N_FFT),
            ("hop_length", self.hop_length, shape::HOP),
            ("n_samples", self.n_samples, shape::SAMPLES),
            ("nb_max_frames", self.nb_max_frames, shape::FRAMES),
            ("max_length", self.max_length, shape::MAX_TARGET_POSITIONS),
        ] {
            if declared != expected {
                return fail(format!(
                    "{field}={declared} but this build's kernels are compiled for {field}={expected}; \
                     reconvert the checkpoint or rebuild for that profile"
                ));
            }
        }

        // Properties the kernels assume but that are not dimensions.
        if self.scale_embedding {
            return fail(
                "scale_embedding=true is not implemented; this profile requires scale_embedding=false"
                    .into(),
            );
        }
        if self.activation_function != "gelu" {
            return fail(format!(
                "unsupported activation_function {}; this build implements gelu",
                self.activation_function
            ));
        }
        if self.sampling_rate != 16_000 {
            return fail(format!(
                "sampling_rate={} but the frontend is compiled for 16000",
                self.sampling_rate
            ));
        }
        if self.encoder_ffn_dim != 5120 || self.decoder_ffn_dim != 5120 {
            return fail(format!(
                "ffn dims {}/{} do not match the shipped 5120/5120 weights this build targets",
                self.encoder_ffn_dim, self.decoder_ffn_dim
            ));
        }

        // Control tokens: the decode loop builds the prefix and detects EOS from
        // these, so they must agree with each other and be inside the vocabulary.
        for (field, token) in [
            ("decoder_start_token_id", self.decoder_start_token_id),
            ("eos_token_id", self.eos_token_id),
            ("no_timestamps_token_id", self.no_timestamps_token_id),
        ] {
            if token as usize >= self.vocab_size {
                return fail(format!("{field}={token} is outside vocab_size={}", self.vocab_size));
            }
        }
        if self.decoder_start_token_id != shape::SOT as u32 {
            return fail(format!(
                "decoder_start_token_id={} but this profile's prefix uses {}",
                self.decoder_start_token_id,
                shape::SOT
            ));
        }
        if self.eos_token_id != shape::EOS as u32 {
            return fail(format!(
                "eos_token_id={} but the decode loop latches on {}",
                self.eos_token_id,
                shape::EOS
            ));
        }
        if self.no_timestamps_token_id != shape::NOTIMESTAMPS as u32 {
            return fail(format!(
                "no_timestamps_token_id={} but this profile's prefix uses {}",
                self.no_timestamps_token_id,
                shape::NOTIMESTAMPS
            ));
        }

        // Generation masks: the loop applies these verbatim, so an entry outside
        // the vocabulary would silently never fire.
        for (field, tokens) in [
            ("suppress_tokens", &self.suppress_tokens),
            ("begin_suppress_tokens", &self.begin_suppress_tokens),
        ] {
            if tokens.is_empty() {
                return fail(format!(
                    "{field} is empty; the checkpoint's generation profile needs it"
                ));
            }
            for token in tokens.iter() {
                if *token < 0 || *token as usize >= self.vocab_size {
                    return fail(format!(
                        "{field} contains {token}, outside vocab_size={}",
                        self.vocab_size
                    ));
                }
            }
        }

        // The language and task tables are the policy layer's routing surface.
        // Every entry must name a real control token inside the vocabulary;
        // the family resolves any advertised language/task through these maps.
        if self.lang_to_id.is_empty() {
            return fail("lang_to_id is empty".into());
        }
        for (key, id) in &self.lang_to_id {
            let code = key
                .strip_prefix("<|")
                .and_then(|rest| rest.strip_suffix("|>"))
                .unwrap_or("");
            if code.is_empty() || code.contains('<') || code.contains('>') || code.contains('|') {
                return fail(format!(
                    "lang_to_id key {key:?} must be wrapped as <|code|> with a non-empty code"
                ));
            }
            if *id as usize >= self.vocab_size {
                return fail(format!(
                    "lang_to_id[{key:?}]={id} is outside vocab_size={}",
                    self.vocab_size
                ));
            }
        }
        for required in ["<|zh|>", "<|en|>"] {
            if !self.lang_to_id.contains_key(required) {
                return fail(format!("lang_to_id has no {required} entry"));
            }
        }
        if self.task_to_id.is_empty() {
            return fail("task_to_id is empty".into());
        }
        for (task, id) in &self.task_to_id {
            if task.trim().is_empty() {
                return fail("task_to_id contains an empty task name".into());
            }
            if *id as usize >= self.vocab_size {
                return fail(format!(
                    "task_to_id[{task:?}]={id} is outside vocab_size={}",
                    self.vocab_size
                ));
            }
        }
        for required in ["transcribe", "translate"] {
            if !self.task_to_id.contains_key(required) {
                return fail(format!("task_to_id has no {required} entry"));
            }
        }

        Ok(())
    }

    /// Token id for `language` in the checkpoint's own table.
    pub fn language_token(&self, language: &str) -> Result<i32> {
        let key = format!("<|{language}|>");
        match self.lang_to_id.get(&key) {
            Some(id) => Ok(*id as i32),
            None => {
                let mut supported: Vec<&str> = self
                    .lang_to_id
                    .keys()
                    .map(|key| key.trim_start_matches("<|").trim_end_matches("|>"))
                    .collect();
                supported.sort_unstable();
                Err(Error::Other(format!(
                    "unknown whisper language {language}; supported codes: {}",
                    supported.join(", ")
                )))
            }
        }
    }

    /// Token id for `task`. Whisper large-v3-turbo supports `"transcribe"` only;
    /// `"translate"` is rejected because the turbo checkpoint does not translate.
    pub fn task_token(&self, task: &str) -> Result<i32> {
        if task == "translate" {
            return Err(Error::Other(
                "whisper-large-v3-turbo does not support task \"translate\"; only \"transcribe\" is supported"
                    .into(),
            ));
        }
        if task != "transcribe" {
            return Err(Error::Other(format!(
                "unknown whisper task {task}; only \"transcribe\" is supported by whisper-large-v3-turbo"
            )));
        }
        match self.task_to_id.get("transcribe") {
            Some(id) => Ok(*id as i32),
            None => Err(Error::Other(
                "whisper checkpoint task_to_id has no \"transcribe\" entry".into(),
            )),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn valid() -> WhisperConfig {
        let mut lang_to_id = std::collections::HashMap::new();
        lang_to_id.insert("<|zh|>".to_string(), 50260u32);
        lang_to_id.insert("<|en|>".to_string(), 50259u32);
        let mut task_to_id = std::collections::HashMap::new();
        task_to_id.insert("transcribe".to_string(), 50360u32);
        task_to_id.insert("translate".to_string(), 50359u32);
        WhisperConfig {
            model_type: "whisper".into(),
            architecture: "whisper-large-v3-turbo".into(),
            source_revision: "rev".into(),
            dtype: "float16".into(),
            d_model: shape::D_MODEL,
            encoder_layers: shape::ENCODER_LAYERS,
            decoder_layers: shape::DECODER_LAYERS,
            encoder_attention_heads: shape::HEADS,
            decoder_attention_heads: shape::HEADS,
            encoder_ffn_dim: 5120,
            decoder_ffn_dim: 5120,
            vocab_size: shape::VOCAB,
            max_source_positions: shape::ENC_FRAMES,
            max_target_positions: shape::MAX_TARGET_POSITIONS,
            num_mel_bins: shape::MELS,
            scale_embedding: false,
            activation_function: "gelu".into(),
            sampling_rate: 16_000,
            n_fft: shape::N_FFT,
            hop_length: shape::HOP,
            n_samples: shape::SAMPLES,
            nb_max_frames: shape::FRAMES,
            decoder_start_token_id: shape::SOT as u32,
            eos_token_id: shape::EOS as u32,
            no_timestamps_token_id: shape::NOTIMESTAMPS as u32,
            suppress_tokens: vec![1, 2, 50258],
            begin_suppress_tokens: vec![220, 50257],
            task_to_id,
            lang_to_id,
            max_length: shape::MAX_TARGET_POSITIONS,
        }
    }

    fn error_of(config: WhisperConfig) -> String {
        config
            .validate(Path::new("/ckpt"))
            .expect_err("config should be rejected")
            .to_string()
    }

    #[test]
    fn the_shipped_profile_is_accepted() {
        valid().validate(Path::new("/ckpt")).unwrap();
    }

    #[test]
    fn a_different_decoder_depth_is_rejected_by_name() {
        let mut config = valid();
        config.decoder_layers = 32;
        let message = error_of(config);
        assert!(message.contains("decoder_layers=32"), "{message}");
        assert!(message.contains("=4"), "{message}");
    }

    #[test]
    fn a_mel_bin_change_is_rejected() {
        let mut config = valid();
        config.num_mel_bins = 80;
        assert!(error_of(config).contains("num_mel_bins=80"));
    }

    #[test]
    fn scale_embedding_is_rejected_rather_than_ignored() {
        let mut config = valid();
        config.scale_embedding = true;
        assert!(error_of(config).contains("scale_embedding"));
    }

    #[test]
    fn a_non_gelu_activation_is_rejected() {
        let mut config = valid();
        config.activation_function = "relu".into();
        assert!(error_of(config).contains("activation_function"));
    }

    #[test]
    fn an_out_of_vocabulary_suppress_token_is_rejected() {
        let mut config = valid();
        config.suppress_tokens.push(shape::VOCAB as i32 + 1);
        assert!(error_of(config).contains("suppress_tokens"));
    }

    #[test]
    fn an_empty_suppress_list_is_rejected() {
        let mut config = valid();
        config.suppress_tokens.clear();
        assert!(error_of(config).contains("suppress_tokens is empty"));
    }

    #[test]
    fn a_mismatched_eos_token_is_rejected() {
        let mut config = valid();
        config.eos_token_id = 1;
        assert!(error_of(config).contains("eos_token_id=1"));
    }

    #[test]
    fn a_missing_language_is_named_in_the_error() {
        let config = valid();
        let message = format!("{}", config.language_token("de").unwrap_err());
        assert!(message.contains("unknown whisper language de"), "{message}");
        assert!(message.contains("zh"), "{message}");
    }

    #[test]
    fn languages_resolve_through_the_checkpoint_table() {
        let config = valid();
        assert_eq!(config.language_token("zh").unwrap(), shape::LANG_ZH);
        assert_eq!(config.task_token("transcribe").unwrap(), shape::TASK_TRANSCRIBE);
    }

    #[test]
    fn translate_task_is_rejected_for_turbo() {
        let config = valid();
        let message = format!("{}", config.task_token("translate").unwrap_err());
        assert!(message.contains("does not support task \"translate\""), "{message}");
        let unknown = format!("{}", config.task_token("sing").unwrap_err());
        assert!(unknown.contains("unknown whisper task sing"), "{unknown}");
    }

    #[test]
    fn a_malformed_language_key_is_rejected() {
        let mut config = valid();
        config.lang_to_id.insert("zh".to_string(), 50260u32);
        let message = error_of(config);
        assert!(message.contains("lang_to_id key"), "{message}");
    }

    #[test]
    fn an_out_of_vocabulary_language_id_is_rejected() {
        let mut config = valid();
        config
            .lang_to_id
            .insert("<|de|>".to_string(), shape::VOCAB as u32 + 1);
        let message = error_of(config);
        assert!(message.contains("lang_to_id"), "{message}");
    }

    #[test]
    fn a_missing_english_entry_is_rejected() {
        let mut config = valid();
        config.lang_to_id.remove("<|en|>");
        let message = error_of(config);
        assert!(message.contains("<|en|>"), "{message}");
    }

    #[test]
    fn a_missing_translate_entry_is_rejected() {
        let mut config = valid();
        config.task_to_id.remove("translate");
        let message = error_of(config);
        assert!(message.contains("translate"), "{message}");
    }

    #[test]
    fn an_empty_source_revision_is_rejected() {
        let mut config = valid();
        config.source_revision = "   ".into();
        let message = error_of(config);
        assert!(message.contains("source_revision"), "{message}");
    }
}
