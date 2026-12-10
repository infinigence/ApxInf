//! Whisper checkpoint configuration.

use std::path::Path;

use apxinf_core::{Error, Result};
use serde::Deserialize;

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
    pub suppress_tokens: Vec<u32>,
    pub begin_suppress_tokens: Vec<u32>,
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
        if config.model_type != "whisper" {
            return Err(Error::Other(format!(
                "{} is not a whisper checkpoint (model_type={})",
                directory.display(),
                config.model_type
            )));
        }
        if config.architecture != "whisper-large-v3-turbo" {
            return Err(Error::Other(format!(
                "unsupported whisper architecture {}; this build supports whisper-large-v3-turbo",
                config.architecture
            )));
        }
        if config.dtype != "float16" {
            return Err(Error::Other(format!(
                "unsupported converted dtype {}; this build expects the float16 checkpoint",
                config.dtype
            )));
        }
        Ok(config)
    }
}
