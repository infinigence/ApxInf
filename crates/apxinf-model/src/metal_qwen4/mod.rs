//! Hybrid MoE text model: gated-delta linear attention interleaved with sparse
//! full attention, routed experts, per-layer hyper-connections and a hashed
//! per-layer embedding.

pub mod config;
pub mod dflash2;
mod model;
mod weights;

pub use config::{Config, DenseQuantMode, QuantLaneConfig};
pub use dflash2::{DFlash2Config, DFlash2Draft, DFlash2StepMetrics, DFlash2VerifyMode};
pub use model::{ModelSnapshot, Qwen4Model, StateInventoryBytes};

use crate::auto::{LoadOptions, LoadedModel};
use crate::llm_trait::{GeneratedToken, LlmInput, SyncTokenSequence, TokenSequence};
use crate::mlx_decode;
use apxinf_core::{Backend, Device, Error, Result, TokenSampler, TokenSamplingParams};
use apxinf_mlx::{Array, MlxBackend};
use std::{path::Path, sync::Arc};

/// Registry loader. The family owns its own weight preparation and state, so
/// the loader only resolves the device and the checkpoint directory.
pub fn load(
    path: &Path,
    device: Device,
    backend: Arc<dyn Backend>,
    options: &LoadOptions,
) -> Result<LoadedModel> {
    if !matches!(device, Device::Metal(_)) {
        return Err(Error::UnsupportedDevice(device));
    }
    let native = backend
        .as_any()
        .downcast_ref::<MlxBackend>()
        .ok_or(Error::Contract("this family requires the native MLX backend"))?
        .clone();
    if native.device() != device {
        return Err(Error::DeviceMismatch {
            expected: device,
            got: native.device(),
        });
    }
    admit(options)?;
    let directory = if path.is_dir() {
        path
    } else {
        path.parent()
            .ok_or(Error::Contract("checkpoint file has no parent directory"))?
    };
    let json = std::fs::read_to_string(directory.join("config.json"))
        .map_err(|e| Error::Other(format!("cannot read checkpoint config: {e}")))?;
    let config = Config::from_json(&json)?;
    let stream = native.stream().clone();
    let model = Qwen4Model::load(stream, directory, config)?;
    Ok(LoadedModel::text(Box::new(TextAdapter {
        model,
        backend,
        native,
        last_prefill_logits: None,
    })))
}

/// Reject every option this family does not implement, before the checkpoint
/// is read.
fn admit(options: &LoadOptions) -> Result<()> {
    if options.synthetic.is_some()
        || options.config.is_some()
        || !options.assets.is_empty()
        || options.calibration_path.is_some()
        || options.tuning_path.is_some()
        || options.uniform_fp8_scale.is_some()
        || options.autotune
    {
        return Err(Error::Other(
            "this family serves the original checkpoint only; synthetic, calibration, tuning and asset options are unsupported".into(),
        ));
    }
    if options
        .model_variant
        .as_deref()
        .is_some_and(|variant| !matches!(variant, "auto" | "reference"))
    {
        return Err(Error::Contract(
            "this family serves only the 'reference' path (default 'auto')",
        ));
    }
    Ok(())
}

/// Text-generation surface over the family's own decode loop.
struct TextAdapter {
    model: Qwen4Model,
    backend: Arc<dyn Backend>,
    native: MlxBackend,
    last_prefill_logits: Option<Array>,
}

struct Qwen4GreedySequence<'a> {
    model: &'a mut Qwen4Model,
    first_logits: Option<Array>,
    previous: Option<u32>,
}

impl TokenSequence for Qwen4GreedySequence<'_> {
    fn next(&mut self, _lookahead: bool) -> Result<GeneratedToken> {
        let token_id = if let Some(first) = self.first_logits.take() {
            let vocab = first.shape().last().copied().unwrap_or(0);
            let idx = first.reshape(&[vocab])?.argmax(0)?;
            let bytes = idx.to_bytes()?;
            u32::from_ne_bytes(
                bytes
                    .try_into()
                    .map_err(|_| Error::Contract("greedy argmax must return one u32"))?,
            )
        } else {
            let prev = self
                .previous
                .ok_or_else(|| Error::Contract("missing previous token for Qwen4 greedy step"))?;
            self.model.step(&[prev])?
        };
        self.previous = Some(token_id);
        Ok(GeneratedToken {
            token_id,
            logprob: None,
        })
    }

    fn finish(self: Box<Self>, _published: usize) -> Result<()> {
        Ok(())
    }
}

impl crate::llm_trait::LlmTrait for TextAdapter {
    fn load(
        _config: apxinf_loader::ModelConfig,
        _weights: std::collections::HashMap<String, apxinf_core::Tensor>,
        _device: Device,
    ) -> Result<Self> {
        Err(Error::Other(
            "this family needs its checkpoint directory and config; load it through the registry".into(),
        ))
    }

    fn forward(&mut self, token_ids: &[u32], start_pos: u32) -> Result<apxinf_core::Tensor> {
        if start_pos == 0 && self.model.position() != 0 {
            self.model.reset();
        }
        if token_ids.len() == 1 {
            let logits = self.model.forward_logits(token_ids)?;
            let vocab = self.model.config().text.vocab_size;
            return self.native.from_array(logits.reshape(&[1, vocab])?);
        }
        Err(Error::Other(
            "full-sequence logits are not produced by the reference decode path; use prefill() for prompts".into(),
        ))
    }

    fn prefill(&mut self, input: LlmInput<'_>) -> Result<apxinf_core::Tensor> {
        if input.image.is_some() {
            return Err(Error::Other(
                "metal_qwen4 text engine does not support image input".into(),
            ));
        }
        if input.token_ids.is_empty() {
            return Err(Error::Contract("prefill requires at least one token"));
        }
        let (logits, _) = self.model.forward_logits_cached(input.token_ids)?;
        let vocab = self.model.config().text.vocab_size;
        let row = logits.reshape(&[1, vocab])?;
        self.last_prefill_logits = Some(row.clone());
        self.native.from_array(row)
    }

    fn token_sequence<'a>(
        &'a mut self,
        first: apxinf_core::Tensor,
        sampler: Box<dyn TokenSampler>,
        params: &TokenSamplingParams,
        prompt_end: u32,
    ) -> Result<Box<dyn TokenSequence + 'a>> {
        if mlx_decode::enabled(params) {
            if let Some(first_logits) = self.last_prefill_logits.take() {
                return Ok(Box::new(Qwen4GreedySequence {
                    model: &mut self.model,
                    first_logits: Some(first_logits),
                    previous: None,
                }));
            }
        }
        self.last_prefill_logits = None;
        Ok(Box::new(SyncTokenSequence::new(
            self, first, sampler, prompt_end,
        )))
    }

    fn backend(&self) -> &dyn Backend {
        self.backend.as_ref()
    }

    fn sequence_capacity(&self) -> Option<usize> {
        Some(self.model.config().request_capacity())
    }

    fn reset(&mut self) {
        self.last_prefill_logits = None;
        self.model.reset();
    }

    fn vocab_size(&self) -> usize {
        self.model.config().text.vocab_size
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn options(variant: Option<&str>) -> LoadOptions {
        LoadOptions {
            model_variant: variant.map(str::to_owned),
            ..LoadOptions::default()
        }
    }

    #[test]
    fn admission_needs_no_device_or_checkpoint() {
        assert!(admit(&options(None)).is_ok());
        assert!(admit(&options(Some("auto"))).is_ok());
        assert!(admit(&options(Some("reference"))).is_ok());
        assert!(admit(&options(Some("quantized"))).is_err());
        let mut tuned = options(None);
        tuned.autotune = true;
        assert!(admit(&tuned).is_err());
        let mut with_asset = options(None);
        with_asset.assets.insert("draft".into(), "draft".into());
        assert!(admit(&with_asset).is_err());
    }
}
