//! MiniCPM5 checkpoint and token-state contract for Hexagon v79.
mod gguf;
mod graph;

use apxinf_core::{Backend, DType, Device, Error, Result, Tensor};
use apxinf_htp::{Runtime, WIDE_BATCH};
use apxinf_loader::ModelConfig;
use std::{collections::HashMap, path::Path, sync::Arc};

use crate::{LlmInput, LlmTrait, LoadOptions, LoadedModel, ModelPrecision};
use graph::{CAP, MAX_BATCH, VOCAB};

pub(crate) fn factory(
    path: &Path,
    device: Device,
    host: Arc<dyn Backend>,
    options: &LoadOptions,
) -> Result<LoadedModel> {
    if device != Device::Htp || host.device() != Device::Cpu {
        return Err(Error::UnsupportedDevice(device));
    }
    options.reject_family_overrides("htp_minicpm5")?;
    if options.precision != ModelPrecision::Auto
        || options.text_weight_dtype.is_some()
        || options.model_variant.is_some()
        || options.config.is_some()
        || options.synthetic.is_some()
        || options.calibration_path.is_some()
        || options.uniform_fp8_scale.is_some()
        || options.tuning_path.is_some()
        || options.autotune
        || options.weight_layout_budget_bytes.is_some()
        || options.d3_text_profile_limit.is_some()
        || options.d3_text_profile_token_budget.is_some()
        || options.num_views.is_some()
        || !options.assets.is_empty()
    {
        return Err(Error::Contract(
            "MiniCPM5 HTP requires checkpoint-native Q4_K_M and no device overrides",
        ));
    }
    let (file, graph) = graph::load(path)?;
    let runtime = Runtime::load(file, &graph, "libapxgraph_skel.so")?;
    Ok(LoadedModel::Text {
        model: Box::new(Model {
            runtime,
            host,
            reset_failure: None,
        }),
        generation_defaults: crate::GenerationOptions {
            eos_token_ids: Some(vec![1, 130073]),
            ..Default::default()
        },
    })
}

struct Model {
    runtime: Runtime,
    host: Arc<dyn Backend>,
    reset_failure: Option<String>,
}

impl Model {
    fn validate(&self, ids: &[u32], start: u32) -> Result<()> {
        if let Some(error) = &self.reset_failure {
            return Err(Error::Other(format!("MiniCPM5 HTP reset failed: {error}")));
        }
        if start != self.runtime.pos()
            || ids.is_empty()
            || ids.len() > (CAP - self.runtime.pos()) as usize
            || ids.iter().any(|&id| id >= VOCAB)
        {
            return Err(Error::Contract(
                "invalid MiniCPM5 HTP position, sequence length or token ID",
            ));
        }
        Ok(())
    }
}

impl LlmTrait for Model {
    fn load(_: ModelConfig, _: HashMap<String, Tensor>, _: Device) -> Result<Self> {
        Err(Error::Contract("load MiniCPM5 HTP GGUF through AutoModel"))
    }

    fn forward(&mut self, ids: &[u32], start_pos: u32) -> Result<Tensor> {
        self.validate(ids, start_pos)?;
        if ids.len() <= MAX_BATCH {
            return Ok(self.runtime.forward(ids, true)?.0);
        }
        let vocab = VOCAB as usize;
        let mut logits = Tensor::zeros(vec![ids.len(), vocab], DType::F32);
        for (chunk, dst) in ids
            .chunks(MAX_BATCH)
            .zip(logits.as_f32_mut()?.chunks_mut(MAX_BATCH * vocab))
        {
            dst.copy_from_slice(self.runtime.forward(chunk, true)?.0.as_f32()?);
        }
        Ok(logits)
    }

    fn prefill(&mut self, input: LlmInput<'_>) -> Result<Tensor> {
        if input.image.is_some() {
            return Err(Error::Contract("MiniCPM5 HTP is text-only"));
        }
        self.validate(input.token_ids, 0)?;
        let ids = input.token_ids;
        let wide = ids.len() % WIDE_BATCH == 0;
        let width = if wide { WIDE_BATCH } else { MAX_BATCH };
        // Keep the established width of the final, logits-producing chunk.
        let last_start = (ids.len() - 1) / width * width;
        let (mut prefix, last) = ids.split_at(last_start);
        if !wide && !prefix.is_empty() {
            // Keep the narrow first chunk: a wide call at position zero
            // selects a different fused GQA/output-projection path.
            let (first, rest) = prefix.split_at(MAX_BATCH);
            self.runtime.forward_prefix(first)?;
            prefix = rest;
        }
        // Interior cache-only chunks can share a weight pass without changing
        // the native graph's 64-row attention blocks or absolute positions.
        for chunk in prefix.chunks(WIDE_BATCH) {
            self.runtime.forward_prefix(chunk)?;
        }
        Ok(self.runtime.forward(last, false)?.0)
    }

    fn backend(&self) -> &dyn Backend {
        &*self.host
    }

    fn reset(&mut self) {
        if self.reset_failure.is_none() {
            self.reset_failure = self.runtime.reset().err().map(|e| e.to_string());
        }
    }

    fn sequence_capacity(&self) -> Option<usize> {
        Some(CAP as usize)
    }

    fn vocab_size(&self) -> usize {
        VOCAB as usize
    }
}
