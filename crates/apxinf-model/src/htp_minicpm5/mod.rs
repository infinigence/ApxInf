//! MiniCPM5 checkpoint and token-state contract for Hexagon v79.
mod gguf;
mod graph;

use apxinf_core::{
    Backend, DType, Device, Error, NextTokenLogits, Result, Tensor, TokenPenalties, TokenSampler,
    TokenSamplingParams, TokenSelection,
};
use apxinf_htp::{Runtime, WIDE_BATCH};
use apxinf_loader::ModelConfig;
use std::{collections::HashMap, path::Path, sync::Arc};

use crate::{
    llm_trait::{SyncTokenSequence, TokenSequence},
    GeneratedToken, LlmInput, LlmTrait, LoadOptions, LoadedModel, ModelPrecision,
};
use graph::{CAP, MAX_BATCH, MAX_CAP, VOCAB};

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
    let capacity = match options.max_context {
        Some(n) => {
            u32::try_from(n).map_err(|_| Error::Contract("MiniCPM5 HTP max_context overflow"))?
        }
        None => match std::env::var("APXINF_HTP_MAX_CTX") {
            Ok(s) if !s.is_empty() => s
                .parse::<u32>()
                .map_err(|_| Error::Contract("invalid APXINF_HTP_MAX_CTX"))?,
            _ => CAP,
        },
    };
    if !(1..=MAX_CAP).contains(&capacity) {
        return Err(Error::Contract(
            "MiniCPM5 HTP max_context must be 1..=131072",
        ));
    }
    let (file, graph) = graph::load(path, capacity)?;
    let has_compact = graph.weights.iter().any(|w| w.compact);
    let cache_path = if !has_compact {
        None
    } else {
        match std::env::var_os("APXINF_HTP_CACHE") {
            Some(v) if v == "0" => None,
            Some(v) if !v.is_empty() => Some(std::path::PathBuf::from(v)),
            _ => Some(std::path::PathBuf::from(format!(
                "{}.apxhtp",
                path.display()
            ))),
        }
    };
    let runtime =
        Runtime::load_with_cache(file, &graph, "libapxgraph_skel.so", cache_path.as_deref())?;
    let prefix_cache_enabled = match std::env::var("APXINF_HTP_PREFIX_CACHE") {
        Ok(s) if s == "0" || s.eq_ignore_ascii_case("false") => false,
        _ => true,
    };
    let trace_prefix = match std::env::var("APXINF_HTP_TRACE") {
        Ok(s) if !s.is_empty() && s != "0" => true,
        _ => false,
    };
    Ok(LoadedModel::Text {
        model: Box::new(Model {
            runtime,
            host,
            reset_failure: None,
            cached_tokens: Vec::new(),
            pending_reset: false,
            prefix_cache_enabled,
            trace_prefix,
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
    cached_tokens: Vec<u32>,
    pending_reset: bool,
    prefix_cache_enabled: bool,
    trace_prefix: bool,
}

impl Model {
    fn logical_pos(&self) -> u32 {
        if self.pending_reset {
            0
        } else {
            self.runtime.pos()
        }
    }

    fn validate(&self, ids: &[u32], start: u32) -> Result<()> {
        if let Some(error) = &self.reset_failure {
            return Err(Error::Other(format!("MiniCPM5 HTP reset failed: {error}")));
        }
        if start != self.logical_pos()
            || ids.is_empty()
            || ids.len() > (self.runtime.capacity() - start) as usize
            || ids.iter().any(|&id| id >= VOCAB)
        {
            return Err(Error::Contract(
                "invalid MiniCPM5 HTP position, sequence length or token ID",
            ));
        }
        Ok(())
    }

    fn flush_hard_reset(&mut self) -> Result<()> {
        if self.pending_reset {
            self.runtime.reset()?;
            self.cached_tokens.clear();
            self.pending_reset = false;
        }
        Ok(())
    }

    fn compute_prefix_reuse(&self, ids: &[u32], min_reuse: usize) -> usize {
        if !self.prefix_cache_enabled || ids.len() <= 1 {
            return 0;
        }
        let lcp = self
            .cached_tokens
            .iter()
            .zip(ids.iter())
            .take_while(|(a, b)| a == b)
            .count();
        let reuse = lcp.min(ids.len() - 1);
        if reuse >= min_reuse {
            reuse
        } else {
            0
        }
    }

    fn prepare_prefill_suffix<'a>(
        &mut self,
        ids: &'a [u32],
        min_reuse: usize,
    ) -> Result<&'a [u32]> {
        self.validate(ids, 0)?;
        let reuse = self.compute_prefix_reuse(ids, min_reuse);
        if self.trace_prefix && !self.cached_tokens.is_empty() {
            eprintln!(
                "HTP_PREFIX_REUSE cached={} prompt={} reuse={} eval={}",
                self.cached_tokens.len(),
                ids.len(),
                reuse,
                ids.len() - reuse
            );
        }
        self.runtime.truncate(reuse as u32)?;
        self.cached_tokens.truncate(reuse);
        self.pending_reset = false;
        Ok(&ids[reuse..])
    }

    fn prefill_logits(&mut self, ids: &[u32], min_reuse: usize) -> Result<Tensor> {
        let suffix = self.prepare_prefill_suffix(ids, min_reuse)?;
        let last_start = (suffix.len() - 1) / WIDE_BATCH * WIDE_BATCH;
        let (prefix, last) = suffix.split_at(last_start);
        for chunk in prefix.chunks(WIDE_BATCH) {
            self.runtime.forward_prefix(chunk)?;
            self.cached_tokens.extend_from_slice(chunk);
        }
        let out = self.runtime.forward(last, false)?.0;
        self.cached_tokens.extend_from_slice(last);
        Ok(out)
    }
}

impl LlmTrait for Model {
    fn load(_: ModelConfig, _: HashMap<String, Tensor>, _: Device) -> Result<Self> {
        Err(Error::Contract("load MiniCPM5 HTP GGUF through AutoModel"))
    }

    fn forward(&mut self, ids: &[u32], start_pos: u32) -> Result<Tensor> {
        self.validate(ids, start_pos)?;
        self.flush_hard_reset()?;
        if ids.len() <= MAX_BATCH {
            let out = self.runtime.forward(ids, true)?.0;
            self.cached_tokens.extend_from_slice(ids);
            return Ok(out);
        }
        let vocab = VOCAB as usize;
        let mut logits = Tensor::zeros(vec![ids.len(), vocab], DType::F32);
        for (chunk, dst) in ids
            .chunks(MAX_BATCH)
            .zip(logits.as_f32_mut()?.chunks_mut(MAX_BATCH * vocab))
        {
            dst.copy_from_slice(self.runtime.forward(chunk, true)?.0.as_f32()?);
            self.cached_tokens.extend_from_slice(chunk);
        }
        Ok(logits)
    }

    fn prefill(&mut self, input: LlmInput<'_>) -> Result<Tensor> {
        if input.image.is_some() {
            return Err(Error::Contract("MiniCPM5 HTP is text-only"));
        }
        const MIN_PREFIX_REUSE: usize = 256;
        self.prefill_logits(input.token_ids, MIN_PREFIX_REUSE)
    }

    fn backend(&self) -> &dyn Backend {
        &*self.host
    }

    fn reset(&mut self) {
        if self.reset_failure.is_none() {
            if self.prefix_cache_enabled {
                self.pending_reset = true;
            } else {
                self.reset_failure = self.runtime.reset().err().map(|e| e.to_string());
                if self.reset_failure.is_none() {
                    self.cached_tokens.clear();
                    self.pending_reset = false;
                }
            }
        }
    }

    fn sequence_capacity(&self) -> Option<usize> {
        Some(self.runtime.capacity() as usize)
    }

    fn vocab_size(&self) -> usize {
        VOCAB as usize
    }

    fn token_sequence<'a>(
        &'a mut self,
        first: Tensor,
        sampler: Box<dyn TokenSampler>,
        params: &TokenSamplingParams,
        prompt_end: u32,
    ) -> Result<Box<dyn TokenSequence + 'a>> {
        if matches!(params.selection, TokenSelection::Greedy)
            && params.penalties == TokenPenalties::default()
            && !params.return_logprob
        {
            Ok(Box::new(HtpGreedyTokenSequence {
                model: self,
                first: Some(HtpFirstToken::Logits(first)),
                sampler,
                previous: None,
                position: prompt_end,
            }))
        } else {
            Ok(Box::new(SyncTokenSequence::new(
                self, first, sampler, prompt_end,
            )))
        }
    }

    fn prefill_token_sequence<'a>(
        &'a mut self,
        input: LlmInput<'_>,
        sampler: Box<dyn TokenSampler>,
        params: &TokenSamplingParams,
        prompt_end: u32,
    ) -> Result<Box<dyn TokenSequence + 'a>> {
        if input.image.is_some() {
            return Err(Error::Contract("MiniCPM5 HTP is text-only"));
        }
        if prompt_end as usize != input.token_ids.len() {
            return Err(Error::Contract("MiniCPM5 HTP prompt_end mismatch"));
        }
        if matches!(params.selection, TokenSelection::Greedy)
            && params.penalties == TokenPenalties::default()
            && !params.return_logprob
        {
            let suffix = self.prepare_prefill_suffix(input.token_ids, 1)?;
            let last_start = (suffix.len() - 1) / WIDE_BATCH * WIDE_BATCH;
            let (prefix, last) = suffix.split_at(last_start);
            for chunk in prefix.chunks(WIDE_BATCH) {
                self.runtime.forward_prefix(chunk)?;
                self.cached_tokens.extend_from_slice(chunk);
            }
            let (token_id, _) = self.runtime.forward_argmax_batch(last)?;
            self.cached_tokens.extend_from_slice(last);
            Ok(Box::new(HtpGreedyTokenSequence {
                model: self,
                first: Some(HtpFirstToken::Id(token_id)),
                sampler,
                previous: None,
                position: prompt_end,
            }))
        } else {
            let logits = self.prefill_logits(input.token_ids, 1)?;
            self.token_sequence(logits, sampler, params, prompt_end)
        }
    }
}

enum HtpFirstToken {
    Logits(Tensor),
    Id(u32),
}

struct HtpGreedyTokenSequence<'a> {
    model: &'a mut Model,
    first: Option<HtpFirstToken>,
    sampler: Box<dyn TokenSampler>,
    previous: Option<GeneratedToken>,
    position: u32,
}

impl TokenSequence for HtpGreedyTokenSequence<'_> {
    fn next(&mut self, _lookahead: bool) -> Result<GeneratedToken> {
        let token = if let Some(first) = self.first.take() {
            match first {
                HtpFirstToken::Logits(logits) => {
                    let sample = self
                        .sampler
                        .sample(NextTokenLogits::last(&logits, VOCAB as usize)?)?;
                    GeneratedToken {
                        token_id: sample.token_id,
                        logprob: sample.logprob,
                    }
                }
                HtpFirstToken::Id(token_id) => GeneratedToken {
                    token_id,
                    logprob: None,
                },
            }
        } else {
            let prev_id = self
                .previous
                .ok_or(Error::Contract(
                    "missing previous token in HTP decode sequence",
                ))?
                .token_id;
            self.model.validate(&[prev_id], self.position)?;
            let (token_id, _) = self.model.runtime.forward_argmax(prev_id)?;
            self.model.cached_tokens.push(prev_id);
            self.position += 1;
            GeneratedToken {
                token_id,
                logprob: None,
            }
        };
        self.previous = Some(token);
        Ok(token)
    }

    fn finish(self: Box<Self>, _published: usize) -> Result<()> {
        Ok(())
    }
}
