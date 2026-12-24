//! MiniCPM5-2B forward. Copied from `llama/general.rs` and specialized:
//! family-owned `head_dim`, last-row `prefill` lm_head, and Q width
//! `n_heads * head_dim`.
use std::sync::Arc;

use apxinf_core::{Backend, DType, Device, Error, KvCache, Result, RopeKind, Tensor};
use apxinf_loader::ModelConfig;

use super::backend;
use super::config::Config;
use super::decode_graph::{DecodeGraph, DecodeGraphConfig, DecodeGraphWeights, DecodeLayerWeights};
use super::prefill::PrefillWorkspace;
use super::weights::{LayerWeights, Weights};
use crate::accelerator::downcast_cuda_new as cuda_backend;
use apxinf_model_api::llm_trait::{LlmInput, LlmTrait, TextPreparationStatus};

pub struct MiniCpm5 {
    config: Config,
    weights: Weights,
    backend: Arc<dyn Backend>,
    kv: Box<dyn KvCache>,
    decode_graph: DecodeGraph,
    prefill: PrefillWorkspace,
}

impl MiniCpm5 {
    pub fn new(config: Config, mut weights: Weights, backend: Arc<dyn Backend>) -> Result<Self> {
        if !matches!(backend.device(), Device::Cuda(_)) {
            return Err(Error::UnsupportedDevice(backend.device()));
        }
        backend::require_bf16(&weights.token_embedding, "embedding")?;
        let kv = backend.create_kv_cache(
            config.num_hidden_layers,
            config.num_key_value_heads,
            config.head_dim,
            config.kv_capacity(),
        );
        // The SwiGLU interleave is a host-side permutation: doing it before the
        // upload keeps it off the device entirely, whereas `concat_2d` below
        // runs on device tensors.
        pack_swiglu_fused(&mut weights)?;
        let mut weights = transfer_weights(&weights, &*backend)?;
        pack_fused_weights(&mut weights, &*backend);
        let decode_cfg = decode_cfg(&config, weights.token_embedding.dtype());
        let cb = cuda_backend(&*backend)
            .ok_or_else(|| Error::Contract("MiniCPM5 CUDA requires the cuda-new backend"))?;
        let decode_graph = DecodeGraph::new(cb, decode_cfg)?;
        let prefill = PrefillWorkspace::new(decode_cfg);
        Ok(Self {
            config,
            weights,
            backend,
            kv,
            decode_graph,
            prefill,
        })
    }

    fn graph_weights(weights: &Weights) -> DecodeGraphWeights<'_> {
        DecodeGraphWeights {
            token_embedding: &weights.token_embedding,
            layers: weights
                .layers
                .iter()
                .map(|layer| DecodeLayerWeights {
                    attn_norm_weight: &layer.attn_norm_weight,
                    wq: &layer.wq,
                    wk: &layer.wk,
                    wv: &layer.wv,
                    wo: &layer.wo,
                    ffn_norm_weight: &layer.ffn_norm_weight,
                    w_gate: &layer.w_gate,
                    w_up: &layer.w_up,
                    w_down: &layer.w_down,
                    q_norm_weight: None,
                    k_norm_weight: None,
                    qkv_packed: layer.qkv_packed.as_ref(),
                    gate_up_packed: layer.gate_up_packed.as_ref(),
                    gate_up_fused: layer.gate_up_fused.as_ref(),
                })
                .collect(),
            output_norm_weight: &weights.output_norm_weight,
            output_weight: &weights.output_weight,
        }
    }

    /// Last-row hidden matching HF `output_hidden_states` on transformers 5.6:
    /// index 0 is embedding, 1..=41 are decoder layers 0..=40, and index 42 is
    /// the final RMSNorm (`last_hidden_state` overwrites the last layer).
    pub fn last_hidden_rows(&mut self, token_ids: &[u32]) -> Result<Vec<Tensor>> {
        if token_ids.is_empty() {
            return Err(Error::Other("last_hidden_rows: empty token_ids".into()));
        }
        if token_ids
            .iter()
            .any(|&id| id as usize >= self.config.vocab_size)
        {
            return Err(Error::Contract("MiniCPM5 token id exceeds vocab"));
        }
        self.config
            .admit_cursor(0, token_ids.len(), self.kv.seq_len())?;
        let weights = Self::graph_weights(&self.weights);
        let cb = cuda_backend(&*self.backend)
            .ok_or_else(|| Error::Contract("MiniCPM5 CUDA requires the cuda-new backend"))?;
        let backend = Arc::clone(&self.backend);
        self.prefill
            .last_hidden_rows(cb, &weights, &mut *self.kv, token_ids, |tensor| {
                backend.to_cpu(tensor)
            })
    }
}

impl LlmTrait for MiniCpm5 {
    fn load(_: ModelConfig, _: std::collections::HashMap<String, Tensor>, _: Device) -> Result<Self> {
        Err(Error::Contract(
            "MiniCPM5 CUDA needs checkpoint-specific config; load through AutoModel with model_name minicpm5",
        ))
    }

    fn forward(&mut self, token_ids: &[u32], start_pos: u32) -> Result<Tensor> {
        let seq_len = token_ids.len();
        if seq_len == 0 {
            return Err(Error::Other("forward: empty token_ids".into()));
        }
        if token_ids
            .iter()
            .any(|&id| id as usize >= self.config.vocab_size)
        {
            return Err(Error::Contract("MiniCPM5 token id exceeds vocab"));
        }
        self.config
            .admit_cursor(start_pos as usize, seq_len, self.kv.seq_len())?;
        if seq_len == 1 {
            let weights = Self::graph_weights(&self.weights);
            let cb = cuda_backend(&*self.backend)
                .expect("decode_graph requires the cuda-new backend");
            let logits =
                self.decode_graph
                    .decode(cb, &weights, &mut *self.kv, token_ids[0], start_pos)?;
            self.kv.advance(1);
            return Ok(logits);
        }
        let weights = Self::graph_weights(&self.weights);
        let cb = cuda_backend(&*self.backend)
            .ok_or_else(|| Error::Contract("MiniCPM5 CUDA requires the cuda-new backend"))?;
        self.prefill
            .full_logits(cb, &weights, &mut *self.kv, token_ids, start_pos)
    }

    fn prefill(&mut self, input: LlmInput<'_>) -> Result<Tensor> {
        if input.image.is_some() {
            return Err(Error::Contract("MiniCPM5 is text-only"));
        }
        if input.token_ids.is_empty() {
            return Err(Error::Other("prefill: empty token_ids".into()));
        }
        if input
            .token_ids
            .iter()
            .any(|&id| id as usize >= self.config.vocab_size)
        {
            return Err(Error::Contract("MiniCPM5 token id exceeds vocab"));
        }
        self.config
            .admit_cursor(0, input.token_ids.len(), self.kv.seq_len())?;
        let weights = Self::graph_weights(&self.weights);
        let cb = cuda_backend(&*self.backend)
            .ok_or_else(|| Error::Contract("MiniCPM5 CUDA requires the cuda-new backend"))?;
        self.prefill
            .last_logits(cb, &weights, &mut *self.kv, input.token_ids, 0)
    }

    fn preparation_status(&self) -> TextPreparationStatus {
        text_preparation_status(&self.config)
    }

    fn backend(&self) -> &dyn Backend {
        &*self.backend
    }

    fn prewarm_decode(&mut self, prompt_len: usize, max_new_tokens: usize) {
        let Some(cb) = cuda_backend(&*self.backend) else {
            return;
        };
        let kv_len = prompt_len as u32;
        let max_pos = kv_len.saturating_add(max_new_tokens as u32);
        let weights = Self::graph_weights(&self.weights);
        if let Err(e) = self
            .decode_graph
            .prewarm(cb, &weights, &mut *self.kv, max_pos)
        {
            eprintln!("[apxinf] MiniCPM5 CUDA prewarm warning: {e}");
        }
    }

    fn reset(&mut self) {
        let _ = self.kv.clear();
    }

    fn vocab_size(&self) -> usize {
        self.config.vocab_size
    }
}

fn text_preparation_status(config: &Config) -> TextPreparationStatus {
    TextPreparationStatus {
        implementation: "apxinf/minicpm5/cuda",
        variant: Some("bf16"),
        kv_capacity: Some(config.kv_capacity()),
        ..Default::default()
    }
}

fn decode_cfg(config: &Config, dtype: DType) -> DecodeGraphConfig {
    DecodeGraphConfig {
        n_layers: config.num_hidden_layers,
        n_heads: config.num_attention_heads,
        n_kv_heads: config.num_key_value_heads,
        head_dim: config.head_dim,
        hidden_size: config.hidden_size,
        intermediate_size: config.intermediate_size,
        vocab_size: config.vocab_size,
        max_seq_len: config.kv_capacity(),
        rope_theta: config.rope_theta,
        rms_norm_eps: config.rms_norm_eps,
        dtype,
        rope_kind: RopeKind::OneD {
            theta: config.rope_theta,
        },
        qk_norm: false,
        tie_embeddings: false,
    }
}

/// Materialise the `[K, 2I]` gate256/up256 interleave the fused SwiGLU epilogue
/// consumes, from the host projection weights. `pack_swiglu_weight_host` is the
/// single implementation of that layout (the same one the MLP A/B bench
/// verified), so this only has to present the checkpoint orientation `[2I, K]`
/// it expects.
fn pack_swiglu_fused(weights: &mut Weights) -> Result<()> {
    const PAIR_WIDTH: usize = 256;
    for layer in &mut weights.layers {
        let dims = layer.w_gate.shape().dims().to_vec();
        if dims.len() != 2 {
            return Err(Error::Other(format!(
                "MiniCPM5 w_gate must be 2-D, got {dims:?}"
            )));
        }
        let (k, inter) = (dims[0], dims[1]);
        if layer.w_up.shape().dims() != [k, inter] {
            return Err(Error::Other(format!(
                "MiniCPM5 w_up must be [{k}, {inter}], got {:?}",
                layer.w_up.shape().dims()
            )));
        }
        let full_n = 2 * inter;
        let gate = layer.w_gate.as_bf16()?;
        let up = layer.w_up.as_bf16()?;
        let mut source = vec![0f32; full_n * k];
        for row_k in 0..k {
            for col in 0..inter {
                source[col * k + row_k] = gate[row_k * inter + col].to_f32();
                source[(inter + col) * k + row_k] = up[row_k * inter + col].to_f32();
            }
        }
        let packed = apxinf_cuda_new::ops::pack_swiglu_weight_host(
            &source,
            full_n,
            k,
            apxinf_cuda_new::ops::GemmWeightLayout::GateUpPairs {
                pair_width: PAIR_WIDTH,
            },
        )?;
        layer.gate_up_fused = Some(Tensor::from_bf16(vec![k, full_n], &packed)?);
    }
    Ok(())
}

fn pack_fused_weights(weights: &mut Weights, backend: &dyn Backend) {
    for layer in &mut weights.layers {
        if let Ok(packed) = backend.concat_2d(&[&layer.wq, &layer.wk, &layer.wv]) {
            layer.qkv_packed = Some(packed);
        }
        if let Ok(packed) = backend.concat_2d(&[&layer.w_gate, &layer.w_up]) {
            layer.gate_up_packed = Some(packed);
        }
    }
}

fn transfer_weights(weights: &Weights, backend: &dyn Backend) -> Result<Weights> {
    let layers = weights
        .layers
        .iter()
        .map(|layer| {
            Ok::<_, Error>(LayerWeights {
                attn_norm_weight: backend.to_device(&layer.attn_norm_weight)?,
                wq: backend.to_device(&layer.wq)?,
                wk: backend.to_device(&layer.wk)?,
                wv: backend.to_device(&layer.wv)?,
                wo: backend.to_device(&layer.wo)?,
                ffn_norm_weight: backend.to_device(&layer.ffn_norm_weight)?,
                w_gate: backend.to_device(&layer.w_gate)?,
                w_up: backend.to_device(&layer.w_up)?,
                w_down: backend.to_device(&layer.w_down)?,
                qkv_packed: None,
                gate_up_packed: None,
                gate_up_fused: match &layer.gate_up_fused {
                    Some(fused) => Some(backend.to_device(fused)?),
                    None => None,
                },
            })
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(Weights {
        token_embedding: backend.to_device(&weights.token_embedding)?,
        layers,
        output_norm_weight: backend.to_device(&weights.output_norm_weight)?,
        output_weight: backend.to_device(&weights.output_weight)?,
    })
}

#[cfg(test)]
mod tests {
    use super::super::config::{official_config_json, Config, CONTEXT_CAPACITY};
    use super::text_preparation_status;

    #[test]
    fn preparation_status_exposes_allocated_kv_capacity() {
        let config = Config::from_json(&official_config_json()).unwrap();
        let status = text_preparation_status(&config);
        assert_eq!(status.kv_capacity, Some(CONTEXT_CAPACITY));
        assert_eq!(status.implementation, "apxinf/minicpm5/cuda");
        assert_eq!(status.variant, Some("bf16"));
    }
}
