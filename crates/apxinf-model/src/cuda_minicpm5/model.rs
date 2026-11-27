//! MiniCPM5-2B forward. Copied from `llama/general.rs` and specialized:
//! family-owned `head_dim`, last-row `prefill` lm_head, and Q width
//! `n_heads * head_dim`.
use std::sync::Arc;

use apxinf_core::{Backend, DType, Device, Error, KvCache, Result, RopeKind, Tensor};
use apxinf_loader::ModelConfig;

use super::backend;
use super::config::Config;
use super::decode_graph::{DecodeGraph, DecodeGraphConfig, DecodeGraphWeights, DecodeLayerWeights};
use super::weights::{LayerWeights, Weights};
use crate::accelerator::downcast_cuda_new as cuda_backend;
use crate::llm_trait::{LlmInput, LlmTrait};

pub struct MiniCpm5 {
    config: Config,
    weights: Weights,
    backend: Arc<dyn Backend>,
    kv: Box<dyn KvCache>,
    decode_graph: DecodeGraph,
}

impl MiniCpm5 {
    pub fn new(config: Config, weights: Weights, backend: Arc<dyn Backend>) -> Result<Self> {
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
        let mut weights = transfer_weights(&weights, &*backend)?;
        pack_fused_weights(&mut weights, &*backend);
        let decode_cfg = decode_cfg(&config, weights.token_embedding.dtype());
        let cb = cuda_backend(&*backend)
            .ok_or_else(|| Error::Contract("MiniCPM5 CUDA requires the cuda-new backend"))?;
        let decode_graph = DecodeGraph::new(cb, decode_cfg)?;
        Ok(Self {
            config,
            weights,
            backend,
            kv,
            decode_graph,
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
                })
                .collect(),
            output_norm_weight: &weights.output_norm_weight,
            output_weight: &weights.output_weight,
        }
    }

    fn run_layers(&mut self, token_ids: &[u32], start_pos: u32) -> Result<Tensor> {
        let mut x = self
            .backend
            .embedding(&self.weights.token_embedding, token_ids)?;
        for layer_idx in 0..self.config.num_hidden_layers {
            x = self.forward_layer(&x, layer_idx, start_pos)?;
        }
        self.kv.advance(token_ids.len());
        Ok(x)
    }

    fn forward_layer(&mut self, x: &Tensor, layer_idx: usize, start_pos: u32) -> Result<Tensor> {
        let seq_len = x.shape().dims()[0];
        let n_heads = self.config.num_attention_heads;
        let n_kv_heads = self.config.num_key_value_heads;
        let head_dim = self.config.head_dim;
        let b = &*self.backend;
        let layer = &self.weights.layers[layer_idx];
        let normed = b.rms_norm(x, &layer.attn_norm_weight, self.config.rms_norm_eps)?;
        let q = b.matmul(&normed, &layer.wq)?;
        let k = b.matmul(&normed, &layer.wk)?;
        let v = b.matmul(&normed, &layer.wv)?;
        let q = q.reshape(vec![seq_len, n_heads, head_dim])?;
        let k = k.reshape(vec![seq_len, n_kv_heads, head_dim])?;
        let v = v.reshape(vec![seq_len, n_kv_heads, head_dim])?;
        let q = b.rope(&q, n_heads, head_dim, self.config.rope_theta, start_pos)?;
        let k = b.rope(&k, n_kv_heads, head_dim, self.config.rope_theta, start_pos)?;
        b.kv_append(&mut *self.kv, layer_idx, &k, &v, seq_len)?;
        let kv_len = self.kv.seq_len() + seq_len;
        let attn_out = if seq_len == 1 {
            b.sdpa_decode(
                &q,
                &mut *self.kv,
                layer_idx,
                n_heads,
                n_kv_heads,
                head_dim,
                kv_len,
                self.config.kv_capacity(),
            )?
        } else {
            b.sdpa_prefill(
                &q,
                &mut *self.kv,
                layer_idx,
                n_heads,
                n_kv_heads,
                head_dim,
                kv_len,
                self.config.kv_capacity(),
            )?
        };
        let attn_out = attn_out.reshape(vec![seq_len, n_heads * head_dim])?;
        let attn_out = b.matmul(&attn_out, &layer.wo)?;
        let x = b.add(x, &attn_out)?;
        let normed = b.rms_norm(&x, &layer.ffn_norm_weight, self.config.rms_norm_eps)?;
        let gate = b.silu(&b.matmul(&normed, &layer.w_gate)?)?;
        let up = b.matmul(&normed, &layer.w_up)?;
        let hidden = b.mul(&gate, &up)?;
        let mlp_out = b.matmul(&hidden, &layer.w_down)?;
        b.add(&x, &mlp_out)
    }

    fn apply_head(&self, hidden: &Tensor) -> Result<Tensor> {
        let normed = self.backend.rms_norm(
            hidden,
            &self.weights.output_norm_weight,
            self.config.rms_norm_eps,
        )?;
        self.backend.matmul(&normed, &self.weights.output_weight)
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
        let mut rows = Vec::with_capacity(self.config.num_hidden_layers + 1);
        let mut x = self
            .backend
            .embedding(&self.weights.token_embedding, token_ids)?;
        rows.push(self.backend.to_cpu(&backend::last_row(&x)?)?);
        for layer_idx in 0..self.config.num_hidden_layers {
            x = self.forward_layer(&x, layer_idx, 0)?;
            if layer_idx + 1 == self.config.num_hidden_layers {
                let normed = self.backend.rms_norm(
                    &x,
                    &self.weights.output_norm_weight,
                    self.config.rms_norm_eps,
                )?;
                rows.push(self.backend.to_cpu(&backend::last_row(&normed)?)?);
            } else {
                rows.push(self.backend.to_cpu(&backend::last_row(&x)?)?);
            }
        }
        self.kv.advance(token_ids.len());
        Ok(rows)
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
        let x = self.run_layers(token_ids, start_pos)?;
        self.apply_head(&x)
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
        let x = self.run_layers(input.token_ids, 0)?;
        self.apply_head(&backend::last_row(&x)?)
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
