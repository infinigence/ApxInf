//! Affine Q4 text weights. Vision tensors are never uploaded.

use super::config::{MuseConfig, BITS, GROUP};
use apxinf_core::{Error, Result};
use apxinf_mlx::{load_safetensors, Array, MlxDType, Stream};
use std::collections::HashMap;
use std::path::Path;

#[derive(Clone)]
pub(crate) struct Q4 {
    weight: Array,
    scales: Array,
    biases: Array,
}

impl Q4 {
    /// Move the existing handles into a compiled call without unpacking weights.
    pub(super) fn into_arrays(self) -> [Array; 3] {
        [self.weight, self.scales, self.biases]
    }

    pub(super) fn from_trace(weight: &Array, scales: &Array, biases: &Array) -> Self {
        Self {
            weight: weight.clone(),
            scales: scales.clone(),
            biases: biases.clone(),
        }
    }

    pub(crate) fn apply(&self, x: &Array) -> Result<Array> {
        x.quantized_matmul(
            &self.weight,
            &self.scales,
            &self.biases,
            true,
            GROUP as i32,
            BITS,
        )
    }

    fn gather(&self, ids: &Array) -> Result<Array> {
        self.weight.take(ids, 0)?.dequantize(
            &self.scales.take(ids, 0)?,
            &self.biases.take(ids, 0)?,
            GROUP as i32,
            BITS,
        )
    }
}

#[derive(Clone)]
pub(crate) struct LayerWeights {
    pub input_norm: Array,
    pub post_attn_norm: Array,
    pub pre_ffn_norm: Array,
    pub post_ffn_norm: Array,
    pub q: Q4,
    pub k: Q4,
    pub v: Q4,
    pub gate: Q4,
    pub o: Q4,
    pub mlp_gate: Q4,
    pub up: Q4,
    pub down: Q4,
}

pub(crate) struct Weights {
    pub embed: Q4,
    pub final_norm: Array,
    pub lm_head: Q4,
    pub layers: Vec<LayerWeights>,
}

pub(super) struct Take {
    pub(super) map: HashMap<String, Array>,
}

impl Take {
    pub(super) fn array(&mut self, name: &str, dtype: MlxDType, shape: &[usize]) -> Result<Array> {
        let array = self
            .map
            .remove(name)
            .ok_or_else(|| Error::Other(format!("Muse Glimmer is missing `{name}`")))?;
        if array.dtype() != dtype || array.shape() != shape {
            return Err(Error::Other(format!(
                "Muse Glimmer `{name}`: expected {dtype:?} {shape:?}, got {:?} {:?}",
                array.dtype(),
                array.shape()
            )));
        }
        Ok(array)
    }

    fn norm(&mut self, name: &str, hidden: usize) -> Result<Array> {
        let array = self
            .map
            .remove(name)
            .ok_or_else(|| Error::Other(format!("Muse Glimmer is missing `{name}`")))?;
        if array.shape() != [hidden] || !matches!(array.dtype(), MlxDType::BF16 | MlxDType::F32) {
            return Err(Error::Other(format!(
                "Muse Glimmer `{name}`: expected BF16 or F32 [{hidden}], got {:?} {:?}",
                array.dtype(),
                array.shape()
            )));
        }
        if array.dtype() == MlxDType::BF16 {
            Ok(array)
        } else {
            array.cast(MlxDType::BF16)
        }
    }

    pub(super) fn q4(&mut self, name: &str, out: usize, input: usize) -> Result<Q4> {
        if input % GROUP != 0 {
            return Err(Error::Other(format!(
                "Muse Glimmer `{name}` input {input} is not divisible by {GROUP}"
            )));
        }
        Ok(Q4 {
            weight: self.array(&format!("{name}.weight"), MlxDType::U32, &[out, input / 8])?,
            scales: self.array(
                &format!("{name}.scales"),
                MlxDType::BF16,
                &[out, input / GROUP],
            )?,
            biases: self.array(
                &format!("{name}.biases"),
                MlxDType::BF16,
                &[out, input / GROUP],
            )?,
        })
    }

    pub(super) fn finish(self) -> Result<()> {
        let mut extra: Vec<_> = self.map.into_keys().collect();
        if extra.is_empty() {
            return Ok(());
        }
        extra.sort();
        extra.truncate(8);
        Err(Error::Other(format!(
            "Muse Glimmer has unconsumed tensors: {}",
            extra.join(", ")
        )))
    }
}

fn text_tensor(name: &str) -> bool {
    name.starts_with("language_model.") || name.starts_with("lm_head.")
}

impl Weights {
    pub(crate) fn load(config: &MuseConfig, dir: &Path, stream: &Stream) -> Result<Self> {
        let files = apxinf_loader::safetensors::safetensors_files(dir).map_err(Error::Other)?;
        let map = load_safetensors(stream, &files, text_tensor)?;
        let mut take = Take { map };
        let h = config.hidden;
        let q = config.q_width();
        let kv = config.kv_width();
        let embed = take.q4("language_model.model.embed_tokens", config.vocab, h)?;
        let final_norm = take.norm("language_model.model.norm.weight", h)?;
        let lm_head = take.q4("lm_head", config.vocab, h)?;
        let mut layers = Vec::with_capacity(config.layers);
        for i in 0..config.layers {
            let p = format!("language_model.model.layers.{i}");
            layers.push(LayerWeights {
                input_norm: take.norm(&format!("{p}.input_layernorm.weight"), h)?,
                post_attn_norm: take.norm(&format!("{p}.post_attention_layernorm.weight"), h)?,
                pre_ffn_norm: take.norm(&format!("{p}.pre_feedforward_layernorm.weight"), h)?,
                post_ffn_norm: take.norm(&format!("{p}.post_feedforward_layernorm.weight"), h)?,
                q: take.q4(&format!("{p}.self_attn.q_proj"), q, h)?,
                k: take.q4(&format!("{p}.self_attn.k_proj"), kv, h)?,
                v: take.q4(&format!("{p}.self_attn.v_proj"), kv, h)?,
                gate: take.q4(&format!("{p}.self_attn.gate_proj"), q, h)?,
                o: take.q4(&format!("{p}.self_attn.o_proj"), h, q)?,
                mlp_gate: take.q4(&format!("{p}.mlp.gate_proj"), config.intermediate, h)?,
                up: take.q4(&format!("{p}.mlp.up_proj"), config.intermediate, h)?,
                down: take.q4(&format!("{p}.mlp.down_proj"), h, config.intermediate)?,
            });
        }
        take.finish()?;
        Ok(Self {
            embed,
            final_norm,
            lm_head,
            layers,
        })
    }

    pub(crate) fn embed(&self, ids: &Array) -> Result<Array> {
        self.embed.gather(ids)
    }
}
