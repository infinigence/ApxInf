use super::lora::Lora;
use super::weights::{FFN, HIDDEN, INNER};
use apxinf_core::{Error, Result};
use apxinf_loader::safetensors::safetensors_files;
use apxinf_mlx::fusions::{GroupedHeadNorm, MppBf16Projection, OrderedRmsNorm};
use apxinf_mlx::{load_safetensors, Array, MlxDType, Stream};
use std::path::Path;

struct Block {
    input_norm: Array,
    post_norm: Array,
    qkv: Array,
    query_gain: Array,
    key_gain: Array,
    output: Array,
    gate_up: Array,
    down: Array,
}

pub struct TokenRefiner {
    condition: Array,
    bias: Array,
    layers: Vec<Block>,
    final_gain: Array,
    norm: OrderedRmsNorm,
    heads: GroupedHeadNorm,
    projection: MppBf16Projection,
    one: Array,
}

impl TokenRefiner {
    pub(super) fn load(stream: &Stream, partition: &Path, lora: &Lora) -> Result<Self> {
        let shards = safetensors_files(&partition.join("transformer")).map_err(Error::Other)?;
        let mut weights = load_safetensors(stream, &shards, |name| {
            name.starts_with("condition_proj.") || name.starts_with("token_refiner.")
        })?;
        let mut take = |name: &str, shape: &[usize]| -> Result<Array> {
            let tensor = weights
                .remove(name)
                .ok_or_else(|| Error::Other(format!("missing {name}")))?;
            if tensor.dtype() != MlxDType::BF16 || tensor.shape() != shape {
                return Err(Error::Other(format!("expected BF16 {shape:?} for {name}")));
            }
            lora.merge(name, tensor)
        };
        let mut layers = Vec::with_capacity(2);
        for index in 0..2 {
            let mut get = |suffix: &str, shape: &[usize]| {
                take(
                    &format!("token_refiner.blocks.{index}.{suffix}.weight"),
                    shape,
                )
            };
            layers.push(Block {
                input_norm: get("norm1", &[HIDDEN])?,
                post_norm: get("norm2", &[HIDDEN])?,
                qkv: get("attn.qkv_proj", &[INNER * 3, HIDDEN])?,
                query_gain: get("attn.q_norm", &[128])?,
                key_gain: get("attn.k_norm", &[128])?,
                output: get("attn.out_proj", &[HIDDEN, INNER])?,
                gate_up: get("mlp.fc1", &[2 * FFN, HIDDEN])?,
                down: get("mlp.fc2", &[HIDDEN, FFN])?,
            });
        }
        Ok(Self {
            condition: take("condition_proj.weight", &[HIDDEN, 5120])?,
            bias: take("condition_proj.bias", &[HIDDEN])?,
            layers,
            final_gain: take("token_refiner.final_norm.weight", &[HIDDEN])?,
            norm: OrderedRmsNorm::with_epsilon(stream, 1e-5)?,
            heads: GroupedHeadNorm::new(stream)?,
            projection: MppBf16Projection::new(stream)?,
            one: Array::scalar(stream, 1., MlxDType::F32)?,
        })
    }

    pub fn refine(&self, tokens: &Array) -> Result<Array> {
        let [rows, 5120] = *tokens.shape() else {
            return Err(Error::Contract("invalid MiniMax-H3 text embedding"));
        };
        let project = |input: &Array, weight: &Array| {
            if (128..=3072).contains(&rows) {
                self.projection.call(input, weight)
            } else {
                input.mps_linear_bf16(weight, None)
            }
        };
        let mut hidden = tokens.mps_linear_bf16(&self.condition, Some(&self.bias))?;
        for layer in &self.layers {
            let input = self.norm.call(&hidden, &layer.input_norm)?;
            let qkv = project(&input, &layer.qkv)?;
            let [query, key, value] =
                self.heads
                    .call(&qkv, &layer.query_gain, &layer.key_gain, None)?;
            let context = query
                .mps_self_attention_bf16(&key, &value)?
                .reshape(&[rows, INNER])?;
            hidden = hidden.add(&project(&context, &layer.output)?)?;
            let normalized = self.norm.call(&hidden, &layer.post_norm)?;
            let pair = normalized.mps_linear_bf16(&layer.gate_up, None)?;
            let gate = pair.slice_axis(1, 0, FFN)?.cast(MlxDType::F32)?;
            let up = pair.slice_axis(1, FFN, FFN * 2)?.cast(MlxDType::F32)?;
            let activation = gate
                .div(&self.one.add(&gate.neg()?.exp()?)?)?
                .mul(&up)?
                .cast(MlxDType::BF16)?;
            hidden = hidden.add(&activation.mps_linear_bf16(&layer.down, None)?)?;
        }
        self.norm.call(&hidden, &self.final_gain)
    }
}
