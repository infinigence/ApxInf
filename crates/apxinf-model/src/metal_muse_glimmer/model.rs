//! Muse Glimmer text prefill and decode. One dense KV row per layer.
//! Sliding layers attend only the last `sliding_window` positions.

use super::config::{MuseConfig, MAX_CONTEXT};
use super::weights::{LayerWeights, Weights};
use crate::llm_trait::{LlmInput, LlmTrait, TextPreparationState, TextPreparationStatus};
use apxinf_core::{Backend, Device, Error, Result, Tensor};
use apxinf_loader::ModelConfig;
use apxinf_mlx::{Array, MlxBackend, MlxDType, Stream};
use std::collections::HashMap;

fn err(message: impl Into<String>) -> Error {
    Error::Other(message.into())
}

/// `(1 + weight)` scale in fp32, then cast back. Matches `_centered_rms_norm`.
fn centered_rms(x: &Array, weight: &Array, eps: f32) -> Result<Array> {
    let dtype = x.dtype();
    let x32 = x.cast(MlxDType::F32)?;
    let square = x32.mul(&x32)?;
    let variance = square.mean(&[-1], true)?;
    let eps = Array::scalar(x.stream(), eps, MlxDType::F32)?;
    let normed = x32.mul(&variance.add(&eps)?.rsqrt()?)?;
    let one = Array::scalar(x.stream(), 1.0, MlxDType::F32)?;
    let scale = weight.cast(MlxDType::F32)?.add(&one)?;
    normed.mul(&scale)?.cast(dtype)
}

fn scalar(stream: &Stream, value: f32, dtype: MlxDType) -> Result<Array> {
    Array::scalar(stream, value, dtype)
}

/// `nn.silu(gate) * up`.
fn swiglu(gate: &Array, up: &Array) -> Result<Array> {
    gate.mul(&gate.sigmoid()?)?.mul(up)
}

/// mlx-vlm `EagerRoPE` for `rope_type: default`. FP32 inverse frequencies,
/// non-traditional half rotation, cos and sin stored in the activation dtype.
fn eager_rope(x: &Array, offset: usize, dims: usize, base: f32) -> Result<Array> {
    let stream = x.stream().clone();
    let seq = x.shape()[x.shape().len() - 2];
    let half = dims / 2;
    let exponent = Array::arange(&stream, 0.0, dims as f32, 2.0, MlxDType::F32)?.div(&scalar(
        &stream,
        dims as f32,
        MlxDType::F32,
    )?)?;
    let freqs = scalar(&stream, 1.0, MlxDType::F32)?
        .div(&scalar(&stream, base, MlxDType::F32)?.pow(&exponent)?)?;
    let positions = Array::arange(&stream, 0.0, seq as f32, 1.0, MlxDType::F32)?
        .reshape(&[1, seq])?
        .add(&scalar(&stream, offset as f32, MlxDType::F32)?)?;
    let angles = positions
        .reshape(&[1, seq, 1])?
        .mul(&freqs.reshape(&[1, 1, half])?)?;
    let angles = Array::concat(&[&angles, &angles], 2)?;
    let dtype = x.dtype();
    let cos = angles.cos()?.cast(dtype)?.reshape(&[1, 1, seq, dims])?;
    let sin = angles.sin()?.cast(dtype)?.reshape(&[1, 1, seq, dims])?;
    let left = x.slice_axis(3, 0, half)?;
    let right = x.slice_axis(3, half, dims)?;
    let rotated = Array::concat(&[&right.neg()?, &left], 3)?;
    x.mul(&cos)?.add(&rotated.mul(&sin)?)
}

#[derive(Clone)]
struct Kv {
    keys: Array,
    values: Array,
}

pub struct MuseModel {
    config: MuseConfig,
    backend: MlxBackend,
    weights: Weights,
    kv: Vec<Option<Kv>>,
    initial: Vec<Option<Kv>>,
    capacity: usize,
    position: usize,
    invalid: Option<String>,
}

impl MuseModel {
    pub(crate) fn new(
        config: MuseConfig,
        dir: &std::path::Path,
        backend: MlxBackend,
    ) -> Result<Self> {
        let weights = Weights::load(&config, dir, backend.stream())?;
        let layers = config.layers;

        Ok(Self {
            config,
            backend,
            weights,
            kv: vec![None; layers],
            initial: vec![None; layers],
            capacity: 0,
            position: 0,
            invalid: None,
        })
    }

    fn ensure(&mut self, needed: usize) -> Result<()> {
        if needed == 0 {
            return Err(err("Muse Glimmer sequence length is zero"));
        }
        if needed > MAX_CONTEXT {
            return Err(err(format!(
                "Muse Glimmer admits at most {MAX_CONTEXT} positions, requested {needed}"
            )));
        }
        if needed <= self.capacity && self.kv.iter().all(Option::is_some) {
            return Ok(());
        }
        if self.position != 0 {
            return Err(err(
                "Muse Glimmer cannot grow KV after the request has started",
            ));
        }
        let stream = self.backend.stream();
        let shape = [1, self.config.kv_heads, needed, self.config.head_dim];
        let mut rows = Vec::with_capacity(self.config.layers);
        let mut eval = Vec::with_capacity(self.config.layers * 2);
        for _ in 0..self.config.layers {
            let keys = Array::zeros(stream, &shape, MlxDType::BF16)?;
            let values = Array::zeros(stream, &shape, MlxDType::BF16)?;
            eval.push(keys.clone());
            eval.push(values.clone());
            rows.push(Some(Kv { keys, values }));
        }
        stream.eval(&eval)?;
        self.initial = rows.clone();
        self.kv = rows;
        self.capacity = needed;
        Ok(())
    }

    fn reject_tokens(&self, token_ids: &[u32]) -> Result<()> {
        if token_ids.is_empty() {
            return Err(err("Muse Glimmer forward requires at least one token"));
        }
        for &id in token_ids {
            if id as usize >= self.config.vocab {
                return Err(err(format!(
                    "token {id} is outside the Muse Glimmer vocabulary"
                )));
            }
            if id == self.config.image_token_id || id == self.config.video_token_id {
                return Err(err(
                    "Muse Glimmer text runtime does not accept image or video tokens",
                ));
            }
        }
        Ok(())
    }

    fn execute(&mut self, token_ids: &[u32], start: usize, last_only: bool) -> Result<Tensor> {
        if let Some(reason) = &self.invalid {
            return Err(err(reason.clone()));
        }
        let end = start.saturating_add(token_ids.len());
        if let Err(error) = self.prepare_step(token_ids, start, end) {
            self.invalid = Some(error.to_string());
            return Err(error);
        }
        match self.execute_inner(token_ids, start, last_only) {
            Ok(tensor) => Ok(tensor),
            Err(error) => {
                self.invalid = Some(error.to_string());
                Err(error)
            }
        }
    }

    fn prepare_step(&mut self, token_ids: &[u32], start: usize, end: usize) -> Result<()> {
        self.reject_tokens(token_ids)?;
        if start != self.position || end > MAX_CONTEXT {
            return Err(err(
                "Muse Glimmer forward requires the next position and an in-range sequence",
            ));
        }
        self.ensure(end)?;
        if end > self.capacity {
            return Err(err("Muse Glimmer KV capacity does not cover this step"));
        }
        Ok(())
    }

    fn execute_inner(
        &mut self,
        token_ids: &[u32],
        start: usize,
        last_only: bool,
    ) -> Result<Tensor> {
        let stream = self.backend.stream().clone();
        let len = token_ids.len();
        let ids: Vec<i32> = token_ids.iter().map(|&id| id as i32).collect();
        let ids = Array::from_i32(&stream, &[len], &ids)?;
        let mut x = self
            .weights
            .embed(&ids)?
            .reshape(&[1, len, self.config.hidden])?;
        x = x.fast_rms_norm_unweighted(self.config.rms_eps)?;
        for layer_idx in 0..self.config.layers {
            x = self.layer(&x, layer_idx, start, len)?;
        }
        let rows = if last_only && len > 1 {
            x.slice_axis(1, len - 1, len)?
        } else {
            x
        };
        let hidden = rows.fast_rms_norm(&self.weights.final_norm, self.config.rms_eps)?;
        let logits = self.logits(&hidden)?;
        let mut needed = vec![logits.clone()];
        for kv in self.kv.iter().flatten() {
            needed.push(kv.keys.clone());
            needed.push(kv.values.clone());
        }
        stream.eval(&needed)?;
        self.position += len;
        self.backend.from_array(logits)
    }

    fn logits(&self, hidden: &Array) -> Result<Array> {
        let rank = hidden.shape().len();
        if rank < 2 {
            return Err(err("Muse Glimmer hidden state is missing a token axis"));
        }
        let rows = hidden.shape()[rank - 2];
        let raw = self.weights.lm_head.apply(hidden)?.cast(MlxDType::F32)?;
        let stream = raw.stream();
        let scale = scalar(stream, self.config.output_multiplier, MlxDType::F32)?;
        let cap = scalar(stream, self.config.softcap, MlxDType::F32)?;
        let scaled = raw.mul(&scale)?;
        scaled
            .div(&cap)?
            .tanh()?
            .mul(&cap)?
            .reshape(&[rows, self.config.vocab])
    }

    fn layer(&mut self, x: &Array, layer_idx: usize, start: usize, len: usize) -> Result<Array> {
        let eps = self.config.rms_eps;
        let post = self.config.post_eps;
        let weights = self.weights.layers[layer_idx].clone();
        let norm = centered_rms(x, &weights.input_norm, eps)?;
        let attn = self.attention(&norm, &weights, layer_idx, start, len)?;
        let attn = centered_rms(&attn, &weights.post_attn_norm, post)?;
        let hidden = x.add(&attn)?;
        let mlp_in = centered_rms(&hidden, &weights.pre_ffn_norm, eps)?;
        let mlp = self.mlp(&mlp_in, &weights)?;
        let mlp = centered_rms(&mlp, &weights.post_ffn_norm, post)?;
        hidden.add(&mlp)
    }

    fn mlp(&self, x: &Array, layer: &LayerWeights) -> Result<Array> {
        let gate = layer.mlp_gate.apply(x)?;
        let up = layer.up.apply(x)?;
        layer.down.apply(&swiglu(&gate, &up)?)
    }

    fn attention(
        &mut self,
        x: &Array,
        layer: &LayerWeights,
        layer_idx: usize,
        start: usize,
        len: usize,
    ) -> Result<Array> {
        let plan = self.config.plan[layer_idx];
        let heads = self.config.heads;
        let kv_heads = self.config.kv_heads;
        let dim = self.config.head_dim;
        let q_width = self.config.q_width();
        let stream = x.stream().clone();
        let q = layer.q.apply(x)?.reshape(&[1, len, heads, dim])?;
        let q = q.fast_rms_norm_unweighted(self.config.rms_eps)?;
        let q_dtype = q.dtype();
        let q = q
            .cast(MlxDType::F32)?
            .mul(&scalar(&stream, self.config.qk_scale, MlxDType::F32)?)?
            .cast(q_dtype)?;
        let mut q = q.transpose(&[0, 2, 1, 3])?;
        let mut k = layer
            .k
            .apply(x)?
            .reshape(&[1, len, kv_heads, dim])?
            .fast_rms_norm_unweighted(self.config.rms_eps)?
            .transpose(&[0, 2, 1, 3])?;
        let v = layer
            .v
            .apply(x)?
            .reshape(&[1, len, kv_heads, dim])?
            .transpose(&[0, 2, 1, 3])?;
        if let Some(theta) = plan.rope_theta {
            q = eager_rope(&q, start, dim, theta)?;
            k = eager_rope(&k, start, dim, theta)?;
        }
        let cache = self.kv[layer_idx]
            .clone()
            .ok_or_else(|| err("Muse Glimmer KV is not allocated"))?;
        let index = Array::from_i32(&stream, &[1], &[start as i32])?;
        let keys = cache.keys.slice_update(&k, &index, &[2])?;
        let values = cache.values.slice_update(&v, &index, &[2])?;
        let end = start + len;
        let scale = (dim as f64).powf(-0.5) as f32;
        let attn = self.attend(&q, &keys, &values, plan.sliding, start, len, end, scale)?;
        self.kv[layer_idx] = Some(Kv { keys, values });
        let merged = attn.transpose(&[0, 2, 1, 3])?.reshape(&[1, len, q_width])?;
        let gate = layer.gate.apply(x)?.sigmoid()?;
        layer.o.apply(&merged.mul(&gate)?)
    }

    fn attend(
        &self,
        q: &Array,
        keys: &Array,
        values: &Array,
        sliding: bool,
        start: usize,
        len: usize,
        end: usize,
        scale: f32,
    ) -> Result<Array> {
        let window = self.config.window;
        if len == 1 {
            let low = if sliding {
                end.saturating_sub(window)
            } else {
                0
            };
            return q.sdpa(
                &keys.slice_axis(2, low, end)?,
                &values.slice_axis(2, low, end)?,
                scale,
                false,
                None,
            );
        }
        if start == 0 && (!sliding || len <= window) {
            return q.sdpa(
                &keys.slice_axis(2, 0, end)?,
                &values.slice_axis(2, 0, end)?,
                scale,
                true,
                None,
            );
        }
        let low = if sliding {
            start.saturating_sub(window - 1)
        } else {
            0
        };
        let mask = self.band_mask(start, len, low, end - low, sliding.then_some(window))?;
        q.sdpa(
            &keys.slice_axis(2, low, end)?,
            &values.slice_axis(2, low, end)?,
            scale,
            false,
            Some(&mask),
        )
    }

    /// Boolean keep-mask `[1, 1, q_len, k_len]`. A key is visible when it is
    /// not in the future and, for a sliding layer, not older than the window.
    fn band_mask(
        &self,
        q_start: usize,
        q_len: usize,
        k_start: usize,
        k_len: usize,
        window: Option<usize>,
    ) -> Result<Array> {
        let stream = self.backend.stream();
        let q_pos = Array::arange(
            stream,
            q_start as f32,
            (q_start + q_len) as f32,
            1.0,
            MlxDType::I32,
        )?
        .reshape(&[q_len, 1])?;
        let k_pos = Array::arange(
            stream,
            k_start as f32,
            (k_start + k_len) as f32,
            1.0,
            MlxDType::I32,
        )?
        .reshape(&[1, k_len])?;
        let causal = k_pos.less_equal(&q_pos)?;
        let mask = match window {
            None => causal,
            Some(window) => {
                let distance = q_pos.sub(&k_pos)?;
                let inside =
                    distance.less_equal(&scalar(stream, (window - 1) as f32, MlxDType::I32)?)?;
                causal
                    .cast(MlxDType::I32)?
                    .mul(&inside.cast(MlxDType::I32)?)?
                    .cast(MlxDType::Bool)?
            }
        };
        mask.reshape(&[1, 1, q_len, k_len])
    }
}

impl LlmTrait for MuseModel {
    fn load(
        _config: ModelConfig,
        _weights: HashMap<String, Tensor>,
        _device: Device,
    ) -> Result<Self> {
        Err(err(
            "metal_muse_glimmer reads its own checkpoint; use AutoModel or the family loader",
        ))
    }

    fn forward(&mut self, token_ids: &[u32], start_pos: u32) -> Result<Tensor> {
        self.execute(token_ids, start_pos as usize, false)
    }

    fn prefill(&mut self, input: LlmInput<'_>) -> Result<Tensor> {
        if input.image.is_some() {
            return Err(err("Muse Glimmer text runtime does not accept images"));
        }
        if self.position != 0 {
            return Err(err(
                "Muse Glimmer prefill starts a new request; reset first",
            ));
        }
        self.execute(input.token_ids, 0, true)
    }

    fn backend(&self) -> &dyn Backend {
        &self.backend
    }

    fn vocab_size(&self) -> usize {
        self.config.vocab
    }

    fn reset(&mut self) {
        self.kv = self.initial.clone();
        self.position = 0;
        self.invalid = None;
    }

    fn prewarm_decode(&mut self, prompt_len: usize, max_new_tokens: usize) {
        let needed = prompt_len.saturating_add(max_new_tokens).max(1);
        if let Err(error) = self.ensure(needed) {
            self.invalid = Some(error.to_string());
        }
    }

    fn preparation_status(&self) -> TextPreparationStatus {
        let ready = self.invalid.is_none() && self.capacity > 0 && self.position <= self.capacity;
        TextPreparationStatus {
            state: if self.invalid.is_some() {
                TextPreparationState::Invalidated
            } else if ready {
                TextPreparationState::Ready
            } else {
                TextPreparationState::Unprepared
            },
            implementation: "metal_muse_glimmer",
            variant: Some("q4"),
            compiled_scopes: Vec::new(),
            prepared_prompt_tokens: None,
            prepared_sequence_lengths: Vec::new(),
            kv_capacity: (self.capacity > 0).then_some(self.capacity),
            max_decode_rows: ready.then_some(1),
            error: self.invalid.clone(),
        }
    }
}
