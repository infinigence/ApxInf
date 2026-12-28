//! Muse Glimmer text prefill and decode. One dense KV row per layer.
//! Sliding layers attend only the last `sliding_window` positions.

use super::config::{MuseConfig, MAX_CONTEXT};
use super::weights::{LayerWeights, Weights, Q4};
use crate::llm_trait::{LlmInput, LlmTrait, TextPreparationState, TextPreparationStatus};
use apxinf_core::{Backend, Device, Error, Result, Tensor};
use apxinf_loader::ModelConfig;
use apxinf_mlx::{Array, Compiled, MlxBackend, MlxDType, Stream};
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

/// Specialize multi-row verification on the live shape. Prefill and single-token steps stay eager.
fn compile_verify_post_attention(stream: &Stream, eps: f32, post: f32) -> Result<Compiled> {
    Compiled::new(stream, 1, move |inputs| {
        let [x, attn, post_attn_norm, pre_ffn_norm, post_ffn_norm, gw, gs, gb, uw, us, ub, dw, ds, db] =
            inputs
        else {
            return Err(err("invalid Muse verify post-attention inputs"));
        };
        let attn = centered_rms(attn, post_attn_norm, post)?;
        let hidden = x.add(&attn)?;
        let mlp_in = centered_rms(&hidden, pre_ffn_norm, eps)?;
        let gate = Q4::from_trace(gw, gs, gb).apply(&mlp_in)?;
        let up = Q4::from_trace(uw, us, ub).apply(&mlp_in)?;
        let mlp = Q4::from_trace(dw, ds, db).apply(&swiglu(&gate, &up)?)?;
        let mlp = centered_rms(&mlp, post_ffn_norm, post)?;
        Ok(vec![hidden.add(&mlp)?])
    })
}

/// mlx-vlm `EagerRoPE` for `rope_type: default`. FP32 inverse frequencies,
/// non-traditional half rotation, cos and sin stored in the activation dtype.
fn eager_rope(
    x: &Array,
    offset: usize,
    dims: usize,
    base: f32,
    tree: Option<&TreeGeometry>,
) -> Result<Array> {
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
    let positions = match tree {
        Some(layout) => layout.positions.clone(),
        None => Array::arange(&stream, 0.0, seq as f32, 1.0, MlxDType::F32)?
            .reshape(&[1, seq])?
            .add(&scalar(&stream, offset as f32, MlxDType::F32)?)?,
    };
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

/// Per-verify logical positions and visibility. Physical rows are in parent-first
/// order, but an earlier row can still belong to a different branch.
struct TreeGeometry {
    positions: Array,
    full: Array,
    sliding: Array,
}

fn tree_depths(parents: &[usize]) -> Result<Vec<usize>> {
    if parents.first() != Some(&0) || parents.len() > 16 {
        return Err(err("invalid Muse verification tree root or size"));
    }
    let mut depths = vec![0; parents.len()];
    for (row, &parent) in parents.iter().enumerate().skip(1) {
        if parent >= row {
            return Err(err("verification tree parent must precede child"));
        }
        depths[row] = depths[parent] + 1;
    }
    Ok(depths)
}

fn tree_mask(start: usize, parents: &[usize], depths: &[usize], window: usize) -> Vec<i32> {
    let width = start + parents.len();
    let mut mask = vec![0; parents.len() * width];
    for (q, row) in mask.chunks_exact_mut(width).enumerate() {
        let low = (start + depths[q] + 1).saturating_sub(window);
        row[low.min(start)..start].fill(1);
        let mut k = q;
        while start + depths[k] >= low {
            row[start + k] = 1;
            if k == 0 {
                break;
            }
            k = parents[k];
        }
    }
    mask
}

impl TreeGeometry {
    fn new(stream: &Stream, start: usize, parents: &[usize], window: usize) -> Result<Self> {
        let depths = tree_depths(parents)?;
        let len = depths.len();
        let positions: Vec<f32> = depths.iter().map(|d| (start + d) as f32).collect();
        let positions = Array::from_f32(stream, &[1, len], &positions)?;
        let upload = |limit| {
            let mask = tree_mask(start, parents, &depths, limit);
            Array::from_i32(stream, &[1, 1, len, start + len], &mask)?.cast(MlxDType::Bool)
        };
        let full = upload(MAX_CONTEXT)?;
        let sliding = if start + len <= window {
            full.clone()
        } else {
            upload(window)?
        };
        Ok(Self {
            positions,
            full,
            sliding,
        })
    }
}

#[derive(Clone)]
struct Kv {
    keys: Array,
    values: Array,
}

/// Target residual-stream layers the DFlash-2 drafter consumes. Matches the
/// on-disk drafter's `dflash_config.target_layer_ids` for this Muse checkpoint.
pub(crate) const TAP_LAYERS: [usize; 5] = [1, 13, 25, 37, 49];

pub struct MuseModel {
    config: MuseConfig,
    backend: MlxBackend,
    weights: Weights,
    // Model lifetime: KV resets leave this stateless graph reusable.
    verify_post_attention: Option<Compiled>,
    kv: Vec<Option<Kv>>,
    initial: Vec<Option<Kv>>,
    capacity: usize,
    position: usize,
    invalid: Option<String>,
    /// Last forward's captured taps `[1, rows, 5 * hidden]`, when requested.
    pub(crate) last_taps: Option<Array>,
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
            verify_post_attention: None,
            kv: vec![None; layers],
            initial: vec![None; layers],
            capacity: 0,
            position: 0,
            invalid: None,
            last_taps: None,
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
        let logits = self.step_logits(token_ids, start, last_only)?;
        self.backend.from_array(logits)
    }

    pub(crate) fn step_logits(
        &mut self,
        token_ids: &[u32],
        start: usize,
        last_only: bool,
    ) -> Result<Array> {
        if let Some(reason) = &self.invalid {
            return Err(err(reason.clone()));
        }
        let end = start.saturating_add(token_ids.len());
        if let Err(error) = self.prepare_step(token_ids, start, end) {
            self.invalid = Some(error.to_string());
            return Err(error);
        }
        match self.execute_inner(token_ids, start, last_only, false, None) {
            Ok(logits) => Ok(logits),
            Err(error) => {
                self.invalid = Some(error.to_string());
                Err(error)
            }
        }
    }

    /// Capture the residual streams used by the drafter for the next block.
    pub(crate) fn step_capture(
        &mut self,
        token_ids: &[u32],
        start: usize,
        last_only: bool,
    ) -> Result<Array> {
        self.capture(token_ids, start, last_only, None)
    }

    /// Each row attends to the committed prefix and its own ancestors.
    pub(super) fn step_tree(&mut self, tokens: &[u32], parents: &[usize]) -> Result<Array> {
        let start = self.position;
        if tokens.len() != parents.len() || start.saturating_add(tokens.len()) > self.capacity {
            return Err(err("verification tree does not fit target KV"));
        }
        let layout = TreeGeometry::new(self.backend.stream(), start, parents, self.config.window)?;
        self.capture(tokens, start, false, Some(&layout))
    }

    fn capture(
        &mut self,
        token_ids: &[u32],
        start: usize,
        last_only: bool,
        tree: Option<&TreeGeometry>,
    ) -> Result<Array> {
        if let Some(reason) = &self.invalid {
            return Err(err(reason.clone()));
        }
        let end = start.saturating_add(token_ids.len());
        if let Err(error) = self.prepare_step(token_ids, start, end) {
            self.invalid = Some(error.to_string());
            return Err(error);
        }
        match self.execute_inner(token_ids, start, last_only, true, tree) {
            Ok(logits) => Ok(logits),
            Err(error) => {
                self.invalid = Some(error.to_string());
                Err(error)
            }
        }
    }

    /// Keep precisely the root and followed children. The final predicted token
    /// is the next root, not a KV row. All handles outside the live end are dead.
    pub(super) fn commit_path(&mut self, start: usize, rows: &[usize]) -> Result<Array> {
        let taps = self
            .last_taps
            .as_ref()
            .ok_or_else(|| err("missing verify taps"))?;
        if rows.first() != Some(&0)
            || rows.windows(2).any(|p| p[0] >= p[1])
            || rows.iter().any(|&r| r >= taps.shape()[1])
            || start + taps.shape()[1] != self.position
        {
            return Err(err("invalid Muse verification path"));
        }
        let n = rows.len();
        let committed = if rows[n - 1] == n - 1 {
            // Main chain is already contiguous in every layer.
            taps.slice_axis(1, 0, n)?
        } else {
            let stream = self.backend.stream();
            let relative: Vec<i32> = rows.iter().map(|&r| r as i32).collect();
            let absolute: Vec<i32> = rows.iter().map(|&r| (start + r) as i32).collect();
            let relative = Array::from_i32(stream, &[n], &relative)?;
            let absolute = Array::from_i32(stream, &[n], &absolute)?;
            let index = Array::from_i32(stream, &[1], &[start as i32])?;
            let selected = taps.take(&relative, 1)?;
            let mut ready = vec![selected.clone()];
            // take and slice_update are functional. Each gather reads the
            // original array even when source and destination rows overlap.
            let compact = |a: &Array| a.slice_update(&a.take(&absolute, 2)?, &index, &[2]);
            let mut replacement = Vec::with_capacity(self.kv.len());
            for slot in &self.kv {
                let kv = slot.as_ref().ok_or_else(|| err("missing tree KV"))?;
                let keys = compact(&kv.keys)?;
                let values = compact(&kv.values)?;
                ready.extend([keys.clone(), values.clone()]);
                replacement.push(Some(Kv { keys, values }));
            }
            stream.eval(&ready)?;
            self.kv = replacement;
            selected
        };
        self.position = start + n;
        self.last_taps = Some(committed.clone());
        Ok(committed)
    }

    pub(crate) fn stream(&self) -> apxinf_mlx::Stream {
        self.backend.stream().clone()
    }

    pub(crate) fn hidden_size(&self) -> usize {
        self.config.hidden
    }

    pub(crate) fn position(&self) -> usize {
        self.position
    }

    /// Gather the text embedding table (reused by the DFlash-2 drafter).
    pub(crate) fn embed_ids(&self, ids: &Array) -> Result<Array> {
        self.weights.embed(ids)
    }

    /// Raw vocabulary projection, no `output_multiplier` / softcap. The DFlash-2
    /// drafter shares this untied lm_head and applies its own (identity) scaling.
    pub(crate) fn raw_lm_head(&self, hidden: &Array) -> Result<Array> {
        self.weights.lm_head.apply(hidden)
    }

    pub(crate) fn ensure_capacity(&mut self, needed: usize) -> Result<()> {
        self.ensure(needed)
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
        capture: bool,
        tree: Option<&TreeGeometry>,
    ) -> Result<Array> {
        let stream = self.backend.stream().clone();
        let len = token_ids.len();
        let ids: Vec<i32> = token_ids.iter().map(|&id| id as i32).collect();
        let ids = Array::from_i32(&stream, &[len], &ids)?;
        let mut x = self
            .weights
            .embed(&ids)?
            .reshape(&[1, len, self.config.hidden])?;
        x = x.fast_rms_norm_unweighted(self.config.rms_eps)?;
        let mut taps: Vec<Array> = if capture {
            Vec::with_capacity(TAP_LAYERS.len())
        } else {
            Vec::new()
        };
        for layer_idx in 0..self.config.layers {
            x = self.layer(&x, layer_idx, start, len, tree)?;
            if capture && TAP_LAYERS.contains(&layer_idx) {
                taps.push(x.clone());
            }

            // Let the GPU start a group while the host builds the next one.
            const VERIFY_SUBMIT_INTERVAL: usize = 4;
            let completed = layer_idx + 1;
            if start > 0
                && len > 1
                && completed < self.config.layers
                && completed.is_multiple_of(VERIFY_SUBMIT_INTERVAL)
            {
                x.stream().async_eval(std::slice::from_ref(&x))?;
            }
        }
        self.last_taps = if capture {
            let refs: Vec<&Array> = taps.iter().collect();
            Some(Array::concat(&refs, 2)?)
        } else {
            None
        };
        let rows = if last_only && len > 1 {
            x.slice_axis(1, len - 1, len)?
        } else {
            x
        };
        let hidden = rows.fast_rms_norm(&self.weights.final_norm, self.config.rms_eps)?;
        let logits = self.logits(&hidden)?;
        let mut needed = vec![logits.clone()];
        if let Some(taps) = &self.last_taps {
            needed.push(taps.clone());
        }
        for kv in self.kv.iter().flatten() {
            needed.push(kv.keys.clone());
            needed.push(kv.values.clone());
        }
        stream.eval(&needed)?;
        self.position += len;
        Ok(logits)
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

    fn layer(
        &mut self,
        x: &Array,
        layer_idx: usize,
        start: usize,
        len: usize,
        tree: Option<&TreeGeometry>,
    ) -> Result<Array> {
        let eps = self.config.rms_eps;
        let post = self.config.post_eps;
        let weights = self.weights.layers[layer_idx].clone();
        let norm = centered_rms(x, &weights.input_norm, eps)?;
        let attn = self.attention(&norm, &weights, layer_idx, start, len, tree)?;
        if start > 0 && len > 1 {
            let graph = match &mut self.verify_post_attention {
                Some(graph) => graph,
                slot @ None => slot.insert(compile_verify_post_attention(x.stream(), eps, post)?),
            };
            let [gw, gs, gb] = weights.mlp_gate.into_arrays();
            let [uw, us, ub] = weights.up.into_arrays();
            let [dw, ds, db] = weights.down.into_arrays();
            let inputs = [
                x.clone(),
                attn,
                weights.post_attn_norm,
                weights.pre_ffn_norm,
                weights.post_ffn_norm,
                gw,
                gs,
                gb,
                uw,
                us,
                ub,
                dw,
                ds,
                db,
            ];
            // Leave completion to execute_inner alongside logits, taps and KV.
            let mut outputs = graph.call(&inputs)?;
            return outputs
                .pop()
                .ok_or_else(|| err("missing Muse verify residual"));
        }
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
        tree: Option<&TreeGeometry>,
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
            q = eager_rope(&q, start, dim, theta, tree)?;
            k = eager_rope(&k, start, dim, theta, tree)?;
        }
        let cache = self.kv[layer_idx]
            .clone()
            .ok_or_else(|| err("Muse Glimmer KV is not allocated"))?;
        let index = Array::from_i32(&stream, &[1], &[start as i32])?;
        let keys = cache.keys.slice_update(&k, &index, &[2])?;
        let values = cache.values.slice_update(&v, &index, &[2])?;
        let end = start + len;
        let scale = (dim as f64).powf(-0.5) as f32;
        let attn = if let Some(layout) = tree {
            let mask = if plan.sliding {
                &layout.sliding
            } else {
                &layout.full
            };
            q.sdpa(
                &keys.slice_axis(2, 0, end)?,
                &values.slice_axis(2, 0, end)?,
                scale,
                false,
                Some(mask),
            )?
        } else {
            self.attend(&q, &keys, &values, plan.sliding, start, len, end, scale)?
        };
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
        self.last_taps = None;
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
            // The verification graph is built lazily for each shape.
            compiled_scopes: Vec::new(),
            prepared_prompt_tokens: None,
            prepared_sequence_lengths: Vec::new(),
            kv_capacity: (self.capacity > 0).then_some(self.capacity),
            max_decode_rows: ready.then_some(1),
            error: self.invalid.clone(),
        }
    }
}

#[cfg(test)]
impl MuseModel {
    pub(super) fn check_branch_fixture(&mut self) -> Result<()> {
        self.ensure(8)?;
        let stream = self.stream();
        // Two heads and five tap columns, with row-unique entries. Source and
        // destination overlap. Reset must discard the synthetic state.
        let make = |size| Array::arange(&stream, 0.0, size, 1.0, MlxDType::F32);
        let keys = make(16.0)?.reshape(&[1, 2, 8, 1])?;
        let values = keys.neg()?;
        self.kv = vec![Some(Kv { keys, values })];
        self.position = 8;
        self.last_taps = Some(make(30.0)?.reshape(&[1, 6, 5])?);
        let ctx = self.commit_path(2, &[0, 1, 4, 5])?;
        assert_eq!(self.position, 6);
        let kv = self.kv[0].as_ref().unwrap();
        let expected = vec![0., 1., 2., 3., 6., 7., 8., 9., 10., 11., 14., 15.];
        assert_eq!(kv.keys.slice_axis(2, 0, 6)?.to_f32_vec()?, expected);
        assert_eq!(
            kv.values.neg()?.slice_axis(2, 0, 6)?.to_f32_vec()?,
            expected
        );
        assert_eq!(
            ctx.to_f32_vec()?,
            (0..10).chain(20..30).map(|i| i as f32).collect::<Vec<_>>()
        );
        self.reset();
        assert!(self.last_taps.is_none());
        assert_eq!(self.position, 0);
        Ok(())
    }

    // Copy full layers in storage order. The check below indexes their bytes
    // on the CPU, independent of the gather and slice_update operators.
    pub(super) fn cache_bytes(&self) -> Result<Vec<u8>> {
        let arrays: Vec<_> = self
            .kv
            .iter()
            .flat_map(|slot| {
                let kv = slot.as_ref().unwrap();
                [&kv.keys, &kv.values]
            })
            .collect();
        assert_eq!(arrays.len(), 2 * self.config.layers);
        Array::concat(&arrays, 0)?.to_bytes()
    }

    pub(super) fn check_commit(
        &self,
        start: usize,
        rows: &[usize],
        prefix: &[u8],
        physical: &[u8],
        taps: &Array,
    ) -> Result<()> {
        let live = self.cache_bytes()?;
        let row = self.config.head_dim * 2; // BF16
        let head = self.capacity * row;
        assert_eq!(
            live.len(),
            head * self.config.kv_heads * self.config.layers * 2
        );
        assert_eq!(live.len(), prefix.len());
        assert_eq!(live.len(), physical.len());
        assert_eq!(self.position, start + rows.len());
        for base in (0..live.len()).step_by(head) {
            let dst = base + start * row;
            assert!(live[base..dst] == prefix[base..dst]);
            for (i, &r) in rows.iter().enumerate() {
                assert!(
                    live[dst + i * row..dst + (i + 1) * row]
                        == physical[dst + r * row..dst + (r + 1) * row]
                );
            }
        }
        let all = taps.to_bytes()?;
        let selected = self.last_taps.as_ref().unwrap().to_bytes()?;
        let width = TAP_LAYERS.len() * self.config.hidden * 2;
        assert_eq!(selected.len(), rows.len() * width);
        for (i, &r) in rows.iter().enumerate() {
            assert!(selected[i * width..(i + 1) * width] == all[r * width..(r + 1) * width]);
        }
        Ok(())
    }
}

#[cfg(test)]
mod shortlist_tree_tests {
    use super::*;

    #[test]
    fn branch_positions_and_visibility() {
        // Two siblings of row 2 diverge from the contiguous spine.
        let parents = [0, 0, 1, 2, 1, 4, 1];
        let depths = tree_depths(&parents).unwrap();
        assert_eq!(depths, [0, 1, 2, 3, 2, 3, 2]);
        let start = 3;
        let visible = |window| {
            tree_mask(start, &parents, &depths, window)
                .chunks_exact(start + parents.len())
                .map(|row| {
                    row.iter()
                        .enumerate()
                        .filter_map(|(k, &v)| (v != 0).then_some(k))
                        .collect::<Vec<_>>()
                })
                .collect::<Vec<_>>()
        };
        assert_eq!(
            visible(MAX_CONTEXT),
            vec![
                vec![0, 1, 2, 3],
                vec![0, 1, 2, 3, 4],
                vec![0, 1, 2, 3, 4, 5],
                vec![0, 1, 2, 3, 4, 5, 6],
                vec![0, 1, 2, 3, 4, 7],
                vec![0, 1, 2, 3, 4, 7, 8],
                vec![0, 1, 2, 3, 4, 9],
            ]
        );
        assert_eq!(
            visible(3),
            vec![
                vec![1, 2, 3],
                vec![2, 3, 4],
                vec![3, 4, 5],
                vec![4, 5, 6],
                vec![3, 4, 7],
                vec![4, 7, 8],
                vec![3, 4, 9],
            ]
        );
        assert!(tree_depths(&[0, 1]).is_err());
        assert!(tree_depths(&[0; 17]).is_err());
    }
}
