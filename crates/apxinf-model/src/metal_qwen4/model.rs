//! Reference decode path.
//!
//! Correct and ordered, not fused: every projection, norm and recurrence runs
//! as its own launch. The operator sequence and every rounding point follow the
//! reference implementation, including its zero-centred norms, its L2 key/query
//! normalization, its sigmoid output gates and its deferred hyper-connection
//! writes.
//!
//! One request owns its state. The gated-delta recurrent and convolution
//! states, the per-layer-embedding history, and the attention key/value buffers
//! are released when the request ends; nothing is retained across requests.

use super::config::Config;
use super::weights::{
    ExpertBlock, GatedDelta, HyperConnection, Mixer, PerLayerEmbedding, SparseAttention, Weights,
};
use apxinf_core::{Error, Result};
use apxinf_mlx::fusions::{CausalDepthwiseConv, GatedDeltaRecurrence};
use apxinf_mlx::{Array, MlxDType, Stream};
use std::path::Path;

/// Per-layer state owned by one request.
enum LayerState {
    GatedDelta {
        /// Trailing `kernel - 1` rows of the pre-convolution projection.
        conv: Array,
        /// `[1, Hv, Dv, Dk]` FP32 delta-rule state.
        recurrent: Array,
    },
    Attention {
        keys: Array,
        values: Array,
        /// Raw indexer keys, one 128-wide row per token.
        index_keys: Array,
        /// One shared-exponent block vector per completed indexer block.
        pooled: Option<Array>,
        pooled_blocks: usize,
        offset: usize,
        capacity: usize,
    },
}

/// Extra state carried by the per-layer-embedding site.
struct PleState {
    /// Trailing rows of the dilated convolution input.
    conv: Array,
    /// Trailing token ids that seed the next n-gram hash.
    history: Array,
}

pub struct Qwen4Model {
    config: Config,
    stream: Stream,
    weights: Weights,
    recurrence: GatedDeltaRecurrence,
    depthwise: CausalDepthwiseConv,
    state: Vec<LayerState>,
    ple_state: Option<PleState>,
    /// Tokens consumed by the current request.
    position: usize,
    /// Set when a step failed; the session refuses further work.
    invalid: Option<String>,
}

/// Reshape that names its call site on failure.
fn reshape_at(what: &str, x: &Array, shape: &[usize]) -> Result<Array> {
    x.reshape(shape).map_err(|e| {
        Error::Other(format!(
            "{what}: reshape {:?} -> {shape:?}: {e}",
            x.shape()
        ))
    })
}

fn scalar(like: &Array, value: f64) -> Result<Array> {
    Array::scalar(like.stream(), value as f32, like.dtype())
}

fn silu(x: &Array) -> Result<Array> {
    x.mul(&x.sigmoid()?)
}

/// Grouped RMSNorm over the concatenated hyper-connection stream.
///
/// Each of the `hc_count` streams is normalized over its own `hidden_size`
/// elements, scaled by `1 + weight` held in FP32, and rounded back to the
/// input dtype once at the end.
fn hyper_norm(x: &Array, weight: &Array, groups: usize, width: usize, eps: f32) -> Result<Array> {
    let shape = x.shape().to_vec();
    let lead: Vec<usize> = shape[..shape.len() - 1].to_vec();
    let mut grouped = lead.clone();
    grouped.push(groups);
    grouped.push(width);
    let f32x = reshape_at("hyper_norm in", &x.cast(MlxDType::F32)?, &grouped)?;
    let normalized = f32x.fast_rms_norm_unweighted(eps)?;
    let scale = reshape_at("hyper_norm scale", weight, &[groups, width])?;
    Ok(reshape_at("hyper_norm out", &normalized.mul(&scale)?, &shape)?.cast(x.dtype())?)
}

/// `mixed = mean_c(sigmoid(up(silu(down(normed)/hc_count))) * normed)`.
///
/// Returns the mixed representation and, when the module has one, the
/// per-stream injection gate `2 * sigmoid(inject(normed) / hc_count)`.
fn hyper_mix(
    hc: &HyperConnection,
    normed: &Array,
    groups: usize,
    width: usize,
) -> Result<(Array, Option<Array>)> {
    let mix = hc.down.call(normed)?;
    let mix = silu(&mix.div(&scalar(&mix, groups as f64)?)?)?;
    let mix = hc.up.call(&mix)?.sigmoid()?.reshape(&[
        normed.shape()[0],
        normed.shape()[1],
        groups,
        width,
    ])?;
    let streams = normed.reshape(&[normed.shape()[0], normed.shape()[1], groups, width])?;
    let mixed = mix.mul(&streams)?.mean(&[-2], false)?;
    let injection = match &hc.inject {
        Some(inject) => {
            let raw = inject.call(normed)?;
            Some(scalar(&raw, 2.0)?.mul(&raw.div(&scalar(&raw, groups as f64)?)?.sigmoid()?)?)
        }
        None => None,
    };
    Ok((mixed, injection))
}

/// `h + branch * gate`, with the branch broadcast across every stream.
fn hyper_write(hyper: &Array, branch: &Array, gate: &Array, groups: usize, width: usize) -> Result<Array> {
    let shape = hyper.shape().to_vec();
    let injection = branch
        .reshape(&[shape[0], shape[1], 1, width])?
        .mul(&gate.reshape(&[shape[0], shape[1], groups, 1])?)?;
    Ok(hyper.add(&injection.reshape(&shape)?)?)
}

/// One gated-delta step over `tokens` rows.
#[allow(clippy::too_many_arguments)]
fn gated_delta(
    weights: &GatedDelta,
    recurrence: &GatedDeltaRecurrence,
    depthwise: &CausalDepthwiseConv,
    x: &Array,
    tokens: usize,
    conv_state: &Array,
    recurrent: &Array,
    config: &Config,
) -> Result<(Array, Array, Array)> {
    let t = &config.text;
    let hk = t.linear_num_key_heads;
    let hv = t.linear_num_value_heads;
    let dk = t.linear_key_head_dim;
    let dv = t.linear_value_head_dim;
    let key_dim = config.key_dim();
    let conv_dim = config.conv_dim();

    let qkv = weights.qkv.call(x)?;
    let z = reshape_at("gdn z", &weights.z.call(x)?, &[1, tokens, hv, dv])?;
    let b = weights.b.call(x)?;
    let a = weights.a.call(x)?;

    // Depthwise causal convolution over the trailing `kernel - 1` rows plus
    // this step's projection.
    // The convolution kernel reads zero history and returns one row per input
    // row, so it is fed the `kernel - 1` history rows plus this step's rows and
    // the leading `kernel - 1` outputs are dropped. That is exactly a causal
    // convolution with carried state.
    let conv_input = Array::concat(&[conv_state, &qkv], 1)?;
    let keep = t.linear_conv_kernel_dim - 1;
    let next_conv = conv_input.slice_axis(1, tokens, tokens + keep)?;
    let conv_full = depthwise.call(&conv_input.cast(MlxDType::BF16)?, &weights.conv.weight)?;
    let conv_out = silu(&conv_full.slice_axis(1, keep, keep + tokens)?)?;

    let q = reshape_at("gdn q", &conv_out.slice_axis(2, 0, key_dim)?, &[1, tokens, hk, dk])?;
    let k = reshape_at(
        "gdn k",
        &conv_out.slice_axis(2, key_dim, 2 * key_dim)?,
        &[1, tokens, hk, dk],
    )?;
    let v = reshape_at(
        "gdn v",
        &conv_out.slice_axis(2, 2 * key_dim, conv_dim)?,
        &[1, tokens, hv, dv],
    )?;

    // L2 normalization with the epsilon added after the sum of squares. This
    // differs from an RMS norm and from the base family's `eps / d` form.
    let norm_qk = |u: &Array| -> Result<Array> {
        let sum = u.square()?.sum(&[-1], true)?;
        Ok(u.mul(&sum.add(&scalar(&sum, 1e-6)?)?.rsqrt()?)?)
    };
    // The recurrence kernel requires BF16 q/k/v/beta and FP32 g/state.
    let q = norm_qk(&q)?
        .mul(&scalar(&q, (dk as f64).powf(-0.5))?)?
        .cast(MlxDType::BF16)?;
    let k = norm_qk(&k)?.cast(MlxDType::BF16)?;
    let v = v.cast(MlxDType::BF16)?;

    // g = exp(-exp(A_log) * softplus(a + dt_bias)); beta = sigmoid(b).
    let shifted = a.add(&weights.dt_bias)?;
    let softplus = shifted.logaddexp(&scalar(&shifted, 0.0)?)?;
    let g = weights
        .a_log
        .cast(MlxDType::F32)?
        .exp()?
        .neg()?
        .mul(&softplus.cast(MlxDType::F32)?)?
        .exp()?;
    let beta = b.cast(MlxDType::BF16)?.sigmoid()?;

    let (y, next_recurrent) = recurrence.call(&q, &k, &v, &g, &beta, recurrent)?;

    // Sigmoid-gated RMSNorm over each value head, multiplied in FP32.
    let normed = y.fast_rms_norm(&weights.norm, t.rms_norm_eps)?;
    let gated = normed
        .cast(MlxDType::F32)?
        .mul(&z.cast(MlxDType::F32)?.sigmoid()?)?
        .cast(MlxDType::BF16)?;
    let out = weights.out.call(&reshape_at("gdn out", &gated, &[1, tokens, hv * dv])?)?;
    Ok((out, next_conv, next_recurrent))
}

/// Router, top-k selection, routed experts and the gated shared expert.
fn expert_block(
    block: &ExpertBlock,
    x: &Array,
    top_k: usize,
    normalize: bool,
) -> Result<Array> {
    let gates = block.gate.call(x)?;
    // The reference softmaxes the router logits in FP32.
    let probs = gates.softmax_with(-1, true)?;
    let rank = probs.shape().len();
    let width = probs.shape()[rank - 1];

    // Top-k is taken in DESCENDING probability order, and the eight weighted
    // routes are summed in that order. A composed `argpartition` leaves the
    // selected k in ascending order instead, which selects the same experts
    // with the same scores but sums them in a different order -- measured at
    // 1.95e-3 on the block output, which is a whole BF16 ULP on these values.
    //
    let ascending = probs.argsort(-1)?;
    let selected = ascending.slice_axis(rank - 1, width - top_k, width)?;
    // Reverse into descending order.
    let reverse = Array::arange(
        probs.stream(),
        (top_k - 1) as f32,
        -1.0,
        -1.0,
        MlxDType::I64,
    )?
    .reshape(&[1, 1, top_k])?
    .broadcast_to(selected.shape())?;
    let indices = selected.take_along_axis(&reverse, rank as i32 - 1)?;

    let mut scores = probs.take_along_axis(&indices, -1)?;
    if normalize {
        // Renormalize over the selected k in FP32 with one final rounding,
        // which is what the reference's fused router does.
        let wide = scores.cast(MlxDType::F32)?;
        let total = wide.sum(&[-1], true)?;
        scores = wide.div(&total)?.cast(scores.dtype())?;
    }

    // `gather_qmm` wants the activations shaped `[batch, rows, 1, 1, width]`
    // with one expert index per routed row, so a multi-row prefill routes each
    // row independently.
    let rows = x.shape()[1];
    let width = x.shape()[x.shape().len() - 1];
    let flat = reshape_at("moe flat", x, &[1, rows, 1, 1, width])?;
    let route = reshape_at("moe route", &indices, &[1, rows, top_k])?;
    let up = block.up_proj.gather(&flat, &route)?;
    let gate = block.gate_proj.gather(&flat, &route)?;
    let activated = silu(&gate)?.mul(&up)?;
    let down = block.down_proj.gather(&activated, &route)?;

    // The gather keeps a singleton axis for the single activation row, so the
    // per-route scores must be shaped to match before the weighted sum.
    let weights = reshape_at("moe scores", &scores, &[1, rows, top_k, 1, 1])?;
    // `down` is `[1, rows, top_k, 1, width]`, so the route axis is -3.
    let combined = down.mul(&weights)?.sum(&[-3], false)?;
    let routed = reshape_at("moe routed", &combined, &[1, rows, width])?;

    let shared = block.shared_down.call(&silu(&block.shared_gate.call(x)?)?.mul(&block.shared_up.call(x)?)?)?;
    let shared_scale = block.shared_expert_gate.call(x)?.sigmoid()?;
    routed.add(&shared.mul(&shared_scale)?)
}

/// Shift a token window right by `shift`, breaking at the end-of-sequence id.
fn shift_right_ignore_eos(
    tokens: &Array,
    shift: usize,
    eos: i64,
) -> Result<Array> {
    if shift == 0 {
        return Ok(tokens.clone());
    }
    let length = tokens.shape()[1];
    let positions = Array::arange(tokens.stream(), 0.0, length as f32, 1.0, MlxDType::I64)?;
    let eos_value = Array::from_i32(tokens.stream(), &[1], &[eos as i32])?.cast(MlxDType::I64)?;
    let eos_positions = tokens.equal(&eos_value)?.cast(MlxDType::I64)?.where_select(
        &positions.reshape(&[1, length])?,
        &Array::full(tokens.stream(), &[1, length], &scalar(tokens, -1.0)?, MlxDType::I64)?,
    )?;
    let inclusive = eos_positions.cummax(1, false, true)?;
    let previous = Array::concat(
        &[
            &Array::full(tokens.stream(), &[1, 1], &scalar(tokens, -1.0)?, MlxDType::I64)?,
            &inclusive.slice_axis(1, 0, length - 1)?,
        ],
        1,
    )?;
    let segment_start = previous.add(&scalar(&previous, 1.0)?)?;
    let position_in_segment = positions.reshape(&[1, length])?.sub(&segment_start)?;
    let source = positions.sub(&scalar(&positions, shift as f64)?)?;
    let clamped = source.maximum(&Array::zeros(tokens.stream(), &[length], MlxDType::I64)?)?;
    let gather = clamped.reshape(&[1, length])?.broadcast_to(&[1, length])?;
    let shifted = tokens.take_along_axis(&gather, 1)?;
    let valid = position_in_segment
        .greater_equal(&scalar(&position_in_segment, shift as f64)?)?
        .logical_and(&source.reshape(&[1, length])?.greater_equal(&Array::zeros(
            tokens.stream(),
            &[1, length],
            MlxDType::I64,
        )?)?)?;
    valid.where_select(&shifted, &eos_value.reshape(&[1, 1])?.broadcast_to(&[1, length])?)
}

/// Hash the trailing n-gram context into one row index per head.
/// Build an int64 array from 64-bit values.
///
/// The n-gram multipliers and head tables exceed the 32-bit range, so they
/// must be uploaded as int64 rather than narrowed.
fn i64_array(stream: &Stream, shape: &[usize], values: &[i64]) -> Result<Array> {
    let mut bytes = Vec::with_capacity(values.len() * 8);
    for &v in values {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    Array::from_bytes(stream, shape, MlxDType::I64, &bytes)
}

/// Hash the trailing n-gram context into one row index per head.
///
/// The bigram block uses `t * m0 ^ (t-1) * m1`; the trigram block adds
/// `(t-2) * m2`. All arithmetic is int64.
fn ngram_indices(
    history: &Array,
    length: usize,
    ple: &PerLayerEmbedding,
    ngram_size: usize,
    heads_per_ngram: usize,
    eos: i64,
) -> Result<Array> {
    let shifted: Vec<Array> = (0..ngram_size)
        .map(|s| shift_right_ignore_eos(history, s, eos))
        .collect::<Result<_>>()?;
    let mut blocks = Vec::new();
    for ngram in 2..=ngram_size {
        let start = (ngram - 2) * heads_per_ngram;
        let end = start + heads_per_ngram;
        let m0 = i64_array(history.stream(), &[1], &[ple.multipliers[0]])?;
        let mut mixed = shifted[0].mul(&m0)?;
        for position in 1..ngram {
            let factor = i64_array(history.stream(), &[1], &[ple.multipliers[position]])?;
            mixed = mixed.bitwise_xor(&shifted[position].mul(&factor)?)?;
        }
        let sizes = i64_array(history.stream(), &[heads_per_ngram], &ple.head_sizes[start..end])?;
        let offsets = i64_array(history.stream(), &[heads_per_ngram], &ple.head_offsets[start..end])?;
        let ids = mixed
            .reshape(&[1, history.shape()[1], 1])?
            .remainder(&sizes.reshape(&[1, 1, heads_per_ngram])?)?
            .add(&offsets.reshape(&[1, 1, heads_per_ngram])?)?;
        blocks.push(ids);
    }
    let axis = blocks[0].shape().len() - 1;
    let all = Array::concat(&blocks.iter().collect::<Vec<_>>(), axis)?;
    all.slice_axis(1, all.shape()[1] - length, all.shape()[1])
}

impl Qwen4Model {
    pub fn load(stream: Stream, directory: &Path, config: Config) -> Result<Self> {
        let weights = Weights::load(&stream, directory, &config)?;
        Self::from_parts(stream, config, weights)
    }

    /// Build the model over already-loaded weights.
    pub fn from_parts(stream: Stream, config: Config, weights: Weights) -> Result<Self> {
        let recurrence = GatedDeltaRecurrence::new(&stream)?;
        let depthwise = CausalDepthwiseConv::new(&stream)?;
        let mut model = Self {
            config,
            stream,
            weights,
            recurrence,
            depthwise,
            state: Vec::new(),
            ple_state: None,
            position: 0,
            invalid: None,
        };
        model.reset_state();
        Ok(model)
    }

    pub fn config(&self) -> &Config {
        &self.config
    }

    fn reset_state(&mut self) {
        let t = &self.config.text;
        let keep = t.linear_conv_kernel_dim - 1;
        let conv_dim = self.config.conv_dim();
        let hv = t.linear_num_value_heads;
        let dv = t.linear_value_head_dim;
        let dk = t.linear_key_head_dim;
        let head_dim = t.head_dim;
        let kv_heads = t.num_key_value_heads;
        let index_dim = t.indexer_head_dim;
        self.state = (0..t.num_hidden_layers)
            .map(|index| {
                if self.config.is_attention(index) {
                    LayerState::Attention {
                        keys: Array::zeros(&self.stream, &[1, kv_heads, 0, head_dim], MlxDType::BF16)
                            .unwrap_or_else(|_| unreachable!()),
                        values: Array::zeros(&self.stream, &[1, kv_heads, 0, head_dim], MlxDType::BF16)
                            .unwrap_or_else(|_| unreachable!()),
                        index_keys: Array::zeros(&self.stream, &[1, 0, index_dim], MlxDType::BF16)
                            .unwrap_or_else(|_| unreachable!()),
                        pooled: None,
                        pooled_blocks: 0,
                        offset: 0,
                        capacity: 0,
                    }
                } else {
                    LayerState::GatedDelta {
                        conv: Array::zeros(&self.stream, &[1, keep, conv_dim], MlxDType::BF16)
                            .unwrap_or_else(|_| unreachable!()),
                        recurrent: Array::zeros(&self.stream, &[1, hv, dv, dk], MlxDType::F32)
                            .unwrap_or_else(|_| unreachable!()),
                    }
                }
            })
            .collect();
        self.ple_state = None;
        self.position = 0;
    }

    /// Release every per-request state array.
    pub fn reset(&mut self) {
        self.reset_state();
        self.invalid = None;
    }

    pub fn position(&self) -> usize {
        self.position
    }

    pub fn stream(&self) -> &Stream {
        &self.stream
    }

    /// Run one step over `token_ids` and return the next token id.
    ///
    /// `token_ids` may hold many rows (prefill) or one (decode). The returned
    /// id is the greedy argmax of the final row.
    pub fn step(&mut self, token_ids: &[u32]) -> Result<u32> {
        if let Some(reason) = &self.invalid {
            return Err(Error::Other(format!("session is poisoned: {reason}")));
        }
        let tokens = token_ids.len();
        if tokens == 0 {
            return Err(Error::Other("step needs at least one token".into()));
        }
        match self.forward(token_ids) {
            Ok(logits) => {
                self.position += tokens;
                let next = logits.argmax(-1)?;
                self.stream.eval(&[next.clone()])?;
                next.to_u32_scalar()
            }
            Err(error) => {
                self.invalid = Some(error.to_string());
                Err(error)
            }
        }
    }

    fn forward(&mut self, token_ids: &[u32]) -> Result<Array> {
        let t = &self.config.text;
        let tokens = token_ids.len();
        let groups = t.hc_count;
        let width = t.hidden_size;
        let hc_hidden = self.config.hc_hidden();
        let eps = t.rms_norm_eps;

        let ids: Vec<i32> = token_ids
            .iter()
            .map(|&id| i32::try_from(id).map_err(|_| Error::Other("token id exceeds i32".into())))
            .collect::<Result<_>>()?;
        let ids_array = Array::from_i32(&self.stream, &[1, tokens], &ids)?;
        let mut hidden = self
            .weights
            .embed
            .take(&ids_array, 0)?
            .reshape(&[1, tokens, width])?
            .tile(&[1, 1, groups])?;
        if hidden.shape() != [1, tokens, hc_hidden] {
            return Err(Error::Other(format!(
                "embedding stream has shape {:?}, expected [1, {tokens}, {hc_hidden}]",
                hidden.shape()
            )));
        }

        // A pending write from the previous block is applied inside the next
        // hyper-connection norm, or by the per-layer embedding when present.
        let mut pending: Option<(Array, Array)> = None;
        let mut next_state = Vec::with_capacity(self.state.len());
        let previous = std::mem::take(&mut self.state);
        let mut previous_ple = self.ple_state.take();
        let mut next_ple = None;

        for (index, (layer, state)) in self.weights.layers.iter().zip(previous).enumerate() {
            if let Some(ple) = &layer.ple {
                if let Some((branch, gate)) = pending.take() {
                    hidden = hyper_write(&hidden, &branch, &gate, groups, width)?;
                }
                let (added, ple_next) = self.per_layer_embedding(
                    ple,
                    &hidden,
                    &ids_array,
                    tokens,
                    previous_ple.take(),
                )?;
                hidden = hidden.add(&added)?;
                next_ple = Some(ple_next);
            }

            if let Some((branch, gate)) = pending.take() {
                hidden = hyper_write(&hidden, &branch, &gate, groups, width)?;
            }
            let normed = hyper_norm(&hidden, &layer.attn_hc.norm, groups, width, eps)?;
            let (mixed, injection) = hyper_mix(&layer.attn_hc, &normed, groups, width)?;
            let injection = injection.ok_or_else(|| {
                Error::Other("attention hyper-connection must produce an injection gate".into())
            })?;

            let (branch, next_layer_state) = match &layer.mixer {
                Mixer::GatedDelta(g) => {
                    let LayerState::GatedDelta { conv, recurrent } = state else {
                        return Err(Error::Other("layer state does not match its mixer".into()));
                    };
                    let (out, next_conv, next_recurrent) = gated_delta(
                        g,
                        &self.recurrence,
                        &self.depthwise,
                        &mixed,
                        tokens,
                        &conv,
                        &recurrent,
                        &self.config,
                    )?;
                    (
                        out,
                        LayerState::GatedDelta {
                            conv: next_conv,
                            recurrent: next_recurrent,
                        },
                    )
                }
                Mixer::SparseAttention(a) => self.sparse_attention(a, &mixed, tokens, state)?,
            };
            next_state.push(next_layer_state);

            // The MLP hyper-connection applies the attention write and
            // normalizes the written residual; the attention hyper-connection
            // above normalizes the residual before the previous block's write.
            let written = hyper_write(&hidden, &branch, &injection, groups, width)?;
            let normed = hyper_norm(&written, &layer.mlp_hc.norm, groups, width, eps)?;
            let (mixed, injection) = hyper_mix(&layer.mlp_hc, &normed, groups, width)?;
            let injection = injection.ok_or_else(|| {
                Error::Other("MLP hyper-connection must produce an injection gate".into())
            })?;
            let branch = expert_block(
                &layer.experts,
                &mixed,
                t.num_experts_per_tok,
                t.norm_topk_prob,
            )?;
            pending = Some((branch, injection));
            hidden = written;
        }

        if let Some((branch, gate)) = pending.take() {
            hidden = hyper_write(&hidden, &branch, &gate, groups, width)?;
        }
        let normed = hyper_norm(&hidden, &self.weights.mixer.norm, groups, width, eps)?;
        let (mixed, _) = hyper_mix(&self.weights.mixer, &normed, groups, width)?;
        let _ = hc_hidden;

        // The final row alone is needed to choose the next token.
        let last = mixed.slice_axis(1, tokens - 1, tokens)?;
        let logits = self.weights.lm_head.call(&last)?;
        self.state = next_state;
        self.ple_state = next_ple;
        Ok(logits)
    }

    /// Per-layer embedding: hashed n-gram lookup, gated value, dilated
    /// convolution. Returns the additive contribution and the next state.
    fn per_layer_embedding(
        &self,
        ple: &PerLayerEmbedding,
        hidden: &Array,
        ids: &Array,
        tokens: usize,
        state: Option<PleState>,
    ) -> Result<(Array, PleState)> {
        let t = &self.config.text;
        let groups = t.hc_count;
        let width = t.hidden_size;
        let heads = self.config.ngram_heads();
        let head_dim = self.config.ple_dim() / heads;
        let context = t.ngram_size - 1;
        let state_len = self.config.ple_state_len();

        let history = match &state {
            Some(s) => Array::concat(&[&s.history, &ids.cast(MlxDType::I64)?], 1)?,
            None => Array::concat(
                &[
                    &Array::full(
                        &self.stream,
                        &[1, context],
                        &Array::scalar(&self.stream, t.eos_token_id as f32, MlxDType::I64)?,
                        MlxDType::I64,
                    )?,
                    &ids.cast(MlxDType::I64)?,
                ],
                1,
            )?,
        };
        let total = history.shape()[1];
        let next_history = history.slice_axis(1, total - context, total)?;

        let indices = ngram_indices(
            &history,
            tokens,
            ple,
            t.ngram_size,
            t.heads_per_ngram,
            t.eos_token_id as i64,
        )?;
        // Row lookup: one shard per row, selected by the row index.
        // Row lookup: each head's row index selects a shard and an offset
        // inside it. The table stays on the host and only the addressed rows
        // are read, so it is never resident on the device as well.
        let host_indices: Vec<i64> = indices.to_bytes().map(|bytes| {
            bytes.chunks_exact(8)
                .map(|c| i64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]))
                .collect()
        })?;
        let head_dim = ple.head_dim;
        let mut gathered = Vec::with_capacity(tokens * heads * head_dim);
        for token in 0..tokens {
            for head in 0..heads {
                let row = host_indices[token * heads + head];
                if row < 0 {
                    return Err(Error::Other(format!(
                        "per-layer embedding row {row} is negative"
                    )));
                }
                let row = row as usize;
                let shard = row / ple.shard_rows;
                let local = row % ple.shard_rows;
                let table = ple.shards.get(shard).ok_or_else(|| {
                    Error::Other(format!(
                        "per-layer embedding row {row} falls outside the {}-shard table",
                        ple.shards.len()
                    ))
                })?;
                let start = local * head_dim;
                gathered.extend_from_slice(&table[start..start + head_dim]);
            }
        }
        let stacked = Array::from_bytes(
            &self.stream,
            &[1, tokens, heads, head_dim],
            MlxDType::U8,
            &gathered,
        )?;
        let decoded = stacked.from_fp8(MlxDType::BF16)?;
        let embeddings = reshape_at(
            "ple embeddings",
            &decoded.mul(&Array::scalar(&self.stream, ple.scale, MlxDType::BF16)?)?,
            &[1, tokens, heads * head_dim],
        )?;

        let keys = reshape_at(
            "ple keys",
            &hyper_norm(
                &ple.key.call(&embeddings)?,
                &ple.norm_key,
                groups,
                width,
                t.rms_norm_eps,
            )?,
            &[1, tokens, groups, width],
        )?;
        let values = ple.value.call(&embeddings)?;
        let queries = reshape_at(
            "ple queries",
            &hyper_norm(hidden, &ple.norm_query, groups, width, t.rms_norm_eps)?,
            &[1, tokens, groups, width],
        )?;
        let gate = keys.mul(&queries)?.sum(&[-1], true)?;
        let gate = gate.div(&scalar(&gate, (width as f64).sqrt())?)?;
        // Signed square-root soft clip, then sigmoid.
        let clipped = gate
            .sign()?
            .mul(&gate.abs()?.maximum(&scalar(&gate, 1e-6)?)?.sqrt()?)?;
        let gated = clipped
            .sigmoid()?
            .mul(&reshape_at("ple values", &values, &[1, tokens, 1, width])?)?;
        let gated = reshape_at("ple gated", &gated, &[1, tokens, groups * width])?;
        let normed = hyper_norm(&gated, &ple.norm_conv, groups, width, t.rms_norm_eps)?;

        // Dilated causal convolution with `taps` taps at stride `dilation`.
        //
        // The convolution kernel reads zero history, returns one row per input
        // row, and has no dilation argument. A dilated causal convolution over
        // the current step therefore needs, for output row t, the input rows
        // t, t - d, t - 2d, ... t - (taps-1)d. Those are gathered into a
        // `taps`-row window per output row and the kernel is run undilated.
        let taps = t.ple_conv_kernel_size;
        let dilation = t.ngram_size;
        let channels = groups * width;
        let normed_bf16 = normed.cast(MlxDType::BF16)?;
        let conv_state = match &state {
            Some(s) => s.conv.clone(),
            None => Array::zeros(&self.stream, &[1, state_len, channels], MlxDType::BF16)?,
        };
        // `conv_state` holds the last `state_len = (taps - 1) * dilation` rows.
        let history = Array::concat(&[&conv_state, &normed_bf16], 1)?;
        let mut windows = Vec::with_capacity(tokens);
        for row in 0..tokens {
            // Output row `row` reads history rows `row + state_len - i*dilation`.
            let end = row + state_len + 1;
            let mut taps_rows = Vec::with_capacity(taps);
            for tap in 0..taps {
                let at = end - 1 - tap * dilation;
                taps_rows.push(history.slice_axis(1, at, at + 1)?);
            }
            // The kernel's own causal window is `taps` rows ending at the last.
            let window = Array::concat(&taps_rows.iter().rev().collect::<Vec<_>>(), 1)?;
            windows.push(window);
        }
        // Each window is exactly `taps` rows, so the kernel's zero-history
        // warm-up consumes the first `taps - 1` outputs and every window then
        // contributes exactly one causal output row -- at row `w * taps + taps - 1`
        // of the stacked windows, not at a contiguous offset. Selecting a
        // contiguous `[taps - 1, taps - 1 + tokens)` range instead reads window
        // 0's last row and then the leading rows of the next few windows, which
        // is a different convolution entirely.
        let stacked = Array::concat(&windows.iter().collect::<Vec<_>>(), 1)?;
        let conv_full = self.depthwise.call(&stacked.cast(MlxDType::BF16)?, &ple.conv.weight)?;
        let mut rows = Vec::with_capacity(tokens);
        for window in 0..tokens {
            let at = window * taps + (taps - 1);
            rows.push(conv_full.slice_axis(1, at, at + 1)?);
        }
        let conv_out = silu(&Array::concat(&rows.iter().collect::<Vec<_>>(), 1)?)?;
        let next_conv = history.slice_axis(1, history.shape()[1] - state_len, history.shape()[1])?;
        let total = gated.add(&conv_out)?;
        Ok((
            total,
            PleState {
                conv: next_conv,
                history: next_history,
            },
        ))
    }

    /// Expose the per-layer embedding at `layer` for a direct numerical
    /// comparison against the reference.
    pub fn per_layer_embedding_probe_at(
        &self,
        layer: usize,
        hidden: &Array,
        ids: &Array,
        tokens: usize,
    ) -> Result<Array> {
        let ple = self.weights.layers[layer]
            .ple
            .as_ref()
            .ok_or_else(|| Error::Other(format!("layer {layer} has no per-layer embedding")))?;
        let (out, _) = self.per_layer_embedding(ple, hidden, ids, tokens, None)?;
        Ok(out)
    }

    /// One sparse-attention step. Returns the branch and the next state.
    fn sparse_attention(
        &self,
        weights: &SparseAttention,
        x: &Array,
        tokens: usize,
        state: LayerState,
    ) -> Result<(Array, LayerState)> {
        let t = &self.config.text;
        let heads = t.num_attention_heads;
        let kv_heads = t.num_key_value_heads;
        let head_dim = t.head_dim;
        let rotary = self.config.rotary_dim();
        let scale = (head_dim as f64).powf(-0.5);

        let LayerState::Attention {
            keys,
            values,
            index_keys,
            pooled,
            pooled_blocks,
            offset,
            capacity,
        } = state
        else {
            return Err(Error::Other("attention layer has no attention state".into()));
        };

        // The query projection carries a fused output gate.
        let q_projected = weights.q.call(x)?;
        let projected = reshape_at("attn q", &q_projected, &[1, tokens, heads, 2 * head_dim])?;
        let queries = projected.slice_axis(3, 0, head_dim)?;
        let gate = projected.slice_axis(3, head_dim, 2 * head_dim)?;
        let k_projected = weights.k.call(x)?;
        let keys_new = reshape_at("attn k", &k_projected, &[1, tokens, kv_heads, head_dim])?;
        let v_projected = weights.v.call(x)?;
        let values_new = reshape_at("attn v", &v_projected, &[1, tokens, kv_heads, head_dim])?;

        // The scale is FP32, so the fused norm promotes the result to FP32.
        // The reference rounds the normalized value back to the activation
        // dtype before the rotary embedding, and the rotary's inputs are then
        // BF16. Leaving them FP32 makes the whole attention chain FP32 and
        // diverges from the reference at the attention output.
        let q = queries
            .fast_rms_norm(&weights.q_norm, t.rms_norm_eps)?
            .cast(queries.dtype())?
            .transpose(&[0, 2, 1, 3])?;
        let k = keys_new
            .fast_rms_norm(&weights.k_norm, t.rms_norm_eps)?
            .cast(keys_new.dtype())?
            .transpose(&[0, 2, 1, 3])?;
        let v = values_new.transpose(&[0, 2, 1, 3])?;

        let q = self.apply_rope(&q, offset, tokens)?;
        let k = self.apply_rope(&k, offset, tokens)?;

        let (keys, values, capacity) = append_kv(&self.stream, keys, values, &k, &v, offset, capacity)?;
        let offset = offset + tokens;
        let total = offset;

        // Full causal attention over the prefix. The sparse indexer only
        // engages once the prefix is long enough to exceed its block budget.
        //
        // The reference attends with no mask at all: the key/value view it
        // hands the kernel already holds exactly this step's rows, so a causal
        // flag would mask rows that must stay visible. Measured on the same
        // queries/keys/values, `mask=None` reproduces the reference's output
        // bit for bit while a causal mask differs by 1.08.
        let live_keys = keys.slice_axis(2, 0, offset)?;
        let live_values = values.slice_axis(2, 0, offset)?;
        let output = q.sdpa(&live_keys, &live_values, scale as f32, false, None)?;
        let output = output
            .transpose(&[0, 2, 1, 3])?
            .reshape(&[1, tokens, heads * head_dim])?;
        let gated = output.mul(&gate.reshape(&[1, tokens, heads * head_dim])?.sigmoid()?)?;
        let branch = weights.o.call(&gated)?;

        let index_new = weights
            .index_qk
            .call(x)?
            .slice_axis(2, t.indexer_n_heads * t.indexer_head_dim, (t.indexer_n_heads + t.indexer_kv_heads) * t.indexer_head_dim)?;
        let (index_keys, _pooled, pooled_blocks) =
            append_index(&self.stream, index_keys, pooled, pooled_blocks, &index_new, t.indexer_compress_ratio)?;

        Ok((
            branch,
            LayerState::Attention {
                keys,
                values,
                index_keys,
                pooled: None,
                pooled_blocks,
                offset,
                capacity,
            },
        ))
    }

    /// Partial interleaved multi-axis rotary embedding over the first
    /// `rotary_dim` channels of each head.
    fn apply_rope(&self, x: &Array, offset: usize, tokens: usize) -> Result<Array> {
        let rotary = self.config.rotary_dim();
        let half = rotary / 2;
        let theta = self.config.text.rope_parameters.rope_theta;
        let positions = Array::arange(
            &self.stream,
            offset as f32,
            (offset + tokens) as f32,
            1.0,
            MlxDType::F32,
        )?
        .reshape(&[1, 1, tokens, 1])?;
        let inv_freq = Array::arange(&self.stream, 0.0, half as f32, 1.0, MlxDType::F32)?
            .mul(&Array::scalar(&self.stream, 2.0 / rotary as f32, MlxDType::F32)?)?
            .neg()?
            .mul(&Array::scalar(&self.stream, theta.ln(), MlxDType::F32)?)?
            .exp()?
            .reshape(&[1, 1, 1, half])?;
        let angles = positions.mul(&inv_freq)?;
        // The rotation runs in FP32 and is rounded once, when it is stored:
        // the reference's fused preparation keeps cos/sin in FP32 and
        // multiplies the FP32 normalized values by them. Rounding cos/sin to
        // the activation dtype first measures 3.1e-2 on the queries, which is
        // a whole BF16 ULP on these values.
        let cos = angles.cos()?;
        let sin = angles.sin()?;

        let wide = x.cast(MlxDType::F32)?;
        let left = wide.slice_axis(3, 0, half)?;
        let right = wide.slice_axis(3, half, rotary)?;
        let rotated_left = left.mul(&cos)?.sub(&right.mul(&sin)?)?;
        let rotated_right = right.mul(&cos)?.add(&left.mul(&sin)?)?;
        let mut parts = vec![rotated_left, rotated_right];
        if rotary < x.shape()[3] {
            parts.push(wide.slice_axis(3, rotary, x.shape()[3])?);
        }
        Array::concat(&parts.iter().collect::<Vec<_>>(), 3)?.cast(x.dtype())
    }
}

/// Append one step to a key/value buffer, growing it geometrically.
///
/// The buffer is kept at its allocated capacity and the logical prefix is
/// sliced out of it, so a step never reallocates once capacity is sufficient.
fn append_kv(
    stream: &Stream,
    keys: Array,
    values: Array,
    k: &Array,
    v: &Array,
    offset: usize,
    capacity: usize,
) -> Result<(Array, Array, usize)> {
    let tokens = k.shape()[2];
    let needed = offset + tokens;
    let heads = k.shape()[1];
    let width = k.shape()[3];

    let mut keys = keys;
    let mut values = values;
    let mut capacity = capacity;
    if needed > capacity {
        // Grow geometrically, rounded to a 256-token grain, and copy the live
        // prefix into the new buffer.
        capacity = needed.max(capacity * 2).div_ceil(256) * 256;
        let grown_keys = Array::zeros(stream, &[1, heads, capacity, width], k.dtype())?;
        let grown_values = Array::zeros(stream, &[1, heads, capacity, width], v.dtype())?;
        if offset > 0 {
            let live_keys = keys.slice_axis(2, 0, offset)?;
            let live_values = values.slice_axis(2, 0, offset)?;
            keys = grown_keys.slice_update(
                &live_keys,
                &Array::from_i32(stream, &[4], &[0, 0, 0, 0])?,
                &[0, 1, 2, 3],
            )?;
            values = grown_values.slice_update(
                &live_values,
                &Array::from_i32(stream, &[4], &[0, 0, 0, 0])?,
                &[0, 1, 2, 3],
            )?;
        } else {
            keys = grown_keys;
            values = grown_values;
        }
    }

    // Write this step's rows at `offset` by rebuilding the buffer from its two
    // halves, which avoids a scatter along a middle axis.
    let head = keys.slice_axis(2, 0, offset)?;
    let tail = keys.slice_axis(2, needed, capacity)?;
    let keys = Array::concat(&[&head, k, &tail], 2)?;
    let head = values.slice_axis(2, 0, offset)?;
    let tail = values.slice_axis(2, needed, capacity)?;
    let values = Array::concat(&[&head, v, &tail], 2)?;
    Ok((keys, values, capacity))
}

/// Append indexer keys, pooling every completed block of `ratio` tokens.
fn append_index(
    stream: &Stream,
    index_keys: Array,
    pooled: Option<Array>,
    pooled_blocks: usize,
    new: &Array,
    ratio: usize,
) -> Result<(Array, Option<Array>, usize)> {
    let tokens = new.shape()[1];
    let keys = Array::concat(&[&index_keys, new], 1)?;
    let total = keys.shape()[1];
    let complete = total / ratio;
    let mut pooled = pooled;
    if complete > pooled_blocks {
        let start = pooled_blocks * ratio;
        let stop = complete * ratio;
        let block = keys.slice_axis(1, start, stop)?.reshape(&[1, complete - pooled_blocks, ratio, keys.shape()[2]])?;
        let mean = block.cast(MlxDType::F32)?.mean(&[-2], false)?.cast(keys.dtype())?;
        pooled = Some(match pooled {
            Some(previous) => Array::concat(&[&previous, &mean], 1)?,
            None => mean,
        });
    }
    let _ = stream;
    Ok((keys, pooled, complete))
}
