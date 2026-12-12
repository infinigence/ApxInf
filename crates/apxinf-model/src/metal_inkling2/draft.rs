//! DSpark 3-layer MTP draft network with RNN Markov head (`mtp.safetensors`).
//!
//! Ported from EngineTailor's Inkling-2 MTP draft implementation (Apache-2.0).

use super::config::Config;
use super::weights::Inkling2Weights;
use apxinf_core::{Error, Result};
use apxinf_mlx::{
    exact_gemv::ExactGemvKernels, load_safetensors, Array, Compiled, MlxDType, QuantMode, Stream,
};
use std::{cell::RefCell, collections::HashMap, path::Path};

pub const DRAFT_FILENAME: &str = "mtp.safetensors";

/// Optional Gumbel-Max sampling parameters for coupling draft proposals with
/// exact target Gumbel-Max verify at identical `(seed, pos, token)` noise.
#[derive(Clone, Copy, Debug)]
pub struct DraftSampling {
    pub seed: u64,
    pub base_pos: u32,
    pub inv_temp: f32,
}
const DRAFT_QUANT_GROUP: i32 = 64;
const DRAFT_QUANT_BITS: i32 = 8;
const D_HEAD_GROUP: i32 = 64;
pub const RUNTIME_D_HEAD_BITS: i32 = 6;

#[derive(Clone, Debug)]
pub struct DSparkConfig {
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub intermediate_size: usize,
    pub rms_norm_eps: f32,
    pub rope_theta: f32,
    pub sliding_window: usize,
    pub block_size: usize,
    pub markov_rank: usize,
    pub target_layer_ids: Vec<usize>,
    pub vocab_size: usize,
    pub unpadded_vocab_size: usize,
    pub final_logit_softcapping: f32,
}

impl DSparkConfig {
    pub fn from_config(config: &Config) -> Result<Self> {
        let mtp = config
            .mtp_config
            .as_ref()
            .ok_or(Error::Contract("Inkling2 config has no mtp_config"))?;
        if mtp.q_bias || mtp.o_bias {
            return Err(Error::Contract(
                "Inkling2 DSpark does not support projection biases",
            ));
        }
        if mtp.markov_head_type.as_deref() != Some("rnn_hidden") {
            return Err(Error::Contract(
                "Inkling2 DSpark expects markov_head_type == 'rnn_hidden'",
            ));
        }
        let block_size = mtp
            .block_size
            .ok_or(Error::Contract("mtp_config missing block_size"))?;
        let markov_rank = mtp
            .markov_rank
            .ok_or(Error::Contract("mtp_config missing markov_rank"))?;
        if mtp.target_layer_ids.is_empty() || block_size < 2 || mtp.sliding_window_size < 2 {
            return Err(Error::Contract("invalid Inkling2 mtp_config dimensions"));
        }
        let text = &config.text_config;
        Ok(Self {
            hidden_size: mtp.hidden_size,
            num_hidden_layers: mtp.num_hidden_layers,
            num_attention_heads: mtp.num_attention_heads,
            num_key_value_heads: mtp.num_key_value_heads,
            head_dim: mtp.head_dim,
            intermediate_size: mtp.intermediate_size,
            rms_norm_eps: mtp.rms_norm_eps,
            rope_theta: mtp.rope_theta,
            sliding_window: mtp.sliding_window_size,
            block_size,
            markov_rank,
            target_layer_ids: mtp.target_layer_ids.clone(),
            vocab_size: text.vocab_size,
            unpadded_vocab_size: config.unpadded_vocab_size(),
            final_logit_softcapping: text.final_logit_softcapping.unwrap_or(0.0),
        })
    }
}

/// 8-bit affine quantized linear (group 64) for draft transformer layers.
#[derive(Clone)]
struct DraftQuantLinear {
    weight: Array,
    scales: Array,
    biases: Array,
}

impl DraftQuantLinear {
    fn from_dense(w: &Array) -> Result<Self> {
        let [weight, scales, biases] = w.quantize(DRAFT_QUANT_GROUP, DRAFT_QUANT_BITS)?;
        Ok(Self {
            weight,
            scales,
            biases,
        })
    }

    fn apply(&self, x: &Array) -> Result<Array> {
        x.quantized_matmul(
            &self.weight,
            &self.scales,
            &self.biases,
            true,
            DRAFT_QUANT_GROUP,
            DRAFT_QUANT_BITS,
        )
    }

    fn push_arrays(&self, out: &mut Vec<Array>) {
        out.push(self.weight.clone());
        out.push(self.scales.clone());
        out.push(self.biases.clone());
    }
}

#[derive(Clone)]
struct DraftAttention {
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    q_dim: usize,
    kv_dim: usize,
    scale: f32,
    eps: f32,
    qkv_proj: DraftQuantLinear,
    o_proj: DraftQuantLinear,
    kv_ctx_proj: DraftQuantLinear,
    q_norm: Array,
    k_norm: Array,
    k_norm_ctx: Array,
    alpha: Array,      // [T] BF16
    mix_weight: Array, // [H] BF16 (dflare_norm.weight)
}

impl DraftAttention {
    fn project_context_kv(&self, context: &Array) -> Result<(Array, Array)> {
        let mixed = mix_rmsnorm(context, &self.alpha, &self.mix_weight, self.eps)?;
        let kv = self.kv_ctx_proj.apply(&mixed)?;
        let k = kv.slice_axis(2, 0, self.kv_dim)?;
        let v = kv.slice_axis(2, self.kv_dim, 2 * self.kv_dim)?;
        Ok((k, v))
    }
}

#[derive(Clone)]
struct DraftMlp {
    inter_dim: usize,
    gate_up_proj: DraftQuantLinear,
    down_proj: DraftQuantLinear,
}

impl DraftMlp {
    fn apply(&self, x: &Array) -> Result<Array> {
        let gu = self.gate_up_proj.apply(x)?;
        let g = gu.slice_axis(2, 0, self.inter_dim)?;
        let u = gu.slice_axis(2, self.inter_dim, 2 * self.inter_dim)?;
        let act = g.mul(&g.sigmoid()?)?.mul(&u)?;
        self.down_proj.apply(&act)
    }
}

#[derive(Clone)]
struct DraftLayer {
    self_attn: DraftAttention,
    mlp: DraftMlp,
    input_layernorm: Array,
    post_attention_layernorm: Array,
}

#[derive(Clone)]
struct MarkovHead {
    rank: usize,
    eps: f32,
    softcap: f32,
    markov_w1: Array,          // [V, r] BF16
    rnn_weight: Array,         // [3r, 2r + 2H] BF16
    rnn_bias: Array,           // [3r] BF16
    dflare_norm: Array,        // [H] BF16
    alpha: Array,              // [T] BF16
    fold_weight: Array,        // [V, r] BF16
    fold_bias: Array,          // [V] BF16
    fold_q4: Option<[Array; 3]>,
    head_bits: i32,
    vocab_bias: Option<Array>, // [V] F32
}

impl MarkovHead {
    fn committed_row(&self, last: &Array) -> Result<Array> {
        let mixed = mix_rmsnorm(last, &self.alpha, &self.dflare_norm, self.eps)?;
        let h = mixed.shape()[2];
        mixed.reshape(&[1, h])
    }

    fn fold_matvec(&self, latent: &Array) -> Result<Array> {
        if let Some([wq, sc, bi]) = &self.fold_q4 {
            latent.quantized_matmul(wq, sc, bi, true, D_HEAD_GROUP, self.head_bits)
        } else {
            let wt = self.fold_weight.transpose(&[1, 0])?;
            latent.matmul(&wt)
        }
    }

    fn step_logits(
        &self,
        base_logits: &Array,
        prev_tokens: &Array,
        state: &Array,
        hidden_row: &Array,
        rows_f: &Array,
    ) -> Result<(Array, Array)> {
        let stream = state.stream();
        let dtype = state.dtype();
        let prev_flat = prev_tokens.reshape(&[prev_tokens.numel()])?;
        let w1_tok = self.markov_w1.take(&prev_flat, 0)?.cast(dtype)?;
        let h_row = if hidden_row.dtype() == dtype {
            hidden_row.clone()
        } else {
            hidden_row.cast(dtype)?
        };
        let rf = if rows_f.dtype() == dtype {
            rows_f.clone()
        } else {
            rows_f.cast(dtype)?
        };
        let inputs = Array::concat(&[state, &w1_tok, &h_row, &rf], 1)?;
        let wt = self.rnn_weight.transpose(&[1, 0])?;
        let proj = inputs.matmul(&wt)?.add(&self.rnn_bias)?.cast(MlxDType::F32)?;
        let r = self.rank;
        let p0 = proj.slice_axis(1, 0, r)?;
        let p1 = proj.slice_axis(1, r, 2 * r)?;
        let p2 = proj.slice_axis(1, 2 * r, 3 * r)?;
        let gate = p0.sigmoid()?.cast(dtype)?;
        let kept = gate.mul(state)?.cast(dtype)?;
        let one = Array::scalar(stream, 1.0, dtype)?;
        let blend = one.sub(&gate)?.mul(&p1.tanh()?.cast(dtype)?)?.cast(dtype)?;
        let new_state = kept.add(&blend)?;
        let latent = p2.tanh()?.cast(dtype)?;
        let bias = self.fold_matvec(&latent)?.add(&self.fold_bias)?;
        let mut logits = base_logits.cast(MlxDType::F32)?.add(&bias.cast(MlxDType::F32)?)?;
        if self.softcap > 0.0 {
            let cap = Array::scalar(stream, self.softcap, MlxDType::F32)?;
            logits = logits.div(&cap)?.tanh()?.mul(&cap)?;
        }
        if let Some(vb) = &self.vocab_bias {
            logits = logits.add(vb)?;
        }
        Ok((logits, new_state))
    }
}

fn mix_rmsnorm(context: &Array, alpha: &Array, weight: &Array, eps: f32) -> Result<Array> {
    let shape = context.shape();
    let (b, n, width) = (shape[0], shape[1], shape[2]);
    let taps = alpha.shape()[0];
    let x = context
        .reshape(&[b, n, taps, width / taps])?
        .cast(MlxDType::F32)?;
    let a = alpha.cast(MlxDType::F32)?.reshape(&[1, 1, taps, 1])?;
    let mixed = x.mul(&a)?.sum(&[2], false)?;
    let w32 = weight.cast(MlxDType::F32)?;
    mixed.fast_rms_norm(&w32, eps)?.cast(context.dtype())
}

/// Write `src` (`[1, n_kv, n, head_dim]`) into ring buffer `[1, n_kv, capacity, head_dim]`
/// starting at `base % capacity` with wrap-around via contiguous `slice_update_static`.
fn write_ring_kv(ring: &Array, src: &Array, base: usize, n: usize, capacity: usize) -> Result<Array> {
    let n_kv = ring.shape()[1];
    let head_dim = ring.shape()[3];
    let start = base % capacity;
    let ring = ring.stop_gradient()?;
    if start + n <= capacity {
        ring.slice_update_static(src, &[0, 0, start, 0], &[1, n_kv, start + n, head_dim])
    } else {
        let first = capacity - start;
        let second = n - first;
        let s1 = src.slice_axis(2, 0, first)?;
        let s2 = src.slice_axis(2, first, n)?;
        let r1 = ring.slice_update_static(&s1, &[0, 0, start, 0], &[1, n_kv, capacity, head_dim])?;
        r1.slice_update_static(&s2, &[0, 0, 0, 0], &[1, n_kv, second, head_dim])
    }
}

/// Write absolute positions `[base .. base + n)` into ring `pos` (`[1, capacity]` I32).
fn write_ring_pos(pos: &Array, base: usize, n: usize, capacity: usize) -> Result<Array> {
    let stream = pos.stream();
    let start = base % capacity;
    let vals: Vec<i32> = (base..base + n).map(|p| p as i32).collect();
    let pos = pos.stop_gradient()?;
    if start + n <= capacity {
        let upd = Array::from_i32(stream, &[1, n], &vals)?;
        pos.slice_update_static(&upd, &[0, start], &[1, start + n])
    } else {
        let first = capacity - start;
        let second = n - first;
        let u1 = Array::from_i32(stream, &[1, first], &vals[..first])?;
        let u2 = Array::from_i32(stream, &[1, second], &vals[first..])?;
        let p1 = pos.slice_update_static(&u1, &[0, start], &[1, capacity])?;
        p1.slice_update_static(&u2, &[0, 0], &[1, second])
    }
}

/// Per-request DSpark ring KV and pending tap state.
pub struct DraftState {
    pub keys: Vec<Array>,
    pub values: Vec<Array>,
    pub pos: Array,
    pub fed: usize,
    pub pending: Vec<Array>,
    pub pending_len: usize,
    pub f_rnn: Option<Array>,
}

/// Batch-1 greedy DSpark MTP drafter bound to target Inkling-2-Mini weights.
pub struct DSparkDraft {
    pub config: DSparkConfig,
    layers: Vec<DraftLayer>,
    norm: Array,
    mask_embed: Array,
    markov_head: MarkovHead,
    /// Draft-only quantized copy of target `lm_head` (when target `lm_head` is dense BF16).
    head_q4: Option<[Array; 3]>,
    head_bits: i32,
    pub target_layer_ids: Vec<usize>,
    pub block_size: usize,
    pub depth: usize,
    pub ring_slots: usize,
    pub capacity: usize,
    kv_shape: [usize; 4],
    compiled_mask: RefCell<Option<Compiled>>,
    compiled_pre: RefCell<HashMap<(usize, usize), Compiled>>,
    compiled_post: RefCell<HashMap<usize, Compiled>>,
    compiled_head: RefCell<HashMap<(usize, usize), Compiled>>,
    compiled_rnn: RefCell<Option<Compiled>>,
}

fn pop_draft(map: &mut HashMap<String, Array>, key: &str) -> Result<Array> {
    map.remove(key)
        .ok_or_else(|| Error::Other(format!("missing mtp.safetensors tensor `{key}`")))
}

impl DSparkDraft {
    /// Load `<dir>/mtp.safetensors` if present, quantize draft layers to Q8/g64,
    /// fold target `lm_head` into Markov head, and build Q4/g64 draft head copies.
    pub fn load_if_present(
        stream: &Stream,
        dir: &Path,
        config: &Config,
        target: &Inkling2Weights,
    ) -> Result<Option<Self>> {
        let path = dir.join(DRAFT_FILENAME);
        if !path.is_file() || config.mtp_config.is_none() {
            return Ok(None);
        }
        let dcfg = DSparkConfig::from_config(config)?;
        let mut raw = load_safetensors(stream, &[&path], |_| true)?;

        let fuse_weight = pop_draft(&mut raw, "fuse_weight")?;
        let mask_embed = pop_draft(&mut raw, "mask_embed")?;
        let norm = pop_draft(&mut raw, "norm.weight")?;
        let alpha_all = fuse_weight
            .cast(MlxDType::F32)?
            .softmax(-1)?
            .cast(MlxDType::BF16)?;

        let mut to_eval: Vec<Array> = vec![mask_embed.clone(), norm.clone(), alpha_all.clone()];
        let mut layers = Vec::with_capacity(dcfg.num_hidden_layers);
        for i in 0..dcfg.num_hidden_layers {
            let pre = format!("layers.{i}.");
            let q_w = pop_draft(&mut raw, &format!("{pre}self_attn.q_proj.weight"))?;
            let k_w = pop_draft(&mut raw, &format!("{pre}self_attn.k_proj.weight"))?;
            let v_w = pop_draft(&mut raw, &format!("{pre}self_attn.v_proj.weight"))?;
            let q_dim = q_w.shape()[0];
            let kv_dim = k_w.shape()[0];
            let qkv_proj = DraftQuantLinear::from_dense(&Array::concat(&[&q_w, &k_w, &v_w], 0)?)?;
            let o_proj = DraftQuantLinear::from_dense(&pop_draft(&mut raw, &format!("{pre}self_attn.o_proj.weight"))?)?;
            let k_ctx_w = pop_draft(&mut raw, &format!("{pre}self_attn.k_proj_ctx.weight"))?;
            let v_ctx_w = pop_draft(&mut raw, &format!("{pre}self_attn.v_proj_ctx.weight"))?;
            let kv_ctx_proj = DraftQuantLinear::from_dense(&Array::concat(&[&k_ctx_w, &v_ctx_w], 0)?)?;
            let q_norm = pop_draft(&mut raw, &format!("{pre}self_attn.q_norm.weight"))?;
            let k_norm = pop_draft(&mut raw, &format!("{pre}self_attn.k_norm.weight"))?;
            let k_norm_ctx = pop_draft(&mut raw, &format!("{pre}self_attn.k_norm_ctx.weight"))?;
            let input_layernorm = pop_draft(&mut raw, &format!("{pre}input_layernorm.weight"))?;
            let post_attention_layernorm = pop_draft(&mut raw, &format!("{pre}post_attention_layernorm.weight"))?;
            let dflare_norm = pop_draft(&mut raw, &format!("{pre}dflare_norm.weight"))?;
            let alpha = alpha_all
                .slice_axis(0, i, i + 1)?
                .reshape(&[dcfg.target_layer_ids.len()])?;

            let gate_w = pop_draft(&mut raw, &format!("{pre}mlp.gate_proj.weight"))?;
            let up_w = pop_draft(&mut raw, &format!("{pre}mlp.up_proj.weight"))?;
            let inter_dim = gate_w.shape()[0];
            let gate_up_proj = DraftQuantLinear::from_dense(&Array::concat(&[&gate_w, &up_w], 0)?)?;
            let down_proj = DraftQuantLinear::from_dense(&pop_draft(&mut raw, &format!("{pre}mlp.down_proj.weight"))?)?;

            for ql in [&qkv_proj, &o_proj, &kv_ctx_proj, &gate_up_proj, &down_proj] {
                ql.push_arrays(&mut to_eval);
            }
            to_eval.extend([
                q_norm.clone(),
                k_norm.clone(),
                k_norm_ctx.clone(),
                input_layernorm.clone(),
                post_attention_layernorm.clone(),
                dflare_norm.clone(),
                alpha.clone(),
            ]);

            layers.push(DraftLayer {
                self_attn: DraftAttention {
                    n_heads: dcfg.num_attention_heads,
                    n_kv_heads: dcfg.num_key_value_heads,
                    head_dim: dcfg.head_dim,
                    q_dim,
                    kv_dim,
                    scale: (dcfg.head_dim as f32).powf(-0.5),
                    eps: dcfg.rms_norm_eps,
                    qkv_proj,
                    o_proj,
                    kv_ctx_proj,
                    q_norm,
                    k_norm,
                    k_norm_ctx,
                    alpha,
                    mix_weight: dflare_norm,
                },
                mlp: DraftMlp {
                    inter_dim,
                    gate_up_proj,
                    down_proj,
                },
                input_layernorm,
                post_attention_layernorm,
            });
        }

        let markov_w1 = pop_draft(&mut raw, "markov_head.markov_w1.weight")?;
        let rnn_weight = pop_draft(&mut raw, "markov_head.rnn_proj.weight")?;
        let rnn_bias = pop_draft(&mut raw, "markov_head.rnn_proj.bias")?;
        let hidden_out_weight = pop_draft(&mut raw, "markov_head.hidden_out.weight")?;
        let hidden_out_bias = pop_draft(&mut raw, "markov_head.hidden_out.bias")?;
        let mh_dflare_norm = pop_draft(&mut raw, "markov_head.dflare_norm.weight")?;
        let mh_alpha = alpha_all
            .slice_axis(0, dcfg.num_hidden_layers, dcfg.num_hidden_layers + 1)?
            .reshape(&[dcfg.target_layer_ids.len()])?;

        // Fold target lm_head @ hidden_out in 16384-row chunks (matches mtp_draft.py:212-222).
        let proj = hidden_out_weight.cast(MlxDType::F32)?;
        let h_bias = hidden_out_bias.cast(MlxDType::F32)?;
        let vocab = target.lm_head.out_features();
        let mut fold_rows = Vec::new();
        let mut fold_biases = Vec::new();
        let mut r0 = 0usize;
        while r0 < vocab {
            let r1 = (r0 + 16384).min(vocab);
            let head = target.lm_head.dequantize_slice(r0, r1)?.cast(MlxDType::F32)?;
            let rw = head.matmul(&proj)?.cast(MlxDType::BF16)?;
            let rb = head.matmul(&h_bias)?.cast(MlxDType::BF16)?;
            stream.eval(&[rw.clone(), rb.clone()])?;
            fold_rows.push(rw);
            fold_biases.push(rb);
            r0 = r1;
        }
        let rw_refs: Vec<&Array> = fold_rows.iter().collect();
        let rb_refs: Vec<&Array> = fold_biases.iter().collect();
        let fold_weight = Array::concat(&rw_refs, 0)?;
        let fold_bias = Array::concat(&rb_refs, 0)?;
        stream.eval(&[fold_weight.clone(), fold_bias.clone()])?;

        // Draft-only quantized copies when target lm_head is dense BF16
        // (default RUNTIME_D_HEAD_BITS = 6, zero-copy shared with VerifyHeadScreen when
        // screen bits match; `APXINF_INKLING2_DRAFT_HEAD_BITS=4|6|8|0` overrides).
        let head_bits: i32 = std::env::var("APXINF_INKLING2_DRAFT_HEAD_BITS")
            .ok()
            .and_then(|v| v.parse::<i32>().ok())
            .filter(|&b| matches!(b, 0 | 4 | 6 | 8))
            .unwrap_or(RUNTIME_D_HEAD_BITS);
        let (head_q4, fold_q4) = if let Some(w_bf16) = target.lm_head.dense_weight() {
            if w_bf16.dtype() == MlxDType::BF16 && head_bits > 0 {
                let hq = if let Some(screen) = &target.verify_screen {
                    if screen.bits == head_bits && screen.group_size == D_HEAD_GROUP as usize {
                        [screen.wq.clone(), screen.sc.clone(), screen.bi.clone()]
                    } else {
                        let q = w_bf16.quantize(D_HEAD_GROUP, head_bits)?;
                        to_eval.extend(q.iter().cloned());
                        q
                    }
                } else {
                    let q = w_bf16.quantize(D_HEAD_GROUP, head_bits)?;
                    to_eval.extend(q.iter().cloned());
                    q
                };
                let fq = fold_weight.quantize(D_HEAD_GROUP, head_bits)?;
                to_eval.extend(fq.iter().cloned());
                (Some(hq), Some(fq))
            } else {
                (None, None)
            }
        } else {
            (None, None)
        };

        let vocab_bias = target.vocab_bias.clone();
        to_eval.extend([
            markov_w1.clone(),
            rnn_weight.clone(),
            rnn_bias.clone(),
            mh_dflare_norm.clone(),
            mh_alpha.clone(),
        ]);
        stream.eval(&to_eval)?;

        let block_size = dcfg.block_size;
        let depth = block_size - 1;
        let ring_slots = dcfg.sliding_window - 1;
        let capacity = ring_slots + block_size;
        // Trailing `block_size` slots hold the current cycle's proposal KV in-place,
        // avoiding a full 4103-slot `Array::concat` copy on every draft layer & cycle.
        let kv_shape = [1, dcfg.num_key_value_heads, capacity + block_size, dcfg.head_dim];
        let target_layer_ids = dcfg.target_layer_ids.clone();

        Ok(Some(Self {
            config: dcfg.clone(),
            layers,
            norm,
            mask_embed,
            markov_head: MarkovHead {
                rank: dcfg.markov_rank,
                eps: dcfg.rms_norm_eps,
                softcap: dcfg.final_logit_softcapping,
                markov_w1,
                rnn_weight,
                rnn_bias,
                dflare_norm: mh_dflare_norm,
                alpha: mh_alpha,
                fold_weight,
                fold_bias,
                fold_q4,
                head_bits,
                vocab_bias,
            },
            head_q4,
            head_bits,
            target_layer_ids,
            block_size,
            depth,
            ring_slots,
            capacity,
            kv_shape,
            compiled_mask: RefCell::new(None),
            compiled_pre: RefCell::new(HashMap::new()),
            compiled_post: RefCell::new(HashMap::new()),
            compiled_head: RefCell::new(HashMap::new()),
            compiled_rnn: RefCell::new(None),
        }))
    }

    pub fn new_state(&self, stream: &Stream, start: usize) -> Result<DraftState> {
        let mut keys = Vec::with_capacity(self.layers.len());
        let mut values = Vec::with_capacity(self.layers.len());
        for _ in 0..self.layers.len() {
            keys.push(Array::zeros(stream, &self.kv_shape, MlxDType::BF16)?);
            values.push(Array::zeros(stream, &self.kv_shape, MlxDType::BF16)?);
        }
        let neg_one = Array::from_i32(stream, &[], &[-1])?;
        let pos = Array::full(stream, &[1, self.capacity], &neg_one, MlxDType::I32)?;
        Ok(DraftState {
            keys,
            values,
            pos,
            fed: start,
            pending: Vec::new(),
            pending_len: 0,
            f_rnn: None,
        })
    }

    pub fn queue(&self, state: &mut DraftState, rows: Array) -> Result<()> {
        let added = rows.shape()[1];
        state.pending.push(rows);
        state.pending_len += added;
        if state.pending_len <= self.ring_slots {
            return Ok(());
        }
        let mut drop = state.pending_len - self.ring_slots;
        state.fed += drop;
        state.pending_len -= drop;
        while drop > 0 {
            let head_len = state.pending[0].shape()[1];
            if head_len <= drop {
                drop -= head_len;
                state.pending.remove(0);
            } else {
                let tail = state.pending[0].slice_axis(1, drop, head_len)?;
                state.pending[0] = tail;
                drop = 0;
            }
        }
        Ok(())
    }

    fn draft_logits(&self, hidden: &Array, target: &Inkling2Weights) -> Result<Array> {
        if let Some([wq, sc, bi]) = &self.head_q4 {
            hidden.quantized_matmul_mode(
                wq,
                sc,
                Some(bi),
                true,
                D_HEAD_GROUP,
                self.head_bits,
                QuantMode::Affine,
            )
        } else {
            target.lm_head.apply(hidden)
        }
    }

    /// Run the 3-layer DSpark transformer + base `lm_head`, returning
    /// `(draft_hidden [1, depth, H], base_logits [1, n_steps, V], rows_f [1, H], anchor_last [1] I32)`.
    fn propose_backbone(
        &self,
        state: &mut DraftState,
        anchor: &Array,
        n_steps: usize,
        target: &Inkling2Weights,
    ) -> Result<(Array, Array, Array, Array)> {
        if state.pending.is_empty() {
            return Err(Error::Other("DSpark draft has no queued context".into()));
        }
        let stream = anchor.stream();
        let pending = std::mem::take(&mut state.pending);
        state.pending_len = 0;
        let mut context = if pending.len() == 1 {
            pending.into_iter().next().unwrap()
        } else {
            let refs: Vec<&Array> = pending.iter().collect();
            Array::concat(&refs, 1)?
        };
        let ctx_len = context.shape()[1];
        let skip = ctx_len.saturating_sub(self.ring_slots);
        if skip > 0 {
            context = context.slice_axis(1, skip, ctx_len)?;
        }
        let n = context.shape()[1];
        let base = state.fed + skip;

        let anchor_flat = anchor.reshape(&[anchor.numel()])?;
        let anchor_last = anchor_flat
            .slice_axis(0, anchor_flat.numel() - 1, anchor_flat.numel())?
            .cast(MlxDType::I32)?;
        let anchor_2d = anchor_last.reshape(&[1, 1])?;
        let h0 = target
            .embed
            .embed(&anchor_2d)?
            .fast_rms_norm(&target.embed_norm, self.config.rms_norm_eps)?;
        let fill = self
            .mask_embed
            .cast(h0.dtype())?
            .broadcast_to(&[1, self.block_size - 1, h0.shape()[2]])?;
        let mut h = Array::concat(&[&h0, &fill], 1)?;

        let total = base + n;
        let base_arr = Array::from_i32(stream, &[1], &[base as i32])?;
        let query_offsets = Array::from_i32(stream, &[1], &[total as i32])?;
        let pos = write_ring_pos(&state.pos, base, n, self.capacity)?;

        let zero_i = Array::from_i32(stream, &[], &[0])?;
        let min_valid = Array::from_i32(
            stream,
            &[1, 1],
            &[(total as i64 - self.ring_slots as i64) as i32],
        )?;
        let max_valid = Array::from_i32(stream, &[1, 1], &[total as i32])?;
        let ring_valid = pos
            .greater_equal(&zero_i)?
            .logical_and(&pos.greater_equal(&min_valid)?)?
            .logical_and(&pos.less(&max_valid)?)?;
        let true_scalar = Array::from_i32(stream, &[], &[1])?.cast(MlxDType::Bool)?;
        let ones_block = Array::full(stream, &[1, self.block_size], &true_scalar, MlxDType::Bool)?;
        let mask = Array::concat(&[&ring_valid, &ones_block], 1)?
            .reshape(&[1, 1, 1, self.capacity + self.block_size])?;

        let old_keys = std::mem::take(&mut state.keys);
        let old_values = std::mem::take(&mut state.values);
        let mut new_keys = Vec::with_capacity(self.layers.len());
        let mut new_values = Vec::with_capacity(self.layers.len());
        for (layer_index, layer) in self.layers.iter().enumerate() {
            let attn = &layer.self_attn;
            let residual = h.clone();
            let x = h.fast_rms_norm(&layer.input_layernorm, self.config.rms_norm_eps)?;
            let qkv = attn.qkv_proj.apply(&x)?;
            let queries = qkv.slice_axis(2, 0, attn.q_dim)?;
            let prop_k = qkv.slice_axis(2, attn.q_dim, attn.q_dim + attn.kv_dim)?;
            let prop_v = qkv.slice_axis(2, attn.q_dim + attn.kv_dim, attn.q_dim + 2 * attn.kv_dim)?;
            let (ctx_k, ctx_v) = attn.project_context_kv(&context)?;

            let ctx_k = ctx_k
                .reshape(&[1, n, attn.n_kv_heads, attn.head_dim])?
                .fast_rms_norm(&attn.k_norm_ctx, attn.eps)?
                .transpose(&[0, 2, 1, 3])?
                .rope(&base_arr, attn.head_dim, false, self.config.rope_theta, 1.0)?;
            let ctx_v = ctx_v
                .reshape(&[1, n, attn.n_kv_heads, attn.head_dim])?
                .transpose(&[0, 2, 1, 3])?;

            let ring_k = write_ring_kv(&old_keys[layer_index], &ctx_k, base, n, self.capacity)?;
            let ring_v = write_ring_kv(&old_values[layer_index], &ctx_v, base, n, self.capacity)?;

            let queries = queries
                .reshape(&[1, self.block_size, attn.n_heads, attn.head_dim])?
                .fast_rms_norm(&attn.q_norm, attn.eps)?
                .transpose(&[0, 2, 1, 3])?
                .rope(&query_offsets, attn.head_dim, false, self.config.rope_theta, 1.0)?;
            let prop_k = prop_k
                .reshape(&[1, self.block_size, attn.n_kv_heads, attn.head_dim])?
                .fast_rms_norm(&attn.k_norm, attn.eps)?
                .transpose(&[0, 2, 1, 3])?
                .rope(&query_offsets, attn.head_dim, false, self.config.rope_theta, 1.0)?;
            let prop_v = prop_v
                .reshape(&[1, self.block_size, attn.n_kv_heads, attn.head_dim])?
                .transpose(&[0, 2, 1, 3])?;

            let keys = ring_k.slice_update_static(
                &prop_k,
                &[0, 0, self.capacity, 0],
                &[1, attn.n_kv_heads, self.capacity + self.block_size, attn.head_dim],
            )?;
            let values = ring_v.slice_update_static(
                &prop_v,
                &[0, 0, self.capacity, 0],
                &[1, attn.n_kv_heads, self.capacity + self.block_size, attn.head_dim],
            )?;
            new_keys.push(keys.clone());
            new_values.push(values.clone());
            let attended = queries
                .sdpa(&keys, &values, attn.scale, false, Some(&mask))?
                .transpose(&[0, 2, 1, 3])?
                .reshape(&[1, self.block_size, attn.n_heads * attn.head_dim])?;
            let attended = attn.o_proj.apply(&attended)?;
            h = residual.add(&attended)?;

            let residual = h.clone();
            let x = h.fast_rms_norm(&layer.post_attention_layernorm, self.config.rms_norm_eps)?;
            let x = layer.mlp.apply(&x)?;
            h = residual.add(&x)?;
        }
        drop(old_keys);
        drop(old_values);

        state.keys = new_keys;
        state.values = new_values;
        state.pos = pos;
        state.fed = total;

        let normed = h.fast_rms_norm(&self.norm, self.config.rms_norm_eps)?;
        let draft_hidden = normed.slice_axis(1, 1, self.block_size)?;
        let logits = if self.head_q4.is_some() {
            let sub = draft_hidden.slice_axis(1, 0, n_steps)?;
            self.draft_logits(&sub, target)?
        } else {
            self.draft_logits(&draft_hidden, target)?
        };

        let last_ctx = context.slice_axis(1, n - 1, n)?;
        let rows_f = self.markov_head.committed_row(&last_ctx)?;
        state.f_rnn = Some(rows_f.clone());
        Ok((draft_hidden, logits, rows_f, anchor_last))
    }

    /// Draft `steps` (`1..=self.depth`) proposal tokens anchored on `anchor` (`[1]` I32).
    /// Returns `[steps]` I32 lazy token IDs.
    pub fn propose(
        &self,
        state: &mut DraftState,
        anchor: &Array,
        steps: usize,
        target: &Inkling2Weights,
    ) -> Result<Array> {
        let stream = anchor.stream();
        let n_steps = steps.clamp(1, self.depth);
        let (draft_hidden, logits, rows_f, anchor_last) =
            self.propose_backbone(state, anchor, n_steps, target)?;
        let mut rnn = Array::zeros(stream, &[1, self.markov_head.rank], draft_hidden.dtype())?;
        let mut prev = anchor_last;
        let mut tokens = Vec::with_capacity(n_steps);
        let h_dim = draft_hidden.shape()[2];
        let v_dim = logits.shape()[2];
        for step in 0..n_steps {
            let base_l = logits.slice_axis(1, step, step + 1)?.reshape(&[1, v_dim])?;
            let h_row = draft_hidden
                .slice_axis(1, step, step + 1)?
                .reshape(&[1, h_dim])?;
            let (step_logits, next_rnn) =
                self.markov_head
                    .step_logits(&base_l, &prev, &rnn, &h_row, &rows_f)?;
            rnn = next_rnn;
            prev = step_logits.argmax(-1)?;
            tokens.push(prev.clone());
        }
        let refs: Vec<&Array> = tokens.iter().collect();
        Array::concat(&refs, 0)?.cast(MlxDType::I32)
    }

    /// Fused draft proposal returning `[steps * 2]` U32 (`[tok_0, prob_bits_0, tok_1, ...]`),
    /// using `markov_argmax_prob` (greedy) or `markov_argmax_prob_sampled` (Gumbel-Max coupled).
    pub fn propose_with_probs(
        &self,
        state: &mut DraftState,
        anchor: &Array,
        steps: usize,
        target: &Inkling2Weights,
        gemv: &ExactGemvKernels,
        sampling: Option<DraftSampling>,
    ) -> Result<Array> {
        let stream = anchor.stream();
        let n_steps = steps.clamp(1, self.depth);
        let (draft_hidden, logits, rows_f, anchor_last) =
            self.propose_backbone(state, anchor, n_steps, target)?;
        let mut rnn = Array::zeros(stream, &[1, self.markov_head.rank], draft_hidden.dtype())?;
        let mut prev = anchor_last;
        let mut pairs = Vec::with_capacity(n_steps + 1);
        let mut alt_pair: Option<Array> = None;
        let h_dim = draft_hidden.shape()[2];
        let v_dim = logits.shape()[2];
        for step in 0..n_steps {
            let base_l = logits.slice_axis(1, step, step + 1)?.reshape(&[1, v_dim])?;
            let h_row = draft_hidden
                .slice_axis(1, step, step + 1)?
                .reshape(&[1, h_dim])?;
            let (delta, next_rnn) = {
                let mut cr = self.compiled_rnn.borrow_mut();
                let comp = if let Some(c) = cr.as_ref() {
                    c
                } else {
                    let mh_c = self.markov_head.clone();
                    let c = Compiled::new(stream, 2, move |inp| {
                        let prev_t = &inp[0];
                        let st_in = &inp[1];
                        let hr = &inp[2];
                        let rf = &inp[3];
                        let st = st_in.stream();
                        let dt = st_in.dtype();
                        let pf = prev_t.reshape(&[prev_t.numel()])?;
                        let w1 = mh_c.markov_w1.take(&pf, 0)?.cast(dt)?;
                        let inputs = Array::concat(&[st_in, &w1, hr, rf], 1)?;
                        let wt = mh_c.rnn_weight.transpose(&[1, 0])?;
                        let proj = inputs.matmul(&wt)?.add(&mh_c.rnn_bias)?.cast(MlxDType::F32)?;
                        let r = mh_c.rank;
                        let p0 = proj.slice_axis(1, 0, r)?;
                        let p1 = proj.slice_axis(1, r, 2 * r)?;
                        let p2 = proj.slice_axis(1, 2 * r, 3 * r)?;
                        let gate = p0.sigmoid()?.cast(dt)?;
                        let kept = gate.mul(st_in)?.cast(dt)?;
                        let one = Array::scalar(st, 1.0, dt)?;
                        let blend = one.sub(&gate)?.mul(&p1.tanh()?.cast(dt)?)?.cast(dt)?;
                        let new_st = kept.add(&blend)?;
                        let latent = p2.tanh()?.cast(dt)?;
                        let d = mh_c.fold_matvec(&latent)?;
                        Ok(vec![d, new_st])
                    })?;
                    cr.insert(c)
                };
                let mut outs = comp.call(&[prev.clone(), rnn, h_row, rows_f.clone()])?;
                let next_st = outs.pop().unwrap();
                let d = outs.pop().unwrap();
                (d, next_st)
            };
            let tok_prob = if let Some(s) = sampling {
                let pos_arr = Array::from_u32(stream, &[1], &[s.base_pos + step as u32])?;
                gemv.markov_argmax_prob_sampled(
                    &base_l,
                    &delta,
                    &self.markov_head.fold_bias,
                    self.markov_head.vocab_bias.as_ref(),
                    self.markov_head.softcap,
                    &pos_arr,
                    s.seed,
                    s.inv_temp,
                )?
            } else if step == 0 {
                gemv.markov_top2_prob(
                    &base_l,
                    &delta,
                    &self.markov_head.fold_bias,
                    self.markov_head.vocab_bias.as_ref(),
                    self.markov_head.softcap,
                )?
            } else {
                gemv.markov_argmax_prob(
                    &base_l,
                    &delta,
                    &self.markov_head.fold_bias,
                    self.markov_head.vocab_bias.as_ref(),
                    self.markov_head.softcap,
                )?
            };
            rnn = next_rnn;
            prev = tok_prob.slice(&[0], &[1])?.cast(MlxDType::I32)?;
            if step == 0 && tok_prob.numel() == 4 {
                pairs.push(tok_prob.slice(&[0], &[2])?);
                alt_pair = Some(tok_prob.slice(&[2], &[4])?);
            } else {
                pairs.push(tok_prob);
            }
        }
        if let Some(alt) = alt_pair {
            pairs.push(alt);
        }
        let refs: Vec<&Array> = pairs.iter().collect();
        Array::concat(&refs, 0)
    }

    /// GPU-chained draft proposal directly behind a verify forward (1 sync/cycle,
    /// zero draft-wait bubble). Appends `verify_rows` (`[1, k+1, 4*H]`) into the
    /// draft ring KV, masks out rejected trailing positions `>= base + pending_len + a + 1`
    /// using the GPU scalar `a_arr` (`[1]` I32), anchors on `target_arr[a_arr]`,
    /// and returns `[steps * 2]` U32 (`[tok_0, prob_bits_0, ...]`).
    ///
    /// Caller must set `state.fed = old_fed + old_pending_len + a + 1` once `a`
    /// is read on host (or restore a saved `DraftState` on verify fallback).
    #[allow(clippy::too_many_arguments)]
    pub fn propose_chained(
        &self,
        state: &mut DraftState,
        verify_rows: &Array,
        target_arr: &Array,
        a_arr: &Array,
        steps: usize,
        target: &Inkling2Weights,
        gemv: &ExactGemvKernels,
        sampling: Option<DraftSampling>,
    ) -> Result<Array> {
        let stream = verify_rows.stream();
        let n_steps = steps.clamp(1, self.depth);

        let mut pending = std::mem::take(&mut state.pending);
        let pending_len = state.pending_len;
        state.pending_len = 0;
        pending.push(verify_rows.clone());
        let mut context = if pending.len() == 1 {
            pending.into_iter().next().unwrap()
        } else {
            let refs: Vec<&Array> = pending.iter().collect();
            Array::concat(&refs, 1)?
        };
        let ctx_len = context.shape()[1];
        let skip = ctx_len.saturating_sub(self.ring_slots);
        if skip > 0 {
            context = context.slice_axis(1, skip, ctx_len)?;
        }
        let n = context.shape()[1];
        let base = state.fed + skip;

        // Index inside `context` of the accepted bonus row: `pending_len - skip + a_arr`.
        let pend_minus_skip = (pending_len as i32) - (skip as i32);
        let offset_arr = a_arr.add(&Array::from_i32(stream, &[1], &[pend_minus_skip])?)?;
        // Absolute position of the next anchor token: `base + offset_arr + 1`.
        let total_arr = offset_arr.add(&Array::from_i32(stream, &[1], &[(base + 1) as i32])?)?;
        let zero_i = Array::from_i32(stream, &[], &[0])?;
        let anchor_last = target_arr
            .take(a_arr, 0)?
            .cast(MlxDType::I32)?
            .maximum(&zero_i)?;
        let anchor_2d = anchor_last.reshape(&[1, 1])?;

        let h0 = target
            .embed
            .embed(&anchor_2d)?
            .fast_rms_norm(&target.embed_norm, self.config.rms_norm_eps)?;
        let fill = self
            .mask_embed
            .cast(h0.dtype())?
            .broadcast_to(&[1, self.block_size - 1, h0.shape()[2]])?;
        let mut h = Array::concat(&[&h0, &fill], 1)?;

        let base_arr = Array::from_i32(stream, &[1], &[base as i32])?;
        let query_offsets = total_arr.clone();
        let pos = write_ring_pos(&state.pos, base, n, self.capacity)?;

        let mask = {
            let mut cm = self.compiled_mask.borrow_mut();
            let comp = if let Some(c) = cm.as_ref() {
                c
            } else {
                let ring_slots = self.ring_slots as i32;
                let block_size = self.block_size;
                let cap_plus_bs = self.capacity + self.block_size;
                let c = Compiled::new(stream, 1, move |inp| {
                    let p = &inp[0];
                    let tot = &inp[1];
                    let st = p.stream();
                    let z0 = Array::from_i32(st, &[], &[0])?;
                    let rs = Array::from_i32(st, &[1], &[ring_slots])?;
                    let min_v = tot.sub(&rs)?.reshape(&[1, 1])?;
                    let max_v = tot.reshape(&[1, 1])?;
                    let rv = p
                        .greater_equal(&z0)?
                        .logical_and(&p.greater_equal(&min_v)?)?
                        .logical_and(&p.less(&max_v)?)?;
                    let ts = Array::from_i32(st, &[], &[1])?.cast(MlxDType::Bool)?;
                    let ob = Array::full(st, &[1, block_size], &ts, MlxDType::Bool)?;
                    let m = Array::concat(&[&rv, &ob], 1)?.reshape(&[1, 1, 1, cap_plus_bs])?;
                    Ok(vec![m])
                })?;
                cm.insert(c)
            };
            comp.call(&[pos.clone(), total_arr.clone()])?.remove(0)
        };

        let use_compiled = n <= 16;
        let old_keys = std::mem::take(&mut state.keys);
        let old_values = std::mem::take(&mut state.values);
        let mut new_keys = Vec::with_capacity(self.layers.len());
        let mut new_values = Vec::with_capacity(self.layers.len());
        for (layer_index, layer) in self.layers.iter().enumerate() {
            let attn = &layer.self_attn;
            let (queries, ctx_k, ctx_v, prop_k, prop_v) = if use_compiled {
                let mut map = self.compiled_pre.borrow_mut();
                let key = (layer_index, n);
                let comp = if let Some(c) = map.get(&key) {
                    c
                } else {
                    let l_c = layer.clone();
                    let bs = self.block_size;
                    let eps = self.config.rms_norm_eps;
                    let theta = self.config.rope_theta;
                    let c = Compiled::new(stream, 5, move |inp| {
                        let h_in = &inp[0];
                        let ctx_in = &inp[1];
                        let ba = &inp[2];
                        let qo = &inp[3];
                        let a = &l_c.self_attn;
                        let x = h_in.fast_rms_norm(&l_c.input_layernorm, eps)?;
                        let qkv = a.qkv_proj.apply(&x)?;
                        let qs = qkv.slice_axis(2, 0, a.q_dim)?;
                        let pk = qkv.slice_axis(2, a.q_dim, a.q_dim + a.kv_dim)?;
                        let pv = qkv.slice_axis(2, a.q_dim + a.kv_dim, a.q_dim + 2 * a.kv_dim)?;
                        let (ck, cv) = a.project_context_kv(ctx_in)?;
                        let ck = ck
                            .reshape(&[1, n, a.n_kv_heads, a.head_dim])?
                            .fast_rms_norm(&a.k_norm_ctx, a.eps)?
                            .transpose(&[0, 2, 1, 3])?
                            .rope(ba, a.head_dim, false, theta, 1.0)?;
                        let cv = cv
                            .reshape(&[1, n, a.n_kv_heads, a.head_dim])?
                            .transpose(&[0, 2, 1, 3])?;
                        let qs = qs
                            .reshape(&[1, bs, a.n_heads, a.head_dim])?
                            .fast_rms_norm(&a.q_norm, a.eps)?
                            .transpose(&[0, 2, 1, 3])?
                            .rope(qo, a.head_dim, false, theta, 1.0)?;
                        let pk = pk
                            .reshape(&[1, bs, a.n_kv_heads, a.head_dim])?
                            .fast_rms_norm(&a.k_norm, a.eps)?
                            .transpose(&[0, 2, 1, 3])?
                            .rope(qo, a.head_dim, false, theta, 1.0)?;
                        let pv = pv
                            .reshape(&[1, bs, a.n_kv_heads, a.head_dim])?
                            .transpose(&[0, 2, 1, 3])?;
                        Ok(vec![qs, ck, cv, pk, pv])
                    })?;
                    map.entry(key).or_insert(c)
                };
                let mut outs = comp.call(&[
                    h.clone(),
                    context.clone(),
                    base_arr.clone(),
                    query_offsets.clone(),
                ])?;
                let pv = outs.pop().unwrap();
                let pk = outs.pop().unwrap();
                let cv = outs.pop().unwrap();
                let ck = outs.pop().unwrap();
                let qs = outs.pop().unwrap();
                (qs, ck, cv, pk, pv)
            } else {
                let x = h.fast_rms_norm(&layer.input_layernorm, self.config.rms_norm_eps)?;
                let qkv = attn.qkv_proj.apply(&x)?;
                let queries = qkv.slice_axis(2, 0, attn.q_dim)?;
                let prop_k = qkv.slice_axis(2, attn.q_dim, attn.q_dim + attn.kv_dim)?;
                let prop_v = qkv.slice_axis(2, attn.q_dim + attn.kv_dim, attn.q_dim + 2 * attn.kv_dim)?;
                let (ctx_k, ctx_v) = attn.project_context_kv(&context)?;

                let ctx_k = ctx_k
                    .reshape(&[1, n, attn.n_kv_heads, attn.head_dim])?
                    .fast_rms_norm(&attn.k_norm_ctx, attn.eps)?
                    .transpose(&[0, 2, 1, 3])?
                    .rope(&base_arr, attn.head_dim, false, self.config.rope_theta, 1.0)?;
                let ctx_v = ctx_v
                    .reshape(&[1, n, attn.n_kv_heads, attn.head_dim])?
                    .transpose(&[0, 2, 1, 3])?;
                let queries = queries
                    .reshape(&[1, self.block_size, attn.n_heads, attn.head_dim])?
                    .fast_rms_norm(&attn.q_norm, attn.eps)?
                    .transpose(&[0, 2, 1, 3])?
                    .rope(&query_offsets, attn.head_dim, false, self.config.rope_theta, 1.0)?;
                let prop_k = prop_k
                    .reshape(&[1, self.block_size, attn.n_kv_heads, attn.head_dim])?
                    .fast_rms_norm(&attn.k_norm, attn.eps)?
                    .transpose(&[0, 2, 1, 3])?
                    .rope(&query_offsets, attn.head_dim, false, self.config.rope_theta, 1.0)?;
                let prop_v = prop_v
                    .reshape(&[1, self.block_size, attn.n_kv_heads, attn.head_dim])?
                    .transpose(&[0, 2, 1, 3])?;
                (queries, ctx_k, ctx_v, prop_k, prop_v)
            };

            let ring_k = write_ring_kv(&old_keys[layer_index], &ctx_k, base, n, self.capacity)?;
            let ring_v = write_ring_kv(&old_values[layer_index], &ctx_v, base, n, self.capacity)?;

            let keys = ring_k.slice_update_static(
                &prop_k,
                &[0, 0, self.capacity, 0],
                &[1, attn.n_kv_heads, self.capacity + self.block_size, attn.head_dim],
            )?;
            let values = ring_v.slice_update_static(
                &prop_v,
                &[0, 0, self.capacity, 0],
                &[1, attn.n_kv_heads, self.capacity + self.block_size, attn.head_dim],
            )?;
            new_keys.push(keys.clone());
            new_values.push(values.clone());
            let attended = queries.sdpa(&keys, &values, attn.scale, false, Some(&mask))?;

            h = {
                let mut map = self.compiled_post.borrow_mut();
                let comp = if let Some(c) = map.get(&layer_index) {
                    c
                } else {
                    let l_c = layer.clone();
                    let bs = self.block_size;
                    let eps = self.config.rms_norm_eps;
                    let c = Compiled::new(stream, 1, move |inp| {
                        let res = &inp[0];
                        let att = &inp[1];
                        let a = &l_c.self_attn;
                        let att_flat = att
                            .transpose(&[0, 2, 1, 3])?
                            .reshape(&[1, bs, a.n_heads * a.head_dim])?;
                        let o = a.o_proj.apply(&att_flat)?;
                        let h1 = res.add(&o)?;
                        let x = h1.fast_rms_norm(&l_c.post_attention_layernorm, eps)?;
                        let m = l_c.mlp.apply(&x)?;
                        Ok(vec![h1.add(&m)?])
                    })?;
                    map.entry(layer_index).or_insert(c)
                };
                comp.call(&[h, attended])?.remove(0)
            };
        }
        drop(old_keys);
        drop(old_values);

        state.keys = new_keys;
        state.values = new_values;
        state.pos = pos;

        let (draft_hidden, logits, rows_f) = if use_compiled && self.head_q4.is_some() {
            let mut map = self.compiled_head.borrow_mut();
            let key = (n, n_steps);
            let comp = if let Some(c) = map.get(&key) {
                c
            } else {
                let norm_c = self.norm.clone();
                let eps = self.config.rms_norm_eps;
                let bs = self.block_size;
                let hq = self.head_q4.clone().unwrap();
                let hbits = self.head_bits;
                let mh_c = self.markov_head.clone();
                let c = Compiled::new(stream, 3, move |inp| {
                    let h_in = &inp[0];
                    let ctx_in = &inp[1];
                    let off_in = &inp[2];
                    let normed = h_in.fast_rms_norm(&norm_c, eps)?;
                    let dh = normed.slice_axis(1, 1, bs)?;
                    let sub = dh.slice_axis(1, 0, n_steps)?;
                    let lg = sub.quantized_matmul_mode(
                        &hq[0],
                        &hq[1],
                        Some(&hq[2]),
                        true,
                        D_HEAD_GROUP,
                        hbits,
                        QuantMode::Affine,
                    )?;
                    let last_ctx = ctx_in.take(off_in, 1)?;
                    let rf = mh_c.committed_row(&last_ctx)?;
                    Ok(vec![dh, lg, rf])
                })?;
                map.entry(key).or_insert(c)
            };
            let mut outs = comp.call(&[h, context, offset_arr])?;
            let rf = outs.pop().unwrap();
            let lg = outs.pop().unwrap();
            let dh = outs.pop().unwrap();
            (dh, lg, rf)
        } else {
            let normed = h.fast_rms_norm(&self.norm, self.config.rms_norm_eps)?;
            let draft_hidden = normed.slice_axis(1, 1, self.block_size)?;
            let logits = if self.head_q4.is_some() {
                let sub = draft_hidden.slice_axis(1, 0, n_steps)?;
                self.draft_logits(&sub, target)?
            } else {
                self.draft_logits(&draft_hidden, target)?
            };
            let last_ctx = context.take(&offset_arr, 1)?;
            let rows_f = self.markov_head.committed_row(&last_ctx)?;
            (draft_hidden, logits, rows_f)
        };
        state.f_rnn = Some(rows_f.clone());

        let mut rnn = Array::zeros(stream, &[1, self.markov_head.rank], draft_hidden.dtype())?;
        let mut prev = anchor_last;
        let mut pairs = Vec::with_capacity(n_steps + 1);
        let mut alt_pair: Option<Array> = None;
        let h_dim = draft_hidden.shape()[2];
        let v_dim = logits.shape()[2];
        for step in 0..n_steps {
            let base_l = logits.slice_axis(1, step, step + 1)?.reshape(&[1, v_dim])?;
            let h_row = draft_hidden
                .slice_axis(1, step, step + 1)?
                .reshape(&[1, h_dim])?;
            let (delta, next_rnn) = {
                let mut cr = self.compiled_rnn.borrow_mut();
                let comp = if let Some(c) = cr.as_ref() {
                    c
                } else {
                    let mh_c = self.markov_head.clone();
                    let c = Compiled::new(stream, 2, move |inp| {
                        let prev_t = &inp[0];
                        let st_in = &inp[1];
                        let hr = &inp[2];
                        let rf = &inp[3];
                        let st = st_in.stream();
                        let dt = st_in.dtype();
                        let pf = prev_t.reshape(&[prev_t.numel()])?;
                        let w1 = mh_c.markov_w1.take(&pf, 0)?.cast(dt)?;
                        let inputs = Array::concat(&[st_in, &w1, hr, rf], 1)?;
                        let wt = mh_c.rnn_weight.transpose(&[1, 0])?;
                        let proj = inputs.matmul(&wt)?.add(&mh_c.rnn_bias)?.cast(MlxDType::F32)?;
                        let r = mh_c.rank;
                        let p0 = proj.slice_axis(1, 0, r)?;
                        let p1 = proj.slice_axis(1, r, 2 * r)?;
                        let p2 = proj.slice_axis(1, 2 * r, 3 * r)?;
                        let gate = p0.sigmoid()?.cast(dt)?;
                        let kept = gate.mul(st_in)?.cast(dt)?;
                        let one = Array::scalar(st, 1.0, dt)?;
                        let blend = one.sub(&gate)?.mul(&p1.tanh()?.cast(dt)?)?.cast(dt)?;
                        let new_st = kept.add(&blend)?;
                        let latent = p2.tanh()?.cast(dt)?;
                        let d = mh_c.fold_matvec(&latent)?;
                        Ok(vec![d, new_st])
                    })?;
                    cr.insert(c)
                };
                let mut outs = comp.call(&[prev.clone(), rnn, h_row, rows_f.clone()])?;
                let next_st = outs.pop().unwrap();
                let d = outs.pop().unwrap();
                (d, next_st)
            };
            let tok_prob = if let Some(s) = sampling {
                let step_pos = a_arr
                    .add(&Array::from_i32(
                        stream,
                        &[1],
                        &[s.base_pos.wrapping_add(1 + step as u32) as i32],
                    )?)?
                    .cast(MlxDType::U32)?;
                gemv.markov_argmax_prob_sampled(
                    &base_l,
                    &delta,
                    &self.markov_head.fold_bias,
                    self.markov_head.vocab_bias.as_ref(),
                    self.markov_head.softcap,
                    &step_pos,
                    s.seed,
                    s.inv_temp,
                )?
            } else if step == 0 {
                gemv.markov_top2_prob(
                    &base_l,
                    &delta,
                    &self.markov_head.fold_bias,
                    self.markov_head.vocab_bias.as_ref(),
                    self.markov_head.softcap,
                )?
            } else {
                gemv.markov_argmax_prob(
                    &base_l,
                    &delta,
                    &self.markov_head.fold_bias,
                    self.markov_head.vocab_bias.as_ref(),
                    self.markov_head.softcap,
                )?
            };
            rnn = next_rnn;
            prev = tok_prob.slice(&[0], &[1])?.cast(MlxDType::I32)?;
            if step == 0 && tok_prob.numel() == 4 {
                pairs.push(tok_prob.slice(&[0], &[2])?);
                alt_pair = Some(tok_prob.slice(&[2], &[4])?);
            } else {
                pairs.push(tok_prob);
            }
        }
        if let Some(alt) = alt_pair {
            pairs.push(alt);
        }
        let refs: Vec<&Array> = pairs.iter().collect();
        Array::concat(&refs, 0)
    }
}
