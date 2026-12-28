//! DFlash-2 uses five target residual streams to propose a block of tokens.
//! Metal computes the shortlist and the host scores each possible predecessor.
use super::config::MuseConfig;
use super::model::{MuseModel, TAP_LAYERS};
use super::proposal::{BranchHistory, ProposalTree};
use super::weights::{Take, Q4};
use crate::llm_trait::LlmTrait;
use apxinf_core::{Error, Result};
use apxinf_mlx::{load_safetensors, Array, MlxBackend, MlxDType, Stream};

use std::path::Path;

pub(super) fn err(message: impl Into<String>) -> Error {
    Error::Other(message.into())
}

const EPS: f32 = 1e-5;
const ROPE_BASE: f32 = 500_000.0;

#[derive(Clone, Debug)]
struct DflashConfig {
    hidden: usize,
    intermediate: usize,
    layers: usize,
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
    vocab: usize,
    block_size: usize,
    mask_token: u32,
    target_layers: Vec<usize>,
    conv_kernel: usize,
    conv_group: usize,
    selector_rank: usize,
    selector_top_k: usize,
}

impl DflashConfig {
    fn from_json(json: &str) -> Result<Self> {
        let v: serde_json::Value = serde_json::from_str(json)
            .map_err(|e| err(format!("invalid DFlash-2 drafter config: {e}")))?;
        let dflash = &v["dflash_config"];
        let u = |p: &serde_json::Value| -> Result<usize> {
            p.as_u64()
                .filter(|&n| n <= i32::MAX as u64)
                .and_then(|n| usize::try_from(n).ok())
                .ok_or_else(|| err("expected a non-negative 32-bit DFlash-2 dimension"))
        };
        if v["rope_parameters"]["rope_theta"]
            .as_f64()
            .is_some_and(|theta| theta != ROPE_BASE as f64)
        {
            return Err(err("unsupported DFlash-2 rotary base"));
        }
        let cfg = Self {
            hidden: u(&v["hidden_size"])?,
            intermediate: u(&v["intermediate_size"])?,
            layers: u(&v["num_hidden_layers"])?,
            heads: u(&v["num_attention_heads"])?,
            kv_heads: u(&v["num_key_value_heads"])?,
            head_dim: u(&v["head_dim"])?,
            vocab: u(&v["vocab_size"])?,
            block_size: u(&dflash["block_size"])?,
            mask_token: u32::try_from(u(&dflash["mask_token_id"])?)
                .map_err(|_| err("invalid DFlash-2 mask token"))?,
            target_layers: dflash["target_layer_ids"]
                .as_array()
                .ok_or_else(|| err("DFlash-2 target_layer_ids missing"))?
                .iter()
                .map(u)
                .collect::<Result<Vec<_>>>()?,
            conv_kernel: u(&dflash["conv_kernel_size"])?,
            conv_group: u(&dflash["conv_group_size"])?,
            selector_rank: u(&dflash["selector_rank"])?,
            selector_top_k: u(&dflash["selector_top_k"])?,
        };
        if cfg.layers != TAP_LAYERS.len()
            || cfg.heads == 0
            || cfg.kv_heads == 0
            || cfg.heads % cfg.kv_heads != 0
            || cfg.head_dim == 0
            || cfg.head_dim % 2 != 0
            || cfg.hidden == 0
            || cfg.intermediate == 0
            || cfg.conv_group == 0
            || cfg.hidden % cfg.conv_group != 0
            || cfg.conv_kernel != 2
            || cfg.selector_rank == 0
            || cfg.selector_top_k < 2
            || cfg.selector_top_k > cfg.vocab
            || cfg.block_size < DEPTH
            || cfg.mask_token as usize >= cfg.vocab
            || cfg.target_layers != TAP_LAYERS
        {
            return Err(err("DFlash-2 drafter geometry is invalid"));
        }
        Ok(cfg)
    }
}

#[derive(Clone)]
struct Layer {
    input_norm: Array,
    post_norm: Array,
    q_norm: Array,
    k_norm: Array,
    q: Q4,
    k: Q4,
    v: Q4,
    o: Q4,
    gate: Q4,
    up: Q4,
    down: Q4,
    /// `[2 * K * G, H]` transposed to `[H, 2 * K * G]` for a plain matmul.
    attn_kernel: Array,
    attn_base: Array,
    mlp_kernel: Array,
    mlp_base: Array,
}

/// Drafter weights. Embedding table and lm_head are borrowed from the target.
struct Weights {
    fc: Q4,
    hidden_norm: Array,
    norm: Array,
    layers: Vec<Layer>,
    /// Selector codebooks for the ordered host walk.
    pred: Vec<f32>,
    succ: Vec<f32>,
    /// Resident F32 [hidden, rank] projection on the drafter stream.
    hidden_proj: Array,
    rank: usize,
    top_k: usize,
}

impl Weights {
    fn load(config: &DflashConfig, dir: &Path, stream: &Stream) -> Result<Self> {
        let files = apxinf_loader::safetensors::safetensors_files(dir).map_err(Error::Other)?;
        let map = load_safetensors(stream, &files, |_| true)?;
        let mut take = Take { map };
        let hidden = config.hidden;

        let concat = config.target_layers.len() * hidden;
        let fc = take.q4("fc", hidden, concat)?;
        let hidden_norm = take.array("hidden_norm.weight", MlxDType::BF16, &[hidden])?;
        let norm = take.array("norm.weight", MlxDType::BF16, &[hidden])?;
        let mut layers = Vec::with_capacity(config.layers);
        let q = config.heads * config.head_dim;
        let kv = config.kv_heads * config.head_dim;
        let proj_out = 2 * config.conv_kernel * (hidden / config.conv_group);
        for i in 0..config.layers {
            let p = format!("layers.{i}");
            let attn_kernel = take
                .array(
                    &format!("{p}.attention_conv.kernel_projection.weight"),
                    MlxDType::BF16,
                    &[proj_out, hidden],
                )?
                .transpose(&[1, 0])?;
            let attn_base = take.array(
                &format!("{p}.attention_conv.base_kernel"),
                MlxDType::BF16,
                &[2, config.conv_kernel, hidden],
            )?;
            let mlp_kernel = take
                .array(
                    &format!("{p}.mlp_conv.kernel_projection.weight"),
                    MlxDType::BF16,
                    &[proj_out, hidden],
                )?
                .transpose(&[1, 0])?;
            let mlp_base = take.array(
                &format!("{p}.mlp_conv.base_kernel"),
                MlxDType::BF16,
                &[2, config.conv_kernel, hidden],
            )?;
            layers.push(Layer {
                input_norm: take.array(
                    &format!("{p}.input_layernorm.weight"),
                    MlxDType::BF16,
                    &[hidden],
                )?,
                post_norm: take.array(
                    &format!("{p}.post_attention_layernorm.weight"),
                    MlxDType::BF16,
                    &[hidden],
                )?,
                q_norm: take.array(
                    &format!("{p}.self_attn.q_norm.weight"),
                    MlxDType::BF16,
                    &[config.head_dim],
                )?,
                k_norm: take.array(
                    &format!("{p}.self_attn.k_norm.weight"),
                    MlxDType::BF16,
                    &[config.head_dim],
                )?,
                q: take.q4(&format!("{p}.self_attn.q_proj"), q, hidden)?,
                k: take.q4(&format!("{p}.self_attn.k_proj"), kv, hidden)?,
                v: take.q4(&format!("{p}.self_attn.v_proj"), kv, hidden)?,
                o: take.q4(&format!("{p}.self_attn.o_proj"), hidden, q)?,
                gate: take.q4(&format!("{p}.mlp.gate_proj"), config.intermediate, hidden)?,
                up: take.q4(&format!("{p}.mlp.up_proj"), config.intermediate, hidden)?,
                down: take.q4(&format!("{p}.mlp.down_proj"), hidden, config.intermediate)?,
                attn_kernel,
                attn_base,
                mlp_kernel,
                mlp_base,
            });
        }
        let pred = take
            .array(
                "candidate_selector.predecessor_codebook.weight",
                MlxDType::BF16,
                &[config.vocab, config.selector_rank],
            )?
            .cast(MlxDType::F32)?
            .to_f32_vec()?;
        let succ = take
            .array(
                "candidate_selector.successor_codebook.weight",
                MlxDType::BF16,
                &[config.vocab, config.selector_rank],
            )?
            .cast(MlxDType::F32)?
            .to_f32_vec()?;
        // `[rank, H]` Linear weight; store `[H, rank]` for `hidden @ W^T`.
        let hidden_proj = take
            .array(
                "candidate_selector.hidden_projection.weight",
                MlxDType::BF16,
                &[config.selector_rank, hidden],
            )?
            .transpose(&[1, 0])?
            .cast(MlxDType::F32)?;
        hidden_proj.eval()?;
        take.finish()?;
        Ok(Self {
            fc,
            hidden_norm,
            norm,
            layers,
            pred,
            succ,
            hidden_proj,
            rank: config.selector_rank,
            top_k: config.selector_top_k,
        })
    }
}

#[derive(Clone, Default)]
struct LayerCache {
    keys: Option<Array>,
    values: Option<Array>,
}

struct Dflash {
    config: DflashConfig,
    weights: Weights,
    stream: Stream,
    caches: Vec<LayerCache>,
    ctx_offset: usize,
}

impl Dflash {
    fn load(dir: &Path, target: &MuseModel) -> Result<Self> {
        let stream = target.stream();
        let json = std::fs::read_to_string(dir.join("config.json"))
            .map_err(|e| err(format!("cannot read DFlash-2 drafter config: {e}")))?;
        let config = DflashConfig::from_json(&json)?;
        if config.vocab != target.vocab_size() || config.hidden != target.hidden_size() {
            return Err(err(
                "DFlash-2 vocabulary and hidden size must match Muse Glimmer",
            ));
        }
        let weights = Weights::load(&config, dir, &stream)?;
        let caches = vec![LayerCache::default(); config.layers];
        Ok(Self {
            config,
            weights,
            stream,
            caches,
            ctx_offset: 0,
        })
    }

    fn reset(&mut self) {
        self.caches = vec![LayerCache::default(); self.config.layers];
        self.ctx_offset = 0;
    }

    fn block_size(&self) -> usize {
        self.config.block_size
    }

    fn scalar_i32(&self, value: i32) -> Result<Array> {
        Array::from_i32(&self.stream, &[1], &[value])
    }

    /// Grouped dynamic causal convolution over the length axis.
    /// `hidden [b, l, H]`, `dynamic [b, l, K, G]`, `base [K, H]`.
    fn grouped_conv(hidden: &Array, dynamic: &Array, base: &Array, group: usize) -> Result<Array> {
        let stream = hidden.stream().clone();
        let (b, l, h) = (hidden.shape()[0], hidden.shape()[1], hidden.shape()[2]);
        let groups = h / group;
        let dtype = hidden.dtype();
        let blocks = hidden.reshape(&[b, l, groups, group])?;
        let taps = base.shape()[0];
        let dynr = dynamic.reshape(&[b, l, taps, groups, 1])?;
        let mut out = Array::zeros(&stream, &[b, l, groups, group], dtype)?;
        for o in 0..taps {
            let values = if o == 0 {
                blocks.clone()
            } else {
                let zeros = Array::zeros(&stream, &[b, o, groups, group], dtype)?;
                Array::concat(&[&zeros, &blocks.slice_axis(1, 0, l - o)?], 1)?
            };
            let base_o = base
                .slice_axis(0, o, o + 1)?
                .reshape(&[1, 1, groups, group])?;
            let dyn_o = dynr.slice_axis(2, o, o + 1)?.reshape(&[b, l, groups, 1])?;
            let kernel = base_o.add(&dyn_o)?;
            out = out.add(&kernel.mul(&values)?)?;
        }
        out.reshape(&[b, l, h])
    }

    fn prepare_conv(
        xn: &Array,
        kernel_w: &Array,
        base: &Array,
        cfg: &DflashConfig,
    ) -> Result<(Array, Array)> {
        let (b, l) = (xn.shape()[0], xn.shape()[1]);
        let groups = cfg.hidden / cfg.conv_group;
        let dynm = xn
            .matmul(kernel_w)?
            .reshape(&[b, l, 2, cfg.conv_kernel, groups])?;
        let c0 = dynm
            .slice_axis(2, 0, 1)?
            .reshape(&[b, l, cfg.conv_kernel, groups])?;
        let c1 = dynm
            .slice_axis(2, 1, 2)?
            .reshape(&[b, l, cfg.conv_kernel, groups])?;
        let base_first = base
            .slice_axis(0, 0, 1)?
            .reshape(&[cfg.conv_kernel, cfg.hidden])?;
        let prepared = Self::grouped_conv(xn, &c0, &base_first, cfg.conv_group)?;
        Ok((prepared, c1))
    }

    fn finish_conv(out: &Array, kernel: &Array, base: &Array, cfg: &DflashConfig) -> Result<Array> {
        let base_second = base
            .slice_axis(0, 1, 2)?
            .reshape(&[cfg.conv_kernel, cfg.hidden])?;
        Self::grouped_conv(out, kernel, &base_second, cfg.conv_group)
    }

    fn draft_tree(
        &mut self,
        model: &MuseModel,
        anchor: u32,
        ctx: &Array,
        block: usize,
        budget: usize,
    ) -> Result<ProposalTree> {
        if block == 0 || block > self.block_size() {
            return Err(err("invalid DFlash-2 proposal depth"));
        }
        if block == 1 {
            return Ok(ProposalTree {
                tokens: vec![anchor],
                parents: vec![0],
            });
        }
        let cfg = self.config.clone();
        let proposals = block - 1;
        let stream = &self.stream;
        // Inputs are [anchor, mask, ...].
        let inputs: Vec<i32> = std::iter::once(anchor as i32)
            .chain(std::iter::repeat(self.config.mask_token as i32).take(proposals))
            .collect();
        let in_ids = Array::from_i32(stream, &[1, block], &inputs)?;
        let mut h = model.embed_ids(&in_ids)?.reshape(&[1, block, cfg.hidden])?;

        let s = ctx.shape()[1];
        let h_ctx = self
            .weights
            .fc
            .apply(ctx)?
            .fast_rms_norm(&self.weights.hidden_norm, EPS)?;

        let scale = (cfg.head_dim as f64).powf(-0.5) as f32;
        let layers = self.weights.layers.clone();
        for (i, layer) in layers.iter().enumerate() {
            let residual = h.clone();
            let xn = h.fast_rms_norm(&layer.input_norm, EPS)?;
            let (x_conv, kern_a) =
                Self::prepare_conv(&xn, &layer.attn_kernel, &layer.attn_base, &cfg)?;
            let attn = self.attention(layer, i, &x_conv, &h_ctx, s, block, scale)?;
            h = residual.add(&Self::finish_conv(&attn, &kern_a, &layer.attn_base, &cfg)?)?;

            let residual2 = h.clone();
            let xn2 = h.fast_rms_norm(&layer.post_norm, EPS)?;
            let (x_conv2, kern_b) =
                Self::prepare_conv(&xn2, &layer.mlp_kernel, &layer.mlp_base, &cfg)?;
            let gate = layer.gate.apply(&x_conv2)?;
            let up = layer.up.apply(&x_conv2)?;
            let mlp = layer.down.apply(&gate.mul(&gate.sigmoid()?)?.mul(&up)?)?;
            h = residual2.add(&Self::finish_conv(&mlp, &kern_b, &layer.mlp_base, &cfg)?)?;
        }

        let hidden = h.fast_rms_norm(&self.weights.norm, EPS)?;
        let prop_hidden = hidden.slice_axis(1, 1, block)?; // [1, proposals, H]
        let logits = model.raw_lm_head(&prop_hidden)?; // [1, proposals, V]
        let k = self.weights.top_k;
        if k == 0 || k > cfg.vocab || logits.shape() != [1, proposals, cfg.vocab] {
            return Err(err("invalid DFlash-2 selector geometry"));
        }
        // Argpartition yields local indices in [0, V). Bound the full extent
        // so even the last row's offset plus V - 1 fits the signed take index.
        let extent = proposals
            .checked_mul(cfg.vocab)
            .filter(|&n| n <= i32::MAX as usize)
            .ok_or_else(|| err("DFlash-2 selector indices exceed i32"))?;
        let order = logits.argpartition(cfg.vocab - k, -1)?;
        let cand = order
            .slice_axis(2, cfg.vocab - k, cfg.vocab)?
            .cast(MlxDType::U32)?
            .contiguous()?;
        let offsets: Vec<i32> = (0..proposals).map(|r| (r * cfg.vocab) as i32).collect();
        let stream = &self.stream;
        let bases = Array::from_i32(stream, &[1, proposals, 1], &offsets)?;
        let indices = cand.cast(MlxDType::I32)?.add(&bases)?;
        let scores = logits
            .reshape(&[extent])?
            .take(&indices, 0)?
            .cast(MlxDType::F32)?;

        // Only the proposal rows (no anchor). Both operands are F32, though
        // Metal may reduce the hidden dimension in a different order.
        let projected = prop_hidden
            .reshape(&[proposals, cfg.hidden])?
            .cast(MlxDType::F32)?
            .matmul(&self.weights.hidden_proj)?;
        stream.eval(&[cand.clone(), scores.clone(), projected.clone()])?;
        let cand_bytes = cand.to_bytes_ready()?;
        let cand: Vec<u32> = cand_bytes
            .chunks_exact(4)
            .map(|b| u32::from_ne_bytes([b[0], b[1], b[2], b[3]]))
            .collect();
        if anchor as usize >= cfg.vocab || cand.iter().any(|&id| id as usize >= cfg.vocab) {
            return Err(err("DFlash-2 selector token outside codebook"));
        }
        let hp = projected.to_f32_vec()?;
        let scores = scores.to_f32_vec()?;
        ProposalTree::build(anchor, block, budget, |row, predecessor| {
            self.score_row(&hp, &scores, &cand, row, predecessor)
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn attention(
        &mut self,
        layer: &Layer,
        idx: usize,
        x: &Array,
        h_ctx: &Array,
        s: usize,
        block: usize,
        scale: f32,
    ) -> Result<Array> {
        let cfg = self.config.clone();
        let heads = cfg.heads;
        let kv_heads = cfg.kv_heads;
        let hd = cfg.head_dim;
        // commit_context already counted the s pending rows. Rotate their keys
        // from the stored prefix, so block Q/K start at ctx_off + s.
        let ctx_off = self
            .ctx_offset
            .checked_sub(s)
            .ok_or_else(|| err("DFlash-2 pending context exceeds committed rows"))?;

        // Context K/V from the shared hidden context, appended to the draft cache.
        let ck = layer
            .k
            .apply(h_ctx)?
            .reshape(&[1, s, kv_heads, hd])?
            .fast_rms_norm(&layer.k_norm, EPS)?
            .transpose(&[0, 2, 1, 3])?
            .rope(&self.scalar_i32(ctx_off as i32)?, hd, false, ROPE_BASE, 1.0)?;
        let cv = layer
            .v
            .apply(h_ctx)?
            .reshape(&[1, s, kv_heads, hd])?
            .transpose(&[0, 2, 1, 3])?;
        let cache = &self.caches[idx];
        let ckeys = match &cache.keys {
            Some(prev) => Array::concat(&[prev, &ck], 2)?,
            None => ck.clone(),
        };
        let cvalues = match &cache.values {
            Some(prev) => Array::concat(&[prev, &cv], 2)?,
            None => cv.clone(),
        };
        self.caches[idx] = LayerCache {
            keys: Some(ckeys.clone()),
            values: Some(cvalues.clone()),
        };

        // Proposal Q/K/V from the convolved block input, positioned after context.
        let q = layer
            .q
            .apply(x)?
            .reshape(&[1, block, heads, hd])?
            .fast_rms_norm(&layer.q_norm, EPS)?
            .transpose(&[0, 2, 1, 3])?
            .rope(
                &self.scalar_i32((ctx_off + s) as i32)?,
                hd,
                false,
                ROPE_BASE,
                1.0,
            )?;
        let pk = layer
            .k
            .apply(x)?
            .reshape(&[1, block, kv_heads, hd])?
            .fast_rms_norm(&layer.k_norm, EPS)?
            .transpose(&[0, 2, 1, 3])?
            .rope(
                &self.scalar_i32((ctx_off + s) as i32)?,
                hd,
                false,
                ROPE_BASE,
                1.0,
            )?;
        let pv = layer
            .v
            .apply(x)?
            .reshape(&[1, block, kv_heads, hd])?
            .transpose(&[0, 2, 1, 3])?;
        let keys = Array::concat(&[&ckeys, &pk], 2)?;
        let values = Array::concat(&[&cvalues, &pv], 2)?;
        let attn = q.sdpa(&keys, &values, scale, false, None)?;
        let merged = attn
            .transpose(&[0, 2, 1, 3])?
            .reshape(&[1, block, heads * hd])?;
        layer.o.apply(&merged)
    }

    /// Rescore the same shortlist for each predecessor, preserving tie order.
    fn score_row(
        &self,
        projected: &[f32],
        scores: &[f32],
        candidates: &[u32],
        r: usize,
        predecessor: u32,
    ) -> Vec<(u32, f32)> {
        let rank = self.weights.rank;
        let k = self.weights.top_k;
        let log_row = &scores[r * k..(r + 1) * k];
        let cand = &candidates[r * k..(r + 1) * k];
        let hp = &projected[r * rank..(r + 1) * rank];
        let p = predecessor as usize * rank;
        let pred = &self.weights.pred[p..p + rank];
        let mut shared = vec![0f32; rank];
        for t in 0..rank {
            shared[t] = pred[t] * hp[t];
        }
        let mut choices = Vec::with_capacity(k);
        for (ci, &token) in cand.iter().enumerate() {
            let i = token as usize * rank;
            let succ = &self.weights.succ[i..i + rank];
            let mut edge = 0f32;
            for t in 0..rank {
                edge += shared[t] * succ[t];
            }
            choices.push((token, log_row[ci] + edge));
        }
        choices
    }

    /// Count committed rows before the next draft appends their context K/V.
    fn commit_context(&mut self, rows: usize) {
        self.ctx_offset += rows;
    }
}

fn row_argmax(logits: &Array, rows: usize) -> Result<Vec<u32>> {
    let a = logits.argmax(-1)?.cast(MlxDType::U32)?.to_bytes()?;
    if a.len() != rows * 4 {
        return Err(err("argmax byte count mismatch"));
    }
    Ok(a.chunks_exact(4)
        .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect())
}

const DEPTH: usize = 8;

/// A Muse Glimmer text decoder with an explicitly supplied DFlash-2 checkpoint.
/// The target verifies each branch before committing its KV rows. Batched
/// reductions can select a different token from single-row greedy decoding.
pub struct SpeculativeDecoder {
    model: MuseModel,
    drafter: Dflash,
}

impl SpeculativeDecoder {
    /// Load both checkpoints on the first Metal device.
    pub fn load(dir: &Path, draft_dir: &Path) -> Result<Self> {
        let json = std::fs::read_to_string(dir.join("config.json"))
            .map_err(|e| err(format!("cannot read Muse Glimmer config: {e}")))?;
        let config = MuseConfig::from_json(&json)?;
        if config.layers <= TAP_LAYERS[TAP_LAYERS.len() - 1] {
            return Err(err("Muse Glimmer checkpoint lacks DFlash-2 tap layers"));
        }
        let model = MuseModel::new(config, dir, MlxBackend::new(0)?)?;
        let drafter = Dflash::load(draft_dir, &model)?;
        Ok(Self { model, drafter })
    }

    /// Start a fresh request and return exactly `max_new` tokens without EOS stopping.
    pub fn generate(&mut self, prompt: &[u32], max_new: usize) -> Result<Vec<u32>> {
        if prompt.is_empty() || max_new == 0 {
            return Err(err(
                "expected a nonempty prompt and a positive output length",
            ));
        }
        let Self { model, drafter } = self;
        model.reset();
        drafter.reset();
        let prompt_len = prompt.len();
        // The uncommitted tree may extend past the last requested output.
        model.ensure_capacity(prompt_len.saturating_add(max_new).saturating_add(DEPTH + 2))?;

        let pre = model.step_capture(prompt, 0, true)?;
        let mut ctx = model
            .last_taps
            .clone()
            .ok_or_else(|| err("target taps missing after prefill"))?;
        let first = row_argmax(&pre, 1)?[0];
        drafter.commit_context(prompt_len);

        let mut tokens: Vec<u32> = vec![first];
        let mut bonus = first;

        let mut cycles = 0usize;
        let mut history = BranchHistory::default();
        while tokens.len() < max_new {
            let remaining = max_new - tokens.len();
            let bs = DEPTH.min(remaining).max(2);
            // With one output left only the root prediction is consumed.
            let budget = if remaining > 1 { 2 * bs } else { bs };
            let mut tree = drafter.draft_tree(model, bonus, &ctx, bs, budget)?;
            let branched = tree.tokens.len() > bs;
            if branched {
                let keep = history.substitute(&mut tree, bs, prompt, &tokens)?;
                history.extend_terminal(&mut tree, keep, bs, remaining, prompt, &tokens);
            }
            let vstart = model.position();
            #[cfg(test)]
            let prefix = model.cache_bytes()?;
            let vlogits = if tree.tokens.len() == bs {
                model.step_capture(&tree.tokens, vstart, false)?
            } else {
                model.step_tree(&tree.tokens, &tree.parents)?
            };
            let vtokens = row_argmax(&vlogits, tree.tokens.len())?;
            let (rows, new_tokens) = tree.walk(&vtokens, remaining);
            if branched {
                history.remember(&tree, prompt, &tokens, &vtokens, &rows, cycles + 1);
            }
            let consumed = rows.len();
            #[cfg(test)]
            let (physical, taps) = (model.cache_bytes()?, model.last_taps.clone().unwrap());
            ctx = model.commit_path(vstart, &rows)?;
            drafter.commit_context(consumed);
            bonus = *new_tokens.last().ok_or_else(|| err("empty verify block"))?;

            #[cfg(test)]
            {
                model.check_commit(vstart, &rows, &prefix, &physical, &taps)?;
                assert_eq!(model.position(), drafter.ctx_offset);
                assert_eq!(ctx.shape()[1], consumed);
                for layer in &drafter.caches {
                    assert_eq!(layer.keys.as_ref().unwrap().shape()[2], vstart);
                    assert_eq!(layer.values.as_ref().unwrap().shape()[2], vstart);
                }
            }

            cycles += 1;
            tokens.extend(new_tokens);
        }
        Ok(tokens)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_invalid_draft_geometry() {
        let mut config = serde_json::json!({
            "hidden_size":6656,"intermediate_size":19968,"num_hidden_layers":5,
            "num_attention_heads":32,"num_key_value_heads":8,"head_dim":128,
            "vocab_size":202048, "dflash_config":{
                "block_size":16,"mask_token_id":201818,"target_layer_ids":[1,13,25,37,49],
                "conv_kernel_size":2,"conv_group_size":16,"selector_rank":256,"selector_top_k":16
            }
        });
        assert!(DflashConfig::from_json(&config.to_string()).is_ok());
        config["num_key_value_heads"] = 0.into();
        assert!(DflashConfig::from_json(&config.to_string()).is_err());
        config["num_key_value_heads"] = 8.into();
        config["dflash_config"]["target_layer_ids"][2] = 26.into();
        assert!(DflashConfig::from_json(&config.to_string()).is_err());
    }

    #[test]
    #[ignore = "requires MODEL and MUSE_DRAFT checkpoints on Apple silicon"]
    fn reuses_the_decoder_across_requests() -> Result<()> {
        let root = std::env::var("MODEL").unwrap();
        let draft = std::env::var("MUSE_DRAFT").unwrap();
        let dir = Path::new(&root);
        let tokenizer = apxinf_tokenizer::Tokenizer::from_file(dir.join("tokenizer.json"))?;
        let prompt = tokenizer.encode("What causes tides?")?;
        let mut decoder = SpeculativeDecoder::load(dir, Path::new(&draft))?;
        decoder.model.check_branch_fixture()?;
        assert!(decoder.generate(&[], 1).is_err());
        assert!(decoder.generate(&prompt, 0).is_err());
        assert!(decoder.generate(&prompt, usize::MAX).is_err());
        let first = decoder.generate(&prompt, 16)?;
        assert_eq!(first.len(), 16);
        assert_eq!(decoder.model.position(), prompt.len() + 15);
        let longer = decoder.generate(&prompt, 24)?;
        assert_eq!(longer.len(), 24);
        assert_eq!(first, decoder.generate(&prompt, 16)?);
        assert_eq!(decoder.generate(&prompt, 1)?, first[..1]);
        Ok(())
    }
}
