//! Native Metal/MLX DFlash2 speculative draft model for Qwen4-35B-A3B.
//!
//! - Target conditioning taps from shifted layers `[20, 24, 28, 32, 36]` (`val + 1`).
//! - Intra-block causal attention mask (`is_causal = true`) + sliding window 2048.
//! - Shared `embed_tokens` and `lm_head` borrowed from the target `Qwen4Model`.
//! - `CandidateSelector` top-16 greedy path walk executed on GPU in the same graph.

use super::model::Qwen4Model;
use super::weights::QuantizedLinear;
use apxinf_core::{Error, Result};
use apxinf_mlx::{load_safetensors, Array, MlxDType, Stream};
use serde::Deserialize;
use std::collections::HashMap;
use std::path::Path;
use std::time::Instant;

#[derive(Debug, Clone, Deserialize)]
pub struct DFlash2InnerConfig {
    pub block_size: usize,
    pub target_layer_ids: Vec<usize>,
    pub mask_token_id: u32,
    pub conv_kernel_size: usize,
    pub conv_group_size: usize,
    pub selector_rank: usize,
    pub selector_top_k: usize,
}

#[derive(Debug, Clone, Deserialize)]
pub struct DFlash2Config {
    pub hidden_size: usize,
    pub vocab_size: usize,
    pub num_hidden_layers: usize,
    pub intermediate_size: usize,
    pub rms_norm_eps: f32,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub sliding_window: usize,
    pub rope_theta: f32,
    pub is_causal: bool,
    pub dflash_config: DFlash2InnerConfig,
}

impl DFlash2Config {
    pub fn from_dir(dir: &Path) -> Result<Self> {
        let raw = std::fs::read_to_string(dir.join("config.json"))
            .map_err(|e| Error::Other(format!("cannot read DFlash2 config.json: {e}")))?;
        let cfg: Self = serde_json::from_str(&raw)
            .map_err(|e| Error::Other(format!("invalid DFlash2 config.json: {e}")))?;
        if cfg.dflash_config.conv_group_size == 0 || cfg.hidden_size % cfg.dflash_config.conv_group_size != 0 {
            return Err(Error::Other(
                "DFlash2 hidden_size must be divisible by conv_group_size".into(),
            ));
        }
        Ok(cfg)
    }

    /// Shifted target tap layers (`val + 1`, i.e. `[20, 24, 28, 32, 36]`).
    pub fn shifted_tap_layers(&self) -> Vec<usize> {
        self.dflash_config
            .target_layer_ids
            .iter()
            .map(|&id| id + 1)
            .collect()
    }

    fn conv_num_groups(&self) -> usize {
        self.hidden_size / self.dflash_config.conv_group_size
    }
}

struct DraftLayerWeights {
    input_layernorm: Array,
    attn_conv_proj_t: Array,
    attn_conv_base_in: Array,
    attn_conv_base_out: Array,
    q_proj_t: Array,
    k_proj_t: Array,
    v_proj_t: Array,
    o_proj_t: Array,
    q_norm: Array,
    k_norm: Array,
    post_attention_layernorm: Array,
    mlp_conv_proj_t: Array,
    mlp_conv_base_in: Array,
    mlp_conv_base_out: Array,
    mlp: DraftMlp,
}

enum DraftMlp {
    Bf16([Array; 3]),
    W4([QuantizedLinear; 3]),
}

impl DraftMlp {
    fn forward(&self, input: &Array) -> Result<Array> {
        match self {
            Self::Bf16([gate, up, down]) => {
                silu(&input.matmul(gate)?)?.mul(&input.matmul(up)?)?.matmul(down)
            }
            Self::W4([gate, up, down]) => {
                down.call(&silu(&gate.call(input)?)?.mul(&up.call(input)?)?)
            }
        }
    }
}

/// Verification strategy for DFlash2 speculative decoding.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DFlash2VerifyMode {
    /// Decode-shaped per-position `M=1` verification using `Qwen4Model::step`
    /// with early exit on first mismatch. Guarantees bit-exact parity with the
    /// no-draft lossless decode path (`rollback_ms = 0`).
    PerPositionExact,
    /// Batched multi-row `verify_rows_greedy_with_taps` + `rollback_rows`.
    /// Diagnostic only: `M >= 2` GEMM/SDPA accumulation order differs from `M=1`
    /// GEMV, flipping top-8 MoE router choices and failing strict bit-exactness.
    BatchedDiagnostic,
}

#[derive(Debug, Clone)]
pub struct DFlash2StepMetrics {
    pub block_size: usize,
    pub proposals_per_step: usize,
    pub verify_mode: DFlash2VerifyMode,
    pub ttft_ms: f64,
    pub prefill_ctx_ms: f64,
    pub decode_wall_ms: f64,
    pub draft_ms: f64,
    pub draft_ctx_ms: f64,
    pub verify_ms: f64,
    pub rollback_ms: f64,
    pub steps: usize,
    pub emitted_spec_tokens: usize,
    pub accepted_proposals: usize,
    pub mean_al: f64,
    pub accept_hist: Vec<usize>,
    pub generated_tokens: Vec<u32>,
}

pub struct DFlash2Draft {
    fast_selector: Option<std::rc::Rc<apxinf_mlx::DFlashKernels>>,
    stream: Stream,
    config: DFlash2Config,
    fc_t: Array,
    hidden_norm: Array,
    norm: Array,
    layers: Vec<DraftLayerWeights>,
    selector_hidden_proj_t: Array,
    pred_codebook: Array,
    succ_codebook: Array,
    /// Per-layer cached context `(K, V)` each `[1, num_kv_heads, ctx_len, head_dim]` BF16.
    kv_cache: Vec<Option<(Array, Array)>>,
}

fn take_w(map: &mut HashMap<String, Array>, name: &str) -> Result<Array> {
    map.remove(name)
        .ok_or_else(|| Error::Other(format!("missing DFlash2 tensor '{name}'")))
}

fn silu(x: &Array) -> Result<Array> {
    x.mul(&x.sigmoid()?)
}

fn split_base_kernel(
    base: &Array,
    taps: usize,
    num_groups: usize,
    group_size: usize,
) -> Result<(Array, Array)> {
    // base_kernel shape: [2, taps, hidden_size]
    let b0 = base
        .slice_axis(0, 0, 1)?
        .reshape(&[1, 1, taps, num_groups, group_size])?
        .contiguous()?;
    let b1 = base
        .slice_axis(0, 1, 2)?
        .reshape(&[1, 1, taps, num_groups, group_size])?
        .contiguous()?;
    Ok((b0, b1))
}

fn grouped_dynamic_conv(
    stream: &Stream,
    hidden: &Array,
    delta: &Array,
    base_5d: &Array,
    taps: usize,
    num_groups: usize,
    group_size: usize,
) -> Result<Array> {
    let [b, l, h] = *hidden.shape() else {
        return Err(Error::Other("grouped_dynamic_conv expects [B, L, H]".into()));
    };
    let blocks = hidden.reshape(&[b, l, num_groups, group_size])?;
    let delta_5d = delta.reshape(&[b, l, taps, num_groups, 1])?;
    let coeff = base_5d.cast(hidden.dtype())?.add(&delta_5d)?;
    let c0 = coeff.slice_axis(2, 0, 1)?.squeeze(&[2])?;
    let mut out = c0.mul(&blocks)?;
    if taps > 1 {
        let c1 = coeff.slice_axis(2, 1, 2)?.squeeze(&[2])?;
        let zeros = Array::zeros(stream, &[b, 1, num_groups, group_size], hidden.dtype())?;
        let shifted = if l > 1 {
            let prev = blocks.slice_axis(1, 0, l - 1)?;
            Array::concat(&[&zeros, &prev], 1)?
        } else {
            zeros
        };
        out = out.add(&c1.mul(&shifted)?)?;
    }
    out.reshape(&[b, l, h])
}

impl DFlash2Draft {
    pub fn load(stream: Stream, draft_dir: &Path) -> Result<Self> {
        Self::load_inner(stream, draft_dir, None)
    }

    pub fn load_w4(stream: Stream, draft_dir: &Path) -> Result<Self> {
        let selector = apxinf_mlx::DFlashKernels::new(&stream)?;
        Self::load_inner(stream, draft_dir, Some(selector))
    }

    fn load_inner(
        stream: Stream,
        draft_dir: &Path,
        fast_selector: Option<std::rc::Rc<apxinf_mlx::DFlashKernels>>,
    ) -> Result<Self> {
        let config = DFlash2Config::from_dir(draft_dir)?;
        if fast_selector.is_some()
            && (config.dflash_config.selector_top_k != 16 || config.dflash_config.selector_rank != 256)
        {
            return Err(Error::Other("W4 draft requires a top-16, rank-256 selector".into()));
        }
        let st_path = draft_dir.join("model.safetensors");
        let mut raw = load_safetensors(&stream, &[st_path], |_| true)?;
        let taps = config.dflash_config.conv_kernel_size;
        let num_groups = config.conv_num_groups();
        let group_size = config.dflash_config.conv_group_size;

        let fc_t = take_w(&mut raw, "fc.weight")?
            .transpose(&[1, 0])?
            .contiguous()?;
        let hidden_norm = take_w(&mut raw, "hidden_norm.weight")?;
        let norm = take_w(&mut raw, "norm.weight")?;
        let selector_hidden_proj_t = take_w(&mut raw, "candidate_selector.hidden_projection.weight")?
            .transpose(&[1, 0])?
            .contiguous()?;
        let pred_codebook = take_w(&mut raw, "candidate_selector.predecessor_codebook")?;
        let succ_codebook = take_w(&mut raw, "candidate_selector.successor_codebook")?;

        let mut layers = Vec::with_capacity(config.num_hidden_layers);
        let mut to_eval: Vec<Array> = vec![
            fc_t.clone(),
            hidden_norm.clone(),
            norm.clone(),
            selector_hidden_proj_t.clone(),
            pred_codebook.clone(),
            succ_codebook.clone(),
        ];

        for i in 0..config.num_hidden_layers {
            let lp = format!("layers.{i}");
            let ap = format!("{lp}.self_attn");
            let input_layernorm = take_w(&mut raw, &format!("{lp}.input_layernorm.weight"))?;
            let attn_conv_proj_t =
                take_w(&mut raw, &format!("{lp}.attention_conv.kernel_projection.weight"))?
                    .transpose(&[1, 0])?
                    .contiguous()?;
            let attn_base = take_w(&mut raw, &format!("{lp}.attention_conv.base_kernel"))?;
            let (attn_conv_base_in, attn_conv_base_out) =
                split_base_kernel(&attn_base, taps, num_groups, group_size)?;

            let q_proj_t = take_w(&mut raw, &format!("{ap}.q_proj.weight"))?
                .transpose(&[1, 0])?
                .contiguous()?;
            let k_proj_t = take_w(&mut raw, &format!("{ap}.k_proj.weight"))?
                .transpose(&[1, 0])?
                .contiguous()?;
            let v_proj_t = take_w(&mut raw, &format!("{ap}.v_proj.weight"))?
                .transpose(&[1, 0])?
                .contiguous()?;
            let o_proj_t = take_w(&mut raw, &format!("{ap}.o_proj.weight"))?
                .transpose(&[1, 0])?
                .contiguous()?;
            let q_norm = take_w(&mut raw, &format!("{ap}.q_norm.weight"))?;
            let k_norm = take_w(&mut raw, &format!("{ap}.k_norm.weight"))?;

            let post_attention_layernorm =
                take_w(&mut raw, &format!("{lp}.post_attention_layernorm.weight"))?;
            let mlp_conv_proj_t =
                take_w(&mut raw, &format!("{lp}.mlp_conv.kernel_projection.weight"))?
                    .transpose(&[1, 0])?
                    .contiguous()?;
            let mlp_base = take_w(&mut raw, &format!("{lp}.mlp_conv.base_kernel"))?;
            let (mlp_conv_base_in, mlp_conv_base_out) =
                split_base_kernel(&mlp_base, taps, num_groups, group_size)?;

            let gate = take_w(&mut raw, &format!("{lp}.mlp.gate_proj.weight"))?;
            let up = take_w(&mut raw, &format!("{lp}.mlp.up_proj.weight"))?;
            let down = take_w(&mut raw, &format!("{lp}.mlp.down_proj.weight"))?;
            let mlp = if fast_selector.is_some() {
                let pack = |weight: &Array| QuantizedLinear::from_bf16(&stream, weight, 64, 4);
                DraftMlp::W4([pack(&gate)?, pack(&up)?, pack(&down)?])
            } else {
                let weights = [
                    gate.transpose(&[1, 0])?.contiguous()?,
                    up.transpose(&[1, 0])?.contiguous()?,
                    down.transpose(&[1, 0])?.contiguous()?,
                ];
                to_eval.extend(weights.iter().cloned());
                DraftMlp::Bf16(weights)
            };

            to_eval.extend([
                attn_conv_proj_t.clone(),
                attn_conv_base_in.clone(),
                attn_conv_base_out.clone(),
                q_proj_t.clone(),
                k_proj_t.clone(),
                v_proj_t.clone(),
                o_proj_t.clone(),
                mlp_conv_proj_t.clone(),
                mlp_conv_base_in.clone(),
                mlp_conv_base_out.clone(),
            ]);

            layers.push(DraftLayerWeights {
                input_layernorm,
                attn_conv_proj_t,
                attn_conv_base_in,
                attn_conv_base_out,
                q_proj_t,
                k_proj_t,
                v_proj_t,
                o_proj_t,
                q_norm,
                k_norm,
                post_attention_layernorm,
                mlp_conv_proj_t,
                mlp_conv_base_in,
                mlp_conv_base_out,
                mlp,
            });
        }

        stream.eval(&to_eval)?;
        let kv_cache = vec![None; config.num_hidden_layers];
        Ok(Self {
            fast_selector,
            stream,
            config,
            fc_t,
            hidden_norm,
            norm,
            layers,
            selector_hidden_proj_t,
            pred_codebook,
            succ_codebook,
            kv_cache,
        })
    }

    pub fn config(&self) -> &DFlash2Config {
        &self.config
    }

    pub fn reset(&mut self) {
        for slot in &mut self.kv_cache {
            *slot = None;
        }
    }

    /// Project target taps `[1, N, 5 * H]` and append their K/V to the sliding-window cache.
    pub fn append_target_taps(&mut self, target_taps: &Array, start_pos: usize) -> Result<()> {
        let [b, n, _] = *target_taps.shape() else {
            return Err(Error::Other("target_taps must be [1, N, 5*H]".into()));
        };
        if n == 0 {
            return Ok(());
        }
        let ctx_hidden = target_taps
            .matmul(&self.fc_t)?
            .fast_rms_norm(&self.hidden_norm, self.config.rms_norm_eps)?;
        let offset = Array::from_i32(&self.stream, &[], &[start_pos as i32])?;
        let n_kv = self.config.num_key_value_heads;
        let hd = self.config.head_dim;
        let sw = self.config.sliding_window;
        let mut to_eval = Vec::with_capacity(self.layers.len() * 2);

        for (i, layer) in self.layers.iter().enumerate() {
            let k = ctx_hidden
                .matmul(&layer.k_proj_t)?
                .reshape(&[b, n, n_kv, hd])?
                .fast_rms_norm(&layer.k_norm, self.config.rms_norm_eps)?
                .transpose(&[0, 2, 1, 3])?
                .rope(&offset, hd, false, self.config.rope_theta, 1.0)?;
            let v = ctx_hidden
                .matmul(&layer.v_proj_t)?
                .reshape(&[b, n, n_kv, hd])?
                .transpose(&[0, 2, 1, 3])?;

            let (mut k_all, mut v_all) = match self.kv_cache[i].take() {
                Some((old_k, old_v)) => (
                    Array::concat(&[&old_k, &k], 2)?,
                    Array::concat(&[&old_v, &v], 2)?,
                ),
                None => (k, v),
            };
            let len = k_all.shape()[2];
            if len > sw {
                k_all = k_all.slice_axis(2, len - sw, len)?.contiguous()?;
                v_all = v_all.slice_axis(2, len - sw, len)?.contiguous()?;
            }
            to_eval.push(k_all.clone());
            to_eval.push(v_all.clone());
            self.kv_cache[i] = Some((k_all, v_all));
        }
        if self.fast_selector.is_some() && n <= 4 {
            self.stream.async_eval(&to_eval)?;
        } else {
            self.stream.eval(&to_eval)?;
        }
        Ok(())
    }

    /// Propose `config.block_size - 1` draft tokens using causal attention + CandidateSelector.
    pub fn propose(
        &self,
        target: &Qwen4Model,
        anchor_id: u32,
        block_pos: usize,
        use_selector: bool,
    ) -> Result<Vec<u32>> {
        self.propose_with_block_size(
            target,
            anchor_id,
            block_pos,
            use_selector,
            self.config.dflash_config.block_size,
        )
    }

    /// Propose `block_size - 1` draft tokens for an arbitrary `block_size >= 2`.
    pub fn propose_with_block_size(
        &self,
        target: &Qwen4Model,
        anchor_id: u32,
        block_pos: usize,
        use_selector: bool,
        block_size: usize,
    ) -> Result<Vec<u32>> {
        if block_size < 2 {
            return Err(Error::Other("DFlash2 block_size must be >= 2".into()));
        }
        let mask_id = self.config.dflash_config.mask_token_id;
        let mut block_ids = Vec::with_capacity(block_size);
        block_ids.push(anchor_id as i32);
        block_ids.resize(block_size, mask_id as i32);

        let ids_arr = Array::from_i32(&self.stream, &[1, block_size], &block_ids)?;
        let mut h = target.embed_weight().take(&ids_arr, 0)?;

        let ctx_len = self.kv_cache[0]
            .as_ref()
            .map(|(k, _)| k.shape()[2])
            .unwrap_or(0);
        let sw = self.config.sliding_window;
        let use_fast_causal = self.config.is_causal && (ctx_len + block_size <= sw);
        let explicit_mask = if use_fast_causal {
            None
        } else {
            let total_k = ctx_len + block_size;
            let ctx_start = block_pos as isize - ctx_len as isize;
            let mut bytes = vec![0u8; block_size * total_k];
            for qi in 0..block_size {
                let qp = block_pos as isize + qi as isize;
                for ki in 0..total_k {
                    let kp = ctx_start + ki as isize;
                    let ctx_ok = kp < block_pos as isize && (qp - kp) < sw as isize;
                    let blk_ok = if self.config.is_causal {
                        kp >= block_pos as isize && kp <= qp
                    } else {
                        kp >= block_pos as isize
                    };
                    if ctx_ok || blk_ok {
                        bytes[qi * total_k + ki] = 1;
                    }
                }
            }
            Some(Array::from_bytes(
                &self.stream,
                &[1, 1, block_size, total_k],
                MlxDType::U8,
                &bytes,
            )?.cast(MlxDType::Bool)?)
        };

        let offset = Array::from_i32(&self.stream, &[], &[block_pos as i32])?;
        let n_heads = self.config.num_attention_heads;
        let n_kv = self.config.num_key_value_heads;
        let hd = self.config.head_dim;
        let hidden_size = self.config.hidden_size;
        let eps = self.config.rms_norm_eps;
        let scale = (hd as f32).powf(-0.5);
        let taps = self.config.dflash_config.conv_kernel_size;
        let num_groups = self.config.conv_num_groups();
        let group_size = self.config.dflash_config.conv_group_size;

        for (i, layer) in self.layers.iter().enumerate() {
            let residual = h.clone();
            let normed = h.fast_rms_norm(&layer.input_layernorm, eps)?;

            let ac_delta = normed
                .matmul(&layer.attn_conv_proj_t)?
                .reshape(&[1, block_size, 2, taps, num_groups])?;
            let ac_in_delta = ac_delta.slice_axis(2, 0, 1)?.squeeze(&[2])?;
            let ac_out_delta = ac_delta.slice_axis(2, 1, 2)?.squeeze(&[2])?;
            let x_attn = grouped_dynamic_conv(
                &self.stream,
                &normed,
                &ac_in_delta,
                &layer.attn_conv_base_in,
                taps,
                num_groups,
                group_size,
            )?;

            let q = x_attn
                .matmul(&layer.q_proj_t)?
                .reshape(&[1, block_size, n_heads, hd])?
                .fast_rms_norm(&layer.q_norm, eps)?
                .transpose(&[0, 2, 1, 3])?
                .rope(&offset, hd, false, self.config.rope_theta, 1.0)?;
            let kb = x_attn
                .matmul(&layer.k_proj_t)?
                .reshape(&[1, block_size, n_kv, hd])?
                .fast_rms_norm(&layer.k_norm, eps)?
                .transpose(&[0, 2, 1, 3])?
                .rope(&offset, hd, false, self.config.rope_theta, 1.0)?;
            let vb = x_attn
                .matmul(&layer.v_proj_t)?
                .reshape(&[1, block_size, n_kv, hd])?
                .transpose(&[0, 2, 1, 3])?;

            let (k_all, v_all) = match &self.kv_cache[i] {
                Some((ck, cv)) => (Array::concat(&[ck, &kb], 2)?, Array::concat(&[cv, &vb], 2)?),
                None => (kb, vb),
            };
            let attn_out = q
                .sdpa(&k_all, &v_all, scale, use_fast_causal, explicit_mask.as_ref())?
                .transpose(&[0, 2, 1, 3])?
                .reshape(&[1, block_size, hidden_size])?
                .matmul(&layer.o_proj_t)?;
            let attn_out = grouped_dynamic_conv(
                &self.stream,
                &attn_out,
                &ac_out_delta,
                &layer.attn_conv_base_out,
                taps,
                num_groups,
                group_size,
            )?;
            h = residual.add(&attn_out)?;

            let residual = h.clone();
            let normed = h.fast_rms_norm(&layer.post_attention_layernorm, eps)?;
            let mc_delta = normed
                .matmul(&layer.mlp_conv_proj_t)?
                .reshape(&[1, block_size, 2, taps, num_groups])?;
            let mc_in_delta = mc_delta.slice_axis(2, 0, 1)?.squeeze(&[2])?;
            let mc_out_delta = mc_delta.slice_axis(2, 1, 2)?.squeeze(&[2])?;
            let x_mlp = grouped_dynamic_conv(
                &self.stream,
                &normed,
                &mc_in_delta,
                &layer.mlp_conv_base_in,
                taps,
                num_groups,
                group_size,
            )?;
            let mlp_out = layer.mlp.forward(&x_mlp)?;
            let mlp_out = grouped_dynamic_conv(
                &self.stream,
                &mlp_out,
                &mc_out_delta,
                &layer.mlp_conv_base_out,
                taps,
                num_groups,
                group_size,
            )?;
            h = residual.add(&mlp_out)?;
        }

        h = h.fast_rms_norm(&self.norm, eps)?;
        let pred_h = h.slice_axis(1, 1, block_size)?; // [1, 7, 2048] BF16
        let logits = target.lm_head_call(&pred_h)?; // [1, 7, vocab] BF16

        if !use_selector {
            let toks = logits.argmax(-1)?.squeeze(&[0])?.cast(MlxDType::U32)?;
            self.stream.eval(std::slice::from_ref(&toks))?;
            let bytes = toks.to_bytes_ready()?;
            return Ok(bytes
                .chunks_exact(4)
                .map(|b| u32::from_ne_bytes([b[0], b[1], b[2], b[3]]))
                .collect());
        }

        // Top-16 candidates + 7-step CandidateSelector greedy walk in one GPU submit.
        let top_k = self.config.dflash_config.selector_top_k;
        let rank = self.config.dflash_config.selector_rank;
        let n_pred = block_size - 1;

        if let Some(selector) = &self.fast_selector {
            let projection = pred_h.matmul(&self.selector_hidden_proj_t)?.squeeze(&[0])?;
            let selected = selector.select(&logits, &projection, &self.pred_codebook, &self.succ_codebook, anchor_id)?;
            self.stream.eval(std::slice::from_ref(&selected))?;
            return Ok(selected.to_bytes_ready()?.chunks_exact(4)
                .map(|word| u32::from_ne_bytes(word.try_into().unwrap())).collect());
        }

        let logits_f32 = logits.cast(MlxDType::F32)?;
        let part = logits_f32
            .neg()?
            .argpartition(top_k - 1, -1)?
            .slice_axis(2, 0, top_k)?;
        let vals = logits_f32.take_along_axis(&part, -1)?;
        let order = vals.neg()?.argsort(-1)?;
        let cand_ids = part
            .take_along_axis(&order, -1)?
            .squeeze(&[0])?
            .cast(MlxDType::I32)?; // [7, 16] I32
        let unary = vals.take_along_axis(&order, -1)?.squeeze(&[0])?; // [7, 16] F32

        let h_proj = pred_h
            .matmul(&self.selector_hidden_proj_t)?
            .squeeze(&[0])?; // [7, 256] BF16
        let succ = self.succ_codebook.take(&cand_ids, 0)?; // [7, 16, 256] BF16

        let mut prev_id = Array::from_i32(&self.stream, &[1], &[anchor_id as i32])?;
        let mut chosen = Vec::with_capacity(n_pred);
        for pos in 0..n_pred {
            let p_vec = self.pred_codebook.take(&prev_id, 0)?; // [1, 256] BF16
            let hp = h_proj.slice_axis(0, pos, pos + 1)?; // [1, 256] BF16
            let w_p = p_vec.mul(&hp)?; // [1, 256] BF16
            let succ_t = succ
                .slice_axis(0, pos, pos + 1)?
                .reshape(&[top_k, rank])?
                .transpose(&[1, 0])?; // [256, 16] BF16
            let edge = w_p.matmul(&succ_t)?.cast(MlxDType::F32)?.squeeze(&[0])?; // [16] F32
            let u_pos = unary.slice_axis(0, pos, pos + 1)?.squeeze(&[0])?; // [16] F32
            let scores = u_pos.add(&edge)?;
            let best_idx = scores.argmax(-1)?.reshape(&[1])?;
            let c_pos = cand_ids.slice_axis(0, pos, pos + 1)?.squeeze(&[0])?; // [16] I32
            prev_id = c_pos.take(&best_idx, 0)?; // [1] I32
            chosen.push(prev_id.clone());
        }
        let chosen_refs: Vec<&Array> = chosen.iter().collect();
        let out_arr = Array::concat(&chosen_refs, 0)?.cast(MlxDType::U32)?;
        self.stream.eval(std::slice::from_ref(&out_arr))?;
        let bytes = out_arr.to_bytes_ready()?;
        Ok(bytes
            .chunks_exact(4)
            .map(|b| u32::from_ne_bytes([b[0], b[1], b[2], b[3]]))
            .collect())
    }

    /// Run greedy speculative decoding with exact bit-exact per-position
    /// target verification (default qualified path).
    pub fn generate_greedy(
        &mut self,
        target: &mut Qwen4Model,
        prompt_ids: &[u32],
        max_new: usize,
    ) -> Result<DFlash2StepMetrics> {
        self.generate_greedy_with_options(
            target,
            prompt_ids,
            max_new,
            self.config.dflash_config.block_size,
            DFlash2VerifyMode::PerPositionExact,
        )
    }

    /// Run greedy speculative decoding with explicit `block_size` and `verify_mode`.
    pub fn generate_greedy_with_options(
        &mut self,
        target: &mut Qwen4Model,
        prompt_ids: &[u32],
        max_new: usize,
        block_size: usize,
        verify_mode: DFlash2VerifyMode,
    ) -> Result<DFlash2StepMetrics> {
        if max_new == 0 {
            return Err(Error::Other("max_new must be >= 1".into()));
        }
        if block_size < 2 {
            return Err(Error::Other("block_size must be >= 2".into()));
        }
        self.reset();
        target.reset();
        target.set_tap_layers(
            self.config.shifted_tap_layers(),
            Some(self.config.sliding_window),
        )?;

        let result = (|| -> Result<DFlash2StepMetrics> {
            let t_pre = Instant::now();
            let first = target.step(prompt_ids)?;
            let ttft_ms = t_pre.elapsed().as_secs_f64() * 1000.0;

            let t_ctx0 = Instant::now();
            let prefill_taps = target
                .take_captured_taps()?
                .ok_or_else(|| Error::Other("missing prefill taps for DFlash2".into()))?;
            let tap_len = prefill_taps.shape()[1];
            let tap_start_pos = prompt_ids.len().saturating_sub(tap_len);
            self.append_target_taps(&prefill_taps, tap_start_pos)?;
            let prefill_ctx_ms = t_ctx0.elapsed().as_secs_f64() * 1000.0;

            let proposals_per_step = block_size - 1;
            let mut generated = Vec::with_capacity(max_new);
            generated.push(first);
            let mut draft_offset = prompt_ids.len();

            let mut steps = 0usize;
            let mut accepted_proposals = 0usize;
            let mut accept_hist = vec![0usize; block_size];
            let mut draft_ms = 0.0f64;
            let mut draft_ctx_ms = 0.0f64;
            let mut verify_ms = 0.0f64;
            let mut rollback_ms = 0.0f64;

            let t_dec = Instant::now();
            while generated.len() < max_new {
                let anchor = *generated.last().unwrap();
                let remaining = max_new - generated.len();

                let td = Instant::now();
                let proposals =
                    self.propose_with_block_size(target, anchor, draft_offset, true, block_size)?;
                draft_ms += td.elapsed().as_secs_f64() * 1000.0;

                let n_prop = proposals.len().min(remaining);

                match verify_mode {
                    DFlash2VerifyMode::PerPositionExact => {
                        let tv = Instant::now();
                        target.clear_captured_taps();
                        let mut preds = Vec::with_capacity(1 + n_prop);
                        preds.push(target.step(&[anchor])?);
                        let mut acc = 0usize;
                        for j in 0..n_prop {
                            if preds[j] == proposals[j] {
                                acc += 1;
                                if j + 1 < remaining {
                                    preds.push(target.step(&[proposals[j]])?);
                                } else {
                                    break;
                                }
                            } else {
                                break;
                            }
                        }
                        verify_ms += tv.elapsed().as_secs_f64() * 1000.0;

                        let emitted_now = (acc + 1).min(remaining);
                        let keep_rows = emitted_now;
                        for j in 0..emitted_now {
                            generated.push(preds[j]);
                        }
                        accept_hist[acc] += 1;
                        accepted_proposals += acc;
                        steps += 1;

                        if generated.len() < max_new {
                            let tc = Instant::now();
                            if let Some(taps) = target.take_captured_taps()? {
                                let kept_taps = if keep_rows == taps.shape()[1] {
                                    taps
                                } else {
                                    taps.slice_axis(1, 0, keep_rows)?
                                };
                                self.append_target_taps(&kept_taps, draft_offset)?;
                            }
                            draft_ctx_ms += tc.elapsed().as_secs_f64() * 1000.0;
                        } else {
                            target.clear_captured_taps();
                        }
                        draft_offset += keep_rows;
                    }
                    DFlash2VerifyMode::BatchedDiagnostic => {
                        let mut verify_ids = Vec::with_capacity(1 + n_prop);
                        verify_ids.push(anchor);
                        verify_ids.extend_from_slice(&proposals[..n_prop]);

                        let tv = Instant::now();
                        let (preds, taps_opt, capture) =
                            target.verify_rows_greedy_with_taps(&verify_ids)?;
                        verify_ms += tv.elapsed().as_secs_f64() * 1000.0;

                        let mut acc = 0usize;
                        for j in 0..n_prop {
                            if preds[j] == proposals[j] {
                                acc += 1;
                            } else {
                                break;
                            }
                        }
                        let emitted_now = (acc + 1).min(remaining);
                        let keep_rows = emitted_now;

                        let tr = Instant::now();
                        target.rollback_rows(capture, keep_rows)?;
                        rollback_ms += tr.elapsed().as_secs_f64() * 1000.0;

                        for j in 0..emitted_now {
                            generated.push(preds[j]);
                        }
                        accept_hist[acc] += 1;
                        accepted_proposals += acc;
                        steps += 1;

                        if generated.len() < max_new {
                            let tc = Instant::now();
                            if let Some(taps) = taps_opt {
                                let kept_taps = if keep_rows == taps.shape()[1] {
                                    taps
                                } else {
                                    taps.slice_axis(1, 0, keep_rows)?
                                };
                                self.append_target_taps(&kept_taps, draft_offset)?;
                            }
                            draft_ctx_ms += tc.elapsed().as_secs_f64() * 1000.0;
                        }
                        draft_offset += keep_rows;
                    }
                }
            }
            let decode_wall_ms = t_dec.elapsed().as_secs_f64() * 1000.0;
            let emitted_spec_tokens = generated.len().saturating_sub(1);
            let mean_al = if steps > 0 {
                emitted_spec_tokens as f64 / steps as f64
            } else {
                0.0
            };

            Ok(DFlash2StepMetrics {
                block_size,
                proposals_per_step,
                verify_mode,
                ttft_ms,
                prefill_ctx_ms,
                decode_wall_ms,
                draft_ms,
                draft_ctx_ms,
                verify_ms,
                rollback_ms,
                steps,
                emitted_spec_tokens,
                accepted_proposals,
                mean_al,
                accept_hist,
                generated_tokens: generated,
            })
        })();

        // Always restore target tap_layers to empty so default path stays clean.
        let _ = target.set_tap_layers(Vec::new(), None);
        result
    }
}
