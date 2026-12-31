//! Native Mistral Large 5 forward pass and hybrid GDP / Sparse MQA request state.

use super::config::{Config, LayerSpec, TextConfig, Variant};
use super::weights::{
    DenseFfnWeights, FfnWeights, GdpWeights, IndexerWeights, LayerWeights, LinearWeight,
    MixerWeights, MoeWeights, SparseMqaWeights, Weights,
};
use crate::llm_trait::{
    LlmInput, LlmTrait, TextCompilationScope, TextPreparationState, TextPreparationStatus,
};
use apxinf_core::{Backend, Device, Error, Result, Tensor};
use apxinf_loader::ModelConfig;
use apxinf_mlx::fusions::{
    Affine8DecodeHead, CausalConvWindowK4, ClampedRelu2, DualWideResidualReadRmsNorm,
    GatedDeltaProductRecurrence, GatedRmsNorm64, Mxfp4RoutedRelu2, Mxfp4RoutedWeightedSum,
    NopeIndexerScoresD128, WideResidualReadRmsNorm, WideResidualWrite,
};
use apxinf_mlx::{Array, Compiled, MlxBackend, MlxDType, Stream};
use std::collections::HashMap;
use std::sync::Arc;

const KV_CACHE_STEP: usize = 256;
const SPARSE_MQA_MICRO_CHUNK: usize = 16;

fn err(message: impl Into<String>) -> Error {
    Error::Other(message.into())
}

fn silu(x: &Array) -> Result<Array> {
    x.mul(&x.sigmoid()?)
}

fn softplus_f32(x: &Array) -> Result<Array> {
    let zero = Array::scalar(x.stream(), 0.0, MlxDType::F32)?;
    x.logaddexp(&zero)
}

fn gdp_gates_raw(
    decay: &Array,
    beta_logits: &Array,
    a_log: &Array,
    dt_bias: &Array,
    lower_bound: Option<f32>,
) -> Result<(Array, Array)> {
    let a_exp = a_log.cast(MlxDType::F32)?.exp()?.neg()?;
    let shifted = decay
        .cast(MlxDType::F32)?
        .add(&dt_bias.cast(MlxDType::F32)?)?;
    let mut log_decay = a_exp.mul(&softplus_f32(&shifted)?)?;
    if let Some(bound) = lower_bound {
        let floor = Array::scalar(decay.stream(), bound, MlxDType::F32)?;
        log_decay = log_decay.maximum(&floor)?;
    }
    Ok((log_decay.exp()?, beta_logits.cast(MlxDType::F32)?.sigmoid()?))
}

fn route_scores_raw(
    logits: &Array,
    bias: Option<&Array>,
    sigmoid: bool,
    bias_on_logits: bool,
) -> Result<(Array, Array)> {
    let logits_f = logits.cast(MlxDType::F32)?;
    let scores = if sigmoid {
        logits_f.sigmoid()?
    } else {
        logits_f.softmax(-1)?
    };
    match bias {
        None => {
            let neg = scores.neg()?;
            Ok((scores, neg))
        }
        Some(b) => {
            let base = if bias_on_logits { &logits_f } else { &scores };
            let keys = base.add(&b.cast(MlxDType::F32)?)?;
            Ok((scores, keys.neg()?))
        }
    }
}

fn scale_route_weights_raw(weights: &Array, scale: f32, renorm: bool) -> Result<Array> {
    let weights = if renorm {
        let sum = weights.sum(&[-1], true)?;
        let eps = Array::scalar(weights.stream(), 1e-20, MlxDType::F32)?;
        weights.div(&sum.maximum(&eps)?)?
    } else {
        weights.clone()
    };
    let s = Array::scalar(weights.stream(), scale, MlxDType::F32)?;
    weights.mul(&s)
}

fn can_use_specialized_wide_read(
    streams: &Array,
    read_logit: &Array,
    weight: &Array,
) -> bool {
    streams.shape() == [1, 1, 3, 3072]
        && streams.dtype() == MlxDType::BF16
        && read_logit.shape() == [3]
        && read_logit.dtype() == MlxDType::F32
        && weight.shape() == [3072]
        && weight.dtype() == MlxDType::BF16
}

fn can_use_fused_mxfp4_moe(
    x: &Array,
    indices: &Array,
    mlp: &MoeWeights,
) -> bool {
    let [b, t, 768] = *x.shape() else {
        return false;
    };
    let tokens = b.saturating_mul(t);
    if tokens == 0 || tokens > 16 || x.dtype() != MlxDType::BF16 {
        return false;
    }
    if indices.shape() != [b, t, 10] || indices.dtype() != MlxDType::U32 {
        return false;
    }
    let Some((w1, s1)) = mlp.switch_w1.mxfp4() else {
        return false;
    };
    let Some((w2, s2)) = mlp.switch_w2.mxfp4() else {
        return false;
    };
    let experts = w1.shape()[0];
    w1.shape() == [experts, 4096, 96]
        && s1.shape() == [experts, 4096, 24]
        && w2.shape() == [experts, 768, 512]
        && s2.shape() == [experts, 768, 128]
}

struct Kernels {
    wide_read: WideResidualReadRmsNorm,
    dual_wide_read: DualWideResidualReadRmsNorm,
    wide_write: WideResidualWrite,
    conv_window_k4: CausalConvWindowK4,
    gdp: GatedDeltaProductRecurrence,
    gated_rms_norm_64: GatedRmsNorm64,
    clamped_relu2: ClampedRelu2,
    mxfp4_relu2: Mxfp4RoutedRelu2,
    mxfp4_w2: Mxfp4RoutedWeightedSum,
    decode_head: Affine8DecodeHead,
    indexer_scores: NopeIndexerScoresD128,
}

impl Kernels {
    fn new(stream: &Stream) -> Result<Self> {
        Ok(Self {
            wide_read: WideResidualReadRmsNorm::new(stream)?,
            dual_wide_read: DualWideResidualReadRmsNorm::new(stream)?,
            wide_write: WideResidualWrite::new(stream)?,
            conv_window_k4: CausalConvWindowK4::new(stream)?,
            gdp: GatedDeltaProductRecurrence::new(stream)?,
            gated_rms_norm_64: GatedRmsNorm64::new(stream)?,
            clamped_relu2: ClampedRelu2::new(stream)?,
            mxfp4_relu2: Mxfp4RoutedRelu2::new(stream)?,
            mxfp4_w2: Mxfp4RoutedWeightedSum::new(stream)?,
            decode_head: Affine8DecodeHead::new(stream)?,
            indexer_scores: NopeIndexerScoresD128::new(stream)?,
        })
    }
}

#[derive(Clone)]
struct KvCache {
    keys: Option<Array>,
    values: Option<Array>,
    offset: usize,
}

impl KvCache {
    fn new() -> Self {
        Self {
            keys: None,
            values: None,
            offset: 0,
        }
    }

    fn reset(&mut self) {
        self.keys = None;
        self.values = None;
        self.offset = 0;
    }

    fn update_and_fetch(&mut self, new_k: &Array, new_v: Option<&Array>) -> Result<(Array, Option<Array>)> {
        let [b, h, t, dk] = *new_k.shape() else {
            return Err(Error::Contract("KV cache expects [B, H, T, D] keys"));
        };
        let dv = new_v.map(|v| v.shape()[3]);
        let prev = self.offset;
        let needed = prev
            .checked_add(t)
            .ok_or(Error::Contract("KV cache length overflow"))?;

        let cap = self.keys.as_ref().map_or(0, |k| k.shape()[2]);
        if self.keys.is_none() || needed > cap {
            let add_steps = (needed - cap).div_ceil(KV_CACHE_STEP);
            let new_cap = cap + add_steps * KV_CACHE_STEP;
            let extra = new_cap - cap;
            let k_pad = Array::zeros(new_k.stream(), &[b, h, extra, dk], new_k.dtype())?;
            self.keys = Some(match self.keys.take() {
                None => k_pad,
                Some(existing) => Array::concat(&[&existing, &k_pad], 2)?,
            });
            if let Some(dv) = dv {
                let v_dtype = new_v.unwrap().dtype();
                let v_pad = Array::zeros(new_k.stream(), &[b, h, extra, dv], v_dtype)?;
                self.values = Some(match self.values.take() {
                    None => v_pad,
                    Some(existing) => Array::concat(&[&existing, &v_pad], 2)?,
                });
            }
        }

        let start = Array::from_i32(
            new_k.stream(),
            &[1],
            &[i32::try_from(prev).map_err(|_| Error::Contract("KV cache offset exceeds i32"))?],
        )?;
        let updated_k = self.keys.as_ref().unwrap().slice_update(new_k, &start, &[2])?;
        let active_k = updated_k.slice_axis(2, 0, needed)?;
        self.keys = Some(updated_k);

        let active_v = if let Some(nv) = new_v {
            let updated_v = self.values.as_ref().unwrap().slice_update(nv, &start, &[2])?;
            let av = updated_v.slice_axis(2, 0, needed)?;
            self.values = Some(updated_v);
            Some(av)
        } else {
            None
        };

        self.offset = needed;
        Ok((active_k, active_v))
    }
}

#[derive(Clone)]
enum LayerState {
    Gdp {
        conv: Option<Array>,
        state: Option<Array>,
    },
    SparseMqa {
        kv: KvCache,
        indexer_k: Option<KvCache>,
    },
}

impl LayerState {
    fn for_spec(spec: &LayerSpec) -> Self {
        if spec.is_linear_attention {
            Self::Gdp {
                conv: None,
                state: None,
            }
        } else {
            Self::SparseMqa {
                kv: KvCache::new(),
                indexer_k: spec.has_indexer.then(KvCache::new),
            }
        }
    }

    fn reset(&mut self) {
        match self {
            Self::Gdp { conv, state } => {
                *conv = None;
                *state = None;
            }
            Self::SparseMqa { kv, indexer_k } => {
                kv.reset();
                if let Some(ik) = indexer_k {
                    ik.reset();
                }
            }
        }
    }
}

fn run_dense_ffn(
    ffn: &DenseFfnWeights,
    kernels: &Kernels,
    clamp_scale: f32,
    x: &Array,
) -> Result<Array> {
    let h = kernels.clamped_relu2.call(&ffn.w1.project(x)?, clamp_scale)?;
    ffn.w2.project(&h)
}

#[allow(clippy::too_many_arguments)]
fn run_moe(
    text: &TextConfig,
    mlp: &MoeWeights,
    kernels: &Kernels,
    ffn_in: &Array,
    shortcut_in: &Array,
    optimized: bool,
    compiled_route: Option<&Compiled>,
    compiled_scale: Option<&Compiled>,
) -> Result<Array> {
    let [b, t, _] = *shortcut_in.shape() else {
        return Err(Error::Contract("MoE input expects [B, T, H]"));
    };
    let gate_logits = mlp.gate.project(shortcut_in)?;
    let (scores, neg_keys) = if let Some(f) = compiled_route {
        let out = match &mlp.router_biases {
            Some(bias) => f.call(&[gate_logits, bias.clone()])?,
            None => {
                let zeros = Array::zeros(
                    shortcut_in.stream(),
                    &[text.n_routed_experts],
                    MlxDType::F32,
                )?;
                f.call(&[gate_logits, zeros])?
            }
        };
        (out[0].clone(), out[1].clone())
    } else {
        route_scores_raw(
            &gate_logits,
            mlp.router_biases.as_ref(),
            text.scoring_func == "sigmoid",
            text.router_bias_space == "logit",
        )?
    };

    let top_k = text.num_experts_per_tok;
    let indices = neg_keys
        .argpartition(top_k - 1, -1)?
        .slice_axis(2, 0, top_k)?;
    let picked = scores.take_along_axis(&indices, -1)?;
    let route_weights = if let Some(f) = compiled_scale {
        f.call(&[picked])?.into_iter().next().unwrap()
    } else {
        scale_route_weights_raw(&picked, text.routed_scaling_factor, text.norm_topk_prob)?
    };

    let routed_in = mlp.routed_expert_down_proj.project(shortcut_in)?;
    let routed_out = if can_use_fused_mxfp4_moe(&routed_in, &indices, mlp) {
        let (w1, s1) = mlp.switch_w1.mxfp4().unwrap();
        let (w2, s2) = mlp.switch_w2.mxfp4().unwrap();
        let direct = optimized && b * t == 1;
        let h = kernels.mxfp4_relu2.call(
            &routed_in,
            w1,
            s1,
            &indices,
            text.activation_tanh_clamp_scale,
            direct,
        )?;
        kernels
            .mxfp4_w2
            .call(&h, w2, s2, &indices, &route_weights)?
    } else {
        // General path for prefill (T > 16) or non-standard dimensions.
        let x5 = routed_in.reshape(&[b, t, 1, 1, text.moe_latent_size])?;
        let h = mlp.switch_w1.gather_matmul(&x5, &indices)?;
        let h = kernels
            .clamped_relu2
            .call(&h, text.activation_tanh_clamp_scale)?;
        let y = mlp.switch_w2.gather_matmul(&h, &indices)?;
        let y = y.reshape(&[b, t, top_k, text.moe_latent_size])?;
        let w = route_weights
            .reshape(&[b, t, top_k, 1])?
            .cast(y.dtype())?;
        y.mul(&w)?.sum(&[-2], false)?
    };

    let normed = routed_out.fast_rms_norm(&mlp.routed_expert_norm, text.rms_norm_eps)?;
    let routed = mlp.routed_expert_up_proj.project(&normed)?;
    let shared = run_dense_ffn(
        &mlp.shared_experts,
        kernels,
        text.activation_tanh_clamp_scale,
        ffn_in,
    )?;
    routed.add(&shared)
}

fn run_gated_rms_norm(
    x: &Array,
    gate: &Array,
    weight: &Array,
    group_size: usize,
    eps: f32,
    kernels: &Kernels,
) -> Result<Array> {
    if group_size == 64 {
        return kernels.gated_rms_norm_64.call(x, gate, weight, eps);
    }
    let orig_dtype = x.dtype();
    let xf = x
        .cast(MlxDType::F32)?
        .mul(&silu(&gate.cast(MlxDType::F32)?)?)?;
    let shape = xf.shape().to_vec();
    let last = *shape.last().unwrap();
    let mut g_shape = shape[..shape.len() - 1].to_vec();
    g_shape.push(last / group_size);
    g_shape.push(group_size);
    let xg = xf.reshape(&g_shape)?;
    let var = xg.mul(&xg)?.mean(&[-1], true)?;
    let inv = var
        .add(&Array::scalar(x.stream(), eps, MlxDType::F32)?)?
        .rsqrt()?;
    xg.mul(&inv)?
        .reshape(&shape)?
        .mul(&weight.cast(MlxDType::F32)?)?
        .cast(orig_dtype)
}

#[allow(clippy::too_many_arguments)]
fn run_gdp_attention(
    text: &TextConfig,
    gdp: &GdpWeights,
    kernels: &Kernels,
    x: &Array,
    conv_state: Option<&Array>,
    gdp_state: Option<&Array>,
    optimized: bool,
    compiled_gates: Option<&Compiled>,
) -> Result<(Array, Array, Array)> {
    let [b, t, _] = *x.shape() else {
        return Err(Error::Contract("GDP attention expects [B, T, H]"));
    };
    let conv_dim = text.gdp_conv_dim();
    let out_dim = text.gdp_output_dim();
    let q_dim = text.gdp_q_dim();
    let k_dim = text.gdp_k_dim();
    let nv = text.linear_num_value_heads;
    let nk = text.linear_num_key_heads;
    let dk = text.linear_key_head_dim;
    let dv = text.linear_value_head_dim;
    let h_steps = text.linear_num_householder;
    let k_size = text.linear_conv_kernel_dim;
    let n_keep = k_size - 1;

    let qkv_gate = gdp.wqkv_gate.project(x)?;
    let gate = qkv_gate.slice_axis(2, conv_dim, conv_dim + out_dim)?;

    let decay_beta = gdp.w_decay_beta.project(x)?;
    let decay = decay_beta.slice_axis(2, 0, nv)?;
    let beta_logits = decay_beta
        .slice_axis(2, nv, nv * (1 + h_steps))?
        .reshape(&[b, t, nv, h_steps])?;

    let use_fused_conv = optimized
        && b == 1
        && t == 1
        && k_size == 4
        && conv_state.is_some_and(|cs| cs.shape() == [1, 3, conv_dim] && cs.dtype() == MlxDType::BF16)
        && qkv_gate.dtype() == MlxDType::BF16;

    let (mixed_qkv, next_conv) = if use_fused_conv {
        let (raw, next_hist) = kernels.conv_window_k4.call(
            conv_state.unwrap(),
            &qkv_gate,
            &gdp.conv1d_weight,
        )?;
        (silu(&raw)?, next_hist)
    } else {
        let mixed = qkv_gate.slice_axis(2, 0, conv_dim)?;
        let history = match conv_state {
            Some(cs) => cs.clone(),
            None => Array::zeros(x.stream(), &[b, n_keep, conv_dim], x.dtype())?,
        };
        let conv_input = Array::concat(&[&history, &mixed], 1)?;
        let total_len = conv_input.shape()[1];
        let next_hist = conv_input.slice_axis(1, total_len - n_keep, total_len)?;
        let next_hist = if t > 8 {
            next_hist.contiguous()?
        } else {
            next_hist
        };
        let conv_out = conv_input.conv1d(&gdp.conv1d_weight, 1, 0, 1, conv_dim)?;
        (silu(&conv_out)?, next_hist)
    };

    let q = mixed_qkv
        .slice_axis(2, 0, q_dim)?
        .reshape(&[b, t, nk, dk])?;
    let k = mixed_qkv
        .slice_axis(2, q_dim, q_dim + k_dim)?
        .reshape(&[b, t, nk, h_steps, dk])?;
    let v = mixed_qkv
        .slice_axis(2, q_dim + k_dim, conv_dim)?
        .reshape(&[b, t, nv, h_steps, dv])?;

    let (g, beta) = if let Some(f) = compiled_gates {
        let out = f.call(&[decay, beta_logits, gdp.a_log.clone(), gdp.dt_bias.clone()])?;
        (out[0].clone(), out[1].clone())
    } else {
        gdp_gates_raw(
            &decay,
            &beta_logits,
            &gdp.a_log,
            &gdp.dt_bias,
            text.linear_decay_lower_bound,
        )?
    };

    let state_in = match gdp_state {
        Some(st) => st.clone(),
        None => Array::zeros(x.stream(), &[b, nv, dv, dk], MlxDType::F32)?,
    };
    let row_paired = optimized
        && b == 1
        && t == 1
        && dk == 128
        && dv == 64
        && h_steps == 3
        && q.dtype() == MlxDType::BF16
        && gdp_state.is_some();
    let (out, next_state) = kernels
        .gdp
        .call(&q, &k, &v, &g, &beta, &state_in, row_paired)?;

    let out = out.reshape(&[b, t, out_dim])?;
    let out = run_gated_rms_norm(&out, &gate, &gdp.o_norm, dv, text.rms_norm_eps, kernels)?;
    let out = gdp.o_proj.project(&out)?;
    Ok((out, next_conv, next_state))
}

/// Pure single-token cached GDP decoder layer, traced once by `Compiled`.
fn run_gdp_cached_decode_layer(
    text: &TextConfig,
    layer: &LayerWeights,
    kernels: &Kernels,
    streams: &Array,
    conv: &Array,
    state: &Array,
    optimized: bool,
) -> Result<Vec<Array>> {
    let eps = text.rms_norm_eps;
    let max_forget = text.wide_residual_max_forget;

    let (mixer_in, shortcut_in) = match &layer.ffn {
        FfnWeights::Moe { mlp, .. } => {
            let spec = optimized
                && can_use_specialized_wide_read(
                    streams,
                    &layer.attention_wide_residual.read_logit,
                    &layer.input_layernorm,
                )
                && can_use_specialized_wide_read(
                    streams,
                    &mlp.shortcut_wide_residual.read_logit,
                    &mlp.shortcut_norm,
                );
            let (m, s) = kernels.dual_wide_read.call(
                streams,
                &layer.attention_wide_residual.read_logit,
                &layer.input_layernorm,
                &mlp.shortcut_wide_residual.read_logit,
                &mlp.shortcut_norm,
                eps,
                spec,
            )?;
            (m, Some(s))
        }
        _ => {
            let spec = optimized
                && can_use_specialized_wide_read(
                    streams,
                    &layer.attention_wide_residual.read_logit,
                    &layer.input_layernorm,
                );
            let m = kernels.wide_read.call(
                streams,
                &layer.attention_wide_residual.read_logit,
                &layer.input_layernorm,
                eps,
                spec,
            )?;
            (m, None)
        }
    };

    let MixerWeights::Gdp(gdp) = &layer.mixer else {
        return Err(Error::Contract("compiled GDP decode layer requires GDP mixer"));
    };
    let (mixer_out, next_conv, next_state) = run_gdp_attention(
        text,
        gdp,
        kernels,
        &mixer_in,
        Some(conv),
        Some(state),
        optimized,
        None,
    )?;

    let mut streams = kernels.wide_write.call(
        streams,
        &mixer_out,
        &layer.attention_wide_residual.write_logit,
        &layer.attention_wide_residual.retention_logit,
        max_forget,
    )?;

    match &layer.ffn {
        FfnWeights::None => {}
        FfnWeights::Dense {
            post_attention_layernorm,
            ffn_wide_residual,
            mlp,
        } => {
            let spec = optimized
                && can_use_specialized_wide_read(
                    &streams,
                    &ffn_wide_residual.read_logit,
                    post_attention_layernorm,
                );
            let ffn_in = kernels.wide_read.call(
                &streams,
                &ffn_wide_residual.read_logit,
                post_attention_layernorm,
                eps,
                spec,
            )?;
            let ffn_out = run_dense_ffn(mlp, kernels, text.activation_tanh_clamp_scale, &ffn_in)?;
            streams = kernels.wide_write.call(
                &streams,
                &ffn_out,
                &ffn_wide_residual.write_logit,
                &ffn_wide_residual.retention_logit,
                max_forget,
            )?;
        }
        FfnWeights::Moe {
            post_attention_layernorm,
            ffn_wide_residual,
            mlp,
        } => {
            let spec = optimized
                && can_use_specialized_wide_read(
                    &streams,
                    &ffn_wide_residual.read_logit,
                    post_attention_layernorm,
                );
            let ffn_in = kernels.wide_read.call(
                &streams,
                &ffn_wide_residual.read_logit,
                post_attention_layernorm,
                eps,
                spec,
            )?;
            let ffn_out = run_moe(
                text,
                mlp,
                kernels,
                &ffn_in,
                shortcut_in.as_ref().unwrap(),
                optimized,
                None,
                None,
            )?;
            streams = kernels.wide_write.call(
                &streams,
                &ffn_out,
                &ffn_wide_residual.write_logit,
                &ffn_wide_residual.retention_logit,
                max_forget,
            )?;
        }
    }

    Ok(vec![streams, next_conv, next_state])
}

fn run_indexer(
    text: &TextConfig,
    indexer: &IndexerWeights,
    kernels: &Kernels,
    x: &Array,
    topk: usize,
    idx_cache: &mut KvCache,
    pending_side_evals: &mut Vec<Array>,
) -> Result<Option<Array>> {
    let [b, q_len, _] = *x.shape() else {
        return Err(Error::Contract("indexer expects [B, T, H]"));
    };
    let n_heads = text.index_n_heads;
    let head_dim = text.index_head_dim;
    let eps = text.indexer_norm_eps;
    let weights_scale = (head_dim as f32).powf(-0.5) * (n_heads as f32).powf(-0.5);

    let q_in = x.fast_layer_norm(
        Some(&indexer.q_input_norm.weight),
        Some(&indexer.q_input_norm.bias),
        eps,
    )?;
    let q = indexer
        .wq_b
        .project(&q_in)?
        .reshape(&[b, q_len, n_heads, head_dim])?;
    let k_proj = indexer.wk.project(x)?;
    let k = k_proj
        .fast_layer_norm(
            Some(&indexer.k_norm.weight),
            Some(&indexer.k_norm.bias),
            eps,
        )?
        .reshape(&[b, 1, q_len, head_dim])?;
    let w_scale = Array::scalar(x.stream(), weights_scale, MlxDType::F32)?;
    let weights = indexer
        .weights_proj
        .project(x)?
        .cast(MlxDType::F32)?
        .mul(&w_scale)?;

    let (k_all, _) = idx_cache.update_and_fetch(&k, None)?;
    let kv_len = k_all.shape()[2];
    if topk >= kv_len {
        if let Some(full_k) = &idx_cache.keys {
            pending_side_evals.push(full_k.clone());
        }
        return Ok(None);
    }

    let q_offset = kv_len - q_len;
    let use_d128_kernel = q_len < 8
        && head_dim == 128
        && matches!(n_heads, 4 | 8)
        && q.dtype() == k_all.dtype()
        && matches!(q.dtype(), MlxDType::BF16 | MlxDType::F16);

    let scores = if use_d128_kernel {
        kernels.indexer_scores.call(
            &q,
            &k_all,
            &weights,
            q_offset,
            MlxDType::F32,
            f32::NEG_INFINITY,
        )?
    } else {
        let q_h = q.transpose(&[0, 2, 1, 3])?;
        let k_t = k_all.transpose(&[0, 1, 3, 2])?;
        let dots = q_h.matmul(&k_t)?.cast(MlxDType::F32)?;
        let zero = Array::scalar(x.stream(), 0.0, MlxDType::F32)?;
        let relu = dots.maximum(&zero)?;
        let w_h = weights
            .transpose(&[0, 2, 1])?
            .reshape(&[b, n_heads, q_len, 1])?;
        let raw_scores = relu.mul(&w_h)?.sum(&[1], false)?;
        let q_pos = Array::arange(
            x.stream(),
            q_offset as f32,
            (q_offset + q_len) as f32,
            1.0,
            MlxDType::I32,
        )?
        .reshape(&[1, q_len, 1])?;
        let k_pos = Array::arange(x.stream(), 0.0, kv_len as f32, 1.0, MlxDType::I32)?
            .reshape(&[1, 1, kv_len])?;
        let causal = k_pos.less_equal(&q_pos)?;
        let neg_inf = Array::scalar(x.stream(), f32::NEG_INFINITY, MlxDType::F32)?;
        causal.where_select(&raw_scores, &neg_inf)?
    };

    let neg_scores = scores.neg()?;
    let picks = neg_scores
        .argpartition(topk - 1, -1)?
        .slice_axis(2, 0, topk)?
        .cast(MlxDType::I32)?;
    Ok(Some(picks))
}

#[allow(clippy::too_many_arguments)]
fn run_sparse_mqa(
    text: &TextConfig,
    mqa: &SparseMqaWeights,
    kernels: &Kernels,
    x: &Array,
    index_topk: Option<usize>,
    kv: &mut KvCache,
    indexer_k: Option<&mut KvCache>,
    pending_side_evals: &mut Vec<Array>,
) -> Result<Array> {
    let [b, q_len, _] = *x.shape() else {
        return Err(Error::Contract("Sparse MQA expects [B, T, H]"));
    };
    let n_heads = text.num_attention_heads;
    let n_kv_heads = text.num_key_value_heads;
    let head_dim = text.head_dim;
    let v_head_dim = text.v_head_dim();
    let q_size = n_heads * head_dim;
    let k_size = n_kv_heads * head_dim;
    let v_size = n_kv_heads * v_head_dim;
    let scale = (head_dim as f32).powf(-0.5);

    let qkv = mqa.qkv_proj.project(x)?;
    let queries = qkv
        .slice_axis(2, 0, q_size)?
        .reshape(&[b, q_len, n_heads, head_dim])?
        .transpose(&[0, 2, 1, 3])?;
    let new_k = qkv
        .slice_axis(2, q_size, q_size + k_size)?
        .reshape(&[b, q_len, n_kv_heads, head_dim])?
        .transpose(&[0, 2, 1, 3])?;
    let new_v = qkv
        .slice_axis(2, q_size + k_size, q_size + k_size + v_size)?
        .reshape(&[b, q_len, n_kv_heads, v_head_dim])?
        .transpose(&[0, 2, 1, 3])?;

    let (keys, values_opt) = kv.update_and_fetch(&new_k, Some(&new_v))?;
    let values = values_opt.unwrap();
    let kv_len = keys.shape()[2];

    let topk_idx = match (&mqa.indexer, indexer_k, index_topk) {
        (Some(indexer), Some(ik), Some(topk)) => {
            run_indexer(text, indexer, kernels, x, topk, ik, pending_side_evals)?
        }
        _ => None,
    };

    let attn_out = if let Some(topk_idx) = topk_idx {
        let offset = kv_len - q_len;
        let q_pos = Array::arange(
            x.stream(),
            offset as f32,
            kv_len as f32,
            1.0,
            MlxDType::I32,
        )?
        .reshape(&[1, q_len, 1])?;
        let valid = topk_idx.less_equal(&q_pos)?;
        let topk = topk_idx.shape()[2];

        if q_len == 1 {
            let idx_1 = topk_idx.reshape(&[b, topk, 1])?;
            let k_flat = keys.reshape(&[b, kv_len, head_dim])?;
            let v_flat = values.reshape(&[b, kv_len, v_head_dim])?;
            let k_sel = k_flat
                .take_along_axis(&idx_1, 1)?
                .reshape(&[b, 1, topk, head_dim])?;
            let v_sel = v_flat
                .take_along_axis(&idx_1, 1)?
                .reshape(&[b, 1, topk, v_head_dim])?;
            let sel_mask = valid.reshape(&[b, 1, 1, topk])?;
            queries.sdpa(&k_sel, &v_sel, scale, false, Some(&sel_mask))?
        } else {
            let k_flat = keys.reshape(&[b * kv_len, head_dim])?;
            let v_flat = values.reshape(&[b * kv_len, v_head_dim])?;
            let mut outs = Vec::with_capacity(q_len.div_ceil(SPARSE_MQA_MICRO_CHUNK));
            for start in (0..q_len).step_by(SPARSE_MQA_MICRO_CHUNK) {
                let end = (start + SPARSE_MQA_MICRO_CHUNK).min(q_len);
                let chunk_len = end - start;
                let q_c = queries
                    .slice_axis(2, start, end)?
                    .transpose(&[0, 2, 1, 3])?;
                let idx_c = topk_idx.slice_axis(1, start, end)?;
                let val_c = valid.slice_axis(1, start, end)?;
                let k_sel = k_flat.take(&idx_c, 0)?;
                let v_sel = v_flat.take(&idx_c, 0)?;
                let eff_b = b * chunk_len;
                let out_c = q_c
                    .reshape(&[eff_b, n_heads, 1, head_dim])?
                    .sdpa(
                        &k_sel.reshape(&[eff_b, 1, topk, head_dim])?,
                        &v_sel.reshape(&[eff_b, 1, topk, v_head_dim])?,
                        scale,
                        false,
                        Some(&val_c.reshape(&[eff_b, 1, 1, topk])?),
                    )?
                    .reshape(&[b, chunk_len, n_heads, v_head_dim])?
                    .transpose(&[0, 2, 1, 3])?;
                outs.push(out_c);
            }
            if outs.len() == 1 {
                outs.into_iter().next().unwrap()
            } else {
                let refs: Vec<&Array> = outs.iter().collect();
                Array::concat(&refs, 2)?
            }
        }
    } else if q_len == 1 {
        queries.sdpa(&keys, &values, scale, false, None)?
    } else if q_len == kv_len {
        queries.sdpa(&keys, &values, scale, true, None)?
    } else {
        let offset = kv_len - q_len;
        let q_pos = Array::arange(
            x.stream(),
            offset as f32,
            kv_len as f32,
            1.0,
            MlxDType::I32,
        )?
        .reshape(&[1, 1, q_len, 1])?;
        let k_pos = Array::arange(x.stream(), 0.0, kv_len as f32, 1.0, MlxDType::I32)?
            .reshape(&[1, 1, 1, kv_len])?;
        let mask = k_pos.less_equal(&q_pos)?;
        queries.sdpa(&keys, &values, scale, false, Some(&mask))?
    };

    let flat = attn_out
        .transpose(&[0, 2, 1, 3])?
        .reshape(&[b, q_len, n_heads * v_head_dim])?;
    mqa.o_proj.project(&flat)
}

pub struct MistralLarge5Model {
    config: Config,
    specs: Vec<LayerSpec>,
    variant: Variant,
    optimized: bool,
    backend: MlxBackend,
    weights: Arc<Weights>,
    kernels: Arc<Kernels>,
    gdp_gates_fn: Compiled,
    route_scores_fn: Compiled,
    scale_route_weights_fn: Compiled,
    gdp_decode_blocks: Vec<Option<Compiled>>,
    state: Vec<LayerState>,
    prev_state: Option<(usize, Vec<LayerState>)>,
    pending_side_evals: Vec<Array>,
    position: usize,
    invalid: Option<String>,
}

impl MistralLarge5Model {
    pub fn new(
        config: Config,
        weights: Weights,
        backend: MlxBackend,
        variant: Variant,
    ) -> Result<Self> {
        let stream = backend.stream().clone();
        let optimized = variant.use_optimized_decode(stream.metal_caps());
        let specs = config.text.layer_specs()?;
        let weights = Arc::new(weights);
        let kernels = Arc::new(Kernels::new(&stream)?);

        let lower_bound = config.text.linear_decay_lower_bound;
        let gdp_gates_fn = Compiled::with_shapeless(&stream, 2, true, move |a| {
            let (g, beta) = gdp_gates_raw(&a[0], &a[1], &a[2], &a[3], lower_bound)?;
            Ok(vec![g, beta])
        })?;

        let use_sigmoid = config.text.scoring_func == "sigmoid";
        let bias_on_logits = config.text.router_bias_space == "logit";
        let has_bias = config.text.use_load_balancing_bias;
        let route_scores_fn = Compiled::with_shapeless(&stream, 2, true, move |a| {
            let bias = has_bias.then_some(&a[1]);
            let (scores, neg_keys) = route_scores_raw(&a[0], bias, use_sigmoid, bias_on_logits)?;
            Ok(vec![scores, neg_keys])
        })?;

        let routed_scale = config.text.routed_scaling_factor;
        let renorm = config.text.norm_topk_prob;
        let scale_route_weights_fn = Compiled::with_shapeless(&stream, 1, true, move |a| {
            Ok(vec![scale_route_weights_raw(&a[0], routed_scale, renorm)?])
        })?;

        let mut gdp_decode_blocks = Vec::with_capacity(specs.len());
        for (idx, spec) in specs.iter().enumerate() {
            if spec.is_linear_attention {
                let text = config.text.clone();
                let weights_ref = Arc::clone(&weights);
                let kernels_ref = Arc::clone(&kernels);
                let block = Compiled::new(&stream, 3, move |a| {
                    run_gdp_cached_decode_layer(
                        &text,
                        &weights_ref.layers[idx],
                        &kernels_ref,
                        &a[0],
                        &a[1],
                        &a[2],
                        optimized,
                    )
                })?;
                gdp_decode_blocks.push(Some(block));
            } else {
                gdp_decode_blocks.push(None);
            }
        }

        let state = specs.iter().map(LayerState::for_spec).collect();
        Ok(Self {
            config,
            specs,
            variant,
            optimized,
            backend,
            weights,
            kernels,
            gdp_gates_fn,
            route_scores_fn,
            scale_route_weights_fn,
            gdp_decode_blocks,
            state,
            prev_state: None,
            pending_side_evals: Vec::new(),
            position: 0,
            invalid: None,
        })
    }

    pub fn optimized_decode(&self) -> bool {
        self.optimized
    }

    pub fn position(&self) -> usize {
        self.position
    }

    fn project_logits(&self, hidden: &Array, last_only: bool) -> Result<Array> {
        let [b, t, d] = *hidden.shape() else {
            return Err(Error::Contract("logit head expects [B, T, D] hidden states"));
        };
        let mut h = if last_only && t > 1 {
            hidden.slice_axis(1, t - 1, t)?
        } else {
            hidden.clone()
        };
        let out_t = h.shape()[1];
        if self.config.text.unemb_logits_in_fp32 {
            h = h.cast(MlxDType::F32)?;
        }
        let head: &LinearWeight = self
            .weights
            .lm_head
            .as_ref()
            .unwrap_or(&self.weights.embed_tokens);

        if let Some((w, s, bi)) = head.affine8_g64() {
            let vocab = w.shape()[0];
            if h.dtype() == MlxDType::F32
                && b * out_t <= 10
                && d % 512 == 0
                && vocab % 8 == 0
            {
                let h_flat = h.reshape(&[1, b * out_t, d])?;
                let logits = self.kernels.decode_head.call(&h_flat, w, s, bi)?;
                return logits.reshape(&[b * out_t, vocab]);
            }
        }
        let logits = head.project(&h)?;
        logits.reshape(&[b * out_t, self.config.text.vocab_size])
    }

    fn forward_ids(
        &mut self,
        ids: &Array,
        start_pos: usize,
        last_only: bool,
        async_submit: bool,
    ) -> Result<Array> {
        if let Some(reason) = &self.invalid {
            return Err(err(format!(
                "Mistral Large 5 state invalidated: {reason}; call reset()"
            )));
        }
        let [b, t] = *ids.shape() else {
            return Err(Error::Contract("Mistral Large 5 expects [B, T] token IDs"));
        };
        if b != 1 || t == 0 {
            return Err(Error::Contract(
                "Mistral Large 5 requires batch size 1 and non-empty token sequence",
            ));
        }
        if start_pos != self.position {
            return Err(err(format!(
                "Mistral Large 5 expects start_pos {} matching current position {}, got {start_pos}",
                self.position, self.position
            )));
        }
        let end_pos = start_pos
            .checked_add(t)
            .ok_or(Error::Contract("sequence position overflow"))?;
        if end_pos > self.config.text.max_position_embeddings {
            return Err(err(format!(
                "sequence length {end_pos} exceeds max_position_embeddings {}",
                self.config.text.max_position_embeddings
            )));
        }

        let h = self.weights.embed_tokens.embed(ids)?;
        let num_streams = self.config.text.num_residual_streams;
        let hidden_size = self.config.text.hidden_size;
        let mut streams = h
            .reshape(&[b, t, 1, hidden_size])?
            .broadcast_to(&[b, t, num_streams, hidden_size])?;

        let is_cached_single_token = t == 1 && start_pos > 0;
        let eps = self.config.text.rms_norm_eps;
        let max_forget = self.config.text.wide_residual_max_forget;
        let clamp_scale = self.config.text.activation_tanh_clamp_scale;

        for idx in 0..self.weights.layers.len() {
            let spec = self.specs[idx];
            if spec.is_linear_attention {
                if is_cached_single_token {
                    if let (
                        Some(compiled),
                        LayerState::Gdp {
                            conv: Some(conv),
                            state: Some(st),
                        },
                    ) = (&self.gdp_decode_blocks[idx], &mut self.state[idx])
                    {
                        let out = compiled.call(&[streams, conv.clone(), st.clone()])?;
                        streams = out[0].clone();
                        *conv = out[1].clone();
                        *st = out[2].clone();
                        continue;
                    }
                }
            } else if is_cached_single_token && self.optimized {
                // Submit preceding GDP layers while building the MQA block.
                let mut to_eval = Vec::with_capacity(1 + self.pending_side_evals.len());
                to_eval.push(streams.clone());
                to_eval.append(&mut self.pending_side_evals);
                self.backend.stream().async_eval(&to_eval)?;
            }

            let layer = &self.weights.layers[idx];
            let (mixer_in, shortcut_in) = match &layer.ffn {
                FfnWeights::Moe { mlp, .. } => {
                    let use_spec = self.optimized
                        && is_cached_single_token
                        && can_use_specialized_wide_read(
                            &streams,
                            &layer.attention_wide_residual.read_logit,
                            &layer.input_layernorm,
                        )
                        && can_use_specialized_wide_read(
                            &streams,
                            &mlp.shortcut_wide_residual.read_logit,
                            &mlp.shortcut_norm,
                        );
                    let (m, s) = self.kernels.dual_wide_read.call(
                        &streams,
                        &layer.attention_wide_residual.read_logit,
                        &layer.input_layernorm,
                        &mlp.shortcut_wide_residual.read_logit,
                        &mlp.shortcut_norm,
                        eps,
                        use_spec,
                    )?;
                    (m, Some(s))
                }
                _ => {
                    let use_spec = self.optimized
                        && is_cached_single_token
                        && can_use_specialized_wide_read(
                            &streams,
                            &layer.attention_wide_residual.read_logit,
                            &layer.input_layernorm,
                        );
                    let m = self.kernels.wide_read.call(
                        &streams,
                        &layer.attention_wide_residual.read_logit,
                        &layer.input_layernorm,
                        eps,
                        use_spec,
                    )?;
                    (m, None)
                }
            };

            let mixer_out = match (&layer.mixer, &mut self.state[idx]) {
                (
                    MixerWeights::Gdp(gdp),
                    LayerState::Gdp {
                        conv,
                        state: gdp_st,
                    },
                ) => {
                    let (out, next_conv, next_state) = run_gdp_attention(
                        &self.config.text,
                        gdp,
                        &self.kernels,
                        &mixer_in,
                        conv.as_ref(),
                        gdp_st.as_ref(),
                        self.optimized && is_cached_single_token,
                        Some(&self.gdp_gates_fn),
                    )?;
                    *conv = Some(next_conv);
                    *gdp_st = Some(next_state);
                    out
                }
                (
                    MixerWeights::SparseMqa(mqa),
                    LayerState::SparseMqa { kv, indexer_k },
                ) => run_sparse_mqa(
                    &self.config.text,
                    mqa,
                    &self.kernels,
                    &mixer_in,
                    spec.index_topk,
                    kv,
                    indexer_k.as_mut(),
                    &mut self.pending_side_evals,
                )?,
                _ => return Err(Error::Contract("layer mixer/state variant mismatch")),
            };

            streams = self.kernels.wide_write.call(
                &streams,
                &mixer_out,
                &layer.attention_wide_residual.write_logit,
                &layer.attention_wide_residual.retention_logit,
                max_forget,
            )?;

            match &layer.ffn {
                FfnWeights::None => {}
                FfnWeights::Dense {
                    post_attention_layernorm,
                    ffn_wide_residual,
                    mlp,
                } => {
                    let use_spec = self.optimized
                        && is_cached_single_token
                        && can_use_specialized_wide_read(
                            &streams,
                            &ffn_wide_residual.read_logit,
                            post_attention_layernorm,
                        );
                    let ffn_in = self.kernels.wide_read.call(
                        &streams,
                        &ffn_wide_residual.read_logit,
                        post_attention_layernorm,
                        eps,
                        use_spec,
                    )?;
                    let ffn_out = run_dense_ffn(mlp, &self.kernels, clamp_scale, &ffn_in)?;
                    streams = self.kernels.wide_write.call(
                        &streams,
                        &ffn_out,
                        &ffn_wide_residual.write_logit,
                        &ffn_wide_residual.retention_logit,
                        max_forget,
                    )?;
                }
                FfnWeights::Moe {
                    post_attention_layernorm,
                    ffn_wide_residual,
                    mlp,
                } => {
                    let use_spec = self.optimized
                        && is_cached_single_token
                        && can_use_specialized_wide_read(
                            &streams,
                            &ffn_wide_residual.read_logit,
                            post_attention_layernorm,
                        );
                    let ffn_in = self.kernels.wide_read.call(
                        &streams,
                        &ffn_wide_residual.read_logit,
                        post_attention_layernorm,
                        eps,
                        use_spec,
                    )?;
                    let ffn_out = run_moe(
                        &self.config.text,
                        mlp,
                        &self.kernels,
                        &ffn_in,
                        shortcut_in.as_ref().unwrap(),
                        self.optimized && is_cached_single_token,
                        Some(&self.route_scores_fn),
                        Some(&self.scale_route_weights_fn),
                    )?;
                    streams = self.kernels.wide_write.call(
                        &streams,
                        &ffn_out,
                        &ffn_wide_residual.write_logit,
                        &ffn_wide_residual.retention_logit,
                        max_forget,
                    )?;
                }
            }
        }

        let final_spec = self.optimized
            && is_cached_single_token
            && can_use_specialized_wide_read(
                &streams,
                &self.weights.wide_residual_readout.read_logit,
                &self.weights.norm,
            );
        let final_hidden = self.kernels.wide_read.call(
            &streams,
            &self.weights.wide_residual_readout.read_logit,
            &self.weights.norm,
            eps,
            final_spec,
        )?;
        let logits = self.project_logits(&final_hidden, last_only)?;

        if !async_submit {
            let mut to_eval = Vec::with_capacity(1 + self.pending_side_evals.len());
            to_eval.push(logits.clone());
            to_eval.append(&mut self.pending_side_evals);
            for st in &self.state {
                if let LayerState::Gdp {
                    conv: Some(c),
                    state: Some(s),
                } = st
                {
                    to_eval.push(c.clone());
                    to_eval.push(s.clone());
                }
            }
            self.backend.stream().eval(&to_eval)?;
        }

        self.position = end_pos;
        Ok(logits)
    }

    fn ids_from_slice(&self, token_ids: &[u32]) -> Result<Array> {
        let mut ids_i32 = Vec::with_capacity(token_ids.len());
        let vocab = self.config.text.vocab_size;
        for &tok in token_ids {
            if (tok as usize) >= vocab {
                return Err(err(format!(
                    "token id {tok} out of vocabulary range 0..{vocab}"
                )));
            }
            ids_i32.push(i32::try_from(tok).map_err(|_| Error::Contract("token id exceeds i32"))?);
        }
        Array::from_i32(self.backend.stream(), &[1, token_ids.len()], &ids_i32)
    }
}

impl crate::mlx_decode::DeviceDecode for MistralLarge5Model {
    fn stream(&self) -> &Stream {
        self.backend.stream()
    }

    fn decode(&mut self, token: &Array) -> Result<Array> {
        let ids = token.reshape(&[1, 1])?.cast(MlxDType::I32)?;
        self.prev_state = Some((self.position, self.state.clone()));
        match self.forward_ids(&ids, self.position, true, true) {
            Ok(logits) => Ok(logits),
            Err(error) => {
                self.invalid = Some(error.to_string());
                Err(error)
            }
        }
    }

    fn finish_decode(&mut self, outcome: crate::mlx_decode::DecodeFinish) -> Result<()> {
        if !self.pending_side_evals.is_empty() {
            let pending = std::mem::take(&mut self.pending_side_evals);
            if let Err(error) = self.backend.stream().eval(&pending) {
                self.invalid = Some(error.to_string());
                return Err(error);
            }
        }
        if let Err(error) = self.backend.stream().synchronize() {
            self.invalid = Some(error.to_string());
            return Err(error);
        }
        match outcome {
            crate::mlx_decode::DecodeFinish::PublishedPosition(position)
                if self.invalid.is_none() && position == self.position =>
            {
                self.prev_state = None;
                Ok(())
            }
            crate::mlx_decode::DecodeFinish::PublishedPosition(position)
                if self.invalid.is_none() && position + 1 == self.position =>
            {
                if let Some((prev_pos, prev_state)) = self.prev_state.take() {
                    if prev_pos == position {
                        self.state = prev_state;
                        self.position = position;
                        return Ok(());
                    }
                }
                self.invalid = Some("missing lookahead rollback state".into());
                Err(err("missing Mistral Large 5 lookahead rollback state"))
            }
            crate::mlx_decode::DecodeFinish::Invalidated => {
                self.prev_state = None;
                self.invalid
                    .get_or_insert_with(|| "greedy request failed or was abandoned".into());
                Ok(())
            }
            _ => {
                self.prev_state = None;
                self.invalid = Some("invalid greedy rollback position".into());
                Err(err("invalid Mistral Large 5 greedy rollback position"))
            }
        }
    }
}

impl LlmTrait for MistralLarge5Model {
    fn load(
        _config: ModelConfig,
        _weights: HashMap<String, Tensor>,
        _device: Device,
    ) -> Result<Self> {
        Err(err(
            "Mistral Large 5 requires its checkpoint config; load via AutoModel or metal_mistral_large5::load",
        ))
    }

    fn forward(&mut self, token_ids: &[u32], start_pos: u32) -> Result<Tensor> {
        let ids = self.ids_from_slice(token_ids)?;
        let logits = self.forward_ids(&ids, start_pos as usize, false, false)?;
        self.backend.from_array(logits)
    }

    fn prefill(&mut self, input: LlmInput<'_>) -> Result<Tensor> {
        if input.image.is_some() {
            return Err(err("Mistral Large 5 Metal runtime supports text inputs only"));
        }
        let ids = self.ids_from_slice(input.token_ids)?;
        let logits = self.forward_ids(&ids, 0, true, false)?;
        self.backend.from_array(logits)
    }

    fn token_sequence<'a>(
        &'a mut self,
        first: Tensor,
        sampler: Box<dyn apxinf_core::TokenSampler>,
        params: &apxinf_core::TokenSamplingParams,
        prompt_end: u32,
    ) -> Result<Box<dyn crate::llm_trait::TokenSequence + 'a>> {
        if crate::mlx_decode::enabled(params) {
            let first = self.backend.array(&first)?;
            Ok(Box::new(crate::mlx_decode::GreedySequence::new(
                self, first, prompt_end,
            )?))
        } else {
            Ok(Box::new(crate::llm_trait::SyncTokenSequence::new(
                self, first, sampler, prompt_end,
            )))
        }
    }

    fn preparation_status(&self) -> TextPreparationStatus {
        let state = if self.invalid.is_some() {
            TextPreparationState::Invalidated
        } else {
            TextPreparationState::Ready
        };
        TextPreparationStatus {
            state,
            implementation: "metal_mistral_large5",
            variant: Some(self.variant.name()),
            compiled_scopes: vec![
                TextCompilationScope::LocalSubgraphs,
                TextCompilationScope::DecoderBlock,
            ],
            prepared_prompt_tokens: None,
            prepared_sequence_lengths: vec![1],
            kv_capacity: Some(self.config.text.max_position_embeddings),
            max_decode_rows: Some(1),
            error: self.invalid.clone(),
        }
    }

    fn backend(&self) -> &dyn Backend {
        &self.backend
    }

    fn vocab_size(&self) -> usize {
        self.config.text.vocab_size
    }

    fn reset(&mut self) {
        for layer in &mut self.state {
            layer.reset();
        }
        self.prev_state = None;
        self.pending_side_evals.clear();
        self.position = 0;
        self.invalid = None;
    }
}
