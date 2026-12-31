//! SafeTensors weight loading and quantized projection helpers for Mistral Large 5.

use super::config::{Config, FfnKind, QuantizationConfig};
use apxinf_core::{Error, Result};
use apxinf_mlx::{Array, MlxDType, QuantMode, Stream};
use std::collections::HashMap;
use std::path::Path;

#[derive(Clone)]
pub enum LinearWeight {
    Dense {
        weight: Array,
        weight_t: Array,
    },
    Affine {
        weight: Array,
        scales: Array,
        biases: Array,
        group_size: i32,
        bits: i32,
    },
}

impl LinearWeight {
    pub fn project(&self, x: &Array) -> Result<Array> {
        match self {
            Self::Dense { weight_t, .. } => {
                let rhs = if weight_t.dtype() == x.dtype() {
                    weight_t.clone()
                } else {
                    weight_t.cast(x.dtype())?
                };
                x.matmul(&rhs)
            }
            Self::Affine {
                weight,
                scales,
                biases,
                group_size,
                bits,
            } => x.quantized_matmul_with_mode(
                weight,
                scales,
                Some(biases),
                true,
                *group_size,
                *bits,
                QuantMode::Affine,
            ),
        }
    }

    pub fn embed(&self, ids: &Array) -> Result<Array> {
        match self {
            Self::Dense { weight, .. } => weight.take(ids, 0),
            Self::Affine {
                weight,
                scales,
                biases,
                group_size,
                bits,
            } => {
                let w = weight.take(ids, 0)?;
                let sc = scales.take(ids, 0)?;
                let bi = biases.take(ids, 0)?;
                w.dequantize_with_mode(&sc, Some(&bi), *group_size, *bits, QuantMode::Affine)
            }
        }
    }

    pub fn affine8_g64(&self) -> Option<(&Array, &Array, &Array)> {
        match self {
            Self::Affine {
                weight,
                scales,
                biases,
                group_size: 64,
                bits: 8,
            } => Some((weight, scales, biases)),
            _ => None,
        }
    }
}

#[derive(Clone)]
pub enum SwitchWeight {
    Mxfp4 {
        weight: Array,
        scales: Array,
    },
    Affine {
        weight: Array,
        scales: Array,
        biases: Array,
        group_size: i32,
        bits: i32,
    },
    Dense {
        weight: Array,
    },
}

impl SwitchWeight {
    pub fn mxfp4(&self) -> Option<(&Array, &Array)> {
        match self {
            Self::Mxfp4 { weight, scales } => Some((weight, scales)),
            _ => None,
        }
    }

    /// Evaluates switched expert matmul `x @ W[rhs_indices]^T` for `x: [..., 1, in]`
    /// and `rhs_indices: [...]`, returning `[..., 1, out]`.
    pub fn gather_matmul(&self, x: &Array, rhs_indices: &Array) -> Result<Array> {
        match self {
            Self::Mxfp4 { weight, scales } => x.gather_qmm(
                weight,
                scales,
                None,
                None,
                Some(rhs_indices),
                true,
                32,
                4,
                QuantMode::Mxfp4,
                false,
            ),
            Self::Affine {
                weight,
                scales,
                biases,
                group_size,
                bits,
            } => x.gather_qmm(
                weight,
                scales,
                Some(biases),
                None,
                Some(rhs_indices),
                true,
                *group_size,
                *bits,
                QuantMode::Affine,
                false,
            ),
            Self::Dense { weight } => {
                // Fallback for synthetic dense tests: gather `[..., out, in]` and matmul.
                let flat_idx = rhs_indices.reshape(&[rhs_indices.numel()])?;
                let gathered = weight.take(&flat_idx, 0)?;
                let mut w_shape = rhs_indices.shape().to_vec();
                w_shape.push(weight.shape()[1]);
                w_shape.push(weight.shape()[2]);
                let gathered = gathered.reshape(&w_shape)?;
                let rank = w_shape.len();
                let mut perm: Vec<usize> = (0..rank).collect();
                perm.swap(rank - 2, rank - 1);
                let wt = gathered.transpose(&perm)?;
                x.matmul(&wt)
            }
        }
    }
}

#[derive(Clone)]
pub struct WideResidualReadoutWeights {
    pub read_logit: Array,
}

#[derive(Clone)]
pub struct WideResidualWeights {
    pub read_logit: Array,
    pub write_logit: Array,
    pub retention_logit: Array,
}

#[derive(Clone)]
pub struct LayerNormWeights {
    pub weight: Array,
    pub bias: Array,
}

#[derive(Clone)]
pub struct GdpWeights {
    pub wqkv_gate: LinearWeight,
    pub w_decay_beta: LinearWeight,
    pub conv1d_weight: Array,
    pub a_log: Array,
    pub dt_bias: Array,
    pub o_norm: Array,
    pub o_proj: LinearWeight,
}

#[derive(Clone)]
pub struct IndexerWeights {
    pub q_input_norm: LayerNormWeights,
    pub wq_b: LinearWeight,
    pub wk: LinearWeight,
    pub k_norm: LayerNormWeights,
    pub weights_proj: LinearWeight,
}

#[derive(Clone)]
pub struct SparseMqaWeights {
    pub qkv_proj: LinearWeight,
    pub o_proj: LinearWeight,
    pub indexer: Option<IndexerWeights>,
}

#[derive(Clone)]
pub enum MixerWeights {
    Gdp(GdpWeights),
    SparseMqa(SparseMqaWeights),
}

#[derive(Clone)]
pub struct DenseFfnWeights {
    pub w1: LinearWeight,
    pub w2: LinearWeight,
}

#[derive(Clone)]
pub struct MoeWeights {
    pub shortcut_wide_residual: WideResidualReadoutWeights,
    pub shortcut_norm: Array,
    pub gate: LinearWeight,
    pub router_biases: Option<Array>,
    pub routed_expert_down_proj: LinearWeight,
    pub routed_expert_norm: Array,
    pub routed_expert_up_proj: LinearWeight,
    pub switch_w1: SwitchWeight,
    pub switch_w2: SwitchWeight,
    pub shared_experts: DenseFfnWeights,
}

#[derive(Clone)]
pub enum FfnWeights {
    None,
    Dense {
        post_attention_layernorm: Array,
        ffn_wide_residual: WideResidualWeights,
        mlp: DenseFfnWeights,
    },
    Moe {
        post_attention_layernorm: Array,
        ffn_wide_residual: WideResidualWeights,
        mlp: MoeWeights,
    },
}

#[derive(Clone)]
pub struct LayerWeights {
    pub layer_idx: usize,
    pub input_layernorm: Array,
    pub attention_wide_residual: WideResidualWeights,
    pub mixer: MixerWeights,
    pub ffn: FfnWeights,
}

#[derive(Clone)]
pub struct Weights {
    pub embed_tokens: LinearWeight,
    pub layers: Vec<LayerWeights>,
    pub wide_residual_readout: WideResidualReadoutWeights,
    pub norm: Array,
    pub lm_head: Option<LinearWeight>,
}

struct Take<'a> {
    map: HashMap<String, Array>,
    quant: &'a QuantizationConfig,
}

impl<'a> Take<'a> {
    fn array(&mut self, name: &str, dtype: MlxDType, shape: &[usize]) -> Result<Array> {
        let arr = self
            .map
            .remove(name)
            .ok_or_else(|| Error::Other(format!("Mistral Large 5 checkpoint missing `{name}`")))?;
        if arr.dtype() != dtype || arr.shape() != shape {
            return Err(Error::Other(format!(
                "Mistral Large 5 `{name}`: expected {dtype:?} {shape:?}, got {:?} {:?}",
                arr.dtype(),
                arr.shape()
            )));
        }
        Ok(arr)
    }

    fn bf16(&mut self, name: &str, shape: &[usize]) -> Result<Array> {
        self.array(name, MlxDType::BF16, shape)
    }

    fn f32(&mut self, name: &str, shape: &[usize]) -> Result<Array> {
        self.array(name, MlxDType::F32, shape)
    }

    fn wide_readout(&mut self, prefix: &str, streams: usize) -> Result<WideResidualReadoutWeights> {
        Ok(WideResidualReadoutWeights {
            read_logit: self.f32(&format!("{prefix}.read_logit"), &[streams])?,
        })
    }

    fn wide_residual(&mut self, prefix: &str, streams: usize) -> Result<WideResidualWeights> {
        Ok(WideResidualWeights {
            read_logit: self.f32(&format!("{prefix}.read_logit"), &[streams])?,
            write_logit: self.f32(&format!("{prefix}.write_logit"), &[streams])?,
            retention_logit: self.f32(&format!("{prefix}.retention_logit"), &[streams])?,
        })
    }

    fn layer_norm(&mut self, prefix: &str, dim: usize) -> Result<LayerNormWeights> {
        Ok(LayerNormWeights {
            weight: self.bf16(&format!("{prefix}.weight"), &[dim])?,
            bias: self.bf16(&format!("{prefix}.bias"), &[dim])?,
        })
    }

    fn linear(&mut self, prefix: &str, out_dim: usize, in_dim: usize) -> Result<LinearWeight> {
        let scales_key = format!("{prefix}.scales");
        if self.map.contains_key(&scales_key) {
            let spec = self.quant.for_tensor(prefix).ok_or_else(|| {
                Error::Other(format!(
                    "quantized tensor `{prefix}` has scales but no quantization metadata"
                ))
            })?;
            if spec.mode != QuantMode::Affine {
                return Err(Error::Other(format!(
                    "linear projection `{prefix}` expects affine quantization, got {:?}",
                    spec.mode
                )));
            }
            let pack = (32 / spec.bits) as usize;
            let gs = spec.group_size as usize;
            if in_dim % pack != 0 || in_dim % gs != 0 {
                return Err(Error::Contract(
                    "affine linear input dimension is not aligned to quantization packing",
                ));
            }
            let weight = self.array(&format!("{prefix}.weight"), MlxDType::U32, &[out_dim, in_dim / pack])?;
            let scales = self.bf16(&scales_key, &[out_dim, in_dim / gs])?;
            let biases = self.bf16(&format!("{prefix}.biases"), &[out_dim, in_dim / gs])?;
            Ok(LinearWeight::Affine {
                weight,
                scales,
                biases,
                group_size: spec.group_size,
                bits: spec.bits,
            })
        } else {
            let weight = self.bf16(&format!("{prefix}.weight"), &[out_dim, in_dim])?;
            let weight_t = weight.transpose(&[1, 0])?;
            Ok(LinearWeight::Dense { weight, weight_t })
        }
    }

    fn switch_linear(
        &mut self,
        prefix: &str,
        experts: usize,
        out_dim: usize,
        in_dim: usize,
    ) -> Result<SwitchWeight> {
        let scales_key = format!("{prefix}.scales");
        if self.map.contains_key(&scales_key) {
            let spec = self.quant.for_tensor(prefix).ok_or_else(|| {
                Error::Other(format!(
                    "quantized switch tensor `{prefix}` has scales but no quantization metadata"
                ))
            })?;
            let pack = (32 / spec.bits) as usize;
            let gs = spec.group_size as usize;
            if in_dim % pack != 0 || in_dim % gs != 0 {
                return Err(Error::Contract(
                    "switch linear input dimension is not aligned to quantization packing",
                ));
            }
            let weight = self.array(
                &format!("{prefix}.weight"),
                MlxDType::U32,
                &[experts, out_dim, in_dim / pack],
            )?;
            match spec.mode {
                QuantMode::Mxfp4 => {
                    if spec.bits != 4 || spec.group_size != 32 {
                        return Err(Error::Contract(
                            "MXFP4 switch weight requires 4-bit group_size=32",
                        ));
                    }
                    let scales =
                        self.array(&scales_key, MlxDType::U8, &[experts, out_dim, in_dim / gs])?;
                    Ok(SwitchWeight::Mxfp4 { weight, scales })
                }
                QuantMode::Affine => {
                    let scales = self.bf16(&scales_key, &[experts, out_dim, in_dim / gs])?;
                    let biases =
                        self.bf16(&format!("{prefix}.biases"), &[experts, out_dim, in_dim / gs])?;
                    Ok(SwitchWeight::Affine {
                        weight,
                        scales,
                        biases,
                        group_size: spec.group_size,
                        bits: spec.bits,
                    })
                }
                other => Err(Error::Other(format!(
                    "unsupported switch quantization mode for `{prefix}`: {other:?}"
                ))),
            }
        } else {
            let weight = self.bf16(&format!("{prefix}.weight"), &[experts, out_dim, in_dim])?;
            Ok(SwitchWeight::Dense { weight })
        }
    }

    fn finish(self) -> Result<()> {
        let mut extra: Vec<_> = self.map.into_keys().collect();
        if extra.is_empty() {
            return Ok(());
        }
        extra.sort();
        extra.truncate(8);
        Err(Error::Other(format!(
            "Mistral Large 5 checkpoint has unrecognized text tensors: {}",
            extra.join(", ")
        )))
    }
}

fn keep_text_tensor(name: &str) -> bool {
    !name.starts_with("vision_tower.")
        && !name.starts_with("multi_modal_projector.")
        && !name.starts_with("language_model.mtp.")
        && !name.starts_with("mtp.")
}

impl Weights {
    pub fn load(config: &Config, stream: &Stream, checkpoint: &Path) -> Result<Self> {
        let files =
            apxinf_loader::safetensors::safetensors_files(checkpoint).map_err(Error::Other)?;
        let map = apxinf_mlx::load_safetensors(stream, &files, keep_text_tensor)?;
        Self::from_map(config, map)
    }

    pub fn from_map(config: &Config, map: HashMap<String, Array>) -> Result<Self> {
        let mut take = Take {
            map,
            quant: &config.quantization,
        };
        let t = &config.text;
        let root = config.key_prefix();
        let m = format!("{root}model");
        let h = t.hidden_size;
        let s = t.num_residual_streams;

        let embed_tokens = take.linear(&format!("{m}.embed_tokens"), t.vocab_size, h)?;
        let specs = t.layer_specs()?;
        let mut layers = Vec::with_capacity(specs.len());

        for spec in specs {
            let lp = format!("{m}.layers.{}", spec.layer_idx);
            let input_layernorm = take.bf16(&format!("{lp}.input_layernorm.weight"), &[h])?;
            let attention_wide_residual =
                take.wide_residual(&format!("{lp}.attention_wide_residual"), s)?;

            let mixer = if spec.is_linear_attention {
                let ap = format!("{lp}.self_attn");
                let conv_dim = t.gdp_conv_dim();
                let out_dim = t.gdp_output_dim();
                let nv = t.linear_num_value_heads;
                MixerWeights::Gdp(GdpWeights {
                    wqkv_gate: take.linear(&format!("{ap}.wqkv_gate"), conv_dim + out_dim, h)?,
                    w_decay_beta: take.linear(
                        &format!("{ap}.w_decay_beta"),
                        nv * (1 + t.linear_num_householder),
                        h,
                    )?,
                    conv1d_weight: take.bf16(
                        &format!("{ap}.conv1d.weight"),
                        &[conv_dim, t.linear_conv_kernel_dim, 1],
                    )?,
                    a_log: take.f32(&format!("{ap}.A_log"), &[nv])?,
                    dt_bias: take.f32(&format!("{ap}.dt_bias"), &[nv])?,
                    o_norm: take.bf16(&format!("{ap}.o_norm.weight"), &[out_dim])?,
                    o_proj: take.linear(&format!("{ap}.o_proj"), h, out_dim)?,
                })
            } else {
                let ap = format!("{lp}.self_attn");
                let q_size = t.num_attention_heads * t.head_dim;
                let k_size = t.num_key_value_heads * t.head_dim;
                let v_size = t.num_key_value_heads * t.v_head_dim();
                let indexer = if spec.has_indexer {
                    let ip = format!("{ap}.indexer");
                    Some(IndexerWeights {
                        q_input_norm: take.layer_norm(&format!("{ip}.q_input_norm"), h)?,
                        wq_b: take.linear(
                            &format!("{ip}.wq_b"),
                            t.index_n_heads * t.index_head_dim,
                            h,
                        )?,
                        wk: take.linear(&format!("{ip}.wk"), t.index_head_dim, h)?,
                        k_norm: take.layer_norm(&format!("{ip}.k_norm"), t.index_head_dim)?,
                        weights_proj: take.linear(
                            &format!("{ip}.weights_proj"),
                            t.index_n_heads,
                            h,
                        )?,
                    })
                } else {
                    None
                };
                MixerWeights::SparseMqa(SparseMqaWeights {
                    qkv_proj: take.linear(&format!("{ap}.qkv_proj"), q_size + k_size + v_size, h)?,
                    o_proj: take.linear(&format!("{ap}.o_proj"), h, t.num_attention_heads * t.v_head_dim())?,
                    indexer,
                })
            };

            let ffn = match spec.ffn_kind {
                FfnKind::None => FfnWeights::None,
                FfnKind::Dense => {
                    let post_attention_layernorm =
                        take.bf16(&format!("{lp}.post_attention_layernorm.weight"), &[h])?;
                    let ffn_wide_residual =
                        take.wide_residual(&format!("{lp}.ffn_wide_residual"), s)?;
                    let mp = format!("{lp}.mlp");
                    FfnWeights::Dense {
                        post_attention_layernorm,
                        ffn_wide_residual,
                        mlp: DenseFfnWeights {
                            w1: take.linear(&format!("{mp}.w1"), t.intermediate_size, h)?,
                            w2: take.linear(&format!("{mp}.w2"), h, t.intermediate_size)?,
                        },
                    }
                }
                FfnKind::Moe => {
                    let post_attention_layernorm =
                        take.bf16(&format!("{lp}.post_attention_layernorm.weight"), &[h])?;
                    let ffn_wide_residual =
                        take.wide_residual(&format!("{lp}.ffn_wide_residual"), s)?;
                    let mp = format!("{lp}.mlp");
                    let router_biases = if t.use_load_balancing_bias {
                        Some(take.f32(&format!("{mp}.router_biases"), &[t.n_routed_experts])?)
                    } else {
                        None
                    };
                    let shared_inter = t.moe_intermediate_size * t.n_shared_experts;
                    FfnWeights::Moe {
                        post_attention_layernorm,
                        ffn_wide_residual,
                        mlp: MoeWeights {
                            shortcut_wide_residual: take
                                .wide_readout(&format!("{mp}.shortcut_wide_residual"), s)?,
                            shortcut_norm: take.bf16(&format!("{mp}.shortcut_norm.weight"), &[h])?,
                            gate: take.linear(&format!("{mp}.gate"), t.n_routed_experts, h)?,
                            router_biases,
                            routed_expert_down_proj: take.linear(
                                &format!("{mp}.routed_expert_down_proj"),
                                t.moe_latent_size,
                                h,
                            )?,
                            routed_expert_norm: take.bf16(
                                &format!("{mp}.routed_expert_norm.weight"),
                                &[t.moe_latent_size],
                            )?,
                            routed_expert_up_proj: take.linear(
                                &format!("{mp}.routed_expert_up_proj"),
                                h,
                                t.moe_latent_size,
                            )?,
                            switch_w1: take.switch_linear(
                                &format!("{mp}.switch_mlp.w1"),
                                t.n_routed_experts,
                                t.moe_intermediate_size,
                                t.moe_latent_size,
                            )?,
                            switch_w2: take.switch_linear(
                                &format!("{mp}.switch_mlp.w2"),
                                t.n_routed_experts,
                                t.moe_latent_size,
                                t.moe_intermediate_size,
                            )?,
                            shared_experts: DenseFfnWeights {
                                w1: take.linear(&format!("{mp}.shared_experts.w1"), shared_inter, h)?,
                                w2: take.linear(&format!("{mp}.shared_experts.w2"), h, shared_inter)?,
                            },
                        },
                    }
                }
            };

            layers.push(LayerWeights {
                layer_idx: spec.layer_idx,
                input_layernorm,
                attention_wide_residual,
                mixer,
                ffn,
            });
        }

        let wide_residual_readout = take.wide_readout(&format!("{m}.wide_residual_readout"), s)?;
        let norm = take.bf16(&format!("{m}.norm.weight"), &[h])?;
        let lm_head = if t.tie_word_embeddings {
            None
        } else {
            Some(take.linear(&format!("{root}lm_head"), t.vocab_size, h)?)
        };

        take.finish()?;
        Ok(Self {
            embed_tokens,
            layers,
            wide_residual_readout,
            norm,
            lm_head,
        })
    }
}
