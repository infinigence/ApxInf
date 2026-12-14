//! Device weights. Linear weights are transposed once at load from the checkpoint's `[out, in]`
//! to the canonical GEMM `[in, out]` (K, N) layout. Two checkpoint tensors are re-expressed at
//! load time (and nowhere else):
//! * `att_proj` `[q|k|v]` rows and `ff_proj` `[up|gate]` rows are split into separate blocks;
//! * the patch-embedding weight's input axis is permuted from the processor's `(dy, dx, c)` patch
//!   order to the `(c, dy, dx)` order of the existing GPU patchify kernel (pure K permutation);
//! * the two embedding tables are concatenated into one `[vocab + additional, hidden]` table.
use super::host::{self, Collected};
use crate::cuda_molmoact2::config::MolmoAct2Config;
use apxinf_core::{DType, Error, Result, Tensor};
use std::{collections::BTreeMap, path::Path};

const ROTARY_INV_FREQ: &str = "model.transformer.rotary_emb.inv_freq";

pub(in crate::cuda_molmoact2) struct Linear {
    /// `[in, out]` BF16.
    pub weight: Tensor,
    pub bias: Option<Tensor>,
}

pub(in crate::cuda_molmoact2) struct LayerNorm {
    pub weight: Tensor,
    pub bias: Tensor,
}

pub(in crate::cuda_molmoact2) struct VitBlock {
    pub attention_norm: LayerNorm,
    pub wq: Linear,
    pub wk: Linear,
    pub wv: Linear,
    pub wo: Linear,
    pub ffn_norm: LayerNorm,
    pub w1: Linear,
    pub w2: Linear,
}

pub(in crate::cuda_molmoact2) struct Pooling {
    pub wq: Linear,
    pub wk: Linear,
    pub wv: Linear,
    pub wo: Linear,
}

/// `w2(silu(w1 x) * w3 x)`, all bias-free.
pub(in crate::cuda_molmoact2) struct Projector {
    pub w1: Linear,
    pub w2: Linear,
    pub w3: Linear,
}

pub(in crate::cuda_molmoact2) struct LmBlock {
    pub attn_norm: Tensor,
    pub q: Linear,
    pub k: Linear,
    pub v: Linear,
    pub q_norm: Tensor,
    pub k_norm: Tensor,
    pub attn_out: Linear,
    pub ff_norm: Tensor,
    /// First half of `ff_proj` (multiplied by the activated gate).
    pub up: Linear,
    /// Second half of `ff_proj` (activated).
    pub gate: Linear,
    pub down: Linear,
}

pub(in crate::cuda_molmoact2) struct ExpertBlock {
    /// Self-attention Q/K/V projections: the checkpoint's fused `qkv` rows split into thirds.
    pub self_q: Linear,
    pub self_k: Linear,
    pub self_v: Linear,
    pub self_out: Linear,
    pub cross_q: Linear,
    pub cross_out: Linear,
    pub gate: Linear,
    pub up: Linear,
    pub down: Linear,
    /// `[hidden, 9 * hidden]`: (shift, scale, gate) for the self, cross and MLP sub-layers.
    pub modulation: Linear,
}

/// Action expert. Its RMS norms are non-affine (no checkpoint tensors); `context_k` / `context_v` are
/// expert-level projections shared by all 36 layers.
pub(in crate::cuda_molmoact2) struct Expert {
    pub time_in: Linear,
    pub time_out: Linear,
    pub action_embed: Linear,
    pub context_k: Linear,
    pub context_v: Linear,
    pub blocks: Vec<ExpertBlock>,
    /// `[hidden, 2 * hidden]`: (shift, scale) of the final layer.
    pub final_modulation: Linear,
    pub final_out: Linear,
}

pub(in crate::cuda_molmoact2) struct Bf16Weights {
    pub patch_embedding: Linear,
    /// `[num_pos, hidden]`.
    pub positional_embedding: Tensor,
    pub vit: Vec<VitBlock>,
    pub pooling: Pooling,
    pub projector: Projector,
    /// `[vocab + additional, hidden]`.
    pub wte: Tensor,
    pub blocks: Vec<LmBlock>,
    pub expert: Expert,
    /// FP32 `inv_freq` buffer of the checkpoint (the official RoPE source).
    pub inv_freq: Vec<f32>,
}

fn bad(what: impl std::fmt::Display) -> Error {
    Error::Other(format!("MolmoAct2 weights: {what}"))
}

/// Host tensor -> CUDA tensor through the backend's own transfer helper.
pub(in crate::cuda_molmoact2) fn upload(tensor: &Tensor, device: usize) -> Result<Tensor> {
    crate::cuda_molmoact2::backend::transfers::to_cuda(tensor, device)
}

/// Upload a checkpoint `[out, in]` linear weight as `[in, out]`.
fn put_linear(c: &mut Collected, key: String, host_weight: Tensor, device: usize) -> Result<()> {
    c.insert(key, upload(&host::transpose(&host_weight)?, device)?)
}

fn ingest(c: &mut Collected, name: &str, tensor: &Tensor, cfg: &MolmoAct2Config, device: usize) -> Result<()> {
    if host::is_skipped(name) {
        return Ok(());
    }
    // Reject empty tensors before asking core for a typed view of zero-byte storage.
    if tensor.shape().dims().contains(&0) {
        return Err(bad(format!("{name}: empty tensor with shape {:?}", tensor.shape().dims())));
    }
    if name == ROTARY_INV_FREQ {
        let expected = [cfg.text.head_dim / 2];
        if tensor.shape().dims() != expected {
            return Err(bad(format!("{name}: expected shape {expected:?}, got {:?}", tensor.shape().dims())));
        }
        if tensor.dtype() != DType::F32 {
            return Err(bad(format!("{name}: expected FP32, got {}", tensor.dtype())));
        }
        let values = tensor.as_f32()?;
        if values.iter().any(|v| !v.is_finite()) {
            return Err(bad(format!("{name}: non-finite value")));
        }
        c.inv_freq = Some(values.to_vec());
        return Ok(());
    }
    let b = host::to_bf16(name, tensor)?;
    let t = &cfg.text;
    if let Some(prefix) = name.strip_suffix("att_proj.weight") {
        let [rows, _cols] = *b.shape().dims() else {
            return Err(bad(format!("{name}: expected a rank-2 tensor, got {:?}", b.shape().dims())));
        };
        let (q, kv) = (t.heads * t.head_dim, t.kv_heads * t.head_dim);
        if rows != q + 2 * kv {
            return Err(bad(format!("{name}: fused QKV rows do not match the head layout")));
        }
        put_linear(c, format!("{prefix}att_q.weight"), host::row_slice(&b, 0, q)?, device)?;
        put_linear(c, format!("{prefix}att_k.weight"), host::row_slice(&b, q, q + kv)?, device)?;
        put_linear(c, format!("{prefix}att_v.weight"), host::row_slice(&b, q + kv, q + 2 * kv)?, device)?;
    } else if let Some(prefix) = name.strip_suffix("ff_proj.weight") {
        let [rows, _cols] = *b.shape().dims() else {
            return Err(bad(format!("{name}: expected a rank-2 tensor, got {:?}", b.shape().dims())));
        };
        let i = t.intermediate;
        if rows != 2 * i {
            return Err(bad(format!("{name}: expected {} rows", 2 * i)));
        }
        // `x, gate = ff_proj(h).chunk(2)`: the first half is multiplied by act(second half).
        put_linear(c, format!("{prefix}ff_up.weight"), host::row_slice(&b, 0, i)?, device)?;
        put_linear(c, format!("{prefix}ff_gate.weight"), host::row_slice(&b, i, 2 * i)?, device)?;
    } else if let Some(prefix) = name.strip_suffix("self_attn.qkv.weight") {
        // Expert self-attention: `qkv(x).view(B, T, 3, heads, head_dim)`, i.e. rows are [Q | K | V].
        let h = cfg.expert.hidden;
        if b.shape().dims() != [3 * h, h] {
            return Err(bad(format!("{name}: expected [{}, {h}]", 3 * h)));
        }
        for (i, part) in ["q", "k", "v"].into_iter().enumerate() {
            put_linear(c, format!("{prefix}self_attn.{part}.weight"), host::row_slice(&b, i * h, (i + 1) * h)?, device)?;
        }
    } else if let Some(prefix) = name.strip_suffix("self_attn.qkv.bias") {
        let h = cfg.expert.hidden;
        if b.shape().dims() != [3 * h] {
            return Err(bad(format!("{name}: expected [{}]", 3 * h)));
        }
        for (i, part) in ["q", "k", "v"].into_iter().enumerate() {
            c.insert(format!("{prefix}self_attn.{part}.bias"), upload(&host::slice_1d(&b, i * h, (i + 1) * h)?, device)?)?;
        }
    } else if name == "model.vision_backbone.image_vit.patch_embedding.weight" {
        let permuted = host::patch_columns_to_channel_major(&b, cfg.vit.patch_size)?;
        put_linear(c, name.to_owned(), permuted, device)?;
    } else if name == "model.transformer.wte.embedding" || name == "model.transformer.wte.new_embedding" {
        c.insert(name.to_owned(), b)?; // stays on the host until the tables are joined
    } else if name.ends_with(".weight") && b.shape().ndim() == 2 {
        put_linear(c, name.to_owned(), b, device)?;
    } else {
        c.insert(name.to_owned(), upload(&b, device)?)?;
    }
    Ok(())
}

impl Bf16Weights {
    pub fn load(dir: &Path, cfg: &MolmoAct2Config, device: usize) -> Result<Self> {
        let mut c = Collected {
            tensors: BTreeMap::new(),
            inv_freq: None,
        };
        apxinf_loader::safetensors::visit_native_shards(dir, |e| bad(e), |tensors| {
            for (name, tensor) in tensors {
                ingest(&mut c, &name, &tensor, cfg, device)?;
            }
            Ok(())
        })?;
        let inv_freq = c.inv_freq.take().ok_or_else(|| bad("missing rotary inv_freq"))?;
        let (v, a) = (&cfg.vit, &cfg.adapter);
        let t = &cfg.text;

        // Device linear weights are `[in, out]`; `in`/`out` below are the checkpoint's `[out, in]`.
        let linear = |c: &mut Collected, prefix: &str, out: usize, inp: usize, bias: bool| -> Result<Linear> {
            Ok(Linear {
                weight: c.take(&format!("{prefix}.weight"), &[inp, out])?,
                bias: if bias { Some(c.take(&format!("{prefix}.bias"), &[out])?) } else { None },
            })
        };
        let layer_norm = |c: &mut Collected, prefix: &str, n: usize| -> Result<LayerNorm> {
            Ok(LayerNorm {
                weight: c.take(&format!("{prefix}.weight"), &[n])?,
                bias: c.take(&format!("{prefix}.bias"), &[n])?,
            })
        };

        let vb = "model.vision_backbone";
        let patch_dim = v.patch_size * v.patch_size * 3;
        let patch_embedding = linear(&mut c, &format!("{vb}.image_vit.patch_embedding"), v.hidden, patch_dim, true)?;
        let positional_embedding = c.take(&format!("{vb}.image_vit.positional_embedding"), &[v.num_pos, v.hidden])?;
        let mut vit = Vec::with_capacity(v.executed_layers);
        for i in 0..v.executed_layers {
            let p = format!("{vb}.image_vit.transformer.resblocks.{i}");
            vit.push(VitBlock {
                attention_norm: layer_norm(&mut c, &format!("{p}.attention_norm"), v.hidden)?,
                wq: linear(&mut c, &format!("{p}.attention.wq"), v.hidden, v.hidden, true)?,
                wk: linear(&mut c, &format!("{p}.attention.wk"), v.hidden, v.hidden, true)?,
                wv: linear(&mut c, &format!("{p}.attention.wv"), v.hidden, v.hidden, true)?,
                wo: linear(&mut c, &format!("{p}.attention.wo"), v.hidden, v.hidden, true)?,
                ffn_norm: layer_norm(&mut c, &format!("{p}.ffn_norm"), v.hidden)?,
                w1: linear(&mut c, &format!("{p}.feed_forward.w1"), v.intermediate, v.hidden, true)?,
                w2: linear(&mut c, &format!("{p}.feed_forward.w2"), v.hidden, v.intermediate, true)?,
            });
        }
        let pool_in = v.hidden * a.vit_layers.len();
        let pooling = Pooling {
            wq: linear(&mut c, &format!("{vb}.image_pooling_2d.wq"), a.hidden, pool_in, true)?,
            wk: linear(&mut c, &format!("{vb}.image_pooling_2d.wk"), a.hidden, pool_in, true)?,
            wv: linear(&mut c, &format!("{vb}.image_pooling_2d.wv"), a.hidden, pool_in, true)?,
            wo: linear(&mut c, &format!("{vb}.image_pooling_2d.wo"), a.hidden, a.hidden, true)?,
        };
        let projector = Projector {
            w1: linear(&mut c, &format!("{vb}.image_projector.w1"), a.intermediate, a.hidden, false)?,
            w2: linear(&mut c, &format!("{vb}.image_projector.w2"), a.text_hidden, a.intermediate, false)?,
            w3: linear(&mut c, &format!("{vb}.image_projector.w3"), a.intermediate, a.hidden, false)?,
        };

        let table = host::concat_rows(
            &c.take("model.transformer.wte.embedding", &[t.vocab, t.hidden])?,
            &c.take("model.transformer.wte.new_embedding", &[t.additional_vocab, t.hidden])?,
        )?;
        let wte = upload(&table, device)?;
        drop(table);

        let mut blocks = Vec::with_capacity(t.layers);
        for i in 0..t.layers {
            let p = format!("model.transformer.blocks.{i}");
            blocks.push(LmBlock {
                attn_norm: c.take(&format!("{p}.attn_norm.weight"), &[t.hidden])?,
                q: linear(&mut c, &format!("{p}.self_attn.att_q"), t.heads * t.head_dim, t.hidden, false)?,
                k: linear(&mut c, &format!("{p}.self_attn.att_k"), t.kv_heads * t.head_dim, t.hidden, false)?,
                v: linear(&mut c, &format!("{p}.self_attn.att_v"), t.kv_heads * t.head_dim, t.hidden, false)?,
                q_norm: c.take(&format!("{p}.self_attn.q_norm.weight"), &[t.head_dim])?,
                k_norm: c.take(&format!("{p}.self_attn.k_norm.weight"), &[t.head_dim])?,
                attn_out: linear(&mut c, &format!("{p}.self_attn.attn_out"), t.hidden, t.heads * t.head_dim, false)?,
                ff_norm: c.take(&format!("{p}.ff_norm.weight"), &[t.hidden])?,
                up: linear(&mut c, &format!("{p}.mlp.ff_up"), t.intermediate, t.hidden, false)?,
                gate: linear(&mut c, &format!("{p}.mlp.ff_gate"), t.intermediate, t.hidden, false)?,
                down: linear(&mut c, &format!("{p}.mlp.ff_out"), t.hidden, t.intermediate, false)?,
            });
        }
        // The final norm is validated and consumed but not kept: this profile only reads the per-layer K/V
        // cache, which does not depend on it.
        c.take("model.transformer.ln_f.weight", &[t.hidden])?;

        let (ex, ep) = (&cfg.expert, "model.action_expert");
        let kv_width = t.kv_heads * t.head_dim;
        let mut expert_blocks = Vec::with_capacity(ex.layers);
        for i in 0..ex.layers {
            let p = format!("{ep}.blocks.{i}");
            let (h, inner) = (ex.hidden, ex.mlp_inner);
            expert_blocks.push(ExpertBlock {
                self_q: linear(&mut c, &format!("{p}.self_attn.q"), h, h, true)?,
                self_k: linear(&mut c, &format!("{p}.self_attn.k"), h, h, true)?,
                self_v: linear(&mut c, &format!("{p}.self_attn.v"), h, h, true)?,
                self_out: linear(&mut c, &format!("{p}.self_attn.out_proj"), h, h, true)?,
                cross_q: linear(&mut c, &format!("{p}.cross_attn.q_proj"), h, h, true)?,
                cross_out: linear(&mut c, &format!("{p}.cross_attn.out_proj"), h, h, true)?,
                gate: linear(&mut c, &format!("{p}.mlp.gate_proj"), inner, h, true)?,
                up: linear(&mut c, &format!("{p}.mlp.up_proj"), inner, h, true)?,
                down: linear(&mut c, &format!("{p}.mlp.down_proj"), h, inner, true)?,
                modulation: linear(&mut c, &format!("{p}.modulation.linear"), 9 * h, h, true)?,
            });
        }
        let expert = Expert {
            time_in: linear(&mut c, &format!("{ep}.time_embed.1"), ex.hidden, ex.time_embed_dim, true)?,
            time_out: linear(&mut c, &format!("{ep}.time_embed.3"), ex.hidden, ex.hidden, true)?,
            action_embed: linear(&mut c, &format!("{ep}.action_embed"), ex.hidden, ex.max_action_dim, true)?,
            context_k: linear(&mut c, &format!("{ep}.context_k_proj"), ex.hidden, kv_width, false)?,
            context_v: linear(&mut c, &format!("{ep}.context_v_proj"), ex.hidden, kv_width, false)?,
            blocks: expert_blocks,
            final_modulation: linear(&mut c, &format!("{ep}.final_layer.modulation.linear"), 2 * ex.hidden, ex.hidden, true)?,
            final_out: linear(&mut c, &format!("{ep}.final_layer.linear"), ex.max_action_dim, ex.hidden, true)?,
        };
        c.finish()?;
        Ok(Self {
            patch_embedding,
            positional_embedding,
            vit,
            pooling,
            projector,
            wte,
            blocks,
            expert,
            inv_freq,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cuda_molmoact2::config::tests::libero_json;

    #[test]
    fn empty_checkpoint_weights_return_format_errors() {
        let cfg = MolmoAct2Config::from_json(&libero_json()).unwrap();
        for dtype in [DType::BF16, DType::F32] {
            for shape in [vec![1, 0], vec![0, 1], vec![0]] {
                let tensor = Tensor::from_raw(shape.clone().into(), dtype, apxinf_core::Device::Cpu, vec![]).unwrap();
                let name = if shape.len() == 1 { ROTARY_INV_FREQ } else { "linear.weight" };
                let mut collected = Collected { tensors: BTreeMap::new(), inv_freq: None };
                let error = ingest(&mut collected, name, &tensor, &cfg, 0).unwrap_err();
                assert_eq!(error.to_string(), format!("MolmoAct2 weights: {name}: empty tensor with shape {shape:?}"));
                assert!(collected.tensors.is_empty() && collected.inv_freq.is_none());
            }
        }
    }

    #[test]
    fn rotary_inv_freq_rejects_wrong_rank_or_length_on_host() {
        let cfg = MolmoAct2Config::from_json(&libero_json()).unwrap();
        let len = cfg.text.head_dim / 2;
        for (shape, count) in [
            (vec![], 1),
            (vec![1, len], len),
            (vec![len - 1], len - 1),
            (vec![len + 1], len + 1),
        ] {
            let tensor = Tensor::from_f32(shape.clone(), &vec![1.0; count]).unwrap();
            let mut collected = Collected { tensors: BTreeMap::new(), inv_freq: None };
            let error = ingest(&mut collected, ROTARY_INV_FREQ, &tensor, &cfg, 0).unwrap_err();
            assert_eq!(
                error.to_string(),
                format!("MolmoAct2 weights: {ROTARY_INV_FREQ}: expected shape [{len}], got {shape:?}")
            );
            assert!(collected.inv_freq.is_none());
        }
    }

    #[test]
    fn rotary_inv_freq_rejects_non_fp32_and_non_finite_values_on_host() {
        let cfg = MolmoAct2Config::from_json(&libero_json()).unwrap();
        let len = cfg.text.head_dim / 2;
        let mut collected = Collected { tensors: BTreeMap::new(), inv_freq: None };
        let bf16 = Tensor::from_bf16(vec![len], &vec![half::bf16::ONE; len]).unwrap();
        let error = ingest(&mut collected, ROTARY_INV_FREQ, &bf16, &cfg, 0).unwrap_err();
        assert_eq!(
            error.to_string(),
            format!("MolmoAct2 weights: {ROTARY_INV_FREQ}: expected FP32, got {}", DType::BF16)
        );
        assert!(collected.inv_freq.is_none());

        let mut values = vec![1.0; len];
        for bad_value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            values[len - 1] = bad_value;
            let tensor = Tensor::from_f32(vec![len], &values).unwrap();
            let error = ingest(&mut collected, ROTARY_INV_FREQ, &tensor, &cfg, 0).unwrap_err();
            assert_eq!(error.to_string(), format!("MolmoAct2 weights: {ROTARY_INV_FREQ}: non-finite value"));
            assert!(collected.inv_freq.is_none());
        }
    }

    #[test]
    fn rotary_inv_freq_preserves_finite_fp32_on_host() {
        let cfg = MolmoAct2Config::from_json(&libero_json()).unwrap();
        let len = cfg.text.head_dim / 2;
        let mut values = vec![1.0 + f32::EPSILON; len];
        values[0] = -0.0;
        let tensor = Tensor::from_f32(vec![len], &values).unwrap();
        let mut collected = Collected { tensors: BTreeMap::new(), inv_freq: None };
        ingest(&mut collected, ROTARY_INV_FREQ, &tensor, &cfg, 0).unwrap();
        let stored = collected.inv_freq.unwrap();
        assert!(stored.iter().map(|v| v.to_bits()).eq(values.iter().map(|v| v.to_bits())));
        assert!(collected.tensors.is_empty());
    }

    #[test]
    fn scalar_fused_weights_return_format_errors() {
        let cfg = MolmoAct2Config::from_json(&libero_json()).unwrap();
        let scalars = [
            Tensor::from_f32(vec![], &[1.0]).unwrap(),
            Tensor::from_bf16(vec![], &[half::bf16::ONE]).unwrap(),
        ];
        for name in [
            "model.transformer.blocks.0.self_attn.att_proj.weight",
            "model.transformer.blocks.0.mlp.ff_proj.weight",
        ] {
            for scalar in &scalars {
                let mut collected = Collected { tensors: BTreeMap::new(), inv_freq: None };
                let error = ingest(&mut collected, name, scalar, &cfg, 0).unwrap_err();
                let Error::Other(message) = error else {
                    panic!("expected a weight format error, got {error}");
                };
                assert_eq!(message, format!("MolmoAct2 weights: {name}: expected a rank-2 tensor, got []"));
            }
        }
    }
}
