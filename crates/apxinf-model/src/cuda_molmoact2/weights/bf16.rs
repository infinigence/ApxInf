//! Device weights. Dense linear weights use canonical GEMM `[in, out]` (K, N) layout; eligible
//! VLM MLPs instead store a backend-packed gate/up and down. Checkpoint transforms at load:
//! * `att_proj` `[q|k|v]` rows and `ff_proj` `[up|gate]` rows are split into separate blocks;
//! * the patch-embedding weight's input axis is permuted from the processor's `(dy, dx, c)` patch
//!   order to the `(c, dy, dx)` order of the existing GPU patchify kernel (pure K permutation);
//! * the two embedding tables are concatenated into one `[vocab + additional, hidden]` table.
use super::host::{self, Collected};
use crate::cuda_molmoact2::backend::{
    ops::{
        attention::PackedBf16Attention72,
        gemm::{
            packed_qkv::PackedQkv,
            packed_swiglu::{PackedSwiGlu, PackedSwiGluWeights},
            PlanarSwiGlu, PlanarSwiGluWeights, RoundedBiasGelu,
        },
    },
    CudaContext,
};
use crate::cuda_molmoact2::config::MolmoAct2Config;
use apxinf_core::{DType, Error, Result, Tensor};
use std::{cell::RefCell, collections::BTreeMap, path::Path, rc::{Rc, Weak}};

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

pub(in crate::cuda_molmoact2) enum VitQkv {
    Separate([Linear; 3]),
    Packed(Linear),
}

pub(in crate::cuda_molmoact2) struct VitBlock {
    pub attention_norm: LayerNorm,
    pub qkv: VitQkv,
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
    pub mlp: VlmMlp,
}

pub(in crate::cuda_molmoact2) struct DenseVlmMlp {
    /// First half of `ff_proj` (multiplied by the activated gate).
    pub up: Linear,
    /// Second half of `ff_proj` (activated).
    pub gate: Linear,
    pub down: Linear,
}

impl DenseVlmMlp {
    fn from_weights([gate, up, down]: [Tensor; 3]) -> Self {
        let linear = |weight| Linear { weight, bias: None };
        Self { gate: linear(gate), up: linear(up), down: linear(down) }
    }
}

pub(in crate::cuda_molmoact2) enum VlmMlp {
    Dense(DenseVlmMlp),
    Planar(PlanarSwiGluWeights),
}

pub(in crate::cuda_molmoact2) struct ExpertBlock {
    pub self_qkv: ExpertQkv,
    pub self_out: Linear,
    pub cross_q: Linear,
    pub cross_out: Linear,
    pub mlp: ExpertMlp,
    /// `[hidden, 9 * hidden]`: (shift, scale, gate) for the self, cross and MLP sub-layers.
    pub modulation: Linear,
}

pub(in crate::cuda_molmoact2) enum ExpertQkv {
    Dense { q: Linear, k: Linear, v: Linear },
    Packed { weight: PackedQkv, bias: Tensor },
}

pub(in crate::cuda_molmoact2) enum ExpertMlp {
    Dense { gate: Linear, up: Linear, down: Linear },
    Packed { weights: PackedSwiGluWeights, bias: [Tensor; 3] },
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
    pub packed_mlp: Option<PackedSwiGlu>,
    /// `[hidden, 2 * hidden]`: (shift, scale) of the final layer.
    pub final_modulation: Linear,
    pub final_out: Linear,
}

pub(in crate::cuda_molmoact2) struct Bf16Weights {
    pub patch_embedding: Linear,
    /// `[num_pos, hidden]`.
    pub positional_embedding: Tensor,
    pub vit: Vec<VitBlock>,
    pub vit_packed_attention: Option<PackedBf16Attention72>,
    pub vit_up_gelu: Option<RoundedBiasGelu>,
    pub pooling: Pooling,
    pub projector: Projector,
    /// `[vocab + additional, hidden]`.
    pub wte: Tensor,
    pub blocks: Vec<LmBlock>,
    pub vlm_planar: Option<PlanarSwiGlu>,
    /// Only live dense requests/plans own the unpacked layouts; planar-only requests never allocate them.
    dense_vlm_fallback: RefCell<Weak<Vec<Option<DenseVlmMlp>>>>,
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

fn executed_vlm_mlp(prefix: &str, layers: usize) -> bool {
    prefix.strip_prefix("model.transformer.blocks.")
        .and_then(|part| part.strip_suffix(".mlp."))
        .and_then(|index| index.parse::<usize>().ok())
        .is_some_and(|index| index < layers.saturating_sub(1))
}

#[derive(Clone, Copy, Default)]
struct WeightPacking {
    expert_mlp: bool,
    expert_qkv: bool,
    vlm_mlp: bool,
    vit_qkv: bool,
}

fn ingest(
    c: &mut Collected, name: &str, tensor: &Tensor, cfg: &MolmoAct2Config,
    device: usize, pack: WeightPacking,
) -> Result<()> {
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
        let up = host::row_slice(&b, 0, i)?;
        let gate = host::row_slice(&b, i, 2 * i)?;
        if pack.vlm_mlp && executed_vlm_mlp(prefix, t.layers) {
            c.insert(format!("{prefix}ff_up.weight"), up)?;
            c.insert(format!("{prefix}ff_gate.weight"), gate)?;
        } else {
            put_linear(c, format!("{prefix}ff_up.weight"), up, device)?;
            put_linear(c, format!("{prefix}ff_gate.weight"), gate, device)?;
        }
    } else if pack.vlm_mlp && ["ff_out.weight", "ff_gate.weight", "ff_up.weight"].into_iter()
        .filter_map(|suffix| name.strip_suffix(suffix))
        .any(|prefix| executed_vlm_mlp(prefix, t.layers))
    {
        c.insert(name.to_owned(), b)?;
    } else if pack.expert_qkv && (name.ends_with("self_attn.qkv.weight") || name.ends_with("self_attn.qkv.bias")) {
        c.insert(name.to_owned(), b)?;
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
    } else if pack.expert_mlp && name.starts_with("model.action_expert.blocks.")
        && [".mlp.gate_proj.weight", ".mlp.up_proj.weight", ".mlp.down_proj.weight"]
            .into_iter().any(|suffix| name.ends_with(suffix))
    {
        // Retain checkpoint orientation until the complete trio can be validated and packed.
        c.insert(name.to_owned(), b)?;
    } else if pack.vit_qkv && name.starts_with("model.vision_backbone.image_vit.transformer.resblocks.")
        && ["wq", "wk", "wv"].into_iter().any(|projection| {
            name.ends_with(&format!(".attention.{projection}.weight"))
                || name.ends_with(&format!(".attention.{projection}.bias"))
        })
    {
        c.insert(name.to_owned(), b)?;
    } else if name.ends_with(".weight") && b.shape().ndim() == 2 {
        put_linear(c, name.to_owned(), b, device)?;
    } else {
        c.insert(name.to_owned(), upload(&b, device)?)?;
    }
    Ok(())
}

fn load_expert_qkv(c: &mut Collected, prefix: &str, width: usize, ctx: &CudaContext) -> Result<ExpertQkv> {
    let device = ctx.device_id();
    let weight_key = format!("{prefix}.qkv.weight");
    let bias_key = format!("{prefix}.qkv.bias");
    let weight = c.tensors.contains_key(&weight_key)
        .then(|| c.take(&weight_key, &[3 * width, width])).transpose()?;
    let bias = c.tensors.contains_key(&bias_key)
        .then(|| c.take(&bias_key, &[3 * width])).transpose()?;
    if let (Some(weight), Some(bias)) = (&weight, &bias) {
        if let Some(weight) = PackedQkv::try_pack(ctx, weight)? {
            return Ok(ExpertQkv::Packed { weight, bias: upload(bias, device)? });
        }
    }
    let mut dense = |part: &str, index: usize| -> Result<Linear> {
        let start = index * width;
        let end = start + width;
        let weight = match &weight {
            Some(w) => upload(&host::transpose(&host::row_slice(w, start, end)?)?, device)?,
            None => c.take(&format!("{prefix}.{part}.weight"), &[width, width])?,
        };
        let bias = match &bias {
            Some(b) => upload(&host::slice_1d(b, start, end)?, device)?,
            None => c.take(&format!("{prefix}.{part}.bias"), &[width])?,
        };
        Ok(Linear { weight, bias: Some(bias) })
    };
    Ok(ExpertQkv::Dense { q: dense("q", 0)?, k: dense("k", 1)?, v: dense("v", 2)? })
}

fn load_vlm_mlp(
    c: &mut Collected, keys: &[String; 3], hidden: usize, inner: usize,
    ctx: &CudaContext, try_pack: bool,
) -> Result<VlmMlp> {
    let [gate, up, down] = keys;
    if try_pack {
        let wg = c.take(gate, &[inner, hidden])?;
        let wu = c.take(up, &[inner, hidden])?;
        let wd = c.take(down, &[hidden, inner])?;
        if let Some(weights) = PlanarSwiGluWeights::try_pack(ctx, &wg, &wu, &wd)? {
            return Ok(VlmMlp::Planar(weights));
        }
        let dense = |w| upload(&host::transpose(w)?, ctx.device_id());
        return Ok(VlmMlp::Dense(DenseVlmMlp::from_weights([dense(&wg)?, dense(&wu)?, dense(&wd)?])));
    }
    Ok(VlmMlp::Dense(DenseVlmMlp::from_weights([
        c.take(gate, &[hidden, inner])?, c.take(up, &[hidden, inner])?, c.take(down, &[inner, hidden])?,
    ])))
}

impl Bf16Weights {
    /// Canonical copies of the packed layers, only when a dense profile needs them. Existing plans
    /// share the same allocations; the last plan to drop frees them, without rewriting packed bytes.
    pub fn dense_vlm_fallback(&self, ctx: &CudaContext) -> Result<Rc<Vec<Option<DenseVlmMlp>>>> {
        if let Some(dense) = self.dense_vlm_fallback.borrow().upgrade() {
            return Ok(dense);
        }
        let dense: Result<Vec<_>> = self.blocks.iter().map(|block| match &block.mlp {
            VlmMlp::Dense(_) => Ok(None),
            VlmMlp::Planar(weights) => Ok(Some(DenseVlmMlp::from_weights(weights.unpack_dense(ctx)?))),
        }).collect();
        let dense = Rc::new(dense?);
        *self.dense_vlm_fallback.borrow_mut() = Rc::downgrade(&dense);
        Ok(dense)
    }

    pub fn planar_vlm_blocks(&self) -> usize {
        self.blocks.iter().filter(|block| matches!(&block.mlp, VlmMlp::Planar(_))).count()
    }

    pub fn load(dir: &Path, cfg: &MolmoAct2Config, ctx: &CudaContext) -> Result<Self> {
        let device = ctx.device_id();
        let ex = &cfg.expert;
        let packed_mlp = PackedSwiGlu::supports(ctx, ex.max_action_horizon, ex.hidden, ex.mlp_inner)
            .then(|| PackedSwiGlu::new(ctx)).transpose()?;
        let t = &cfg.text;
        let vlm_planar = if (t.hidden, t.intermediate) == (2560, 9728) {
            PlanarSwiGlu::try_new(ctx)?
        } else {
            None
        };
        let v = &cfg.vit;
        let vit_packed_attention = if (cfg.patch_side(), v.hidden, v.heads, v.head_dim) == (27, 1152, 16, 72) {
            PackedBf16Attention72::try_new(ctx)?
        } else {
            None
        };
        let vit_up_gelu = if (cfg.patch_side(), v.hidden, v.intermediate) == (27, 1152, 4304) {
            RoundedBiasGelu::try_new(ctx)?
        } else {
            None
        };
        let pack = WeightPacking {
            vit_qkv: vit_packed_attention.is_some(),
            expert_mlp: packed_mlp.is_some(),
            expert_qkv: ex.hidden == 768 && PackedQkv::supports(ctx, ex.max_action_horizon, ex.heads, ex.head_dim),
            vlm_mlp: vlm_planar.is_some(),
        };
        let mlp_keys = |i| ["ff_gate", "ff_up", "ff_out"].map(|part| {
            format!("model.transformer.blocks.{i}.mlp.{part}.weight")
        });
        let mut vlm_mlps: Vec<Option<VlmMlp>> = (0..t.layers).map(|_| None).collect();
        let mut c = Collected {
            tensors: BTreeMap::new(),
            inv_freq: None,
        };
        apxinf_loader::safetensors::visit_native_shards(dir, |e| bad(e), |tensors| {
            for (name, tensor) in tensors {
                ingest(&mut c, &name, &tensor, cfg, device, pack)?;
            }
            if pack.vlm_mlp {
                // Complete a trio as soon as its shard(s) have been seen. Don't keep another model's
                // worth of host FFN weights pending during checkpoint load.
                for (i, mlp) in vlm_mlps.iter_mut().take(t.layers.saturating_sub(1)).enumerate() {
                    let keys = mlp_keys(i);
                    if mlp.is_none() && keys.iter().all(|key| c.tensors.contains_key(key)) {
                        *mlp = Some(load_vlm_mlp(&mut c, &keys, t.hidden, t.intermediate, ctx, true)?);
                    }
                }
            }
            Ok(())
        })?;
        let inv_freq = c.inv_freq.take().ok_or_else(|| bad("missing rotary inv_freq"))?;
        let (v, a) = (&cfg.vit, &cfg.adapter);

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
            let names = ["wq", "wk", "wv"].map(|part| format!("{p}.attention.{part}"));
            let qkv = if pack.vit_qkv {
                let mut biases = Vec::with_capacity(3 * v.hidden);
                let mut weights = Vec::with_capacity(3 * v.hidden * v.hidden);
                for name in names {
                    let weight = c.take(&format!("{name}.weight"), &[v.hidden, v.hidden])?;
                    let bias = c.take(&format!("{name}.bias"), &[v.hidden])?;
                    weights.extend_from_slice(weight.as_bf16()?);
                    biases.extend_from_slice(bias.as_bf16()?);
                }
                let weight = Tensor::from_bf16(vec![3 * v.hidden, v.hidden], &weights)?;
                let bias = Tensor::from_bf16(vec![3 * v.hidden], &biases)?;
                VitQkv::Packed(Linear {
                    weight: upload(&host::transpose(&weight)?, device)?,
                    bias: Some(upload(&bias, device)?),
                })
            } else {
                let [q, k, value] = names;
                VitQkv::Separate([
                    linear(&mut c, &q, v.hidden, v.hidden, true)?,
                    linear(&mut c, &k, v.hidden, v.hidden, true)?,
                    linear(&mut c, &value, v.hidden, v.hidden, true)?,
                ])
            };
            vit.push(VitBlock {
                attention_norm: layer_norm(&mut c, &format!("{p}.attention_norm"), v.hidden)?,
                qkv,
                wo: linear(&mut c, &format!("{p}.attention.wo"), v.hidden, v.hidden, true)?,
                ffn_norm: layer_norm(&mut c, &format!("{p}.ffn_norm"), v.hidden)?,
                w1: linear(&mut c, &format!("{p}.feed_forward.w1"), v.intermediate, v.hidden, true)?,
                w2: linear(&mut c, &format!("{p}.feed_forward.w2"), v.hidden, v.intermediate, true)?,
            });
        }
        if pack.vit_qkv {
            eprintln!("MolmoAct2 packed Vision QKV blocks: {}/{}", vit.len(), v.executed_layers);
        }
        if vit_up_gelu.is_some() {
            eprintln!("MolmoAct2 rounded Vision FFN-up GELU blocks: {}/{}", vit.len(), v.executed_layers);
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
        for (i, mlp) in vlm_mlps.into_iter().enumerate() {
            let p = format!("model.transformer.blocks.{i}");
            let mlp = match mlp {
                Some(mlp) => mlp,
                None => load_vlm_mlp(&mut c, &mlp_keys(i), t.hidden, t.intermediate, ctx,
                    vlm_planar.is_some() && i + 1 < t.layers)?,
            };
            blocks.push(LmBlock {
                attn_norm: c.take(&format!("{p}.attn_norm.weight"), &[t.hidden])?,
                q: linear(&mut c, &format!("{p}.self_attn.att_q"), t.heads * t.head_dim, t.hidden, false)?,
                k: linear(&mut c, &format!("{p}.self_attn.att_k"), t.kv_heads * t.head_dim, t.hidden, false)?,
                v: linear(&mut c, &format!("{p}.self_attn.att_v"), t.kv_heads * t.head_dim, t.hidden, false)?,
                q_norm: c.take(&format!("{p}.self_attn.q_norm.weight"), &[t.head_dim])?,
                k_norm: c.take(&format!("{p}.self_attn.k_norm.weight"), &[t.head_dim])?,
                attn_out: linear(&mut c, &format!("{p}.self_attn.attn_out"), t.hidden, t.heads * t.head_dim, false)?,
                ff_norm: c.take(&format!("{p}.ff_norm.weight"), &[t.hidden])?,
                mlp,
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
            let gate = format!("{p}.mlp.gate_proj");
            let up = format!("{p}.mlp.up_proj");
            let down = format!("{p}.mlp.down_proj");
            let mlp = if let Some(op) = &packed_mlp {
                let wg = c.take(&format!("{gate}.weight"), &[inner, h])?;
                let wu = c.take(&format!("{up}.weight"), &[inner, h])?;
                let wd = c.take(&format!("{down}.weight"), &[h, inner])?;
                let bias = [c.take(&format!("{gate}.bias"), &[inner])?,
                            c.take(&format!("{up}.bias"), &[inner])?,
                            c.take(&format!("{down}.bias"), &[h])?];
                if let Some(weights) = op.try_pack(ctx, &wg, &wu, &wd)? {
                    ExpertMlp::Packed { weights, bias }
                } else {
                    let dense = |w: &Tensor, b: Tensor| -> Result<Linear> {
                        Ok(Linear { weight: upload(&host::transpose(w)?, device)?, bias: Some(b) })
                    };
                    let [bg, bu, bd] = bias;
                    ExpertMlp::Dense { gate: dense(&wg, bg)?, up: dense(&wu, bu)?, down: dense(&wd, bd)? }
                }
            } else {
                ExpertMlp::Dense { gate: linear(&mut c, &gate, inner, h, true)?,
                    up: linear(&mut c, &up, inner, h, true)?,
                    down: linear(&mut c, &down, h, inner, true)? }
            };
            let self_qkv = load_expert_qkv(&mut c, &format!("{p}.self_attn"), h, ctx)?;
            expert_blocks.push(ExpertBlock {
                self_qkv,
                self_out: linear(&mut c, &format!("{p}.self_attn.out_proj"), h, h, true)?,
                cross_q: linear(&mut c, &format!("{p}.cross_attn.q_proj"), h, h, true)?,
                cross_out: linear(&mut c, &format!("{p}.cross_attn.out_proj"), h, h, true)?,
                mlp,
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
            packed_mlp,
            final_modulation: linear(&mut c, &format!("{ep}.final_layer.modulation.linear"), 2 * ex.hidden, ex.hidden, true)?,
            final_out: linear(&mut c, &format!("{ep}.final_layer.linear"), ex.max_action_dim, ex.hidden, true)?,
        };
        c.finish()?;
        Ok(Self {
            patch_embedding,
            positional_embedding,
            vit,
            vit_packed_attention,
            vit_up_gelu,
            pooling,
            projector,
            wte,
            blocks,
            vlm_planar,
            dense_vlm_fallback: RefCell::new(Weak::new()),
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
                let error = ingest(&mut collected, name, &tensor, &cfg, 0, WeightPacking::default()).unwrap_err();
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
            let error = ingest(&mut collected, ROTARY_INV_FREQ, &tensor, &cfg, 0, WeightPacking::default()).unwrap_err();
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
        let error = ingest(&mut collected, ROTARY_INV_FREQ, &bf16, &cfg, 0, WeightPacking::default()).unwrap_err();
        assert_eq!(
            error.to_string(),
            format!("MolmoAct2 weights: {ROTARY_INV_FREQ}: expected FP32, got {}", DType::BF16)
        );
        assert!(collected.inv_freq.is_none());

        let mut values = vec![1.0; len];
        for bad_value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            values[len - 1] = bad_value;
            let tensor = Tensor::from_f32(vec![len], &values).unwrap();
            let error = ingest(&mut collected, ROTARY_INV_FREQ, &tensor, &cfg, 0, WeightPacking::default()).unwrap_err();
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
        ingest(&mut collected, ROTARY_INV_FREQ, &tensor, &cfg, 0, WeightPacking::default()).unwrap();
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
                let error = ingest(&mut collected, name, scalar, &cfg, 0, WeightPacking::default()).unwrap_err();
                let Error::Other(message) = error else {
                    panic!("expected a weight format error, got {error}");
                };
                assert_eq!(message, format!("MolmoAct2 weights: {name}: expected a rank-2 tensor, got []"));
            }
        }
    }
}
