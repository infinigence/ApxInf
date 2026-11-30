//! MolmoAct2 weights on a HIP device, in BF16.
//!
//! Built from this port's [`host::Checkpoint`]. Two packings happen here, both
//! once at load and never per inference:
//!
//! * the ViT's separate `wq`/`wk`/`wv` become one `[hidden, 3·hidden]`
//!   projection with one concatenated bias, so the tower runs one GEMM and one
//!   `split_qkv_bias` per block instead of three GEMMs.
//! * the action expert's fused `self_attn.qkv` stays packed `[hidden,
//!   3·hidden]`, as the text `att_proj` already did: one wide GEMM fills the
//!   memory system where three 768-wide calls cannot, and the forward reads
//!   the q/k/v column sections as strided views (2026-11-26).
//! * the text MLP's fused `ff_proj` is **split into `gate` and `up`**. The
//!   checkpoint packs `[up | gate]`, the opposite of LLaMA's order, and the
//!   backend's packed GeGLU assumes gate-first. Splitting is FLOP-neutral
//!   (two `[S, hidden, inner]` GEMMs instead of one `[S, hidden, 2·inner]`)
//!   and lets the existing `silu_mul` do the activation, so no new kernel is
//!   needed and no ordering assumption is left implicit in the runtime.
//!   Measured 2026-11-25: the split and packed forms run at the same ~40
//!   TF/s (both non-splitK, at the library wall), and the packed form's
//!   scalar `packed_silu_mul` is slower than the vectorized `silu_mul` —
//!   packing this family is a measured non-win and stays split.
//!
//! Every matrix keeps the row-major `[in, out]` the checkpoint reader produced.

use apxinf_core::{DType, Error, Result, Tensor};
use apxinf_hip::HipContext;
use half::bf16;

use super::host::{self, Checkpoint};
use super::super::config::Config;

/// A row-major `[in, out]` projection and its optional bias.
pub struct Linear {
    pub weight: Tensor,
    pub bias: Option<Tensor>,
}

/// LayerNorm with a learned scale and offset.
pub struct LayerNorm {
    pub weight: Tensor,
    pub bias: Tensor,
}

pub struct VisionLayer {
    pub attention_norm: LayerNorm,
    /// `[hidden, 3·hidden]` with the bias concatenated the same way.
    pub qkv: Linear,
    pub output: Linear,
    pub ffn_norm: LayerNorm,
    pub w1: Linear,
    pub w1_packed: bool,
    pub w2: Linear,
}

pub struct TextLayer {
    pub attn_norm: Tensor,
    /// The checkpoint's fused `att_proj`, kept packed `[hidden, q + 2·kv]`:
    /// one `[tokens, hidden, q+2·kv]` GEMM runs at the library rate where the
    /// separate q (28.3 TF/s, 3.2-wave tail) and k/v (23.5, 0.8-wave
    /// starvation) projections do not (37.8 TF/s measured, 2026-11-25).
    /// The forward reads the q/k/v column sections as strided views of the
    /// one GEMM output — no split kernel (2026-11-25).
    pub qkv: Linear,
    pub q_norm: Tensor,
    pub k_norm: Tensor,
    pub attn_out: Linear,
    pub ff_norm: Tensor,
    /// Packed `[gate | up]` (`[hidden, 2*inner]`): checkpoint `[up | gate]`
    /// halves are swapped once at load time so one GEMM + vectorized
    /// `packed_silu_mul` replaces two GEMMs.
    pub gate_up: Linear,
    /// True when `gate_up.weight` is pre-packed in 2LDS 128x32 layout for fused
    /// `gemm_gate_up_silu_2lds` (production 2560/9728 geometry).
    pub gate_up_packed: bool,
    pub ff_out: Linear,
}

pub struct ActionBlock {
    /// The checkpoint's fused `self_attn.qkv`, kept packed `[hidden, 3·hidden]`
    /// with its bias: one `[10, 768] x [768, 2304]` GEMM measured 152 GB/s
    /// against 59 GB/s for each separate 768-wide call (2026-11-26 profile) —
    /// the wider tile fills the memory system where the narrow one cannot,
    /// the same measured law the text qkv and act gate_up fusions follow. The
    /// forward reads the q/k/v column sections as strided views of the one
    /// GEMM output: the QK-norm+RoPE kernel and the self-attention kernel
    /// both take the packed row width.
    pub qkv: Linear,
    pub self_out: Linear,
    pub cross_q: Linear,
    pub cross_out: Linear,
    /// gate and up fused along the output dimension: both consume the same
    /// `normed` input, and one [10, 768] x [768, 6144] GEMM measured 211 GB/s
    /// against 138 GB/s for each separate [768, 3072] call — the wider tile
    /// fills the memory system where the narrow one cannot. `silu_mul` reads
    /// the two halves of the packed output as its gate/up operands.
    pub gate_up: Linear,
    pub down: Linear,
    pub modulation: Linear,
    /// True when qkv/self_out/cross_out/gate_up/down weights are pre-packed
    /// in Wave32-512B tiled WMMA layout (production 768/3072 geometry).
    pub w32_packed: bool,
}

pub struct ActionWeights {
    pub action_embed: Linear,
    pub time_first: Linear,
    pub time_second: Linear,
    pub context_k: Linear,
    pub context_v: Linear,
    pub blocks: Vec<ActionBlock>,
    pub final_linear: Linear,
    pub final_modulation: Linear,
}

pub struct HipMolmoAct2Weights {
    pub patch_embedding: Linear,
    pub position_embedding: Tensor,
    pub vision_layers: Vec<VisionLayer>,
    pub pooling_q: Linear,
    pub pooling_k: Linear,
    pub pooling_v: Linear,
    pub pooling_out: Linear,
    pub projector_gate_up: Linear,
    /// True when `projector_gate_up.weight` is pre-packed in 2LDS 128x32 layout
    /// for fused `gemm_gate_up_silu_2lds` (production 1152/9728 geometry).
    pub projector_gate_up_packed: bool,
    pub projector_w2: Linear,
    pub token_embedding: Tensor,
    pub text_layers: Vec<TextLayer>,
    pub ln_f: Tensor,
    pub action: ActionWeights,
}

impl HipMolmoAct2Weights {
    pub fn from_checkpoint(checkpoint: Checkpoint, ctx: &HipContext, config: &Config) -> Result<Self> {
        let mut vision_layers = Vec::with_capacity(checkpoint.vision_blocks.len());
        for block in checkpoint.vision_blocks {
            let mut vl = VisionLayer {
                attention_norm: layer_norm(&block.attention_norm, ctx)?,
                qkv: fuse_qkv_padded(&block.q, &block.k, &block.v, ctx)?,
                output: linear(&block.output, ctx)?,
                ffn_norm: layer_norm(&block.ffn_norm, ctx)?,
                w1: linear(&block.w1, ctx)?,
                w1_packed: false,
                w2: linear(&block.w2, ctx)?,
            };
            if config.vit.hidden_size == 1152 && config.vit.intermediate_size == 4304 && vl.w1.bias.is_some() {
                pack_vision_w1(&mut vl, ctx)?;
            }
            vision_layers.push(vl);
            // `block` is dropped here, releasing its host tensors before the
            // next layer's arrive: on a machine where the checkpoint and the
            // device tree only just both fit, the peak is what matters.
            drop(block);
        }

        let mut text_layers = Vec::with_capacity(checkpoint.text_layers.len());
        for layer in checkpoint.text_layers {
            // The checkpoint packs `[up | gate]`; swap to `[gate | up]` once at load.
            let gate_up = swap_packed_gate_up(&layer.ff_proj, config.text.intermediate_size, ctx)?;
            if layer.att_proj.bias.is_some() {
                return Err(Error::Other(
                    "molmoact2 text att_proj has a bias; the fused qkv path assumes none".into(),
                ));
            }
            let mut tl = TextLayer {
                attn_norm: bf16_to_device(&layer.attn_norm.weight, ctx)?,
                qkv: linear(&layer.att_proj, ctx)?,
                q_norm: bf16_to_device(&layer.q_norm.weight, ctx)?,
                k_norm: bf16_to_device(&layer.k_norm.weight, ctx)?,
                attn_out: linear(&layer.attn_out, ctx)?,
                ff_norm: bf16_to_device(&layer.ff_norm.weight, ctx)?,
                gate_up,
                gate_up_packed: false,
                ff_out: linear(&layer.ff_out, ctx)?,
            };
            if config.text.hidden_size == 2560 && config.text.intermediate_size == 9728 {
                pack_text_gate_up(&mut tl, ctx)?;
            }
            text_layers.push(tl);
            drop(layer);
        }

        let pack_action = config.action.hidden_size == 768
            && config.action.intermediate_size == 3072
            && config.action.qkv_width() == 2304;
        let mut blocks = Vec::with_capacity(checkpoint.action.blocks.len());
        for block in checkpoint.action.blocks {
            let mut ab = ActionBlock {
                qkv: linear(&block.qkv, ctx)?,
                self_out: linear(&block.self_out, ctx)?,
                cross_q: linear(&block.cross_q, ctx)?,
                cross_out: linear(&block.cross_out, ctx)?,
                gate_up: fuse_gate_up(&block.gate, &block.up, ctx)?,
                down: linear(&block.down, ctx)?,
                modulation: reorder_modulation(&block.modulation, config.action.hidden_size, 9, 3, ctx)?,
                w32_packed: false,
            };
            if pack_action {
                pack_action_block(&mut ab, ctx)?;
            }
            blocks.push(ab);
            drop(block);
        }

        Ok(Self {
            patch_embedding: linear(&checkpoint.patch_embedding, ctx)?,
            position_embedding: bf16_to_device(&checkpoint.position_embedding, ctx)?,
            vision_layers,
            pooling_q: linear(&checkpoint.pooling.q, ctx)?,
            pooling_k: linear(&checkpoint.pooling.k, ctx)?,
            pooling_v: linear(&checkpoint.pooling.v, ctx)?,
            pooling_out: linear(&checkpoint.pooling.output, ctx)?,
            projector_gate_up: {
                let mut lin = fuse_gate_up(&checkpoint.projector.w1, &checkpoint.projector.w3, ctx)?;
                if config.adapter.hidden_size == 1152 && config.adapter.intermediate_size == 9728 {
                    pack_linear_gate_up(&mut lin, ctx)?;
                }
                lin
            },
            projector_gate_up_packed: config.adapter.hidden_size == 1152
                && config.adapter.intermediate_size == 9728,
            projector_w2: linear(&checkpoint.projector.w2, ctx)?,
            token_embedding: bf16_to_device(&checkpoint.token_embedding, ctx)?,
            text_layers,
            ln_f: bf16_to_device(&checkpoint.ln_f.weight, ctx)?,
            action: ActionWeights {
                action_embed: linear(&checkpoint.action.action_embed, ctx)?,
                time_first: linear(&checkpoint.action.time_first, ctx)?,
                time_second: linear(&checkpoint.action.time_second, ctx)?,
                context_k: linear(&checkpoint.action.context_k, ctx)?,
                context_v: linear(&checkpoint.action.context_v, ctx)?,
                blocks,
                final_linear: linear(&checkpoint.action.final_linear, ctx)?,
                final_modulation: reorder_modulation(
                &checkpoint.action.final_modulation,
                config.action.hidden_size,
                2,
                2,
                ctx,
            )?,
            },
        })
    }
}

fn linear(source: &host::Linear, ctx: &HipContext) -> Result<Linear> {
    Ok(Linear {
        weight: bf16_to_device(&source.weight, ctx)?,
        bias: source
            .bias
            .as_ref()
            .map(|bias| bf16_to_device(bias, ctx))
            .transpose()?,
    })
}

fn layer_norm(source: &host::LayerNorm, ctx: &HipContext) -> Result<LayerNorm> {
    Ok(LayerNorm {
        weight: bf16_to_device(&source.weight, ctx)?,
        bias: bf16_to_device(&source.bias, ctx)?,
    })
}

/// The bias-folded fused qkv weight, from an already-fused `[k, n]` weight
/// and its `[n]` bias: the row at index `k` carries the bias, the remaining
/// `QKV_ONES_PAD - 1` rows are zero, and no separate bias survives. The qkv
/// GEMM's K dimension covers the bias in its last k-slice, so the product
/// leaves already biased and the separate bias pass over the
/// `[rows, 3 * hidden]` output disappears (one 31 µs launch per block,
/// ~0.78 ms per forward). The norm kernels that feed this GEMM write the
/// matching ones-row A operand: `layer_norm_qkv` for block 0 and
/// `bias_residual_layer_norm_qkv` for every fused tail.
///
/// Numerically the fold is one rounding point instead of two -- the bias
/// enters the GEMM's F32 accumulator directly -- so each output element
/// differs from the separately-biased product by at most one BF16 ulp;
/// the acceptance gate covers it.
fn bias_folded_qkv(weight: &Tensor, bias: &Tensor, ctx: &HipContext) -> Result<Linear> {
    let dims = weight.shape().dims();
    if dims.len() != 2 {
        return Err(Error::Other(format!(
            "molmoact2 qkv bias fold expects a 2-D weight, got {dims:?}"
        )));
    }
    let (rows, cols) = (dims[0], dims[1]);
    if bias.shape().numel() != cols {
        return Err(Error::Other(format!(
            "molmoact2 qkv bias fold expects a [{cols}] bias, got {}",
            bias.shape()
        )));
    }
    let data = f32_values(weight)?;
    let bias_values = f32_values(bias)?;
    let padded_rows = rows + apxinf_hip::native::QKV_ONES_PAD;
    let mut padded = vec![0f32; padded_rows * cols];
    padded[..rows * cols].copy_from_slice(&data);
    padded[rows * cols..(rows + 1) * cols].copy_from_slice(&bias_values);
    Ok(Linear {
        weight: bf16_to_device(&Tensor::from_f32(vec![padded_rows, cols], &padded)?, ctx)?,
        bias: None,
    })
}

/// Concatenate `q`, `k` and `v` along the output dimension, then fold the
/// fused bias into the weight via [`bias_folded_qkv`].
fn fuse_qkv_padded(q: &host::Linear, k: &host::Linear, v: &host::Linear, ctx: &HipContext) -> Result<Linear> {
    let weight = concat_columns(&[&q.weight, &k.weight, &v.weight])?;
    let bias = match (&q.bias, &k.bias, &v.bias) {
        (Some(a), Some(b), Some(c)) => concat(&[a, b, c])?,
        _ => {
            return Err(Error::Other(
                "molmoact2 qkv bias fold needs all three biases".into(),
            ))
        }
    };
    bias_folded_qkv(&weight, &bias, ctx)
}

/// Split a fused `[in, 2·inner]` projection into its two `[in, inner]` halves,
/// returning them in `(first, second)` order as stored.
fn swap_packed_gate_up(
    packed: &host::Linear,
    inner: usize,
    ctx: &HipContext,
) -> Result<Linear> {
    let dims = packed.weight.shape().dims();
    if dims.len() != 2 || dims[1] != 2 * inner {
        return Err(Error::Other(format!(
            "molmoact2 packed projection expects [in, {inner}*2], got {dims:?}"
        )));
    }
    if packed.bias.is_some() {
        return Err(Error::Other(
            "molmoact2 text ff_proj has a bias; packed path assumes none".into(),
        ));
    }
    let (rows, cols) = (dims[0], dims[1]);
    let source = f32_values(&packed.weight)?;
    let mut swapped = vec![0f32; rows * cols];
    for r in 0..rows {
        let src = &source[r * cols..(r + 1) * cols];
        let dst = &mut swapped[r * cols..(r + 1) * cols];
        dst[..inner].copy_from_slice(&src[inner..]);
        dst[inner..].copy_from_slice(&src[..inner]);
    }
    Ok(Linear {
        weight: bf16_to_device(&Tensor::from_f32(vec![rows, cols], &swapped)?, ctx)?,
        bias: None,
    })
}

#[allow(dead_code)]
fn split_packed(
    packed: &host::Linear,
    inner: usize,
    ctx: &HipContext,
) -> Result<(Linear, Linear)> {
    let dims = packed.weight.shape().dims();
    if dims.len() != 2 || dims[1] != 2 * inner {
        return Err(Error::Other(format!(
            "molmoact2 packed projection expects [in, {inner}*2], got {dims:?}"
        )));
    }
    let (rows, cols) = (dims[0], dims[1]);
    let source = f32_values(&packed.weight)?;
    let mut first = vec![0f32; rows * inner];
    let mut second = vec![0f32; rows * inner];
    for r in 0..rows {
        let row = &source[r * cols..(r + 1) * cols];
        first[r * inner..(r + 1) * inner].copy_from_slice(&row[..inner]);
        second[r * inner..(r + 1) * inner].copy_from_slice(&row[inner..]);
    }
    let make = |data: Vec<f32>| -> Result<Linear> {
        Ok(Linear {
            weight: bf16_to_device(&Tensor::from_f32(vec![rows, inner], &data)?, ctx)?,
            bias: None,
        })
    };
    Ok((make(first)?, make(second)?))
}

/// Reorder a modulation projection's output chunks into the layout the fused
/// adaptive norm expects. The reference emits `(shift, scale, gate)` per
/// sublayer; `ada_rms_norm` takes `[scale; shift]` and the gate on its own, so
/// the columns are permuted once here and inference reads them in place.
fn reorder_modulation(
    source: &host::Linear,
    width: usize,
    chunks: usize,
    per_group: usize,
    ctx: &HipContext,
) -> Result<Linear> {
    let dims = source.weight.shape().dims();
    if dims.len() != 2
        || dims[1] != chunks * width
        || per_group == 0
        || chunks % per_group != 0
    {
        return Err(Error::Other(format!(
            "molmoact2 modulation expects [in, {}] in groups of {per_group}, got {dims:?}",
            chunks * width
        )));
    }
    // The reference emits (shift, scale[, gate]) per group; emit
    // (scale, shift[, gate]) so the first `2 * width` of each group is directly
    // the `[scale; shift]` style pair `ada_rms_norm` takes, and the optional
    // third chunk is the gate.
    let order: Vec<usize> = (0..chunks / per_group)
        .flat_map(|group| {
            let base = group * per_group;
            (0..per_group).map(move |slot| match slot {
                0 => base + 1,
                1 => base,
                other => base + other,
            })
        })
        .collect();
    let rows = dims[0];
    let data = f32_values(&source.weight)?;
    let bias = source.bias.as_ref().map(|b| f32_values(b)).transpose()?;
    let mut weight = vec![0f32; rows * chunks * width];
    let mut new_bias = vec![0f32; chunks * width];
    for (target, &source_chunk) in order.iter().enumerate() {
        for r in 0..rows {
            let from = r * chunks * width + source_chunk * width;
            let to = r * chunks * width + target * width;
            weight[to..to + width].copy_from_slice(&data[from..from + width]);
        }
        if let Some(b) = &bias {
            let from = source_chunk * width;
            new_bias[target * width..(target + 1) * width]
                .copy_from_slice(&b[from..from + width]);
        }
    }
    Ok(Linear {
        weight: bf16_to_device(&Tensor::from_f32(vec![rows, chunks * width], &weight)?, ctx)?,
        bias: bias
            .as_ref()
            .map(|_| Tensor::from_f32(vec![chunks * width], &new_bias))
            .transpose()?
            .map(|t| bf16_to_device(&t, ctx))
            .transpose()?,
    })
}

/// Concatenate a block's gate and up projections along the output dimension,
/// `[in, 2 * inner]`, gate half first — the layout `silu_mul`'s operands slice.
fn fuse_gate_up(gate: &host::Linear, up: &host::Linear, ctx: &HipContext) -> Result<Linear> {
    let gw = f32_values(&gate.weight)?;
    let uw = f32_values(&up.weight)?;
    let (rows, inner) = (gw.len() / gate.weight.shape().dims()[1], gate.weight.shape().dims()[1]);
    let mut packed = Vec::with_capacity(gw.len() + uw.len());
    for r in 0..rows {
        packed.extend_from_slice(&gw[r * inner..(r + 1) * inner]);
        packed.extend_from_slice(&uw[r * inner..(r + 1) * inner]);
    }
    Ok(Linear {
        weight: bf16_to_device(&Tensor::from_f32(vec![rows, 2 * inner], &packed)?, ctx)?,
        bias: None,
    })
}

/// Concatenate 2-D tensors along their second dimension.
fn concat_columns(tensors: &[&Tensor]) -> Result<Tensor> {
    let first = tensors
        .first()
        .ok_or_else(|| Error::Other("molmoact2 concat needs at least one tensor".into()))?;
    let dims = first.shape().dims();
    if dims.len() != 2 {
        return Err(Error::Other(format!(
            "molmoact2 concat expects 2-D tensors, got {dims:?}"
        )));
    }
    let rows = dims[0];
    if tensors.iter().any(|t| t.shape().dims()[0] != rows) {
        return Err(Error::Other(
            "molmoact2 concat needs a shared row count".into(),
        ));
    }
    let cols: usize = tensors.iter().map(|t| t.shape().dims()[1]).sum();
    let mut out = vec![0f32; rows * cols];
    for r in 0..rows {
        let mut at = r * cols;
        for tensor in tensors {
            let width = tensor.shape().dims()[1];
            let data = f32_values(tensor)?;
            out[at..at + width].copy_from_slice(&data[r * width..(r + 1) * width]);
            at += width;
        }
    }
    Tensor::from_f32(vec![rows, cols], &out)
}

/// Concatenate 1-D tensors.
fn concat(tensors: &[&Tensor]) -> Result<Tensor> {
    let mut out = Vec::new();
    for tensor in tensors {
        out.extend_from_slice(&f32_values(tensor)?);
    }
    Tensor::from_f32(vec![out.len()], &out)
}

/// Read a tensor's values as F32, converting BF16/F16 if the checkpoint is
/// already stored that way. The shipped MolmoAct2 checkpoint is F32, but the
/// packing helpers must not depend on that.
fn f32_values(tensor: &Tensor) -> Result<Vec<f32>> {
    match tensor.dtype() {
        DType::F32 => Ok(tensor.as_f32()?.to_vec()),
        DType::BF16 => Ok(tensor.as_bf16()?.iter().map(|v| v.to_f32()).collect()),
        DType::F16 => Ok(tensor.as_f16()?.iter().map(|v| v.to_f32()).collect()),
        other => Err(Error::Other(format!(
            "molmoact2 weight has unsupported dtype {other:?}"
        ))),
    }
}

fn bf16_to_device(tensor: &Tensor, ctx: &HipContext) -> Result<Tensor> {
    let dims = tensor.shape().dims();
    let converted = match tensor.dtype() {
        DType::BF16 => tensor.clone(),
        DType::F32 | DType::F16 => {
            let half: Vec<bf16> = f32_values(tensor)?
                .into_iter()
                .map(bf16::from_f32)
                .collect();
            Tensor::from_bf16(dims, &half)?
        }
        other => {
            return Err(Error::Other(format!(
                "molmoact2 weight has unsupported dtype {other:?}"
            )))
        }
    };
    ctx.to_device(&converted)
}

impl HipMolmoAct2Weights {
    /// Build the device tree from seeded synthetic values, generating and
    /// uploading one tensor at a time.
    ///
    /// The real checkpoint is 21.8 GB of F32 on the host before conversion,
    /// which does not fit beside the 10.9 GB BF16 tree it becomes. This and
    /// [`Self::from_checkpoint`] therefore share a shape walk but not a
    /// lifetime: nothing here holds a host tensor after its upload, so a
    /// full-size geometry can be exercised — and timed — on a machine that
    /// cannot hold the checkpoint.
    pub fn synthetic(config: &Config, ctx: &HipContext, seed: u64) -> Result<Self> {
        use std::cell::Cell;
        let state = Cell::new(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);
        let mut linear_of = |rows: usize, cols: usize, bias: usize| -> Result<Linear> {
            let weight = synth(&state, &[rows, cols], ctx)?;
            let bias = if bias > 0 { Some(synth(&state, &[bias], ctx)?) } else { None };
            Ok(Linear { weight, bias })
        };

        let v = &config.vit;
        let a = &config.adapter;
        let t = &config.text;
        let act = &config.action;

        let mut vision_layers = Vec::with_capacity(v.built_layers);
        for _ in 0..v.built_layers {
            let mut vl = VisionLayer {
                attention_norm: LayerNorm {
                    weight: synth(&state, &[v.hidden_size], ctx)?,
                    bias: synth(&state, &[v.hidden_size], ctx)?,
                },
                // The bias-folded fused qkv this port builds (matching the
                // checkpoint path's contract), not the checkpoint's three.
                qkv: bias_folded_qkv(
                    &synth_values(&state, &[v.hidden_size, 3 * v.hidden_size])?,
                    &synth_values(&state, &[3 * v.hidden_size])?,
                    ctx,
                )?,
                output: linear_of(v.hidden_size, v.hidden_size, v.hidden_size)?,
                ffn_norm: LayerNorm {
                    weight: synth(&state, &[v.hidden_size], ctx)?,
                    bias: synth(&state, &[v.hidden_size], ctx)?,
                },
                w1: linear_of(v.hidden_size, v.intermediate_size, v.intermediate_size)?,
                w1_packed: false,
                w2: linear_of(v.intermediate_size, v.hidden_size, v.hidden_size)?,
            };
            if v.hidden_size == 1152 && v.intermediate_size == 4304 && vl.w1.bias.is_some() {
                pack_vision_w1(&mut vl, ctx)?;
            }
            vision_layers.push(vl);
        }

        let mut text_layers = Vec::with_capacity(t.num_layers);
        for _ in 0..t.num_layers {
            let mut tl = TextLayer {
                attn_norm: synth(&state, &[t.hidden_size], ctx)?,
                qkv: linear_of(t.hidden_size, t.q_width() + 2 * t.kv_width(), 0)?,
                q_norm: synth(&state, &[t.head_dim], ctx)?,
                k_norm: synth(&state, &[t.head_dim], ctx)?,
                attn_out: linear_of(t.q_width(), t.hidden_size, 0)?,
                ff_norm: synth(&state, &[t.hidden_size], ctx)?,
                gate_up: linear_of(t.hidden_size, 2 * t.intermediate_size, 0)?,
                gate_up_packed: false,
                ff_out: linear_of(t.intermediate_size, t.hidden_size, 0)?,
            };
            if t.hidden_size == 2560 && t.intermediate_size == 9728 {
                pack_text_gate_up(&mut tl, ctx)?;
            }
            text_layers.push(tl);
        }

        let pack_action = act.hidden_size == 768
            && act.intermediate_size == 3072
            && act.qkv_width() == 2304;
        let mut blocks = Vec::with_capacity(act.num_layers);
        for _ in 0..act.num_layers {
            let mut ab = ActionBlock {
                qkv: linear_of(act.hidden_size, act.qkv_width(), act.qkv_width())?,
                self_out: linear_of(act.hidden_size, act.hidden_size, act.hidden_size)?,
                cross_q: linear_of(act.hidden_size, act.hidden_size, act.hidden_size)?,
                cross_out: linear_of(act.hidden_size, act.hidden_size, act.hidden_size)?,
                gate_up: linear_of(act.hidden_size, 2 * act.intermediate_size, 0)?,
                down: linear_of(act.intermediate_size, act.hidden_size, act.hidden_size)?,
                modulation: linear_of(
                    act.hidden_size,
                    9 * act.hidden_size,
                    9 * act.hidden_size,
                )?,
                w32_packed: false,
            };
            if pack_action {
                pack_action_block(&mut ab, ctx)?;
            }
            blocks.push(ab);
        }

        Ok(Self {
            patch_embedding: linear_of(v.patch_width(), v.hidden_size, v.hidden_size)?,
            position_embedding: synth(
                &state,
                &[v.patches_per_image(), v.hidden_size],
                ctx,
            )?,
            vision_layers,
            pooling_q: linear_of(a.stacked_width(), a.hidden_size, a.hidden_size)?,
            pooling_k: linear_of(a.stacked_width(), a.hidden_size, a.hidden_size)?,
            pooling_v: linear_of(a.stacked_width(), a.hidden_size, a.hidden_size)?,
            pooling_out: linear_of(a.hidden_size, a.hidden_size, a.hidden_size)?,
            projector_gate_up: {
                let mut lin = linear_of(a.hidden_size, 2 * a.intermediate_size, 0)?;
                if a.hidden_size == 1152 && a.intermediate_size == 9728 {
                    pack_linear_gate_up(&mut lin, ctx)?;
                }
                lin
            },
            projector_gate_up_packed: a.hidden_size == 1152 && a.intermediate_size == 9728,
            projector_w2: linear_of(a.intermediate_size, a.text_hidden_size, 0)?,
            token_embedding: synth(
                &state,
                &[t.embedding_rows(), t.hidden_size],
                ctx,
            )?,
            text_layers,
            ln_f: synth(&state, &[t.hidden_size], ctx)?,
            action: ActionWeights {
                action_embed: linear_of(config.action_dim, act.hidden_size, act.hidden_size)?,
                time_first: linear_of(
                    act.timestep_embed_dim,
                    act.hidden_size,
                    act.hidden_size,
                )?,
                time_second: linear_of(act.hidden_size, act.hidden_size, act.hidden_size)?,
                context_k: linear_of(act.context_width, act.hidden_size, 0)?,
                context_v: linear_of(act.context_width, act.hidden_size, 0)?,
                blocks,
                final_linear: linear_of(act.hidden_size, config.action_dim, config.action_dim)?,
                final_modulation: linear_of(
                    act.hidden_size,
                    2 * act.hidden_size,
                    2 * act.hidden_size,
                )?,
            },
        })
    }
}

/// Generate a seeded tensor and upload it, keeping nothing on the host.
fn synth(
    state: &std::cell::Cell<u64>,
    dims: &[usize],
    ctx: &HipContext,
) -> Result<Tensor> {
    ctx.to_device(&synth_values(state, dims)?)
}

/// The host-side half of [`synth`]: the seeded generator without the upload,
/// for callers that assemble a packed tensor on the host first.
fn synth_values(state: &std::cell::Cell<u64>, dims: &[usize]) -> Result<Tensor> {
    let count: usize = dims.iter().product();
    let values: Vec<bf16> = (0..count)
        .map(|_| {
            let next = state
                .get()
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            state.set(next);
            // Centered in [-0.05, 0.05): a deep stack stays finite, and a
            // zeroed buffer would not look like this.
            bf16::from_f32(((next >> 33) as f32 / (1u64 << 31) as f32 - 0.5) * 0.1)
        })
        .collect();
    Tensor::from_bf16(dims.to_vec(), &values)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn concatenates_columns_row_major() {
        // [2, 1] and [2, 2] -> [2, 3], rows kept together.
        let a = Tensor::from_f32(vec![2, 1], &[1.0, 4.0]).unwrap();
        let b = Tensor::from_f32(vec![2, 2], &[2.0, 3.0, 5.0, 6.0]).unwrap();
        let joined = concat_columns(&[&a, &b]).unwrap();
        assert_eq!(joined.shape().dims(), vec![2, 3]);
        assert_eq!(joined.as_f32().unwrap(), &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    }
}

#[cfg(test)]
mod reorder_tests {
    use super::*;

    /// The reference emits `(shift, scale, gate)` per sublayer; the fused norm
    /// wants `(scale, shift)`. Check the permutation without a device by
    /// running the same index walk the loader performs.
    fn order(chunks: usize, per_group: usize) -> Vec<usize> {
        (0..chunks / per_group)
            .flat_map(|group| {
                let base = group * per_group;
                (0..per_group).map(move |slot| match slot {
                    0 => base + 1,
                    1 => base,
                    other => base + other,
                })
            })
            .collect()
    }

    #[test]
    fn reorders_nine_modulation_chunks_into_scale_shift_gate_groups() {
        assert_eq!(order(9, 3), vec![1, 0, 2, 4, 3, 5, 7, 6, 8]);
    }

    #[test]
    fn reorders_the_final_layers_two_chunks_into_scale_shift() {
        assert_eq!(order(2, 2), vec![1, 0]);
    }
}

fn pack_action_block(ab: &mut ActionBlock, ctx: &HipContext) -> Result<()> {
    let repack_n2 = |w: &Tensor| -> Result<Tensor> {
        let dst = ctx.to_device(&Tensor::zeros(w.shape().dims().to_vec(), DType::BF16))?;
        apxinf_hip::native::pack_w32_n2(ctx, w, &dst)?;
        Ok(dst)
    };
    let repack_gu = |w: &Tensor| -> Result<Tensor> {
        let dst = ctx.to_device(&Tensor::zeros(w.shape().dims().to_vec(), DType::BF16))?;
        apxinf_hip::native::pack_w32_gate_up(ctx, w, &dst)?;
        Ok(dst)
    };
    ab.qkv.weight = repack_n2(&ab.qkv.weight)?;
    ab.self_out.weight = repack_n2(&ab.self_out.weight)?;
    ab.cross_q.weight = repack_n2(&ab.cross_q.weight)?;
    ab.cross_out.weight = repack_n2(&ab.cross_out.weight)?;
    ab.gate_up.weight = repack_gu(&ab.gate_up.weight)?;
    ab.down.weight = repack_n2(&ab.down.weight)?;
    ctx.synchronize()?;
    ab.w32_packed = true;
    Ok(())
}

fn pack_vision_w1(vl: &mut VisionLayer, ctx: &HipContext) -> Result<()> {
    let dims = vl.w1.weight.shape().dims();
    let (k, n) = (dims[0], dims[1]);
    let padded_n = ((n + 127) / 128) * 128;
    let dst = ctx.to_device(&Tensor::zeros(vec![k, padded_n], DType::BF16))?;
    apxinf_hip::native::pack_128x32(ctx, &vl.w1.weight, &dst)?;
    ctx.synchronize()?;
    vl.w1.weight = dst;
    vl.w1_packed = true;
    Ok(())
}

fn pack_linear_gate_up(lin: &mut Linear, ctx: &HipContext) -> Result<()> {
    let dst = ctx.to_device(&Tensor::zeros(
        lin.weight.shape().dims().to_vec(),
        DType::BF16,
    ))?;
    apxinf_hip::native::pack_gate_up_128x32(ctx, &lin.weight, &dst)?;
    ctx.synchronize()?;
    lin.weight = dst;
    Ok(())
}

fn pack_text_gate_up(tl: &mut TextLayer, ctx: &HipContext) -> Result<()> {
    pack_linear_gate_up(&mut tl.gate_up, ctx)?;
    tl.gate_up_packed = true;
    Ok(())
}
