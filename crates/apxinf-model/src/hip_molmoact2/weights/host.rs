//! The MolmoAct2 SafeTensors checkpoint, read into host tensors.
//!
//! Owned by `hip_molmoact2`. The reference checkpoint stores every projection
//! in Hugging Face `[out, in]` order; each matrix is transposed here to the
//! row-major `[in, out]` the GEMMs consume, once at load, so inference never
//! re-derives a layout.
//!
//! The key layout is the one the shipped checkpoint actually uses, verified
//! against its safetensors headers rather than taken from the reference model
//! code:
//!
//! ```text
//! model.vision_backbone.image_vit.{patch_embedding, positional_embedding,
//!     transformer.resblocks.N.{attention.w{q,k,v,o}, attention_norm, ff_norm,
//!                              feed_forward.w1/w2}}
//! model.vision_backbone.{image_pooling_2d.w{q,k,v,o}, image_projector.w1/w2/w3}
//! model.transformer.{wte.embedding, wte.new_embedding, ln_f,
//!     blocks.N.{attn_norm, ff_norm, self_attn.{att_proj, attn_out, q_norm, k_norm},
//!               mlp.{ff_proj, ff_out}}}
//! model.action_expert.{action_embed, time_embed.1/.3, context_k_proj,
//!     context_v_proj, blocks.N.{self_attn.qkv, self_attn.out_proj,
//!     cross_attn.q_proj, cross_attn.out_proj, mlp.gate_proj/up_proj/down_proj,
//!     modulation.linear}, final_layer.{linear, modulation.linear}}
//! ```
//!
//! Three things the mapping deliberately encodes, each verified in the
//! reference implementation:
//!
//! * the action expert has **no** RMSNorm weights. Its norms are constructed
//!   with `elementwise_affine=False`, so [`ActionBlock`] carries no norm scale
//!   and the operator must normalize without one.
//! * `ff_proj` packs `[up | gate]`, not LLaMA's `[gate | up]`: the reference
//!   chunks the projection output and sends the **second** half through SiLU.
//!   The packing is kept as stored and the consumer slices accordingly.
//! * the two `<|image|>` spans are separate blocks in the prompt but attend to
//!   each other, so nothing here may assume one contiguous image run.

use std::collections::HashMap;
use std::path::Path;

use apxinf_core::{DType, Error, Result, Tensor};

use super::super::config::Config;

/// Row-major `[in, out]` projection and its optional bias.
pub struct Linear {
    pub weight: Tensor,
    pub bias: Option<Tensor>,
}

/// LayerNorm with a learned scale and offset (the ViT's norms).
pub struct LayerNorm {
    pub weight: Tensor,
    pub bias: Tensor,
}

/// A learned RMSNorm scale, shape `[dim]` (the text backbone's norms and the
/// per-head qk norms).
pub struct NormScale {
    pub weight: Tensor,
}

pub struct VisionBlock {
    pub attention_norm: LayerNorm,
    pub q: Linear,
    pub k: Linear,
    pub v: Linear,
    pub output: Linear,
    pub ffn_norm: LayerNorm,
    pub w1: Linear,
    pub w2: Linear,
}

/// The Molmo adapter's pooling attention: queries are the per-window means of
/// the stacked ViT features, keys and values the stacked features themselves.
pub struct ImagePooling {
    pub q: Linear,
    pub k: Linear,
    pub v: Linear,
    pub output: Linear,
}

/// The Molmo adapter's SwiGLU projector into the text width. No biases.
pub struct Projector {
    pub w1: Linear,
    pub w2: Linear,
    pub w3: Linear,
}

pub struct TextLayer {
    pub attn_norm: NormScale,
    /// Fused `[q | k | v]`, width [`TextConfig::qkv_width`](super::super::config::TextConfig).
    pub att_proj: Linear,
    pub q_norm: NormScale,
    pub k_norm: NormScale,
    pub attn_out: Linear,
    pub ff_norm: NormScale,
    /// Fused `[up | gate]`; the second half is the gate.
    pub ff_proj: Linear,
    pub ff_out: Linear,
}

pub struct ActionBlock {
    /// Fused self-attention `[q | k | v]`.
    pub qkv: Linear,
    pub self_out: Linear,
    pub cross_q: Linear,
    pub cross_out: Linear,
    pub gate: Linear,
    pub up: Linear,
    pub down: Linear,
    /// `conditioning -> 9 * width` chunks of `(shift, scale, gate)` for the
    /// self-attention, cross-attention and MLP inputs, in that order.
    pub modulation: Linear,
}

pub struct ActionWeights {
    /// `[action_dim, width]`: the flow state's first projection.
    pub action_embed: Linear,
    /// The two layers of the time-embedding MLP; the sinusoid sits before
    /// `first` and a SiLU between the two.
    pub time_first: Linear,
    pub time_second: Linear,
    /// Shared across all blocks: `[context_width, width]`, no bias.
    pub context_k: Linear,
    pub context_v: Linear,
    pub blocks: Vec<ActionBlock>,
    pub final_linear: Linear,
    /// `conditioning -> 2 * width` shift and scale for the final norm.
    pub final_modulation: Linear,
}

pub struct Checkpoint {
    // Vision tower.
    pub patch_embedding: Linear,
    /// `[patches, vit_width]`, already in the reading order the ViT uses.
    pub position_embedding: Tensor,
    pub vision_blocks: Vec<VisionBlock>,
    // Adapter.
    pub pooling: ImagePooling,
    pub projector: Projector,
    // Text backbone.
    /// The full embedding table: `wte.embedding` with `wte.new_embedding`
    /// appended, exactly the `cat` the reference indexes. Row `id` is token
    /// `id`'s embedding, including the special tokens above `vocab_size`.
    pub token_embedding: Tensor,
    pub text_layers: Vec<TextLayer>,
    pub ln_f: NormScale,
    // Action expert.
    pub action: ActionWeights,
}

impl Checkpoint {
    pub fn from_safetensors(config: &Config, path: &Path) -> Result<Self> {
        let (tensors, _) = apxinf_loader::safetensors::load_native_path(path)
            .map_err(|error| Error::Other(format!("load molmoact2 SafeTensors: {error}")))?;
        Self::from_map(config, tensors)
    }

    /// Load a sharded checkpoint one shard at a time, keeping only BF16.
    ///
    /// The shipped checkpoint is 21.8 GB of F32 across five shards, which does
    /// not fit beside the 10.9 GB BF16 tree it becomes on a 32 GB machine. The
    /// loader copies each shard's bytes into tensors, so holding all five at
    /// once is not an option either: this converts each tensor to BF16 as the
    /// shard arrives and drops the shard before opening the next, which halves
    /// the accumulation and keeps only one shard's F32 resident.
    ///
    /// The conversion is the checkpoint reader's, not a runtime choice: the
    /// reference runs F32, and every numerical comparison against it is a
    /// BF16-against-F32 comparison by design.
    pub fn from_safetensors_streaming(config: &Config, path: &Path) -> Result<Self> {
        config.validate()?;
        let files = apxinf_loader::safetensors::safetensors_files(path)
            .map_err(|error| Error::Other(format!("list molmoact2 shards: {error}")))?;
        let mut tensors: HashMap<String, Tensor> = HashMap::new();
        for file in files {
            let (shard, _) = apxinf_loader::safetensors::load_native(&file)
                .map_err(|error| Error::Other(format!("load {}: {error}", file.display())))?;
            for (name, tensor) in shard {
                tensors.insert(name, to_bf16(&tensor)?);
            }
        }
        Self::from_map(config, tensors)
    }

    /// Take every tensor inference needs and check its shape. Tensors the port
    /// does not use — `lm_head`, the depth head, the depth gate — may remain.
    pub fn from_map(config: &Config, mut t: HashMap<String, Tensor>) -> Result<Self> {
        config.validate()?;
        let vision = "model.vision_backbone.image_vit";

        // The patch projection is a flattened 14×14×3 convolution stored as
        // [width, 3·p²]; transposing it gives the [in, out] a GEMM wants, which
        // is why the patch rows are never reordered here.
        let patch = linear(&mut t, &format!("{vision}.patch_embedding"), true)?;
        checked_shape(
            "patch_embedding",
            &patch.weight,
            &[config.vit.patch_width(), config.vit.hidden_size],
        )?;
        let position_embedding = take(&mut t, &format!("{vision}.positional_embedding"))?;
        checked_shape(
            "positional_embedding",
            &position_embedding,
            &[config.vit.patches_per_image(), config.vit.hidden_size],
        )?;

        let mut vision_blocks = Vec::with_capacity(config.vit.built_layers);
        for layer in 0..config.vit.built_layers {
            let p = format!("{vision}.transformer.resblocks.{layer}");
            vision_blocks.push(VisionBlock {
                attention_norm: layer_norm(&mut t, &format!("{p}.attention_norm"))?,
                q: linear(&mut t, &format!("{p}.attention.wq"), true)?,
                k: linear(&mut t, &format!("{p}.attention.wk"), true)?,
                v: linear(&mut t, &format!("{p}.attention.wv"), true)?,
                output: linear(&mut t, &format!("{p}.attention.wo"), true)?,
                ffn_norm: layer_norm(&mut t, &format!("{p}.ffn_norm"))?,
                w1: linear(&mut t, &format!("{p}.feed_forward.w1"), true)?,
                w2: linear(&mut t, &format!("{p}.feed_forward.w2"), true)?,
            });
        }

        let adapter = "model.vision_backbone";
        let pooling = ImagePooling {
            q: linear(&mut t, &format!("{adapter}.image_pooling_2d.wq"), true)?,
            k: linear(&mut t, &format!("{adapter}.image_pooling_2d.wk"), true)?,
            v: linear(&mut t, &format!("{adapter}.image_pooling_2d.wv"), true)?,
            output: linear(&mut t, &format!("{adapter}.image_pooling_2d.wo"), true)?,
        };
        checked_shape(
            "image_pooling_2d.wq",
            &pooling.q.weight,
            &[config.adapter.stacked_width(), config.adapter.hidden_size],
        )?;
        checked_shape(
            "image_pooling_2d.wo",
            &pooling.output.weight,
            &[config.adapter.hidden_size, config.adapter.hidden_size],
        )?;
        let projector = Projector {
            w1: linear(&mut t, &format!("{adapter}.image_projector.w1"), false)?,
            w2: linear(&mut t, &format!("{adapter}.image_projector.w2"), false)?,
            w3: linear(&mut t, &format!("{adapter}.image_projector.w3"), false)?,
        };
        // The projector's input is the *adapter* width, not the stacked ViT
        // width: the pooling attention is what collapses 2 × vit_width into
        // `adapter.hidden_size`, and the SwiGLU starts from there. Verified
        // against the shipped checkpoint, whose `w1` is (9728, 1152).
        for (name, projection) in [("w1", &projector.w1), ("w3", &projector.w3)] {
            checked_shape(
                &format!("image_projector.{name}"),
                &projection.weight,
                &[config.adapter.hidden_size, config.adapter.intermediate_size],
            )?;
        }
        checked_shape(
            "image_projector.w2",
            &projector.w2.weight,
            &[config.adapter.intermediate_size, config.adapter.text_hidden_size],
        )?;

        let text = "model.transformer";
        let token_embedding = take(&mut t, &format!("{text}.wte.embedding"))?;
        checked_shape(
            "wte.embedding",
            &token_embedding,
            &[config.text.vocab_size, config.text.hidden_size],
        )?;
        // The reference indexes one table, `cat(embedding, new_embedding)`, so
        // the port builds that table once instead of branching per lookup.
        // The extra rows are optional: a checkpoint without an extended
        // vocabulary simply has no rows above `vocab_size`.
        let token_embedding = match t.remove(&format!("{text}.wte.new_embedding")) {
            Some(extra) => {
                checked_shape(
                    "wte.new_embedding",
                    &extra,
                    &[config.text.additional_vocab_size, config.text.hidden_size],
                )?;
                concat_rows(&token_embedding, &extra)?
            }
            None => token_embedding,
        };

        let mut text_layers = Vec::with_capacity(config.text.num_layers);
        for layer in 0..config.text.num_layers {
            let p = format!("{text}.blocks.{layer}");
            let att_proj = linear(&mut t, &format!("{p}.self_attn.att_proj"), false)?;
            checked_shape(
                "self_attn.att_proj",
                &att_proj.weight,
                &[config.text.hidden_size, config.text.qkv_width()],
            )?;
            let ff_proj = linear(&mut t, &format!("{p}.mlp.ff_proj"), false)?;
            checked_shape(
                "mlp.ff_proj",
                &ff_proj.weight,
                &[config.text.hidden_size, 2 * config.text.intermediate_size],
            )?;
            text_layers.push(TextLayer {
                attn_norm: norm_scale(&mut t, &format!("{p}.attn_norm"))?,
                att_proj,
                q_norm: norm_scale(&mut t, &format!("{p}.self_attn.q_norm"))?,
                k_norm: norm_scale(&mut t, &format!("{p}.self_attn.k_norm"))?,
                attn_out: linear(&mut t, &format!("{p}.self_attn.attn_out"), false)?,
                ff_norm: norm_scale(&mut t, &format!("{p}.ff_norm"))?,
                ff_proj,
                ff_out: linear(&mut t, &format!("{p}.mlp.ff_out"), false)?,
            });
        }
        let ln_f = norm_scale(&mut t, &format!("{text}.ln_f"))?;

        let action = "model.action_expert";
        let mut blocks = Vec::with_capacity(config.action.num_layers);
        for layer in 0..config.action.num_layers {
            let p = format!("{action}.blocks.{layer}");
            let qkv = linear(&mut t, &format!("{p}.self_attn.qkv"), true)?;
            checked_shape(
                "self_attn.qkv",
                &qkv.weight,
                &[config.action.hidden_size, config.action.qkv_width()],
            )?;
            let modulation = linear(&mut t, &format!("{p}.modulation.linear"), true)?;
            checked_shape(
                "modulation.linear",
                &modulation.weight,
                &[config.action.hidden_size, 9 * config.action.hidden_size],
            )?;
            blocks.push(ActionBlock {
                qkv,
                self_out: linear(&mut t, &format!("{p}.self_attn.out_proj"), true)?,
                cross_q: linear(&mut t, &format!("{p}.cross_attn.q_proj"), true)?,
                cross_out: linear(&mut t, &format!("{p}.cross_attn.out_proj"), true)?,
                gate: linear(&mut t, &format!("{p}.mlp.gate_proj"), true)?,
                up: linear(&mut t, &format!("{p}.mlp.up_proj"), true)?,
                down: linear(&mut t, &format!("{p}.mlp.down_proj"), true)?,
                modulation,
            });
        }
        let context_k = linear(&mut t, &format!("{action}.context_k_proj"), false)?;
        checked_shape(
            "context_k_proj",
            &context_k.weight,
            &[config.action.context_width, config.action.hidden_size],
        )?;
        let final_modulation = linear(&mut t, &format!("{action}.final_layer.modulation.linear"), true)?;
        checked_shape(
            "final_layer.modulation.linear",
            &final_modulation.weight,
            &[config.action.hidden_size, 2 * config.action.hidden_size],
        )?;
        let action_weights = ActionWeights {
            action_embed: linear(&mut t, &format!("{action}.action_embed"), true)?,
            time_first: linear(&mut t, &format!("{action}.time_embed.1"), true)?,
            time_second: linear(&mut t, &format!("{action}.time_embed.3"), true)?,
            context_k,
            context_v: linear(&mut t, &format!("{action}.context_v_proj"), false)?,
            blocks,
            final_linear: linear(&mut t, &format!("{action}.final_layer.linear"), true)?,
            final_modulation,
        };
        checked_shape(
            "action_embed",
            &action_weights.action_embed.weight,
            &[config.action_dim, config.action.hidden_size],
        )?;
        checked_shape(
            "final_layer.linear",
            &action_weights.final_linear.weight,
            &[config.action.hidden_size, config.action_dim],
        )?;
        checked_shape(
            "time_embed.1",
            &action_weights.time_first.weight,
            &[config.action.timestep_embed_dim, config.action.hidden_size],
        )?;

        Ok(Self {
            patch_embedding: patch,
            position_embedding,
            vision_blocks,
            pooling,
            projector,
            token_embedding,
            text_layers,
            ln_f,
            action: action_weights,
        })
    }

    /// Total parameters across every tensor inference reads. Used to size the
    /// device allocation and to report the loaded footprint.
    pub fn parameter_count(&self) -> usize {
        fn add(total: &mut usize, l: &Linear) {
            *total += l.weight.numel() + l.bias.as_ref().map_or(0, |b| b.numel());
        }
        let mut total = self.token_embedding.numel() + self.position_embedding.numel();
        add(&mut total, &self.patch_embedding);
        for b in &self.vision_blocks {
            for l in [&b.q, &b.k, &b.v, &b.output, &b.w1, &b.w2] {
                add(&mut total, l);
            }
            total += b.attention_norm.weight.numel() + b.attention_norm.bias.numel();
            total += b.ffn_norm.weight.numel() + b.ffn_norm.bias.numel();
        }
        for l in [&self.pooling.q, &self.pooling.k, &self.pooling.v, &self.pooling.output] {
            add(&mut total, l);
        }
        for l in [&self.projector.w1, &self.projector.w2, &self.projector.w3] {
            add(&mut total, l);
        }
        total += self.ln_f.weight.numel();
        for l in &self.text_layers {
            total += l.attn_norm.weight.numel() + l.q_norm.weight.numel() + l.k_norm.weight.numel()
                + l.ff_norm.weight.numel();
            for p in [&l.att_proj, &l.attn_out, &l.ff_proj, &l.ff_out] {
                add(&mut total, p);
            }
        }
        add(&mut total, &self.action.action_embed);
        add(&mut total, &self.action.time_first);
        add(&mut total, &self.action.time_second);
        add(&mut total, &self.action.context_k);
        add(&mut total, &self.action.context_v);
        add(&mut total, &self.action.final_linear);
        add(&mut total, &self.action.final_modulation);
        for b in &self.action.blocks {
            for l in [
                &b.qkv,
                &b.self_out,
                &b.cross_q,
                &b.cross_out,
                &b.gate,
                &b.up,
                &b.down,
                &b.modulation,
            ] {
                add(&mut total, l);
            }
        }
        total
    }
}

/// Convert a host tensor to BF16, dropping the source.
fn to_bf16(tensor: &Tensor) -> Result<Tensor> {
    let dims = tensor.shape().dims();
    let values: Vec<half::bf16> = match tensor.dtype() {
        DType::BF16 => return Ok(tensor.clone()),
        DType::F32 => tensor.as_f32()?.iter().map(|v| half::bf16::from_f32(*v)).collect(),
        DType::F16 => tensor
            .as_f16()?
            .iter()
            .map(|v| half::bf16::from_f32(v.to_f32()))
            .collect(),
        other => {
            return Err(Error::Other(format!(
                "molmoact2 checkpoint tensor has unsupported dtype {other:?}"
            )))
        }
    };
    Tensor::from_bf16(dims.to_vec(), &values)
}

/// Append `extra`'s rows below `base`'s.
fn concat_rows(base: &Tensor, extra: &Tensor) -> Result<Tensor> {
    let (a, b) = (base.shape().dims(), extra.shape().dims());
    if a.len() != 2 || b.len() != 2 || a[1] != b[1] {
        return Err(Error::Other(format!(
            "molmoact2 embedding concat expects matching widths, got {a:?} and {b:?}"
        )));
    }
    let mut values = f32_values(base)?;
    values.extend_from_slice(&f32_values(extra)?);
    Tensor::from_f32(vec![a[0] + b[0], a[1]], &values)
}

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

fn take(t: &mut HashMap<String, Tensor>, name: &str) -> Result<Tensor> {
    t.remove(name)
        .ok_or_else(|| Error::Other(format!("missing molmoact2 weight `{name}`")))
}

fn linear(t: &mut HashMap<String, Tensor>, prefix: &str, has_bias: bool) -> Result<Linear> {
    Ok(Linear {
        weight: transpose(&take(t, &format!("{prefix}.weight"))?)?,
        bias: has_bias
            .then(|| take(t, &format!("{prefix}.bias")))
            .transpose()?,
    })
}

fn layer_norm(t: &mut HashMap<String, Tensor>, prefix: &str) -> Result<LayerNorm> {
    Ok(LayerNorm {
        weight: take(t, &format!("{prefix}.weight"))?,
        bias: take(t, &format!("{prefix}.bias"))?,
    })
}

fn norm_scale(t: &mut HashMap<String, Tensor>, prefix: &str) -> Result<NormScale> {
    Ok(NormScale {
        weight: take(t, &format!("{prefix}.weight"))?,
    })
}

fn checked_shape(name: &str, tensor: &Tensor, expected: &[usize]) -> Result<()> {
    if tensor.shape().dims() == expected {
        Ok(())
    } else {
        Err(Error::Other(format!(
            "molmoact2 {name}: expected shape {expected:?}, got {:?}",
            tensor.shape().dims()
        )))
    }
}

/// Physically transpose a 2-D tensor, keeping its float dtype.
fn transpose(tensor: &Tensor) -> Result<Tensor> {
    let dims = tensor.shape().dims();
    if dims.len() != 2 {
        return Err(Error::Other(format!(
            "molmoact2 linear weight must be 2-D, got {dims:?}"
        )));
    }
    let (rows, cols) = (dims[0], dims[1]);
    fn flip<T: Copy + Default>(src: &[T], rows: usize, cols: usize) -> Vec<T> {
        let mut dst = vec![T::default(); src.len()];
        for r in 0..rows {
            for c in 0..cols {
                dst[c * rows + r] = src[r * cols + c];
            }
        }
        dst
    }
    let shape = vec![cols, rows];
    match tensor.dtype() {
        DType::F32 => Tensor::from_f32(shape, &flip(tensor.as_f32()?, rows, cols)),
        DType::F16 => Tensor::from_f16(shape, &flip(tensor.as_f16()?, rows, cols)),
        DType::BF16 => {
            let src = tensor.as_bf16()?;
            Tensor::from_bf16(shape, &flip(src, rows, cols))
        }
        other => Err(Error::Other(format!(
            "molmoact2 linear weight has unsupported dtype {other:?}"
        ))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn transposes_out_in_to_in_out() {
        let t = Tensor::from_f32(vec![2, 3], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
        let flipped = transpose(&t).unwrap();
        assert_eq!(flipped.shape().dims(), vec![3, 2]);
        assert_eq!(
            flipped.as_f32().unwrap(),
            &[1.0, 4.0, 2.0, 5.0, 3.0, 6.0]
        );
    }

    #[test]
    fn rejects_a_missing_weight_with_its_key() {
        let config = Config::MOLMOACT2_LIBERO;
        let err = match Checkpoint::from_map(&config, HashMap::new()) {
            Ok(_) => panic!("an empty checkpoint must be rejected"),
            Err(error) => error,
        };
        assert!(err.to_string().contains("missing molmoact2 weight"));
    }
}

impl Checkpoint {
    /// Deterministic synthetic weights with every key and shape
    /// [`Self::from_map`] expects, for exercising the forward without the
    /// 5.4 B-parameter checkpoint. Values are small and seeded, so a smoke test
    /// can assert finite outputs without a reference.
    pub fn synthetic(config: &Config, seed: u64) -> Result<Self> {
        config.validate()?;
        let mut tensors = HashMap::new();
        let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        let mut emit = |name: String, dims: Vec<usize>| -> Result<()> {
            let count: usize = dims.iter().product();
            let values: Vec<f32> = (0..count)
                .map(|_| {
                    state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                    // Centered in [-0.05, 0.05): small enough that a deep stack
                    // of them stays finite, large enough to catch a zeroed buffer.
                    ((state >> 33) as f32 / (1u64 << 31) as f32 - 0.5) * 0.1
                })
                .collect();
            tensors.insert(name, Tensor::from_f32(dims, &values)?);
            Ok(())
        };

        let v = &config.vit;
        let a = &config.adapter;
        let t = &config.text;
        let act = &config.action;
        let vision = "model.vision_backbone.image_vit";
        emit(
            format!("{vision}.patch_embedding.weight"),
            vec![v.hidden_size, v.patch_width()],
        )?;
        emit(format!("{vision}.patch_embedding.bias"), vec![v.hidden_size])?;
        emit(
            format!("{vision}.positional_embedding"),
            vec![v.patches_per_image(), v.hidden_size],
        )?;
        for i in 0..v.built_layers {
            let p = format!("{vision}.transformer.resblocks.{i}");
            for name in ["wq", "wk", "wv", "wo"] {
                emit(
                    format!("{p}.attention.{name}.weight"),
                    vec![v.hidden_size, v.hidden_size],
                )?;
                emit(format!("{p}.attention.{name}.bias"), vec![v.hidden_size])?;
            }
            for name in ["attention_norm", "ffn_norm"] {
                emit(format!("{p}.{name}.weight"), vec![v.hidden_size])?;
                emit(format!("{p}.{name}.bias"), vec![v.hidden_size])?;
            }
            emit(
                format!("{p}.feed_forward.w1.weight"),
                vec![v.intermediate_size, v.hidden_size],
            )?;
            emit(
                format!("{p}.feed_forward.w1.bias"),
                vec![v.intermediate_size],
            )?;
            emit(
                format!("{p}.feed_forward.w2.weight"),
                vec![v.hidden_size, v.intermediate_size],
            )?;
            emit(
                format!("{p}.feed_forward.w2.bias"),
                vec![v.hidden_size],
            )?;
        }

        let backbone = "model.vision_backbone";
        let stacked = a.stacked_width();
        for name in ["wq", "wk", "wv"] {
            emit(
                format!("{backbone}.image_pooling_2d.{name}.weight"),
                vec![a.hidden_size, stacked],
            )?;
            emit(
                format!("{backbone}.image_pooling_2d.{name}.bias"),
                vec![a.hidden_size],
            )?;
        }
        emit(
            format!("{backbone}.image_pooling_2d.wo.weight"),
            vec![a.hidden_size, a.hidden_size],
        )?;
        emit(
            format!("{backbone}.image_pooling_2d.wo.bias"),
            vec![a.hidden_size],
        )?;
        for name in ["w1", "w3"] {
            emit(
                format!("{backbone}.image_projector.{name}.weight"),
                vec![a.intermediate_size, a.hidden_size],
            )?;
        }
        emit(
            format!("{backbone}.image_projector.w2.weight"),
            vec![a.text_hidden_size, a.intermediate_size],
        )?;

        let text = "model.transformer";
        emit(
            format!("{text}.wte.embedding"),
            vec![t.vocab_size, t.hidden_size],
        )?;
        emit(
            format!("{text}.wte.new_embedding"),
            vec![t.additional_vocab_size, t.hidden_size],
        )?;
        emit(format!("{text}.ln_f.weight"), vec![t.hidden_size])?;
        for i in 0..t.num_layers {
            let p = format!("{text}.blocks.{i}");
            emit(format!("{p}.attn_norm.weight"), vec![t.hidden_size])?;
            emit(format!("{p}.ff_norm.weight"), vec![t.hidden_size])?;
            emit(
                format!("{p}.self_attn.att_proj.weight"),
                vec![t.qkv_width(), t.hidden_size],
            )?;
            emit(
                format!("{p}.self_attn.attn_out.weight"),
                vec![t.hidden_size, t.q_width()],
            )?;
            emit(format!("{p}.self_attn.q_norm.weight"), vec![t.head_dim])?;
            emit(format!("{p}.self_attn.k_norm.weight"), vec![t.head_dim])?;
            emit(
                format!("{p}.mlp.ff_proj.weight"),
                vec![2 * t.intermediate_size, t.hidden_size],
            )?;
            emit(
                format!("{p}.mlp.ff_out.weight"),
                vec![t.hidden_size, t.intermediate_size],
            )?;
        }

        let action = "model.action_expert";
        emit(
            format!("{action}.action_embed.weight"),
            vec![act.hidden_size, config.action_dim],
        )?;
        emit(format!("{action}.action_embed.bias"), vec![act.hidden_size])?;
        emit(
            format!("{action}.time_embed.1.weight"),
            vec![act.hidden_size, act.timestep_embed_dim],
        )?;
        emit(format!("{action}.time_embed.1.bias"), vec![act.hidden_size])?;
        emit(
            format!("{action}.time_embed.3.weight"),
            vec![act.hidden_size, act.hidden_size],
        )?;
        emit(format!("{action}.time_embed.3.bias"), vec![act.hidden_size])?;
        emit(
            format!("{action}.context_k_proj.weight"),
            vec![act.hidden_size, act.context_width],
        )?;
        emit(
            format!("{action}.context_v_proj.weight"),
            vec![act.hidden_size, act.context_width],
        )?;
        emit(
            format!("{action}.final_layer.linear.weight"),
            vec![config.action_dim, act.hidden_size],
        )?;
        emit(
            format!("{action}.final_layer.linear.bias"),
            vec![config.action_dim],
        )?;
        emit(
            format!("{action}.final_layer.modulation.linear.weight"),
            vec![2 * act.hidden_size, act.hidden_size],
        )?;
        emit(
            format!("{action}.final_layer.modulation.linear.bias"),
            vec![2 * act.hidden_size],
        )?;
        for i in 0..act.num_layers {
            let p = format!("{action}.blocks.{i}");
            emit(
                format!("{p}.self_attn.qkv.weight"),
                vec![3 * act.hidden_size, act.hidden_size],
            )?;
            emit(format!("{p}.self_attn.qkv.bias"), vec![3 * act.hidden_size])?;
            for name in ["self_attn.out_proj", "cross_attn.q_proj", "cross_attn.out_proj"] {
                emit(
                    format!("{p}.{name}.weight"),
                    vec![act.hidden_size, act.hidden_size],
                )?;
                emit(format!("{p}.{name}.bias"), vec![act.hidden_size])?;
            }
            for name in ["gate_proj", "up_proj"] {
                emit(
                    format!("{p}.mlp.{name}.weight"),
                    vec![act.intermediate_size, act.hidden_size],
                )?;
                emit(format!("{p}.mlp.{name}.bias"), vec![act.intermediate_size])?;
            }
            emit(
                format!("{p}.mlp.down_proj.weight"),
                vec![act.hidden_size, act.intermediate_size],
            )?;
            emit(format!("{p}.mlp.down_proj.bias"), vec![act.hidden_size])?;
            emit(
                format!("{p}.modulation.linear.weight"),
                vec![9 * act.hidden_size, act.hidden_size],
            )?;
            emit(
                format!("{p}.modulation.linear.bias"),
                vec![9 * act.hidden_size],
            )?;
        }
        Self::from_map(config, tensors)
    }
}
