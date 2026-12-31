use std::collections::HashMap;
use std::path::Path;

use apxinf_core::{DType, Error, Result, Shape, Tensor};
use apxinf_loader::safetensors;
use half::bf16;
use serde::Deserialize;

use super::super::{CheckpointGeometry, LayerKind};

/// Validated host weights in checkpoint projection order [out, in].
/// Load-time casts and RMSNorm affine transforms follow the BF16 reference.
pub struct CheckpointWeights {
    geometry: CheckpointGeometry,
    weights: HashMap<String, Tensor>,
}

impl CheckpointWeights {
    pub fn load(root: &Path, action_dim: usize) -> Result<Self> {
        if action_dim == 0 {
            return Err(Error::Contract("Nano action width must be positive"));
        }
        verify_identity(root)?;
        let geometry = CheckpointGeometry::load(root)?;
        let (raw, _) = safetensors::load_native_path(root).map_err(Error::Other)?;
        let mut loader = Loader {
            raw,
            weights: HashMap::new(),
        };
        loader.vision(&geometry)?;
        loader.streams(&geometry, action_dim)?;
        Ok(Self {
            geometry,
            weights: loader.weights,
        })
    }

    pub fn geometry(&self) -> &CheckpointGeometry {
        &self.geometry
    }

    #[cfg(feature = "ascend-910b-bf16-cann")]
    pub(in super::super) fn tensors(&self) -> impl Iterator<Item = (&str, &Tensor)> {
        self.weights
            .iter()
            .map(|(name, tensor)| (name.as_str(), tensor))
    }

    #[cfg(feature = "ascend-910b-bf16-cann")]
    pub(in super::super) fn into_preparation_assets(
        mut self,
    ) -> Result<(CheckpointGeometry, Tensor, usize)> {
        let visual = self
            .weights
            .remove("model.visual.pos_embed.weight")
            .ok_or(Error::Contract("missing Nano position table"))?;
        let vocabulary = self
            .get("model.language_model.embed_tokens.weight")
            .ok_or(Error::Contract("missing Nano token embedding"))?
            .shape()
            .dims()[0];
        Ok((self.geometry, visual, vocabulary))
    }

    pub fn get(&self, name: &str) -> Option<&Tensor> {
        self.weights.get(name)
    }
}

fn verify_identity(root: &Path) -> Result<()> {
    #[derive(Deserialize)]
    struct Identity {
        model_id: String,
    }
    let manifest = root.join("xinfer.json");
    let bytes = match std::fs::read(&manifest) {
        Ok(bytes) => bytes,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(()),
        Err(err) => return Err(err.into()),
    };
    let identity: Identity = serde_json::from_slice(&bytes)
        .map_err(|err| Error::Other(format!("invalid Nano {}: {err}", manifest.display())))?;
    if identity.model_id != "wall-oss-1.0-nano" {
        return Err(Error::Other(format!(
            "unexpected Nano checkpoint ID {}",
            identity.model_id
        )));
    }
    Ok(())
}

struct Loader {
    raw: HashMap<String, Tensor>,
    weights: HashMap<String, Tensor>,
}

#[derive(Clone, Copy)]
enum Conversion {
    Bf16,
    Float,
    ZeroCenteredFloat,
    ZeroCenteredBf16,
}

const VISUAL: &str = "model.visual";
const LANGUAGE: &str = "model.language_model";
const ACTION: &str = "model.action_processor";

impl Loader {
    fn weight(&mut self, name: String, shape: &[usize], conversion: Conversion) -> Result<()> {
        let source = self
            .raw
            .remove(&name)
            .ok_or_else(|| Error::Other(format!("missing Nano tensor {name}")))?;
        if source.shape().dims() != shape {
            return Err(Error::Other(format!(
                "Nano tensor {name} has shape {:?}, expected {shape:?}",
                source.shape().dims(),
            )));
        }
        if !matches!(source.dtype(), DType::F32 | DType::BF16) {
            return Err(Error::Other(format!(
                "Nano tensor {name} requires BF16 or FP32"
            )));
        }
        let canonical = match conversion {
            Conversion::Bf16 if source.dtype() == DType::BF16 => source,
            Conversion::Float if source.dtype() == DType::F32 => source,
            Conversion::Bf16 => {
                let values: Vec<_> = source
                    .to_f32_vec()?
                    .into_iter()
                    .map(bf16::from_f32)
                    .collect();
                Tensor::from_bf16(shape, &values)?
            }
            conversion => {
                let mut values = source.to_f32_vec()?;
                match conversion {
                    Conversion::ZeroCenteredFloat => {
                        values.iter_mut().for_each(|value| *value += 1.0)
                    }
                    Conversion::ZeroCenteredBf16 => values.iter_mut().for_each(|value| {
                        *value = bf16::from_f32(*value).to_f32() + 1.0;
                    }),
                    _ => {}
                }
                Tensor::from_f32(shape, &values)?
            }
        };
        self.weights.insert(name, canonical);
        Ok(())
    }

    fn affine(
        &mut self,
        name: &str,
        rows: usize,
        cols: usize,
        bias: bool,
        conversion: Conversion,
    ) -> Result<()> {
        self.weight(format!("{name}.weight"), &[rows, cols], conversion)?;
        if bias {
            self.weight(format!("{name}.bias"), &[rows], conversion)?;
        }
        Ok(())
    }

    fn vision(&mut self, cfg: &CheckpointGeometry) -> Result<()> {
        let v = cfg.vision();
        let h = v.hidden_size;
        let merged = count(&[h, v.spatial_merge_size, v.spatial_merge_size])?;
        let patch = [
            v.in_channels,
            v.temporal_patch_size,
            v.patch_size,
            v.patch_size,
        ];
        let patch_size = count(&patch)?;
        let key = format!("{VISUAL}.patch_embed.proj.weight");
        self.weight(
            key.clone(),
            &[h, patch[0], patch[1], patch[2], patch[3]],
            Conversion::Bf16,
        )?;
        let weight = self
            .weights
            .get_mut(&key)
            .expect("patch weight was just loaded");
        *weight = weight.reshape(Shape::from((h, patch_size)))?;
        self.weight(
            format!("{VISUAL}.patch_embed.proj.bias"),
            &[h],
            Conversion::Bf16,
        )?;
        self.weight(
            format!("{VISUAL}.pos_embed.weight"),
            &[v.num_position_embeddings, h],
            Conversion::Float,
        )?;
        for index in 0..v.depth {
            let prefix = format!("{VISUAL}.blocks.{index}");
            for norm in ["norm1", "norm2"] {
                for part in ["weight", "bias"] {
                    self.weight(format!("{prefix}.{norm}.{part}"), &[h], Conversion::Bf16)?;
                }
            }
            for (name, rows, cols) in [
                ("attn.qkv", count(&[3, h])?, h),
                ("attn.proj", h, h),
                ("mlp.linear_fc1", v.intermediate_size, h),
                ("mlp.linear_fc2", h, v.intermediate_size),
            ] {
                self.affine(
                    &format!("{prefix}.{name}"),
                    rows,
                    cols,
                    true,
                    Conversion::Bf16,
                )?;
            }
        }
        for part in ["weight", "bias"] {
            self.weight(
                format!("{VISUAL}.merger.norm.{part}"),
                &[h],
                Conversion::Bf16,
            )?;
        }
        self.affine(
            &format!("{VISUAL}.merger.linear_fc1"),
            merged,
            merged,
            true,
            Conversion::Bf16,
        )?;
        self.affine(
            &format!("{VISUAL}.merger.linear_fc2"),
            v.out_hidden_size,
            merged,
            true,
            Conversion::Bf16,
        )
    }

    fn streams(&mut self, cfg: &CheckpointGeometry, action_dim: usize) -> Result<()> {
        let t = cfg.text();
        let a = cfg.action();
        let hidden = t.hidden_size;
        let action = a.action_hidden_size;
        let embedding = format!("{LANGUAGE}.embed_tokens.weight");
        let Some(&[rows, _]) = self.raw.get(&embedding).map(|value| value.shape().dims()) else {
            return Err(Error::Contract("Nano token embedding must be a matrix"));
        };
        let tokens = cfg.vision_tokens();
        if [
            tokens.image_token_id,
            tokens.vision_start_token_id,
            tokens.vision_end_token_id,
        ]
        .iter()
        .any(|&id| id as usize >= rows)
        {
            return Err(Error::Contract(
                "Nano vision token ID is outside the embedding table",
            ));
        }
        self.weight(embedding, &[rows, hidden], Conversion::Bf16)?;

        let q_width = count(&[t.num_attention_heads, t.head_dim])?;
        let kv_width = count(&[t.num_key_value_heads, t.head_dim])?;
        let delta_k = count(&[t.linear_num_key_heads, t.linear_key_head_dim])?;
        let delta_v = count(&[t.linear_num_value_heads, t.linear_value_head_dim])?;
        let delta_qkv = count(&[2, delta_k])?
            .checked_add(delta_v)
            .ok_or(Error::Contract("Nano DeltaNet projection width overflow"))?;
        for (index, kind) in t.layer_types.iter().enumerate() {
            let prefix = format!("{LANGUAGE}.layers.{index}");
            for norm in ["input_layernorm", "post_attention_layernorm"] {
                self.weight(
                    format!("{prefix}.{norm}.weight"),
                    &[hidden],
                    Conversion::ZeroCenteredFloat,
                )?;
                self.affine(
                    &format!("{prefix}.{norm}_action.dense"),
                    count(&[3, action])?,
                    a.adarms_cond_dim,
                    true,
                    Conversion::Bf16,
                )?;
            }
            for (mlp, width, intermediate) in [
                ("mlp", hidden, t.intermediate_size),
                ("mlp_action_expert", action, a.action_mlp_intermediate_size),
            ] {
                self.affine(
                    &format!("{prefix}.{mlp}.gate_up_proj"),
                    count(&[2, intermediate])?,
                    width,
                    false,
                    Conversion::Bf16,
                )?;
                self.affine(
                    &format!("{prefix}.{mlp}.down_proj"),
                    width,
                    intermediate,
                    false,
                    Conversion::Bf16,
                )?;
            }
            match kind {
                LayerKind::FullAttention => {
                    let name = format!("{prefix}.self_attn");
                    for (suffix, width) in [("", hidden), ("_action", action)] {
                        for (projection, rows, cols) in [
                            ("q_proj", count(&[2, q_width])?, width),
                            ("k_proj", kv_width, width),
                            ("v_proj", kv_width, width),
                            ("o_proj", width, q_width),
                        ] {
                            self.affine(
                                &format!("{name}.{projection}{suffix}"),
                                rows,
                                cols,
                                false,
                                Conversion::Bf16,
                            )?;
                        }
                        for norm in ["q_norm", "k_norm"] {
                            self.weight(
                                format!("{name}.{norm}{suffix}.weight"),
                                &[t.head_dim],
                                Conversion::ZeroCenteredBf16,
                            )?;
                        }
                    }
                }
                LayerKind::LinearAttention => {
                    let name = format!("{prefix}.linear_attn");
                    for (projection, rows, cols) in [
                        ("in_proj_qkv", delta_qkv, hidden),
                        ("in_proj_z", delta_v, hidden),
                        ("in_proj_b", t.linear_num_value_heads, hidden),
                        ("in_proj_a", t.linear_num_value_heads, hidden),
                        ("out_proj", hidden, delta_v),
                    ] {
                        self.affine(
                            &format!("{name}.{projection}"),
                            rows,
                            cols,
                            false,
                            Conversion::Bf16,
                        )?;
                    }
                    self.weight(
                        format!("{name}.conv1d.weight"),
                        &[delta_qkv, 1, t.linear_conv_kernel_dim],
                        Conversion::Bf16,
                    )?;
                    self.weight(
                        format!("{name}.norm.weight"),
                        &[t.linear_value_head_dim],
                        Conversion::Bf16,
                    )?;
                    for key in ["A_log", "dt_bias"] {
                        self.weight(
                            format!("{name}.{key}"),
                            &[t.linear_num_value_heads],
                            Conversion::Bf16,
                        )?;
                    }
                }
            }
        }
        self.affine(
            &format!("{LANGUAGE}.norm_action.dense"),
            count(&[3, action])?,
            a.adarms_cond_dim,
            true,
            Conversion::Bf16,
        )?;
        self.affine(
            &format!("{ACTION}.w1"),
            action,
            count(&[2, action_dim])?,
            false,
            Conversion::Float,
        )?;
        for name in ["time_mlp_in", "time_mlp_out"] {
            self.affine(
                &format!("{ACTION}.{name}"),
                action,
                action,
                true,
                Conversion::Float,
            )?;
        }
        self.affine(
            &format!("{ACTION}.action_proj_back"),
            action_dim,
            action,
            false,
            Conversion::Bf16,
        )
    }
}

fn count(dimensions: &[usize]) -> Result<usize> {
    dimensions.iter().try_fold(1usize, |count, &dim| {
        count
            .checked_mul(dim)
            .ok_or(Error::Contract("Nano weight extent overflow"))
    })
}
