use apxinf_core::{Error, Result, Tensor};

use super::super::backend::{upload, Context};
use super::CheckpointWeights;
#[cfg(feature = "ascend-910b-bf16-int8")]
use super::int8;

pub(in super::super) struct PatchWeights {
    pub weight: Tensor,
    pub bias: Tensor,
    pub features: usize,
    pub width: usize,
}

impl PatchWeights {
    pub fn upload(ctx: &Context, checkpoint: &CheckpointWeights) -> Result<Self> {
        let weight = checkpoint
            .get("model.visual.patch_embed.proj.weight")
            .ok_or(Error::Contract("Nano patch weight is required"))?;
        let bias = checkpoint
            .get("model.visual.patch_embed.proj.bias")
            .ok_or(Error::Contract("Nano patch bias is required"))?;
        let &[width, features] = weight.shape().dims() else {
            return Err(Error::Contract("Nano patch projection must be a matrix"));
        };
        let source = weight.as_bf16()?;
        let mut transposed = Vec::with_capacity(source.len());
        for column in 0..features {
            transposed.extend(source.chunks_exact(features).map(|row| row[column]));
        }
        Ok(Self {
            weight: upload(ctx, &Tensor::from_bf16((features, width), &transposed)?)?,
            bias: upload(ctx, bias)?,
            features,
            width,
        })
    }
}

#[cfg(feature = "ascend-910b-bf16-cann")]
use crate::ascend_walloss::backend::ops::gemm::Bf16NzWeight;
#[cfg(feature = "ascend-910b-bf16-native")]
use crate::ascend_walloss::backend::ops::gemm::{BiasGeluBf16Weight, InterleavedGateUpBf16Weight};
#[cfg(feature = "ascend-910b-bf16-cann")]
use std::collections::HashMap;

#[cfg(feature = "ascend-910b-bf16-cann")]
pub(in super::super) struct DeviceWeights {
    tensors: HashMap<String, Tensor>,
    nz_weights: HashMap<String, Bf16NzWeight>,
    /// Packed W8A8 full-attention QKV weights: `[in, 5120]` codes and `[5120]`
    /// per-output-channel scales, keyed by `...self_attn.qkv_proj.weight`.
    #[cfg(feature = "ascend-910b-bf16-int8")]
    int8_qkv_weights: HashMap<String, (Tensor, Tensor)>,
    #[cfg(feature = "ascend-910b-bf16-native")]
    interleaved_gate_up_weights: HashMap<String, InterleavedGateUpBf16Weight>,
    #[cfg(feature = "ascend-910b-bf16-native")]
    vision_mlp_weights: HashMap<String, BiasGeluBf16Weight>,
}

#[cfg(feature = "ascend-910b-bf16-cann")]
impl DeviceWeights {
    pub fn load(
        ctx: &Context,
        checkpoint: &CheckpointWeights,
        _action_rows: usize,
    ) -> Result<Self> {
        let mut tensors = HashMap::new();
        let mut nz_weights = HashMap::new();
        let use_nz = Bf16NzWeight::supported(ctx);
        #[cfg(feature = "ascend-910b-bf16-int8")]
        let mut int8_qkv_weights = HashMap::new();
        #[cfg(feature = "ascend-910b-bf16-native")]
        let mut interleaved_gate_up_weights = HashMap::new();
        #[cfg(feature = "ascend-910b-bf16-native")]
        let mut vision_mlp_weights = HashMap::new();
        let last_prefill_layer = checkpoint.geometry().prompt_kv_layers().last();
        #[cfg(feature = "ascend-910b-bf16-int8")]
        let last_full_attention = last_prefill_layer.ok_or(Error::Contract("missing Nano full-attention layer"))?;
        let mut source: HashMap<_, _> = checkpoint.tensors().collect();
        #[cfg(feature = "ascend-910b-bf16-int8")]
        pack_attention_projections_int8(
            ctx,
            checkpoint,
            &mut source,
            &mut nz_weights,
            &mut int8_qkv_weights,
            use_nz,
        )?;
        #[cfg(not(feature = "ascend-910b-bf16-int8"))]
        if use_nz {
            pack_attention_projections(ctx, checkpoint, &mut source, &mut nz_weights)?;
        }
        for (key, value) in source {
            if key == "model.visual.pos_embed.weight" {
                continue;
            }
            #[cfg(feature = "ascend-910b-bf16-native")]
            if let Some(name) = key.strip_suffix(".linear_attn.in_proj_a.weight") {
                pack_delta_gate_projection(
                    ctx,
                    checkpoint,
                    &mut tensors,
                    &mut nz_weights,
                    use_nz,
                    name,
                    value,
                )?;
            }
            #[cfg(feature = "ascend-910b-bf16-native")]
            if is_action_gate_up(key) {
                if let Some(packed) =
                    InterleavedGateUpBf16Weight::try_pack(ctx, _action_rows, value)?
                {
                    // This runner validates every request against the load-time action horizon.
                    interleaved_gate_up_weights.insert(key.to_owned(), packed);
                    continue;
                }
            }
            let data = if value.ndim() == 2 && !key.ends_with("embed_tokens.weight") {
                let transpose = value.transpose_last_two()?;
                if value.dtype() == apxinf_core::DType::BF16 {
                    let values = transpose
                        .to_f32_vec()?
                        .into_iter()
                        .map(half::bf16::from_f32)
                        .collect::<Vec<_>>();
                    Tensor::from_bf16(transpose.shape().clone(), &values)?
                } else {
                    transpose
                }
            } else {
                value.clone()
            };
            #[cfg(feature = "ascend-910b-bf16-int8")]
            if data.ndim() == 2
                && data.dtype() == apxinf_core::DType::BF16
                && int8::is_prefix_projection(key, last_full_attention)
            {
                let (codes, scales) = int8::quantize_weight(&data)?;
                // Store FRACTAL_NZ codes for the aligned projection shapes so
                // both the native and aclnn W8A8 paths read the same weight.
                let codes = match int8::pack_nz(&codes) {
                    Ok(packed) => packed,
                    Err(_) => codes,
                };
                tensors.insert(key.to_owned(), upload(ctx, &codes)?);
                tensors.insert(format!("{key}_scale"), upload(ctx, &scales)?);
                continue;
            }
            let device = upload(ctx, &data)?;
            #[cfg(feature = "ascend-910b-bf16-native")]
            if key.starts_with("model.visual.blocks.") {
                if let Some(name) = key.strip_suffix(".weight").filter(|name| {
                    name.ends_with(".mlp.linear_fc1") || name.ends_with(".mlp.linear_fc2")
                }) {
                    let bias = checkpoint
                        .get(&format!("{name}.bias"))
                        .ok_or(Error::Contract("Nano Vision MLP bias is required"))?;
                    if let Some(packed) = BiasGeluBf16Weight::try_pack(ctx, &device, bias)? {
                        vision_mlp_weights.insert(name.to_owned(), packed);
                    }
                }
            }
            if use_nz
                && (is_prefill_nz_weight(key, last_prefill_layer)
                    || is_action_nz_weight(key, data.shape().dims())
                    || is_vision_nz_weight(key, data.shape().dims()))
                && data.dtype() == apxinf_core::DType::BF16
                && matches!(data.shape().dims(), [k, n]
                    if *k > 0 && *n > 0 && k % 16 == 0 && n % 16 == 0)
            {
                nz_weights.insert(key.to_owned(), Bf16NzWeight::pack(ctx, &device)?);
            } else {
                tensors.insert(key.to_owned(), device);
            }
        }
        let width = checkpoint.geometry().text().linear_key_head_dim;
        let ones = vec![half::bf16::ONE; width];
        tensors.insert(
            "ones.delta_norm".into(),
            upload(ctx, &Tensor::from_bf16(vec![width], &ones)?)?,
        );
        let width = checkpoint.geometry().action().action_hidden_size;
        tensors.insert(
            "ones.adarms".into(),
            upload(ctx, &Tensor::from_f32(vec![width], &vec![1.0; width])?)?,
        );
        Ok(Self {
            tensors,
            nz_weights,
            #[cfg(feature = "ascend-910b-bf16-int8")]
            int8_qkv_weights,
            #[cfg(feature = "ascend-910b-bf16-native")]
            interleaved_gate_up_weights,
            #[cfg(feature = "ascend-910b-bf16-native")]
            vision_mlp_weights,
        })
    }

    pub fn get(&self, name: &str) -> Result<&Tensor> {
        self.optional(name)
            .ok_or_else(|| Error::Other(format!("missing device Nano weight {name}")))
    }

    pub fn optional(&self, name: &str) -> Option<&Tensor> {
        self.tensors.get(name)
    }

    pub fn nz_weight(&self, name: &str) -> Option<&Bf16NzWeight> {
        self.nz_weights.get(name)
    }

    #[cfg(feature = "ascend-910b-bf16-int8")]
    pub fn int8_qkv_weight(&self, name: &str) -> Option<(&Tensor, &Tensor)> {
        self.int8_qkv_weights
            .get(name)
            .map(|(codes, scales)| (codes, scales))
    }

    #[cfg(feature = "ascend-910b-bf16-native")]
    pub fn interleaved_gate_up_weight(&self, name: &str) -> Option<&InterleavedGateUpBf16Weight> {
        self.interleaved_gate_up_weights.get(name)
    }

    #[cfg(feature = "ascend-910b-bf16-native")]
    pub fn vision_mlp_weight(&self, name: &str) -> Option<&BiasGeluBf16Weight> {
        self.vision_mlp_weights.get(name)
    }
}

#[cfg(feature = "ascend-910b-bf16-native")]
fn pack_delta_gate_projection(
    ctx: &Context,
    checkpoint: &CheckpointWeights,
    tensors: &mut HashMap<String, Tensor>,
    nz_weights: &mut HashMap<String, Bf16NzWeight>,
    use_nz: bool,
    layer: &str,
    a: &Tensor,
) -> Result<()> {
    use apxinf_core::DType;

    let prefix = format!("{layer}.linear_attn");
    let Some(b) = checkpoint.get(&format!("{prefix}.in_proj_b.weight")) else {
        return Ok(());
    };
    let [16, hidden] = *a.shape().dims() else {
        return Ok(());
    };
    if a.dtype() != DType::BF16
        || b.dtype() != DType::BF16
        || b.shape().dims() != [16, hidden]
        || checkpoint
            .get(&format!("{prefix}.in_proj_a.bias"))
            .is_some()
        || checkpoint
            .get(&format!("{prefix}.in_proj_b.bias"))
            .is_some()
    {
        return Ok(());
    }
    // Transpose the two [head, hidden] weights into one [hidden, A heads + B heads] weight.
    let a = a.as_bf16()?;
    let b = b.as_bf16()?;
    let mut packed = Vec::with_capacity(a.len() + b.len());
    for column in 0..hidden {
        packed.extend(
            a.chunks_exact(hidden)
                .chain(b.chunks_exact(hidden))
                .map(|head| head[column]),
        );
    }
    let key = format!("{prefix}.in_proj_ab.weight");
    let packed = upload(ctx, &Tensor::from_bf16((hidden, 32), &packed)?)?;
    if use_nz && hidden % 16 == 0 {
        nz_weights.insert(key.clone(), Bf16NzWeight::pack(ctx, &packed)?);
    }
    tensors.insert(key, packed);
    Ok(())
}

#[cfg(feature = "ascend-910b-bf16-native")]
fn is_action_gate_up(name: &str) -> bool {
    name.strip_prefix("model.language_model.layers.")
        .and_then(|layer| layer.split_once('.'))
        .is_some_and(|(_, projection)| projection == "mlp_action_expert.gate_up_proj.weight")
}

#[cfg(all(feature = "ascend-910b-bf16-cann", not(feature = "ascend-910b-bf16-int8")))]
fn pack_attention_projections(
    ctx: &Context,
    checkpoint: &CheckpointWeights,
    source: &mut HashMap<&str, &Tensor>,
    weights: &mut HashMap<String, Bf16NzWeight>,
) -> Result<()> {
    let geometry = checkpoint.geometry();
    let text = geometry.text();
    if (
        text.num_attention_heads,
        text.num_key_value_heads,
        text.head_dim,
    ) != (8, 2, 256)
    {
        return Ok(());
    }
    let q_width = text.num_attention_heads * text.head_dim;
    let kv_width = text.num_key_value_heads * text.head_dim;
    let columns = 2 * (q_width + kv_width);
    let last = geometry.prompt_kv_layers().last();
    for layer in geometry.prompt_kv_layers() {
        let name = format!("model.language_model.layers.{layer}.self_attn");
        for (suffix, hidden, expected) in [
            ("", text.hidden_size, 2048),
            ("_action", geometry.action().action_hidden_size, 1024),
        ] {
            // The last Prefill layer computes only K and V.
            if hidden != expected || (suffix.is_empty() && Some(layer) == last) {
                continue;
            }
            let [q, k, v] = ["q", "k", "v"].map(|proj| {
                let key = format!("{name}.{proj}_proj{suffix}.weight");
                source
                    .remove(key.as_str())
                    .ok_or(Error::Contract("missing Nano attention projection"))
            });
            let (q, k, v) = (q?.as_bf16()?, k?.as_bf16()?, v?.as_bf16()?);

            // The checkpoint interleaves query and gate rows by head. Move
            // each to its own column group while transposing [out, in].
            let head_stride = 2 * text.head_dim * hidden;
            let mut packed = Vec::with_capacity(hidden * columns);
            for col in 0..hidden {
                for offset in [0, text.head_dim] {
                    for head in q.chunks_exact(head_stride) {
                        let start = offset * hidden;
                        let end = start + text.head_dim * hidden;
                        packed.extend(head[start..end].chunks_exact(hidden).map(|row| row[col]));
                    }
                }
                packed.extend(
                    k.chunks_exact(hidden)
                        .chain(v.chunks_exact(hidden))
                        .map(|row| row[col]),
                );
            }
            let packed = upload(ctx, &Tensor::from_bf16((hidden, columns), &packed)?)?;
            weights.insert(
                format!("{name}.qkv_proj{suffix}.weight"),
                Bf16NzWeight::pack(ctx, &packed)?,
            );
        }
    }
    Ok(())
}

#[cfg(feature = "ascend-910b-bf16-cann")]
fn is_vision_nz_weight(name: &str, dims: &[usize]) -> bool {
    let Some((layer, projection)) = name
        .strip_prefix("model.visual.blocks.")
        .and_then(|name| name.split_once('.'))
    else {
        return false;
    };
    layer.parse::<usize>().is_ok()
        && matches!(
            (projection, dims),
            ("attn.qkv.weight", [1024, 3072]) | ("attn.proj.weight", [1024, 1024])
        )
}

#[cfg(feature = "ascend-910b-bf16-cann")]
fn is_action_nz_weight(name: &str, dims: &[usize]) -> bool {
    let Some((_, projection)) = name
        .strip_prefix("model.language_model.layers.")
        .and_then(|name| name.split_once('.'))
    else {
        return false;
    };
    matches!(
        (projection, dims),
        ("mlp_action_expert.gate_up_proj.weight", [1024, 4096])
            | ("mlp_action_expert.down_proj.weight", [2048, 1024])
            | ("self_attn.o_proj_action.weight", [2048, 1024])
    )
}

#[cfg(feature = "ascend-910b-bf16-cann")]
fn is_prefill_nz_weight(name: &str, last_layer: Option<usize>) -> bool {
    let Some((layer, projection)) = name
        .strip_prefix("model.language_model.layers.")
        .and_then(|name| name.split_once('.'))
    else {
        return false;
    };
    matches!((layer.parse::<usize>(), last_layer), (Ok(layer), Some(last)) if layer < last)
        && matches!(
            projection,
            "mlp.gate_up_proj.weight"
                | "mlp.down_proj.weight"
                | "linear_attn.in_proj_qkv.weight"
                | "linear_attn.in_proj_z.weight"
                | "linear_attn.out_proj.weight"
                | "self_attn.o_proj.weight"
        )
}

/// INT8 build: pack the full-attention prefill QKV projections into one W8A8
/// weight with the same `[query, gate, key, value]` column order as the BF16
/// packed QKV weight (per-column RTN is permutation-equivariant, so the codes
/// and scales match quantizing q/k/v individually). The action QKV weights stay
/// BF16 and keep their packed NZ representation.
#[cfg(feature = "ascend-910b-bf16-int8")]
fn pack_attention_projections_int8(
    ctx: &Context,
    checkpoint: &CheckpointWeights,
    source: &mut HashMap<&str, &Tensor>,
    weights: &mut HashMap<String, Bf16NzWeight>,
    int8_weights: &mut HashMap<String, (Tensor, Tensor)>,
    use_nz: bool,
) -> Result<()> {
    let geometry = checkpoint.geometry();
    let text = geometry.text();
    if (
        text.num_attention_heads,
        text.num_key_value_heads,
        text.head_dim,
    ) != (8, 2, 256)
    {
        return Ok(());
    }
    let q_width = text.num_attention_heads * text.head_dim;
    let kv_width = text.num_key_value_heads * text.head_dim;
    let columns = 2 * (q_width + kv_width);
    let last = geometry.prompt_kv_layers().last();
    for layer in geometry.prompt_kv_layers() {
        let name = format!("model.language_model.layers.{layer}.self_attn");
        for (suffix, hidden, expected) in [
            ("", text.hidden_size, 2048usize),
            ("_action", geometry.action().action_hidden_size, 1024usize),
        ] {
            // The last Prefill layer computes only K and V.
            if hidden != expected || (suffix.is_empty() && Some(layer) == last) {
                continue;
            }
            let keys = ["q", "k", "v"].map(|proj| format!("{name}.{proj}_proj{suffix}.weight"));
            let take = |source: &mut HashMap<&str, &Tensor>, key: &str| -> Result<Tensor> {
                source
                    .remove(key)
                    .cloned()
                    .ok_or(Error::Contract("missing Nano attention projection"))
            };
            let (q, k, v) = if suffix.is_empty() {
                let get = |key: &str| -> Result<Tensor> {
                    checkpoint
                        .get(key)
                        .cloned()
                        .ok_or(Error::Contract("missing Nano attention projection"))
                };
                (get(&keys[0])?, get(&keys[1])?, get(&keys[2])?)
            } else if use_nz {
                (
                    take(source, &keys[0])?,
                    take(source, &keys[1])?,
                    take(source, &keys[2])?,
                )
            } else {
                continue;
            };
            let (q, k, v) = (q.as_bf16()?, k.as_bf16()?, v.as_bf16()?);
            // The checkpoint interleaves query and gate rows by head. Move
            // each to its own column group while transposing [out, in].
            let head_stride = 2 * text.head_dim * hidden;
            let mut packed = Vec::with_capacity(hidden * columns);
            for col in 0..hidden {
                for offset in [0, text.head_dim] {
                    for head in q.chunks_exact(head_stride) {
                        let start = offset * hidden;
                        let end = start + text.head_dim * hidden;
                        packed.extend(head[start..end].chunks_exact(hidden).map(|row| row[col]));
                    }
                }
                packed.extend(
                    k.chunks_exact(hidden)
                        .chain(v.chunks_exact(hidden))
                        .map(|row| row[col]),
                );
            }
            let packed = Tensor::from_bf16((hidden, columns), &packed)?;
            if suffix.is_empty() {
                let (codes, scales) = int8::quantize_weight(&packed)?;
                let codes = int8::pack_nz(&codes)?;
                int8_weights.insert(
                    format!("{name}.qkv_proj{suffix}.weight"),
                    (upload(ctx, &codes)?, upload(ctx, &scales)?),
                );
            } else {
                let device = upload(ctx, &packed)?;
                weights.insert(
                    format!("{name}.qkv_proj{suffix}.weight"),
                    Bf16NzWeight::pack(ctx, &device)?,
                );
            }
        }
    }
    Ok(())
}
