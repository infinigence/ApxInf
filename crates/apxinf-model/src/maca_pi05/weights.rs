//! π0.5 weights on a MACA device, in BF16.
//!
//! Built from this port's [`Checkpoint`]: Q/K/V and gate/up are concatenated
//! along the output dimension so each stays one GEMM, the packing the CUDA BF16
//! path also uses, and every matrix keeps the row-major `[in, out]` the
//! checkpoint reader produced.

use std::ops::Range;

use apxinf_core::{DType, Device, Error, Result, Tensor};
use apxinf_maca::MacaContext;
use half::bf16;

use super::checkpoint::{self as host, Checkpoint};

/// A row-major `[in, out]` projection and its optional bias.
pub struct Linear {
    pub weight: Tensor,
    pub bias: Option<Tensor>,
}

pub struct LayerNorm {
    pub weight: Tensor,
    pub bias: Tensor,
}

pub struct VisionLayer {
    pub norm1: LayerNorm,
    pub qkv: Linear,
    pub output: Linear,
    pub norm2: LayerNorm,
    pub fc1: Linear,
    pub fc2: Linear,
}

pub struct LanguageLayer {
    pub input_norm_scale: Tensor,
    pub qkv: Linear,
    pub output: Linear,
    pub post_attention_norm_scale: Tensor,
    pub gate_up: Linear,
    pub down: Linear,
}

pub struct ActionLayer {
    /// Conditioning → `[3 * width]` scale/shift/gate for the attention input.
    pub input_modulation: Linear,
    pub qkv: Linear,
    pub output: Linear,
    /// Conditioning → `[3 * width]` scale/shift/gate for the MLP input.
    pub post_attention_modulation: Linear,
    pub gate_up: Linear,
    pub down: Linear,
}

pub struct MacaPi05Weights {
    pub patch_embedding: Linear,
    pub position_embedding: Tensor,
    pub vision_layers: Vec<VisionLayer>,
    pub vision_post_norm: LayerNorm,
    pub multimodal_projector: Linear,
    pub token_embedding: Tensor,
    pub language_layers: Vec<LanguageLayer>,
    pub action_layers: Vec<ActionLayer>,
    pub action_final_modulation: Linear,
    pub action_in: Linear,
    pub action_out: Linear,
    pub time_mlp_in: Linear,
    pub time_mlp_out: Linear,
}

impl MacaPi05Weights {
    pub fn from_checkpoint(checkpoint: &Checkpoint, ctx: &MacaContext) -> Result<Self> {
        let c = checkpoint;
        Ok(Self {
            patch_embedding: linear(&[&c.patch_embedding], ctx)?,
            position_embedding: bf16_to_device(&c.position_embedding, ctx)?,
            vision_layers: c
                .vision_blocks
                .iter()
                .map(|layer| vision_layer(layer, ctx))
                .collect::<Result<_>>()?,
            vision_post_norm: layer_norm(&c.vision_post_norm, ctx)?,
            multimodal_projector: linear(&[&c.multimodal_projector], ctx)?,
            token_embedding: bf16_to_device(&c.token_embedding, ctx)?,
            language_layers: c
                .language_layers
                .iter()
                .map(|layer| language_layer(layer, ctx))
                .collect::<Result<_>>()?,
            action_layers: c
                .action_layers
                .iter()
                .map(|layer| action_layer(layer, ctx))
                .collect::<Result<_>>()?,
            action_final_modulation: linear(&[&c.action_final_modulation], ctx)?,
            action_in: linear(&[&c.action_in], ctx)?,
            action_out: linear(&[&c.action_out], ctx)?,
            time_mlp_in: linear(&[&c.time_mlp_in], ctx)?,
            time_mlp_out: linear(&[&c.time_mlp_out], ctx)?,
        })
    }
}

fn vision_layer(layer: &host::VisionBlock, ctx: &MacaContext) -> Result<VisionLayer> {
    Ok(VisionLayer {
        norm1: layer_norm(&layer.norm1, ctx)?,
        qkv: linear(&[&layer.q, &layer.k, &layer.v], ctx)?,
        output: linear(&[&layer.output], ctx)?,
        norm2: layer_norm(&layer.norm2, ctx)?,
        fc1: linear(&[&layer.fc1], ctx)?,
        fc2: linear(&[&layer.fc2], ctx)?,
    })
}

fn language_layer(layer: &host::LanguageLayer, ctx: &MacaContext) -> Result<LanguageLayer> {
    let attention = &layer.attention;
    Ok(LanguageLayer {
        input_norm_scale: bf16_to_device(&layer.input_norm_scale, ctx)?,
        qkv: linear(&[&attention.q, &attention.k, &attention.v], ctx)?,
        output: linear(&[&attention.output], ctx)?,
        post_attention_norm_scale: bf16_to_device(&layer.post_attention_norm_scale, ctx)?,
        gate_up: linear(&[&layer.mlp.gate, &layer.mlp.up], ctx)?,
        down: linear(&[&layer.mlp.down], ctx)?,
    })
}

fn action_layer(layer: &host::ActionLayer, ctx: &MacaContext) -> Result<ActionLayer> {
    let attention = &layer.attention;
    Ok(ActionLayer {
        input_modulation: linear(&[&layer.input_modulation], ctx)?,
        qkv: linear(&[&attention.q, &attention.k, &attention.v], ctx)?,
        output: linear(&[&attention.output], ctx)?,
        post_attention_modulation: linear(&[&layer.post_attention_modulation], ctx)?,
        gate_up: linear(&[&layer.mlp.gate, &layer.mlp.up], ctx)?,
        down: linear(&[&layer.mlp.down], ctx)?,
    })
}

fn layer_norm(norm: &host::LayerNorm, ctx: &MacaContext) -> Result<LayerNorm> {
    Ok(LayerNorm {
        weight: bf16_to_device(&norm.weight, ctx)?,
        bias: bf16_to_device(&norm.bias, ctx)?,
    })
}

/// Pack projections along the output dimension; biases follow the same order.
fn linear(parts: &[&host::Linear], ctx: &MacaContext) -> Result<Linear> {
    if let [part] = parts {
        return Ok(Linear {
            weight: bf16_to_device(&part.weight, ctx)?,
            bias: part
                .bias
                .as_ref()
                .map(|b| bf16_to_device(b, ctx))
                .transpose()?,
        });
    }
    let weight = concat_columns(&parts.iter().map(|part| &part.weight).collect::<Vec<_>>())?;
    let bias = if parts.iter().all(|part| part.bias.is_none()) {
        None
    } else if parts.iter().all(|part| part.bias.is_some()) {
        let width = weight.shape().dims()[1];
        let mut bytes = Vec::with_capacity(width * 2);
        for part in parts {
            let bias = part.bias.as_ref().unwrap();
            append_bf16(&mut bytes, bias, 0..bias.numel())?;
        }
        let bias = Tensor::from_raw(vec![width].into(), DType::BF16, Device::Cpu, bytes)?;
        Some(ctx.to_device(&bias)?)
    } else {
        return Err(Error::Other(
            "π0.5 MACA: cannot pack projections with mixed bias presence".into(),
        ));
    };
    Ok(Linear {
        weight: ctx.to_device(&weight)?,
        bias,
    })
}

/// Write each Q/K/V or gate/up row directly into its final BF16 allocation.
fn concat_columns(tensors: &[&Tensor]) -> Result<Tensor> {
    let rows = match tensors.first().map(|t| t.shape().dims()) {
        Some([rows, _]) => *rows,
        _ => return Err(Error::Other("π0.5 MACA: packing needs 2-D weights".into())),
    };
    let mut total = 0usize;
    for tensor in tensors {
        match tensor.shape().dims() {
            [r, width] if *r == rows => {
                total = total
                    .checked_add(*width)
                    .ok_or(Error::Contract("packed projection width overflow"))?;
            }
            _ => {
                return Err(Error::Other(
                    "π0.5 MACA: packed projections differ in input width".into(),
                ))
            }
        }
    }
    let bytes = total
        .checked_mul(2)
        .and_then(|stride| rows.checked_mul(stride))
        .ok_or(Error::Contract("packed BF16 weight size overflow"))?;
    let mut out = Vec::with_capacity(bytes);
    for row in 0..rows {
        for tensor in tensors {
            let width = tensor.shape().dims()[1];
            append_bf16(&mut out, tensor, row * width..(row + 1) * width)?;
        }
    }
    Tensor::from_raw(vec![rows, total].into(), DType::BF16, Device::Cpu, out)
}

fn append_bf16(out: &mut Vec<u8>, tensor: &Tensor, range: Range<usize>) -> Result<()> {
    let encode = |value| bf16::from_f32(value).to_bits().to_ne_bytes();
    match tensor.dtype() {
        DType::BF16 => {
            let src = tensor
                .storage()
                .as_cpu()
                .ok_or(Error::UnsupportedDevice(tensor.device()))?;
            out.extend_from_slice(&src[range.start * 2..range.end * 2]);
        }
        DType::F32 => out.extend(tensor.as_f32()?[range].iter().copied().flat_map(encode)),
        DType::F16 => out.extend(
            tensor.as_f16()?[range]
                .iter()
                .flat_map(|x| encode(x.to_f32())),
        ),
        dtype => {
            return Err(Error::Other(format!(
                "π0.5 MACA: cannot pack {dtype} weights"
            )))
        }
    }
    Ok(())
}

/// Round to BF16 on the host (round-to-nearest-even) and upload.
fn bf16_to_device(tensor: &Tensor, ctx: &MacaContext) -> Result<Tensor> {
    if tensor.dtype() == DType::BF16 {
        return ctx.to_device(tensor);
    }
    let mut bytes = Vec::with_capacity(tensor.numel() * 2);
    append_bf16(&mut bytes, tensor, 0..tensor.numel())?;
    ctx.to_device(&Tensor::from_raw(
        tensor.shape().clone(),
        DType::BF16,
        Device::Cpu,
        bytes,
    )?)
}

#[test]
fn packed_columns_match_rowwise_bf16_rounding() -> Result<()> {
    let q = Tensor::from_f32(vec![2, 2], &[1.00390625, 1.01171875, 4.003, -5.01])?;
    let k = Tensor::from_bf16(vec![2, 1], &[bf16::from_f32(2.), bf16::from_f32(6.)])?;
    let v = Tensor::from_f16(
        vec![2, 1],
        &[half::f16::from_f32(3.), half::f16::from_f32(7.)],
    )?;
    let packed = concat_columns(&[&q, &k, &v])?;
    let expected = [1.00390625, 1.01171875, 2., 3., 4.003, -5.01, 6., 7.].map(bf16::from_f32);
    assert_eq!(packed.shape().dims(), [2, 4]);
    assert_eq!(packed.as_bf16()?, expected);
    Ok(())
}
