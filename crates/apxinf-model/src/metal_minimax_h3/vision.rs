use super::language::VisionFeatures;
use crate::FrameConditionedVideo;
use apxinf_core::{Error, Result};
use apxinf_loader::safetensors::safetensors_files;
use apxinf_mlx::fusions::{Bf16Gelu, OrderedLayerNorm, SplitQkvRope};
use apxinf_mlx::{load_safetensors, Array, Compiled, MlxDType, Stream};
use std::collections::HashMap;
use std::path::Path;
use std::rc::Rc;

const HIDDEN: usize = 1152;
const PATCH: usize = 16;
const MERGED: usize = 4 * HIDDEN;
const OUTPUT: usize = 5120;
const PATCH_INPUT: usize = 3 * 2 * PATCH * PATCH;
const FFN: usize = 4304;

struct Weights(HashMap<String, Array>);

impl Weights {
    fn take(&mut self, key: &str, expected: &[usize]) -> Result<Array> {
        let name = format!("model.visual.{key}");
        let value = self
            .0
            .remove(&name)
            .ok_or_else(|| Error::Other(format!("missing {name}")))?;
        if value.shape() != expected || value.dtype() != MlxDType::BF16 {
            return Err(Error::Other(format!(
                "expected BF16 {expected:?} for {name}"
            )));
        }
        Ok(value)
    }

    fn pair(&mut self, key: &str, shape: &[usize]) -> Result<[Array; 2]> {
        Ok([
            self.take(&format!("{key}.weight"), shape)?,
            self.take(&format!("{key}.bias"), &[shape[0]])?,
        ])
    }
}

struct Geometry {
    merged_height: usize,
    merged_width: usize,
    rows: usize,
}

impl Geometry {
    fn new(height: usize, width: usize) -> Result<Self> {
        if [height, width]
            .iter()
            .any(|extent| !(256..=1920).contains(extent) || extent % 32 != 0)
        {
            return Err(Error::Contract("invalid vision input canvas"));
        }
        Ok(Self {
            merged_height: height / 32,
            merged_width: width / 32,
            rows: height * width / (PATCH * PATCH),
        })
    }

    fn tables(&self, stream: &Stream, table: &Array) -> Result<[Array; 3]> {
        let mut indices = Vec::with_capacity(self.rows * 4);
        let mut coefficients = Vec::with_capacity(self.rows * 4);
        let mut cosines = Vec::with_capacity(self.rows * 36);
        let mut sines = Vec::with_capacity(self.rows * 36);
        let frequency: Vec<_> = (0..18)
            .map(|index| 10000_f32.powf(-(index as f32) / 18.))
            .collect();
        for patch in 0..self.rows {
            let row = (patch / 4 / self.merged_width) * 2 + (patch / 2) % 2;
            let column = (patch / 4 % self.merged_width) * 2 + patch % 2;
            let vertical = row as f64 * 47. / (2 * self.merged_height - 1) as f64;
            let horizontal = column as f64 * 47. / (2 * self.merged_width - 1) as f64;
            let top = vertical as i32;
            let left = horizontal as i32;
            let bottom = (top + 1).min(47);
            let right = (left + 1).min(47);
            let dy = vertical.fract() as f32;
            let dx = horizontal.fract() as f32;
            indices.extend([
                top * 48 + left,
                top * 48 + right,
                bottom * 48 + left,
                bottom * 48 + right,
            ]);
            coefficients.extend([
                (1. - dy) * (1. - dx),
                (1. - dy) * dx,
                dy * (1. - dx),
                dy * dx,
            ]);
            for coordinate in [row, column] {
                for scale in &frequency {
                    let angle = coordinate as f32 * scale;
                    let (sine, cosine) = apxinf_mlx::sin_cos_f32(angle);
                    cosines.push(cosine);
                    sines.push(sine);
                }
            }
        }
        let positions = table.take(&Array::from_i32(stream, &[self.rows * 4], &indices)?, 0)?;
        let factors =
            Array::from_f32(stream, &[self.rows * 4, 1], &coefficients)?.cast(MlxDType::BF16)?;
        let weighted = positions
            .mul(&factors)?
            .cast(MlxDType::F32)?
            .reshape(&[self.rows, 4, HIDDEN])?;
        let mut sum = weighted.slice_axis(1, 0, 1)?;
        for corner in 1..4 {
            sum = sum.add(&weighted.slice_axis(1, corner, corner + 1)?)?;
        }
        Ok([
            sum.reshape(&[self.rows, HIDDEN])?.cast(MlxDType::BF16)?,
            Array::from_f32(stream, &[self.rows, 36], &cosines)?.cast(MlxDType::BF16)?,
            Array::from_f32(stream, &[self.rows, 36], &sines)?.cast(MlxDType::BF16)?,
        ])
    }

    fn patches(&self, stream: &Stream, rgb: &[u8]) -> Result<Array> {
        let pixels: Vec<_> = rgb.iter().map(|&value| f32::from(value)).collect();
        let values = Array::from_f32(
            stream,
            &[self.merged_height, 2, PATCH, self.merged_width, 2, PATCH, 3],
            &pixels,
        )?;
        values
            .mul(&Array::scalar(stream, 1. / 255., MlxDType::F32)?)?
            .mul(&Array::scalar(stream, 2., MlxDType::F32)?)?
            .sub(&Array::scalar(stream, 1., MlxDType::F32)?)?
            .cast(MlxDType::BF16)?
            .transpose(&[0, 3, 1, 4, 6, 2, 5])?
            .reshape(&[self.rows, 3, 1, PATCH * PATCH])?
            .broadcast_to(&[self.rows, 3, 2, PATCH * PATCH])?
            .reshape(&[self.rows, PATCH_INPUT])?
            .contiguous()
    }
}

struct Operations {
    norm: OrderedLayerNorm,
    rotate: SplitQkvRope,
    gelu: Bf16Gelu,
}

impl Operations {
    fn block(&self, inputs: &[Array]) -> Result<Array> {
        let [hidden, cosines, sines, gain, bias, qkv_weight, qkv_bias, output_weight, output_bias, post_gain, post_bias, up_weight, up_bias, down_weight, down_bias] =
            inputs
        else {
            return Err(Error::Contract("incomplete vision block"));
        };
        let norm = self.norm.call(hidden, gain, bias)?;
        let qkv = norm.mps_linear_bf16(qkv_weight, Some(qkv_bias))?;
        let [query, key, value] = self.rotate.call(&qkv, cosines, sines, 16)?;
        let heads = query
            .mps_self_attention_bf16(&key, &value)?
            .reshape(hidden.shape())?;
        let residual = hidden.add(&heads.mps_linear_bf16(output_weight, Some(output_bias))?)?;
        let post = self.norm.call(&residual, post_gain, post_bias)?;
        let up = post.mps_linear_bf16(up_weight, Some(up_bias))?;
        let activated = self.gelu.call(&up, true)?;
        residual.add(&activated.mps_linear_bf16(down_weight, Some(down_bias))?)
    }
}

struct Merger {
    gain: Array,
    bias: Array,
    first: [Array; 2],
    second: [Array; 2],
}

impl Merger {
    fn load(weights: &mut Weights, prefix: &str, channels: usize) -> Result<Self> {
        let [gain, bias] = weights.pair(&format!("{prefix}.norm"), &[channels])?;
        Ok(Self {
            gain,
            bias,
            first: weights.pair(&format!("{prefix}.linear_fc1"), &[MERGED, MERGED])?,
            second: weights.pair(&format!("{prefix}.linear_fc2"), &[OUTPUT, MERGED])?,
        })
    }

    fn apply(&self, ops: &Operations, hidden: &Array) -> Result<Array> {
        let channels = self.gain.shape()[0];
        let input = hidden.reshape(&[hidden.numel() / channels, channels])?;
        let normalized = ops
            .norm
            .call(&input, &self.gain, &self.bias)?
            .reshape(&[hidden.numel() / MERGED, MERGED])?;
        let projected = normalized.mps_linear_bf16(&self.first[0], Some(&self.first[1]))?;
        ops.gelu
            .call(&projected, false)?
            .mps_linear_bf16(&self.second[0], Some(&self.second[1]))
    }
}

pub struct VisionEncoder {
    stream: Stream,
    ops: Rc<Operations>,
    patch_weight: Array,
    patch_bias: Array,
    positions: Array,
    blocks: Vec<Vec<Array>>,
    intermediate: Vec<Merger>,
    merger: Merger,
}

impl VisionEncoder {
    pub fn load(stream: &Stream, partition: &Path) -> Result<Self> {
        let files = safetensors_files(&partition.join("text_encoder")).map_err(Error::Other)?;
        let mut weights = Weights(load_safetensors(stream, &files, |name| {
            name.starts_with("model.visual.")
        })?);
        let [patch_weight, patch_bias] =
            weights.pair("patch_embed.proj", &[HIDDEN, 3, 2, PATCH, PATCH])?;
        let positions = weights.take("pos_embed.weight", &[48 * 48, HIDDEN])?;
        let mut blocks = Vec::with_capacity(27);
        for index in 0..27 {
            let mut params = Vec::with_capacity(12);
            for (key, shape) in [
                ("norm1", &[HIDDEN][..]),
                ("attn.qkv", &[HIDDEN * 3, HIDDEN][..]),
                ("attn.proj", &[HIDDEN, HIDDEN][..]),
                ("norm2", &[HIDDEN][..]),
                ("mlp.linear_fc1", &[FFN, HIDDEN][..]),
                ("mlp.linear_fc2", &[HIDDEN, FFN][..]),
            ] {
                params.extend(weights.pair(&format!("blocks.{index}.{key}"), shape)?);
            }
            blocks.push(params);
        }
        let intermediate = (0..3)
            .map(|index| {
                Merger::load(
                    &mut weights,
                    &format!("deepstack_merger_list.{index}"),
                    MERGED,
                )
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            stream: stream.clone(),
            ops: Rc::new(Operations {
                norm: OrderedLayerNorm::new(stream)?,
                rotate: SplitQkvRope::new(stream)?,
                gelu: Bf16Gelu::new(stream)?,
            }),
            patch_weight: patch_weight.reshape(&[HIDDEN, PATCH_INPUT])?,
            patch_bias,
            positions,
            blocks,
            intermediate,
            merger: Merger::load(&mut weights, "merger", HIDDEN)?,
        })
    }

    pub fn encode(&self, request: &FrameConditionedVideo<'_>) -> Result<Vec<VisionFeatures>> {
        let canvas = request.request();
        let geometry = Geometry::new(canvas.height, canvas.width)?;
        let [position, cosines, sines] = geometry.tables(&self.stream, &self.positions)?;
        let ops = self.ops.clone();
        let compiled = Compiled::new(&self.stream, 1, move |inputs| Ok(vec![ops.block(inputs)?]))?;
        let mut results = Vec::new();
        for rgb in std::iter::once(request.first_rgb()).chain(request.last_rgb()) {
            let patches = geometry.patches(&self.stream, rgb)?;
            let mut hidden = patches
                .mps_linear_bf16(&self.patch_weight, Some(&self.patch_bias))?
                .add(&position)?;
            let mut features = Vec::new();
            for (index, params) in self.blocks.iter().enumerate() {
                let mut inputs = vec![hidden, cosines.clone(), sines.clone()];
                inputs.extend_from_slice(params);
                let mut outputs = if index == 0 && results.is_empty() {
                    compiled.prepare(&inputs)?
                } else {
                    compiled.call(&inputs)?
                };
                hidden = outputs.remove(0);
                if matches!(index, 8 | 16 | 24) {
                    features.push(self.intermediate[features.len()].apply(&self.ops, &hidden)?);
                }
            }
            let merged = self.merger.apply(&self.ops, &hidden)?;
            self.stream.eval(&features)?;
            merged.eval()?;
            results.push(VisionFeatures {
                merged,
                deepstack: features
                    .try_into()
                    .map_err(|_| Error::Contract("missing vision features"))?,
                merged_height: geometry.merged_height,
                merged_width: geometry.merged_width,
            });
        }
        Ok(results)
    }
}
