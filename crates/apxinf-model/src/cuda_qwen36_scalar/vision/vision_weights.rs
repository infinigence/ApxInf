//! BF16 Qwen3.5 vision-tower weights from the same 35B-A3B checkpoint.
//!
//! The language stack is quantized, but every `model.visual.*` tensor in the
//! shipped checkpoint is BF16. Checkpoint output-major linear layouts remain unchanged during upload.

use std::collections::HashMap;

use apxinf_core::{DType, Error, Result, Tensor};
use apxinf_cuda_new::CudaContext;

use super::vision_config::*;

pub(crate) struct VisionBlockWeights {
    pub(crate) norm1_w: Tensor,
    pub(crate) norm1_b: Tensor,
    pub(crate) qkv_w: Tensor,
    pub(crate) qkv_b: Tensor,
    pub(crate) proj_w: Tensor,
    pub(crate) proj_b: Tensor,
    pub(crate) norm2_w: Tensor,
    pub(crate) norm2_b: Tensor,
    pub(crate) fc1_w: Tensor,
    pub(crate) fc1_b: Tensor,
    pub(crate) fc2_w: Tensor,
    pub(crate) fc2_b: Tensor,
}

pub(crate) enum PatchProjection {
    /// Checkpoint order [Cout, Cin, depth, height, width].
    Convolution { weight: Tensor, frequencies: Tensor },
    /// Non-overlapping patches are already flattened in checkpoint order.
    LinearF16(Tensor),
    /// Spatial-major patch projection, with channels padded to four.
    OrderedGemm(Tensor),
}

pub(crate) struct VisionWeights {
    pub(crate) patch: PatchProjection,
    pub(crate) patch_b: Tensor,
    pub(crate) pos_embed: Tensor,
    pub(crate) blocks: Vec<VisionBlockWeights>,
    pub(crate) merger_norm_w: Tensor,
    pub(crate) merger_norm_b: Tensor,
    pub(crate) merger_fc1_w: Tensor,
    pub(crate) merger_fc1_b: Tensor,
    pub(crate) merger_fc2_w: Tensor,
    pub(crate) merger_fc2_b: Tensor,
}

fn get<'a>(tensors: &'a HashMap<String, Tensor>, name: &str) -> Result<&'a Tensor> {
    tensors
        .get(name)
        .ok_or_else(|| Error::Other(format!("cuda_qwen35moe vision weights: missing {name}")))
}

fn upload(ctx: &CudaContext, tensor: &Tensor) -> Result<Tensor> {
    let bytes = tensor
        .storage()
        .as_cpu()
        .ok_or(Error::Contract("Qwen35 visual weights must be CPU tensors"))?;
    let bytes = bytes
        .get(..tensor.size_in_bytes())
        .ok_or(Error::Contract("Qwen35 visual weight storage is too small"))?;
    let buffer =
        apxinf_cuda_new::CudaBuffer::alloc(bytes.len(), ctx.device_id()).map_err(Error::Cuda)?;
    buffer
        .copy_from_host_on(bytes, ctx.stream())
        .map_err(Error::Cuda)?;
    buffer
        .as_tensor(tensor.shape().clone(), tensor.dtype())
        .map_err(Error::Cuda)
}

impl VisionWeights {
    pub(crate) fn load(
        tensors: &HashMap<String, Tensor>,
        ctx: &CudaContext,
        convolution: bool,
        dtype: DType,
    ) -> Result<Self> {
        validate_weights(tensors)?;
        let weight = |name: &str| -> Result<Tensor> {
            let src = get(tensors, name)?;
            if dtype == DType::BF16 {
                return upload(ctx, src);
            }
            let bf16 = upload(ctx, src)?;
            let dst = apxinf_cuda_new::CudaBuffer::alloc(src.size_in_bytes(), ctx.device_id())
                .map_err(Error::Cuda)?
                .as_tensor(src.shape().clone(), DType::F16)
                .map_err(Error::Cuda)?;
            apxinf_cuda_new::ops::cast(ctx, &bf16, &dst)?;
            ctx.synchronize().map_err(Error::Cuda)?;
            Ok(dst)
        };
        let patch = get(tensors, "model.visual.patch_embed.proj.weight")?;
        let patch = if dtype == DType::F16 {
            PatchProjection::LinearF16(weight("model.visual.patch_embed.proj.weight")?.reshape(
                vec![
                    VISION_HIDDEN,
                    VISION_CHANNELS
                        * VISION_TEMPORAL_PATCH_SIZE
                        * VISION_PATCH_SIZE
                        * VISION_PATCH_SIZE,
                ],
            )?)
        } else if convolution {
            let half = VISION_HEAD_DIM / 2;
            let frequencies: Vec<f32> = (0..half / 2)
                .map(|i| 1.0 / 10_000.0f32.powf((2 * i) as f32 / half as f32))
                .collect();
            PatchProjection::Convolution {
                weight: upload(ctx, patch)?,
                frequencies: upload(ctx, &Tensor::from_f32(vec![half / 2], &frequencies)?)?,
            }
        } else {
            let patch_width = VISION_CHANNELS
                * VISION_TEMPORAL_PATCH_SIZE
                * VISION_PATCH_SIZE
                * VISION_PATCH_SIZE;
            let spatial = patch_width / VISION_CHANNELS;
            let original = patch.as_bf16()?;
            let mut packed = vec![half::bf16::ZERO; VISION_HIDDEN * spatial * 4];
            for row in 0..VISION_HIDDEN {
                for position in 0..spatial {
                    for channel in 0..VISION_CHANNELS {
                        packed[(row * spatial + position) * 4 + channel] =
                            original[(row * VISION_CHANNELS + channel) * spatial + position];
                    }
                }
            }
            PatchProjection::OrderedGemm(upload(
                ctx,
                &Tensor::from_bf16(vec![VISION_HIDDEN, spatial * 4], &packed)?,
            )?)
        };

        let mut blocks = Vec::with_capacity(VISION_DEPTH);
        for index in 0..VISION_DEPTH {
            let prefix = format!("model.visual.blocks.{index}");
            blocks.push(VisionBlockWeights {
                norm1_w: weight(&format!("{prefix}.norm1.weight"))?,
                norm1_b: weight(&format!("{prefix}.norm1.bias"))?,
                qkv_w: weight(&format!("{prefix}.attn.qkv.weight"))?,
                qkv_b: weight(&format!("{prefix}.attn.qkv.bias"))?,
                proj_w: weight(&format!("{prefix}.attn.proj.weight"))?,
                proj_b: weight(&format!("{prefix}.attn.proj.bias"))?,
                norm2_w: weight(&format!("{prefix}.norm2.weight"))?,
                norm2_b: weight(&format!("{prefix}.norm2.bias"))?,
                fc1_w: weight(&format!("{prefix}.mlp.linear_fc1.weight"))?,
                fc1_b: weight(&format!("{prefix}.mlp.linear_fc1.bias"))?,
                fc2_w: weight(&format!("{prefix}.mlp.linear_fc2.weight"))?,
                fc2_b: weight(&format!("{prefix}.mlp.linear_fc2.bias"))?,
            });
        }

        Ok(Self {
            patch,
            patch_b: weight("model.visual.patch_embed.proj.bias")?,
            pos_embed: weight("model.visual.pos_embed.weight")?,
            blocks,
            merger_norm_w: weight("model.visual.merger.norm.weight")?,
            merger_norm_b: weight("model.visual.merger.norm.bias")?,
            merger_fc1_w: weight("model.visual.merger.linear_fc1.weight")?,
            merger_fc1_b: weight("model.visual.merger.linear_fc1.bias")?,
            merger_fc2_w: weight("model.visual.merger.linear_fc2.weight")?,
            merger_fc2_b: weight("model.visual.merger.linear_fc2.bias")?,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fixed_vision_geometry_matches_the_35b_checkpoint() {
        assert_eq!(VISION_HEAD_DIM, 72);
        assert_eq!(VISION_HIDDEN * VISION_MERGE * VISION_MERGE, 4608);
        assert_eq!(VISION_CHANNELS * VISION_TEMPORAL_PATCH_SIZE * 16 * 16, 1536);
    }

    #[test]
    fn incomplete_or_mistyped_tower_fails_before_upload() {
        let patch = "model.visual.patch_embed.proj.weight";
        let shape = [VISION_HIDDEN, 3, 2, 16, 16];
        let missing = validate_specs(|name| (name == patch).then_some((DType::BF16, &shape[..])));
        assert!(missing
            .unwrap_err()
            .to_string()
            .contains("patch_embed.proj.bias"));
        for (dtype, dims) in [(DType::F16, &shape[..]), (DType::BF16, &shape[..4])] {
            let err = validate_specs(|_| Some((dtype, dims))).unwrap_err();
            assert!(err.to_string().contains(patch));
        }
    }
}

fn validate_weights(tensors: &HashMap<String, Tensor>) -> Result<()> {
    validate_specs(|name| {
        tensors
            .get(name)
            .map(|tensor| (tensor.dtype(), tensor.shape().dims()))
    })
}

/// Check the same ABI before advertising image support, without loading payloads.
pub(crate) fn validate_manifest(
    reader: &apxinf_loader::safetensors::NativeSafetensorsReader,
) -> Result<()> {
    validate_specs(|name| reader.tensor_metadata(name).map(|m| (m.dtype, m.shape)))
}

fn validate_specs<'a>(lookup: impl Fn(&str) -> Option<(DType, &'a [usize])>) -> Result<()> {
    let h = VISION_HIDDEN;
    let merged = h * VISION_MERGE * VISION_MERGE;
    let mut specs = vec![
        (
            "model.visual.patch_embed.proj.weight".to_string(),
            vec![h, 3, 2, 16, 16],
        ),
        ("model.visual.patch_embed.proj.bias".to_string(), vec![h]),
        (
            "model.visual.pos_embed.weight".to_string(),
            vec![VISION_POSITIONS, h],
        ),
        ("model.visual.merger.norm.weight".to_string(), vec![h]),
        ("model.visual.merger.norm.bias".to_string(), vec![h]),
        (
            "model.visual.merger.linear_fc1.weight".to_string(),
            vec![merged, merged],
        ),
        (
            "model.visual.merger.linear_fc1.bias".to_string(),
            vec![merged],
        ),
        (
            "model.visual.merger.linear_fc2.weight".to_string(),
            vec![VISION_OUT_HIDDEN, merged],
        ),
        (
            "model.visual.merger.linear_fc2.bias".to_string(),
            vec![VISION_OUT_HIDDEN],
        ),
    ];
    for index in 0..VISION_DEPTH {
        for (name, shape) in [
            ("norm1.weight", vec![h]),
            ("norm1.bias", vec![h]),
            ("norm2.weight", vec![h]),
            ("norm2.bias", vec![h]),
            ("attn.qkv.weight", vec![3 * h, h]),
            ("attn.qkv.bias", vec![3 * h]),
            ("attn.proj.weight", vec![h, h]),
            ("attn.proj.bias", vec![h]),
            ("mlp.linear_fc1.weight", vec![VISION_INTERMEDIATE, h]),
            ("mlp.linear_fc1.bias", vec![VISION_INTERMEDIATE]),
            ("mlp.linear_fc2.weight", vec![h, VISION_INTERMEDIATE]),
            ("mlp.linear_fc2.bias", vec![h]),
        ] {
            specs.push((format!("model.visual.blocks.{index}.{name}"), shape));
        }
    }
    for (name, shape) in specs {
        let (dtype, dims) = lookup(&name)
            .ok_or_else(|| Error::Other(format!("missing Qwen3.5 vision weight {name}")))?;
        if dtype != DType::BF16 || dims != shape.as_slice() {
            return Err(Error::Other(format!(
                "Qwen3.5 vision weight {name}: expected BF16 {shape:?}, got {dtype} {dims:?}"
            )));
        }
    }
    Ok(())
}
