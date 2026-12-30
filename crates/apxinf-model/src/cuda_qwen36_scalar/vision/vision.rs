//! Native FP16/BF16 Qwen3.5 vision tower and image-embedding injection.
//!
//! Processor output packs ordered static images as canonical
//! `[patches, 1536]` F32/BF16/F16 plus `grid_thw`, whose `t` must be 1.
//! Segmented attention keeps patches from different images independent.
//!
//! All per-request tower computation remains on CUDA. One fused kernel
//! interpolates the learned 48x48 position table, applies spatial-merge order,
//! and emits the matching axial IDs on every request. Vision and language
//! computation share the same cuda-new context and stream.

use apxinf_core::{DType, Device, Error, Result, Shape, Tensor};
use apxinf_cuda_new::{ops, transfers, CudaBuffer, CudaContext};

use super::vision_config::*;
use super::vision_weights::{PatchProjection, VisionWeights};

struct PreparedVision {
    grids: Vec<[u32; 3]>,
    offsets: Vec<u32>,
}

fn upload_u32(ctx: &CudaContext, values: &[u32]) -> Result<CudaBuffer> {
    let bytes: Vec<u8> = values
        .iter()
        .flat_map(|value| value.to_ne_bytes())
        .collect();
    let buffer = CudaBuffer::alloc(bytes.len().max(1), ctx.device_id()).map_err(Error::Cuda)?;
    buffer
        .copy_from_host_on(&bytes, ctx.stream())
        .map_err(Error::Cuda)?;
    Ok(buffer)
}

fn device_tensor(ctx: &CudaContext, dims: &[usize], dtype: DType) -> Result<Tensor> {
    let bytes = dims
        .iter()
        .product::<usize>()
        .checked_mul(dtype.size_in_bytes())
        .ok_or_else(|| Error::Other("cuda_qwen35moe vision tensor size overflow".into()))?;
    CudaBuffer::alloc(bytes.max(1), ctx.device_id())
        .map_err(Error::Cuda)?
        .as_tensor(Shape::new(dims.to_vec()), dtype)
        .map_err(Error::Cuda)
}

pub(crate) fn upload_pixels(ctx: &CudaContext, pixels: &Tensor, dtype: DType) -> Result<Tensor> {
    let on_device = if pixels.device() != Device::Cuda(ctx.device_id()) {
        let host = pixels
            .storage()
            .as_cpu()
            .and_then(|data| data.get(..pixels.size_in_bytes()))
            .ok_or(Error::Contract("Qwen35 pixel storage is too small"))?;
        let buffer = CudaBuffer::alloc(host.len(), ctx.device_id()).map_err(Error::Cuda)?;
        buffer
            .copy_from_host_on(host, ctx.stream())
            .map_err(Error::Cuda)?;
        buffer
            .as_tensor(pixels.shape().clone(), pixels.dtype())
            .map_err(Error::Cuda)?
    } else {
        pixels.clone()
    };
    if on_device.dtype() == dtype {
        return Ok(on_device);
    }
    let out = device_tensor(ctx, on_device.shape().dims(), dtype)?;
    ops::cast(ctx, &on_device, &out)?;
    Ok(out)
}

/// One complete GPU-only traversal; the runner owns preparation/capture.
pub(crate) fn traverse(
    weights: &VisionWeights,
    ctx: &CudaContext,
    scratch: &VisionScratch,
    grids: &[[u32; 3]],
) -> Result<()> {
    let plan = prepare(&scratch.pixels, grids)?;
    if scratch.grids != plan.grids {
        return Err(Error::Other("Qwen35 vision profile/grid mismatch".into()));
    }
    if !matches!(weights.patch, PatchProjection::OrderedGemm(_)) {
        for (index, &[_, height, width]) in plan.grids.iter().enumerate() {
            let start = plan.offsets[index] as usize;
            let count = (plan.offsets[index + 1] - plan.offsets[index]) as usize;
            position(ctx, weights, scratch, 0, count, height, width)?;
            forward_device(
                weights,
                ctx,
                scratch,
                &row_slice(&scratch.pixels, start, count)?,
                &[],
                scratch.patch_convolutions.get(index),
                &row_slice(&scratch.merger_out, start / 4, count / 4)?,
            )?;
        }
    } else {
        for (index, &[_, height, width]) in plan.grids.iter().enumerate() {
            let start = plan.offsets[index] as usize;
            let count = (plan.offsets[index + 1] - plan.offsets[index]) as usize;
            position(ctx, weights, scratch, start, count, height, width)?;
        }
        forward_device(
            weights,
            ctx,
            scratch,
            &scratch.pixels,
            &plan.offsets,
            None,
            &scratch.merger_out,
        )?;
    }
    Ok(())
}

fn position(
    ctx: &CudaContext,
    weights: &VisionWeights,
    scratch: &VisionScratch,
    start: usize,
    count: usize,
    height: u32,
    width: u32,
) -> Result<()> {
    ops::vision_position_staged(
        ctx,
        ops::VisionPositionArgs {
            table: &weights.pos_embed,
            embeddings: &mut row_slice(&scratch.pos_embeds, start, count)?,
            position_ids: &mut row_slice(&scratch.pos_ids, start, count)?,
            height: height as usize,
            width: width as usize,
            merge_size: VISION_MERGE,
        },
    )
}

pub(crate) fn stage(ctx: &CudaContext, scratch: &VisionScratch, pixels: &Tensor) -> Result<()> {
    ops::copy_tensor(ctx, pixels, &scratch.pixels)
}

pub(crate) fn output(scratch: &VisionScratch) -> Tensor {
    scratch.merger_out.clone()
}

pub(crate) fn row_slice(tensor: &Tensor, start: usize, rows: usize) -> Result<Tensor> {
    let columns = tensor.shape().dims()[1];
    let row_bytes = columns * tensor.dtype().size_in_bytes();
    CudaBuffer::from_tensor(tensor)
        .map_err(Error::Cuda)?
        .view(start * row_bytes, rows * row_bytes)
        .map_err(Error::Cuda)?
        .as_tensor(Shape::new(vec![rows, columns]), tensor.dtype())
        .map_err(Error::Cuda)
}

fn prepare(pixel_values: &Tensor, grid_thw: &[[u32; 3]]) -> Result<PreparedVision> {
    let patch_width =
        VISION_CHANNELS * VISION_TEMPORAL_PATCH_SIZE * VISION_PATCH_SIZE * VISION_PATCH_SIZE;
    let dims = pixel_values.shape().dims();
    if grid_thw.is_empty() || dims.len() != 2 || dims[1] != patch_width {
        return Err(Error::Other(format!(
            "cuda_qwen35moe image pixel_values must be [patches, {patch_width}], got {dims:?}"
        )));
    }

    let total_patches = dims[0];
    let offsets = super::vision_input::image_patch_offsets(grid_thw)?;
    if offsets.last().copied() != Some(total_patches as u32) || total_patches > i32::MAX as usize {
        return Err(Error::Other(
            "image grid patch count does not match pixel_values".into(),
        ));
    }
    Ok(PreparedVision {
        grids: grid_thw.to_vec(),
        offsets,
    })
}

/// Device scratch for one patch count, allocated once and reused by every
/// block.
///
/// Reuse needs no in-place operator support: each block writes only buffers it
/// does not read. `x` alternates between two buffers because a residual add
/// cannot write its own input, and `normed` is rewritten only after the GEMM
/// that reads it has been enqueued. Addresses are stable for the lifetime of
/// the scratch, which is what lets the session's GEMM/Attention execution
/// cache hit on a repeated grid -- `ExecutionKey` includes binding pointers.
pub(crate) struct VisionScratch {
    pub(super) direct: bool,
    grids: Vec<[u32; 3]>,
    offsets: CudaBuffer,
    pixels: Tensor,
    packed_pixels: Option<Tensor>,
    patch_convolutions: Vec<ops::PreparedConv3d>,
    attention: Option<ops::PreparedBf16Attention>,
    pos_embeds: Tensor,
    pos_ids: Tensor,
    x: [Tensor; 2],
    normed: Tensor,
    qkv: Tensor,
    query: Tensor,
    key: Tensor,
    value: Option<Tensor>,
    attn: Tensor,
    projected: Tensor,
    mlp_projected: Tensor,
    mlp_hidden: Tensor,
    mlp_out: Tensor,
    merger_hidden: Tensor,
    merger_activated: Tensor,
    merger_out: Tensor,
}

impl VisionScratch {
    pub(crate) fn matches_grids(&self, grids: &[[u32; 3]]) -> bool {
        self.grids == grids
    }

    pub(crate) fn new(
        ctx: &CudaContext,
        grids: &[[u32; 3]],
        weights: &VisionWeights,
        destination: Option<&Tensor>,
    ) -> Result<Self> {
        let offsets = super::vision_input::image_patch_offsets(grids)?;
        let patches = *offsets.last().unwrap() as usize;
        let factor = VISION_MERGE * VISION_MERGE;
        if patches == 0 || patches % factor != 0 {
            return Err(Error::Other(format!(
                "cuda_qwen35moe vision scratch needs a non-zero patch count divisible by {factor}, got {patches}"
            )));
        }
        let merged = patches / factor;
        let per_image = !matches!(weights.patch, PatchProjection::OrderedGemm(_));
        // Every image uses its own logical shape to keep cache results
        // invariant to request packing. All images reuse one tower workspace.
        let work_rows = if per_image {
            offsets
                .windows(2)
                .map(|p| (p[1] - p[0]) as usize)
                .max()
                .unwrap()
        } else {
            patches
        };
        let rows = [work_rows, VISION_HIDDEN];
        let work_merged = work_rows / factor;
        let storage = weights.patch_b.dtype();
        let mut scratch = Self {
            direct: destination.is_some(),
            grids: grids.to_vec(),
            offsets: upload_u32(ctx, &offsets)?,
            pixels: device_tensor(
                ctx,
                &[
                    patches,
                    VISION_CHANNELS
                        * VISION_TEMPORAL_PATCH_SIZE
                        * VISION_PATCH_SIZE
                        * VISION_PATCH_SIZE,
                ],
                storage,
            )?,
            packed_pixels: if per_image {
                None
            } else {
                Some(device_tensor(
                    ctx,
                    &[
                        patches,
                        VISION_TEMPORAL_PATCH_SIZE * VISION_PATCH_SIZE * VISION_PATCH_SIZE * 4,
                    ],
                    storage,
                )?)
            },
            patch_convolutions: Vec::new(),
            attention: None,
            pos_embeds: device_tensor(ctx, &rows, storage)?,
            pos_ids: device_tensor(ctx, &[work_rows, 2], DType::I32)?,
            x: [
                device_tensor(ctx, &rows, storage)?,
                device_tensor(ctx, &rows, storage)?,
            ],
            normed: device_tensor(ctx, &rows, storage)?,
            qkv: device_tensor(ctx, &[work_rows, 3 * VISION_HIDDEN], storage)?,
            query: device_tensor(ctx, &rows, storage)?,
            key: device_tensor(ctx, &rows, storage)?,
            value: if matches!(weights.patch, PatchProjection::Convolution { .. }) {
                None
            } else {
                Some(device_tensor(ctx, &rows, storage)?)
            },
            attn: device_tensor(ctx, &rows, storage)?,
            projected: device_tensor(ctx, &rows, storage)?,
            mlp_projected: device_tensor(ctx, &[work_rows, VISION_INTERMEDIATE], storage)?,
            mlp_hidden: device_tensor(ctx, &[work_rows, VISION_INTERMEDIATE], storage)?,
            mlp_out: device_tensor(ctx, &rows, storage)?,
            merger_hidden: device_tensor(ctx, &[work_merged, VISION_HIDDEN * factor], storage)?,
            merger_activated: device_tensor(ctx, &[work_merged, VISION_HIDDEN * factor], storage)?,
            merger_out: match destination {
                Some(out) => out.clone(),
                None => device_tensor(ctx, &[merged, VISION_OUT_HIDDEN], storage)?,
            },
        };
        if let PatchProjection::Convolution { weight, .. } = &weights.patch {
            // Convolution and attention run on the same stream and can share
            // the vendor workspace. The largest-image tiles are reused.
            let mut plans = Vec::with_capacity(grids.len());
            let mut workspace_bytes = 64 * 1024 * 1024; // Attention workspace floor.
            for offsets in offsets.windows(2) {
                let start = offsets[0] as usize;
                let count = (offsets[1] - offsets[0]) as usize;
                let input = row_slice(&scratch.pixels, start, count)?.reshape(vec![
                    count,
                    VISION_CHANNELS,
                    VISION_TEMPORAL_PATCH_SIZE,
                    VISION_PATCH_SIZE,
                    VISION_PATCH_SIZE,
                ])?;
                let projection = row_slice(&scratch.projected, 0, count)?;
                let plan = ops::prepare_patch_conv3d(ctx, &input, weight, &projection)?;
                workspace_bytes = workspace_bytes.max(plan.workspace_bytes());
                plans.push(plan);
            }
            let workspace =
                CudaBuffer::alloc(workspace_bytes, ctx.device_id()).map_err(Error::Cuda)?;
            scratch.attention = Some(ops::PreparedBf16Attention::new(
                ctx,
                work_rows,
                VISION_HEADS,
                VISION_HEAD_DIM,
                &workspace,
            )?);
            for plan in plans {
                scratch.patch_convolutions.push(plan.bind(&workspace)?);
            }
        }
        Ok(scratch)
    }
}

// In FP16 the projection is rounded before bias addition. Let the next
// operation add the bias so both rounding boundaries survive fusion.
fn project_into(
    ctx: &CudaContext,
    input: &Tensor,
    weight: &Tensor,
    bias: &Tensor,
    out: &mut Tensor,
    numerics: ops::GemmNumerics,
) -> Result<()> {
    if input.dtype() == DType::F16 {
        return ops::gemm(
            ctx,
            ops::GemmArgs::new(input, weight, out).with_output_major_weight(),
        );
    }
    gemm_bias_into(ctx, input, weight, bias, out, numerics)
}

fn gemm_bias_into(
    ctx: &CudaContext,
    input: &Tensor,
    weight: &Tensor,
    bias: &Tensor,
    out: &mut Tensor,
    numerics: ops::GemmNumerics,
) -> Result<()> {
    let input_dims = input.shape().dims();
    let weight_dims = weight.shape().dims();
    if input_dims.len() != 2 || weight_dims.len() != 2 || input_dims[1] != weight_dims[1] {
        return Err(Error::Other(
            "cuda_qwen35moe vision GEMM shape mismatch".into(),
        ));
    }
    let mut gemm = ops::GemmArgs::new(input, weight, out).with_output_major_weight();
    gemm.policy.numerics = numerics;
    ops::gemm_bias(ctx, ops::GemmBiasArgs { gemm, bias })
}

fn layer_norm_into(
    ctx: &CudaContext,
    input: &Tensor,
    weight: &Tensor,
    bias: &Tensor,
    out: &mut Tensor,
    eps: f32,
    numerics: ops::NormNumerics,
) -> Result<()> {
    let mut args = ops::NormArgs::layer(input, weight, bias, out, eps);
    args.numerics = numerics;
    ops::norm::norm(ctx, args)
}

#[allow(clippy::too_many_arguments)]
fn bias_residual_layer_norm_into(
    ctx: &CudaContext,
    bias: Option<&Tensor>,
    input: &Tensor,
    residual: &Tensor,
    weight: &Tensor,
    norm_bias: &Tensor,
    hidden: &mut Tensor,
    normalized: &mut Tensor,
    eps: f32,
    numerics: ops::NormNumerics,
) -> Result<()> {
    if let Some(bias) = bias {
        use ops::norm::{fused_add_norm, Affine, BiasOrder, FusedAddNormArgs, NormKind};
        return fused_add_norm(
            ctx,
            FusedAddNormArgs {
                input,
                bias: Some(bias),
                residual,
                gate: None,
                hidden,
                normalized: Some(normalized),
                kind: NormKind::Layer,
                affine: Affine::Weight {
                    weight,
                    bias: Some(norm_bias),
                    offset: false,
                },
                quantized: None,
                numerics,
                bias_order: BiasOrder::BiasThenResidual,
                eps,
            },
        );
    }
    ops::copy_tensor(ctx, input, hidden)?;
    ops::add_into(ctx, residual, hidden)?;
    layer_norm_into(ctx, hidden, weight, norm_bias, normalized, eps, numerics)
}

fn forward_device(
    weights: &VisionWeights,
    ctx: &CudaContext,
    scratch: &VisionScratch,
    pixel_values: &Tensor,
    offsets: &[u32],
    patch_convolution: Option<&ops::PreparedConv3d>,
    merger_out: &Tensor,
) -> Result<()> {
    let eps = 1e-6f32;
    let patches = pixel_values.shape().dims()[0];
    let factor = VISION_MERGE * VISION_MERGE;
    let fp16 = pixel_values.dtype() == DType::F16;
    let gpu_math = fp16 || patch_convolution.is_some();
    let norm_numerics = if fp16 {
        ops::NormNumerics::Flexible
    } else if gpu_math {
        ops::NormNumerics::WarpWelfordF32
    } else {
        ops::NormNumerics::Welford4F32
    };
    let gemm_numerics = if gpu_math {
        ops::GemmNumerics::Default
    } else {
        ops::GemmNumerics::PairwiseBf16Odd
    };
    let first = &weights.blocks[0];
    let mut current = row_slice(&scratch.x[0], 0, patches)?;
    let mut spare = row_slice(&scratch.x[1], 0, patches)?;
    let mut normed = row_slice(&scratch.normed, 0, patches)?;
    let mut qkv = row_slice(&scratch.qkv, 0, patches)?;
    let heads = vec![patches, VISION_HEADS, VISION_HEAD_DIM];
    let mut query = row_slice(&scratch.query, 0, patches)?.reshape(heads.clone())?;
    let mut key = row_slice(&scratch.key, 0, patches)?.reshape(heads.clone())?;
    let mut value = scratch
        .value
        .as_ref()
        .map(|v| row_slice(v, 0, patches)?.reshape(heads.clone()))
        .transpose()?;
    let mut attention_out = row_slice(&scratch.attn, 0, patches)?.reshape(heads)?;
    let mut projected = row_slice(&scratch.projected, 0, patches)?;
    let mut mlp_projected = row_slice(&scratch.mlp_projected, 0, patches)?;
    let mut mlp_hidden = row_slice(&scratch.mlp_hidden, 0, patches)?;
    let mut mlp_out = row_slice(&scratch.mlp_out, 0, patches)?;
    let positions = row_slice(&scratch.pos_ids, 0, patches)?;

    if let PatchProjection::LinearF16(weight) = &weights.patch {
        gemm_bias_into(
            ctx,
            pixel_values,
            weight,
            &weights.patch_b,
            &mut current,
            gemm_numerics,
        )?;
    } else if let Some(convolution) = patch_convolution {
        convolution.enqueue()?;
        ops::elementwise_add_bias(ctx, &projected, &weights.patch_b, &current)?;
    } else if let PatchProjection::OrderedGemm(weight) = &weights.patch {
        let spatial = VISION_TEMPORAL_PATCH_SIZE * VISION_PATCH_SIZE * VISION_PATCH_SIZE;
        let input = pixel_values.reshape(vec![patches, VISION_CHANNELS, spatial])?;
        let packed = scratch.packed_pixels.as_ref().unwrap();
        let mut packed_3d = packed.reshape(vec![patches, spatial, 4])?;
        ops::transpose_pad_channels(ctx, &input, &mut packed_3d)?;
        gemm_bias_into(
            ctx,
            packed,
            weight,
            &weights.patch_b,
            &mut current,
            gemm_numerics,
        )?;
    }

    ops::add_into(ctx, &row_slice(&scratch.pos_embeds, 0, patches)?, &current)?;

    layer_norm_into(
        ctx,
        &current,
        &first.norm1_w,
        &first.norm1_b,
        &mut normed,
        eps,
        norm_numerics,
    )?;

    for (block_index, block) in weights.blocks.iter().enumerate() {
        project_into(
            ctx,
            &normed,
            &block.qkv_w,
            &block.qkv_b,
            &mut qkv,
            gemm_numerics,
        )?;

        let scale = (VISION_HEAD_DIM as f64).powf(-0.5) as f32;
        if let PatchProjection::Convolution { frequencies, .. } = &weights.patch {
            // cuDNN consumes V directly from the packed projection.
            ops::split_qk_axial_rope_with_frequencies(
                ctx,
                &qkv,
                &positions,
                &mut query,
                &mut key,
                frequencies,
            )?;
            scratch.attention.as_ref().unwrap().enqueue(
                ctx,
                &query,
                &key,
                &qkv,
                2 * VISION_HIDDEN,
                &attention_out,
                scale,
            )?;
        } else {
            let value = value.as_mut().unwrap();
            let rotary = ops::AxialRopeArgs {
                qkv: &qkv,
                bias: fp16.then_some(&block.qkv_b),
                positions: &positions,
                query: &mut query,
                key: &mut key,
                value,
                theta: 10_000.0,
                numerics: if fp16 {
                    ops::AxialRopeNumerics::Flexible
                } else {
                    ops::AxialRopeNumerics::StagedFp32
                },
            };
            ops::split_qkv_axial_rope(ctx, rotary)?;
            if fp16 {
                // One image per call. Dense non-causal attention keeps the 72-wide
                // head and avoids materializing the full matrix of scores.
                let dims = vec![1, patches, VISION_HEADS, VISION_HEAD_DIM];
                let q = query.reshape(dims.clone())?;
                let k = key.reshape(dims.clone())?;
                let v = value.reshape(dims.clone())?;
                let mut out = attention_out.reshape(dims)?;
                ops::attention(ctx, ops::AttentionArgs::new(&q, &k, &v, &mut out))?;
            } else {
                let mut attention = ops::SegmentedAttentionArgs::new(
                    &query,
                    &key,
                    value,
                    &mut attention_out,
                    &scratch.offsets,
                    offsets,
                );
                attention.numerics = ops::AttentionNumerics::StagedBf16;
                attention.scale = scale;
                ops::segmented_attention(ctx, attention)?;
            }
        }

        project_into(
            ctx,
            &attention_out.reshape(vec![patches, VISION_HIDDEN])?,
            &block.proj_w,
            &block.proj_b,
            &mut projected,
            gemm_numerics,
        )?;

        // Writes `spare`, reads `current`: the residual add cannot target its
        // own input. `normed` is free here because the QKV GEMM above consumed
        // it, and it becomes this block's norm2 output.
        bias_residual_layer_norm_into(
            ctx,
            fp16.then_some(&block.proj_b),
            &projected,
            &current,
            &block.norm2_w,
            &block.norm2_b,
            &mut spare,
            &mut normed,
            eps,
            norm_numerics,
        )?;
        std::mem::swap(&mut current, &mut spare);

        // HF Linear rounds the biased projection to activation storage before GELU.
        // GEMM_BIAS_GELU rounds the unbiased projection first; keep the model's
        // explicit boundary instead of changing the activation's input.
        project_into(
            ctx,
            &normed,
            &block.fc1_w,
            &block.fc1_b,
            &mut mlp_projected,
            gemm_numerics,
        )?;

        let mut gelu = ops::PointwiseArgs::new(
            ops::PointwiseSemantic::BiasActivation,
            &mlp_projected,
            &mut mlp_hidden,
        );
        if fp16 {
            gelu.bias = Some(&block.fc1_b);
            gelu.bias_rounding = true;
        }
        gelu.activation = if gpu_math {
            ops::PointwiseActivation::Gelu
        } else {
            ops::PointwiseActivation::GeluTanhExp2
        };
        ops::pointwise(ctx, gelu)?;

        project_into(
            ctx,
            &mlp_hidden,
            &block.fc2_w,
            &block.fc2_b,
            &mut mlp_out,
            gemm_numerics,
        )?;

        // The fused norm for the next block, or the merger's own norm after
        // the last one, so no separate LayerNorm pass is needed.
        let (next_w, next_b) = weights
            .blocks
            .get(block_index + 1)
            .map(|next| (&next.norm1_w, &next.norm1_b))
            .unwrap_or((&weights.merger_norm_w, &weights.merger_norm_b));
        bias_residual_layer_norm_into(
            ctx,
            fp16.then_some(&block.fc2_b),
            &mlp_out,
            &current,
            next_w,
            next_b,
            &mut spare,
            &mut normed,
            eps,
            norm_numerics,
        )?;
        std::mem::swap(&mut current, &mut spare);
    }

    let merged = normed.reshape(vec![patches / factor, VISION_HIDDEN * factor])?;

    let mut merger_hidden = row_slice(&scratch.merger_hidden, 0, patches / factor)?;
    let mut merger_activated = row_slice(&scratch.merger_activated, 0, patches / factor)?;
    let mut merger_out = merger_out.clone();
    project_into(
        ctx,
        &merged,
        &weights.merger_fc1_w,
        &weights.merger_fc1_b,
        &mut merger_hidden,
        gemm_numerics,
    )?;
    let mut activation = ops::PointwiseArgs::new(
        ops::PointwiseSemantic::BiasActivation,
        &merger_hidden,
        &mut merger_activated,
    );
    if fp16 {
        activation.bias = Some(&weights.merger_fc1_b);
        activation.bias_rounding = true;
    }
    activation.activation = ops::PointwiseActivation::GeluExact;
    ops::pointwise(ctx, activation)?;
    gemm_bias_into(
        ctx,
        &merger_activated,
        &weights.merger_fc2_w,
        &weights.merger_fc2_b,
        &mut merger_out,
        gemm_numerics,
    )?;

    Ok(())
}

/// Validate the input representation before allocation or visual weight upload.
pub(crate) fn validate_input(pixels: &Tensor, grids: &[[u32; 3]]) -> Result<()> {
    prepare(pixels, grids)?;
    if !matches!(pixels.dtype(), DType::F32 | DType::BF16 | DType::F16) {
        return Err(Error::Other(
            "Qwen3.5 pixels must be F32, F16 or BF16".into(),
        ));
    }
    let bytes = pixels.shape().dims()[0]
        .checked_mul(1536)
        .and_then(|n| n.checked_mul(pixels.dtype().size_in_bytes()))
        .ok_or_else(|| Error::Other("Qwen35 pixel extent overflow".into()))?;
    match pixels.device() {
        Device::Cpu => {
            if !matches!(pixels.storage(), apxinf_core::Storage::Cpu(data) if data.len()>=bytes) {
                return Err(Error::Other("Qwen35 pixel storage mismatch".into()));
            }
            let data = &pixels.storage().as_cpu().unwrap()[..bytes];
            let finite = match pixels.dtype() {
                DType::F32 => data
                    .chunks_exact(4)
                    .all(|v| f32::from_ne_bytes(v.try_into().unwrap()).is_finite()),
                DType::F16 => data.chunks_exact(2).all(|v| {
                    half::f16::from_bits(u16::from_ne_bytes(v.try_into().unwrap())).is_finite()
                }),
                DType::BF16 => data.chunks_exact(2).all(|v| {
                    half::bf16::from_bits(u16::from_ne_bytes(v.try_into().unwrap())).is_finite()
                }),
                _ => unreachable!(),
            };
            if !finite {
                return Err(Error::Other("Qwen35 pixels must be finite".into()));
            }
        }
        Device::Cuda(id) => {
            let buffer = CudaBuffer::from_tensor(pixels).map_err(Error::Cuda)?;
            if buffer.len() < bytes || buffer.address().device() != id {
                return Err(Error::Other("Qwen35 pixel storage mismatch".into()));
            }
        }
        other => return Err(Error::UnsupportedDevice(other)),
    }
    Ok(())
}

use super::IMAGE_TOKEN_ID;
fn upload_i32(ctx: &CudaContext, dims: Vec<usize>, values: &[i32]) -> Result<Tensor> {
    transfers::to_cuda(&Tensor::from_i32(dims, values)?, ctx.device_id())
}
pub(crate) fn embed_and_replace(
    ctx: &CudaContext,
    embedding_table: &Tensor,
    token_ids: &[u32],
    visual: &Tensor,
) -> Result<Tensor> {
    let ids: Vec<i32> = token_ids.iter().map(|&value| value as i32).collect();
    let ids = upload_i32(ctx, vec![token_ids.len()], &ids)?;
    let hidden = embedding_table.shape().dims()[1];
    let base = device_tensor(ctx, &[token_ids.len(), hidden], embedding_table.dtype())?;
    ops::embedding_gather(ctx, embedding_table, &ids, &base)?;
    let mut ordinal = 0u32;
    let row_map: Vec<u32> = token_ids
        .iter()
        .map(|&token| {
            if token == IMAGE_TOKEN_ID {
                let current = ordinal;
                ordinal += 1;
                current
            } else {
                u32::MAX
            }
        })
        .collect();
    if ordinal as usize != visual.shape().dims()[0] {
        return Err(Error::Other(format!(
            "qwen35moe image token count {} does not match {} visual rows",
            ordinal,
            visual.shape().dims()[0]
        )));
    }
    let row_map = upload_u32(ctx, &row_map)?;
    let mut output = device_tensor(ctx, &[token_ids.len(), hidden], embedding_table.dtype())?;
    let mut gather = ops::GatherArgs::new(ops::GatherSemantic::ReplaceRows, &base, &mut output);
    gather.replacement = Some(visual);
    gather.row_map = Some(&row_map);
    ops::gather(ctx, gather)?;
    Ok(output)
}
