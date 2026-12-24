//! Native BF16 Qwen3.5 vision tower and image-embedding injection.
//!
//! Ordered still images enter as packed `[patches, 1536]` F32/BF16 plus
//! `grid_thw` with `t = 1`. Each image runs the existing prepared dense FA2
//! tower independently; merged features are concatenated in request order.
//!
//! All per-request tower computation remains on CUDA. One fused kernel
//! interpolates the learned 48x48 position table, applies spatial-merge order,
//! and emits the matching axial IDs on every request. Vision and language
//! computation share the same cuda-new context and stream.

use std::path::Path;

use apxinf_core::{DType, Device, Error, Result, Shape, Tensor};
use apxinf_cuda_new::{ops, transfers, CudaBuffer, CudaContext};

use super::config::*;
use super::vision_weights::VisionWeights;

struct PreparedVision {
    height: usize,
    width: usize,
    total_patches: usize,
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

fn upload_i32(ctx: &CudaContext, dims: Vec<usize>, values: &[i32]) -> Result<Tensor> {
    transfers::to_cuda(&Tensor::from_i32(dims, values)?, ctx.device_id())
}

fn device_tensor(ctx: &CudaContext, dims: &[usize], dtype: DType) -> Result<Tensor> {
    let bytes = dims
        .iter()
        .product::<usize>()
        .checked_mul(dtype.size_in_bytes())
        .ok_or_else(|| Error::Other("qwen38 vision tensor size overflow".into()))?;
    CudaBuffer::alloc(bytes.max(1), ctx.device_id())
        .map_err(Error::Cuda)?
        .as_tensor(Shape::new(dims.to_vec()), dtype)
        .map_err(Error::Cuda)
}

fn dump_vision_stage(stage: &str, tensor: &Tensor) -> Result<()> {
    let Ok(directory) = std::env::var("APXINF_QWEN38_VISION_DUMP_DIR") else {
        return Ok(());
    };
    let directory = Path::new(&directory);
    std::fs::create_dir_all(directory).map_err(|error| {
        Error::Other(format!(
            "create qwen38 vision dump directory {}: {error}",
            directory.display()
        ))
    })?;
    let values = transfers::to_cpu(tensor)?.to_f32_vec()?;
    let bytes: Vec<u8> = values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect();
    // Keep different shapes' evidence during a packed traversal. Repeated
    // identical shapes retain their last observation in this diagnostic hook.
    let dims = tensor
        .shape()
        .dims()
        .iter()
        .map(usize::to_string)
        .collect::<Vec<_>>()
        .join("x");
    let data_path = directory.join(format!("{stage}-{dims}.f32"));
    std::fs::write(&data_path, bytes).map_err(|error| {
        Error::Other(format!(
            "write qwen38 vision stage {}: {error}",
            data_path.display()
        ))
    })?;
    let shape = tensor
        .shape()
        .dims()
        .iter()
        .map(usize::to_string)
        .collect::<Vec<_>>()
        .join(" ");
    let shape_path = directory.join(format!("{stage}-{dims}.shape"));
    std::fs::write(&shape_path, format!("{shape}\n")).map_err(|error| {
        Error::Other(format!(
            "write qwen38 vision stage shape {}: {error}",
            shape_path.display()
        ))
    })?;
    Ok(())
}

pub(crate) fn upload_pixels(ctx: &CudaContext, pixels: &Tensor) -> Result<Tensor> {
    let on_device = if pixels.device() != Device::Cuda(ctx.device_id()) {
        let host = pixels.storage().as_cpu().ok_or_else(|| {
            Error::Other("qwen38 pixels must be on CPU or the model's CUDA device".into())
        })?;
        let bytes = pixels.size_in_bytes();
        let host = host
            .get(..bytes)
            .ok_or(Error::Contract("qwen38 pixel storage is too small"))?;
        let buffer = CudaBuffer::alloc(bytes, ctx.device_id()).map_err(Error::Cuda)?;
        buffer
            .copy_from_host_on(host, ctx.stream())
            .map_err(Error::Cuda)?;
        buffer
            .as_tensor(pixels.shape().clone(), pixels.dtype())
            .map_err(Error::Cuda)?
    } else {
        pixels.clone()
    };
    match on_device.dtype() {
        DType::BF16 => Ok(on_device),
        DType::F32 => {
            let dims = on_device.shape().dims().to_vec();
            let mut out = device_tensor(ctx, &dims, DType::BF16)?;
            ops::quantization(
                ctx,
                ops::QuantizationArgs::new(
                    ops::QuantizationSemantic::CastF32ToBf16,
                    &on_device,
                    &mut out,
                ),
            )?;
            Ok(out)
        }
        dtype => Err(Error::Other(format!(
            "qwen38 image pixel_values must be f32 or bf16, got {dtype}"
        ))),
    }
}

/// One bounded execution profile for an ordered set of independent images.
/// Sessions bind each image's stable scratch and preserve the native single
/// image arithmetic, weight layout and 5120-wide output projection.
pub(crate) struct VisionScratch {
    pub(super) direct: bool,
    patch_offsets: Vec<usize>,
    images: Vec<SingleVisionScratch>,
    pixels: Tensor,
    output: Tensor,
}
impl VisionScratch {
    pub(crate) fn matches_grids(&self, grids: &[[u32; 3]]) -> bool {
        // Height/width are fresh position-kernel arguments, not prepared GEMM
        // or Attention keys. Preserve every independent image's patch count.
        image_offsets(grids).is_ok_and(|offsets| offsets == self.patch_offsets)
    }
    #[cfg(test)]
    pub(crate) fn new(ctx: &CudaContext, grids: &[[u32; 3]]) -> Result<Self> {
        Self::with_output(ctx, grids, None)
    }

    pub(super) fn with_output(
        ctx: &CudaContext,
        grids: &[[u32; 3]],
        destination: Option<&Tensor>,
    ) -> Result<Self> {
        let offsets = image_offsets(grids)?;
        let output = match destination {
            Some(out) => out.clone(),
            None => device_tensor(
                ctx,
                &[*offsets.last().unwrap() / 4, VISION_OUT_HIDDEN],
                DType::BF16,
            )?,
        };
        let images = offsets
            .windows(2)
            .map(|pair| {
                let count = pair[1] - pair[0];
                SingleVisionScratch::new(ctx, count, row_slice(&output, pair[0] / 4, count / 4)?)
            })
            .collect::<Result<Vec<_>>>()?;
        let pixels = device_tensor(ctx, &[*offsets.last().unwrap(), 1536], DType::BF16)?;
        Ok(Self {
            direct: destination.is_some(),
            patch_offsets: offsets,
            images,
            pixels,
            output,
        })
    }
}

/// Validate the legacy tensor input before allocating or publishing a session.
pub(crate) fn validate_pixels(pixel_values: &Tensor, grids: &[[u32; 3]]) -> Result<()> {
    let offsets = image_offsets(grids)?;
    if pixel_values.shape().dims() != [*offsets.last().unwrap(), 1536]
        || !matches!(pixel_values.dtype(), DType::F32 | DType::BF16)
    {
        return Err(Error::Other(
            "qwen38 packed pixel shape or dtype mismatch".into(),
        ));
    }
    Ok(())
}

pub(crate) fn image_offsets(grids: &[[u32; 3]]) -> Result<Vec<usize>> {
    if grids.is_empty() || grids.len() > 16 {
        return Err(Error::Other("qwen38 requires 1..=16 still images".into()));
    }
    let mut offsets = vec![0usize];
    for grid in grids {
        let patches = (grid[1] as usize)
            .checked_mul(grid[2] as usize)
            .filter(|&n| n <= i32::MAX as usize)
            .ok_or_else(|| Error::Other("image grid overflow".into()))?;
        single_image_grid(&[*grid], patches)?;
        offsets.push(
            offsets
                .last()
                .unwrap()
                .checked_add(patches)
                .filter(|&n| n <= i32::MAX as usize)
                .ok_or_else(|| Error::Other("packed image grid overflow".into()))?,
        );
    }
    Ok(offsets)
}

pub(crate) fn row_slice(tensor: &Tensor, start: usize, count: usize) -> Result<Tensor> {
    let width = tensor.shape().dims()[1];
    let bytes = width * tensor.dtype().size_in_bytes();
    CudaBuffer::from_tensor(tensor)
        .map_err(Error::Cuda)?
        .view(start * bytes, count * bytes)
        .map_err(Error::Cuda)?
        .as_tensor(Shape::new(vec![count, width]), tensor.dtype())
        .map_err(Error::Cuda)
}

/// Validate the complete packed input before cache lookup or device work.
pub(crate) fn validate_input(pixels: &Tensor, grids: &[[u32; 3]]) -> Result<()> {
    let patches = *image_offsets(grids)?.last().unwrap();
    if pixels.shape().dims() != [patches, 1536]
        || !matches!(pixels.dtype(), DType::BF16 | DType::F32)
    {
        return Err(Error::Other(
            "qwen38 packed pixels must be BF16/F32 [patches,1536] matching grids".into(),
        ));
    }
    let bytes = patches
        .checked_mul(1536)
        .and_then(|n| n.checked_mul(pixels.dtype().size_in_bytes()))
        .ok_or_else(|| Error::Other("qwen38 packed pixel bytes overflow".into()))?;
    if pixels.device() == Device::Cpu {
        if !matches!(pixels.storage(), apxinf_core::Storage::Cpu(data) if data.len()>=bytes) {
            return Err(Error::Other("qwen38 CPU pixel storage mismatch".into()));
        }
    } else if matches!(pixels.device(), Device::Cuda(_)) {
        let buffer = CudaBuffer::from_tensor(pixels).map_err(Error::Cuda)?;
        if buffer.len() < bytes
            || (buffer.address().device()
                != match pixels.device() {
                    Device::Cuda(id) => id,
                    _ => unreachable!(),
                })
        {
            return Err(Error::Other("qwen38 CUDA pixel storage mismatch".into()));
        }
    } else {
        return Err(Error::UnsupportedDevice(pixels.device()));
    }
    Ok(())
}

pub(crate) fn forward(
    weights: &VisionWeights,
    ctx: &CudaContext,
    scratch: &VisionScratch,
    session: &ops::ExecutionSession,
    prepared: bool,
    pixel_values: &Tensor,
    grids: &[[u32; 3]],
) -> Result<Tensor> {
    let _vision_range = crate::trace::range("qwen38/vision");
    let offsets = image_offsets(grids)?;
    if !scratch.matches_grids(grids)
        || pixel_values.shape().dims() != [*offsets.last().unwrap(), 1536]
        || pixel_values.device() != Device::Cuda(ctx.device_id())
        || pixel_values.dtype() != DType::BF16
    {
        return Err(Error::Other(
            "qwen38 packed pixels or vision profile mismatch".into(),
        ));
    }
    transfers::copy_cuda_to_cuda(ctx, pixel_values, &scratch.pixels)?;
    let pixel_values = &scratch.pixels;
    let run = || {
        for (i, grid) in grids.iter().enumerate() {
            let count = offsets[i + 1] - offsets[i];
            let pixels = row_slice(pixel_values, offsets[i], count)?;
            forward_single(weights, ctx, &scratch.images[i], &pixels, &[*grid])?;
        }
        Ok(scratch.output.clone())
    };
    let output = if prepared {
        ops::with_session(session, run)?
    } else {
        ops::prepare_with_session(session, run)?
    };
    ctx.synchronize().map_err(Error::Cuda)?;
    if let Ok(path) = std::env::var("APXINF_QWEN38_VISION_DUMP") {
        let values = transfers::to_cpu(&output)?.to_f32_vec()?;
        let bytes: Vec<_> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        std::fs::write(path, bytes).map_err(|e| Error::Other(e.to_string()))?;
    }
    Ok(output)
}

fn forward_single(
    weights: &VisionWeights,
    ctx: &CudaContext,
    scratch: &SingleVisionScratch,
    pixel_values: &Tensor,
    grid_thw: &[[u32; 3]],
) -> Result<Tensor> {
    if weights.pos_embed.shape().dims() != [VISION_POSITIONS, VISION_HIDDEN] {
        return Err(Error::Other(
            "qwen38 image position table shape mismatch".into(),
        ));
    }
    let plan = prepare(pixel_values, grid_thw)?;
    {
        let mut pos_embeds = scratch.pos_embeds.clone();
        let mut pos_ids = scratch.pos_ids.clone();
        ops::vision_position(
            ctx,
            ops::VisionPositionArgs {
                table: &weights.pos_embed,
                embeddings: &mut pos_embeds,
                position_ids: &mut pos_ids,
                height: plan.height,
                width: plan.width,
                merge_size: VISION_MERGE,
            },
        )?;
        dump_vision_stage("position_embeddings", &pos_embeds)?;
        forward_device(weights, ctx, scratch, pixel_values, &plan)
    }
}

/// Validate one independent still-image attention span. The outer traversal
/// invokes this once per image; video frames are not admitted by this path.
fn single_image_grid(grid_thw: &[[u32; 3]], total_patches: usize) -> Result<(usize, usize)> {
    let &[t, h, w] = match grid_thw {
        [grid] => grid,
        grids => {
            return Err(Error::Other(format!(
                "qwen38 vision span requires one image, got {} grids",
                grids.len()
            )))
        }
    };
    if t != 1 {
        return Err(Error::Other(format!(
            "qwen38 image input requires grid t = 1, got {t}; video needs per-frame \
             attention segmentation and three-axis positions this path does not build"
        )));
    }
    let (h, w) = (h as usize, w as usize);
    if h == 0 || w == 0 || h % VISION_MERGE != 0 || w % VISION_MERGE != 0 {
        return Err(Error::Other(format!(
            "qwen38 image grid [1, {h}, {w}] is invalid for merge {VISION_MERGE}"
        )));
    }
    let patches = h
        .checked_mul(w)
        .ok_or_else(|| Error::Other("qwen38 image grid is too large".into()))?;
    if patches != total_patches {
        return Err(Error::Other(format!(
            "qwen38 image grid covers {patches} patches but pixel_values has {total_patches}"
        )));
    }
    Ok((h, w))
}

fn prepare(pixel_values: &Tensor, grid_thw: &[[u32; 3]]) -> Result<PreparedVision> {
    let patch_width =
        VISION_CHANNELS * VISION_TEMPORAL_PATCH_SIZE * VISION_PATCH_SIZE * VISION_PATCH_SIZE;
    let dims = pixel_values.shape().dims();
    if grid_thw.is_empty() || dims.len() != 2 || dims[1] != patch_width {
        return Err(Error::Other(format!(
            "qwen38 image pixel_values must be [patches, {patch_width}], got {dims:?}"
        )));
    }

    let total_patches = dims[0];
    let (height, width) = single_image_grid(grid_thw, total_patches)?;
    Ok(PreparedVision {
        height,
        width,
        total_patches,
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
pub(crate) struct SingleVisionScratch {
    patches: usize,
    pos_embeds: Tensor,
    pos_ids: Tensor,
    x: [Tensor; 2],
    normed: Tensor,
    qkv: Tensor,
    query: Tensor,
    key: Tensor,
    value: Tensor,
    attn: Tensor,
    projected: Tensor,
    mlp_hidden: Tensor,
    mlp_out: Tensor,
    merger_hidden: Tensor,
    merger_activated: Tensor,
    merger_out: Tensor,
}

impl SingleVisionScratch {
    pub(crate) fn patches(&self) -> usize {
        self.patches
    }

    fn new(ctx: &CudaContext, patches: usize, merger_out: Tensor) -> Result<Self> {
        let factor = VISION_MERGE * VISION_MERGE;
        if patches == 0 || patches % factor != 0 {
            return Err(Error::Other(format!(
                "qwen38 vision scratch needs a non-zero patch count divisible by {factor}, got {patches}"
            )));
        }
        let merged = patches / factor;
        let rows = [patches, VISION_HIDDEN];
        let heads = [patches, VISION_HEADS, VISION_HEAD_DIM];
        let bf16 = DType::BF16;
        Ok(Self {
            patches,
            pos_embeds: device_tensor(ctx, &rows, bf16)?,
            pos_ids: device_tensor(ctx, &[patches, 2], DType::I32)?,
            x: [
                device_tensor(ctx, &rows, bf16)?,
                device_tensor(ctx, &rows, bf16)?,
            ],
            normed: device_tensor(ctx, &rows, bf16)?,
            qkv: device_tensor(ctx, &[patches, 3 * VISION_HIDDEN], bf16)?,
            query: device_tensor(ctx, &heads, bf16)?,
            key: device_tensor(ctx, &heads, bf16)?,
            value: device_tensor(ctx, &heads, bf16)?,
            // Dense Attention wants a leading batch axis; the rows are identical.
            attn: device_tensor(ctx, &[1, patches, VISION_HEADS, VISION_HEAD_DIM], bf16)?,
            projected: device_tensor(ctx, &rows, bf16)?,
            mlp_hidden: device_tensor(ctx, &[patches, VISION_INTERMEDIATE], bf16)?,
            mlp_out: device_tensor(ctx, &rows, bf16)?,
            merger_hidden: device_tensor(ctx, &[merged, VISION_HIDDEN * factor], bf16)?,
            merger_activated: device_tensor(ctx, &[merged, VISION_HIDDEN * factor], bf16)?,
            merger_out,
        })
    }
}

fn gemm_bias_into(
    ctx: &CudaContext,
    input: &Tensor,
    weight: &Tensor,
    bias: &Tensor,
    out: &mut Tensor,
) -> Result<()> {
    let input_dims = input.shape().dims();
    let weight_dims = weight.shape().dims();
    if input_dims.len() != 2 || weight_dims.len() != 2 || input_dims[1] != weight_dims[0] {
        return Err(Error::Other("qwen38 vision GEMM shape mismatch".into()));
    }
    ops::gemm_bias(
        ctx,
        ops::GemmBiasArgs {
            gemm: ops::GemmArgs::new(input, weight, out),
            bias,
        },
    )
}

fn gemm_bias_gelu_into(
    ctx: &CudaContext,
    input: &Tensor,
    weight: &Tensor,
    bias: &Tensor,
    out: &mut Tensor,
) -> Result<()> {
    let input_dims = input.shape().dims();
    let weight_dims = weight.shape().dims();
    if input_dims.len() != 2 || weight_dims.len() != 2 || input_dims[1] != weight_dims[0] {
        return Err(Error::Other(
            "qwen38 vision GELU GEMM shape mismatch".into(),
        ));
    }
    ops::gemm_bias_gelu(
        ctx,
        ops::GemmBiasGeluArgs {
            gemm: ops::GemmArgs::new(input, weight, out),
            bias,
        },
    )
}

fn layer_norm_into(
    ctx: &CudaContext,
    input: &Tensor,
    weight: &Tensor,
    bias: &Tensor,
    out: &mut Tensor,
    eps: f32,
) -> Result<()> {
    ops::norm::norm(ctx, ops::NormArgs::layer(input, weight, bias, out, eps))
}

#[allow(clippy::too_many_arguments)]
fn bias_residual_layer_norm_into(
    ctx: &CudaContext,
    input: &Tensor,
    residual: &Tensor,
    weight: &Tensor,
    norm_bias: &Tensor,
    hidden: &mut Tensor,
    normalized: &mut Tensor,
    eps: f32,
) -> Result<()> {
    ops::fused_add_norm(
        ctx,
        ops::FusedAddNormArgs {
            input,
            bias: None,
            residual,
            gate: None,
            hidden,
            normalized: Some(normalized),
            kind: ops::NormKind::Layer,
            affine: ops::Affine::Weight {
                weight,
                bias: Some(norm_bias),
                offset: false,
            },
            quantized: None,
            numerics: ops::NormNumerics::Flexible,
            bias_order: ops::BiasOrder::SingleRound,
            eps,
        },
    )
}

fn forward_device(
    weights: &VisionWeights,
    ctx: &CudaContext,
    scratch: &SingleVisionScratch,
    pixel_values: &Tensor,
    prepared: &PreparedVision,
) -> Result<Tensor> {
    let eps = 1e-6f32;
    let patches = prepared.total_patches;
    let factor = VISION_MERGE * VISION_MERGE;
    if scratch.patches != patches {
        return Err(Error::Other(format!(
            "qwen38 vision scratch holds {} patches but this request has {patches}",
            scratch.patches
        )));
    }
    let Some(first) = weights.blocks.first() else {
        return Err(Error::Other("qwen38 vision tower has no blocks".into()));
    };

    // Cloning a Tensor copies its shape and an Arc handle, not device memory,
    // so these alias the scratch buffers at stable addresses. Cloning avoids
    // borrowing several fields of `scratch` mutably at once.
    let batched = [1, patches, VISION_HEADS, VISION_HEAD_DIM];
    let mut current = scratch.x[0].clone();
    let mut spare = scratch.x[1].clone();
    let mut normed = scratch.normed.clone();
    let mut qkv = scratch.qkv.clone();
    let mut query = scratch.query.clone();
    let mut key = scratch.key.clone();
    let mut value = scratch.value.clone();
    let mut attn = scratch.attn.clone();
    let mut projected = scratch.projected.clone();
    let mut mlp_hidden = scratch.mlp_hidden.clone();
    let mut mlp_out = scratch.mlp_out.clone();

    gemm_bias_into(
        ctx,
        pixel_values,
        &weights.patch_w,
        &weights.patch_b,
        &mut current,
    )?;
    dump_vision_stage("patch_projection", &current)?;
    ops::add_into(ctx, &scratch.pos_embeds, &current)?;
    dump_vision_stage("00_patch_position", &current)?;
    layer_norm_into(
        ctx,
        &current,
        &first.norm1_w,
        &first.norm1_b,
        &mut normed,
        eps,
    )?;

    for (block_index, block) in weights.blocks.iter().enumerate() {
        gemm_bias_into(ctx, &normed, &block.qkv_w, &block.qkv_b, &mut qkv)?;
        if block_index == 0 {
            dump_vision_stage("block_00_norm1", &normed)?;
            dump_vision_stage("block_00_qkv", &qkv)?;
        }
        ops::split_qkv_axial_rope(
            ctx,
            ops::AxialRopeArgs {
                qkv: &qkv,
                bias: None,
                positions: &scratch.pos_ids,
                query: &mut query,
                key: &mut key,
                value: &mut value,
                theta: 10_000.0,
                numerics: ops::AxialRopeNumerics::Flexible,
            },
        )?;
        if block_index == 0 {
            dump_vision_stage("block_00_query", &query)?;
            dump_vision_stage("block_00_key", &key)?;
            dump_vision_stage("block_00_value", &value)?;
        }
        // Dense Attention, not `ops::segmented_attention`: a single image is
        // one unsegmented span, and only the dense semantic has FA2 registered
        // as a candidate. The segmented semantic carries one shape-general
        // fallback kernel, which costs 267 ms per block at 2,500 patches
        // against 0.94 ms here for a bitwise-comparable result.
        ops::attention(
            ctx,
            ops::AttentionArgs::new(
                &query.reshape(batched.to_vec())?,
                &key.reshape(batched.to_vec())?,
                &value.reshape(batched.to_vec())?,
                &mut attn,
            ),
        )?;
        if block_index == 0 {
            dump_vision_stage("block_00_attention", &attn)?;
        }
        gemm_bias_into(
            ctx,
            &attn.reshape(vec![patches, VISION_HIDDEN])?,
            &block.proj_w,
            &block.proj_b,
            &mut projected,
        )?;
        // Writes `spare`, reads `current`: the residual add cannot target its
        // own input. `normed` is free here because the QKV GEMM above consumed
        // it, and it becomes this block's norm2 output.
        bias_residual_layer_norm_into(
            ctx,
            &projected,
            &current,
            &block.norm2_w,
            &block.norm2_b,
            &mut spare,
            &mut normed,
            eps,
        )?;
        std::mem::swap(&mut current, &mut spare);

        if block_index == 0 {
            dump_vision_stage("block_00_norm2", &normed)?;
        }
        gemm_bias_gelu_into(ctx, &normed, &block.fc1_w, &block.fc1_b, &mut mlp_hidden)?;
        if block_index == 0 {
            dump_vision_stage("block_00_mlp_activated", &mlp_hidden)?;
        }
        gemm_bias_into(ctx, &mlp_hidden, &block.fc2_w, &block.fc2_b, &mut mlp_out)?;
        // The fused norm for the next block, or the merger's own norm after
        // the last one, so no separate LayerNorm pass is needed.
        let (next_w, next_b) = weights
            .blocks
            .get(block_index + 1)
            .map(|next| (&next.norm1_w, &next.norm1_b))
            .unwrap_or((&weights.merger_norm_w, &weights.merger_norm_b));
        bias_residual_layer_norm_into(
            ctx,
            &mlp_out,
            &current,
            next_w,
            next_b,
            &mut spare,
            &mut normed,
            eps,
        )?;
        std::mem::swap(&mut current, &mut spare);
        dump_vision_stage(&format!("block_{block_index:02}_output"), &current)?;
    }

    let merged = normed.reshape(vec![patches / factor, VISION_HIDDEN * factor])?;
    dump_vision_stage("merger_norm", &merged)?;
    let mut merger_hidden = scratch.merger_hidden.clone();
    let mut merger_activated = scratch.merger_activated.clone();
    let mut merger_out = scratch.merger_out.clone();
    gemm_bias_into(
        ctx,
        &merged,
        &weights.merger_fc1_w,
        &weights.merger_fc1_b,
        &mut merger_hidden,
    )?;
    let mut activation = ops::PointwiseArgs::new(
        ops::PointwiseSemantic::BiasActivation,
        &merger_hidden,
        &mut merger_activated,
    );
    activation.activation = ops::PointwiseActivation::GeluExact;
    ops::pointwise(ctx, activation)?;
    gemm_bias_into(
        ctx,
        &merger_activated,
        &weights.merger_fc2_w,
        &weights.merger_fc2_b,
        &mut merger_out,
    )?;
    dump_vision_stage("merger_output", &merger_out)?;
    Ok(merger_out)
}

/// Replace image-token embedding rows with visual features. The replacement
/// is assignment (`masked_scatter` in Transformers), not residual addition.
pub(crate) fn embed_and_replace(
    ctx: &CudaContext,
    embedding_table: &Tensor,
    token_ids: &[u32],
    visual: &Tensor,
) -> Result<Tensor> {
    let ids: Vec<i32> = token_ids.iter().map(|&value| value as i32).collect();
    let ids = upload_i32(ctx, vec![token_ids.len()], &ids)?;
    let hidden = embedding_table.shape().dims()[1];
    let base = device_tensor(ctx, &[token_ids.len(), hidden], DType::BF16)?;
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
            "qwen38 image token count {} does not match {} visual rows",
            ordinal,
            visual.shape().dims()[0]
        )));
    }
    let row_map = upload_u32(ctx, &row_map)?;
    let mut output = device_tensor(ctx, &[token_ids.len(), hidden], DType::BF16)?;
    let mut gather = ops::GatherArgs::new(ops::GatherSemantic::ReplaceRows, &base, &mut output);
    gather.replacement = Some(visual);
    gather.row_map = Some(&row_map);
    ops::gather(ctx, gather)?;
    Ok(output)
}

/// Qwen3.5 three-axis language positions for an image-only multimodal prompt.
pub(crate) fn rope_positions(token_ids: &[u32], grid_thw: &[[u32; 3]]) -> Result<Vec<[u32; 3]>> {
    let mut positions = Vec::with_capacity(token_ids.len());
    let mut current = 0u32;
    let mut grid_index = 0usize;
    let mut index = 0usize;
    while index < token_ids.len() {
        if token_ids[index] != IMAGE_TOKEN_ID {
            positions.push([current; 3]);
            current += 1;
            index += 1;
            continue;
        }
        let &[t, h, w] = grid_thw.get(grid_index).ok_or_else(|| {
            Error::Other("qwen38 image prompt has more image groups than grids".into())
        })?;
        grid_index += 1;
        if h % VISION_MERGE as u32 != 0 || w % VISION_MERGE as u32 != 0 {
            return Err(Error::Other(
                "qwen38 image grid is not merge-aligned".into(),
            ));
        }
        let merged_h = h / VISION_MERGE as u32;
        let merged_w = w / VISION_MERGE as u32;
        let image_tokens = t as usize * merged_h as usize * merged_w as usize;
        if index + image_tokens > token_ids.len()
            || token_ids[index..index + image_tokens]
                .iter()
                .any(|&token| token != IMAGE_TOKEN_ID)
        {
            return Err(Error::Other(format!(
                "qwen38 image placeholder group at token {index} does not contain {image_tokens} tokens"
            )));
        }
        for temporal in 0..t {
            for row in 0..merged_h {
                for column in 0..merged_w {
                    positions.push([current + temporal, current + row, current + column]);
                }
            }
        }
        current += merged_h.max(merged_w);
        index += image_tokens;
    }
    if grid_index != grid_thw.len() {
        return Err(Error::Other(format!(
            "qwen38 image prompt used {grid_index} grids but received {}",
            grid_thw.len()
        )));
    }
    Ok(positions)
}

/// Visual-only checkpoint reader shared by ignored device regressions.
#[cfg(test)]
pub(crate) fn test_weights(ctx: &CudaContext) -> Result<VisionWeights> {
    use apxinf_loader::{safetensors, MappedFile};
    use std::collections::HashMap;
    let checkpoint = std::path::PathBuf::from(std::env::var("APXINF_QWEN38_MODEL").unwrap());
    let mut tensors = HashMap::new();
    // Read only the visual tensors from existing shards, never a full host
    // copy of the language weights or a second checkpoint on disk.
    for file in safetensors::safetensors_files(&checkpoint).map_err(Error::Other)? {
        let mapped = MappedFile::open(&file).map_err(Error::Other)?;
        let raw = mapped.as_ref();
        let header_len = u64::from_le_bytes(raw[..8].try_into().unwrap()) as usize;
        let header: serde_json::Value = serde_json::from_slice(&raw[8..8 + header_len]).unwrap();
        for (name, meta) in header.as_object().unwrap() {
            if !name.starts_with("model.visual.") {
                continue;
            }
            assert_eq!(meta["dtype"], "BF16");
            let shape: Vec<usize> = serde_json::from_value(meta["shape"].clone()).unwrap();
            let begin = 8 + header_len + meta["data_offsets"][0].as_u64().unwrap() as usize;
            let end = 8 + header_len + meta["data_offsets"][1].as_u64().unwrap() as usize;
            tensors.insert(
                name.clone(),
                Tensor::from_raw(
                    Shape::new(shape),
                    DType::BF16,
                    Device::Cpu,
                    raw[begin..end].to_vec(),
                )?,
            );
        }
    }
    VisionWeights::load(&tensors, ctx)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ordered_images_require_independent_valid_still_grids() {
        assert_eq!(
            image_offsets(&[[1, 2, 2], [1, 2, 4]]).unwrap(),
            vec![0, 4, 12]
        );
        assert!(image_offsets(&[[2, 2, 2]]).is_err());
        assert!(image_offsets(&[[1, 3, 2]]).is_err());
        assert!(image_offsets(&[]).is_err());
        assert!(image_offsets(&[[1, 2, 2]; 17]).is_err());
    }

    #[test]
    #[ignore = "requires CUDA, the real 27B checkpoint and prepared recipes"]
    fn packed_images_equal_independent_prepared_visual_encoding() -> Result<()> {
        let checkpoint = std::path::PathBuf::from(std::env::var("APXINF_QWEN38_MODEL").unwrap());
        let ctx = CudaContext::new(0).map_err(Error::Cuda)?;
        let weights = test_weights(&ctx)?;
        let mut cases = Vec::new();
        for grids in [vec![[1, 16, 16], [1, 16, 24]], vec![[1, 2, 2], [1, 2, 4]]] {
            let count = *image_offsets(&grids)?.last().unwrap();
            let values: Vec<half::bf16> = (0..count * 1536)
                .map(|i| half::bf16::from_f32(((i * 17 % 251) as f32 - 125.) / 127.))
                .collect();
            cases.push((format!("patches{count}"), grids, values));
        }
        // Optional fixed local inputs, e.g. original BLINK JPEG pairs. Model
        // preprocessing is unchanged; no data or checkpoint is downloaded here.
        if let Ok(manifest) = std::env::var("APXINF_VISION_REFERENCE_IMAGES") {
            let paths: Vec<String> = serde_json::from_slice(
                &std::fs::read(manifest).map_err(|e| Error::Other(e.to_string()))?,
            )
            .map_err(|e| Error::Other(e.to_string()))?;
            assert!(!paths.is_empty() && paths.len() % 2 == 0);
            let contract = apxinf_model_api::vision_preprocess::VisionContract::from_dir(
                &checkpoint,
                "qwen38",
                16,
                DType::BF16,
            )?;
            for (i, pair) in paths.chunks_exact(2).enumerate() {
                let images = pair
                    .iter()
                    .map(|path| {
                        let rgb = image::open(path).unwrap().into_rgb8();
                        apxinf_model_api::vision_preprocess::DecodedImage {
                            width: rgb.width() as usize,
                            height: rgb.height() as usize,
                            rgb: rgb.into_raw(),
                        }
                    })
                    .collect::<Vec<_>>();
                let input = contract.prepare(&[contract.image_token_id; 2], &images, 8192)?;
                cases.push((
                    format!("image-pair-{i}"),
                    input.grid,
                    input.pixels.as_bf16()?.to_vec(),
                ));
            }
        }
        for (name, grids, values) in cases {
            let offsets = image_offsets(&grids)?;
            let count = *offsets.last().unwrap();
            let pixels = Tensor::from_bf16(vec![count, 1536], &values)?;
            let pixels = upload_pixels(&ctx, &pixels)?;
            let scratch = VisionScratch::new(&ctx, &grids)?;
            let session = ops::ExecutionSession::with_capacity(64 * 1024 * 1024, ctx.device_id())?;
            let all = forward(&weights, &ctx, &scratch, &session, false, &pixels, &grids)?;
            let expected = transfers::to_cpu(&all)?.to_f32_vec()?;
            if let Ok(directory) = std::env::var("APXINF_VISION_EVIDENCE_DIR") {
                let dir = std::path::Path::new(&directory);
                std::fs::create_dir_all(dir).map_err(|e| Error::Other(e.to_string()))?;
                let input: Vec<_> = values
                    .iter()
                    .flat_map(|v| v.to_bits().to_le_bytes())
                    .collect();
                let output: Vec<_> = expected.iter().flat_map(|v| v.to_le_bytes()).collect();
                std::fs::write(dir.join(format!("{name}-input.bf16")), input).unwrap();
                std::fs::write(dir.join(format!("{name}-native.f32")), output).unwrap();
                std::fs::write(dir.join(format!("{name}-metadata.json")), serde_json::to_vec(&serde_json::json!({"grids":grids,"shape":[count,1536],"output_shape":[count/4,VISION_OUT_HIDDEN]})).unwrap()).unwrap();
            }
            let mut independent = Vec::new();
            for i in 0..grids.len() {
                let single = VisionScratch::new(&ctx, &grids[i..i + 1])?;
                let session =
                    ops::ExecutionSession::with_capacity(64 * 1024 * 1024, ctx.device_id())?;
                let view = row_slice(&pixels, offsets[i], offsets[i + 1] - offsets[i])?;
                let output = forward(
                    &weights,
                    &ctx,
                    &single,
                    &session,
                    false,
                    &view,
                    &grids[i..i + 1],
                )?;
                independent.extend(transfers::to_cpu(&output)?.to_f32_vec()?);
            }
            assert!(
                expected == independent,
                "{name}: multiple-image encoding changed single-image numerics"
            );
            assert!(expected.iter().all(|v| v.is_finite()));
            // Rebind request-owned pixels to a different address, replay the
            // prepared profile, and retain input/output ownership across calls.
            let host = Tensor::from_bf16(vec![count, 1536], &values)?;
            let rebound = upload_pixels(&ctx, &host)?;
            let replay = forward(&weights, &ctx, &scratch, &session, true, &rebound, &grids)?;
            assert!(
                transfers::to_cpu(&replay)?.to_f32_vec()? == expected,
                "{name}: prepared replay changed output"
            );
            assert_eq!(host.as_bf16()?, values);
            let transposed: Vec<_> = grids.iter().map(|&[t, h, w]| [t, w, h]).collect();
            assert!(scratch.matches_grids(&transposed));
            if grids[0][1] * grids[0][2] != grids[1][1] * grids[1][2] {
                assert!(
                    !scratch.matches_grids(&[grids[1], grids[0]]),
                    "equal total patches must not fuse image profiles"
                );
            }
            let reused = forward(
                &weights,
                &ctx,
                &scratch,
                &session,
                true,
                &pixels,
                &transposed,
            )?;
            let reused = transfers::to_cpu(&reused)?.to_f32_vec()?;
            let fresh_scratch = VisionScratch::new(&ctx, &transposed)?;
            let fresh_session =
                ops::ExecutionSession::with_capacity(64 * 1024 * 1024, ctx.device_id())?;
            let fresh = forward(
                &weights,
                &ctx,
                &fresh_scratch,
                &fresh_session,
                false,
                &pixels,
                &transposed,
            )?;
            assert_eq!(
                reused,
                transfers::to_cpu(&fresh)?.to_f32_vec()?,
                "{name}: transpose reused stale position geometry"
            );
            let mut reversed_values = values[offsets[1] * 1536..].to_vec();
            reversed_values.extend_from_slice(&values[..offsets[1] * 1536]);
            let reversed_pixels = upload_pixels(
                &ctx,
                &Tensor::from_bf16(vec![count, 1536], &reversed_values)?,
            )?;
            let reversed_grids = [grids[1], grids[0]];
            let reversed_scratch = VisionScratch::new(&ctx, &reversed_grids)?;
            let reversed_session =
                ops::ExecutionSession::with_capacity(64 * 1024 * 1024, ctx.device_id())?;
            let reversed = forward(
                &weights,
                &ctx,
                &reversed_scratch,
                &reversed_session,
                false,
                &reversed_pixels,
                &reversed_grids,
            )?;
            let split = offsets[1] / 4 * VISION_OUT_HIDDEN;
            let reversed_expected: Vec<_> = expected[split..]
                .iter()
                .chain(&expected[..split])
                .copied()
                .collect();
            assert!(
                transfers::to_cpu(&reversed)?.to_f32_vec()? == reversed_expected,
                "{name}: image reversal changed independent output"
            );
            println!(
                "vision_multi_exact {}",
                serde_json::json!({"grids":grids,"patches":count,"out_hidden":VISION_OUT_HIDDEN,"elements":expected.len()})
            );
        }
        Ok(())
    }

    #[test]
    fn image_positions_match_qwen35_group_semantics() {
        let tokens = [
            7,
            IMAGE_TOKEN_ID,
            IMAGE_TOKEN_ID,
            IMAGE_TOKEN_ID,
            IMAGE_TOKEN_ID,
            8,
        ];
        let positions = rope_positions(&tokens, &[[1, 4, 4]]).unwrap();
        assert_eq!(
            positions,
            vec![
                [0, 0, 0],
                [1, 1, 1],
                [1, 1, 2],
                [1, 2, 1],
                [1, 2, 2],
                [3, 3, 3],
            ]
        );
    }

    #[test]
    fn image_positions_reject_placeholder_mismatch() {
        let error = rope_positions(&[IMAGE_TOKEN_ID], &[[1, 4, 4]])
            .err()
            .expect("one placeholder cannot represent four merged image tokens");
        assert!(error.to_string().contains("does not contain 4"));
    }

    #[test]
    fn single_image_grid_accepts_one_merge_aligned_frame() {
        assert_eq!(single_image_grid(&[[1, 4, 6]], 24).unwrap(), (4, 6));
    }

    #[test]
    fn single_image_grid_rejects_multiple_images() {
        let error = single_image_grid(&[[1, 4, 4], [1, 4, 4]], 32)
            .err()
            .expect("dense Attention would fuse two images into one span");
        assert!(error.to_string().contains("span requires one image"));
    }

    #[test]
    fn single_image_grid_rejects_a_temporal_grid() {
        let error = single_image_grid(&[[2, 4, 4]], 32)
            .err()
            .expect("a video's t > 1 needs per-frame segmentation");
        assert!(error.to_string().contains("grid t = 1"));
    }

    #[test]
    fn single_image_grid_rejects_merge_misalignment_and_patch_mismatch() {
        assert!(single_image_grid(&[[1, 5, 4]], 20)
            .err()
            .expect("odd height breaks the merger reshape")
            .to_string()
            .contains("invalid for merge"));
        assert!(single_image_grid(&[[1, 4, 4]], 15)
            .err()
            .expect("grid must cover exactly the supplied patches")
            .to_string()
            .contains("but pixel_values has 15"));
    }
}
