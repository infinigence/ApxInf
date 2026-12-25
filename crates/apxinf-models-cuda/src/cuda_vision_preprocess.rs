//! CUDA canonicalization for the checkpoint's BF16 temporal2/merge2 input.
//! Policy and token admission remain shared with the CPU oracle. The backend
//! owns uint8 bicubic resize; a checkpoint-derived LUT preserves FP32 normalize
//! then BF16-rounding without changing arithmetic or the image pixel budget.
use apxinf_model_api::vision_preprocess::{DecodedImage, PreparedVision, VisionContract};
use apxinf_core::{DType, Error, Result, Shape};
use apxinf_cuda_new::{ops, CudaBuffer, CudaContext};
use ops::pillow_bicubic::{PillowBicubicRgbPlan, RgbBicubicNumerics, RgbResizeFrame};
use ops::preprocess as prep;

#[derive(Default)]
pub struct CudaVisionPreprocessor {
    // One shape profile, replaced only outside capture after prior completion.
    resize: Option<PillowBicubicRgbPlan>,
}
impl CudaVisionPreprocessor {
    /// Prepare outside CUDA Graph capture. Uploads complete before returning;
    /// returned patches are request-owned and remain valid across profile changes.
    pub fn prepare(
        &mut self,
        ctx: &CudaContext,
        contract: &VisionContract,
        tokens: &[u32],
        images: &[DecodedImage],
        max_prompt_tokens: usize,
    ) -> Result<PreparedVision> {
        if (
            contract.patch_size,
            contract.temporal_patch_size,
            contract.spatial_merge_size,
            contract.pixel_dtype,
        ) != (16, 2, 2, DType::BF16)
        {
            return Err(Error::Other(
                "CUDA vision preprocessing requires BF16 patch16/temporal2/merge2".into(),
            ));
        }
        let means = contract
            .image_mean
            .map(|x| (x / contract.rescale_factor) as f32);
        let stds = contract
            .image_std
            .map(|x| (x / contract.rescale_factor) as f32);
        // LookupTable's backend contract shares one LUT across channels. Use it
        // only for equal RGB normalization constants, which this checkpoint has.
        if !contract.rescale_factor.is_finite()
            || contract.rescale_factor <= 0.0
            || means.iter().any(|v| !v.is_finite())
            || stds.iter().any(|v| !v.is_finite() || *v <= 0.0)
            || means[1..] != [means[0]; 2]
            || stds[1..] != [stds[0]; 2]
        {
            return Err(Error::Other(
                "CUDA vision LUT requires equal RGB mean/std".into(),
            ));
        }
        let (tokens, grid) = contract.plan(tokens, images, max_prompt_tokens)?;
        let extent = |n: usize| {
            u32::try_from(n).map_err(|_| Error::Other("image dimension exceeds u32".into()))
        };
        let frames = images
            .iter()
            .zip(&grid)
            .map(|(image, g)| {
                let w = g[2]
                    .checked_mul(16)
                    .ok_or_else(|| Error::Other("resized image width overflow".into()))?;
                let h = g[1]
                    .checked_mul(16)
                    .ok_or_else(|| Error::Other("resized image height overflow".into()))?;
                Ok(RgbResizeFrame {
                    source_width: extent(image.width)?,
                    source_height: extent(image.height)?,
                    stage_width: w,
                    stage_height: h,
                    final_width: w,
                    final_height: h,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        if self
            .resize
            .as_ref()
            .is_none_or(|p| p.frames() != frames || p.raw().device() != ctx.device_id())
        {
            self.resize = Some(PillowBicubicRgbPlan::new_with_numerics(
                ctx,
                &frames,
                RgbBicubicNumerics::TorchUint8,
            )?);
        }
        let resize = self.resize.as_ref().unwrap();
        let mut offset = 0;
        for image in images {
            resize
                .raw()
                .view(offset, image.rgb.len())
                .map_err(Error::Cuda)?
                .copy_from_host_on(&image.rgb, ctx.stream())
                .map_err(Error::Cuda)?;
            offset += image.rgb.len();
        }
        resize.run(ctx)?;
        let bytes: Vec<u8> = (0..256)
            .flat_map(|v| {
                half::bf16::from_f32((v as f32 - means[0]) / stds[0])
                    .to_bits()
                    .to_ne_bytes()
            })
            .collect();
        let lut = CudaBuffer::alloc(512, ctx.device_id()).map_err(Error::Cuda)?;
        lut.copy_from_host_on(&bytes, ctx.stream())
            .map_err(Error::Cuda)?;
        let rows: usize = grid.iter().map(|g| g[1] as usize * g[2] as usize).sum();
        // Request-owned patches outlive reuse of the resize scratch.
        let pixels = CudaBuffer::alloc(rows * 1536 * 2, ctx.device_id())
            .map_err(Error::Cuda)?
            .as_tensor(Shape::new(vec![rows, 1536]), DType::BF16)
            .map_err(Error::Cuda)?;
        let frames: Vec<_> = grid
            .iter()
            .map(|g| prep::RgbRectFrame {
                grid_h: g[1] as usize,
                grid_w: g[2] as usize,
            })
            .collect();
        prep::preprocess(
            ctx,
            prep::PreprocessArgs {
                images: resize.final_rgb(),
                patches: &pixels,
                lookup_table: Some(&lut),
                spec: prep::PreprocessSpec {
                    layout: prep::ImageLayout::Nhwc,
                    geometry: prep::PatchGeometry::RectangularFrames {
                        frames: &frames,
                        patch_size: 16,
                        temporal_patch_size: 2,
                        merge_size: 2,
                    },
                    normalization: prep::PatchNormalization::LookupTable,
                },
            },
        )?;
        ctx.synchronize().map_err(Error::Cuda)?;
        Ok(PreparedVision {
            tokens,
            pixels,
            grid,
        })
    }
}
