//! Qwen3.5/3.6-35B-A3B vision execution and per-image feature reuse.
//!
//! Checkpoint/device identity is implicit in this loaded instance. Keys describe
//! canonical pixels, not URLs: preprocessing changes must cause a miss.

#[cfg(test)]
use apxinf_core::Shape;
use apxinf_core::{DType, Device, Error, Result, Tensor};
use apxinf_cuda_new::{ops, transfers, CudaBuffer, CudaContext};

use super::vision_config::VISION_OUT_HIDDEN;
use super::{vision, vision_input::VisionConfig, vision_weights::VisionWeights};
use crate::bounded_cache::{BoundedLruCache, CacheInfo, CacheLimits};
use crate::cuda_encoder_cache::{self, ImageKey};
use apxinf_cuda_new::PreparedPhase;
use std::{collections::HashMap, sync::Arc};

const SESSION_ARENA: usize = 64 * 1024 * 1024;
pub const DEFAULT_ENCODER_CACHE_LIMITS: CacheLimits = CacheLimits {
    max_entries: 64,
    max_bytes: 128 * 1024 * 1024,
};

/// Lifetime counters and current retained feature bytes; scratch and reusable
/// assembly buffers are excluded from the retained-cache budget.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct EncoderCacheInfo {
    pub cache: CacheInfo,
    pub encoded_images: u64,
    pub prepared_profiles: u64,
    pub graph_replays: u64,
}

// Destroy the graph before the stable input/activation allocations it binds.
struct VisionProfile {
    phase: PreparedPhase,
    scratch: vision::VisionScratch,
}

/// A standalone visual component; this does not register a35B language model.
/// The encoder owns one reusable output allocation, separate from the cache.
pub struct Qwen35VisionEncoder {
    session: Option<VisionProfile>,
    output: cuda_encoder_cache::EncoderOutput,
    cache: BoundedLruCache<ImageKey, Tensor>,
    weights: VisionWeights,
    encoded_images: u64,
    prepared_profiles: u64,
    graph_replays: u64,
    // Streams/handles outlive graph executions, weights and cached buffers.
    ctx: Arc<CudaContext>,
    #[cfg(test)]
    pub(super) simulate_cache_copy_oom: bool,
}

impl Qwen35VisionEncoder {
    /// Upload the visual tensor map once, sharing a caller-owned CUDA context.
    /// Tensor names/shapes and the checkpoint vision config are validated first.
    pub fn from_visual_tensors(
        ctx: Arc<CudaContext>,
        config: &VisionConfig,
        tensors: &HashMap<String, Tensor>,
        limits: CacheLimits,
    ) -> Result<Self> {
        let convolution = apxinf_cuda_new::ops::patch_conv3d_available(&ctx);
        Self::build(ctx, config, tensors, limits, convolution)
    }

    /// The scalar decoder requires ordered BF16 projection, staged attention
    /// and Welford4 normalization together to preserve greedy token identity.
    pub(crate) fn for_scalar(
        ctx: Arc<CudaContext>,
        config: &VisionConfig,
        tensors: &HashMap<String, Tensor>,
        budget: usize,
    ) -> Result<Self> {
        let limits = CacheLimits {
            max_bytes: budget,
            ..DEFAULT_ENCODER_CACHE_LIMITS
        };
        Self::build(ctx, config, tensors, limits, false)
    }

    fn build(
        ctx: Arc<CudaContext>,
        config: &VisionConfig,
        tensors: &HashMap<String, Tensor>,
        limits: CacheLimits,
        convolution: bool,
    ) -> Result<Self> {
        config.validate()?;
        let weights = VisionWeights::load(tensors, &ctx, convolution)?;
        ctx.synchronize().map_err(Error::Cuda)?;
        Ok(Self {
            ctx,
            weights,
            session: None,
            output: Default::default(),
            cache: BoundedLruCache::new(limits),
            encoded_images: 0,
            prepared_profiles: 0,
            graph_replays: 0,
            #[cfg(test)]
            simulate_cache_copy_oom: false,
        })
    }

    pub fn cache_info(&self) -> EncoderCacheInfo {
        EncoderCacheInfo {
            cache: self.cache.info(),
            encoded_images: self.encoded_images,
            prepared_profiles: self.prepared_profiles,
            graph_replays: self.graph_replays,
        }
    }

    pub fn set_cache_limits(&mut self, limits: CacheLimits) -> Result<()> {
        self.ctx.synchronize().map_err(Error::Cuda)?;
        self.cache.set_limits(limits);
        Ok(())
    }

    pub fn clear_cache(&mut self) -> Result<()> {
        self.ctx.synchronize().map_err(Error::Cuda)?;
        self.cache.clear();
        Ok(())
    }

    #[cfg(test)]
    pub(super) fn session_for_test(&self) -> (&vision::VisionScratch, &PreparedPhase) {
        let profile = self.session.as_ref().unwrap();
        (&profile.scratch, &profile.phase)
    }
    #[cfg(test)]
    pub(super) fn weights_for_test(&self) -> &VisionWeights {
        &self.weights
    }

    fn run(
        &mut self,
        ctx: &CudaContext,
        pixels: &Tensor,
        grids: &[[u32; 3]],
        destination: Option<&Tensor>,
    ) -> Result<Tensor> {
        let pixels = vision::upload_pixels(ctx, pixels)?;
        let reuse = self.session.as_ref().is_some_and(|profile| {
            profile.scratch.matches_grids(grids) && profile.scratch.direct == destination.is_some()
        });
        if !reuse {
            ctx.synchronize().map_err(Error::Cuda)?;
            self.session = None;
            let scratch = vision::VisionScratch::new(ctx, grids, &self.weights, destination)?;
            vision::stage(ctx, &scratch, &pixels)?;
            let session = ops::ExecutionSession::with_capacity(SESSION_ARENA, ctx.device_id())?;
            let phase = PreparedPhase::prepare_and_capture(ctx, session, || {
                vision::traverse(&self.weights, ctx, &scratch, grids)
            })?;
            // Preparation already computes the first result. Capture records
            // the traversal without executing it; avoid encoding it twice.
            self.session = Some(VisionProfile { phase, scratch });
            self.prepared_profiles = self.prepared_profiles.saturating_add(1);
        } else {
            let profile = self.session.as_ref().unwrap();
            vision::stage(ctx, &profile.scratch, &pixels)?;
            profile.phase.replay()?;
            self.graph_replays = self.graph_replays.saturating_add(1);
        }
        ctx.synchronize().map_err(Error::Cuda)?;
        self.encoded_images = self.encoded_images.saturating_add(grids.len() as u64);
        Ok(vision::output(&self.session.as_ref().unwrap().scratch))
    }

    /// Encode ordered canonical BF16/F32 patches, reusing old image features.
    /// The next encode can overwrite this view. Finish using it first, including
    /// work on other streams. To keep a result, copy its data before the next
    /// call. Cloning a GPU Tensor only shares its storage.
    pub fn encode(&mut self, pixels: &Tensor, grids: &[[u32; 3]]) -> Result<&Tensor> {
        let ctx = self.ctx.clone();
        self.encode_inner(&ctx, pixels, grids)?;
        Ok(self.output.get())
    }

    fn encode_inner(
        &mut self,
        ctx: &CudaContext,
        pixels: &Tensor,
        grids: &[[u32; 3]],
    ) -> Result<()> {
        vision::validate_input(pixels, grids)?;
        if pixels.device() != Device::Cpu && pixels.device() != Device::Cuda(ctx.device_id()) {
            return Err(Error::Other(
                "cuda_qwen35moe image pixels belong to a different CUDA device".into(),
            ));
        }
        let offsets = image_offsets(grids)?;
        let rows = *offsets.last().unwrap() / 4;
        // Reject non-finite device inputs before changing the output or its graph.
        let keys = if self.cache.enabled() {
            Some(cuda_encoder_cache::image_keys(
                ctx, pixels, grids, &offsets, true,
            )?)
        } else {
            cuda_encoder_cache::validate_cuda_pixels_finite(ctx, pixels)?;
            None
        };
        // A full-batch profile binds the output address. Retire it before growth.
        if self.output.needs_growth(rows, VISION_OUT_HIDDEN)
            && self.session.as_ref().is_some_and(|p| p.scratch.direct)
        {
            ctx.synchronize().map_err(Error::Cuda)?;
            self.session = None;
        }
        let result = self.output.reserve(ctx, rows, VISION_OUT_HIDDEN)?;
        let Some(keys) = keys else {
            self.run(ctx, pixels, grids, Some(&result))?;
            return Ok(());
        };
        let mut features: Vec<Option<Tensor>> = keys
            .iter()
            .map(|key| self.cache.get(key).cloned())
            .collect();
        if features.iter().all(Option::is_none) {
            // Preserve the parent's packed traversal on a cold request.
            let output = self.run(ctx, pixels, grids, Some(&result))?;
            for (i, key) in keys.into_iter().enumerate() {
                let feature =
                    vision::row_slice(&output, offsets[i] / 4, (offsets[i + 1] - offsets[i]) / 4)?;
                self.admit(ctx, key, &feature)?;
            }
            return Ok(());
        }
        let mut missing = Vec::new();
        for i in 0..keys.len() {
            if features[i].is_none() && !missing.iter().any(|&j| keys[j] == keys[i]) {
                missing.push(i);
            }
        }
        if !missing.is_empty() {
            let miss_grids: Vec<_> = missing.iter().map(|&i| grids[i]).collect();
            let miss_offsets = image_offsets(&miss_grids)?;
            let packed =
                cuda_encoder_cache::pack_misses(ctx, pixels, &offsets, &missing, &miss_offsets)?;
            let output = self.run(ctx, &packed, &miss_grids, None)?;
            for (j, &i) in missing.iter().enumerate() {
                let feature = vision::row_slice(
                    &output,
                    miss_offsets[j] / 4,
                    (miss_offsets[j + 1] - miss_offsets[j]) / 4,
                )?;
                for k in 0..keys.len() {
                    if keys[k] == keys[i] {
                        features[k] = Some(feature.clone());
                    }
                }
                self.admit(ctx, keys[i].clone(), &feature)?;
            }
        }
        for (i, feature) in features.iter().enumerate() {
            transfers::copy_cuda_to_cuda(
                ctx,
                feature.as_ref().unwrap(),
                &vision::row_slice(&result, offsets[i] / 4, (offsets[i + 1] - offsets[i]) / 4)?,
            )?;
        }
        // Hit handles remain alive through assembly, including entries evicted
        // while admitting misses; never expose a dangling view into old scratch.
        ctx.synchronize().map_err(Error::Cuda)?;
        Ok(())
    }

    fn admit(&mut self, ctx: &CudaContext, key: ImageKey, source: &Tensor) -> Result<()> {
        let bytes = source.shape().numel() * source.dtype().size_in_bytes();
        #[cfg(test)]
        let simulate_oom = self.simulate_cache_copy_oom;
        self.cache.try_insert_with(key, bytes, || {
            #[cfg(test)]
            if simulate_oom {
                return Ok(None);
            }
            let Some(buffer) =
                CudaBuffer::try_alloc(bytes, ctx.device_id()).map_err(Error::Cuda)?
            else {
                return Ok(None);
            };
            let owned = buffer
                .as_tensor(source.shape().clone(), DType::BF16)
                .map_err(Error::Cuda)?;
            transfers::copy_cuda_to_cuda(ctx, source, &owned)?;
            ctx.synchronize().map_err(Error::Cuda)?;
            Ok::<_, Error>(Some(owned))
        })?;
        Ok(())
    }
}

#[cfg(test)]
fn image_keys(pixels: &Tensor, grids: &[[u32; 3]]) -> Result<Vec<ImageKey>> {
    vision::validate_input(pixels, grids)?;
    Ok(cuda_encoder_cache::cpu_image_keys(
        pixels,
        grids,
        &image_offsets(grids)?,
    ))
}

fn image_offsets(grids: &[[u32; 3]]) -> Result<Vec<usize>> {
    Ok(super::vision_input::image_patch_offsets(grids)?
        .into_iter()
        .map(|n| n as usize)
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn finite_validation_and_identity_use_only_logical_cpu_pixels() -> Result<()> {
        let tight = Tensor::from_bf16(vec![4, 1536], &vec![half::bf16::ZERO; 4 * 1536])?;
        let mut bytes = tight.storage().as_cpu().unwrap().to_vec();
        bytes.extend_from_slice(&half::bf16::NAN.to_bits().to_ne_bytes());
        let spare = Tensor::from_raw_parts(
            tight.shape().clone(),
            DType::BF16,
            Device::Cpu,
            apxinf_core::Storage::cpu_from_bytes(bytes),
        );
        assert_eq!(
            image_keys(&tight, &[[1, 2, 2]])?,
            image_keys(&spare, &[[1, 2, 2]])?
        );
        let bad = Tensor::from_f32(vec![4, 1536], &vec![f32::INFINITY; 4 * 1536])?;
        assert!(vision::validate_input(&bad, &[[1, 2, 2]]).is_err());
        Ok(())
    }
    #[test]
    fn identity_tracks_pixels_grid_dtype_and_independent_images() -> Result<()> {
        let pixels = Tensor::from_raw(
            Shape::new(vec![16, 1536]),
            DType::BF16,
            Device::Cpu,
            vec![0; 16 * 1536 * 2],
        )?;
        let keys = image_keys(&pixels, &[[1, 2, 4], [1, 4, 2]])?;
        assert_ne!(keys[0], keys[1]);
        let one = Tensor::from_raw(
            Shape::new(vec![8, 1536]),
            DType::BF16,
            Device::Cpu,
            vec![0; 8 * 1536 * 2],
        )?;
        assert_eq!(image_keys(&one, &[[1, 2, 4]])?[0], keys[0]);
        let mut bytes = vec![0; 8 * 1536 * 2];
        bytes[20] = 1;
        let changed = Tensor::from_raw(one.shape().clone(), DType::BF16, Device::Cpu, bytes)?;
        assert_ne!(image_keys(&changed, &[[1, 2, 4]])?[0], keys[0]);
        let f32 = Tensor::from_raw(
            one.shape().clone(),
            DType::F32,
            Device::Cpu,
            vec![0; 8 * 1536 * 4],
        )?;
        assert_ne!(image_keys(&f32, &[[1, 2, 4]])?[0], keys[0]);
        assert!(vision::validate_input(&one, &[[1, 2, 2]]).is_err());
        Ok(())
    }
}
