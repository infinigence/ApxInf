//! Model-owned vision execution and immutable, per-image feature reuse.
//!
//! Checkpoint/device identity is implicit in this loaded instance. Keys describe
//! canonical pixels, not URLs: preprocessing changes must cause a miss.

use apxinf_core::{DType, Device, Error, Result, Shape, Tensor};
use apxinf_cuda_new::{ops, transfers, CudaBuffer, CudaContext};
use sha2::{Digest, Sha256};

use super::config::VISION_OUT_HIDDEN;
use super::{model_runner, vision, vision_weights::VisionWeights};
use crate::bounded_cache::{BoundedLruCache, CacheInfo, CacheLimits};

const SESSION_ARENA: usize = 64 * 1024 * 1024;
pub const DEFAULT_ENCODER_CACHE_LIMITS: CacheLimits = CacheLimits {
    max_entries: 64,
    max_bytes: 128 * 1024 * 1024,
};

#[derive(Clone, Debug, PartialEq, Eq)]
struct ImageKey {
    grid: [u32; 3],
    dtype: DType,
    digest: [u8; 32],
}

/// Lifetime counters and current retained feature bytes; scratch and in-flight
/// assembly buffers are excluded from the retained-cache budget.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct EncoderCacheInfo {
    pub cache: CacheInfo,
    pub encoded_images: u64,
}

pub(crate) struct ImageEncoder {
    weights: VisionWeights,
    session: Option<(vision::VisionScratch, ops::ExecutionSession)>,
    cache: BoundedLruCache<ImageKey, Tensor>,
    encoded_images: u64,
    #[cfg(test)]
    pub(super) simulate_cache_copy_oom: bool,
}

impl ImageEncoder {
    pub(crate) fn new(weights: VisionWeights) -> Self {
        Self {
            weights,
            session: None,
            cache: BoundedLruCache::new(DEFAULT_ENCODER_CACHE_LIMITS),
            encoded_images: 0,
            #[cfg(test)]
            simulate_cache_copy_oom: false,
        }
    }

    pub(crate) fn info(&self) -> EncoderCacheInfo {
        EncoderCacheInfo {
            cache: self.cache.info(),
            encoded_images: self.encoded_images,
        }
    }

    pub(crate) fn set_limits(&mut self, ctx: &CudaContext, limits: CacheLimits) -> Result<()> {
        ctx.synchronize().map_err(Error::Cuda)?;
        self.cache.set_limits(limits);
        Ok(())
    }

    pub(crate) fn clear(&mut self, ctx: &CudaContext) -> Result<()> {
        ctx.synchronize().map_err(Error::Cuda)?;
        self.cache.clear();
        Ok(())
    }

    fn run(&mut self, ctx: &CudaContext, pixels: &Tensor, grids: &[[u32; 3]]) -> Result<Tensor> {
        let pixels = vision::upload_pixels(ctx, pixels)?;
        let reuse = self
            .session
            .as_ref()
            .is_some_and(|(s, _)| s.matches_grids(grids));
        let result = if !reuse {
            ctx.synchronize().map_err(Error::Cuda)?;
            self.session = None;
            let scratch = vision::VisionScratch::new(ctx, grids)?;
            let session = ops::ExecutionSession::with_capacity(SESSION_ARENA, ctx.device_id())?;
            let result = vision::forward(
                &self.weights,
                ctx,
                &scratch,
                &session,
                false,
                &pixels,
                grids,
            )?;
            model_runner::report_session("vision", &session);
            // Publish a reusable profile only after all preparation succeeds.
            self.session = Some((scratch, session));
            result
        } else {
            let (scratch, session) = self.session.as_ref().unwrap();
            vision::forward(&self.weights, ctx, scratch, session, true, &pixels, grids)?
        };
        self.encoded_images = self.encoded_images.saturating_add(grids.len() as u64);
        Ok(result)
    }

    #[cfg(test)]
    pub(super) fn profile_identity_for_test(&self) -> Option<usize> {
        self.session
            .as_ref()
            .map(|(_, session)| session.workspace() as *const _ as usize)
    }

    #[cfg(test)]
    pub(super) fn drop_profile_for_test(&mut self) {
        self.session = None;
    }

    pub(crate) fn encode(
        &mut self,
        ctx: &CudaContext,
        pixels: &Tensor,
        grids: &[[u32; 3]],
    ) -> Result<Tensor> {
        let before = self.info();
        let started = std::time::Instant::now();
        let result = self.encode_inner(ctx, pixels, grids);
        if std::env::var("APXINF_QWEN38_ENCODER_CACHE_REPORT").as_deref() == Ok("1") {
            let after = self.info();
            eprintln!(
                "qwen38_encoder_cache {}",
                serde_json::json!({
                    "images": grids.len(),
                    "encoded_images": after.encoded_images - before.encoded_images,
                    "hits": after.cache.hits - before.cache.hits,
                    "misses": after.cache.misses - before.cache.misses,
                    "evictions": after.cache.evictions - before.cache.evictions,
                    "retained_bytes": after.cache.bytes,
                    "entries": after.cache.entries,
                    "elapsed_ms": started.elapsed().as_secs_f64() * 1000.0,
                    "ok": result.is_ok(),
                })
            );
        }
        result
    }

    fn encode_inner(
        &mut self,
        ctx: &CudaContext,
        pixels: &Tensor,
        grids: &[[u32; 3]],
    ) -> Result<Tensor> {
        vision::validate_input(pixels, grids)?;
        if pixels.device() != Device::Cpu && pixels.device() != Device::Cuda(ctx.device_id()) {
            return Err(Error::Other(
                "qwen38 image pixels belong to a different CUDA device".into(),
            ));
        }
        if !self.cache.enabled() {
            return self.run(ctx, pixels, grids);
        }
        // CUDA preprocessing is request-owned. A synchronized readback supplies
        // content identity without changing the public canonical-pixel contract.
        // Its cost is part of cache-enabled latency measurements.
        ctx.synchronize().map_err(Error::Cuda)?;
        let host = if pixels.device() == Device::Cpu {
            pixels.clone()
        } else {
            transfers::to_cpu(&vision::row_slice(pixels, 0, pixels.shape().dims()[0])?)?
        };
        let keys = image_keys(&host, grids)?;
        let offsets = vision::image_offsets(grids)?;
        let mut features: Vec<Option<Tensor>> = keys
            .iter()
            .map(|key| self.cache.get(key).cloned())
            .collect();
        if features.iter().all(Option::is_none) {
            // Preserve the parent's packed traversal on a cold request.
            let output = self.run(ctx, pixels, grids)?;
            for (i, key) in keys.into_iter().enumerate() {
                let feature =
                    vision::row_slice(&output, offsets[i] / 4, (offsets[i + 1] - offsets[i]) / 4)?;
                self.admit(ctx, key, &feature)?;
            }
            return Ok(output);
        }
        let mut missing = Vec::new();
        for i in 0..keys.len() {
            if features[i].is_none() && !missing.iter().any(|&j| keys[j] == keys[i]) {
                missing.push(i);
            }
        }
        if !missing.is_empty() {
            // Pack only unique missing images, in their original relative order.
            // The host copy already used for hashing avoids another GPU readback.
            let width_bytes = 1536 * pixels.dtype().size_in_bytes();
            let source = host.storage().as_cpu().unwrap();
            let mut packed = Vec::new();
            let mut miss_grids = Vec::new();
            for &i in &missing {
                packed.extend_from_slice(
                    &source[offsets[i] * width_bytes..offsets[i + 1] * width_bytes],
                );
                miss_grids.push(grids[i]);
            }
            let miss_offsets = vision::image_offsets(&miss_grids)?;
            let packed = Tensor::from_raw(
                Shape::new(vec![*miss_offsets.last().unwrap(), 1536]),
                pixels.dtype(),
                Device::Cpu,
                packed,
            )?;
            let output = self.run(ctx, &packed, &miss_grids)?;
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
        if features.len() == 1 {
            return Ok(features[0].take().unwrap());
        }
        let output = allocate(ctx, *offsets.last().unwrap() / 4, VISION_OUT_HIDDEN)?;
        for (i, feature) in features.iter().enumerate() {
            transfers::copy_cuda_to_cuda(
                ctx,
                feature.as_ref().unwrap(),
                &vision::row_slice(&output, offsets[i] / 4, (offsets[i + 1] - offsets[i]) / 4)?,
            )?;
        }
        // Hit handles remain alive through assembly, including entries evicted
        // while admitting misses; never expose a dangling view into old scratch.
        ctx.synchronize().map_err(Error::Cuda)?;
        Ok(output)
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

fn allocate(ctx: &CudaContext, rows: usize, width: usize) -> Result<Tensor> {
    CudaBuffer::alloc(rows * width * 2, ctx.device_id())
        .map_err(Error::Cuda)?
        .as_tensor(Shape::new(vec![rows, width]), DType::BF16)
        .map_err(Error::Cuda)
}

fn image_keys(pixels: &Tensor, grids: &[[u32; 3]]) -> Result<Vec<ImageKey>> {
    vision::validate_input(pixels, grids)?;
    let bytes = pixels
        .storage()
        .as_cpu()
        .ok_or_else(|| Error::Other("image keys require host pixels".into()))?;
    let offsets = vision::image_offsets(grids)?;
    let width = 1536 * pixels.dtype().size_in_bytes();
    Ok(grids
        .iter()
        .enumerate()
        .map(|(i, &grid)| {
            let mut hash = Sha256::new();
            hash.update(b"qwen38-processed-image-v1");
            hash.update([pixels.dtype().size_in_bytes() as u8]);
            for dim in grid {
                hash.update(dim.to_le_bytes());
            }
            hash.update(&bytes[offsets[i] * width..offsets[i + 1] * width]);
            ImageKey {
                grid,
                dtype: pixels.dtype(),
                digest: hash.finalize().into(),
            }
        })
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn image_identity_ignores_spare_cpu_storage() -> Result<()> {
        let tight = Tensor::from_raw(
            Shape::new(vec![4, 1536]),
            DType::BF16,
            Device::Cpu,
            vec![0; 4 * 1536 * 2],
        )?;
        let mut bytes = tight.storage().as_cpu().unwrap().to_vec();
        bytes.extend_from_slice(&[0xFF; 64]);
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
        assert!(image_keys(&one, &[[1, 2, 2]]).is_err());
        Ok(())
    }

    #[test]
    #[ignore = "requires CUDA, real Qwen27B visual weights and prepared recipes"]
    fn encoder_cache_partial_hits_ownership_and_eviction() -> Result<()> {
        let recipe_dir = std::env::var("APXINF_ENCODER_TEST_RECIPES").ok();
        let ctx =
            CudaContext::new_with_recipe_options(0, false, recipe_dir).map_err(Error::Cuda)?;
        let weights = vision::test_weights(&ctx)?;
        let mut encoder = ImageEncoder::new(weights);
        let grids = [[1, 16, 16], [1, 16, 24], [1, 8, 16]];
        let make_pixels = |order: &[usize]| -> Result<Tensor> {
            let mut values = Vec::new();
            for &image in order {
                let count = grids[image][1] as usize * grids[image][2] as usize * 1536;
                values.extend((0..count).map(|j| {
                    half::bf16::from_f32(((j * 17 + image * 31) % 251) as f32 / 127. - 1.)
                }));
            }
            Tensor::from_bf16(Shape::new(vec![values.len() / 1536, 1536]), &values)
        };
        let bytes = |tensor: &Tensor| -> Result<Vec<u8>> {
            ctx.synchronize().map_err(Error::Cuda)?;
            Ok(transfers::to_cpu(tensor)?
                .storage()
                .as_cpu()
                .unwrap()
                .to_vec())
        };
        let ab = make_pixels(&[0, 1])?;
        let original = ab.storage().as_cpu().unwrap().to_vec();
        let first = encoder.encode(&ctx, &ab, &grids[..2])?;
        let ab_features = bytes(&first)?;
        let values = transfers::to_cpu(&first)?.to_f32_vec()?;
        assert!(values.iter().all(|value| value.is_finite()));
        assert!(values.iter().any(|value| *value != 0.0));
        assert_eq!(encoder.info().encoded_images, 2);
        assert_eq!(encoder.info().cache.entries, 2);
        // Request-owned GPU inputs and all-hit replay, without invoking vision.
        let gpu_ab = transfers::to_cuda(&ab, 0)?;
        assert_eq!(
            bytes(&encoder.encode(&ctx, &gpu_ab, &grids[..2])?)?,
            ab_features
        );
        assert_eq!(encoder.info().encoded_images, 2);
        assert_eq!(ab.storage().as_cpu().unwrap(), original);
        assert_eq!(bytes(&gpu_ab)?, original);
        let retained = encoder.encode(&ctx, &make_pixels(&[0])?, &grids[..1])?;
        let retained_bytes = bytes(&retained)?;
        let abc = make_pixels(&[0, 1, 2])?;
        let actual = bytes(&encoder.encode(&ctx, &abc, &grids)?)?;
        assert_eq!(
            encoder.info().encoded_images,
            3,
            "only new image C should be encoded"
        );
        let cached_bytes = encoder.info().cache.bytes;
        assert_eq!(cached_bytes, (256 + 384 + 128) / 4 * VISION_OUT_HIDDEN * 2);
        // Cache hits must survive replacing the encoder scratch/profile.
        assert_eq!(bytes(&retained)?, retained_bytes);
        encoder.set_limits(
            &ctx,
            CacheLimits {
                max_entries: 0,
                max_bytes: 0,
            },
        )?;
        assert_eq!(encoder.info().cache.bytes, 0);
        let baseline = bytes(&encoder.encode(&ctx, &abc, &grids)?)?;
        assert_eq!(
            actual, baseline,
            "partial reuse must match uncached native features bit for bit"
        );
        assert_eq!(
            bytes(&retained)?,
            retained_bytes,
            "eviction must not invalidate in-flight handles"
        );
        encoder.set_limits(
            &ctx,
            CacheLimits {
                max_entries: 2,
                max_bytes: 16 * 1024 * 1024,
            },
        )?;
        encoder.encode(&ctx, &ab, &grids[..2])?;
        let reordered = [2, 0, 2, 1];
        let reordered_grids: Vec<_> = reordered.iter().map(|&i| grids[i]).collect();
        let before = encoder.info().encoded_images;
        let repeated =
            bytes(&encoder.encode(&ctx, &make_pixels(&reordered)?, &reordered_grids)?)?;
        assert_eq!(
            encoder.info().encoded_images,
            before + 1,
            "deduplicate new C in partial hits"
        );
        assert!(encoder.info().cache.evictions > 0);
        encoder.set_limits(
            &ctx,
            CacheLimits {
                max_entries: 0,
                max_bytes: 0,
            },
        )?;
        assert_eq!(
            repeated,
            bytes(&encoder.encode(&ctx, &make_pixels(&reordered)?, &reordered_grids)?)?
        );
        // Oversized payloads remain uncached and take the original path again.
        encoder.set_limits(
            &ctx,
            CacheLimits {
                max_entries: 64,
                max_bytes: 1,
            },
        )?;
        encoder.encode(&ctx, &ab, &grids[..2])?;
        assert_eq!(encoder.info().cache.entries, 0);
        let before = encoder.info().encoded_images;
        encoder.encode(&ctx, &ab, &grids[..2])?;
        assert_eq!(encoder.info().encoded_images, before + 2);
        encoder.clear(&ctx)?;
        assert_eq!(encoder.info().cache.bytes, 0);
        // An optional cache-copy OOM must not discard already computed features.
        encoder.set_limits(&ctx, DEFAULT_ENCODER_CACHE_LIMITS)?;
        encoder.simulate_cache_copy_oom = true;
        assert_eq!(
            bytes(&encoder.encode(&ctx, &ab, &grids[..2])?)?,
            ab_features
        );
        assert_eq!(encoder.info().cache.entries, 0);
        encoder.simulate_cache_copy_oom = false;
        encoder.encode(&ctx, &make_pixels(&[0])?, &grids[..1])?;
        encoder.simulate_cache_copy_oom = true;
        let before = encoder.info().encoded_images;
        assert_eq!(
            bytes(&encoder.encode(&ctx, &ab, &grids[..2])?)?,
            ab_features
        );
        assert_eq!(encoder.info().encoded_images, before + 1);
        assert_eq!(encoder.info().cache.entries, 1);
        encoder.simulate_cache_copy_oom = false;
        // Invalid inputs cannot publish a profile, and a transposed grid with
        // the same per-image patch counts reuses the prepared allocation.
        encoder.set_limits(
            &ctx,
            CacheLimits {
                max_entries: 0,
                max_bytes: 0,
            },
        )?;
        encoder.drop_profile_for_test();
        let rejected = Tensor::from_bf16(vec![4, 1536], &vec![half::bf16::ZERO; 4 * 1536])?;
        assert!(encoder.encode(&ctx, &rejected, &grids[..2]).is_err());
        assert!(encoder.profile_identity_for_test().is_none());
        encoder.encode(&ctx, &ab, &grids[..2])?;
        let identity = encoder.profile_identity_for_test().unwrap();
        let transposed = [[1, 16, 16], [1, 24, 16]];
        let replay = bytes(&encoder.encode(&ctx, &ab, &transposed)?)?;
        assert_eq!(encoder.profile_identity_for_test(), Some(identity));
        assert!(encoder.encode(&ctx, &rejected, &transposed).is_err());
        assert_eq!(encoder.profile_identity_for_test(), Some(identity));
        encoder.drop_profile_for_test();
        assert_eq!(bytes(&encoder.encode(&ctx, &ab, &transposed)?)?, replay);
        eprintln!("encoder cache device regression passed; retained bytes for ABC={cached_bytes}");
        Ok(())
    }
}
