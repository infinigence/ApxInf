//! The [`LlmTrait`] wrapper: state, execution policy, and the generation
//! surface over the split modules: [`super::weights`], [`super::model`], [`super::model_runner`].

use std::collections::HashMap;
use std::sync::Arc;

use apxinf_core::{
    Backend, DType, Device, Error, NextTokenLogits, Result, Shape, Tensor, TokenSampler,
    TokenSamplingParams,
};
use apxinf_cuda_new::{
    ops, CudaBuffer, CudaContext, CudaNewBackend, MappedTensor, PreparedPhase,
};
use apxinf_loader::ModelConfig;

use crate::llm_trait::{GeneratedToken, LlmCapabilities, LlmInput, LlmTrait, TokenSequence};

use super::config::{
    CHUNK, CONV_WIDTH, FULL_ATTENTION_INTERVAL, GDN_HEAD_DIM, GDN_V_HEADS, HEAD_DIM, KV_HEADS,
    LAYERS, MIN_KV_CAPACITY, QKV_WIDTH, VOCAB,
};
use super::vision_weights::VisionWeights;
use super::{backend, model, model_runner, vision, weights};

/// Qwen3.8-27B-NVFP4. Batch 1, text and optional image input, BF16 KV cache.
///
/// Execution policy is fixed: batched FlashInfer-GDN prefill, CUDA-graph
/// decode (one phase per layer -- MLP only for a full-attention layer, mixer
/// plus MLP for a GDN layer) and split-KV FA2 decode attention -- the
/// validated configuration. The kernel harness keeps its own switches for A/B
/// comparison.
pub struct Qwen38 {
    ctx: Arc<CudaContext>,
    /// Model-neutral sampling backend sharing the model CUDA context.
    backend: Arc<dyn Backend>,
    model: weights::Model,
    /// Some text-only checkpoints intentionally omit the visual tower.
    vision: Option<VisionWeights>,
    input_contract: Option<crate::vision_preprocess::VisionContract>,
    image_preprocessor: std::cell::RefCell<crate::vision_preprocess::CudaVisionPreprocessor>,
    cuda_image_preprocessing: bool,
    /// Stable per-shape vision buffers and the session owning that traversal's
    /// prepared executions. `ExecutionKey` includes binding pointers, so the
    /// cache only hits while the scratch addresses stay put; a new patch count
    /// replaces both together.
    vision_session: Option<(vision::VisionScratch, ops::ExecutionSession)>,
    scratch: model::Scratch,
    prefill: Option<model::PrefillScratch>,
    /// The captured whole-prefill phase, with the token count it was prepared
    /// for and whether the forward gathers embeddings from the token ids.
    /// Executions bind the GEMM shapes and scratch addresses of that traversal,
    /// so a different count or embedding mode cannot replay it.
    prefill_session: Option<(usize, bool, PreparedPhase)>,
    gdn_states: Vec<model::GdnState>,
    kv_caches: Vec<model::KvCache>,
    decode_phases: Option<Vec<PreparedPhase>>,
    /// Per-position zero-copy token/position slots: each decode step writes
    /// its own mapped host words, so the host can feed the next step without
    /// a memcpy or a synchronization against a still-running replay.
    decode_slots: HashMap<usize, (MappedTensor, MappedTensor)>,
    base_token: Tensor,
    base_positions: Tensor,
    position: usize,
    /// Difference between linear cache positions and compressed image mRoPE.
    rope_delta: i64,
    kv_capacity: usize,
}

impl Qwen38 {
    pub(crate) fn set_cuda_image_preprocessing(&mut self, enabled: bool) {
        self.cuda_image_preprocessing = enabled;
        eprintln!(
            "qwen38 image preprocessing: {}",
            if enabled {
                "cuda (checkpoint-eligible RGB)"
            } else {
                "cpu"
            }
        );
    }

    pub(crate) fn set_vision_contract(
        &mut self,
        contract: crate::vision_preprocess::VisionContract,
    ) {
        self.input_contract = Some(contract);
    }

    /// Load from an already-read checkpoint tensor map.
    ///
    /// `kv_capacity` bounds prompt + generation length; caches are allocated
    /// once at this size.
    pub fn new(
        weights: HashMap<String, Tensor>,
        device: Device,
        kv_capacity: usize,
    ) -> Result<Self> {
        Self::new_with_recipe_options(weights, device, kv_capacity, true, None)
    }

    pub(crate) fn new_with_recipe_options(
        weights: HashMap<String, Tensor>,
        device: Device,
        kv_capacity: usize,
        allow_online_tune: bool,
        recipe_cache_dir: Option<String>,
    ) -> Result<Self> {
        let Device::Cuda(ordinal) = device else {
            return Err(Error::Other("qwen38 requires a CUDA device".into()));
        };
        // The remaining kernel-path selectors are getenv() switches inside the
        // cuda-new native code. They are part of this model's validated
        // execution (the acceptance md5 was produced with exactly these), so
        // the module supplies them as defaults rather than depending on the
        // caller's environment. An explicit environment value still wins, for
        // kernel diagnostics — but that run leaves the validated
        // configuration. TODO(cuda-new): promote to per-call arguments.
        model_runner::apply_validated_kernel_defaults();

        let ctx = Arc::new(
            CudaContext::new_with_recipe_options(ordinal, allow_online_tune, recipe_cache_dir)
                .map_err(Error::Cuda)?,
        );
        let vision = weights
            .contains_key("model.visual.patch_embed.proj.weight")
            .then(|| VisionWeights::load(&weights, &ctx))
            .transpose()?;
        let model = weights::load_model(&ctx, &weights, true);
        ctx.synchronize().map_err(Error::Cuda)?;
        drop(weights);
        // The sampling surface is the only part of `LlmTrait` that needs a
        // `dyn Backend`; everything else already runs on `ctx` through
        // `apxinf_cuda_new::ops`. Sharing one context between the model and
        // the backend keeps the sampler on the same stream and device.
        let backend: Arc<dyn Backend> = Arc::new(CudaNewBackend::from_context(ctx.clone()));

        let capacity = kv_capacity.next_power_of_two();
        let gdn_states: Vec<model::GdnState> = (0..LAYERS - LAYERS / FULL_ATTENTION_INTERVAL)
            .map(|_| model::GdnState::new(&ctx))
            .collect();
        let kv_caches: Vec<model::KvCache> = (0..LAYERS / FULL_ATTENTION_INTERVAL)
            .map(|_| model::KvCache::new(&ctx, capacity))
            .collect();
        let scratch = model::Scratch::new(&ctx);
        let base_token = scratch.token.clone();
        let base_positions = scratch.positions.clone();

        Ok(Self {
            ctx,
            backend,
            model,
            vision,
            input_contract: None,
            image_preprocessor: std::cell::RefCell::new(Default::default()),
            cuda_image_preprocessing: true,
            vision_session: None,
            scratch,
            prefill: None,
            prefill_session: None,
            gdn_states,
            kv_caches,
            decode_phases: None,
            decode_slots: HashMap::new(),
            base_token,
            base_positions,
            position: 0,
            rope_delta: 0,
            kv_capacity: capacity,
        })
    }

    pub(crate) fn load_with_recipe_options(
        config: ModelConfig,
        weights: HashMap<String, Tensor>,
        device: Device,
        allow_online_tune: bool,
        recipe_cache_dir: Option<String>,
    ) -> Result<Self> {
        let capacity = config.max_seq_len.max(MIN_KV_CAPACITY);
        Self::new_with_recipe_options(
            weights,
            device,
            capacity,
            allow_online_tune,
            recipe_cache_dir,
        )
    }

    fn ensure_graphs(&mut self) {
        if self.decode_phases.is_none() {
            self.decode_phases = Some(model_runner::capture_decode_phases(
                &self.ctx,
                &self.model,
                &mut self.scratch,
                &mut self.gdn_states,
            ));
        }
    }

    /// Point the decode scratch at the mapped slot for `position` and write
    /// this step's token and mRoPE position into it. Slots are allocated on
    /// first use and never reallocated, so a captured graph's addresses stay
    /// valid; distinct positions use distinct slots, which lets consecutive
    /// steps be enqueued without waiting for the previous replay.
    fn write_decode_inputs(&mut self, token: u32, position: usize) -> Result<()> {
        let mrope_position = position as i64 + self.rope_delta;
        if mrope_position < 0 || mrope_position > u32::MAX as i64 {
            return Err(Error::Other(format!(
                "qwen38 mRoPE position {mrope_position} is out of range"
            )));
        }
        let mrope_position = mrope_position as u32;
        if !self.decode_slots.contains_key(&position) {
            let device = self.ctx.device_id();
            let token_slot = MappedTensor::alloc_i32(device).map_err(Error::Other)?;
            let position_slot = MappedTensor::alloc_i32s(device, 3).map_err(Error::Other)?;
            self.decode_slots.insert(position, (token_slot, position_slot));
        }
        let (token_slot, position_slot) = self.decode_slots.get(&position).unwrap();
        token_slot.write_i32(token as i32).map_err(Error::Other)?;
        position_slot
            .write_i32s(&[mrope_position as i32; 3])
            .map_err(Error::Other)?;
        self.scratch.token = token_slot.tensor().clone();
        self.scratch.positions = position_slot.tensor().clone();
        Ok(())
    }

    /// Enqueue one decode step without synchronizing. The next consumer of
    /// the logits (the CUDA token sampler, which waits on the shared stream
    /// before reading its host output) orders it against the device.
    fn decode_token_unsynced(&mut self, token: u32, position: usize) -> Result<()> {
        self.ensure_graphs();
        self.write_decode_inputs(token, position)?;
        model_runner::decode_step_with_phases(
            &self.ctx,
            &self.model,
            &mut self.scratch,
            &mut self.gdn_states,
            &mut self.kv_caches,
            position,
            self.decode_phases.as_ref().unwrap(),
        )?;
        self.position = position + 1;
        Ok(())
    }

    fn ensure_prefill_scratch(&mut self, tokens: usize) {
        let needed = tokens.div_ceil(CHUNK) * CHUNK;
        let enough = self
            .prefill
            .as_ref()
            .map(|p| p.capacity() >= needed)
            .unwrap_or(false);
        if !enough {
            // Drop all executions bound to the old scratch before replacing it.
            self.prefill_session = None;
            self.prefill = Some(model::PrefillScratch::new(&self.ctx, needed));
        }
        // Addresses are not the only binding: the prepared GEMMs carry the row
        // count of the traversal that prepared them, and `needed` rounds up to
        // CHUNK, so two different token counts share one scratch. Replaying
        // under a different count misses the execution cache, which a
        // non-preparation traversal cannot refill.
        if self
            .prefill_session
            .as_ref()
            .is_some_and(|(prepared, _, _)| *prepared != tokens)
        {
            self.prefill_session = None;
        }
    }

    /// Logits of the position decoded last, as a `[1, VOCAB]` BF16 tensor.
    fn logits_view(&self) -> Tensor {
        CudaBuffer::from_tensor(self.scratch.logits())
            .unwrap()
            .as_tensor(Shape::new(vec![1, VOCAB]), DType::BF16)
            .unwrap()
    }

    fn run_prefill(
        &mut self,
        token_ids: &[u32],
        positions: Option<&[[u32; 3]]>,
        prepared_embeddings: Option<&Tensor>,
    ) -> Result<Tensor> {
        validate_kv_capacity(0, token_ids.len(), self.kv_capacity)?;
        self.ensure_prefill_scratch(token_ids.len());
        self.ensure_graphs();
        let prefill = self.prefill.as_mut().unwrap();
        match positions {
            Some(positions) => {
                if positions.len() != token_ids.len() {
                    return Err(Error::Other(format!(
                        "qwen38 received {} mRoPE positions for {} tokens",
                        positions.len(),
                        token_ids.len()
                    )));
                }
                model_runner::write_tokens_with_positions(&self.ctx, prefill, token_ids, positions);
            }
            None => model_runner::write_tokens(&self.ctx, prefill, token_ids),
        }

        if let Some(source) = prepared_embeddings {
            if source.dtype() != DType::BF16
                || source.shape().dims() != [token_ids.len(), super::config::HIDDEN]
            {
                return Err(Error::Other(format!(
                    "qwen38 prepared embeddings must be BF16 [{}, {}], got {} {:?}",
                    token_ids.len(),
                    super::config::HIDDEN,
                    source.dtype(),
                    source.shape().dims()
                )));
            }
            let destination = prefill.hidden_rows(token_ids.len());
            ops::copy_tensor(&self.ctx, source, &destination)?;
        }

        let count = token_ids.len();
        let gather_embeddings = prepared_embeddings.is_none();
        let forward = |ctx: &CudaContext,
                       model: &weights::Model,
                       prefill: &mut model::PrefillScratch,
                       gdn_states: &mut Vec<model::GdnState>,
                       kv_caches: &mut Vec<model::KvCache>,
                       scratch: &model::Scratch| {
            model::prefill_step(
                ctx,
                model,
                prefill,
                gdn_states,
                kv_caches,
                count,
                gather_embeddings,
                positions.is_none(),
            );
            model::prefill_logits(ctx, model, prefill, scratch, count);
            Ok(())
        };
        // Host-side checks and timing synchronize the stream. Run them on
        // every traversal, outside capture, even if this shape has a graph.
        let eager = std::env::var("APXINF_QWEN38_NO_GRAPH").as_deref() == Ok("1")
            || std::env::var("APXINF_QWEN38_VERIFY_FINITE").as_deref() == Ok("1")
            || [
                "APXINF_QWEN38_LAYER_TIMING",
                "APXINF_QWEN38_GDN_STAGES",
                "APXINF_QWEN38_VERIFY_CAKE",
                "APXINF_QWEN38_FP16_PROBE",
            ]
            .iter()
            .any(|name| std::env::var(name).is_ok());
        if !eager
            && self.prefill_session.as_ref().is_some_and(|(prepared, gathered, _)| {
                *prepared == count && *gathered == gather_embeddings
            })
        {
            self.prefill_session.as_ref().unwrap().2.replay()?;
        } else {
            self.prefill_session = None;
            model::upload_cu_seqlens(&self.ctx, prefill, count);
            if eager {
                let session =
                    ops::ExecutionSession::with_capacity(64 * 1024 * 1024, self.ctx.device_id())?;
                ops::prepare_with_session(&session, || {
                    forward(
                        &self.ctx,
                        &self.model,
                        prefill,
                        &mut self.gdn_states,
                        &mut self.kv_caches,
                        &self.scratch,
                    )
                })?;
                model_runner::report_session("prefill", &session);
                self.ctx.synchronize().map_err(Error::Cuda)?;
                self.position = token_ids.len();
                return Ok(self.logits_view());
            }
            let session =
                ops::ExecutionSession::with_capacity(64 * 1024 * 1024, self.ctx.device_id())?;
            let phase = PreparedPhase::prepare_and_capture(&self.ctx, session, || {
                forward(
                    &self.ctx,
                    &self.model,
                    prefill,
                    &mut self.gdn_states,
                    &mut self.kv_caches,
                    &self.scratch,
                )
            })?;
            model_runner::report_phases("prefill", &[&phase], None);
            self.prefill_session = Some((count, gather_embeddings, phase));
        }
        self.ctx.synchronize().map_err(Error::Cuda)?;
        self.position = token_ids.len();
        Ok(self.logits_view())
    }

    fn prefill_with_image(
        &mut self,
        token_ids: &[u32],
        pixel_values: &Tensor,
        grid_thw: &[[u32; 3]],
    ) -> Result<Tensor> {
        // Reject oversized multimodal prompts before running the expensive
        // vision tower. `run_prefill` repeats this guard so every prefill
        // caller shares the cache-boundary invariant.
        validate_kv_capacity(0, token_ids.len(), self.kv_capacity)?;
        if token_ids.len() <= 1 {
            return Err(Error::Other(
                "qwen38 image prefill requires a complete multimodal prompt".into(),
            ));
        }
        let (positions, embeddings, rope_delta) = {
            let vision_weights = self.vision.as_ref().ok_or_else(|| {
                Error::Other(
                    "qwen38 checkpoint does not contain model.visual weights required for image input"
                        .into(),
                )
            })?;
            let positions = vision::rope_positions(token_ids, grid_thw)?;
            vision::validate_pixels(pixel_values, grid_thw)?;
            let pixels = vision::upload_pixels(&self.ctx, pixel_values)?;
            // Reuse the scratch and its prepared executions when the patch
            // count repeats; a different shape needs both rebuilt, since the
            // prepared traversal binds this scratch's addresses and GEMM
            // shapes. The first traversal on a fresh pair must prepare.
            let reuse = self
                .vision_session
                .as_ref()
                .is_some_and(|(scratch, _)| scratch.matches_grids(grid_thw));
            let visual = if !reuse {
                let scratch = vision::VisionScratch::new(&self.ctx, grid_thw)?;
                let session = ops::ExecutionSession::with_capacity(
                    VISION_SESSION_ARENA,
                    self.ctx.device_id(),
                )?;
                let visual = vision::forward(
                    vision_weights,
                    &self.ctx,
                    &scratch,
                    &session,
                    false,
                    &pixels,
                    grid_thw,
                )?;
                model_runner::report_session("vision", &session);
                // A failed prepare must not become a reusable execution profile.
                self.vision_session = Some((scratch, session));
                visual
            } else {
                let (scratch, session) = self.vision_session.as_ref().unwrap();
                vision::forward(
                    vision_weights,
                    &self.ctx,
                    scratch,
                    session,
                    true,
                    &pixels,
                    grid_thw,
                )?
            };
            let embeddings =
                vision::embed_and_replace(&self.ctx, &self.model.embedding, token_ids, &visual)?;
            let max_position = positions
                .iter()
                .flat_map(|position| position.iter())
                .copied()
                .max()
                .unwrap_or(0) as i64;
            let rope_delta = max_position + 1 - token_ids.len() as i64;
            (positions, embeddings, rope_delta)
        };
        self.rope_delta = rope_delta;
        self.run_prefill(token_ids, Some(&positions), Some(&embeddings))
    }
}

impl LlmTrait for Qwen38 {
    fn load(config: ModelConfig, weights: HashMap<String, Tensor>, device: Device) -> Result<Self> {
        let capacity = config.max_seq_len.max(MIN_KV_CAPACITY);
        Self::new(weights, device, capacity)
    }

    /// `start_pos == 0` with several tokens runs the batched prefill; a single
    /// token continues decoding at `start_pos` through the captured graphs.
    /// Returns `[1, VOCAB]` logits for the last position — the shared
    /// generation loop samples with `NextTokenLogits::last`, which is exactly
    /// this row.
    fn forward(&mut self, token_ids: &[u32], start_pos: u32) -> Result<Tensor> {
        if token_ids.is_empty() {
            return Err(Error::Other("forward: empty token_ids".into()));
        }
        let start = start_pos as usize;
        validate_kv_capacity(start, token_ids.len(), self.kv_capacity)?;

        if start == 0 && token_ids.len() > 1 {
            self.rope_delta = 0;
            return self.run_prefill(token_ids, None, None);
        }

        // Token-by-token: the harness decode path, graphs captured lazily on
        // the first step. Each position writes its own mapped slot, so the
        // loop can enqueue several steps without a host copy or an inter-step
        // synchronization; one synchronize drains them at the end.
        self.ensure_graphs();
        for (offset, &token) in token_ids.iter().enumerate() {
            let position = start + offset;
            self.write_decode_inputs(token, position)?;
            model_runner::decode_step_with_phases(
                &self.ctx,
                &self.model,
                &mut self.scratch,
                &mut self.gdn_states,
                &mut self.kv_caches,
                position,
                self.decode_phases.as_ref().unwrap(),
            )?;
        }
        self.ctx.synchronize().map_err(Error::Cuda)?;
        self.position = start + token_ids.len();
        Ok(self.logits_view())
    }

    fn sequence_capacity(&self) -> Option<usize> {
        Some(self.kv_capacity)
    }

    fn backend(&self) -> &dyn Backend {
        &*self.backend
    }

    fn vision_contract(&self) -> Option<&crate::vision_preprocess::VisionContract> {
        self.input_contract.as_ref()
    }

    fn prepare_images(
        &self,
        tokens: &[u32],
        images: &[crate::vision_preprocess::DecodedImage],
        max_prompt_tokens: usize,
    ) -> Result<crate::vision_preprocess::PreparedVision> {
        let c = self
            .input_contract
            .as_ref()
            .ok_or_else(|| Error::Other("qwen38 has no image contract".into()))?;
        // Preserve the existing accepted CPU contract for normalization
        // configurations outside the CUDA lookup-table support domain.
        if self.cuda_image_preprocessing
            && c.image_mean == [c.image_mean[0]; 3]
            && c.image_std == [c.image_std[0]; 3]
        {
            self.image_preprocessor.borrow_mut().prepare(
                &self.ctx,
                c,
                tokens,
                images,
                max_prompt_tokens,
            )
        } else {
            c.prepare(tokens, images, max_prompt_tokens)
        }
    }

    fn capabilities(&self) -> LlmCapabilities {
        if self.vision.is_some() {
            LlmCapabilities::VISION
        } else {
            LlmCapabilities::TEXT_ONLY
        }
    }

    fn prefill(&mut self, input: LlmInput<'_>) -> Result<Tensor> {
        match input.image {
            Some(image) => {
                self.prefill_with_image(input.token_ids, image.pixel_values, image.grid_thw)
            }
            None => self.forward(input.token_ids, 0),
        }
    }

    fn reset(&mut self) {
        model_runner::reset_state(&self.ctx, &mut self.gdn_states, &mut self.kv_caches);
        self.scratch.token = self.base_token.clone();
        self.scratch.positions = self.base_positions.clone();
        self.position = 0;
        self.rope_delta = 0;
    }

    fn token_sequence<'a>(
        &'a mut self,
        first: Tensor,
        sampler: Box<dyn TokenSampler>,
        _params: &TokenSamplingParams,
        prompt_end: u32,
    ) -> Result<Box<dyn TokenSequence + 'a>> {
        Ok(Box::new(Qwen38Sequence {
            model: self,
            sampler,
            first: Some(first),
            previous: None,
            position: prompt_end,
        }))
    }

    fn vocab_size(&self) -> usize {
        VOCAB
    }
}

/// Decode token producer for generation: enqueues each step without the
/// extra `forward` synchronization and lets the sampler's stream wait order
/// the step against the device. The sampler returns a host token, so the
/// previous step has completed by the time the next position's slot is
/// written.
struct Qwen38Sequence<'a> {
    model: &'a mut Qwen38,
    sampler: Box<dyn TokenSampler>,
    first: Option<Tensor>,
    previous: Option<GeneratedToken>,
    position: u32,
}

impl TokenSequence for Qwen38Sequence<'_> {
    fn next(&mut self, _lookahead: bool) -> Result<GeneratedToken> {
        let logits = if let Some(first) = self.first.take() {
            first
        } else {
            let token = self.previous.unwrap().token_id;
            self.model
                .decode_token_unsynced(token, self.position as usize)?;
            self.position += 1;
            self.model.logits_view()
        };
        let sample = self
            .sampler
            .sample(NextTokenLogits::last(&logits, self.model.vocab_size())?)?;
        let token = GeneratedToken {
            token_id: sample.token_id,
            logprob: sample.logprob,
        };
        self.previous = Some(token);
        Ok(token)
    }

    fn finish(self: Box<Self>, _published: usize) -> Result<()> {
        self.model.ctx.synchronize().map_err(Error::Cuda)
    }
}

/// Vision session arena. The tower's own activations live in `VisionScratch`,
/// so this covers only what the GEMM and Attention providers sub-allocate for
/// their own workspaces. Both this and the prefill session currently report
/// 0.00 MiB used under `APXINF_QWEN38_GRAPH_REPORT=1`; the reservation matches
/// the prefill session's rather than being tuned down, so a candidate that
/// does want a workspace is not the one to discover the limit.
const VISION_SESSION_ARENA: usize = 64 * 1024 * 1024;

fn validate_kv_capacity(start: usize, len: usize, capacity: usize) -> Result<()> {
    let end = start
        .checked_add(len)
        .ok_or_else(|| Error::Other("qwen38 sequence length overflow".into()))?;
    if end > capacity {
        return Err(Error::Other(format!(
            "sequence {end} exceeds the KV capacity {capacity} fixed at load"
        )));
    }
    Ok(())
}

// Constructors the wrapper needs for state it owns per generation session.
impl model::GdnState {
    pub(crate) fn new(ctx: &CudaContext) -> Self {
        model::GdnState {
            recurrent: backend::zeros(
                ctx,
                vec![GDN_V_HEADS, GDN_HEAD_DIM, GDN_HEAD_DIM],
                DType::F32,
            ),
            conv_window: backend::zeros(ctx, vec![QKV_WIDTH, CONV_WIDTH], DType::F32),
        }
    }
}

impl model::KvCache {
    pub(crate) fn new(ctx: &CudaContext, capacity: usize) -> Self {
        model::KvCache {
            keys: backend::zeros(ctx, vec![1, capacity, KV_HEADS, HEAD_DIM], DType::BF16),
            values: backend::zeros(ctx, vec![1, capacity, KV_HEADS, HEAD_DIM], DType::BF16),
        }
    }
}

// Unused-import silencer for non-graph builds of ops.
#[allow(unused_imports)]
use ops as _ops_used;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires CUDA, real Qwen27B checkpoint and board lease"]
    fn invalid_image_then_valid_retry_and_transposed_grid_reuse() -> Result<()> {
        let path = std::path::PathBuf::from(std::env::var("APXINF_QWEN38_MODEL").unwrap());
        let (weights, _) =
            apxinf_loader::safetensors::load_native_path(&path).map_err(Error::Other)?;
        let mut model = Qwen38::new_with_recipe_options(
            weights,
            Device::Cuda(0),
            8192,
            false,
            std::env::var("APXINF_QWEN38_TEST_RECIPES").ok(),
        )?;
        let tokens = [
            7,
            super::super::config::IMAGE_TOKEN_ID,
            super::super::config::IMAGE_TOKEN_ID,
            8,
        ];
        let pixels = |rows| {
            Tensor::from_bf16(
                vec![rows, 1536],
                &vec![half::bf16::from_f32(0.25); rows * 1536],
            )
        };
        let grid = [[1, 2, 4]];
        assert!(model
            .prefill_with_image(&tokens, &pixels(4)?, &grid)
            .is_err());
        assert!(
            model.vision_session.is_none(),
            "rejected input published a profile"
        );
        model.reset();
        model.prefill_with_image(&tokens, &pixels(8)?, &grid)?;
        let identity = model.vision_session.as_ref().unwrap().1.workspace() as *const _;
        assert!(model
            .prefill_with_image(&tokens, &pixels(4)?, &grid)
            .is_err());
        assert_eq!(
            identity,
            model.vision_session.as_ref().unwrap().1.workspace() as *const _
        );
        model.reset();
        let transposed = [[1, 4, 2]];
        let replay = model.prefill_with_image(&tokens, &pixels(8)?, &transposed)?;
        let replay = apxinf_cuda_new::transfers::to_cpu(&replay)?.to_f32_vec()?;
        assert_eq!(
            identity,
            model.vision_session.as_ref().unwrap().1.workspace() as *const _,
            "transpose rebuilt the profile"
        );
        model.reset();
        model.vision_session = None;
        let fresh = model.prefill_with_image(&tokens, &pixels(8)?, &transposed)?;
        assert_eq!(
            replay,
            apxinf_cuda_new::transfers::to_cpu(&fresh)?.to_f32_vec()?
        );
        Ok(())
    }

    #[test]
    #[ignore = "requires CUDA, real Qwen3.8 checkpoint and board lease"]
    fn text_prefill_reuses_larger_scratch_and_replays_live_rows() -> Result<()> {
        let path = std::path::PathBuf::from(std::env::var("APXINF_QWEN38_CHECKPOINT").unwrap());
        let (weights, _) =
            apxinf_loader::safetensors::load_native_path(&path).map_err(Error::Other)?;
        let mut model = Qwen38::new_with_recipe_options(
            weights,
            Device::Cuda(0),
            8192,
            true,
            std::env::var("APXINF_QWEN38_TEST_RECIPES").ok(),
        )?;
        let mut run = |count, last| -> Result<Vec<f32>> {
            model.reset();
            let mut ids = vec![100; count];
            ids[count - 1] = last;
            let logits = model.forward(&ids, 0)?;
            let values = apxinf_cuda_new::transfers::to_cpu(&logits)?.to_f32_vec()?;
            assert!(values.iter().all(|x| x.is_finite()));
            Ok(values)
        };
        let short = run(64, 101)?;
        run(384, 101)?;
        assert!(run(64, 101)? == short);
        assert!(run(64, 102)? != short);
        assert!(run(64, 101)? == short);
        let padded = run(513, 101)?;
        assert!(run(513, 101)? == padded);
        Ok(())
    }

    #[test]
    fn kv_capacity_accepts_boundary_and_rejects_oversized_prefill() {
        assert!(validate_kv_capacity(0, 8192, 8192).is_ok());
        let error = validate_kv_capacity(0, 8193, 8192).unwrap_err();
        assert!(error
            .to_string()
            .contains("sequence 8193 exceeds the KV capacity 8192"));
    }

    #[test]
    fn kv_capacity_accounts_for_decode_start() {
        assert!(validate_kv_capacity(8191, 1, 8192).is_ok());
        assert!(validate_kv_capacity(8192, 1, 8192).is_err());
        assert!(validate_kv_capacity(usize::MAX, 1, usize::MAX).is_err());
    }
}
