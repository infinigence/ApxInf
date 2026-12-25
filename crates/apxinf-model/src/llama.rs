//! Facade over `apxinf_models_cpu::llama` that registers enabled built-in
//! backends before direct `GeneralLlama::load` calls.

use std::collections::HashMap;
use std::ops::{Deref, DerefMut};
use std::sync::Arc;

use apxinf_core::{Backend, Device, Result, Tensor, TokenSampler, TokenSamplingParams};
use apxinf_loader::ModelConfig;
use apxinf_model_api::llm_trait::{
    GeneratedToken, GenerationCancellation, GenerationOutput, GenerationRequest, LlmCapabilities,
    LlmInput, LlmTrait, TextPreparationStatus, TokenSequence,
};
use apxinf_model_api::profiling::GenerationProfile;
use apxinf_model_api::vision_preprocess::{DecodedImage, PreparedVision, VisionContract};

#[cfg(feature = "cuda")]
pub use apxinf_models_cpu::llama::{
    decode_graph, DecodeGraph, DecodeGraphConfig, DecodeGraphWeights, DecodeLayerWeights,
};
pub use apxinf_models_cpu::llama::{
    model, weights, KVCache, LlamaModel, LlamaWeights, TransformerLayer,
};

pub mod general {
    pub use super::GeneralLlama;
}

/// Thin facade wrapper around [`apxinf_models_cpu::llama::GeneralLlama`] whose
/// [`LlmTrait::load`] registers enabled built-in backends first so fresh
/// processes can construct GPU-backed models directly.
#[repr(transparent)]
pub struct GeneralLlama(apxinf_models_cpu::llama::GeneralLlama);

impl GeneralLlama {
    /// Construct from weights and an already-created backend.
    pub fn new(
        config: ModelConfig,
        weights: LlamaWeights,
        backend: Arc<dyn Backend>,
    ) -> Result<Self> {
        Ok(Self(apxinf_models_cpu::llama::GeneralLlama::new(
            config, weights, backend,
        )?))
    }

    /// Unwrap the underlying `apxinf_models_cpu::llama::GeneralLlama`.
    pub fn into_inner(self) -> apxinf_models_cpu::llama::GeneralLlama {
        self.0
    }
}

impl Deref for GeneralLlama {
    type Target = apxinf_models_cpu::llama::GeneralLlama;

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl DerefMut for GeneralLlama {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
    }
}

impl From<apxinf_models_cpu::llama::GeneralLlama> for GeneralLlama {
    fn from(inner: apxinf_models_cpu::llama::GeneralLlama) -> Self {
        Self(inner)
    }
}

impl From<GeneralLlama> for apxinf_models_cpu::llama::GeneralLlama {
    fn from(wrapper: GeneralLlama) -> Self {
        wrapper.0
    }
}

impl LlmTrait for GeneralLlama {
    fn load(
        config: ModelConfig,
        weights: HashMap<String, Tensor>,
        device: Device,
    ) -> Result<Self> {
        crate::builtin::register_builtin_models();
        Ok(Self(apxinf_models_cpu::llama::GeneralLlama::load(
            config, weights, device,
        )?))
    }

    fn forward(&mut self, token_ids: &[u32], start_pos: u32) -> Result<Tensor> {
        self.0.forward(token_ids, start_pos)
    }

    fn backend(&self) -> &dyn Backend {
        self.0.backend()
    }

    fn capabilities(&self) -> LlmCapabilities {
        self.0.capabilities()
    }

    fn sequence_capacity(&self) -> Option<usize> {
        self.0.sequence_capacity()
    }

    fn vision_contract(&self) -> Option<&VisionContract> {
        self.0.vision_contract()
    }

    fn prepare_images(
        &self,
        tokens: &[u32],
        images: &[DecodedImage],
        max_prompt_tokens: usize,
    ) -> Result<PreparedVision> {
        self.0.prepare_images(tokens, images, max_prompt_tokens)
    }

    fn preparation_status(&self) -> TextPreparationStatus {
        self.0.preparation_status()
    }

    fn prefill(&mut self, input: LlmInput<'_>) -> Result<Tensor> {
        self.0.prefill(input)
    }

    fn reset(&mut self) {
        self.0.reset();
    }

    fn prewarm_decode(&mut self, prompt_len: usize, max_new_tokens: usize) {
        self.0.prewarm_decode(prompt_len, max_new_tokens);
    }

    fn vocab_size(&self) -> usize {
        self.0.vocab_size()
    }

    fn token_sequence<'a>(
        &'a mut self,
        first: Tensor,
        sampler: Box<dyn TokenSampler>,
        params: &TokenSamplingParams,
        prompt_end: u32,
    ) -> Result<Box<dyn TokenSequence + 'a>> {
        self.0.token_sequence(first, sampler, params, prompt_end)
    }

    fn generate_streaming_cancellable_dyn(
        &mut self,
        request: GenerationRequest<'_>,
        cancel: &GenerationCancellation,
        on_token: &mut dyn FnMut(GeneratedToken),
    ) -> Result<GenerationOutput> {
        self.0
            .generate_streaming_cancellable_dyn(request, cancel, on_token)
    }

    fn generate_streaming_with_options_dyn(
        &mut self,
        request: GenerationRequest<'_>,
        on_token: &mut dyn FnMut(GeneratedToken),
    ) -> Result<GenerationOutput> {
        self.0.generate_streaming_with_options_dyn(request, on_token)
    }

    fn generate_streaming_dyn(
        &mut self,
        input: LlmInput<'_>,
        max_new_tokens: usize,
        on_token: &mut dyn FnMut(u32),
        eos_token_id: Option<u32>,
    ) -> Result<(Vec<u32>, GenerationProfile)> {
        self.0
            .generate_streaming_dyn(input, max_new_tokens, on_token, eos_token_id)
    }
}
