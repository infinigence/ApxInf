//! Facade over `apxinf_models_cpu::qwen3vl` that registers enabled built-in
//! backends before direct `GeneralQwen3VL::from_dir` / `from_weights` calls.

use std::collections::HashMap;
use std::ops::{Deref, DerefMut};
use std::path::Path;

use apxinf_core::{Backend, Device, Result, Tensor, TokenSampler, TokenSamplingParams};
use apxinf_loader::ModelConfig;
use apxinf_model_api::llm_trait::{
    GeneratedToken, GenerationCancellation, GenerationOutput, GenerationRequest, LlmCapabilities,
    LlmInput, LlmTrait, TextPreparationStatus, TokenSequence,
};
use apxinf_model_api::profiling::GenerationProfile;
use apxinf_model_api::vision_preprocess::{DecodedImage, PreparedVision, VisionContract};

#[cfg(feature = "cuda")]
pub use apxinf_models_cpu::qwen3vl::{
    decode_graph, Qwen3VLDecodeGraph, Qwen3VLDecodeGraphConfig, Qwen3VLDecodeGraphWeights,
    Qwen3VLDecodeLayerWeights,
};
pub use apxinf_models_cpu::qwen3vl::{
    config, vision, vision_weights, weights, Qwen3VLConfig, Qwen3VLTextWeights,
    Qwen3VLVisionWeights, VisionOutput,
};

pub mod general {
    pub use super::GeneralQwen3VL;
}

/// Thin facade wrapper around [`apxinf_models_cpu::qwen3vl::GeneralQwen3VL`]
/// whose direct constructors register enabled built-in backends first so fresh
/// processes can construct GPU-backed models without calling `AutoModel`.
#[repr(transparent)]
pub struct GeneralQwen3VL(apxinf_models_cpu::qwen3vl::GeneralQwen3VL);

impl GeneralQwen3VL {
    /// Load Qwen3-VL from a model directory after registering enabled built-in backends.
    pub fn from_dir(model_dir: &Path, device: Device) -> Result<Self> {
        crate::builtin::register_builtin_models();
        Ok(Self(apxinf_models_cpu::qwen3vl::GeneralQwen3VL::from_dir(
            model_dir, device,
        )?))
    }

    /// Build from a pre-parsed config and weight map after registering enabled built-in backends.
    pub fn from_weights(
        config: Qwen3VLConfig,
        tensors: HashMap<String, Tensor>,
        device: Device,
    ) -> Result<Self> {
        crate::builtin::register_builtin_models();
        Ok(Self(
            apxinf_models_cpu::qwen3vl::GeneralQwen3VL::from_weights(config, tensors, device)?,
        ))
    }

    /// Unwrap the underlying `apxinf_models_cpu::qwen3vl::GeneralQwen3VL`.
    pub fn into_inner(self) -> apxinf_models_cpu::qwen3vl::GeneralQwen3VL {
        self.0
    }
}

impl Deref for GeneralQwen3VL {
    type Target = apxinf_models_cpu::qwen3vl::GeneralQwen3VL;

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl DerefMut for GeneralQwen3VL {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
    }
}

impl From<apxinf_models_cpu::qwen3vl::GeneralQwen3VL> for GeneralQwen3VL {
    fn from(inner: apxinf_models_cpu::qwen3vl::GeneralQwen3VL) -> Self {
        Self(inner)
    }
}

impl From<GeneralQwen3VL> for apxinf_models_cpu::qwen3vl::GeneralQwen3VL {
    fn from(wrapper: GeneralQwen3VL) -> Self {
        wrapper.0
    }
}

impl LlmTrait for GeneralQwen3VL {
    fn load(
        config: ModelConfig,
        weights: HashMap<String, Tensor>,
        device: Device,
    ) -> Result<Self> {
        apxinf_models_cpu::qwen3vl::GeneralQwen3VL::load(config, weights, device).map(Self)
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
