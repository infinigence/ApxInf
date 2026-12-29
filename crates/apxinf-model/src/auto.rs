//! Unified model loading for text, vision-language, and VLA models.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use apxinf_core::{DType, Device, Error, Result, Tensor};

use crate::accelerator::create_backend_with_recipe_options;
use crate::asr_trait::{AsrRequest, AsrTrait, AsrTranscription};
use crate::builtin::register_builtin_models;
use crate::decision::{
    CodeDecisionRuntime, DecisionInput, DecisionModel, DecisionOutput, DecisionSchema,
    SchemaDecisionOutput,
};
use crate::generation_config::{
    load_generation_options, GenerationConfigSource, GenerationOptions,
};
use crate::image::{GeneratedImage, ImageRequest, ImageRuntime};
use crate::llm_trait::{
    GeneratedToken, GenerationOutput, GenerationRequest, LlmCapabilities, LlmInput, LlmTrait,
};
use crate::pi05::Pi05Config;
use crate::profiling::GenerationProfile;
use crate::registry;
use crate::tts_trait::{GeneratedAudio, TtsRequest, TtsTrait};
use crate::video::{GeneratedVideo, VideoRequest, VideoRuntime};
use crate::vla::{
    Action, ExecutionPolicy, InferenceSpec, PreparedInference, VlaRequest, VlaRuntime,
};

/// User-level precision policy. Hardware/tactic dispatch remains in kernels.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ModelPrecision {
    #[default]
    Auto,
    Bf16,
    Fp8,
    W8A8,
}

/// Request checkpoint-free random weights for a benchmark. Latency depends only
/// on shape and dtype, so no trained weights are needed to measure the engine.
#[derive(Clone, Copy, Debug)]
pub struct SyntheticWeights {
    pub seed: u64,
}

/// Optional loading policy for models that have calibrated or tuned variants.
#[derive(Clone, Debug, Default)]
pub struct LoadOptions {
    /// Registry name override. None uses AutoModel::detect_model_name.
    pub model_name: Option<String>,
    /// Model-local compute implementation identifier. PI0.5 accepts
    /// auto, bf16, fp8_static and int8_dynamic on CUDA; auto/fp32_reference on CPU.
    /// Native Metal families parse their own variants. Every VLA family accepts
    /// this option; legacy executors adapt it inside their own loader.
    pub model_variant: Option<String>,
    /// Legacy selection for model families not yet migrated to model_variant.
    pub precision: ModelPrecision,
    /// Execution policy for VLA runtimes that support choosing how to build
    /// their implicit plans. `None` leaves the choice to the model family;
    /// [`AutoModel::load_model`] rejects explicit policies on other runtimes.
    pub execution_policy: Option<ExecutionPolicy>,
    /// Optional text-model weight dtype. `None` preserves checkpoint dtype
    /// (except CPU backends, which currently require f32).
    pub text_weight_dtype: Option<DType>,
    /// Prompt plus generation capacity for fixed-cache Llama, Qwen3-VL, and
    /// CUDA Qwen38. None uses 4096 or the smaller checkpoint limit.
    pub max_kv_cache_capacity: Option<usize>,
    pub calibration_path: Option<PathBuf>,
    /// For cuda-new, override the recipe directory. None uses the shared
    /// hardware/toolkit tuning directory; legacy JSON records are not loaded.
    pub tuning_path: Option<PathBuf>,
    /// PI0.5 BF16/FP8: maximum extra bytes for language gate/up layout copies.
    /// None permits one extra live layout per weight for concurrent consumers.
    /// Copies die with their last execution/graph; retired bases can transition
    /// in place. Some(0) fixes canonical without additional copies.
    pub weight_layout_budget_bytes: Option<usize>,
    /// Qwen38 retained vision-encoder features. None uses 128 MiB / 64 entries;
    /// Some(0) disables caching, including identity readback and hashing.
    pub encoder_cache_budget_bytes: Option<usize>,
    /// Additional named model artifacts that are not embedded in the primary
    /// checkpoint. Model loaders must reject missing or unknown required
    /// assets instead of discovering them through process-global state.
    pub assets: BTreeMap<String, PathBuf>,
    /// Enable online operator autotuning (GEMM and, on cuda-new, Attention)
    /// on recipe misses during preparation or first execution. When false,
    /// missing records resolve once to a safe inference fallback.
    pub autotune: bool,
    /// Maximum number of fixed-length d3 text profiles retained in memory
    /// (CUDA Graphs on CUDA, compiled MLX callables on Metal). `None` uses the
    /// d3 runtime's safe default.
    pub d3_text_profile_limit: Option<usize>,
    /// Sum of token capacities across retained d3 text profiles. `None` uses
    /// the d3 runtime's safe default. A single request may exceed the budget.
    pub d3_text_profile_token_budget: Option<usize>,
    /// Serve fewer camera views than the checkpoint declares.
    pub num_views: Option<usize>,
    /// Explicit architecture config, overriding any on-disk `config.json`.
    pub config: Option<Pi05Config>,
    /// When set, load deterministic random weights instead of a checkpoint.
    pub synthetic: Option<SyntheticWeights>,
    /// Uniform FP8 activation scale, replacing a calibration file (synthetic use).
    pub uniform_fp8_scale: Option<f32>,
    /// Source for autoregressive text/VLM generation defaults.
    pub generation_config: GenerationConfigSource,
    /// Deployment-level settings applied over model defaults and under each
    /// request's explicit [`GenerationOptions`].
    pub generation_overrides: GenerationOptions,
}

/// A loaded autoregressive language model (text-only or VLM), or a VLA model.
/// Language generation and observation-to-action inference intentionally use
/// separate traits.
pub enum LoadedModel {
    Text {
        model: Box<dyn LlmTrait>,
        generation_defaults: GenerationOptions,
    },
    Vla(Box<dyn VlaRuntime>),
    Decision(DecisionModel),
    Image(Box<dyn ImageRuntime>),
    Video(Box<dyn VideoRuntime>),
    Tts(Box<dyn TtsTrait>),
    Asr(Box<dyn AsrTrait>),
}

impl LoadedModel {
    pub fn text(model: Box<dyn LlmTrait>) -> Self {
        Self::Text {
            model,
            generation_defaults: GenerationOptions::default(),
        }
    }

    pub fn text_mut(&mut self) -> Result<&mut dyn LlmTrait> {
        match self {
            Self::Text { model, .. } => Ok(&mut **model),
            Self::Vla(_) => Err(Error::Other("loaded model is VLA, not text".into())),
            Self::Decision(_) => Err(Error::Other("loaded model is decision, not text".into())),
            Self::Image(_) => Err(Error::Other("loaded model is image, not text".into())),
            Self::Video(_) => Err(Error::Other("loaded model is video, not text".into())),
            Self::Tts(_) => Err(Error::Other("loaded model is tts, not text".into())),
            Self::Asr(_) => Err(Error::Other("loaded model is asr, not text".into())),
        }
    }

    pub fn vla(&self) -> Result<&dyn VlaRuntime> {
        match self {
            Self::Vla(model) => Ok(&**model),
            Self::Text { .. } => Err(Error::Other("loaded model is text, not VLA".into())),
            Self::Decision(_) => Err(Error::Other("loaded model is decision, not VLA".into())),
            Self::Image(_) => Err(Error::Other("loaded model is image, not VLA".into())),
            Self::Video(_) => Err(Error::Other("loaded model is video, not VLA".into())),
            Self::Tts(_) => Err(Error::Other("loaded model is tts, not VLA".into())),
            Self::Asr(_) => Err(Error::Other("loaded model is asr, not VLA".into())),
        }
    }

    pub fn decision_model_mut(&mut self) -> Result<&mut DecisionModel> {
        match self {
            Self::Decision(model) => Ok(model),
            Self::Text { .. } => Err(Error::Other("loaded model is text, not decision".into())),
            Self::Vla(_) => Err(Error::Other("loaded model is VLA, not decision".into())),
            Self::Image(_) => Err(Error::Other("loaded model is image, not decision".into())),
            Self::Video(_) => Err(Error::Other("loaded model is video, not decision".into())),
            Self::Tts(_) => Err(Error::Other("loaded model is tts, not decision".into())),
            Self::Asr(_) => Err(Error::Other("loaded model is asr, not decision".into())),
        }
    }

    /// The encoded-prompt runtime of a code decision model.
    pub fn decision_mut(&mut self) -> Result<&mut dyn CodeDecisionRuntime> {
        self.decision_model_mut()?.code_mut()
    }

    pub fn decide(&mut self, input: DecisionInput<'_>) -> Result<DecisionOutput> {
        self.decision_mut()?.decide(input)
    }

    /// Score named schema questions on a schema decision model.
    pub fn decide_schema(&mut self, request: &DecisionSchema) -> Result<SchemaDecisionOutput> {
        self.decision_model_mut()?
            .schema_mut()?
            .decide_schema(request)
    }

    pub fn decision_code_names(&self) -> Result<&[String]> {
        match self {
            Self::Decision(model) => Ok(model.code()?.code_names()),
            Self::Text { .. } => Err(Error::Other("loaded model is text, not decision".into())),
            Self::Vla(_) => Err(Error::Other("loaded model is VLA, not decision".into())),
            Self::Image(_) => Err(Error::Other("loaded model is image, not decision".into())),
            Self::Video(_) => Err(Error::Other("loaded model is video, not decision".into())),
            Self::Tts(_) => Err(Error::Other("loaded model is tts, not decision".into())),
            Self::Asr(_) => Err(Error::Other("loaded model is asr, not decision".into())),
        }
    }

    pub fn decision_capabilities(&self) -> Result<LlmCapabilities> {
        match self {
            Self::Decision(model) => Ok(model.capabilities()),
            Self::Text { .. } => Err(Error::Other("loaded model is text, not decision".into())),
            Self::Vla(_) => Err(Error::Other("loaded model is VLA, not decision".into())),
            Self::Image(_) => Err(Error::Other("loaded model is image, not decision".into())),
            Self::Video(_) => Err(Error::Other("loaded model is video, not decision".into())),
            Self::Tts(_) => Err(Error::Other("loaded model is tts, not decision".into())),
            Self::Asr(_) => Err(Error::Other("loaded model is asr, not decision".into())),
        }
    }

    pub fn decision_token_ids(&self) -> Result<&[u32]> {
        match self {
            Self::Decision(model) => Ok(model.code()?.token_ids()),
            Self::Text { .. } => Err(Error::Other("loaded model is text, not decision".into())),
            Self::Vla(_) => Err(Error::Other("loaded model is VLA, not decision".into())),
            Self::Image(_) => Err(Error::Other("loaded model is image, not decision".into())),
            Self::Video(_) => Err(Error::Other("loaded model is video, not decision".into())),
            Self::Tts(_) => Err(Error::Other("loaded model is tts, not decision".into())),
            Self::Asr(_) => Err(Error::Other("loaded model is asr, not decision".into())),
        }
    }

    pub fn forward(&mut self, token_ids: &[u32], start_pos: u32) -> Result<Tensor> {
        self.text_mut()?.forward(token_ids, start_pos)
    }

    pub fn text_capabilities(&self) -> Result<LlmCapabilities> {
        match self {
            Self::Text { model, .. } => Ok(model.capabilities()),
            Self::Vla(_) => Err(Error::Other("loaded model is VLA, not text".into())),
            Self::Decision(model) => Ok(model.capabilities()),
            Self::Image(_) => Err(Error::Other("loaded model is image, not text".into())),
            Self::Video(_) => Err(Error::Other("loaded model is video, not text".into())),
            Self::Tts(_) => Err(Error::Other("loaded model is tts, not text".into())),
            Self::Asr(_) => Err(Error::Other("loaded model is asr, not text".into())),
        }
    }

    pub fn sequence_capacity(&self) -> Option<usize> {
        match self {
            Self::Text { model, .. } => model.sequence_capacity(),
            _ => None,
        }
    }

    pub fn vision_contract(&self) -> Option<&crate::vision_preprocess::VisionContract> {
        match self {
            Self::Text { model, .. } => model.vision_contract(),
            _ => None,
        }
    }

    pub fn prepare_images(
        &self,
        tokens: &[u32],
        images: &[crate::vision_preprocess::DecodedImage],
        limit: usize,
    ) -> Result<crate::vision_preprocess::PreparedVision> {
        match self {
            Self::Text { model, .. } => model.prepare_images(tokens, images, limit),
            _ => Err(Error::Other(
                "decoded image generation needs a text runtime".into(),
            )),
        }
    }

    /// Model plus deployment generation settings before request overrides.
    pub fn generation_defaults(&self) -> Result<&GenerationOptions> {
        match self {
            Self::Text {
                generation_defaults,
                ..
            } => Ok(generation_defaults),
            Self::Vla(_) => Err(Error::Other(
                "VLA models do not use autoregressive generation defaults".into(),
            )),
            Self::Decision(_) => Err(Error::Other(
                "decision models do not use autoregressive generation defaults".into(),
            )),
            Self::Image(_) => Err(Error::Other(
                "image models do not use autoregressive generation defaults".into(),
            )),
            Self::Video(_) => Err(Error::Other(
                "video models do not use autoregressive generation defaults".into(),
            )),
            Self::Tts(_) => Err(Error::Other(
                "tts models do not use autoregressive generation defaults".into(),
            )),
            Self::Asr(_) => Err(Error::Other(
                "asr models do not use autoregressive generation defaults".into(),
            )),
        }
    }

    /// Generate from the same request shape for text-only and VLM models.
    pub fn generate_streaming(
        &mut self,
        input: LlmInput<'_>,
        max_new_tokens: usize,
        mut on_token: impl FnMut(u32),
        eos_token_id: Option<u32>,
    ) -> Result<(Vec<u32>, GenerationProfile)> {
        let options = GenerationOptions::greedy(max_new_tokens, eos_token_id);
        let output = self
            .generate_streaming_with_options(input, &options, |token| on_token(token.token_id))?;
        Ok((output.token_ids(), output.profile))
    }

    /// Sampling-aware generation for text and vision-language models.
    pub fn generate_streaming_with_options(
        &mut self,
        input: LlmInput<'_>,
        options: &GenerationOptions,
        mut on_token: impl FnMut(GeneratedToken),
    ) -> Result<GenerationOutput> {
        match self {
            Self::Text {
                model,
                generation_defaults,
            } => {
                let effective = GenerationOptions::apxinf_defaults()
                    .overlay(generation_defaults)
                    .overlay(options);
                model.generate_streaming_with_options_dyn(
                    GenerationRequest {
                        input,
                        options: &effective,
                    },
                    &mut on_token,
                )
            }
            Self::Vla(_) => Err(Error::Other("loaded model is VLA, not text".into())),
            Self::Decision(_) => Err(Error::Other("loaded model is decision, not text".into())),
            Self::Image(_) => Err(Error::Other("loaded model is image, not text".into())),
            Self::Video(_) => Err(Error::Other("loaded model is video, not text".into())),
            Self::Tts(_) => Err(Error::Other("loaded model is tts, not text".into())),
            Self::Asr(_) => Err(Error::Other("loaded model is asr, not text".into())),
        }
    }

    pub fn image_mut(&mut self) -> Result<&mut dyn ImageRuntime> {
        match self {
            Self::Image(model) => Ok(&mut **model),
            Self::Text { .. } => Err(Error::Other("loaded model is text, not image".into())),
            Self::Vla(_) => Err(Error::Other("loaded model is VLA, not image".into())),
            Self::Decision(_) => Err(Error::Other("loaded model is decision, not image".into())),
            Self::Video(_) => Err(Error::Other("loaded model is video, not image".into())),
            Self::Tts(_) => Err(Error::Other("loaded model is tts, not image".into())),
            Self::Asr(_) => Err(Error::Other("loaded model is asr, not image".into())),
        }
    }

    pub fn generate_image(&mut self, request: &ImageRequest<'_>) -> Result<GeneratedImage> {
        self.image_mut()?.generate(request)
    }

    pub fn video_mut(&mut self) -> Result<&mut dyn VideoRuntime> {
        match self {
            Self::Video(model) => Ok(&mut **model),
            Self::Text { .. } => Err(Error::Other("loaded model is text, not video".into())),
            Self::Vla(_) => Err(Error::Other("loaded model is VLA, not video".into())),
            Self::Decision(_) => Err(Error::Other("loaded model is decision, not video".into())),
            Self::Image(_) => Err(Error::Other("loaded model is image, not video".into())),
            Self::Tts(_) => Err(Error::Other("loaded model is tts, not video".into())),
            Self::Asr(_) => Err(Error::Other("loaded model is asr, not video".into())),
        }
    }

    pub fn generate_video(&mut self, request: &VideoRequest<'_>) -> Result<GeneratedVideo> {
        self.video_mut()?.generate(request)
    }

    pub fn tts_mut(&mut self) -> Result<&mut dyn TtsTrait> {
        match self {
            Self::Tts(model) => Ok(&mut **model),
            Self::Text { .. } => Err(Error::Other("loaded model is text, not tts".into())),
            Self::Vla(_) => Err(Error::Other("loaded model is VLA, not tts".into())),
            Self::Decision(_) => Err(Error::Other("loaded model is decision, not tts".into())),
            Self::Image(_) => Err(Error::Other("loaded model is image, not tts".into())),
            Self::Video(_) => Err(Error::Other("loaded model is video, not tts".into())),
            Self::Asr(_) => Err(Error::Other("loaded model is asr, not tts".into())),
        }
    }

    pub fn synthesize(&mut self, request: &TtsRequest<'_>) -> Result<GeneratedAudio> {
        self.tts_mut()?.synthesize(request)
    }

    /// Stop at the next token boundary and return the published prefix.
    pub fn generate_streaming_cancellable(
        &mut self,
        input: LlmInput<'_>,
        options: &GenerationOptions,
        cancel: &crate::GenerationCancellation,
        mut on_token: impl FnMut(GeneratedToken),
    ) -> Result<GenerationOutput> {
        let effective = GenerationOptions::apxinf_defaults()
            .overlay(self.generation_defaults()?)
            .overlay(options);
        match self {
            Self::Text { model, .. } => model.generate_streaming_cancellable_dyn(
                GenerationRequest {
                    input,
                    options: &effective,
                },
                cancel,
                &mut on_token,
            ),
            _ => Err(Error::Other(
                "loaded model does not support text generation".into(),
            )),
        }
    }

    pub fn asr(&self) -> Result<&dyn AsrTrait> {
        match self {
            Self::Asr(model) => Ok(&**model),
            Self::Text { .. } => Err(Error::Other("loaded model is text, not asr".into())),
            Self::Vla(_) => Err(Error::Other("loaded model is VLA, not asr".into())),
            Self::Decision(_) => Err(Error::Other("loaded model is decision, not asr".into())),
            Self::Image(_) => Err(Error::Other("loaded model is image, not asr".into())),
            Self::Tts(_) => Err(Error::Other("loaded model is tts, not asr".into())),
            Self::Video(_) => Err(Error::Other("loaded model is video, not asr".into())),
        }
    }

    pub fn transcribe(&self, request: &AsrRequest<'_>) -> Result<AsrTranscription> {
        self.asr()?.transcribe(request)
    }

    pub fn reset(&mut self) -> Result<()> {
        self.text_mut()?.reset();
        Ok(())
    }

    pub fn infer(&self, request: &VlaRequest<'_>) -> Result<Action> {
        self.vla()?.infer(request)
    }

    /// Run VLA inference and copy the action to host as `f32`. Convenience for
    /// callers that need host values without holding a backend handle.
    pub fn infer_host_f32(&self, request: &VlaRequest<'_>) -> Result<Vec<f32>> {
        self.vla()?.infer_host_f32(request)
    }

    /// Run a VLA inference with optional model-local phase timings.
    pub fn infer_host_f32_profiled(
        &self,
        request: &VlaRequest<'_>,
    ) -> Result<(Vec<f32>, BTreeMap<String, f64>)> {
        self.vla()?.infer_host_f32_profiled(request)
    }

    /// Discrete action-token output shape, for autoregressive token VLAs.
    ///
    /// `None` means the loaded runtime emits continuous actions only.
    pub fn action_token_shape(&self) -> Result<Option<[usize; 2]>> {
        Ok(self.vla()?.action_token_shape())
    }

    /// Run VLA inference and return the raw discrete action tokens, for
    /// autoregressive token VLAs only. `stop_token` ends the decode early (see
    /// [`VlaRuntime::infer_action_tokens`]).
    pub fn infer_action_tokens(
        &self,
        request: &VlaRequest<'_>,
        stop_token: Option<u32>,
    ) -> Result<Tensor> {
        self.vla()?.infer_action_tokens(request, stop_token)
    }

    /// Token-only inference with a request limit bounded by model capacity.
    pub fn infer_action_tokens_with_limit(
        &self,
        request: &VlaRequest<'_>,
        stop_token: Option<u32>,
        max_new_tokens: Option<usize>,
    ) -> Result<Tensor> {
        self.vla()?
            .infer_action_tokens_with_limit(request, stop_token, max_new_tokens)
    }

    pub fn calibration_amax(&self, request: &VlaRequest<'_>) -> Result<BTreeMap<String, f32>> {
        self.vla()?.calibration_amax(request)
    }

    /// Calibration capture that a token decoder may end at `stop_token`.
    pub fn calibration_amax_stop(
        &self,
        request: &VlaRequest<'_>,
        stop_token: Option<u32>,
    ) -> Result<BTreeMap<String, f32>> {
        self.vla()?.calibration_amax_stop(request, stop_token)
    }

    pub fn calibration_plan(&self) -> Result<Vec<String>> {
        self.vla()?.calibration_plan()
    }

    pub fn prepare(&self, spec: &InferenceSpec) -> Result<Box<dyn PreparedInference>> {
        self.vla()?.prepare(spec)
    }

    pub fn prepare_with_policy(
        &self,
        spec: &InferenceSpec,
        policy: crate::ExecutionPolicy,
    ) -> Result<Box<dyn PreparedInference>> {
        self.vla()?.prepare_with_policy(spec, policy)
    }

    pub fn prepare_for(
        &self,
        sample: &VlaRequest<'_>,
        policy: crate::ExecutionPolicy,
    ) -> Result<Box<dyn PreparedInference>> {
        self.vla()?.prepare_for(sample, policy)
    }

    pub fn clear_prepared(&self) -> Result<()> {
        self.vla()?.clear_prepared()
    }
}

/// Stateless unified frontend. It creates one shared backend, loads weights,
/// and dispatches by model name with an explicit Metal prefix or CUDA suffix.
pub struct AutoModel;

impl AutoModel {
    /// Detect the registry name from package metadata, including LeRobot PI0.5.
    pub fn detect_model_name(path: impl AsRef<Path>) -> Result<String> {
        let path = path.as_ref();
        let model_dir = if path.is_dir() {
            path
        } else {
            path.parent().unwrap_or_else(|| Path::new("."))
        };
        // Decision 3.0 deliberately preserves the base Qwen3.5 model_type in
        // config.json. Its package-level format is the discriminator; without
        // this check it is incorrectly routed to the Qwen3.8 NVFP4 loader.
        // Clef keeps the Qwen3.5 model_type; its joint schema head identifies it.
        if model_dir.join("joint_head_config.json").is_file() {
            return Ok("clef".to_owned());
        }
        // MiniMax-H3-Image ships as three Comfy-Org checkpoints with no config.json; its manifest names the package.
        if crate::cuda_minimax_h3_image::is_package(model_dir) {
            return Ok("minimax-h3-image".to_owned());
        }
        if crate::cuda_minimax_h3::is_package(model_dir) {
            return Ok("minimax-h3".to_owned());
        }
        let decision_path = model_dir.join("decision_config.json");
        if decision_path.is_file() {
            let raw = std::fs::read_to_string(&decision_path).map_err(|error| {
                Error::Other(format!("read {}: {error}", decision_path.display()))
            })?;
            let decision: serde_json::Value = serde_json::from_str(&raw).map_err(|error| {
                Error::Other(format!("parse {}: {error}", decision_path.display()))
            })?;
            if decision
                .get("format_id")
                .and_then(serde_json::Value::as_str)
                == Some("d3-code-readout-v1")
            {
                return Ok("d3".to_owned());
            }
        }
        let config_path = model_dir.join("config.json");
        // mflux image exports have no top-level config.json; the single-stream
        // text projection in the transformer index identifies Qwen-Image-2.1.
        let transformer_index = model_dir.join("transformer/model.safetensors.index.json");
        if !config_path.is_file() && transformer_index.is_file() {
            let raw = std::fs::read_to_string(&transformer_index).map_err(|error| {
                Error::Other(format!("read {}: {error}", transformer_index.display()))
            })?;
            let index: serde_json::Value = serde_json::from_str(&raw).map_err(|error| {
                Error::Other(format!("parse {}: {error}", transformer_index.display()))
            })?;
            let weights = index.get("weight_map");
            if ["txt_in.text_norm.weight", "modulation.layers.1.weight"]
                .iter()
                .all(|name| weights.and_then(|map| map.get(name)).is_some())
            {
                return Ok("qwen_image".to_owned());
            }
        }
        let raw = std::fs::read_to_string(&config_path)
            .map_err(|error| Error::Other(format!("read {}: {error}", config_path.display())))?;
        let config: serde_json::Value = serde_json::from_str(&raw)
            .map_err(|error| Error::Other(format!("parse {}: {error}", config_path.display())))?;
        #[cfg(feature = "cuda")]
        if let Some(name) = crate::cuda_minicpm5::official_checkpoint_registry_name(&config) {
            return Ok(name.to_owned());
        }
        let model_type = config
            .get("model_type")
            .or_else(|| config.get("type").filter(|value| *value == "pi05"))
            .and_then(serde_json::Value::as_str)
            .ok_or_else(|| {
                Error::Other(format!(
                    "{} does not contain a string model_type",
                    config_path.display()
                ))
            })?;
        Ok(model_type.to_owned())
    }

    /// Load any supported model through one entry point.
    ///
    /// By default, [`Self::detect_model_name`] selects the registry name.
    /// Set [`LoadOptions::model_name`] only when a
    /// checkpoint needs an explicit registry-name override.
    pub fn load_model(
        device: Device,
        path: impl AsRef<Path>,
        options: &LoadOptions,
    ) -> Result<LoadedModel> {
        let path = path.as_ref();
        let detected_model_name;
        let model_name = match options.model_name.as_deref() {
            Some(model_name) => model_name,
            None => {
                detected_model_name = Self::detect_model_name(path)?;
                &detected_model_name
            }
        };

        if options.encoder_cache_budget_bytes.is_some()
            && !(matches!(device, Device::Cuda(_))
                && matches!(
                    model_name,
                    "qwen38" | "qwen3_8" | "qwen3_5" | "qwen3_5_text"
                ))
        {
            return Err(Error::Other(format!(
                "model {model_name} does not support encoder_cache_budget_bytes on {device:?}"
            )));
        }

        if options.model_variant.is_some() && !supports_model_variant(model_name, device) {
            return Err(Error::Other(format!(
                "model {model_name} does not yet support model_variant"
            )));
        }

        if let Some(capacity) = options.max_kv_cache_capacity {
            let supported = match model_name {
                "llama" | "qwen3_vl" | "qwen3vl" => matches!(device, Device::Cpu | Device::Cuda(_)),
                "qwen38" | "qwen3_8" | "qwen3_5" | "qwen3_5_text" => {
                    matches!(device, Device::Cuda(_))
                }
                _ => false,
            };
            if !supported {
                return Err(Error::Other(format!(
                    "model {model_name} on {device:?} does not support max_kv_cache_capacity"
                )));
            }
            if capacity == 0 {
                return Err(Error::Other("max_kv_cache_capacity must be positive".into()));
            }
        }

        if options.execution_policy.is_some() && !supports_execution_policy(model_name, device) {
            return Err(Error::Other(format!(
                "model {model_name} does not support execution_policy on {device}"
            )));
        }

        if matches!(device, Device::Dcu(_)) || model_name == "pi05-dcu" {
            if !matches!(device, Device::Dcu(_)) || !matches!(model_name, "pi05" | "pi05-dcu") {
                return Err(Error::UnsupportedDevice(device));
            }
            #[cfg(feature = "dcu")]
            {
                let config = options.config.as_ref().map(dcu_pi05_config);
                return crate::dcu_pi05::load(path, device, options, config);
            }
            #[cfg(not(feature = "dcu"))]
            return Err(Error::Other(
                "DCU support not compiled in; enable the dcu feature".into(),
            ));
        }

        if matches!(device, Device::Maca(_)) {
            if model_name != "pi05" {
                return Err(Error::UnsupportedDevice(device));
            }
            #[cfg(feature = "maca")]
            {
                let config = options.config.as_ref().map(maca_pi05_config);
                return crate::maca_pi05::load(path, device, options, config);
            }
            #[cfg(not(feature = "maca"))]
            return Err(Error::Other(
                "MACA support not compiled in; enable the maca feature".into(),
            ));
        }

        if matches!(device, Device::Iluvatar(_)) || model_name == "pi05-iluvatar" {
            if !matches!(device, Device::Iluvatar(_))
                || !matches!(model_name, "pi05" | "pi05-iluvatar")
            {
                return Err(Error::UnsupportedDevice(device));
            }
            #[cfg(feature = "iluvatar")]
            {
                let config = options.config.as_ref().map(iluvatar_pi05_config);
                return crate::iluvatar_pi05::load(path, device, options, config);
            }
            #[cfg(not(feature = "iluvatar"))]
            return Err(Error::Other(
                "Iluvatar support not compiled in; enable the iluvatar feature".into(),
            ));
        }

        if matches!(model_name, "pi05" | "pi05-cuda" | "pi05-hip") {
            if device == Device::Cpu && model_name == "pi05" {
                let config = options.config.as_ref().map(cpu_pi05_config);
                return crate::cpu_pi05::load(path, options, config);
            }
            #[cfg(feature = "hip")]
            if matches!(device, Device::Hip(_)) {
                let config = options.config.as_ref().map(hip_pi05_config);
                return crate::hip_pi05::load(path, device, options, config);
            }

            #[cfg(feature = "cuda")]
            return crate::pi05::load_with_cuda_new(path, device, options);

            #[cfg(not(feature = "cuda"))]
            return Err(Error::Other(
                "PI0.5 requires CPU, CUDA, HIP, DCU, MACA or Iluvatar support".into(),
            ));
        }

        // On Metal, fall through to the registered `metal_d3` port, which
        // `metal_registry_name` resolves from the detected `d3` name.
        if matches!(model_name, "d3" | "d3-cuda") && !matches!(device, Device::Metal(_)) {
            #[cfg(feature = "cuda")]
            return crate::d3::load::load_with_cuda_new(path, device, options);

            #[cfg(not(feature = "cuda"))]
            return Err(Error::Other("d3-mini requires CUDA support".into()));
        }

        if matches!(
            model_name,
            "cosmos-policy" | "cosmos-policy-cuda" | "cuda_cosmos_policy"
        ) {
            #[cfg(feature = "cuda")]
            return crate::cuda_cosmos_policy::load::load_with_cuda_new(path, device, options);
            #[cfg(not(feature = "cuda"))]
            return Err(Error::Other("Cosmos Policy requires CUDA support".into()));
        }

        if matches!(
            model_name,
            "minimax-h3" | "minimax-h3-cuda" | "cuda_minimax_h3"
        ) {
            #[cfg(feature = "cuda")]
            return crate::cuda_minimax_h3::load::load_with_cuda_new(path, device, options);
            #[cfg(not(feature = "cuda"))]
            return Err(Error::Other("MiniMax-H3 requires CUDA support".into()));
        }

        if matches!(
            model_name,
            "minimax-h3-image" | "minimax-h3-image-cuda" | "cuda_minimax_h3_image"
        ) {
            #[cfg(feature = "cuda")]
            return crate::cuda_minimax_h3_image::load::load_with_cuda_new(path, device, options);
            #[cfg(not(feature = "cuda"))]
            return Err(Error::Other(
                "MiniMax-H3-Image requires CUDA support".into(),
            ));
        }

        if matches!(
            model_name,
            "molmoact2" | "molmoact2-cuda" | "cuda_molmoact2"
        ) {
            #[cfg(feature = "cuda")]
            return crate::cuda_molmoact2::load::load_with_cuda_new(path, device, options);
            #[cfg(not(feature = "cuda"))]
            return Err(Error::Other("MolmoAct2 requires CUDA support".into()));
        }

        register_builtin_models();
        let device_name = match device {
            Device::Cuda(_) => Some("cuda"),
            Device::Hip(_) => Some("hip"),
            Device::Dcu(_)
            | Device::Maca(_)
            | Device::Iluvatar(_)
            | Device::Metal(_)
            | Device::Cpu => None,
        };

        let specific_name = device_name.map(|suffix| format!("{model_name}-{suffix}"));
        let factory = if matches!(device, Device::Metal(_)) {
            // Only a Metal-owned factory can admit this device. Resolve once
            // during loading; model execution remains concrete native MLX.
            registry::get(&metal_registry_name(model_name))
                .ok_or(Error::UnsupportedDevice(device))?
        } else {
            specific_name
                .as_deref()
                .and_then(registry::get)
                .or_else(|| registry::get(model_name))
                .ok_or_else(|| {
                    Error::Other(format!(
                        "no model implementation for `{model_name}` on {device}"
                    ))
                })?
        };
        // Resolve admission before touching a device or loading checkpoint data.
        #[cfg(feature = "cuda")]
        let backend = {
            let recipe = cuda_recipe_options(options)?;
            create_backend_with_recipe_options(device, recipe.online_tune, recipe.cache_dir)?
        };
        #[cfg(not(feature = "cuda"))]
        let backend = create_backend_with_recipe_options(device, options.autotune, None)?;
        let mut loaded = factory(path, device, backend, options)?;
        if let LoadedModel::Text {
            generation_defaults,
            ..
        } = &mut loaded
        {
            let model_defaults = load_generation_options(path, &options.generation_config)?;
            let defaults = model_defaults.overlay(&options.generation_overrides);
            // Reject malformed model/deployment values at load time rather
            // than waiting for the first generation request.
            defaults.resolve()?;
            *generation_defaults = defaults;
        }
        Ok(loaded)
    }
}

#[cfg(any(feature = "cuda", test))]
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct CudaRecipeOptions {
    pub cache_dir: Option<String>,
    pub online_tune: bool,
}

#[cfg(any(feature = "cuda", test))]
pub(crate) fn cuda_recipe_options(options: &LoadOptions) -> Result<CudaRecipeOptions> {
    let cache_dir = options
        .tuning_path
        .as_deref()
        .and_then(|path| (!is_source_hardware_tactics(path)).then(|| exact_recipe_directory(path)))
        .map(|path| {
            path.to_str().map(str::to_owned).ok_or_else(|| {
                Error::Other(format!(
                    "exact recipe cache path is not valid UTF-8: {}",
                    path.display()
                ))
            })
        })
        .transpose()?;
    Ok(CudaRecipeOptions {
        cache_dir,
        online_tune: options.autotune,
    })
}

#[cfg(any(feature = "cuda", test))]
fn is_source_hardware_tactics(path: &Path) -> bool {
    if path.file_name().and_then(|name| name.to_str()) != Some("tactics.json") {
        return false;
    }
    let Some(device_directory) = path.parent() else {
        return false;
    };
    let Some(vendor_directory) = device_directory.parent() else {
        return false;
    };
    let Some(tuning_directory) = vendor_directory.parent() else {
        return false;
    };
    let Some(configs_directory) = tuning_directory.parent() else {
        return false;
    };
    vendor_directory.file_name().and_then(|name| name.to_str()) == Some("nvidia")
        && tuning_directory.file_name().and_then(|name| name.to_str()) == Some("tuning")
        && configs_directory.file_name().and_then(|name| name.to_str()) == Some("configs")
}

#[cfg(any(feature = "cuda", test))]
fn exact_recipe_directory(path: &Path) -> PathBuf {
    if path.is_dir() {
        return path.to_path_buf();
    }
    let legacy_json_name = path
        .extension()
        .and_then(|extension| extension.to_str())
        .is_some_and(|extension| extension.eq_ignore_ascii_case("json"));
    if path.is_file() || legacy_json_name {
        path.with_extension("recipes")
    } else {
        path.to_path_buf()
    }
}

// Canonical Metal registration is explicit and independent of future backend
// composition APIs. Preserve selectors used by the initial MLX preview.
fn metal_registry_name(model_name: &str) -> String {
    if model_name.starts_with("metal_") {
        model_name.to_owned()
    } else {
        format!(
            "metal_{}",
            model_name.strip_suffix("-mlx").unwrap_or(model_name)
        )
    }
}

/// A frontend's PI0.5 overrides (`LoadOptions::config`, the CUDA family's
/// type) as the CPU port's own config. Lives here, outside both families, so
/// neither imports the other.
fn cpu_pi05_config(frontend: &crate::pi05::Pi05Config) -> crate::cpu_pi05::Config {
    let gemma = |g: &crate::pi05::GemmaVariantConfig| crate::cpu_pi05::config::GemmaConfig {
        width: g.width,
        depth: g.depth,
        mlp_dim: g.mlp_dim,
        num_heads: g.num_heads,
        num_kv_heads: g.num_kv_heads,
        head_dim: g.head_dim,
    };
    crate::cpu_pi05::Config {
        action_dim: frontend.action_dim,
        action_horizon: frontend.action_horizon,
        max_token_len: frontend.max_token_len,
        num_flow_steps: frontend.num_flow_steps,
        flow_start_time: frontend.flow_start_time,
        num_views: frontend.num_views,
        image_size: frontend.image_size,
        patch_size: frontend.patch_size,
        vision_width: frontend.vision_width,
        vision_depth: frontend.vision_depth,
        vision_mlp_dim: frontend.vision_mlp_dim,
        vision_heads: frontend.vision_heads,
        vision_head_dim: frontend.vision_head_dim,
        vocab_size: frontend.vocab_size,
        rms_norm_eps: frontend.rms_norm_eps,
        layer_norm_eps: frontend.layer_norm_eps,
        rope_theta: frontend.rope_theta,
        time_min_period: frontend.time_min_period,
        time_max_period: frontend.time_max_period,
        language: gemma(&frontend.language),
        action_expert: gemma(&frontend.action_expert),
    }
}

/// A frontend's PI0.5 overrides (`LoadOptions::config`, the CUDA family's
/// type) as the HIP port's own config. Lives here, outside both families, so
/// neither imports the other.
#[cfg(feature = "hip")]
fn hip_pi05_config(frontend: &crate::pi05::Pi05Config) -> crate::hip_pi05::Config {
    let gemma = |g: &crate::pi05::GemmaVariantConfig| crate::hip_pi05::config::GemmaConfig {
        width: g.width,
        depth: g.depth,
        mlp_dim: g.mlp_dim,
        num_heads: g.num_heads,
        num_kv_heads: g.num_kv_heads,
        head_dim: g.head_dim,
    };
    crate::hip_pi05::Config {
        action_dim: frontend.action_dim,
        action_horizon: frontend.action_horizon,
        max_token_len: frontend.max_token_len,
        num_flow_steps: frontend.num_flow_steps,
        flow_start_time: frontend.flow_start_time,
        num_views: frontend.num_views,
        image_size: frontend.image_size,
        patch_size: frontend.patch_size,
        vision_width: frontend.vision_width,
        vision_depth: frontend.vision_depth,
        vision_mlp_dim: frontend.vision_mlp_dim,
        vision_heads: frontend.vision_heads,
        vision_head_dim: frontend.vision_head_dim,
        vocab_size: frontend.vocab_size,
        rms_norm_eps: frontend.rms_norm_eps,
        layer_norm_eps: frontend.layer_norm_eps,
        rope_theta: frontend.rope_theta,
        time_min_period: frontend.time_min_period,
        time_max_period: frontend.time_max_period,
        language: gemma(&frontend.language),
        action_expert: gemma(&frontend.action_expert),
    }
}

#[cfg(feature = "dcu")]
fn dcu_pi05_config(frontend: &crate::pi05::Pi05Config) -> crate::dcu_pi05::Config {
    let gemma = |g: &crate::pi05::GemmaVariantConfig| crate::dcu_pi05::config::GemmaConfig {
        width: g.width,
        depth: g.depth,
        mlp_dim: g.mlp_dim,
        num_heads: g.num_heads,
        num_kv_heads: g.num_kv_heads,
        head_dim: g.head_dim,
    };
    crate::dcu_pi05::Config {
        action_dim: frontend.action_dim,
        action_horizon: frontend.action_horizon,
        max_token_len: frontend.max_token_len,
        num_flow_steps: frontend.num_flow_steps,
        flow_start_time: frontend.flow_start_time,
        num_views: frontend.num_views,
        image_size: frontend.image_size,
        patch_size: frontend.patch_size,
        vision_width: frontend.vision_width,
        vision_depth: frontend.vision_depth,
        vision_mlp_dim: frontend.vision_mlp_dim,
        vision_heads: frontend.vision_heads,
        vision_head_dim: frontend.vision_head_dim,
        vocab_size: frontend.vocab_size,
        rms_norm_eps: frontend.rms_norm_eps,
        layer_norm_eps: frontend.layer_norm_eps,
        rope_theta: frontend.rope_theta,
        time_min_period: frontend.time_min_period,
        time_max_period: frontend.time_max_period,
        language: gemma(&frontend.language),
        action_expert: gemma(&frontend.action_expert),
    }
}

#[cfg(feature = "maca")]
fn maca_pi05_config(frontend: &crate::pi05::Pi05Config) -> crate::maca_pi05::Config {
    let gemma = |g: &crate::pi05::GemmaVariantConfig| crate::maca_pi05::config::GemmaConfig {
        width: g.width,
        depth: g.depth,
        mlp_dim: g.mlp_dim,
        num_heads: g.num_heads,
        num_kv_heads: g.num_kv_heads,
        head_dim: g.head_dim,
    };
    crate::maca_pi05::Config {
        action_dim: frontend.action_dim,
        action_horizon: frontend.action_horizon,
        max_token_len: frontend.max_token_len,
        num_flow_steps: frontend.num_flow_steps,
        flow_start_time: frontend.flow_start_time,
        num_views: frontend.num_views,
        image_size: frontend.image_size,
        patch_size: frontend.patch_size,
        vision_width: frontend.vision_width,
        vision_depth: frontend.vision_depth,
        vision_mlp_dim: frontend.vision_mlp_dim,
        vision_heads: frontend.vision_heads,
        vision_head_dim: frontend.vision_head_dim,
        vocab_size: frontend.vocab_size,
        rms_norm_eps: frontend.rms_norm_eps,
        layer_norm_eps: frontend.layer_norm_eps,
        rope_theta: frontend.rope_theta,
        time_min_period: frontend.time_min_period,
        time_max_period: frontend.time_max_period,
        language: gemma(&frontend.language),
        action_expert: gemma(&frontend.action_expert),
    }
}

#[cfg(feature = "iluvatar")]
fn iluvatar_pi05_config(frontend: &crate::pi05::Pi05Config) -> crate::iluvatar_pi05::Config {
    let gemma = |g: &crate::pi05::GemmaVariantConfig| crate::iluvatar_pi05::config::GemmaConfig {
        width: g.width,
        depth: g.depth,
        mlp_dim: g.mlp_dim,
        num_heads: g.num_heads,
        num_kv_heads: g.num_kv_heads,
        head_dim: g.head_dim,
    };
    crate::iluvatar_pi05::Config {
        action_dim: frontend.action_dim,
        action_horizon: frontend.action_horizon,
        max_token_len: frontend.max_token_len,
        num_flow_steps: frontend.num_flow_steps,
        flow_start_time: frontend.flow_start_time,
        num_views: frontend.num_views,
        image_size: frontend.image_size,
        patch_size: frontend.patch_size,
        vision_width: frontend.vision_width,
        vision_depth: frontend.vision_depth,
        vision_mlp_dim: frontend.vision_mlp_dim,
        vision_heads: frontend.vision_heads,
        vision_head_dim: frontend.vision_head_dim,
        vocab_size: frontend.vocab_size,
        rms_norm_eps: frontend.rms_norm_eps,
        layer_norm_eps: frontend.layer_norm_eps,
        rope_theta: frontend.rope_theta,
        time_min_period: frontend.time_min_period,
        time_max_period: frontend.time_max_period,
        language: gemma(&frontend.language),
        action_expert: gemma(&frontend.action_expert),
    }
}

fn family_name(model_name: &str) -> &str {
    for suffix in ["-cuda", "-hip", "-dcu", "-maca", "-iluvatar", "-cpu", "-mlx"] {
        if let Some(stem) = model_name.strip_suffix(suffix) {
            return stem;
        }
    }
    model_name
}

// Admission only: supported variant names and precision semantics are owned by
// each family loader, not a second central implementation registry. A Metal
// request reaches only a registered `metal_` factory, which parses its variant.
/// Only admit an explicit policy for loaders that wire it into their implicit runner.
fn supports_execution_policy(model_name: &str, device: Device) -> bool {
    cfg!(feature = "cuda")
        && matches!(device, Device::Cuda(_))
        && matches!(
            model_name,
            "molmoact2" | "molmoact2-cuda" | "cuda_molmoact2" | "cosmos3-edge" | "cuda_cosmos3_edge"
        )
}

fn supports_model_variant(model_name: &str, device: Device) -> bool {
    matches!(
        family_name(model_name),
        "pi05"
            | "qwen38"
            | "qwen3_8"
            | "qwen3_5"
            | "qwen3_5_text"
            | "qwen_drive"
            | "d3"
            | "walloss"
            | "wall-oss"
            | "wall_oss_05"
            | "gr00t"
            | "gr00t_n1_7"
            | "Gr00tN1d7"
            | "pi0_fast"
            | "pi0fast"
            | "smolvla"
            | "smolvla_libero"
            | "cosmos3-edge"
            | "cuda_cosmos3_edge"
            | "Gr00tN1d7-hip"
            | "gr00t-hip"
            | "gr00t_n1_7-hip"
            | "cosmos-policy"
            | "cuda_cosmos_policy"
            | "minimax-h3-image"
            | "cuda_minimax_h3_image"
            | "molmoact2"
            | "cuda_molmoact2"
            | "minimax-h3"
            | "cuda_minimax_h3"
    ) || matches!(device, Device::Metal(_))
        || (matches!(device, Device::Cuda(_))
            && matches!(
                model_name,
                "minicpm5" | "cuda_minicpm5" | "minicpm5-cuda"
            ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encoder_cache_option_rejects_unsupported_families_and_devices() {
        for (name, device) in [
            ("llama", Device::Cuda(0)),
            ("qwen38", Device::Cpu),
            ("qwen38", Device::Metal(0)),
        ] {
            let options = LoadOptions {
                model_name: Some(name.into()),
                encoder_cache_budget_bytes: Some(0),
                ..Default::default()
            };
            let error = AutoModel::load_model(device, "missing-checkpoint", &options)
                .err()
                .unwrap()
                .to_string();
            assert!(
                error.contains("does not support encoder_cache_budget_bytes"),
                "{error}"
            );
        }
    }

    #[test]
    fn qwen38_preprocessing_variants_reach_the_family_loader() {
        for name in ["qwen38", "qwen3_8", "qwen3_5", "qwen3_5_text"] {
            assert!(supports_model_variant(name, Device::Cuda(0)), "{name}");
        }
    }

    #[cfg(not(feature = "mlx"))]
    #[test]
    fn image_variants_reach_device_admission_without_mlx() {
        for family in ["qwen_image", "metal_qwen_image", "qwen_image-mlx"] {
            for variant in ["auto", "reference"] {
                let options = LoadOptions {
                    model_name: Some(family.into()),
                    model_variant: Some(variant.into()),
                    ..LoadOptions::default()
                };
                let error = AutoModel::load_model(
                    Device::Metal(0),
                    Path::new("checkpoint-must-not-be-opened"),
                    &options,
                )
                .err()
                .expect("MLX is unavailable");
                assert!(
                    matches!(error, Error::UnsupportedDevice(Device::Metal(0))),
                    "{family}/{variant}: {error}"
                );
            }
        }
    }

    #[test]
    fn explicit_execution_policy_is_rejected_before_unsupported_load() {
        for (name, device) in [
            ("pi05", Device::Cpu),
            ("pi05", Device::Cuda(0)),
            ("pi05-cuda", Device::Cuda(0)),
            ("pi05-hip", Device::Hip(0)),
            ("pi05", Device::Dcu(0)),
            ("pi05-dcu", Device::Dcu(0)),
            ("pi05", Device::Iluvatar(0)),
            ("pi05-iluvatar", Device::Iluvatar(0)),
            ("molmoact2", Device::Cpu),
            ("cosmos3-edge", Device::Metal(0)),
        ] {
            for policy in [ExecutionPolicy::Eager, ExecutionPolicy::PreferGraph, ExecutionPolicy::RequireGraph] {
                let options = LoadOptions {
                    model_name: Some(name.into()),
                    execution_policy: Some(policy),
                    ..LoadOptions::default()
                };
                let error = AutoModel::load_model(device, "checkpoint-must-not-be-opened", &options)
                    .err()
                    .expect("unsupported explicit execution policy must fail");
                assert_eq!(error.to_string(), Error::Other(format!(
                    "model {name} does not support execution_policy on {device}"
                )).to_string());
            }
        }
    }

    #[test]
    fn cuda_execution_policy_admission_matches_consuming_loaders() {
        for name in ["molmoact2", "molmoact2-cuda", "cuda_molmoact2", "cosmos3-edge", "cuda_cosmos3_edge"] {
            assert_eq!(supports_execution_policy(name, Device::Cuda(0)), cfg!(feature = "cuda"), "{name}");
        }
    }

    #[test]
    fn cuda_recipe_tuning_is_explicit_and_independent_of_directory() {
        let mut options = LoadOptions::default();
        let recipe = cuda_recipe_options(&options).unwrap();
        assert_eq!(recipe.cache_dir, None);
        assert!(!recipe.online_tune);
        options.autotune = true;
        assert!(cuda_recipe_options(&options).unwrap().online_tune);
        options.tuning_path = Some(PathBuf::from("custom-recipes"));
        let recipe = cuda_recipe_options(&options).unwrap();
        assert_eq!(recipe.cache_dir.as_deref(), Some("custom-recipes"));
        assert!(recipe.online_tune);
        options.autotune = false;
        assert!(!cuda_recipe_options(&options).unwrap().online_tune);
    }

    #[test]
    fn source_hardware_tactics_defer_to_the_native_toolkit_directory() {
        let options = LoadOptions {
            tuning_path: Some(PathBuf::from(
                "/checkout/configs/tuning/nvidia/thor-sm110/tactics.json",
            )),
            ..LoadOptions::default()
        };
        assert_eq!(cuda_recipe_options(&options).unwrap().cache_dir, None);

        let options = LoadOptions {
            tuning_path: Some(PathBuf::from("/checkpoint/tactics.json")),
            ..LoadOptions::default()
        };
        assert_eq!(
            cuda_recipe_options(&options).unwrap().cache_dir.as_deref(),
            Some("/checkpoint/tactics.recipes")
        );
    }

    #[test]
    fn metal_rejects_legacy_registry_before_device_or_checkpoint_access() {
        fn legacy_factory(
            _path: &Path,
            _device: Device,
            _backend: std::sync::Arc<dyn apxinf_core::Backend>,
            _options: &LoadOptions,
        ) -> Result<LoadedModel> {
            Err(Error::Contract("legacy test factory reached"))
        }
        registry::register("test_metal_admission_legacy", legacy_factory);
        let path = Path::new("checkpoint-must-not-be-opened");
        let options = LoadOptions {
            model_name: Some("test_metal_admission_legacy".into()),
            ..LoadOptions::default()
        };
        // The existing CPU generic-registry route remains callable.
        assert!(matches!(
            AutoModel::load_model(Device::Cpu, path, &options),
            Err(Error::Contract("legacy test factory reached"))
        ));
        for name in ["test_metal_admission_legacy", "llama", "qwen3_vl"] {
            let options = LoadOptions {
                model_name: Some(name.into()),
                ..LoadOptions::default()
            };
            assert!(
                matches!(
                    AutoModel::load_model(Device::Metal(0), path, &options),
                    Err(Error::UnsupportedDevice(Device::Metal(0)))
                ),
                "accepted {name}"
            );
        }
        // A variant neither bypasses the family requirement nor reaches a device.
        for name in ["llama", "qwen3_vl"] {
            let options = LoadOptions {
                model_name: Some(name.into()),
                model_variant: Some("bf16-compiled".into()),
                ..LoadOptions::default()
            };
            assert!(
                matches!(
                    AutoModel::load_model(Device::Metal(0), path, &options),
                    Err(Error::UnsupportedDevice(Device::Metal(0)))
                ),
                "accepted {name} with a variant"
            );
        }
    }

    #[cfg(feature = "hip")]
    #[test]
    fn hip_pi05_config_converts_frontend_overrides_field_for_field() {
        let frontend = crate::pi05::Pi05Config {
            num_views: 2,
            action_horizon: 10,
            flow_start_time: 0.5,
            ..crate::pi05::Pi05Config::default()
        };
        let config = hip_pi05_config(&frontend);
        assert_eq!(
            (
                config.num_views,
                config.action_horizon,
                config.flow_start_time
            ),
            (2, 10, 0.5)
        );
        assert_eq!(
            config.language,
            crate::hip_pi05::config::GemmaConfig::GEMMA_2B
        );
        assert_eq!(config.vocab_size, frontend.vocab_size);
        config.validate().unwrap();
    }

    /// The MiniMax-H3 and MiniMax-H3-Image loaders accept `model_variant` `auto` and `int8_convrot`; admission must let those reach them.
    #[test]
    fn minimax_h3_families_admit_their_model_variants() {
        for name in [
            "minimax-h3-image",
            "minimax-h3-image-cuda",
            "cuda_minimax_h3_image",
            "minimax-h3",
            "minimax-h3-cuda",
            "cuda_minimax_h3",
        ] {
            assert!(supports_model_variant(name, Device::Cuda(0)), "{name}");
        }
    }

    #[test]
    fn metal_variant_admission_is_family_and_device_specific() {
        // Metal defers to the registered family factory; other devices keep the list.
        for name in [
            "qwen3",
            "metal_qwen3",
            "qwen3-mlx",
            "metal_minicpm5",
            "minicpm5-mlx",
            "llama",
            "qwen3_vl",
            "qwen_image",
            "metal_qwen_image",
            "qwen_image-mlx",
        ] {
            assert!(supports_model_variant(name, Device::Metal(0)));
            assert!(!supports_model_variant(name, Device::Cpu));
            assert!(!supports_model_variant(name, Device::Cuda(0)));
        }
        for name in ["minicpm5", "cuda_minicpm5", "minicpm5-cuda"] {
            assert!(supports_model_variant(name, Device::Metal(0)));
            assert!(!supports_model_variant(name, Device::Cpu));
            assert!(supports_model_variant(name, Device::Cuda(0)), "{name}");
        }
        assert!(supports_model_variant("pi05-cuda", Device::Cuda(0)));
        assert!(supports_model_variant("pi05-hip", Device::Hip(0)));
        assert!(supports_model_variant("qwen_drive", Device::Cpu));
        assert!(supports_model_variant("smolvla", Device::Cuda(0)));
        assert!(supports_model_variant("smolvla_libero", Device::Cuda(0)));
        for name in [
            "walloss",
            "walloss-cuda",
            "wall-oss",
            "wall_oss_05-cuda",
            "gr00t",
            "gr00t-cuda",
            "Gr00tN1d7",
            "gr00t_n1_7-cuda",
            "pi0_fast",
            "pi0_fast-cuda",
            "pi0fast",
            "pi0fast-cuda",
        ] {
            assert!(supports_model_variant(name, Device::Cuda(0)), "{name}");
        }
    }

    /// Cosmos Policy answers under both the family name and the name it
    /// registers its factory as, and `cosmos-policy-cuda` reaches it through
    /// the stripped qualifier rather than an entry of its own.
    #[test]
    fn cosmos_policy_admits_every_spelling_of_its_family() {
        for name in ["cosmos-policy", "cosmos-policy-cuda", "cuda_cosmos_policy"] {
            assert!(supports_model_variant(name, Device::Cuda(0)), "{name}");
        }
    }

    /// MolmoAct2 answers under every spelling of its family, and an explicit `model_variant` passes the
    /// central admission and reaches the family loader, which alone decides what it accepts: `bf16` goes on
    /// to read the checkpoint config (missing in the empty directory), another variant is rejected by the
    /// loader with its own message, never by the central check.
    #[test]
    fn molmoact2_admits_every_spelling_and_leaves_the_variant_to_its_loader() {
        for name in ["molmoact2", "molmoact2-cuda", "cuda_molmoact2"] {
            assert!(supports_model_variant(name, Device::Cuda(0)), "{name}");
            let path = temporary_directory("molmoact2-admission");
            for (variant, family_error) in [("bf16", "MolmoAct2 config:"), ("fp16", "only the BF16 profile")] {
                let options = LoadOptions {
                    model_name: Some(name.into()),
                    model_variant: Some(variant.into()),
                    ..LoadOptions::default()
                };
                let error = match AutoModel::load_model(Device::Cuda(0), &path, &options) {
                    Ok(_) => panic!("an empty directory cannot load as MolmoAct2"),
                    Err(error) => error.to_string(),
                };
                assert!(
                    !error.contains("does not yet support model_variant"),
                    "model_name={name} model_variant={variant} was rejected before the family loader: {error}"
                );
                let expected = if cfg!(feature = "cuda") { family_error } else { "requires CUDA support" };
                assert!(error.contains(expected), "model_name={name} model_variant={variant}: {error}");
            }
            std::fs::remove_dir_all(path).unwrap();
        }
    }

    /// `Pi05Policy.from_pretrained(model_name="pi05-hip")` always sends a
    /// model_variant (`"auto"` by default). Both must pass admission and reach
    /// the PI0.5 loader; here that loader then fails for lack of a device or a
    /// checkpoint, which is fine — only the admission rejection is the bug.
    #[test]
    fn pi05_hip_alias_admits_auto_and_bf16_model_variants() {
        let path = temporary_directory("pi05-hip-admission");
        for variant in ["auto", "bf16"] {
            let options = LoadOptions {
                model_name: Some("pi05-hip".into()),
                model_variant: Some(variant.into()),
                ..LoadOptions::default()
            };
            let error = match AutoModel::load_model(Device::Hip(0), &path, &options) {
                Ok(_) => panic!("an empty directory cannot load as PI0.5"),
                Err(error) => error.to_string(),
            };
            assert!(
                !error.contains("does not yet support model_variant"),
                "model_variant={variant} was rejected before the PI0.5 loader: {error}"
            );
        }
        std::fs::remove_dir_all(path).unwrap();
    }

    /// `Gr00tN1d7` on HIP must resolve through the registry: detection reads
    /// `config.json:model_type`, the device suffix picks `Gr00tN1d7-hip`, and
    /// an `auto` or `bf16` model_variant passes admission so the request
    /// reaches this port's loader, which then rejects the empty directory --
    /// a rejection from routing instead is the bug this test catches.
    #[test]
    fn gr00t_hip_resolves_from_config_json_through_the_registry() {
        let path = temporary_directory("gr00t-hip-routing");
        std::fs::write(path.join("config.json"), r#"{"model_type": "Gr00tN1d7"}"#).unwrap();
        assert_eq!(
            AutoModel::detect_model_name(&path).unwrap(),
            "Gr00tN1d7",
            "detection must name the family from config.json"
        );
        #[cfg(feature = "hip")]
        {
            register_builtin_models();
            for name in ["Gr00tN1d7-hip", "gr00t-hip", "gr00t_n1_7-hip"] {
                assert!(registry::get(name).is_some(), "{name} is not registered");
            }
            for variant in ["auto", "bf16"] {
                let options = LoadOptions {
                    model_variant: Some(variant.into()),
                    ..LoadOptions::default()
                };
                let error = match AutoModel::load_model(Device::Hip(0), &path, &options) {
                    Ok(_) => panic!("an empty directory cannot load as GR00T"),
                    Err(error) => error.to_string(),
                };
                assert!(
                    !error.contains("does not yet support model_variant"),
                    "model_variant={variant} was rejected before the GR00T loader: {error}"
                );
                assert!(
                    !error.contains("no model implementation"),
                    "Gr00tN1d7 on HIP did not resolve to the registered factory: {error}"
                );
            }
        }
        std::fs::remove_dir_all(path).unwrap();
    }

    #[test]
    fn metal_variants_do_not_bypass_family_registration() {
        for family in ["llama", "qwen3_vl", "test_missing_metal_family"] {
            let options = LoadOptions {
                model_name: Some(family.into()),
                model_variant: Some("auto".into()),
                ..LoadOptions::default()
            };
            assert!(matches!(
                AutoModel::load_model(
                    Device::Metal(0),
                    Path::new("checkpoint-must-not-be-opened"),
                    &options,
                ),
                Err(Error::UnsupportedDevice(Device::Metal(0)))
            ));
        }
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn minicpm5_cuda_is_registered_and_admits_bf16() {
        register_builtin_models();
        assert!(registry::get("cuda_minicpm5").is_some());
        assert!(registry::get("minicpm5-cuda").is_some());
        for name in ["minicpm5", "cuda_minicpm5", "minicpm5-cuda"] {
            assert!(supports_model_variant(name, Device::Cuda(0)), "{name}");
        }
    }

    #[test]
    fn metal_names_resolve_without_double_prefixes() {
        for family in ["qwen3", "minicpm5"] {
            let expected = format!("metal_{family}");
            assert_eq!(metal_registry_name(family), expected);
            assert_eq!(metal_registry_name(&expected), expected);
            assert_eq!(metal_registry_name(&format!("{family}-mlx")), expected);
            #[cfg(all(feature = "mlx", target_os = "macos", target_arch = "aarch64"))]
            {
                register_builtin_models();
                assert!(registry::get(&expected).is_some());
            }
        }
        assert_eq!(metal_registry_name("llama"), "metal_llama");
    }

    fn temporary_directory(label: &str) -> PathBuf {
        let path = std::env::temp_dir().join(format!(
            "apxinf-auto-{label}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&path).unwrap();
        path
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn official_minicpm5_config_is_not_detected_as_llama() {
        let directory = temporary_directory("minicpm5-detection");
        std::fs::write(
            directory.join("config.json"),
            crate::cuda_minicpm5::official_config_json(),
        )
        .unwrap();
        assert_eq!(
            AutoModel::detect_model_name(&directory).unwrap(),
            "minicpm5"
        );

        std::fs::write(
            directory.join("config.json"),
            r#"{"model_type":"llama","hidden_size":4096,"num_hidden_layers":32}"#,
        )
        .unwrap();
        assert_eq!(AutoModel::detect_model_name(&directory).unwrap(), "llama");
        std::fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn pi05_backend_names_do_not_cross_devices() {
        let dir = temporary_directory("dcu-pi05");
        let config = dir.join("config.json");
        std::fs::write(&config, r#"{"type":"pi05"}"#).unwrap();
        assert_eq!(AutoModel::detect_model_name(&dir).unwrap(), "pi05");
        std::fs::write(&config, r#"{"type":"pi05","model_type":"qwen3_5"}"#).unwrap();
        assert_eq!(AutoModel::detect_model_name(&dir).unwrap(), "qwen3_5");
        for (device, name) in [
            (Device::Dcu(0), "pi05-hip"),
            (Device::Dcu(0), "pi05-cuda"),
            (Device::Dcu(0), "gr00t"),
            (Device::Hip(0), "pi05-dcu"),
            (Device::Maca(0), "pi05-dcu"),
            (Device::Maca(0), "pi05-hip"),
            (Device::Maca(0), "gr00t"),
            (Device::Iluvatar(0), "pi05-dcu"),
            (Device::Iluvatar(0), "pi05-hip"),
            (Device::Iluvatar(0), "pi05-cuda"),
            (Device::Iluvatar(0), "gr00t"),
            (Device::Hip(0), "pi05-iluvatar"),
            (Device::Maca(0), "pi05-iluvatar"),
        ] {
            let options = LoadOptions {
                model_name: Some(name.into()),
                ..Default::default()
            };
            assert!(matches!(AutoModel::load_model(device, &dir, &options),
                Err(Error::UnsupportedDevice(d)) if d == device));
        }
        #[cfg(not(feature = "dcu"))]
        for name in ["pi05", "pi05-dcu"] {
            let options = LoadOptions {
                model_name: Some(name.into()),
                model_variant: Some("bf16".into()),
                ..Default::default()
            };
            assert!(
                matches!(AutoModel::load_model(Device::Dcu(0), &dir, &options),
                Err(Error::Other(message)) if message.contains("enable the dcu feature"))
            );
        }
        #[cfg(not(feature = "iluvatar"))]
        for name in ["pi05", "pi05-iluvatar"] {
            let options = LoadOptions {
                model_name: Some(name.into()),
                model_variant: Some("bf16".into()),
                ..Default::default()
            };
            assert!(
                matches!(AutoModel::load_model(Device::Iluvatar(0), &dir, &options),
                Err(Error::Other(message)) if message.contains("enable the iluvatar feature"))
            );
        }
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn d3_package_is_not_misdetected_as_generic_qwen3_5() {
        let directory = temporary_directory("d3-detection");
        std::fs::write(directory.join("config.json"), r#"{"model_type":"qwen3_5"}"#).unwrap();
        std::fs::write(
            directory.join("decision_config.json"),
            r#"{"format_id":"d3-code-readout-v1"}"#,
        )
        .unwrap();

        assert_eq!(AutoModel::detect_model_name(&directory).unwrap(), "d3");
        std::fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn mflux_qwen_image_export_is_detected_without_config_json() {
        let directory = temporary_directory("qwen-image-detection");
        std::fs::create_dir(directory.join("transformer")).unwrap();
        std::fs::write(
            directory.join("transformer/model.safetensors.index.json"),
            r#"{"weight_map":{"txt_in.text_norm.weight":"0.safetensors",
                "modulation.layers.1.weight":"1.safetensors"}}"#,
        )
        .unwrap();

        assert_eq!(
            AutoModel::detect_model_name(&directory).unwrap(),
            "qwen_image"
        );
        std::fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn minimax_h3_image_package_is_detected_by_its_manifest() {
        let directory = temporary_directory("h3-image-detection");
        assert!(
            AutoModel::detect_model_name(&directory).is_err(),
            "no manifest and no config.json"
        );
        std::fs::write(directory.join(crate::cuda_minimax_h3_image::MANIFEST), "{}").unwrap();
        assert_eq!(
            AutoModel::detect_model_name(&directory).unwrap(),
            "minimax-h3-image"
        );
        std::fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn minimax_h3_package_is_detected_by_its_manifest_and_not_as_the_image_family() {
        let directory = temporary_directory("h3-detection");
        assert!(
            AutoModel::detect_model_name(&directory).is_err(),
            "no manifest and no config.json"
        );
        std::fs::write(directory.join(crate::cuda_minimax_h3::MANIFEST), "{}").unwrap();
        assert_eq!(
            AutoModel::detect_model_name(&directory).unwrap(),
            "minimax-h3"
        );
        std::fs::remove_dir_all(directory).unwrap();
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn minimax_h3_names_reach_the_h3_loader_and_not_the_image_loader() {
        // An empty directory has no manifest, so each loader stops at its own package check before any device is opened.
        let directory = temporary_directory("h3-explicit");
        for (name, mentions) in [
            ("minimax-h3", "apxinf_h3.json"),
            ("minimax-h3-cuda", "apxinf_h3.json"),
            ("cuda_minimax_h3", "apxinf_h3.json"),
            ("minimax-h3-image", "apxinf_h3_image.json"),
        ] {
            let options = LoadOptions {
                model_name: Some(name.into()),
                ..LoadOptions::default()
            };
            let error = AutoModel::load_model(Device::Cuda(0), &directory, &options)
                .err()
                .unwrap_or_else(|| panic!("{name}: an empty directory must not load"))
                .to_string();
            assert!(error.contains(mentions), "{name}: {error}");
        }
        std::fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn non_d3_qwen3_5_detection_is_unchanged() {
        let directory = temporary_directory("qwen35-detection");
        std::fs::write(directory.join("config.json"), r#"{"model_type":"qwen3_5"}"#).unwrap();

        assert_eq!(AutoModel::detect_model_name(&directory).unwrap(), "qwen3_5");
        std::fs::remove_dir_all(directory).unwrap();
    }
}
