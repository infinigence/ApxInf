//! Unified, backend-neutral model loading facade driven by [`crate::registry`].

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use apxinf_core::{DType, Device, Error, Result, Tensor};

use crate::asr_trait::{AsrRequest, AsrTrait, AsrTranscription};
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
use crate::pi05_config::Pi05Config;
use crate::profiling::GenerationProfile;
use crate::registry::{self, DeviceKind};
use crate::tts_trait::{GeneratedAudio, TtsRequest, TtsTrait};
use crate::video::{GeneratedVideo, VideoRequest, VideoRuntime};
use crate::vla::{
    Action, ActionRequest, ActionRuntime, ExecutionPolicy, InferenceSpec, PreparedInference,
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
    /// Family-owned load-time overrides that do not belong on the universal
    /// `LoadOptions` struct. Families that do not recognize a key must fail
    /// closed rather than ignoring it.
    pub family_overrides: BTreeMap<String, String>,
}

impl LoadOptions {
    /// Fail closed when a model family does not accept any `family_overrides`.
    pub fn reject_family_overrides(&self, model: &str) -> Result<()> {
        if let Some(first) = self.family_overrides.keys().next() {
            return Err(Error::Other(format!(
                "model {model} does not accept family_overrides key `{first}`"
            )));
        }
        Ok(())
    }
}

/// A loaded model across the 7 orthogonal runtime modalities.
pub enum LoadedModel {
    Text {
        model: Box<dyn LlmTrait>,
        generation_defaults: GenerationOptions,
    },
    Action(Box<dyn ActionRuntime>),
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
            Self::Action(_) => Err(Error::Other("loaded model is action, not text".into())),
            Self::Decision(_) => Err(Error::Other("loaded model is decision, not text".into())),
            Self::Image(_) => Err(Error::Other("loaded model is image, not text".into())),
            Self::Video(_) => Err(Error::Other("loaded model is video, not text".into())),
            Self::Tts(_) => Err(Error::Other("loaded model is tts, not text".into())),
            Self::Asr(_) => Err(Error::Other("loaded model is asr, not text".into())),
        }
    }

    pub fn action(&self) -> Result<&dyn ActionRuntime> {
        match self {
            Self::Action(model) => Ok(&**model),
            Self::Text { .. } => Err(Error::Other("loaded model is text, not action".into())),
            Self::Decision(_) => Err(Error::Other("loaded model is decision, not action".into())),
            Self::Image(_) => Err(Error::Other("loaded model is image, not action".into())),
            Self::Video(_) => Err(Error::Other("loaded model is video, not action".into())),
            Self::Tts(_) => Err(Error::Other("loaded model is tts, not action".into())),
            Self::Asr(_) => Err(Error::Other("loaded model is asr, not action".into())),
        }
    }

    /// Transition alias for [`Self::action`].
    pub fn vla(&self) -> Result<&dyn ActionRuntime> {
        self.action()
    }

    pub fn decision_model_mut(&mut self) -> Result<&mut DecisionModel> {
        match self {
            Self::Decision(model) => Ok(model),
            Self::Text { .. } => Err(Error::Other("loaded model is text, not decision".into())),
            Self::Action(_) => Err(Error::Other("loaded model is action, not decision".into())),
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
            Self::Action(_) => Err(Error::Other("loaded model is action, not decision".into())),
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
            Self::Action(_) => Err(Error::Other("loaded model is action, not decision".into())),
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
            Self::Action(_) => Err(Error::Other("loaded model is action, not decision".into())),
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
            Self::Action(_) => Err(Error::Other("loaded model is action, not text".into())),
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
            Self::Action(_) => Err(Error::Other(
                "action models do not use autoregressive generation defaults".into(),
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
            Self::Action(_) => Err(Error::Other("loaded model is action, not text".into())),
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
            Self::Action(_) => Err(Error::Other("loaded model is action, not image".into())),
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
            Self::Action(_) => Err(Error::Other("loaded model is action, not video".into())),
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
            Self::Action(_) => Err(Error::Other("loaded model is action, not tts".into())),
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
            Self::Action(_) => Err(Error::Other("loaded model is action, not asr".into())),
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

    pub fn infer(&self, request: &ActionRequest<'_>) -> Result<Action> {
        self.vla()?.infer(request)
    }

    /// Run VLA inference and copy the action to host as `f32`. Convenience for
    /// callers that need host values without holding a backend handle.
    pub fn infer_host_f32(&self, request: &ActionRequest<'_>) -> Result<Vec<f32>> {
        self.vla()?.infer_host_f32(request)
    }

    /// Run a VLA inference with optional model-local phase timings.
    pub fn infer_host_f32_profiled(
        &self,
        request: &ActionRequest<'_>,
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
    /// [`ActionRuntime::infer_action_tokens`]).
    pub fn infer_action_tokens(
        &self,
        request: &ActionRequest<'_>,
        stop_token: Option<u32>,
    ) -> Result<Tensor> {
        self.vla()?.infer_action_tokens(request, stop_token)
    }

    /// Token-only inference with a request limit bounded by model capacity.
    pub fn infer_action_tokens_with_limit(
        &self,
        request: &ActionRequest<'_>,
        stop_token: Option<u32>,
        max_new_tokens: Option<usize>,
    ) -> Result<Tensor> {
        self.vla()?
            .infer_action_tokens_with_limit(request, stop_token, max_new_tokens)
    }

    pub fn calibration_amax(&self, request: &ActionRequest<'_>) -> Result<BTreeMap<String, f32>> {
        self.vla()?.calibration_amax(request)
    }

    /// Calibration capture that a token decoder may end at `stop_token`.
    pub fn calibration_amax_stop(
        &self,
        request: &ActionRequest<'_>,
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
        sample: &ActionRequest<'_>,
        policy: crate::ExecutionPolicy,
    ) -> Result<Box<dyn PreparedInference>> {
        self.vla()?.prepare_for(sample, policy)
    }

    pub fn clear_prepared(&self) -> Result<()> {
        self.vla()?.clear_prepared()
    }
}

/// Stateless unified frontend. It dispatches strictly through
/// [`crate::registry`] so this crate stays free of backend dependencies.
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
        // Decision 3.0 / Clef preserve the base Qwen3.5 model_type in config.json.
        if model_dir.join("joint_head_config.json").is_file() {
            return Ok("clef".to_owned());
        }
        // Package-manifest detectors registered by model crates (e.g. MiniMax-H3).
        for detector in registry::package_detectors() {
            if let Some(name) = detector(model_dir)? {
                return Ok(name);
            }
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
        for detector in registry::config_detectors() {
            if let Some(name) = detector(&config) {
                return Ok(name.to_owned());
            }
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

    /// Load any supported model through one backend-neutral entry point.
    ///
    /// By default, [`Self::detect_model_name`] selects the registry name.
    /// Set [`LoadOptions::model_name`] only when a checkpoint needs an explicit
    /// registry-name override.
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

        if options.execution_policy.is_some()
            && !registry::supports_execution_policy(model_name, device)
        {
            return Err(Error::Other(format!(
                "model {model_name} does not support execution_policy on {device}"
            )));
        }

        if !options.family_overrides.is_empty()
            && !registry::supports_family_overrides(model_name, device)
        {
            options.reject_family_overrides(model_name)?;
        }

        if suffix_conflicts_with_device(model_name, device) {
            return Err(Error::UnsupportedDevice(device));
        }

        let kind = DeviceKind::from(device);
        if let Some(direct) = registry::get_direct(kind, model_name) {
            let mut loaded = direct(path, device, options)?;
            finalize_generation_defaults(&mut loaded, path, options)?;
            return Ok(loaded);
        }

        if matches!(device, Device::Dcu(_) | Device::Maca(_)) {
            return Err(Error::UnsupportedDevice(device));
        }

        let device_name = match device {
            Device::Cuda(_) => Some("cuda"),
            Device::Hip(_) => Some("hip"),
            Device::Dcu(_) | Device::Maca(_) | Device::Metal(_) | Device::Cpu => None,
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

        let backend = if matches!(device, Device::Cuda(_)) {
            let recipe = cuda_recipe_options(options)?;
            registry::create_backend_with_recipe_options(
                device,
                recipe.online_tune,
                recipe.cache_dir,
            )?
        } else {
            registry::create_backend_with_recipe_options(device, options.autotune, None)?
        };
        let mut loaded = factory(path, device, backend, options)?;
        finalize_generation_defaults(&mut loaded, path, options)?;
        Ok(loaded)
    }
}

fn finalize_generation_defaults(
    loaded: &mut LoadedModel,
    path: &Path,
    options: &LoadOptions,
) -> Result<()> {
    if let LoadedModel::Text {
        generation_defaults,
        ..
    } = loaded
    {
        let model_defaults = load_generation_options(path, &options.generation_config)?;
        let defaults = model_defaults.overlay(&options.generation_overrides);
        // Reject malformed model/deployment values at load time rather
        // than waiting for the first generation request.
        defaults.resolve()?;
        *generation_defaults = defaults;
    }
    Ok(())
}

fn suffix_conflicts_with_device(model_name: &str, device: Device) -> bool {
    if model_name.ends_with("-cuda") && !matches!(device, Device::Cuda(_)) {
        return true;
    }
    if model_name.ends_with("-hip") && !matches!(device, Device::Hip(_)) {
        return true;
    }
    if model_name.ends_with("-dcu") && !matches!(device, Device::Dcu(_)) {
        return true;
    }
    if model_name.ends_with("-maca") && !matches!(device, Device::Maca(_)) {
        return true;
    }
    if model_name.ends_with("-mlx") && !matches!(device, Device::Metal(_)) {
        return true;
    }
    false
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CudaRecipeOptions {
    pub cache_dir: Option<String>,
    pub online_tune: bool,
}

pub fn cuda_recipe_options(options: &LoadOptions) -> Result<CudaRecipeOptions> {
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
pub fn metal_registry_name(model_name: &str) -> String {
    if model_name.starts_with("metal_") {
        model_name.to_owned()
    } else {
        format!(
            "metal_{}",
            model_name.strip_suffix("-mlx").unwrap_or(model_name)
        )
    }
}
