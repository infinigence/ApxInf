//! Zero-GPU model contracts, modality traits, registry, and pure control-plane
//! state machines.
//!
//! This crate intentionally forbids any dependency on GPU backend crates
//! (`apxinf-cuda-new`, `apxinf-hip`, `apxinf-dcu`, `apxinf-maca`, `apxinf-mlx`,
//! `apxinf-coreml`) or concrete model implementations (`apxinf-models-*`).

#![cfg_attr(not(test), deny(unsafe_code))]

pub mod asr_trait;
pub mod auto;
pub mod bounded_cache;
pub mod debug;
pub mod decision;
pub mod generation_config;
pub mod image;
pub mod llm_trait;
pub mod pi05_config;
pub mod profiling;
pub mod registry;
pub mod tts_trait;
pub mod video;
pub mod vision_preprocess;
pub mod vla;

pub use asr_trait::{
    AsrContract, AsrRequest, AsrSpec, AsrStopReason, AsrTrait, AsrTranscription, PreparedAsr,
};
pub use auto::{
    cuda_recipe_options, AutoModel, CudaRecipeOptions, LoadOptions, LoadedModel, ModelPrecision,
    SyntheticWeights,
};
pub use debug::{DebugCapture, DebugConfig};
pub use decision::{
    CodeDecisionRuntime, DecisionInput, DecisionModel, DecisionOutput, DecisionQuestion,
    DecisionRuntime, DecisionSchema, DecisionScore, SchemaDecisionAnswer, SchemaDecisionOutput,
    SchemaDecisionRuntime, SchemaDecisionScore,
};
pub use generation_config::{GenerationConfigSource, GenerationOptions, SamplingMode};
pub use image::{GeneratedImage, ImageRequest, ImageRuntime};
pub use llm_trait::{
    generate_streaming, generate_streaming_with_options, GeneratedToken, GenerationCancellation,
    GenerationOutput, GenerationRequest, ImageInput, LlmCapabilities, LlmInput, LlmTrait,
    TextCompilationScope, TextPreparationState, TextPreparationStatus,
};
pub use pi05_config::{
    GemmaVariantConfig, ModelVariantChoice, Pi05Config, Pi05PerformanceProfile,
};
pub use profiling::GenerationProfile;
pub use registry::{get, list, register, DeviceKind};
pub use tts_trait::{
    gpt_sovits_inputs, GeneratedAudio, GptSovitsInputs, PreparedTts, Qwen3TtsBaseInputs,
    TtsCacheConfig, TtsCacheInfo, TtsContract, TtsExtension, TtsRequest, TtsRequestSpec,
    TtsSampling, TtsSpec, TtsTrait,
};
pub use video::{GeneratedVideo, VideoRequest, VideoRuntime};
pub use vla::{
    Action, ActionContract, ActionMetadata, ActionRequest, ActionRuntime, ExecutionMode,
    ExecutionPolicy, ImageLayout, InferenceSpec, InitialLatent, Observation, PreparationStatus,
    PrepareEffect, PrepareEvent, PrepareState, PrepareStateMachine, PreparedInference,
    VisionObservation, VlaContract, VlaMetadata, VlaRequest, VlaRuntime,
};
