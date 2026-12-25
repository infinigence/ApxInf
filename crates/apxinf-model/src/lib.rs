//! Thin backward-compatible facade over `apxinf-model-api` and per-backend
//! `apxinf-models-*` crates.

#![cfg_attr(not(test), deny(unsafe_code))]

pub mod auto;
pub mod builtin;
pub mod llama;
pub mod profiling;
pub mod qwen3vl;
pub mod vision_preprocess;

pub use apxinf_model_api::{
    asr_trait, bounded_cache, debug, decision, generation_config, image, llm_trait, registry,
    tts_trait, video, vla,
};
pub use apxinf_models_cpu::cpu_pi05;
pub use apxinf_models_cuda::{
    cuda_cosmos3_edge, cuda_cosmos_policy, cuda_minimax_h3, cuda_minimax_h3_image, cuda_molmoact2,
    d3, gr00t, pi05, pi0fast, qwen_drive,
};
#[cfg(feature = "cuda")]
pub use apxinf_models_cuda::{
    cuda_gpt_sovits, cuda_minicpm5, cuda_qwen35moe, cuda_qwen3_asr, cuda_qwen3_tts, cuda_xvla,
    qwen38, smolvla,
};
#[cfg(feature = "dcu")]
pub use apxinf_models_dcu::dcu_pi05;
#[cfg(feature = "hip")]
pub use apxinf_models_hip::{hip_gr00t, hip_pi05};
#[cfg(feature = "maca")]
pub use apxinf_models_maca::maca_pi05;
#[cfg(all(feature = "mlx", target_os = "macos", target_arch = "aarch64"))]
pub use apxinf_models_mlx::{
    metal_clef, metal_d3, metal_minicpm5, metal_qwen3, metal_qwen3_tts, metal_qwen_image,
};

pub use asr_trait::{
    AsrContract, AsrRequest, AsrSpec, AsrStopReason, AsrTrait, AsrTranscription, PreparedAsr,
};
pub use auto::{AutoModel, LoadOptions, LoadedModel, ModelPrecision, SyntheticWeights};
pub use builtin::register_builtin_models;
pub use d3::{
    D3Config, D3DecisionConfig, D3PackageConfig, D3TextConfig, D3VisionConfig,
    D3_DEFAULT_TEXT_PROFILE_LIMIT, D3_DEFAULT_TEXT_PROFILE_TOKEN_BUDGET,
};
pub use debug::{DebugCapture, DebugConfig};
pub use decision::{
    CodeDecisionRuntime, DecisionInput, DecisionModel, DecisionOutput, DecisionQuestion,
    DecisionRuntime, DecisionSchema, DecisionScore, SchemaDecisionAnswer, SchemaDecisionOutput,
    SchemaDecisionRuntime, SchemaDecisionScore,
};
pub use generation_config::{GenerationConfigSource, GenerationOptions, SamplingMode};
pub use image::{GeneratedImage, ImageRequest, ImageRuntime};
#[cfg(feature = "cuda")]
pub use llama::{DecodeGraph, DecodeGraphConfig, DecodeGraphWeights, DecodeLayerWeights};
pub use llama::{GeneralLlama, KVCache, LlamaModel, LlamaWeights, TransformerLayer};
pub use llm_trait::{
    generate_streaming, generate_streaming_with_options, GeneratedToken, GenerationCancellation,
    GenerationOutput, GenerationRequest, ImageInput, LlmCapabilities, LlmInput, LlmTrait,
    TextCompilationScope, TextPreparationState, TextPreparationStatus,
};
pub use pi05::{Pi05Config, Pi05PerformanceProfile};
pub use profiling::GenerationProfile;
pub use qwen3vl::{GeneralQwen3VL, Qwen3VLConfig, Qwen3VLTextWeights};
pub use qwen_drive::QwenDriveConfig;
#[cfg(feature = "cuda")]
pub use qwen_drive::QwenDriveModelRunner;
pub use registry::{get, list, register};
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
