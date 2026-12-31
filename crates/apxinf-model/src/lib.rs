//! LLM model architectures and abstractions.

#![cfg_attr(not(test), deny(unsafe_code))]

mod accelerator;
#[cfg(all(
    feature = "ascend-runtime",
    not(any(
        feature = "ascend-910b-bf16",
        feature = "ascend-910b-selective-int8",
        feature = "ascend-950-bf16",
        feature = "ascend-950-fp8",
        feature = "ascend-950-mxfp4"
    ))
))]
compile_error!(
    "Select one of ascend-910b-bf16, ascend-910b-selective-int8, ascend-950-bf16, \
     ascend-950-fp8 or ascend-950-mxfp4"
);

#[cfg(any(
    feature = "ascend-910b-bf16",
    feature = "ascend-910b-selective-int8",
    feature = "ascend-950-bf16",
    feature = "ascend-950-fp8",
    feature = "ascend-950-mxfp4"
))]
pub mod ascend_pi05;
pub mod asr_trait;
pub mod auto;
pub mod bounded_cache;
pub mod builtin;
pub mod cuda_cosmos_policy;
pub mod cuda_cosmos3_edge;
#[cfg(feature = "cuda")]
mod cuda_encoder_cache;
#[cfg(feature = "cuda")]
pub mod cuda_gpt_sovits;
#[cfg(feature = "cuda")]
pub mod cuda_minicpm5;
pub mod cuda_minimax_h3;
pub mod cuda_minimax_h3_image;
pub mod cuda_molmoact2;
#[cfg(feature = "cuda")]
pub mod cuda_xvla;
pub mod d3;
pub mod decision;
pub mod debug;
mod generation_config;
pub mod gr00t;
#[cfg(feature = "hip")]
pub mod hip_gr00t;
#[cfg(feature = "hip")]
pub mod hip_pi05;
#[cfg(feature = "dcu")]
pub mod dcu_pi05;
#[cfg(feature = "maca")]
pub mod maca_pi05;
pub mod image;
pub mod vision_preprocess;
pub mod llama;
pub mod llm_trait;
#[cfg(all(feature = "mlx", target_os = "macos", target_arch = "aarch64"))]
pub mod metal_clef;
#[cfg(all(feature = "mlx", target_os = "macos", target_arch = "aarch64"))]
pub mod metal_d3;
#[cfg(all(feature = "mlx", target_os = "macos", target_arch = "aarch64"))]
pub mod metal_minicpm5;
#[cfg(all(feature = "mlx", target_os = "macos", target_arch = "aarch64"))]
pub mod metal_qwen3;
#[cfg(all(feature = "mlx", target_os = "macos", target_arch = "aarch64"))]
pub mod metal_qwen_image;
#[cfg(all(feature = "mlx", target_os = "macos", target_arch = "aarch64"))]
pub mod metal_qwen3_tts;
#[cfg(all(feature = "mlx", target_os = "macos", target_arch = "aarch64"))]
mod mlx_decode;
pub mod pi05;
pub mod pi0fast;
pub mod profiling;
#[cfg(feature = "cuda")]
pub mod cuda_qwen3_asr;
#[cfg(feature = "cuda")]
pub mod qwen38;
#[cfg(feature = "cuda")]
pub mod cuda_qwen3_tts;
#[cfg(feature = "cuda")]
pub mod cuda_qwen35moe;
pub mod qwen3vl;
pub mod qwen_drive;
pub mod registry;
#[cfg(feature = "cuda")]
pub mod smolvla;
pub mod tts_trait;
pub mod video;
pub mod vla;
mod walloss;

pub use asr_trait::{
    AsrContract, AsrRequest, AsrSpec, AsrStopReason, AsrTrait, AsrTranscription, PreparedAsr,
};
pub use auto::{AscendPi05Overrides, AutoModel, LoadOptions, LoadedModel, ModelPrecision, SyntheticWeights};
pub use builtin::register_builtin_models;
pub use d3::{
    D3Config, D3DecisionConfig, D3PackageConfig, D3TextConfig, D3VisionConfig,
    D3_DEFAULT_TEXT_PROFILE_LIMIT, D3_DEFAULT_TEXT_PROFILE_TOKEN_BUDGET,
};
pub use decision::{
    CodeDecisionRuntime, DecisionInput, DecisionModel, DecisionOutput, DecisionQuestion,
    DecisionRuntime, DecisionSchema, DecisionScore, SchemaDecisionAnswer, SchemaDecisionOutput,
    SchemaDecisionRuntime, SchemaDecisionScore,
};
pub use debug::{DebugCapture, DebugConfig};
pub use image::{GeneratedImage, ImageRequest, ImageRuntime};
pub use video::{GeneratedVideo, VideoRequest, VideoRuntime};
pub use tts_trait::{
    GeneratedAudio, GptSovitsInputs, PreparedTts, Qwen3TtsBaseInputs, TtsCacheConfig, TtsCacheInfo,
    TtsContract, TtsExtension, TtsRequest, TtsRequestSpec, TtsTrait, TtsSampling, TtsSpec,
    gpt_sovits_inputs,
};
pub use generation_config::{GenerationConfigSource, GenerationOptions, SamplingMode};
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
pub use vla::{
    Action, ExecutionMode, ExecutionPolicy, ImageLayout, InferenceSpec, InitialLatent, Observation,
    PreparationStatus, PreparedInference, VisionObservation, VlaContract, VlaMetadata, VlaRequest,
    VlaRuntime,
};

/// Self-contained FP32 CPU PI0.5 port.
pub mod cpu_pi05;
