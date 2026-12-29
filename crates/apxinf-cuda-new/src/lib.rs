pub mod backend;
pub mod buffer;
pub mod context;
pub mod cublas;
pub mod device_caps;
mod ffi;
mod graph;
mod kv_cache;
pub mod nvtx;
pub mod phase;
pub mod profiler;
pub mod runtime;
pub mod sampling;
pub mod stream;
pub mod transfers;
mod whisper_frontend;
mod workspace;

#[cfg(test)]
pub(crate) static CUDA_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

pub use backend::CudaNewBackend;
pub use buffer::{CudaBuffer, CudaDeviceAddress, HostMappedBuffer, PinnedRegion};
pub use context::CudaContext;
pub use cublas::{CublasHandle, CublasTranspose};
pub use device_caps::{CudaArchFamily, CudaDeviceCaps};
pub use graph::{
    capture, capture_clamped_switches_with_workspace, capture_switch,
    capture_switch_with_workspace, capture_while, capture_while_with_clamped_switches,
    device_meta, CapturedGraph, WhileGraph, WhileHandle,
};
pub use whisper_frontend::{
    stream_ordered_upload, to_device_f32, whisper_add, whisper_add_layer_norm, whisper_argmax,
    whisper_cross_attn_decode, whisper_cross_attn_decode_supported, whisper_cross_attn_reorder,
    whisper_embed_add, whisper_embed_add_layer_norm, whisper_frames, whisper_gather,
    whisper_gather_into, whisper_gemv, whisper_gemv_supported, whisper_geometry, whisper_log_mel,
    whisper_power, whisper_qkv_split, whisper_qkv_split_into,
    whisper_qkv_split_scale_append_into, whisper_qkv_split_scale_into, whisper_scale,
    whisper_while_graph_create, WhisperDecodeAdvance, WhisperDecodeResult,
};
pub use kv_cache::CudaKvCache;
pub use ops::norm::norm;
pub use ops::{
    attention, channel_l2_norm, channel_l2_norm_silu, concat_rows, decode_rope, decode_rotation,
    fused_add_channel_l2_norm_silu, fused_add_norm, gather, kv_cache_attention, multimodal_rope,
    pointwise, quantization, reserve_prefix, residual_add, rope, segmented_attention,
    split_grouped_qkv, split_qkv_axial_rope, split_qkv_cache, split_qkv_mrope_cache,
    split_qkv_rope_append,
    vision_position, Affine, ArgmaxArgs, AttentionArgs, AttentionInput, AttentionMask,
    AttentionPolicy, AxialRopeArgs, AxialRopeNumerics, BiasOrder, ChannelL2NormArgs,
    DecodeRopeArgs, DecodeRotationArgs, DecodeRotationPosition, EmbeddingScale, ExecutionSession,
    FusedAddChannelL2NormArgs, FusedAddNormArgs, GatherArgs, GatherPatchGeometry, GatherSemantic,
    GraphWorkspace, GroupedQkvRopeArgs, KvCacheAttentionArgs, KvCacheDecodeMeta, MropeCacheArgs,
    MultimodalRopeArgs, NormArgs, NormKind, NormNumerics, PointwiseActivation, PointwiseArgs,
    PointwiseSemantic, QkvCacheRopeArgs, QuantOut, QuantizationArgs, QuantizationSemantic,
    ResidualAddArgs, RopeArgs, RopeSemantic, SegmentedAttentionArgs, VisionPositionArgs,
};
pub use phase::PreparedPhase;
pub use stream::{CudaEvent, CudaStream};
pub use workspace::ProviderWorkspace;

pub mod ops;
pub use ops::{Conv3dArgs, Conv3dPolicy, PreparedConv3d, Unfold3dGeometry};

/// Whether the SM110 native NVFP4 GEMM+SwiGLU implementation is available.
///
/// The name describes the mathematical operator rather than its current model
/// consumer. Unsupported targets use the unfused GEMM + SwiGLU fallback.
pub const NVFP4_GEMM_SWIGLU: bool = cfg!(apxinf_nvfp4_gemm_swiglu);

/// Whether this build compiled the allocation-free FA2 decode kernel
/// (`apxinf_decode_attention`). When `false` that ABI returns
/// `APXINF_STATUS_UNSUPPORTED`, so callers must use the generic attention path.
///
/// Like [`NVFP4_GEMM_SWIGLU`], this is a zero-cost compile-time constant
/// carrying a build-time cfg across the crate boundary.
pub const FA2_DECODE: bool = cfg!(apxinf_fa2_decode);

pub use ops::{F64RecurrenceState, PreparedRecurrence, RecurrenceCoefficients};

pub use ops::PreparedIndexedMean;

pub use ops::{
    conv_transpose1d, snake_beta, vocoder_conv1d, Conv1dPadding, ConvTranspose1dArgs,
    SnakeBetaArgs, VocoderConv1dArgs,
};

pub use ops::rms_norm_apply_precomputed;

/// BF16 staged exact-erf GELU GEMM.
pub use ops::gemm_gelu_exact;

pub use ops::moe::{routed_moe_route,routed_moe_route_topk,routed_moe_combine,routed_moe_add_shared,routed_moe_quantized_experts,Nvfp4ExpertProjection,RoutedMoeRouteArgs,RoutedMoeRouteTopkArgs,RoutedMoeCombineArgs,RoutedMoeAddSharedArgs,RoutedMoeNvfp4ExpertsArgs,RoutedMoeConfig,RoutePlan,RoutedMoeSemantic,SharedExpertOutput};
