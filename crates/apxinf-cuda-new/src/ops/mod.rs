//! Semantic CUDA APIs with selection and native state behind L1.

pub mod attention;
pub mod cache;
pub mod code2wav;
pub mod conv;
pub mod conv1d;
pub mod conv2d;
pub mod elementwise;
pub mod embedding;
pub mod gather;
pub mod gdn;
pub mod gemm;
pub mod norm;
pub mod moe;
pub mod pillow_bicubic;
pub mod pointwise;
pub mod prefetch;
pub mod preprocess;
pub mod qk_norm_rope;
pub use qk_norm_rope::{
    cache_append_row, fused_key_norm_rope, k_norm_rope_offset, qk_norm_rope, qk_norm_rope_pair,
    split_norm_rope_query_no_gate, split_q_norm_rope_offset,
};
pub mod quantization;
pub mod relative_attention;
pub mod rope;
pub mod sampling;
pub mod tensor_metadata;
pub(crate) mod validation;
mod volume;
pub mod whisper_frontend;

// Keep these crate-private aliases while graph/workspace and unit tests still
// refer to the GEMM implementation through `crate::ops`.
#[cfg(test)]
pub(crate) use attention::{
    contracts as attention_contracts, execution as attention_execution,
    normalize_kv_cache_attention, normalize_segmented_attention,
};
#[cfg(test)]
pub(crate) use gemm::contracts;
#[cfg(test)]
pub(crate) use gemm::gemm_execution as execution;

pub use crate::workspace::{ExecutionSession, GraphWorkspace};
pub use attention::{
    apply_output_gate, gate_quantize, gate_quantize_projection, split_query_and_gate,
    OutputGateArgs, OutputGateNumerics,
    OutputGateSource,
};
pub use attention::{
    attention, decode_attention, decode_attention_dynamic,
    decode_attention_dynamic_workspace_bytes, decode_attention_workspace_bytes,
    kv_cache_attention, segmented_attention, AttentionArgs, AttentionInput, AttentionMask,
    AttentionNumerics, AttentionPolicy, KvCacheAttentionArgs, KvCacheDecodeMeta,
    PreparedBf16Attention, SegmentedAttentionArgs,
};
pub use cache::core::{append as cache_append, concat_rows, copy_tensor, reserve_prefix};
pub use code2wav::{
    add_bias_residual, channel_scale, clamp, rms_norm_hf, snake_beta as codec_snake_beta,
    snake_beta_bias, window_attention,
};
pub use conv1d::{conv1d, Conv1dAccumulation, Conv1dArgs, Conv1dSemantic};
pub use conv2d::{conv2d, Conv2dArgs};
pub use elementwise::add_into;
pub use elementwise::core::{
    activation as elementwise_activation, add as elementwise_add, add_bias as elementwise_add_bias,
    mul as elementwise_mul, scale as elementwise_scale, ElementwiseActivation,
};
pub use gather::{
    embedding_gather, gather, EmbeddingScale, GatherArgs, GatherSemantic,
    PatchGeometry as GatherPatchGeometry,
};
pub use gdn::{
    gdn_causal_conv_forward, gdn_causal_conv_l2norm_step, gdn_causal_conv_step, gdn_chunk_scan,
    gdn_continue, gdn_conv_prepare,
    gdn_decay_and_beta, gdn_decay_and_beta_seq_pair, gdn_first_prefill, gdn_gated_norm,
    gdn_gated_norm_quantize_only, gdn_l2_normalize_heads, gdn_prefill,
    gdn_prefill_workspace_bytes, gdn_prepare_prefill, gdn_recurrent_decay_step, gdn_recurrent_step,
    gdn_state_elements,
    GdnChunkScanArgs, GdnChunkScanInput, GdnContinuationArgs, GdnDecayAndBetaArgs,
    GdnFirstPrefillArgs, GdnGate, GdnGatedNormArgs, GdnQuantizedOutput,
};
pub use gemm::{
    gemm, gemm_bias, gemm_bias_gelu, gemm_bias_residual, gemm_geglu, gemm_gelu_exact,
    gemm_relu_squared, gemm_swiglu,
    gemv, gemv_bias, gemv_multi, gemv_residual, gemv_stream, gemv_stream_pair,
    gemv_stream_quantized, gemv_unpacked_block_scaled, unpack_block_scaled_activation,
    GemvTarget,
    pack_swiglu_weight_host, BlockQuantizedPairArgs, BlockQuantizedSwiGluArgs, GemmArgs,
    GemmBiasArgs,
    GemmBiasGeluArgs, GemmBiasResidualArgs, GemmGegluArgs, GemmNumerics, GemmPolicy,
    GemmQuantization, GemmSwiGluArgs, GemmWeightLayout, GemvArgs, GemvBiasArgs, GemvBlockScales,
    OutputMajorSlot, RepackedWeight, WeightVersion,
};
pub use norm::{
    channel_l2_norm, channel_l2_norm_silu, fused_add_channel_l2_norm_silu, fused_add_norm, norm,
    residual_add, rms_norm_add_quantize, Affine, BiasOrder, ChannelL2NormArgs, FusedAddChannelL2NormArgs,
    FusedAddNormArgs, NormArgs, NormKind, NormNumerics, QuantOut, ResidualAddArgs, ResidualGate,
};
pub use pointwise::{
    pointwise, swiglu_into, PointwiseActivation, PointwiseArgs, PointwiseSemantic,
};
pub use prefetch::{
    l2_prefetch, l2_prefetch_join, l2_prefetch_ranges, l2_prefetch_ranges_untracked,
    l2_prefetch_wait, L2PrefetchTicket,
    L2_PREFETCH_MAX_REGIONS,
};
pub use preprocess::{
    transpose_pad_channels, vision_position, vision_position_staged, VisionPositionArgs,
};
pub use quantization::{
    block_quantize, block_scale_buffer_bytes, pack_block_scales, quantization, quantize_per_tensor,
    BlockQuantizationArgs, BlockQuantizationSemantic, PackBlockScalesArgs, QuantizationArgs,
    QuantizationSemantic, ScaleLayout,
};
pub use relative_attention::{relative_attention, RelativeAttentionArgs};
pub use rope::apply_vision_2d as rope_apply_vision_2d;
pub use rope::{
    decode_rope, decode_rotation, execute_batched as rope_apply_batched,
    execute_fractional_mrope as rope_apply_fractional_mrope,
    execute_fractional_mrope_into as rope_apply_fractional_mrope_into,
    execute_mrope as rope_apply_mrope, multimodal_rope, partial_rope, rms_norm_apply_precomputed,
    rope, rotary_dim, split_grouped_qkv, split_qk_axial_rope_with_frequencies,
    split_qkv_axial_rope, split_qkv_cache, split_qkv_mrope_cache, split_qkv_rope_append,
    AxialRopeArgs, AxialRopeNumerics, DecodeRopeArgs, DecodeRotationArgs, DecodeRotationPosition,
    GroupedQkvRopeArgs, MropeCacheArgs, MultimodalRopeArgs, QkvCacheRopeArgs, RopeArgs, RopeSemantic,
};
pub use conv1d::vocoder::{
    conv1d as vocoder_conv1d, conv_transpose1d, snake_beta, Conv1dArgs as VocoderConv1dArgs,
    Conv1dPadding, ConvTranspose1dArgs, SnakeBetaArgs,
};
pub use volume::{
    patch_conv3d_available, prepare_patch_conv3d, rgb_patch2x2, Conv3dArgs, Conv3dPolicy,
    PatchConv3dPlan, PreparedConv3d, Unfold3dGeometry,
};
pub use sampling::{argmax, exponential_race_sample, ArgmaxArgs, ExponentialRaceArgs,
    EXPONENTIAL_RACE_MAX_TOP_K, EXPONENTIAL_RACE_MAX_VOCAB};
pub use cache::write_kv_cache_token;
pub use elementwise::{argmax_rows, fill_zero, mean_rows};
pub use embedding::sinusoidal_embedding_table;

/// Run a fixed-shape forward pass that may tune and create native executions.
pub fn prepare_with_session<T>(
    session: &ExecutionSession,
    operation: impl FnOnce() -> apxinf_core::Result<T>,
) -> apxinf_core::Result<T> {
    crate::workspace::prepare_with_session(session, operation)
}

/// Run the same prepared forward pass without allocating or tuning.
/// Enqueues are asynchronous; synchronize at the outer execution boundary.
pub fn with_session<T>(
    session: &ExecutionSession,
    operation: impl FnOnce() -> apxinf_core::Result<T>,
) -> apxinf_core::Result<T> {
    crate::workspace::with_session(session, operation)
}

/// Session-aware scratch storage for direct-launch operators.
pub fn scratch_buffer(
    ctx: &crate::CudaContext,
    bytes: usize,
) -> apxinf_core::Result<crate::CudaBuffer> {
    crate::workspace::output_buffer(ctx, bytes)
}

/// Session-aware scratch storage that is explicitly cleared before use.
pub fn scratch_buffer_zeroed(
    ctx: &crate::CudaContext,
    bytes: usize,
) -> apxinf_core::Result<crate::CudaBuffer> {
    crate::workspace::output_buffer_zeroed(ctx, bytes)
}

/// Session-aware scratch storage with only each group's unused tail cleared.
pub fn scratch_buffer_tail_zeroed(
    ctx: &crate::CudaContext,
    groups: usize,
    group_bytes: usize,
    used_bytes: usize,
) -> apxinf_core::Result<crate::CudaBuffer> {
    crate::workspace::output_buffer_tail_zeroed(ctx, groups, group_bytes, used_bytes)
}
#[cfg(test)]
mod tests;

mod recurrence;
pub use recurrence::{F64RecurrenceState, PreparedRecurrence, RecurrenceCoefficients};

mod reduction;
pub use reduction::PreparedIndexedMean;

pub use moe::{routed_moe_route,routed_moe_route_topk,routed_moe_combine,routed_moe_add_shared,routed_moe_quantized_experts,Nvfp4ExpertProjection,RoutedMoeRouteArgs,RoutedMoeRouteTopkArgs,RoutedMoeCombineArgs,RoutedMoeAddSharedArgs,RoutedMoeNvfp4ExpertsArgs,RoutedMoeConfig};

pub use moe::{route_topk_reference,combine_reference as routed_moe_combine_reference};
