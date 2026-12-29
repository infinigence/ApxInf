mod attention;
pub(crate) mod contracts;
pub(crate) mod execution;
mod gates;
mod kv_cache_attention;
mod segmented_attention;
mod softmax;
mod scalar_order;

pub use attention::attention;
pub use scalar_order::kv_cache_attention_scalar_order;
pub use contracts::{
    AttentionArgs, AttentionInput, AttentionMask, AttentionNumerics, AttentionPolicy,
};
pub use gates::{
    OutputGateArgs, OutputGateNumerics, OutputGateSource, apply_output_gate, split_query_and_gate,
    apply_output_gate_quantized_f16, split_query_and_gate_norm_f16,
    projected_query_norm_f16, projected_gate_fp8,
};
pub use kv_cache_attention::{
    KvCacheAttentionArgs, KvCacheDecodeMeta, KvCacheDecodePositions, decode_attention,
    decode_attention_dynamic, decode_attention_dynamic_workspace_bytes,
    decode_attention_workspace_bytes, kv_cache_attention,
};
pub use segmented_attention::{SegmentedAttentionArgs, segmented_attention};
pub use softmax::softmax;

#[cfg(test)]
pub(crate) use kv_cache_attention::normalize as normalize_kv_cache_attention;
#[cfg(test)]
pub(crate) use segmented_attention::normalize as normalize_segmented_attention;

mod materialized_bf16;
pub use materialized_bf16::PreparedBf16Attention;
