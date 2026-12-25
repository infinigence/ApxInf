mod attention;
pub(crate) mod contracts;
pub(crate) mod execution;
mod gates;
mod grouped_prefill;
mod kv_cache_attention;
mod packed_bf16_attention72;
mod segmented_attention;
mod short_cross;
mod softmax;

pub use grouped_prefill::GroupedBf16Prefill;
pub use packed_bf16_attention72::PackedBf16Attention72;
pub use short_cross::ShortCrossAttention;

pub use attention::attention;
pub use contracts::{
    AttentionArgs, AttentionInput, AttentionMask, AttentionNumerics, AttentionPolicy,
};
pub use gates::{
    OutputGateArgs, OutputGateNumerics, OutputGateSource, apply_output_gate, split_query_and_gate,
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
