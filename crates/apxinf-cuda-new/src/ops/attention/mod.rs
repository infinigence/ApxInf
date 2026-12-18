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
    apply_output_gate, split_query_and_gate, OutputGateArgs, OutputGateNumerics, OutputGateSource,
};
pub use kv_cache_attention::{
    decode_attention, decode_attention_workspace_bytes, kv_cache_attention, KvCacheAttentionArgs,
    KvCacheDecodeMeta,
};
pub use segmented_attention::{segmented_attention, SegmentedAttentionArgs};
pub use softmax::softmax;

#[cfg(test)]
pub(crate) use kv_cache_attention::normalize as normalize_kv_cache_attention;
#[cfg(test)]
pub(crate) use segmented_attention::normalize as normalize_segmented_attention;
