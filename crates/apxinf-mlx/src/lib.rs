//! Native MLX arrays and backend. Enable `native` with a pinned MLX_ROOT SDK.
#[cfg(all(feature = "native", target_os = "macos", target_arch = "aarch64"))]
mod ane_tiles;
#[cfg(all(feature = "native", target_os = "macos", target_arch = "aarch64"))]
mod array;
#[cfg(all(feature = "native", target_os = "macos", target_arch = "aarch64"))]
mod backend;
#[cfg(all(feature = "native", target_os = "macos", target_arch = "aarch64"))]
mod causal_conv;
#[cfg(all(feature = "native", target_os = "macos", target_arch = "aarch64"))]
mod device_caps;
#[cfg(all(feature = "native", target_os = "macos", target_arch = "aarch64"))]
mod dflash_kernels;
#[cfg(all(feature = "native", target_os = "macos", target_arch = "aarch64"))]
pub use dflash_kernels::DFlashKernels;
#[cfg(all(feature = "native", target_os = "macos", target_arch = "aarch64"))]
mod ffi;
#[cfg(all(feature = "native", target_os = "macos", target_arch = "aarch64"))]
pub use array::DEFAULT_CACHE_LIMIT_BYTES;
#[cfg(all(feature = "native", target_os = "macos", target_arch = "aarch64"))]
pub use array::{
    clear_cache, load_safetensors, memory_stats, reset_peak_memory, set_cache_limit, Array,
    Compiled, MemoryStats, MetalKernel, MlxDType, QuantMode, Stream, StreamCounters, TemplateArg,
};
#[cfg(all(feature = "native", target_os = "macos", target_arch = "aarch64"))]
pub use backend::{greedy_token_arrays, MlxBackend};
#[cfg(all(feature = "native", target_os = "macos", target_arch = "aarch64"))]
pub use device_caps::MetalDeviceCaps;
#[cfg(all(feature = "native", target_os = "macos", target_arch = "aarch64"))]
pub mod fusions;
#[cfg(all(feature = "native", target_os = "macos", target_arch = "aarch64"))]
mod gate_swiglu;
#[cfg(all(feature = "native", target_os = "macos", target_arch = "aarch64"))]
mod gated_delta;
#[cfg(all(feature = "native", target_os = "macos", target_arch = "aarch64"))]
mod gdn_decode;
#[cfg(all(feature = "native", target_os = "macos", target_arch = "aarch64"))]
pub use gdn_decode::GdnDecodeStep;
#[cfg(all(feature = "native", target_os = "macos", target_arch = "aarch64"))]
mod half_split_rope;
#[cfg(all(feature = "native", target_os = "macos", target_arch = "aarch64"))]
mod hyper_read;
#[cfg(all(feature = "native", target_os = "macos", target_arch = "aarch64"))]
pub use hyper_read::{FusedHyperRead, HyperReadQuantWeights, HyperReadWeights};
#[cfg(all(feature = "native", target_os = "macos", target_arch = "aarch64"))]
mod interleaved_qk_norm_rope;
#[cfg(all(feature = "native", target_os = "macos", target_arch = "aarch64"))]
mod lmhead_screen;
#[cfg(all(feature = "native", target_os = "macos", target_arch = "aarch64"))]
pub use lmhead_screen::CertifiedLmHead;
#[cfg(all(feature = "native", target_os = "macos", target_arch = "aarch64"))]
mod moe_decode;
#[cfg(all(feature = "native", target_os = "macos", target_arch = "aarch64"))]
pub use moe_decode::FusedMoeDecode;
#[cfg(all(feature = "native", target_os = "macos", target_arch = "aarch64"))]
mod mpp_f16_gemm;
#[cfg(all(feature = "native", target_os = "macos", target_arch = "aarch64"))]
mod mpp_gemm;
#[cfg(all(feature = "native", target_os = "macos", target_arch = "aarch64"))]
mod mrope_rope;
#[cfg(all(feature = "native", target_os = "macos", target_arch = "aarch64"))]
mod q4_f16;
#[cfg(all(feature = "native", target_os = "macos", target_arch = "aarch64"))]
mod qk_norm_rope;
#[cfg(all(feature = "native", target_os = "macos", target_arch = "aarch64"))]
mod qsa_decode;
#[cfg(all(feature = "native", target_os = "macos", target_arch = "aarch64"))]
pub use qsa_decode::FusedQsaDecode;
#[cfg(all(feature = "native", target_os = "macos", target_arch = "aarch64"))]
mod qsa_indexer;
#[cfg(all(feature = "native", target_os = "macos", target_arch = "aarch64"))]
pub use qsa_indexer::{QsaIndexerScores, QsaIndexerScoresTiled};
#[cfg(all(feature = "native", target_os = "macos", target_arch = "aarch64"))]
mod qsa_indexer_select;
#[cfg(all(feature = "native", target_os = "macos", target_arch = "aarch64"))]
pub use qsa_indexer_select::QsaIndexerSelect;
#[cfg(all(feature = "native", target_os = "macos", target_arch = "aarch64"))]
mod qsa_sparse_prefill;
#[cfg(all(feature = "native", target_os = "macos", target_arch = "aarch64"))]
pub use qsa_sparse_prefill::FusedQsaSparsePrefill;
#[cfg(feature = "signpost")]
pub mod signpost;
#[cfg(all(feature = "native", target_os = "macos", target_arch = "aarch64"))]
mod swiglu_gemv;
