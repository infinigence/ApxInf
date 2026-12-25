//! L2 weight prefetch schedule for Qwen3.8 decode.
//!
//! Each layer forks bounded prefixes of the weights its upcoming ops read onto
//! main's side-stream L2 prefetch branch. The forks are untracked and joined
//! once at the end of the decode step: they only move DRAM traffic earlier and
//! never gate the main stream between layers. Budgets are tunable through
//! `APXINF_QWEN38_PREFETCH_*`; `APXINF_QWEN38_PREFETCH=0` turns the schedule
//! off.

use std::sync::OnceLock;

use apxinf_core::{Result, Tensor};
use apxinf_cuda_new::{ops, CudaContext};

pub(crate) struct PrefetchConfig {
    pub(crate) enabled: bool,
    pub(crate) bytes_top_attn: usize,
    pub(crate) bytes_top_gdn: usize,
    pub(crate) bytes_mid_attn: usize,
    pub(crate) bytes_mid_gdn: usize,
    pub(crate) bytes_gate_attn: usize,
    pub(crate) bytes_gate_gdn: usize,
    pub(crate) bytes_down_attn: usize,
    pub(crate) bytes_down_gdn: usize,
    pub(crate) bytes_lm: usize,
}

fn env_usize(name: &str, fallback: usize) -> usize {
    std::env::var(name)
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(fallback)
}

pub(crate) fn config() -> &'static PrefetchConfig {
    static CONFIG: OnceLock<PrefetchConfig> = OnceLock::new();
    CONFIG.get_or_init(|| {
        let top = env_usize("APXINF_QWEN38_PREFETCH_BYTES_TOP", 2 << 20);
        let mid = env_usize("APXINF_QWEN38_PREFETCH_BYTES_MID", 4 << 20);
        let gate = env_usize("APXINF_QWEN38_PREFETCH_BYTES_GATE", 4 << 20);
        let down = env_usize("APXINF_QWEN38_PREFETCH_BYTES_DOWN", 4 << 20);
        PrefetchConfig {
            enabled: std::env::var("APXINF_QWEN38_PREFETCH")
                .map(|value| value != "0")
                .unwrap_or(true),
            bytes_top_attn: env_usize("APXINF_QWEN38_PREFETCH_BYTES_TOP_ATTN", top),
            bytes_top_gdn: env_usize("APXINF_QWEN38_PREFETCH_BYTES_TOP_GDN", top),
            bytes_mid_attn: env_usize("APXINF_QWEN38_PREFETCH_BYTES_MID_ATTN", mid),
            bytes_mid_gdn: env_usize("APXINF_QWEN38_PREFETCH_BYTES_MID_GDN", 9 << 20),
            bytes_gate_attn: env_usize("APXINF_QWEN38_PREFETCH_BYTES_GATE_ATTN", gate),
            bytes_gate_gdn: env_usize("APXINF_QWEN38_PREFETCH_BYTES_GATE_GDN", gate),
            bytes_down_attn: env_usize("APXINF_QWEN38_PREFETCH_BYTES_DOWN_ATTN", down),
            bytes_down_gdn: env_usize("APXINF_QWEN38_PREFETCH_BYTES_DOWN_GDN", down),
            bytes_lm: env_usize("APXINF_QWEN38_PREFETCH_BYTES_LM", 1 << 20),
        }
    })
}

/// Fork an untracked prefetch of `budget` bytes split across `tensors`
/// proportionally to their logical sizes.
pub(crate) fn issue(ctx: &CudaContext, budget: usize, tensors: &[&Tensor]) -> Result<()> {
    if !config().enabled || budget == 0 || tensors.is_empty() {
        return Ok(());
    }
    let sizes: Vec<usize> = tensors
        .iter()
        .map(|tensor| tensor.shape().numel() * tensor.dtype().size_in_bytes())
        .collect();
    let total: usize = sizes.iter().sum();
    if total == 0 {
        return Ok(());
    }
    let mut regions = Vec::with_capacity(tensors.len());
    for (tensor, &size) in tensors.iter().zip(sizes.iter()) {
        let share = ((budget as u128 * size as u128) / total as u128) as usize;
        if share >= 32 {
            regions.push((*tensor, share));
        }
    }
    if regions.is_empty() {
        return Ok(());
    }
    if let Err(error) = ops::l2_prefetch_ranges_untracked(ctx, &regions) {
        // Earlier layers may already have forked work on the side stream.
        join(ctx)?;
        return Err(error);
    }
    Ok(())
}

/// Order every prefetch forked during the step before the step ends.
pub(crate) fn join(ctx: &CudaContext) -> Result<()> {
    if !config().enabled {
        return Ok(());
    }
    ops::l2_prefetch_join(ctx)
}
