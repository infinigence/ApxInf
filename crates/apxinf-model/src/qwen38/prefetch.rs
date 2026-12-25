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
    submit(ctx, &regions)
}

fn submit(ctx: &CudaContext, regions: &[(&Tensor, usize)]) -> Result<()> {
    if regions.is_empty() {
        return Ok(());
    }
    if let Err(error) = ops::l2_prefetch_ranges_untracked(ctx, regions) {
        // Earlier layers may already have forked work on the side stream.
        join(ctx)?;
        return Err(error);
    }
    Ok(())
}

fn tensor_bytes(tensor: &Tensor) -> usize {
    (tensor.shape().numel() * tensor.dtype().size_in_bytes()).min(
        apxinf_cuda_new::CudaBuffer::from_tensor(tensor)
            .map(|buffer| buffer.len())
            .unwrap_or(usize::MAX),
    )
}

/// Fork a bounded prefetch of an NVFP4 packed/scales pair, weighting the
/// block-scale tensor as if it were eight times larger. Every 16-element
/// block reads one scale, so a size-proportional split would starve the
/// scales while the packed weights absorb most of the budget.
pub(crate) fn issue_pair(
    ctx: &CudaContext,
    budget: usize,
    packed: &Tensor,
    scales: &Tensor,
) -> Result<()> {
    if !config().enabled || budget == 0 {
        return Ok(());
    }
    let packed_len = tensor_bytes(packed);
    let scales_len = tensor_bytes(scales);
    if packed_len == 0 || scales_len == 0 {
        return Ok(());
    }
    const SCALE_MULT: usize = 8;
    let weighted_packed = packed_len;
    let weighted_scales = scales_len.saturating_mul(SCALE_MULT);
    let total = weighted_packed.saturating_add(weighted_scales);
    if total == 0 {
        return Ok(());
    }
    let budget = budget.min(packed_len.saturating_add(scales_len));
    let mut remaining = budget;
    let packed_share = ((budget as u128 * weighted_packed as u128) / total as u128) as usize;
    let packed_share = packed_share.min(packed_len).min(remaining) & !31usize;
    remaining -= packed_share;
    let scales_share = remaining.min(scales_len) & !31usize;
    let mut regions: Vec<(&Tensor, usize)> = Vec::with_capacity(2);
    if packed_share >= 32 {
        regions.push((packed, packed_share));
    }
    if scales_share >= 32 {
        regions.push((scales, scales_share));
    }
    submit(ctx, &regions)
}

/// Fork a prefetch with an explicit per-tensor byte budget (`0` means the
/// whole tensor).
pub(crate) fn issue_specs(ctx: &CudaContext, items: &[(&Tensor, usize)]) -> Result<()> {
    if !config().enabled {
        return Ok(());
    }
    let regions: Vec<(&Tensor, usize)> = items
        .iter()
        .copied()
        .filter(|(_, bytes)| *bytes == 0 || *bytes >= 32)
        .collect();
    submit(ctx, &regions)
}

/// Order every prefetch forked during the step before the step ends.
pub(crate) fn join(ctx: &CudaContext) -> Result<()> {
    if !config().enabled {
        return Ok(());
    }
    ops::l2_prefetch_join(ctx)
}
