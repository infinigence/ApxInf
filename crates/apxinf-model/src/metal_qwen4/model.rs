//! Reference decode path.
//!
//! Correct and ordered, not fused: every projection, norm and recurrence runs
//! as its own launch. The operator sequence and every rounding point follow the
//! reference implementation, including its zero-centred norms, its L2 key/query
//! normalization, its sigmoid output gates and its deferred hyper-connection
//! writes.
//!
//! The operator sequence is the reference's, but the graph that carries it is
//! traced once per shape and replayed, the way the other Metal families here
//! build their decode steps. Tracing removes host construction and nothing else:
//! the same kernels launch in the same order.
//!
//! One request owns its state. The gated-delta recurrent and convolution
//! states, the per-layer-embedding history, and the attention key/value buffers
//! are released when the request ends; nothing is retained across requests.

use super::config::{Config, QuantLaneConfig};
use super::weights::{
    DenseLinear, ExpertBlock, ExpertInputProj, GatedDelta, GdnInputProj, HcProjWeights,
    HyperConnection, Mixer, PerLayerEmbedding, QsaInputProj, SparseAttention, Weights,
};
use apxinf_core::{Error, Result};
use apxinf_mlx::fusions::{
    CausalDepthwiseConv, GatedDeltaLayout, GatedDeltaRecurrence, GatedDeltaRowStates, HalfSplitRope,
};
use apxinf_mlx::{
    Array, CertifiedLmHead, Compiled, FusedHyperRead, FusedMoeDecode, FusedQsaDecode,
    FusedQsaSparsePrefill, GdnDecodeStep, HyperReadQuantWeights, HyperReadWeights, MlxDType,
    QsaIndexerScores, QsaIndexerScoresTiled, QsaIndexerSelect, Stream,
};
use std::path::Path;
use std::rc::Rc;

/// Maximum prompt rows evaluated in one prefill chunk before flushing state.
const PREFILL_STEP: usize = 8192;

/// Default cap on retained in-session atomic non-KV prefix checkpoints
/// (~61.55 MiB each, never duplicating QSA KV or the host PLE table).
const DEFAULT_MAX_PREFIX_CHECKPOINTS: usize = 8;

/// Exact byte sizes of the four mutable per-request state classes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StateInventoryBytes {
    pub gdn_recurrent_bytes: usize,
    pub gdn_conv1d_bytes: usize,
    pub ple_conv_and_history_bytes: usize,
    pub qsa_kv_bytes: usize,
    pub qsa_index_and_pooled_bytes: usize,
}

impl StateInventoryBytes {
    pub fn non_kv_total_bytes(&self) -> usize {
        self.gdn_recurrent_bytes + self.gdn_conv1d_bytes + self.ple_conv_and_history_bytes
    }

    pub fn non_kv_total_mib(&self) -> f64 {
        self.non_kv_total_bytes() as f64 / (1024.0 * 1024.0)
    }
}

#[derive(Clone)]
enum LayerSnapshot {
    GatedDelta {
        conv: Array,
        recurrent: Array,
    },
    Attention {
        keys: Array,
        values: Array,
        index_keys: Array,
        index_capacity: usize,
        pooled: Option<Array>,
        pooled_blocks: usize,
        offset: usize,
        capacity: usize,
    },
}

#[derive(Clone)]
struct PleSnapshot {
    conv: Array,
    history: Vec<i64>,
}

/// Complete atomic snapshot of all four mutable per-request state classes
/// (30L GDN recurrent + 30L GDN conv1d + 1L PLE conv/history + 10L QSA
/// KV/index_keys/pooled) at a fixed token prefix boundary.
///
/// Every array is evaluated before publication and sliced cleanly to `position`
/// so later mutations cannot alias the snapshot. The host-resident PLE shard
/// table is immutable weight data and is never duplicated.
#[derive(Clone)]
pub struct ModelSnapshot {
    layers: Vec<LayerSnapshot>,
    ple: Option<PleSnapshot>,
    position: usize,
    tokens: Vec<u32>,
}

impl ModelSnapshot {
    pub fn position(&self) -> usize {
        self.position
    }

    pub fn tokens(&self) -> &[u32] {
        &self.tokens
    }

    pub fn state_inventory_bytes(&self) -> StateInventoryBytes {
        let mut inv = StateInventoryBytes::default();
        for layer in &self.layers {
            match layer {
                LayerSnapshot::GatedDelta { conv, recurrent } => {
                    inv.gdn_conv1d_bytes += conv.numel() * conv.dtype().size_in_bytes();
                    inv.gdn_recurrent_bytes += recurrent.numel() * recurrent.dtype().size_in_bytes();
                }
                LayerSnapshot::Attention {
                    keys,
                    values,
                    index_keys,
                    pooled,
                    ..
                } => {
                    inv.qsa_kv_bytes += keys.numel() * keys.dtype().size_in_bytes()
                        + values.numel() * values.dtype().size_in_bytes();
                    inv.qsa_index_and_pooled_bytes +=
                        index_keys.numel() * index_keys.dtype().size_in_bytes();
                    if let Some(p) = pooled {
                        inv.qsa_index_and_pooled_bytes += p.numel() * p.dtype().size_in_bytes();
                    }
                }
            }
        }
        if let Some(ple) = &self.ple {
            inv.ple_conv_and_history_bytes =
                ple.conv.numel() * ple.conv.dtype().size_in_bytes() + ple.history.len() * 8;
        }
        inv
    }
}

/// Compact atomic checkpoint of the non-KV recurrent/conv state (~61.55 MiB)
/// paired with live in-place QSA KV trimming for multi-turn `trim_to(LCP)`.
#[derive(Clone)]
struct NonKvCheckpoint {
    position: usize,
    global_boundary: bool,
    gdn: Vec<(usize, Array, Array)>,
    ple: Option<PleSnapshot>,
}

/// Within-step asynchronous dispatch cadence for single-token decode.
///
/// The first `EAGER_DISPATCH_WARMUP` layers commit individually so the GPU
/// starts immediately while the host builds the rest of the step, then every
/// `EAGER_DISPATCH_EVERY`-th layer commits the next group together with any
/// updated recurrent/conv states. Scheduling only; outputs are bit-identical.
const EAGER_DISPATCH_WARMUP: usize = 6;
const EAGER_DISPATCH_EVERY: usize = 3;

/// Environment switches for the QSA prefill indexer fast paths.
///
/// Both paths are bit-exact against the portable chain. The variables exist so
/// the two arms can be A/B measured inside one weight-resident process.
#[derive(Clone, Copy, Debug)]
struct QsaPrefillOpt {
    fused_select: bool,
    tiled_scores: bool,
    fused_gather: bool,
}

impl QsaPrefillOpt {
    fn from_env() -> Self {
        let flag = |name: &str, default: bool| {
            std::env::var(name)
                .map(|v| {
                    let v = v.trim().to_ascii_lowercase();
                    if v.is_empty() {
                        default
                    } else {
                        !matches!(v.as_str(), "0" | "false" | "no" | "off")
                    }
                })
                .unwrap_or(default)
        };
        Self {
            fused_select: flag("QWEN4_OPT_QSA_SELECT_FUSE", true),
            tiled_scores: flag("QWEN4_OPT_QSA_SCORE_TILED", true),
            fused_gather: flag("QWEN4_OPT_QSA_GATHER_FUSE", true),
        }
    }
}

/// Portable top-K block selection: selected block ids in ascending order, as
/// the reference sorts them before the gathered reduction, expanded to token
/// indices with their validity mask.
#[allow(clippy::too_many_arguments)]
fn portable_qsa_selection(
    stream: &Stream,
    masked_scores: &Array,
    complete_counts: &Array,
    query_ends: &Array,
    ratio_i32: &Array,
    topk_i32: &Array,
    max_complete_blocks: usize,
    block_topk: usize,
    chunk_len: usize,
    compress_ratio: usize,
) -> Result<(Array, Array)> {
    let selected_width = max_complete_blocks.min(block_topk);
    let ranked_unsorted = masked_scores
        .argpartition(max_complete_blocks - block_topk, -1)?
        .slice_axis(2, max_complete_blocks - block_topk, max_complete_blocks)?
        .cast(MlxDType::I32)?;
    // Ascending block ids: gather by the argsort permutation.
    // `take` broadcasts the index array into a higher rank, so
    // the elementwise gather is required here.
    let ranked = ranked_unsorted.take_along_axis(&ranked_unsorted.argsort(-1)?, 2)?;
    let canonical = Array::arange(stream, 0.0, selected_width as f32, 1.0, MlxDType::I32)?
        .reshape(&[1, 1, selected_width])?
        .broadcast_to(&[1, chunk_len, selected_width])?;
    let under_budget = complete_counts
        .less_equal(topk_i32)?
        .reshape(&[1, chunk_len, 1])?;
    let selected_blocks = under_budget.where_select(&canonical, &ranked)?;

    let ratio_range = Array::arange(stream, 0.0, compress_ratio as f32, 1.0, MlxDType::I32)?;
    let block_tokens = selected_blocks
        .expand_dims(&[-1])?
        .mul(ratio_i32)?
        .add(&ratio_range)?
        .reshape(&[1, chunk_len, selected_width * compress_ratio])?;
    let selected_count = complete_counts.minimum(topk_i32)?;
    let block_valid = Array::arange(stream, 0.0, selected_width as f32, 1.0, MlxDType::I32)?
        .reshape(&[1, 1, selected_width, 1])?
        .less(&selected_count.reshape(&[1, chunk_len, 1, 1])?)?
        .broadcast_to(&[1, chunk_len, selected_width, compress_ratio])?
        .reshape(&[1, chunk_len, selected_width * compress_ratio])?;

    let tail_width = compress_ratio - 1;
    let tail_tokens = complete_counts.reshape(&[1, chunk_len, 1])?.mul(ratio_i32)?.add(
        &Array::arange(stream, 0.0, tail_width as f32, 1.0, MlxDType::I32)?
            .reshape(&[1, 1, tail_width])?,
    )?;
    let tail_valid = tail_tokens
        .less(&query_ends.reshape(&[1, chunk_len, 1])?)?
        .cast(MlxDType::Bool)?;

    let sel_indices = Array::concat(&[&block_tokens, &tail_tokens], 2)?;
    let sel_valid = Array::concat(&[&block_valid, &tail_valid], 2)?;
    Ok((sel_indices, sel_valid))
}

/// Query-row chunk width for the gathered sparse prefill arm.
///
/// The chunk width is part of the reduction's exactness, not a tuning knob: the
/// gathered score matrix is one batched matmul per chunk, so a different chunk
/// width groups the FP32 accumulation differently and the two results are not
/// bit-equal. The widths follow the reference's own schedule.
fn qsa_query_chunk(key_tokens: usize) -> usize {
    if key_tokens <= 4096 {
        32
    } else if key_tokens <= 16384 {
        64
    } else {
        128
    }
}

/// Per-layer state owned by one request.
enum LayerState {
    GatedDelta {
        /// Trailing `kernel - 1` rows of the pre-convolution projection.
        conv: Array,
        /// `[1, Hv, Dv, Dk]` FP32 delta-rule state.
        recurrent: Array,
    },
    Attention {
        keys: Array,
        values: Array,
        /// Capacity-backed raw indexer keys, one `indexer_head_dim`-wide row per token.
        index_keys: Array,
        index_capacity: usize,
        /// Normalized, rotated block vectors for completed indexer blocks.
        pooled: Option<Array>,
        pooled_blocks: usize,
        offset: usize,
        capacity: usize,
    },
}

/// Extra state carried by the per-layer-embedding site.
struct PleState {
    /// Trailing rows of the dilated convolution input.
    conv: Array,
    /// Trailing token ids kept on the host to seed the next n-gram hash without
    /// a mid-graph GPU synchronization.
    history: Vec<i64>,
}

pub struct Qwen4Model {
    config: Config,
    stream: Stream,
    weights: Weights,
    rope: HalfSplitRope,
    /// Precomputed F32 RoPE inverse frequencies `[rotary_dim / 2]`.
    inv_freq: Array,
    /// Kept for the per-layer-embedding path, which calls it eagerly.
    depthwise: Rc<CausalDepthwiseConv>,
    /// Shared fused Metal kernels for all 81 hyper-connection read sites.
    #[allow(dead_code)]
    fused_hc: Rc<FusedHyperRead>,
    /// Shared fused Metal kernels for all 40 single-token MoE decode blocks.
    #[allow(dead_code)]
    fused_moe: Rc<FusedMoeDecode>,
    /// Shared single-launch fused Metal kernel for all 30 GDN decode layers.
    #[allow(dead_code)]
    fused_gdn: Option<Rc<GdnDecodeStep>>,
    /// Shared fused Metal kernels for all 10 single-token QSA decode layers.
    fused_qsa: Rc<FusedQsaDecode>,
    /// Fused BF16->FP32 MMA scorer matching the reference prefill QSA indexer.
    qsa_scores: QsaIndexerScores,
    /// Shared-key tiled variant of the same scorer (bit-equal FP32 scores).
    qsa_scores_tiled: QsaIndexerScoresTiled,
    /// Fused bit-exact top-K block select for the prefill indexer.
    qsa_select: QsaIndexerSelect,
    /// Fused bit-exact sparse gather + FP32 QK + softmax + PV for prefill.
    qsa_sparse_prefill: FusedQsaSparsePrefill,
    /// Certified q8 g64 argmax screen for greedy single-token `lm_head` steps.
    /// Non-greedy callers (`forward_logits`) always take the full BF16 head.
    lm_head_screen: Option<Rc<CertifiedLmHead>>,
    lm_head_certified_calls: u64,
    lm_head_certified_fallbacks: u64,
    /// Compiled reads, one per layer site in `weights.layers` order.
    hc: Vec<LayerHc>,
    experts: Vec<ExpertRead>,
    /// Present only on layers whose mixer is gated-delta.
    gated: Vec<Option<GatedSeam>>,
    /// Compiled single-token GPU body for per-layer embedding (layer 0 when present).
    ple_decode: Option<Compiled>,
    mixer_hc: HyperRead,
    state: Vec<LayerState>,
    ple_state: Option<PleState>,
    /// Tokens consumed by the current request.
    position: usize,
    /// Exact token sequence reflected in `self.state` (`len == position`).
    cached_tokens: Vec<u32>,
    /// Ordered atomic non-KV checkpoints recorded at prefill boundaries.
    checkpoints: Vec<NonKvCheckpoint>,
    /// Optional fixed global chunk stride for prefix-cached prefill.
    /// `None` preserves the unmodified `PREFILL_STEP` default lane.
    prefix_checkpoint_stride: Option<usize>,
    /// Maximum number of retained non-KV checkpoints per session.
    max_prefix_checkpoints: usize,
    /// Prompt tokens reused on the most recent `step_cached` / `forward_logits_cached`.
    last_reused_prompt_tokens: usize,
    /// Set when a step failed; the session refuses further work.
    invalid: Option<String>,
    /// Optional sorted layer indices whose attention-entry `mixed` (`[1, L, H]`)
    /// vectors are captured for speculative draft conditioning (e.g. DFlash2).
    /// Empty on the default path (zero overhead, zero allocations).
    tap_layers: Vec<usize>,
    /// Optional trailing-token cap on accumulated prefill taps (e.g. `Some(2048)`
    /// for a sliding-window draft so long prefills stay bounded in memory).
    tap_max_tail: Option<usize>,
    /// Captured `[1, chunk_tokens, tap_layers.len() * hidden_size]` BF16 tensors
    /// from the most recent forward/prefill calls since the last `take_captured_taps`.
    captured_taps: Vec<Array>,
    /// Lazily-initialized per-row GDN state capture kernel for speculative verify/rollback.
    /// Never constructed on the default non-speculative path.
    gdn_row_states: Option<GatedDeltaRowStates>,
}

/// Per-row recurrent and convolution state captured during one multi-row
/// speculative verification call, enabling O(1) rollback to any kept prefix
/// `keep_rows in 1..=L`.
pub struct RowCapture {
    position: usize,
    /// `(layer_index, conv_input [1, keep + L, conv_dim], row_states [L, Hv, Dv, Dk])`.
    gdn: Vec<(usize, Array, Array)>,
    /// `(ple_conv_history [1, state_len + L, hc_hidden], n-gram history_ids)`.
    ple: Option<(Array, Vec<i64>)>,
}

/// Reshape that names its call site on failure.
fn reshape_at(what: &str, x: &Array, shape: &[usize]) -> Result<Array> {
    x.reshape(shape).map_err(|e| {
        Error::Other(format!(
            "{what}: reshape {:?} -> {shape:?}: {e}",
            x.shape()
        ))
    })
}

fn scalar(like: &Array, value: f64) -> Result<Array> {
    Array::scalar(like.stream(), value as f32, like.dtype())
}

fn silu(x: &Array) -> Result<Array> {
    x.mul(&x.sigmoid()?)
}

/// Grouped RMSNorm over the concatenated hyper-connection stream.
///
/// Each of the `hc_count` streams is normalized over its own `hidden_size`
/// elements, scaled by `1 + weight` held in FP32, and rounded back to the
/// input dtype once at the end.
fn hyper_norm(x: &Array, weight: &Array, groups: usize, width: usize, eps: f32) -> Result<Array> {
    let shape = x.shape().to_vec();
    let lead: Vec<usize> = shape[..shape.len() - 1].to_vec();
    let mut grouped = lead.clone();
    grouped.push(groups);
    grouped.push(width);
    let f32x = reshape_at("hyper_norm in", &x.cast(MlxDType::F32)?, &grouped)?;
    let normalized = f32x.fast_rms_norm_unweighted(eps)?;
    let scale = reshape_at("hyper_norm scale", weight, &[groups, width])?;
    Ok(reshape_at("hyper_norm out", &normalized.mul(&scale)?, &shape)?.cast(x.dtype())?)
}

/// Owned copy of one site's weights, so a compiled body can capture them.
struct HcWeights {
    norm: Array,
    proj: HcProjWeights,
}

impl HcWeights {
    fn of(hc: &HyperConnection) -> Self {
        Self {
            norm: hc.norm.clone(),
            proj: hc.proj.clone(),
        }
    }

    fn has_inject(&self) -> bool {
        match &self.proj {
            HcProjWeights::Bf16 { inject, .. } => inject.is_some(),
            HcProjWeights::Quant { has_inject, .. } => *has_inject,
        }
    }
}

/// `mixed = mean_c(sigmoid(up(silu(down(normed)/hc_count))) * normed)`.
///
/// Returns the mixed representation and, when the module has one, the
/// per-stream injection gate `2 * sigmoid(inject(normed) / hc_count)`.
fn hyper_mix(
    hc: &HcWeights,
    normed: &Array,
    groups: usize,
    width: usize,
) -> Result<(Array, Option<Array>)> {
    let (down_out, inject_raw) = match &hc.proj {
        HcProjWeights::Bf16 { down, inject, .. } => (
            down.call(normed)?,
            match inject {
                Some(inj) => Some(inj.call(normed)?),
                None => None,
            },
        ),
        HcProjWeights::Quant {
            down_inj,
            has_inject,
            down_rows,
            ..
        } => {
            let combined = down_inj.call(normed)?;
            let d = combined.slice_axis(2, 0, *down_rows)?;
            let inj = if *has_inject {
                Some(combined.slice_axis(2, *down_rows, *down_rows + groups)?)
            } else {
                None
            };
            (d, inj)
        }
    };
    let mix = silu(&down_out.div(&scalar(&down_out, groups as f64)?)?)?;
    let up_out = match &hc.proj {
        HcProjWeights::Bf16 { up, .. } => up.call(&mix)?,
        HcProjWeights::Quant { up, .. } => up.call(&mix)?,
    };
    let mix = up_out.sigmoid()?.reshape(&[
        normed.shape()[0],
        normed.shape()[1],
        groups,
        width,
    ])?;
    let streams = normed.reshape(&[normed.shape()[0], normed.shape()[1], groups, width])?;
    let mixed = mix.mul(&streams)?.mean(&[-2], false)?;
    let injection = match inject_raw {
        Some(raw) => {
            Some(scalar(&raw, 2.0)?.mul(&raw.div(&scalar(&raw, groups as f64)?)?.sigmoid()?)?)
        }
        None => None,
    };
    Ok((mixed, injection))
}

/// `h + branch * gate`, with the branch broadcast across every stream.
fn hyper_write(hyper: &Array, branch: &Array, gate: &Array, groups: usize, width: usize) -> Result<Array> {
    let shape = hyper.shape().to_vec();
    let injection = branch
        .reshape(&[shape[0], shape[1], 1, width])?
        .mul(&gate.reshape(&[shape[0], shape[1], groups, 1])?)?;
    Ok(hyper.add(&injection.reshape(&shape)?)?)
}

/// One hyper-connection site's read: three fused bit-exact Metal kernels
/// replayed inside `Compiled` for single-token BF16 decode, and eager MLX
/// primitives for multi-token prefill.
///
/// All 81 sites share one `Rc<FusedHyperRead>` so the Metal library is built
/// once rather than 81 times. Wrapping the decode call in `Compiled` eliminates
/// the per-step host FFI overhead across all 81 sites while preserving the
/// three-launch device schedule. Multi-token prefill shapes appear once per
/// request and stay on the eager path with zero trace tax.
struct HyperRead {
    call: Option<Compiled>,
    call_write: Option<Compiled>,
    weights: Rc<HcWeights>,
    groups: usize,
    width: usize,
    eps: f32,
    injects: bool,
}

impl HyperRead {
    fn new(
        stream: &Stream,
        fused: Rc<FusedHyperRead>,
        hc: &HyperConnection,
        groups: usize,
        width: usize,
        eps: f32,
        with_write: bool,
    ) -> Result<Self> {
        let owned = Rc::new(HcWeights::of(hc));
        let injects = owned.has_inject();
        let (call, call_write) = if with_write {
            let captured = Rc::clone(&owned);
            let cw = Compiled::new(stream, usize::from(injects) + 2, move |a| {
                if a.len() != 3 {
                    return Err(Error::Other(
                        "fused hyper write+read takes hidden, branch, and gate".into(),
                    ));
                }
                let (written, mixed, injection) = match &captured.proj {
                    HcProjWeights::Bf16 { down, up, inject } => {
                        let w = HyperReadWeights {
                            norm: &captured.norm,
                            down: &down.weight,
                            up: &up.weight,
                            inject: inject.as_ref().map(|l| &l.weight),
                        };
                        fused.call_write(&a[0], &a[1], &a[2], &w)?
                    }
                    HcProjWeights::Quant {
                        down_inj,
                        up,
                        has_inject,
                        ..
                    } => {
                        let qw = HyperReadQuantWeights {
                            norm: &captured.norm,
                            down_q: &down_inj.weight,
                            down_s: &down_inj.scales,
                            down_b: &down_inj.biases,
                            up_q: &up.weight,
                            up_s: &up.scales,
                            up_b: &up.biases,
                            has_inject: *has_inject,
                            bits: down_inj.bits,
                            group_size: down_inj.group_size,
                        };
                        fused.call_write_quant(&a[0], &a[1], &a[2], &qw)?
                    }
                };
                let mut out = vec![written, mixed];
                if let Some(gate) = injection {
                    out.push(gate);
                }
                Ok(out)
            })?;
            (None, Some(cw))
        } else {
            let captured = Rc::clone(&owned);
            let cn = Compiled::new(stream, usize::from(injects) + 1, move |a| {
                if a.len() != 1 {
                    return Err(Error::Other("hyper read takes one stream".into()));
                }
                let (mixed, injection) = match &captured.proj {
                    HcProjWeights::Bf16 { down, up, inject } => {
                        let w = HyperReadWeights {
                            norm: &captured.norm,
                            down: &down.weight,
                            up: &up.weight,
                            inject: inject.as_ref().map(|l| &l.weight),
                        };
                        fused.call(&a[0], &w)?
                    }
                    HcProjWeights::Quant {
                        down_inj,
                        up,
                        has_inject,
                        ..
                    } => {
                        let qw = HyperReadQuantWeights {
                            norm: &captured.norm,
                            down_q: &down_inj.weight,
                            down_s: &down_inj.scales,
                            down_b: &down_inj.biases,
                            up_q: &up.weight,
                            up_s: &up.scales,
                            up_b: &up.biases,
                            has_inject: *has_inject,
                            bits: down_inj.bits,
                            group_size: down_inj.group_size,
                        };
                        fused.call_quant(&a[0], &qw)?
                    }
                };
                let mut out = vec![mixed];
                if let Some(gate) = injection {
                    out.push(gate);
                }
                Ok(out)
            })?;
            (Some(cn), None)
        };
        Ok(Self {
            call,
            call_write,
            weights: owned,
            groups,
            width,
            eps,
            injects,
        })
    }

    fn verify(&self, hidden: &Array, pending: Option<(&Array, &Array)>) -> Result<(Array, Array, Option<Array>)> {
        let rows = hidden.shape()[1];
        if !(2..=4).contains(&rows) || matches!(self.weights.proj, HcProjWeights::Bf16 { .. }) {
            if let Some((branch, gate)) = pending {
                return self.write_and_read(hidden, branch, gate);
            }
            let (mixed, gate) = self.read(hidden)?;
            return Ok((hidden.clone(), mixed, gate));
        }
        let mut written = Vec::with_capacity(rows);
        let mut mixed = Vec::with_capacity(rows);
        let mut gates = Vec::with_capacity(rows);
        for row in 0..rows {
            let input = hidden.slice_axis(1, row, row + 1)?.contiguous()?;
            let (stream, value, injection) = if let Some((branch, gate)) = pending {
                self.write_and_read(
                    &input,
                    &branch.slice_axis(1, row, row + 1)?.contiguous()?,
                    &gate.slice_axis(1, row, row + 1)?.contiguous()?,
                )?
            } else {
                let (value, injection) = self.read(&input)?;
                (input, value, injection)
            };
            written.push(stream);
            mixed.push(value);
            gates.extend(injection);
        }
        let injection = if gates.is_empty() { None } else { Some(concat_rows(&gates)?) };
        Ok((concat_rows(&written)?, concat_rows(&mixed)?, injection))
    }

    /// `written -> (mixed, injection)`. The gate is absent on the final mixer.
    fn read(&self, written: &Array) -> Result<(Array, Option<Array>)> {
        let rows = written.shape().get(1).copied().unwrap_or(0);
        let max_fused = if matches!(self.weights.proj, HcProjWeights::Bf16 { .. }) {
            8
        } else {
            1
        };
        if rows == 0 || rows > max_fused || written.dtype() != MlxDType::BF16 {
            let normed = hyper_norm(written, &self.weights.norm, self.groups, self.width, self.eps)?;
            return hyper_mix(&self.weights, &normed, self.groups, self.width);
        }
        let Some(compiled) = &self.call else {
            let normed = hyper_norm(written, &self.weights.norm, self.groups, self.width, self.eps)?;
            return hyper_mix(&self.weights, &normed, self.groups, self.width);
        };
        let mut out = compiled.call(std::slice::from_ref(written))?;
        let injection = if self.injects { out.pop() } else { None };
        let mixed = out
            .pop()
            .ok_or_else(|| Error::Other("hyper read produced no mixed stream".into()))?;
        Ok((mixed, injection))
    }

    /// `(hidden, branch, gate) -> (written, mixed, injection)`.
    ///
    /// Fuses the deferred residual write into the grouped RMSNorm kernel on
    /// single-token and multi-row (`1..=8`) BF16 decode/verify steps.
    fn write_and_read(
        &self,
        hidden: &Array,
        branch: &Array,
        gate: &Array,
    ) -> Result<(Array, Array, Option<Array>)> {
        let rows = hidden.shape().get(1).copied().unwrap_or(0);
        let max_fused = if matches!(self.weights.proj, HcProjWeights::Bf16 { .. }) {
            8
        } else {
            1
        };
        if rows == 0
            || rows > max_fused
            || hidden.dtype() != MlxDType::BF16
            || branch.dtype() != MlxDType::BF16
            || gate.dtype() != MlxDType::BF16
        {
            let written = hyper_write(hidden, branch, gate, self.groups, self.width)?;
            let normed =
                hyper_norm(&written, &self.weights.norm, self.groups, self.width, self.eps)?;
            let (mixed, injection) = hyper_mix(&self.weights, &normed, self.groups, self.width)?;
            return Ok((written, mixed, injection));
        }
        let Some(compiled) = &self.call_write else {
            let written = hyper_write(hidden, branch, gate, self.groups, self.width)?;
            let (mixed, injection) = self.read(&written)?;
            return Ok((written, mixed, injection));
        };
        let mut out = compiled.call(&[hidden.clone(), branch.clone(), gate.clone()])?;
        let injection = if self.injects { out.pop() } else { None };
        let mixed = out
            .pop()
            .ok_or_else(|| Error::Other("hyper write+read produced no mixed stream".into()))?;
        let written = out
            .pop()
            .ok_or_else(|| Error::Other("hyper write+read produced no written stream".into()))?;
        Ok((written, mixed, injection))
    }
}

fn concat_rows(rows: &[Array]) -> Result<Array> {
    Ok(Array::concat(&rows.iter().collect::<Vec<_>>(), 1)?)
}

fn verify_projection(input: &Array, apply: impl Fn(&Array) -> Result<Array>) -> Result<Array> {
    let rows = input.shape()[1];
    if !(2..=4).contains(&rows) {
        return apply(input);
    }
    let values = (0..rows)
        .map(|row| apply(&input.slice_axis(1, row, row + 1)?.contiguous()?))
        .collect::<Result<Vec<_>>>()?;
    concat_rows(&values)
}

/// The compiled reads of one decoder layer's two sites.
struct LayerHc {
    attn: HyperRead,
    mlp: HyperRead,
}

/// One layer's routed-expert block, traced for decode shapes and eager for
/// multi-token prefill.
///
/// The eager form builds about forty operators per layer here, and the block is
/// pure: which routing regime and gathering policy apply depends only on the row
/// count, so a traced profile replays for every single-token decode step while
/// single-shot prefill shapes skip trace compilation.
struct ExpertRead {
    call: Compiled,
    block: Rc<ExpertBlock>,
    top_k: usize,
    normalize: bool,
}

impl ExpertRead {
    fn new(
        stream: &Stream,
        fused: Rc<FusedMoeDecode>,
        block: &ExpertBlock,
        top_k: usize,
        normalize: bool,
    ) -> Result<Self> {
        let block = Rc::new(block.clone());
        let ne = block.num_experts;
        let k = block.hidden_size;
        let ni = block.gate_proj.weight.shape()[1];
        let ks = block.shared_dim;
        let base_geom = normalize
            && (top_k == 8 || top_k == 10)
            && ne % 128 == 0
            && ne <= 4096
            && k % 256 == 0
            && ni % 256 == 0
            && ks % 128 == 0;
        let can_fuse_bf16 = base_geom
            && matches!(&block.input, ExpertInputProj::Bf16 { proj_all, .. } if proj_all.weight.shape() == [ne + 2 * ks + 1, k] && proj_all.weight.dtype() == MlxDType::BF16)
            && matches!(&block.shared_down, DenseLinear::Bf16(l) if l.weight.shape() == [k, ks] && l.weight.dtype() == MlxDType::BF16);
        let can_fuse_w8 = base_geom
            && match &block.input {
                ExpertInputProj::SplitRouterBf16 { gate, sgu_q, .. } => {
                    gate.weight.shape() == [ne, k]
                        && gate.weight.dtype() == MlxDType::BF16
                        && sgu_q.bits == 8
                }
                ExpertInputProj::Cat4W8 { proj_all_q, .. } => proj_all_q.bits == 8,
                ExpertInputProj::Bf16 { .. } => false,
            }
            && matches!(&block.shared_down, DenseLinear::Affine(q) if q.bits == 8 && (q.group_size == 32 || q.group_size == 64 || q.group_size == 128) && ks % (q.group_size as usize) == 0);
        // The opt-in 4-bit routed experts reuse the fused W8 shared-expert
        // launch shape with 4-bit routed kernels. Every routed projection of
        // one block carries the same width, so one flag selects both kernels.
        let routed_q4 = block.gate_proj.is_q4()
            && block.up_proj.is_q4()
            && block.down_proj.is_q4();

        let gate_wv = block.gate_proj.weight.offset0_first_slice()?;
        let gate_sv = block.gate_proj.scales.offset0_first_slice()?;
        let up_wv = block.up_proj.weight.offset0_first_slice()?;
        let up_sv = block.up_proj.scales.offset0_first_slice()?;
        let down_wv = block.down_proj.weight.offset0_first_slice()?;
        let down_sv = block.down_proj.scales.offset0_first_slice()?;

        // Fused router top-k + routed gate/up gather is bit-identical and ON by
        // default for both 8-bit and 4-bit routed experts; set
        // `QWEN4_OPT_MOE_ROUTER_FUSE=0` to force the separate router launch.
        let fuse_router = std::env::var("QWEN4_OPT_MOE_ROUTER_FUSE")
            .map(|v| {
                let v = v.trim().to_ascii_lowercase();
                !matches!(v.as_str(), "0" | "false" | "no" | "off")
            })
            .unwrap_or(true);

        let captured = Rc::clone(&block);
        let call = Compiled::new(stream, 1, move |a| {
            if a.len() != 1 {
                return Err(Error::Other("expert read takes one stream".into()));
            }
            if can_fuse_bf16
                && a[0].dtype() == MlxDType::BF16
                && a[0].shape().len() == 3
                && a[0].shape()[0] == 1
                && a[0].shape()[2] == k
            {
                let m = a[0].shape()[1];
                if let (
                    ExpertInputProj::Bf16 { proj_all, .. },
                    DenseLinear::Bf16(shared_down),
                ) = (&captured.input, &captured.shared_down)
                {
                    if m == 1 {
                        let proj = proj_all.call(&a[0])?;
                        let logits = proj.slice_axis(2, 0, ne)?;
                        let gate_in = proj.slice_axis(2, ne + 2 * ks, ne + 2 * ks + 1)?;
                        let (x_act, indices, scores) = if fuse_router {
                            if routed_q4 {
                                fused.router_gather_gate_up_swiglu_q4(
                                    &a[0], &gate_wv, &gate_sv, &up_wv, &up_sv, &logits, k, ni,
                                    top_k, 8, 2,
                                )?
                            } else {
                                fused.router_gather_gate_up_swiglu(
                                    &a[0], &gate_wv, &gate_sv, &up_wv, &up_sv, &logits, k, ni,
                                    top_k, 8, 2,
                                )?
                            }
                        } else {
                            let (indices, scores) = fused.router_softmax_topk(&logits, top_k)?;
                            let x_act = fused.gather_gate_up_swiglu(
                                &a[0],
                                &gate_wv,
                                &gate_sv,
                                &up_wv,
                                &up_sv,
                                &indices,
                                k,
                                ni,
                            )?;
                            (x_act, indices, scores)
                        };
                        let out = fused.down_shared_combine(
                            &x_act,
                            &down_wv,
                            &down_sv,
                            &indices,
                            &scores,
                            &proj,
                            &gate_in,
                            &shared_down.weight,
                            ni,
                            ks,
                            k,
                            ne,
                            ne + ks,
                        )?;
                        return Ok(vec![out]);
                    } else if (2..=8).contains(&m) && !routed_q4 && ne == 256 && top_k == 8 {
                        let proj = proj_all.call(&a[0])?;
                        let logits = proj.slice_axis(2, 0, ne)?;
                        let out = fused.slot_m4_moe_bf16(
                            &a[0],
                            &logits,
                            &proj,
                            &gate_wv,
                            &gate_sv,
                            &up_wv,
                            &up_sv,
                            &down_wv,
                            &down_sv,
                            &shared_down.weight,
                            k,
                            ni,
                            ks,
                            ne,
                            top_k,
                            ne,
                            ne + ks,
                            ne + 2 * ks,
                        )?;
                        return Ok(vec![out]);
                    }
                }
            }
            if can_fuse_w8 && a[0].dtype() == MlxDType::BF16 && a[0].shape() == [1, 1, k] {
                if let DenseLinear::Affine(sdown_q) = &captured.shared_down {
                    let (logits, sgu_buf, sg_off, su_off, gate_off) = match &captured.input {
                        ExpertInputProj::SplitRouterBf16 { gate, sgu_q, .. } => {
                            let logits = gate.call(&a[0])?;
                            let sgu_proj = sgu_q.call(&a[0])?;
                            (logits, sgu_proj, 0usize, ks, 2 * ks)
                        }
                        ExpertInputProj::Cat4W8 { proj_all_q, .. } => {
                            let proj_q = proj_all_q.call(&a[0])?;
                            let logits = proj_q.slice_axis(2, 0, ne)?;
                            (logits, proj_q, ne, ne + ks, ne + 2 * ks)
                        }
                        ExpertInputProj::Bf16 { .. } => unreachable!(),
                    };
                    let (x_act, indices, scores) = if fuse_router {
                        if routed_q4 {
                            fused.router_gather_gate_up_swiglu_q4(
                                &a[0], &gate_wv, &gate_sv, &up_wv, &up_sv, &logits, k, ni, top_k,
                                8, 2,
                            )?
                        } else {
                            fused.router_gather_gate_up_swiglu(
                                &a[0], &gate_wv, &gate_sv, &up_wv, &up_sv, &logits, k, ni, top_k,
                                8, 2,
                            )?
                        }
                    } else {
                        let (indices, scores) = fused.router_softmax_topk(&logits, top_k)?;
                        let x_act = if routed_q4 {
                            fused.gather_gate_up_swiglu_q4(
                                &a[0],
                                &gate_wv,
                                &gate_sv,
                                &up_wv,
                                &up_sv,
                                &indices,
                                k,
                                ni,
                            )?
                        } else {
                            fused.gather_gate_up_swiglu(
                                &a[0],
                                &gate_wv,
                                &gate_sv,
                                &up_wv,
                                &up_sv,
                                &indices,
                                k,
                                ni,
                            )?
                        };
                        (x_act, indices, scores)
                    };
                    let out = if routed_q4 {
                        fused.down_shared_w8_combine_q4(
                            &x_act,
                            &down_wv,
                            &down_sv,
                            &indices,
                            &scores,
                            &sgu_buf,
                            &sgu_buf,
                            &sdown_q.weight,
                            &sdown_q.scales,
                            &sdown_q.biases,
                            ni,
                            ks,
                            sdown_q.group_size as usize,
                            k,
                            sg_off,
                            su_off,
                            gate_off,
                        )?
                    } else {
                        fused.down_shared_w8_combine(
                            &x_act,
                            &down_wv,
                            &down_sv,
                            &indices,
                            &scores,
                            &sgu_buf,
                            &sgu_buf,
                            &sdown_q.weight,
                            &sdown_q.scales,
                            &sdown_q.biases,
                            ni,
                            ks,
                            sdown_q.group_size as usize,
                            k,
                            sg_off,
                            su_off,
                            gate_off,
                        )?
                    };
                    return Ok(vec![out]);
                }
            }
            Ok(vec![expert_block(&captured, &a[0], top_k, normalize)?])
        })?;
        Ok(Self {
            call,
            block,
            top_k,
            normalize,
        })
    }

    fn read(&self, x: &Array) -> Result<Array> {
        let shape = x.shape();
        if shape.len() != 3 || shape[0] != 1 || !(1..=8).contains(&shape[1]) {
            return expert_block(&self.block, x, self.top_k, self.normalize);
        }
        let mut out = self.call.call(std::slice::from_ref(x))?;
        out.pop()
            .ok_or_else(|| Error::Other("expert read produced nothing".into()))
    }
}

/// One gated-delta mixer, traced for single-token decode and eager for
/// multi-token prefill.
///
/// `gated_delta` already takes the convolution and recurrent state as arguments
/// and returns the next ones, so it is a pure function of them and traces as it
/// stands. Single-token decode replays the traced graph; multi-token prefill
/// runs eagerly so one-off prompt shapes pay no trace compilation cost.
struct GatedSeam {
    decode: Compiled,
    verify_rows: Option<Compiled>,
    weights: Rc<GatedDelta>,
    recurrence: Rc<GatedDeltaRecurrence>,
    recurrence_prefill: Rc<GatedDeltaRecurrence>,
    depthwise: Rc<CausalDepthwiseConv>,
    config: Config,
}

/// Trace `gated_delta` over the single-token decode recurrence layout.
fn gated_compiled(
    stream: &Stream,
    weights: Rc<GatedDelta>,
    fused_gdn: Option<Rc<GdnDecodeStep>>,
    recurrence: Rc<GatedDeltaRecurrence>,
    depthwise: Rc<CausalDepthwiseConv>,
    config: Config,
) -> Result<Compiled> {
    let hk = config.text.linear_num_key_heads;
    let hv = config.text.linear_num_value_heads;
    let conv_dim = config.conv_dim();
    let value_dim = config.value_dim();
    Compiled::new(stream, 3, move |a| {
        if a.len() != 3 {
            return Err(Error::Other(
                "gated delta takes x, conv state and recurrent state".into(),
            ));
        }
        let tokens = a[0].shape()[1];
        if let Some(fused) = &fused_gdn {
            if tokens == 1
                && a[0].dtype() == MlxDType::BF16
                && a[1].dtype() == MlxDType::BF16
                && a[2].dtype() == MlxDType::F32
            {
                let (qkv, z, b, a_in) = match &weights.input {
                    GdnInputProj::Bf16 { qkv_z, b, a: a_w, .. }
                        if qkv_z.weight.shape()[0] == conv_dim + value_dim =>
                    {
                        let qkv_z_out = qkv_z.call(&a[0])?;
                        (
                            qkv_z_out.slice_axis(2, 0, conv_dim)?,
                            qkv_z_out.slice_axis(2, conv_dim, conv_dim + value_dim)?,
                            b.call(&a[0])?,
                            a_w.call(&a[0])?,
                        )
                    }
                    GdnInputProj::QuantCat {
                        qkv_zba,
                        conv_dim: c_dim,
                        value_dim: v_dim,
                        num_v_heads: nvh,
                    } if *c_dim == conv_dim && *v_dim == value_dim && *nvh == hv => {
                        let all = qkv_zba.call(&a[0])?;
                        let s1 = conv_dim;
                        let s2 = s1 + value_dim;
                        let s3 = s2 + hv;
                        (
                            all.slice_axis(2, 0, s1)?,
                            all.slice_axis(2, s1, s2)?,
                            all.slice_axis(2, s2, s3)?,
                            all.slice_axis(2, s3, s3 + hv)?,
                        )
                    }
                    _ => {
                        let (out, conv, recurrent) = gated_delta(
                            &weights,
                            &recurrence,
                            &depthwise,
                            &a[0],
                            tokens,
                            &a[1],
                            &a[2],
                            &config,
                        )?;
                        return Ok(vec![out, conv, recurrent]);
                    }
                };
                let (next_conv, next_recurrent, gated) = fused.call(
                    &qkv,
                    &z,
                    &b,
                    &a_in,
                    &a[1],
                    &weights.conv.weight,
                    &weights.a_log,
                    &weights.dt_bias,
                    &a[2],
                    &weights.norm,
                    hk,
                    hv,
                )?;
                let out = weights.out.call(&gated)?;
                return Ok(vec![out, next_conv, next_recurrent]);
            }
        }
        let (out, conv, recurrent) = gated_delta(
            &weights,
            &recurrence,
            &depthwise,
            &a[0],
            tokens,
            &a[1],
            &a[2],
            &config,
        )?;
        Ok(vec![out, conv, recurrent])
    })
}

impl GatedSeam {
    fn new(
        stream: &Stream,
        weights: &GatedDelta,
        fused_gdn: Option<Rc<GdnDecodeStep>>,
        recurrence: Rc<GatedDeltaRecurrence>,
        recurrence_prefill: Rc<GatedDeltaRecurrence>,
        depthwise: Rc<CausalDepthwiseConv>,
        config: Config,
    ) -> Result<Self> {
        let weights = Rc::new(weights.clone());
        let verify_rows = if let Some(fused) = fused_gdn.clone() {
            let w_v = Rc::clone(&weights);
            let hk = config.text.linear_num_key_heads;
            let hv = config.text.linear_num_value_heads;
            let conv_dim = config.conv_dim();
            let value_dim = config.value_dim();
            let can_fuse_rows = match &weights.input {
                GdnInputProj::Bf16 { qkv_z, .. } => {
                    qkv_z.weight.shape()[0] == conv_dim + value_dim
                }
                GdnInputProj::QuantCat {
                    conv_dim: c_dim,
                    value_dim: v_dim,
                    num_v_heads: nvh,
                    ..
                } => *c_dim == conv_dim && *v_dim == value_dim && *nvh == hv,
            };
            if can_fuse_rows {
                Some(Compiled::new(stream, 5, move |a| {
                    let (qkv_z_out, b_in, a_in) = match &w_v.input {
                        GdnInputProj::Bf16 {
                            qkv_z,
                            b,
                            a: a_w,
                            ..
                        } => (
                            verify_projection(&a[0], |input| qkv_z.call(input))?,
                            verify_projection(&a[0], |input| b.call(input))?,
                            verify_projection(&a[0], |input| a_w.call(input))?,
                        ),
                        GdnInputProj::QuantCat { qkv_zba, .. } => {
                            let all = verify_projection(&a[0], |input| qkv_zba.call(input))?;
                            let s2 = conv_dim + value_dim;
                            let s3 = s2 + hv;
                            (
                                all.clone(),
                                all.slice_axis(2, s2, s3)?,
                                all.slice_axis(2, s3, s3 + hv)?,
                            )
                        }
                    };
                    let (next_conv, conv_input, next_recurrent, row_states, gated) = fused
                        .call_rows(
                            &qkv_z_out,
                            &b_in,
                            &a_in,
                            &a[1],
                            &w_v.conv.weight,
                            &w_v.a_log,
                            &w_v.dt_bias,
                            &a[2],
                            &w_v.norm,
                            hk,
                            hv,
                        )?;
                    let out = verify_projection(&gated, |input| w_v.out.call(input))?;
                    Ok(vec![out, next_conv, next_recurrent, conv_input, row_states])
                })?)
            } else {
                None
            }
        } else {
            None
        };
        let decode = gated_compiled(
            stream,
            Rc::clone(&weights),
            fused_gdn,
            Rc::clone(&recurrence),
            Rc::clone(&depthwise),
            config.clone(),
        )?;
        Ok(Self {
            decode,
            verify_rows,
            weights,
            recurrence,
            recurrence_prefill,
            depthwise,
            config,
        })
    }

    fn call_rows_with_states(
        &self,
        x: &Array,
        conv: &Array,
        recurrent: &Array,
        row_states_kernel: &GatedDeltaRowStates,
    ) -> Result<(Array, Array, Array, Array, Array)> {
        let tokens = x.shape()[1];
        if (1..=16).contains(&tokens)
            && x.dtype() == MlxDType::BF16
            && conv.dtype() == MlxDType::BF16
            && recurrent.dtype() == MlxDType::F32
        {
            if let Some(vr) = &self.verify_rows {
                let mut out = vr.call(&[x.clone(), conv.clone(), recurrent.clone()])?;
                let row_states = out.pop().unwrap();
                let conv_input = out.pop().unwrap();
                let next_recurrent = out.pop().unwrap();
                let next_conv = out.pop().unwrap();
                let out_arr = out.pop().unwrap();
                return Ok((out_arr, next_conv, next_recurrent, conv_input, row_states));
            }
        }
        gated_delta_with_states(
            &self.weights,
            row_states_kernel,
            &self.depthwise,
            x,
            tokens,
            conv,
            recurrent,
            &self.config,
        )
    }

    /// `(x, conv state, recurrent state) -> (out, next conv, next recurrent)`.
    fn call(
        &self,
        x: &Array,
        conv: &Array,
        recurrent: &Array,
        prefill: bool,
    ) -> Result<(Array, Array, Array)> {
        let tokens = x.shape()[1];
        if tokens != 1 {
            let rec = if prefill {
                &self.recurrence_prefill
            } else {
                &self.recurrence
            };
            return gated_delta(
                &self.weights,
                rec,
                &self.depthwise,
                x,
                tokens,
                conv,
                recurrent,
                &self.config,
            );
        }
        let mut out = self.decode.call(&[x.clone(), conv.clone(), recurrent.clone()])?;
        let next_recurrent = out
            .pop()
            .ok_or_else(|| Error::Other("gated delta produced no recurrent state".into()))?;
        let next_conv = out
            .pop()
            .ok_or_else(|| Error::Other("gated delta produced no conv state".into()))?;
        let out = out
            .pop()
            .ok_or_else(|| Error::Other("gated delta produced no output".into()))?;
        Ok((out, next_conv, next_recurrent))
    }
}

/// One gated-delta step over `tokens` rows.
#[allow(clippy::too_many_arguments)]
fn gated_delta(
    weights: &GatedDelta,
    recurrence: &GatedDeltaRecurrence,
    depthwise: &CausalDepthwiseConv,
    x: &Array,
    tokens: usize,
    conv_state: &Array,
    recurrent: &Array,
    config: &Config,
) -> Result<(Array, Array, Array)> {
    let t = &config.text;
    let hk = t.linear_num_key_heads;
    let hv = t.linear_num_value_heads;
    let dk = t.linear_key_head_dim;
    let dv = t.linear_value_head_dim;
    let key_dim = config.key_dim();
    let conv_dim = config.conv_dim();

    let (qkv, z, b, a) = match &weights.input {
        GdnInputProj::Bf16 { qkv, z, b, a, .. } => (
            qkv.call(x)?,
            reshape_at("gdn z", &z.call(x)?, &[1, tokens, hv, dv])?,
            b.call(x)?,
            a.call(x)?,
        ),
        GdnInputProj::QuantCat {
            qkv_zba,
            conv_dim: c_dim,
            value_dim: v_dim,
            num_v_heads: nvh,
        } => {
            let all = qkv_zba.call(x)?;
            let s1 = *c_dim;
            let s2 = s1 + *v_dim;
            let s3 = s2 + *nvh;
            (
                all.slice_axis(2, 0, s1)?,
                reshape_at("gdn z", &all.slice_axis(2, s1, s2)?, &[1, tokens, hv, dv])?,
                all.slice_axis(2, s2, s3)?,
                all.slice_axis(2, s3, s3 + *nvh)?,
            )
        }
    };

    // Depthwise causal convolution over the trailing `kernel - 1` rows plus
    // this step's projection.
    // The convolution kernel reads zero history and returns one row per input
    // row, so it is fed the `kernel - 1` history rows plus this step's rows and
    // the leading `kernel - 1` outputs are dropped. That is exactly a causal
    // convolution with carried state.
    let conv_input = Array::concat(&[conv_state, &qkv], 1)?;
    let keep = t.linear_conv_kernel_dim - 1;
    let next_conv = conv_input.slice_axis(1, tokens, tokens + keep)?;
    let conv_full = depthwise.call(&conv_input.cast(MlxDType::BF16)?, &weights.conv.weight)?;
    let conv_out = silu(&conv_full.slice_axis(1, keep, keep + tokens)?)?;

    let q = reshape_at("gdn q", &conv_out.slice_axis(2, 0, key_dim)?, &[1, tokens, hk, dk])?;
    let k = reshape_at(
        "gdn k",
        &conv_out.slice_axis(2, key_dim, 2 * key_dim)?,
        &[1, tokens, hk, dk],
    )?;
    let v = reshape_at(
        "gdn v",
        &conv_out.slice_axis(2, 2 * key_dim, conv_dim)?,
        &[1, tokens, hv, dv],
    )?;

    // L2 normalization with the epsilon added after the sum of squares. This
    // differs from an RMS norm and from the base family's `eps / d` form.
    let norm_qk = |u: &Array| -> Result<Array> {
        let sum = u.square()?.sum(&[-1], true)?;
        Ok(u.mul(&sum.add(&scalar(&sum, 1e-6)?)?.rsqrt()?)?)
    };
    // The recurrence kernel requires BF16 q/k/v/beta and FP32 g/state.
    let q = norm_qk(&q)?
        .mul(&scalar(&q, (dk as f64).powf(-0.5))?)?
        .cast(MlxDType::BF16)?;
    let k = norm_qk(&k)?.cast(MlxDType::BF16)?;
    let v = v.cast(MlxDType::BF16)?;

    // g = exp(-exp(A_log) * softplus(a + dt_bias)); beta = sigmoid(b).
    let shifted = a.add(&weights.dt_bias)?;
    let softplus = shifted.logaddexp(&scalar(&shifted, 0.0)?)?;
    let g = weights
        .a_log
        .cast(MlxDType::F32)?
        .exp()?
        .neg()?
        .mul(&softplus.cast(MlxDType::F32)?)?
        .exp()?;
    let beta = b.cast(MlxDType::BF16)?.sigmoid()?;

    let (y, next_recurrent) = recurrence.call(&q, &k, &v, &g, &beta, recurrent)?;

    // Sigmoid-gated RMSNorm over each value head, multiplied in FP32.
    let normed = y.fast_rms_norm(&weights.norm, t.rms_norm_eps)?;
    let gated = normed
        .cast(MlxDType::F32)?
        .mul(&z.cast(MlxDType::F32)?.sigmoid()?)?
        .cast(MlxDType::BF16)?;
    let out = weights.out.call(&reshape_at("gdn out", &gated, &[1, tokens, hv * dv])?)?;
    Ok((out, next_conv, next_recurrent))
}

/// Multi-row gated-delta step that also returns `(conv_input, row_states)` for
/// O(1) speculative rollback to any prefix `1..=tokens`.
#[allow(clippy::too_many_arguments)]
fn gated_delta_with_states(
    weights: &GatedDelta,
    recurrence: &GatedDeltaRowStates,
    depthwise: &CausalDepthwiseConv,
    x: &Array,
    tokens: usize,
    conv_state: &Array,
    recurrent: &Array,
    config: &Config,
) -> Result<(Array, Array, Array, Array, Array)> {
    let t = &config.text;
    let hk = t.linear_num_key_heads;
    let hv = t.linear_num_value_heads;
    let dk = t.linear_key_head_dim;
    let dv = t.linear_value_head_dim;
    let key_dim = config.key_dim();
    let conv_dim = config.conv_dim();

    let (qkv, z, b, a) = match &weights.input {
        GdnInputProj::Bf16 { qkv, z, b, a, .. } => (
            qkv.call(x)?,
            reshape_at("gdn z", &z.call(x)?, &[1, tokens, hv, dv])?,
            b.call(x)?,
            a.call(x)?,
        ),
        GdnInputProj::QuantCat {
            qkv_zba,
            conv_dim: c_dim,
            value_dim: v_dim,
            num_v_heads: nvh,
        } => {
            let all = qkv_zba.call(x)?;
            let s1 = *c_dim;
            let s2 = s1 + *v_dim;
            let s3 = s2 + *nvh;
            (
                all.slice_axis(2, 0, s1)?,
                reshape_at("gdn z", &all.slice_axis(2, s1, s2)?, &[1, tokens, hv, dv])?,
                all.slice_axis(2, s2, s3)?,
                all.slice_axis(2, s3, s3 + *nvh)?,
            )
        }
    };

    let conv_input = Array::concat(&[conv_state, &qkv], 1)?;
    let keep = t.linear_conv_kernel_dim - 1;
    let next_conv = conv_input.slice_axis(1, tokens, tokens + keep)?;
    let conv_full = depthwise.call(&conv_input.cast(MlxDType::BF16)?, &weights.conv.weight)?;
    let conv_out = silu(&conv_full.slice_axis(1, keep, keep + tokens)?)?;

    let q = reshape_at("gdn q", &conv_out.slice_axis(2, 0, key_dim)?, &[1, tokens, hk, dk])?;
    let k = reshape_at(
        "gdn k",
        &conv_out.slice_axis(2, key_dim, 2 * key_dim)?,
        &[1, tokens, hk, dk],
    )?;
    let v = reshape_at(
        "gdn v",
        &conv_out.slice_axis(2, 2 * key_dim, conv_dim)?,
        &[1, tokens, hv, dv],
    )?;

    let norm_qk = |u: &Array| -> Result<Array> {
        let sum = u.square()?.sum(&[-1], true)?;
        Ok(u.mul(&sum.add(&scalar(&sum, 1e-6)?)?.rsqrt()?)?)
    };
    let q = norm_qk(&q)?
        .mul(&scalar(&q, (dk as f64).powf(-0.5))?)?
        .cast(MlxDType::BF16)?;
    let k = norm_qk(&k)?.cast(MlxDType::BF16)?;
    let v = v.cast(MlxDType::BF16)?;

    let shifted = a.add(&weights.dt_bias)?;
    let softplus = shifted.logaddexp(&scalar(&shifted, 0.0)?)?;
    let g = weights
        .a_log
        .cast(MlxDType::F32)?
        .exp()?
        .neg()?
        .mul(&softplus.cast(MlxDType::F32)?)?
        .exp()?;
    let beta = b.cast(MlxDType::BF16)?.sigmoid()?;

    let (y, next_recurrent, row_states) = recurrence.call(&q, &k, &v, &g, &beta, recurrent)?;

    let normed = y.fast_rms_norm(&weights.norm, t.rms_norm_eps)?;
    let gated = normed
        .cast(MlxDType::F32)?
        .mul(&z.cast(MlxDType::F32)?.sigmoid()?)?
        .cast(MlxDType::BF16)?;
    let out = weights.out.call(&reshape_at("gdn out", &gated, &[1, tokens, hv * dv])?)?;
    Ok((out, next_conv, next_recurrent, conv_input, row_states))
}

/// Router, top-k selection, routed experts and the gated shared expert.
fn expert_block(
    block: &ExpertBlock,
    x: &Array,
    top_k: usize,
    normalize: bool,
) -> Result<Array> {
    let (gates, cat4_out) = match &block.input {
        ExpertInputProj::Bf16 { gate, .. } => (gate.call(x)?, None),
        ExpertInputProj::SplitRouterBf16 { gate, .. } => (gate.call(x)?, None),
        ExpertInputProj::Cat4W8 {
            proj_all_q,
            num_experts,
            ..
        } => {
            let proj = proj_all_q.call(x)?;
            let g = proj.slice_axis(2, 0, *num_experts)?;
            (g, Some(proj))
        }
    };
    // The reference softmaxes the router logits in FP32.
    let probs = gates.softmax_with(-1, true)?;
    let rank = probs.shape().len();
    let num_experts = probs.shape()[rank - 1];
    let rows = x.shape()[1];
    let width = x.shape()[x.shape().len() - 1];

    // Match the reference implementation's routing and reduction regimes:
    // - Short calls (<= 8 rows, including decode): descending top-k with FP32
    //   renormalization, matching the fused short-row router.
    // - Long prefill (> 8 rows): argpartition top-k with activation-dtype
    //   renormalization, sorted expert dispatch when `rows * top_k >= 64`, and
    //   FP32 weighted combine for `rows >= 1024`.
    let indices = if rows <= 8 {
        let ascending = probs.argsort(-1)?;
        let selected = ascending.slice_axis(rank - 1, num_experts - top_k, num_experts)?;
        let reverse = Array::arange(
            probs.stream(),
            (top_k - 1) as f32,
            -1.0,
            -1.0,
            MlxDType::I64,
        )?
        .reshape(&[1, 1, top_k])?
        .broadcast_to(selected.shape())?;
        selected.take_along_axis(&reverse, rank as i32 - 1)?
    } else {
        probs
            .argpartition(num_experts - top_k, -1)?
            .slice_axis(rank - 1, num_experts - top_k, num_experts)?
    };

    let mut scores = probs.take_along_axis(&indices, -1)?;
    if normalize {
        if rows <= 8 {
            let wide = scores.cast(MlxDType::F32)?;
            let total = wide.sum(&[-1], true)?;
            scores = wide.div(&total)?.cast(scores.dtype())?;
        } else {
            let total = scores.sum(&[-1], true)?;
            scores = scores.div(&total)?;
        }
    }

    let route = reshape_at("moe route", &indices, &[1, rows, top_k])?;
    let down = if rows * top_k >= 64 {
        let flat_idx = route.reshape(&[rows * top_k])?;
        let order = flat_idx.argsort(0)?;
        let inv_order = order.argsort(0)?;
        let topk_i32 = Array::from_i32(x.stream(), &[], &[top_k as i32])?;
        let row_map = order.cast(MlxDType::I32)?.floor_divide(&topk_i32)?;
        let x_rows = reshape_at("moe rows", x, &[rows, 1, width])?;
        let x_sorted = x_rows.take(&row_map, 0)?;
        let idx_sorted = flat_idx.take(&order, 0)?;
        let up = block.up_proj.gather_with_sort(&x_sorted, &idx_sorted, true)?;
        let gate = block.gate_proj.gather_with_sort(&x_sorted, &idx_sorted, true)?;
        let activated = silu(&gate)?.mul(&up)?;
        let down_sorted = block.down_proj.gather_with_sort(&activated, &idx_sorted, true)?;
        let down_unsorted = down_sorted.take(&inv_order, 0)?;
        reshape_at("moe down unsorted", &down_unsorted, &[1, rows, top_k, 1, width])?
    } else {
        let flat = reshape_at("moe flat", x, &[1, rows, 1, 1, width])?;
        let up = block.up_proj.gather(&flat, &route)?;
        let gate = block.gate_proj.gather(&flat, &route)?;
        let activated = silu(&gate)?.mul(&up)?;
        block.down_proj.gather(&activated, &route)?
    };

    let weights = reshape_at("moe scores", &scores, &[1, rows, top_k, 1, 1])?;
    let combined = if rows >= 1024 {
        down.cast(MlxDType::F32)?
            .mul(&weights.cast(MlxDType::F32)?)?
            .sum(&[-3], false)?
            .cast(down.dtype())?
    } else {
        down.mul(&weights)?.sum(&[-3], false)?
    };
    let routed = reshape_at("moe routed", &combined, &[1, rows, width])?;

    let (shared_gate_out, shared_up_out, shared_scale_in) = match &block.input {
        ExpertInputProj::Bf16 {
            shared_gate,
            shared_up,
            shared_expert_gate,
            ..
        } => (
            shared_gate.call(x)?,
            shared_up.call(x)?,
            shared_expert_gate.call(x)?,
        ),
        ExpertInputProj::SplitRouterBf16 {
            sgu_q, shared_dim, ..
        } => {
            let sgu = sgu_q.call(x)?;
            let ks = *shared_dim;
            (
                sgu.slice_axis(2, 0, ks)?,
                sgu.slice_axis(2, ks, 2 * ks)?,
                sgu.slice_axis(2, 2 * ks, 2 * ks + 1)?,
            )
        }
        ExpertInputProj::Cat4W8 {
            num_experts,
            shared_dim,
            ..
        } => {
            let proj = cat4_out
                .as_ref()
                .ok_or_else(|| Error::Other("Cat4W8 missing concatenated projection".into()))?;
            let ne = *num_experts;
            let ks = *shared_dim;
            (
                proj.slice_axis(2, ne, ne + ks)?,
                proj.slice_axis(2, ne + ks, ne + 2 * ks)?,
                proj.slice_axis(2, ne + 2 * ks, ne + 2 * ks + 1)?,
            )
        }
    };
    let shared = block
        .shared_down
        .call(&silu(&shared_gate_out)?.mul(&shared_up_out)?)?;
    let shared_scale = shared_scale_in.sigmoid()?;
    routed.add(&shared.mul(&shared_scale)?)
}

/// Hash the trailing n-gram context into one row index per head on the host.
///
/// Matches MLX's int64 `remainder` (Euclidean floor-mod for positive `sz`) and
/// EOS segment resets bit-for-bit, avoiding a mid-graph GPU synchronization at
/// the per-layer embedding site.
fn ngram_indices_host(
    history: &[i64],
    length: usize,
    ple: &PerLayerEmbedding,
    ngram_size: usize,
    heads_per_ngram: usize,
    eos: i64,
) -> Vec<i64> {
    let total = history.len();
    let mut seg_start = Vec::with_capacity(total);
    let mut last_eos = -1i64;
    for (p, &tok) in history.iter().enumerate() {
        seg_start.push(last_eos + 1);
        if tok == eos {
            last_eos = p as i64;
        }
    }
    let heads = (ngram_size - 1) * heads_per_ngram;
    let start_pos = total - length;
    let mut out = Vec::with_capacity(length * heads);
    let mut sh = vec![eos; ngram_size];
    for p in start_pos..total {
        let pos_in_seg = (p as i64) - seg_start[p];
        sh[0] = history[p];
        for s in 1..ngram_size {
            if pos_in_seg >= s as i64 && p >= s {
                sh[s] = history[p - s];
            } else {
                sh[s] = eos;
            }
        }
        for ngram in 2..=ngram_size {
            let start = (ngram - 2) * heads_per_ngram;
            let mut mixed = sh[0].wrapping_mul(ple.multipliers[0]);
            for position in 1..ngram {
                mixed ^= sh[position].wrapping_mul(ple.multipliers[position]);
            }
            for h in 0..heads_per_ngram {
                let sz = ple.head_sizes[start + h];
                let rem = mixed.rem_euclid(sz);
                out.push(rem + ple.head_offsets[start + h]);
            }
        }
    }
    out
}

impl Qwen4Model {
    pub fn load(stream: Stream, directory: &Path, config: Config) -> Result<Self> {
        let quant = QuantLaneConfig::from_env()?;
        Self::load_with_quant(stream, directory, config, &quant)
    }

    pub fn load_with_quant(
        stream: Stream,
        directory: &Path,
        config: Config,
        quant: &QuantLaneConfig,
    ) -> Result<Self> {
        let weights = Weights::load_with_quant(&stream, directory, &config, quant)?;
        Self::from_parts(stream, config, weights)
    }

    /// Build the model over already-loaded weights.
    pub fn from_parts(stream: Stream, config: Config, weights: Weights) -> Result<Self> {
        let recurrence = Rc::new(GatedDeltaRecurrence::new(&stream)?);
        let recurrence_prefill =
            Rc::new(GatedDeltaRecurrence::with_layout(&stream, GatedDeltaLayout::Pipelined16)?);
        let rope = HalfSplitRope::new(&stream, config.rotary_dim())?;
        // Inverse frequencies as `1 / theta^(2i / rotary)`, formed in FP32 and
        // raised to `theta` before the reciprocal (matching reference bit-for-bit).
        let rotary = config.rotary_dim();
        let half = rotary / 2;
        let theta = config.text.rope_parameters.rope_theta;
        let inv_freq = Array::scalar(&stream, theta, MlxDType::F32)?
            .pow(
                &Array::arange(&stream, 0.0, rotary as f32, 2.0, MlxDType::F32)?
                    .div(&Array::scalar(&stream, rotary as f32, MlxDType::F32)?)?,
            )?
            .reshape(&[half])?;
        let inv_freq = Array::scalar(&stream, 1.0, MlxDType::F32)?.div(&inv_freq)?;
        stream.eval(std::slice::from_ref(&inv_freq))?;
        let depthwise = Rc::new(CausalDepthwiseConv::new(&stream)?);
        let groups = config.text.hc_count;
        let width = config.text.hidden_size;
        let eps = config.text.rms_norm_eps;
        let fused_hc =
            FusedHyperRead::new(&stream, groups, width, config.text.hc_lowrank, eps)?;
        let fused_moe = FusedMoeDecode::new(&stream)?;
        let fused_gdn = if config.text.linear_key_head_dim == 128
            && config.text.linear_value_head_dim == 128
            && config.text.linear_conv_kernel_dim == 4
        {
            Some(GdnDecodeStep::new(
                &stream,
                config.text.linear_key_head_dim,
                eps,
            )?)
        } else {
            None
        };
        let fused_qsa = FusedQsaDecode::new(
            &stream,
            eps,
            config.text.indexer_head_dim,
            config.text.head_dim,
        )?;
        let qsa_scores = QsaIndexerScores::new(&stream)?;
        let qsa_scores_tiled = QsaIndexerScoresTiled::new(&stream)?;
        let qsa_select = QsaIndexerSelect::new(&stream)?;
        let qsa_sparse_prefill = FusedQsaSparsePrefill::new(&stream)?;
        let lm_head_screen = match &weights.lm_head {
            DenseLinear::Bf16(lin)
                if lin.weight.dtype() == MlxDType::BF16
                    && lin.weight.shape().len() == 2
                    && lin.weight.shape()[1] % 256 == 0 =>
            {
                Some(CertifiedLmHead::prepare(&stream, &lin.weight)?)
            }
            _ => None,
        };
        let hc = weights
            .layers
            .iter()
            .enumerate()
            .map(|(index, layer)| {
                Ok(LayerHc {
                    attn: HyperRead::new(
                        &stream,
                        Rc::clone(&fused_hc),
                        &layer.attn_hc,
                        groups,
                        width,
                        eps,
                        index > 0 && layer.ple.is_none(),
                    )?,
                    mlp: HyperRead::new(
                        &stream,
                        Rc::clone(&fused_hc),
                        &layer.mlp_hc,
                        groups,
                        width,
                        eps,
                        true,
                    )?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let mixer_hc = HyperRead::new(
            &stream,
            Rc::clone(&fused_hc),
            &weights.mixer,
            groups,
            width,
            eps,
            !weights.layers.is_empty(),
        )?;
        let experts = weights
            .layers
            .iter()
            .map(|layer| {
                ExpertRead::new(
                    &stream,
                    Rc::clone(&fused_moe),
                    &layer.experts,
                    config.text.num_experts_per_tok,
                    config.text.norm_topk_prob,
                )
            })
            .collect::<Result<Vec<_>>>()?;
        let gated = weights
            .layers
            .iter()
            .map(|layer| match &layer.mixer {
                Mixer::GatedDelta(g) => Ok(Some(GatedSeam::new(
                    &stream,
                    g,
                    fused_gdn.clone(),
                    Rc::clone(&recurrence),
                    Rc::clone(&recurrence_prefill),
                    Rc::clone(&depthwise),
                    config.clone(),
                )?)),
                Mixer::SparseAttention(_) => Ok(None),
            })
            .collect::<Result<Vec<_>>>()?;
        let ple_decode = if let Some(ple) = weights.layers.iter().find_map(|l| l.ple.as_ref()) {
            let ple_c = ple.clone();
            let depthwise_c = Rc::clone(&depthwise);
            let cfg_c = config.clone();
            let stream_c = stream.clone();
            let heads = cfg_c.ngram_heads();
            let head_dim = ple_c.head_dim;
            let state_len = cfg_c.ple_state_len();
            let taps = cfg_c.text.ple_conv_kernel_size;
            let dilation = cfg_c.text.ngram_size;
            Some(Compiled::new(&stream, 2, move |a| {
                let stacked = &a[0];
                let hidden = &a[1];
                let conv_state = &a[2];
                let decoded = stacked.from_fp8(MlxDType::BF16)?;
                let embeddings = reshape_at(
                    "ple embeddings",
                    &decoded.mul(&Array::scalar(&stream_c, ple_c.scale, MlxDType::BF16)?)?,
                    &[1, 1, heads * head_dim],
                )?;
                let keys = reshape_at(
                    "ple keys",
                    &hyper_norm(&ple_c.key.call(&embeddings)?, &ple_c.norm_key, groups, width, eps)?,
                    &[1, 1, groups, width],
                )?;
                let values = ple_c.value.call(&embeddings)?;
                let queries = reshape_at(
                    "ple queries",
                    &hyper_norm(hidden, &ple_c.norm_query, groups, width, eps)?,
                    &[1, 1, groups, width],
                )?;
                let gate = keys.mul(&queries)?.sum(&[-1], true)?;
                let gate = gate.div(&scalar(&gate, (width as f64).sqrt())?)?;
                let clipped = gate
                    .sign()?
                    .mul(&gate.abs()?.maximum(&scalar(&gate, 1e-6)?)?.sqrt()?)?;
                let gated = clipped
                    .sigmoid()?
                    .mul(&reshape_at("ple values", &values, &[1, 1, 1, width])?)?;
                let gated = reshape_at("ple gated", &gated, &[1, 1, groups * width])?;
                let normed = hyper_norm(&gated, &ple_c.norm_conv, groups, width, eps)?;
                let normed_bf16 = normed.cast(MlxDType::BF16)?;
                let history = Array::concat(&[conv_state, &normed_bf16], 1)?;
                let mut taps_rows = Vec::with_capacity(taps);
                for tap in 0..taps {
                    let at = state_len - tap * dilation;
                    taps_rows.push(history.slice_axis(1, at, at + 1)?);
                }
                let window = Array::concat(&taps_rows.iter().rev().collect::<Vec<_>>(), 1)?;
                let conv_full = depthwise_c.call(&window, &ple_c.conv.weight)?;
                let conv_out = silu(&conv_full.slice_axis(1, taps - 1, taps)?)?;
                let next_conv =
                    history.slice_axis(1, history.shape()[1] - state_len, history.shape()[1])?;
                let total = gated.add(&conv_out)?;
                Ok(vec![total, next_conv])
            })?)
        } else {
            None
        };
        let mut model = Self {
            config,
            stream,
            weights,
            rope,
            inv_freq,
            depthwise,
            fused_hc,
            fused_moe,
            fused_gdn,
            fused_qsa,
            qsa_scores,
            qsa_scores_tiled,
            qsa_select,
            qsa_sparse_prefill,
            lm_head_screen,
            lm_head_certified_calls: 0,
            lm_head_certified_fallbacks: 0,
            hc,
            experts,
            gated,
            ple_decode,
            mixer_hc,
            state: Vec::new(),
            ple_state: None,
            position: 0,
            cached_tokens: Vec::new(),
            checkpoints: Vec::new(),
            prefix_checkpoint_stride: None,
            max_prefix_checkpoints: DEFAULT_MAX_PREFIX_CHECKPOINTS,
            last_reused_prompt_tokens: 0,
            invalid: None,
            tap_layers: Vec::new(),
            tap_max_tail: None,
            captured_taps: Vec::new(),
            gdn_row_states: None,
        };
        model.reset_state();
        Ok(model)
    }

    pub fn config(&self) -> &Config {
        &self.config
    }

    pub(crate) fn embed_weight(&self) -> &Array {
        &self.weights.embed
    }

    pub(crate) fn lm_head_call(&self, x: &Array) -> Result<Array> {
        self.weights.lm_head.call(x)
    }

    /// Run a multi-row speculative verification pass (`1..=8` tokens),
    /// returning `(greedy_predictions, taps, RowCapture)`.
    ///
    /// Captures per-row GDN & PLE states so `rollback_rows` can roll back to
    /// any prefix `keep_rows in 1..=token_ids.len()` in O(1) without recomputing.
    pub fn verify_rows_greedy_with_taps(
        &mut self,
        token_ids: &[u32],
    ) -> Result<(Vec<u32>, Option<Array>, RowCapture)> {
        if let Some(reason) = &self.invalid {
            return Err(Error::Other(format!("session is poisoned: {reason}")));
        }
        let tokens = token_ids.len();
        if tokens == 0 {
            return Err(Error::Other("verify_rows needs at least one token".into()));
        }
        if self.gdn_row_states.is_none() {
            self.gdn_row_states = Some(GatedDeltaRowStates::new(&self.stream)?);
        }
        let result = (|| -> Result<(Vec<u32>, Option<Array>, RowCapture)> {
            let (all_mixed, taps, capture) = self.forward_rows_with_state(token_ids)?;
            self.position += tokens;
            self.cached_tokens.extend_from_slice(token_ids);
            let used_screen = tokens <= 16 && self.lm_head_screen.is_some();
            let preds_arr = if let (true, Some(screen)) = (tokens <= 16, self.lm_head_screen.as_ref()) {
                self.lm_head_certified_calls += 1;
                screen.argmax_certified_rows(&all_mixed)?
            } else {
                let logits = self.weights.lm_head.call(&all_mixed)?;
                logits.argmax(-1)?.cast(MlxDType::I32)?
            };
            // Evaluate predictions, taps, and live state together in one submit.
            let mut to_eval = Vec::with_capacity(self.state.len() * 2 + 4);
            to_eval.push(preds_arr.clone());
            if let Some(ref t) = taps {
                to_eval.push(t.clone());
            }
            for s in &self.state {
                match s {
                    LayerState::GatedDelta { conv, recurrent } => {
                        to_eval.push(conv.clone());
                        to_eval.push(recurrent.clone());
                    }
                    LayerState::Attention {
                        keys,
                        values,
                        index_keys,
                        pooled,
                        ..
                    } => {
                        to_eval.push(keys.clone());
                        to_eval.push(values.clone());
                        to_eval.push(index_keys.clone());
                        if let Some(p) = pooled {
                            to_eval.push(p.clone());
                        }
                    }
                }
            }
            if let Some(ref ple) = self.ple_state {
                to_eval.push(ple.conv.clone());
            }
            self.stream.eval(&to_eval)?;
            let bytes = preds_arr.to_bytes_ready()?;
            let mut preds_i32 = bytes
                .chunks_exact(4)
                .map(|b| i32::from_ne_bytes([b[0], b[1], b[2], b[3]]))
                .collect::<Vec<_>>();
            if used_screen && preds_i32.iter().any(|&id| id < 0) {
                self.lm_head_certified_fallbacks += 1;
                let logits = self.weights.lm_head.call(&all_mixed)?;
                let full = logits.argmax(-1)?.cast(MlxDType::I32)?;
                self.stream.eval(std::slice::from_ref(&full))?;
                let fb_bytes = full.to_bytes_ready()?;
                preds_i32 = fb_bytes
                    .chunks_exact(4)
                    .map(|b| i32::from_ne_bytes([b[0], b[1], b[2], b[3]]))
                    .collect();
            }
            let preds = preds_i32.into_iter().map(|id| id as u32).collect::<Vec<_>>();
            Ok((preds, taps, capture))
        })();
        match result {
            Ok(v) => Ok(v),
            Err(error) => {
                self.invalid = Some(error.to_string());
                Err(error)
            }
        }
    }

    /// Roll back all four mutable state classes to the exact state after the
    /// first `keep_rows` rows of the `verify_rows_greedy_with_taps` call that
    /// produced `capture`.
    pub fn rollback_rows(&mut self, capture: RowCapture, keep_rows: usize) -> Result<()> {
        if let Some(reason) = &self.invalid {
            return Err(Error::Other(format!("session is poisoned: {reason}")));
        }
        let rows = self.cached_tokens.len() - capture.position;
        if keep_rows == 0 || keep_rows > rows {
            return Err(Error::Other(format!(
                "cannot keep {keep_rows} of {rows} verified rows"
            )));
        }
        if keep_rows == rows {
            // Full accept: live state is already exact; drop `capture` to free row_states.
            drop(capture);
            return Ok(());
        }
        let t = &self.config.text;
        let keep = t.linear_conv_kernel_dim - 1;
        let hv = t.linear_num_value_heads;
        let dv = t.linear_value_head_dim;
        let dk = t.linear_key_head_dim;
        let position = capture.position + keep_rows;
        let mut gdn = capture.gdn.iter();
        let mut to_eval = Vec::with_capacity(self.state.len() * 2 + 2);
        for (index, state) in self.state.iter_mut().enumerate() {
            match state {
                LayerState::GatedDelta { conv, recurrent } => {
                    let (captured_index, conv_input, row_states) = gdn
                        .next()
                        .ok_or_else(|| Error::Other("row capture is missing a gated layer".into()))?;
                    if *captured_index != index {
                        return Err(Error::Other(format!(
                            "row capture layer {captured_index} does not match layer {index}"
                        )));
                    }
                    let c = conv_input.slice_axis(1, keep_rows, keep_rows + keep)?.contiguous()?;
                    let r = reshape_at(
                        "rollback recurrent",
                        &row_states.slice_axis(0, keep_rows - 1, keep_rows)?,
                        &[1, hv, dv, dk],
                    )?
                    .contiguous()?;
                    to_eval.push(c.clone());
                    to_eval.push(r.clone());
                    *conv = c;
                    *recurrent = r;
                }
                LayerState::Attention {
                    pooled,
                    pooled_blocks,
                    offset,
                    ..
                } => {
                    if *offset < position {
                        return Err(Error::Other(format!(
                            "cannot trim attention offset {} to larger position {position}",
                            *offset
                        )));
                    }
                    *offset = position;
                    let keep_blocks = position / t.indexer_compress_ratio;
                    *pooled_blocks = keep_blocks;
                    if keep_blocks == 0 {
                        *pooled = None;
                    } else if let Some(p) = pooled {
                        if p.shape()[1] > keep_blocks {
                            let sliced = p.slice_axis(1, 0, keep_blocks)?.contiguous()?;
                            to_eval.push(sliced.clone());
                            *p = sliced;
                        }
                    }
                }
            }
        }
        if let (Some(ple_state), Some((history, ids))) = (&mut self.ple_state, &capture.ple) {
            let state_len = self.config.ple_state_len();
            let context = t.ngram_size - 1;
            let c = history.slice_axis(1, keep_rows, keep_rows + state_len)?.contiguous()?;
            to_eval.push(c.clone());
            ple_state.conv = c;
            ple_state.history = ids[keep_rows..keep_rows + context].to_vec();
        }
        if !to_eval.is_empty() {
            self.stream.eval(&to_eval)?;
        }
        // Explicitly drop `capture` after materialized contiguous copies so the
        // `[L, Hv, Dv, Dk]` scratch buffers are released immediately.
        drop(capture);
        self.position = position;
        self.cached_tokens.truncate(position);
        self.checkpoints.clear();
        Ok(())
    }

    /// Multi-row forward returning `(all_final_mixed [1, L, H], Option<taps [1, L, K*H]>, RowCapture)`.
    fn forward_rows_with_state(
        &mut self,
        token_ids: &[u32],
    ) -> Result<(Array, Option<Array>, RowCapture)> {
        let t = &self.config.text;
        let tokens = token_ids.len();
        let groups = t.hc_count;
        let width = t.hidden_size;
        let hc_hidden = self.config.hc_hidden();
        let start_position = self.position;

        let ids: Vec<i32> = token_ids
            .iter()
            .map(|&id| i32::try_from(id).map_err(|_| Error::Other("token id exceeds i32".into())))
            .collect::<Result<_>>()?;
        let ids_array = Array::from_i32(&self.stream, &[1, tokens], &ids)?;
        let mut hidden = self
            .weights
            .embed
            .take(&ids_array, 0)?
            .reshape(&[1, tokens, width])?
            .tile(&[1, 1, groups])?;
        if hidden.shape() != [1, tokens, hc_hidden] {
            return Err(Error::Other(format!(
                "embedding stream has shape {:?}, expected [1, {tokens}, {hc_hidden}]",
                hidden.shape()
            )));
        }

        let mut pending: Option<(Array, Array)> = None;
        let mut next_state = Vec::with_capacity(self.state.len());
        let previous = std::mem::take(&mut self.state);
        let mut previous_ple = self.ple_state.take();
        let mut next_ple = None;
        let mut gdn_capture = Vec::new();
        let mut ple_capture = None;
        let mut async_flush = Vec::with_capacity(16);
        let capture_taps = !self.tap_layers.is_empty();
        let mut step_taps: Vec<Array> = if capture_taps {
            Vec::with_capacity(self.tap_layers.len())
        } else {
            Vec::new()
        };
        let mut next_tap_cursor = 0usize;

        let row_states_kernel = self
            .gdn_row_states
            .as_ref()
            .ok_or_else(|| Error::Other("gdn_row_states kernel not initialized".into()))?;

        for (index, (layer, state)) in self.weights.layers.iter().zip(previous).enumerate() {
            if let Some(ple) = &layer.ple {
                if let Some((branch, gate)) = pending.take() {
                    hidden = hyper_write(&hidden, &branch, &gate, groups, width)?;
                }
                let (added, ple_next, conv_history, history_ids) = match previous_ple.take() {
                    Some(mut history) if (2..=4).contains(&tokens) => {
                        let mut conv = vec![history.conv.clone()];
                        let mut ids = history.history.clone();
                        let mut outputs = Vec::with_capacity(tokens);
                        for (row, &token) in token_ids.iter().enumerate() {
                            let input = hidden.slice_axis(1, row, row + 1)?.contiguous()?;
                            let (output, next) = self.per_layer_embedding(ple, &input, &[token], Some(history))?;
                            let length = next.conv.shape()[1];
                            conv.push(next.conv.slice_axis(1, length - 1, length)?);
                            outputs.push(output);
                            ids.push(token as i64);
                            history = next;
                        }
                        (concat_rows(&outputs)?, history, concat_rows(&conv)?, ids)
                    }
                    history => self.per_layer_embedding_with_history(ple, &hidden, token_ids, history)?,
                };
                hidden = hidden.add(&added)?;
                async_flush.push(ple_next.conv.clone());
                next_ple = Some(ple_next);
                ple_capture = Some((conv_history, history_ids));
            }

            let (written, mixed, injection) = self.hc[index].attn.verify(
                &hidden, pending.as_ref().map(|(branch, gate)| (branch, gate)),
            )?;
            hidden = written;
            let injection = injection.ok_or_else(|| {
                Error::Other("attention hyper-connection must produce an injection gate".into())
            })?;
            if capture_taps
                && next_tap_cursor < self.tap_layers.len()
                && self.tap_layers[next_tap_cursor] == index
            {
                step_taps.push(mixed.clone());
                next_tap_cursor += 1;
            }

            let (branch, next_layer_state) = match &layer.mixer {
                Mixer::GatedDelta(gdn_w) => {
                    let LayerState::GatedDelta { conv, recurrent } = state else {
                        return Err(Error::Other("layer state does not match its mixer".into()));
                    };
                    let (out, next_conv, next_recurrent, conv_input, row_states) =
                        if let Some(seam) = &self.gated[index] {
                            seam.call_rows_with_states(
                                &mixed,
                                &conv,
                                &recurrent,
                                row_states_kernel,
                            )?
                        } else {
                            gated_delta_with_states(
                                gdn_w,
                                row_states_kernel,
                                &self.depthwise,
                                &mixed,
                                tokens,
                                &conv,
                                &recurrent,
                                &self.config,
                            )?
                        };
                    gdn_capture.push((index, conv_input, row_states));
                    async_flush.push(next_conv.clone());
                    async_flush.push(next_recurrent.clone());
                    (
                        out,
                        LayerState::GatedDelta {
                            conv: next_conv,
                            recurrent: next_recurrent,
                        },
                    )
                }
                Mixer::SparseAttention(attention) => {
                    let sparse = (start_position + tokens) / t.indexer_compress_ratio > self.config.block_topk();
                    if sparse && (2..=4).contains(&tokens) {
                        let mut current = state;
                        let mut outputs = Vec::with_capacity(tokens);
                        for row in 0..tokens {
                            let input = mixed.slice_axis(1, row, row + 1)?.contiguous()?;
                            let (output, next) = self.sparse_attention(attention, &input, 1, current, false, false)?;
                            outputs.push(output);
                            current = next;
                        }
                        (concat_rows(&outputs)?, current)
                    } else {
                        self.sparse_attention(attention, &mixed, tokens, state, false, true)?
                    }
                }
            };
            next_state.push(next_layer_state);

            let (written, mixed, injection) =
                self.hc[index].mlp.verify(&hidden, Some((&branch, &injection)))?;
            let injection = injection.ok_or_else(|| {
                Error::Other("MLP hyper-connection must produce an injection gate".into())
            })?;
            let branch = verify_projection(&mixed, |input| self.experts[index].read(input))?;
            pending = Some((branch, injection));
            hidden = written;

            if index < EAGER_DISPATCH_WARMUP || index % EAGER_DISPATCH_EVERY == 0 {
                async_flush.push(hidden.clone());
                if let Some((ref br, ref gt)) = pending {
                    async_flush.push(br.clone());
                    async_flush.push(gt.clone());
                }
                self.stream.async_eval(&async_flush)?;
                async_flush.clear();
            }
        }

        self.state = next_state;
        self.ple_state = next_ple;

        let taps = if capture_taps {
            if step_taps.len() != self.tap_layers.len() {
                return Err(Error::Other(format!(
                    "captured {} tap layers, expected {}",
                    step_taps.len(),
                    self.tap_layers.len()
                )));
            }
            let refs: Vec<&Array> = step_taps.iter().collect();
            Some(Array::concat(&refs, 2)?)
        } else {
            None
        };

        let (_, mixed, _) = self.mixer_hc.verify(
            &hidden, pending.as_ref().map(|(branch, gate)| (branch, gate)),
        )?;

        Ok((
            mixed,
            taps,
            RowCapture {
                position: start_position,
                gdn: gdn_capture,
                ple: ple_capture,
            },
        ))
    }

    /// Configure optional layer-entry `mixed` tap capture (empty disables).
    /// Layer indices are sorted and deduplicated ascending.
    pub fn set_tap_layers(&mut self, mut layers: Vec<usize>, max_tail: Option<usize>) -> Result<()> {
        let num_layers = self.config.text.num_hidden_layers;
        for &l in &layers {
            if l >= num_layers {
                return Err(Error::Other(format!(
                    "tap layer index {l} out of range (num_hidden_layers={num_layers})"
                )));
            }
        }
        layers.sort_unstable();
        layers.dedup();
        self.tap_layers = layers;
        self.tap_max_tail = max_tail;
        self.captured_taps.clear();
        Ok(())
    }

    /// Discard any accumulated tap chunks without returning them.
    pub fn clear_captured_taps(&mut self) {
        self.captured_taps.clear();
    }

    /// Concatenate and return all accumulated tap chunks `[1, total_tokens, K * H]`
    /// (trimmed to `tap_max_tail` if configured), clearing the internal buffer.
    pub fn take_captured_taps(&mut self) -> Result<Option<Array>> {
        if self.captured_taps.is_empty() {
            return Ok(None);
        }
        let chunks = std::mem::take(&mut self.captured_taps);
        let merged = if chunks.len() == 1 {
            chunks.into_iter().next().unwrap()
        } else {
            let refs: Vec<&Array> = chunks.iter().collect();
            Array::concat(&refs, 1)?
        };
        let total = merged.shape()[1];
        if let Some(cap) = self.tap_max_tail {
            if total > cap {
                return Ok(Some(merged.slice_axis(1, total - cap, total)?));
            }
        }
        Ok(Some(merged))
    }

    fn trim_captured_taps_tail(&mut self) -> Result<()> {
        let Some(cap) = self.tap_max_tail else {
            return Ok(());
        };
        let total: usize = self.captured_taps.iter().map(|a| a.shape()[1]).sum();
        if total <= cap {
            return Ok(());
        }
        let mut drop_n = total - cap;
        while drop_n > 0 && !self.captured_taps.is_empty() {
            let first_len = self.captured_taps[0].shape()[1];
            if first_len <= drop_n {
                self.captured_taps.remove(0);
                drop_n -= first_len;
            } else {
                let sliced = self.captured_taps[0].slice_axis(1, drop_n, first_len)?;
                self.captured_taps[0] = sliced;
                drop_n = 0;
            }
        }
        Ok(())
    }

    fn reset_state(&mut self) {
        let t = &self.config.text;
        let keep = t.linear_conv_kernel_dim - 1;
        let conv_dim = self.config.conv_dim();
        let hv = t.linear_num_value_heads;
        let dv = t.linear_value_head_dim;
        let dk = t.linear_key_head_dim;
        let head_dim = t.head_dim;
        let kv_heads = t.num_key_value_heads;
        let index_dim = t.indexer_head_dim;
        self.state = (0..t.num_hidden_layers)
            .map(|index| {
                if self.config.is_attention(index) {
                    LayerState::Attention {
                        keys: Array::zeros(&self.stream, &[1, kv_heads, 0, head_dim], MlxDType::BF16)
                            .unwrap_or_else(|_| unreachable!()),
                        values: Array::zeros(&self.stream, &[1, kv_heads, 0, head_dim], MlxDType::BF16)
                            .unwrap_or_else(|_| unreachable!()),
                        index_keys: Array::zeros(&self.stream, &[1, 0, index_dim], MlxDType::BF16)
                            .unwrap_or_else(|_| unreachable!()),
                        index_capacity: 0,
                        pooled: None,
                        pooled_blocks: 0,
                        offset: 0,
                        capacity: 0,
                    }
                } else {
                    LayerState::GatedDelta {
                        conv: Array::zeros(&self.stream, &[1, keep, conv_dim], MlxDType::BF16)
                            .unwrap_or_else(|_| unreachable!()),
                        recurrent: Array::zeros(&self.stream, &[1, hv, dv, dk], MlxDType::F32)
                            .unwrap_or_else(|_| unreachable!()),
                    }
                }
            })
            .collect();
        self.ple_state = None;
        self.position = 0;
        self.cached_tokens.clear();
        self.checkpoints.clear();
        self.last_reused_prompt_tokens = 0;
        self.captured_taps.clear();
    }

    /// Release every per-request state array.
    pub fn reset(&mut self) {
        self.reset_state();
        self.invalid = None;
    }

    pub fn position(&self) -> usize {
        self.position
    }

    pub fn cached_tokens(&self) -> &[u32] {
        &self.cached_tokens
    }

    pub fn last_reused_prompt_tokens(&self) -> usize {
        self.last_reused_prompt_tokens
    }

    pub fn checkpoint_positions(&self) -> Vec<usize> {
        self.checkpoints.iter().map(|c| c.position).collect()
    }

    /// Configure a fixed global chunk stride for prefix-cached prefill.
    ///
    /// When `Some(stride)` is set, `prefill_prefix` and `step_cached` split
    /// multi-token prefill at global multiples of `stride` (independent of
    /// total prompt length) and record an atomic non-KV checkpoint at each
    /// boundary so cold and warm arms share identical prefill chunk geometry.
    /// `None` preserves the unmodified `PREFILL_STEP` schedule.
    pub fn set_prefix_checkpoint_stride(&mut self, stride: Option<usize>) {
        self.prefix_checkpoint_stride = stride.filter(|&s| s > 0);
    }

    /// Set the maximum number of retained in-session atomic non-KV checkpoints.
    pub fn set_max_prefix_checkpoints(&mut self, max_checkpoints: usize) {
        self.max_prefix_checkpoints = max_checkpoints.max(1);
        while self.checkpoints.len() > self.max_prefix_checkpoints {
            self.checkpoints.remove(0);
        }
    }

    /// Measure exact live byte sizes of all four mutable per-request state classes.
    pub fn state_inventory_bytes(&self) -> StateInventoryBytes {
        let mut inv = StateInventoryBytes::default();
        for s in &self.state {
            match s {
                LayerState::GatedDelta { conv, recurrent } => {
                    inv.gdn_conv1d_bytes += conv.numel() * conv.dtype().size_in_bytes();
                    inv.gdn_recurrent_bytes += recurrent.numel() * recurrent.dtype().size_in_bytes();
                }
                LayerState::Attention {
                    keys,
                    values: _,
                    index_keys,
                    pooled,
                    offset,
                    ..
                } => {
                    let kv_heads = keys.shape()[1];
                    let head_dim = keys.shape()[3];
                    let elem = keys.dtype().size_in_bytes();
                    inv.qsa_kv_bytes += 2 * kv_heads * (*offset) * head_dim * elem;
                    let idx_dim = index_keys.shape()[2];
                    inv.qsa_index_and_pooled_bytes +=
                        (*offset) * idx_dim * index_keys.dtype().size_in_bytes();
                    if let Some(p) = pooled {
                        inv.qsa_index_and_pooled_bytes += p.numel() * p.dtype().size_in_bytes();
                    }
                }
            }
        }
        if let Some(ple) = &self.ple_state {
            inv.ple_conv_and_history_bytes =
                ple.conv.numel() * ple.conv.dtype().size_in_bytes() + ple.history.len() * 8;
        }
        inv
    }

    /// Deep-snapshot all four mutable per-request state classes atomically at
    /// `self.position`. Every array is evaluated before publication and QSA
    /// buffers are sliced cleanly to `offset` so later updates cannot alias.
    pub fn snapshot(&self) -> Result<ModelSnapshot> {
        if let Some(reason) = &self.invalid {
            return Err(Error::Other(format!("session is poisoned: {reason}")));
        }
        self.eval_state()?;
        let mut layers = Vec::with_capacity(self.state.len());
        let mut to_eval = Vec::with_capacity(self.state.len() * 3 + 2);
        for s in &self.state {
            match s {
                LayerState::GatedDelta { conv, recurrent } => {
                    let c = conv.contiguous()?;
                    let r = recurrent.contiguous()?;
                    to_eval.push(c.clone());
                    to_eval.push(r.clone());
                    layers.push(LayerSnapshot::GatedDelta {
                        conv: c,
                        recurrent: r,
                    });
                }
                LayerState::Attention {
                    keys,
                    values,
                    index_keys,
                    pooled,
                    pooled_blocks,
                    offset,
                    ..
                } => {
                    let k = keys.slice_axis(2, 0, *offset)?.contiguous()?;
                    let v = values.slice_axis(2, 0, *offset)?.contiguous()?;
                    let ik = index_keys.slice_axis(1, 0, *offset)?.contiguous()?;
                    to_eval.push(k.clone());
                    to_eval.push(v.clone());
                    to_eval.push(ik.clone());
                    let p = match pooled {
                        Some(arr) if *pooled_blocks > 0 => {
                            let sliced = if arr.shape()[1] > *pooled_blocks {
                                arr.slice_axis(1, 0, *pooled_blocks)?
                            } else {
                                arr.clone()
                            };
                            let pc = sliced.contiguous()?;
                            to_eval.push(pc.clone());
                            Some(pc)
                        }
                        _ => None,
                    };
                    layers.push(LayerSnapshot::Attention {
                        keys: k,
                        values: v,
                        index_keys: ik,
                        index_capacity: *offset,
                        pooled: p,
                        pooled_blocks: *pooled_blocks,
                        offset: *offset,
                        capacity: *offset,
                    });
                }
            }
        }
        let ple = match &self.ple_state {
            Some(p) => {
                let c = p.conv.contiguous()?;
                to_eval.push(c.clone());
                Some(PleSnapshot {
                    conv: c,
                    history: p.history.clone(),
                })
            }
            None => None,
        };
        if !to_eval.is_empty() {
            self.stream.eval(&to_eval)?;
        }
        Ok(ModelSnapshot {
            layers,
            ple,
            position: self.position,
            tokens: self.cached_tokens.clone(),
        })
    }

    /// Atomically restore all four mutable state classes from `snap`.
    pub fn restore(&mut self, snap: &ModelSnapshot) -> Result<()> {
        if snap.layers.len() != self.state.len() {
            return Err(Error::Other(format!(
                "snapshot has {} layers, expected {}",
                snap.layers.len(),
                self.state.len()
            )));
        }
        let mut next = Vec::with_capacity(snap.layers.len());
        let mut gdn_cp = Vec::new();
        for (idx, s) in snap.layers.iter().enumerate() {
            match s {
                LayerSnapshot::GatedDelta { conv, recurrent } => {
                    gdn_cp.push((idx, conv.clone(), recurrent.clone()));
                    next.push(LayerState::GatedDelta {
                        conv: conv.clone(),
                        recurrent: recurrent.clone(),
                    });
                }
                LayerSnapshot::Attention {
                    keys,
                    values,
                    index_keys,
                    index_capacity,
                    pooled,
                    pooled_blocks,
                    offset,
                    capacity,
                } => {
                    next.push(LayerState::Attention {
                        keys: keys.clone(),
                        values: values.clone(),
                        index_keys: index_keys.clone(),
                        index_capacity: *index_capacity,
                        pooled: pooled.clone(),
                        pooled_blocks: *pooled_blocks,
                        offset: *offset,
                        capacity: *capacity,
                    });
                }
            }
        }
        self.state = next;
        self.ple_state = snap.ple.as_ref().map(|p| PleState {
            conv: p.conv.clone(),
            history: p.history.clone(),
        });
        self.position = snap.position;
        self.cached_tokens = snap.tokens.clone();
        self.checkpoints.clear();
        if snap.position > 0 {
            let is_global = self
                .prefix_checkpoint_stride
                .map_or(snap.position % PREFILL_STEP == 0, |s| snap.position % s == 0);
            self.checkpoints.push(NonKvCheckpoint {
                position: snap.position,
                global_boundary: is_global,
                gdn: gdn_cp,
                ple: snap.ple.clone(),
            });
        }
        self.invalid = None;
        self.eval_state()
    }

    /// Record an evaluated atomic non-KV checkpoint (`~61.55 MiB`: 30L GDN
    /// recurrent + 30L GDN conv1d + 1L PLE conv/history) at `self.position`.
    pub fn checkpoint_current(&mut self) -> Result<()> {
        if let Some(reason) = &self.invalid {
            return Err(Error::Other(format!("session is poisoned: {reason}")));
        }
        let is_global = self
            .prefix_checkpoint_stride
            .map_or(self.position % PREFILL_STEP == 0, |s| self.position % s == 0);
        self.record_non_kv_checkpoint(is_global)
    }

    fn record_non_kv_checkpoint(&mut self, global_boundary: bool) -> Result<()> {
        if self.position == 0 {
            return Ok(());
        }
        let mut gdn = Vec::new();
        let mut to_eval = Vec::with_capacity(self.state.len() * 2 + 1);
        for (idx, s) in self.state.iter().enumerate() {
            if let LayerState::GatedDelta { conv, recurrent } = s {
                let c = conv.contiguous()?;
                let r = recurrent.contiguous()?;
                to_eval.push(c.clone());
                to_eval.push(r.clone());
                gdn.push((idx, c, r));
            }
        }
        let ple = match &self.ple_state {
            Some(p) => {
                let c = p.conv.contiguous()?;
                to_eval.push(c.clone());
                Some(PleSnapshot {
                    conv: c,
                    history: p.history.clone(),
                })
            }
            None => None,
        };
        if !to_eval.is_empty() {
            self.stream.eval(&to_eval)?;
        }
        let cp = NonKvCheckpoint {
            position: self.position,
            global_boundary,
            gdn,
            ple,
        };
        if let Some(last) = self.checkpoints.last_mut() {
            if last.position == self.position {
                *last = cp;
                return Ok(());
            }
        }
        self.checkpoints.push(cp);
        while self.checkpoints.len() > self.max_prefix_checkpoints {
            self.checkpoints.remove(0);
        }
        Ok(())
    }

    /// Atomically restore non-KV state (30L GDN + 1L PLE) from `checkpoints[cp_idx]`
    /// and trim all 10L QSA states (offset, pooled_blocks, pooled slice) to `cp_pos`.
    fn restore_checkpoint_index(&mut self, cp_idx: usize) -> Result<usize> {
        let cp = self.checkpoints[cp_idx].clone();
        let cp_pos = cp.position;
        if cp_pos > self.position {
            return Err(Error::Other(format!(
                "checkpoint position {cp_pos} exceeds model position {}",
                self.position
            )));
        }
        // 1. Restore all 30L GDN (conv, recurrent) atomically.
        for (idx, conv, recurrent) in cp.gdn {
            match self.state.get_mut(idx) {
                Some(LayerState::GatedDelta {
                    conv: dst_c,
                    recurrent: dst_r,
                }) => {
                    *dst_c = conv;
                    *dst_r = recurrent;
                }
                _ => {
                    return Err(Error::Other(format!(
                        "checkpoint layer {idx} does not match GDN state"
                    )));
                }
            }
        }
        // 2. Restore 1L PLE (conv, history) atomically.
        self.ple_state = cp.ple.map(|p| PleState {
            conv: p.conv,
            history: p.history,
        });
        // 3. Trim all 10L QSA states (offset + pooled_blocks + pooled slice) atomically
        //    so pooled block count always matches `cp_pos / compress_ratio`.
        let compress_ratio = self.config.text.indexer_compress_ratio;
        let keep_blocks = cp_pos / compress_ratio;
        let mut trimmed_pooled = Vec::new();
        for layer_state in &mut self.state {
            if let LayerState::Attention {
                offset,
                pooled,
                pooled_blocks,
                ..
            } = layer_state
            {
                if cp_pos > *offset {
                    return Err(Error::Other(format!(
                        "cannot trim QSA offset {} to larger position {cp_pos}",
                        *offset
                    )));
                }
                *offset = cp_pos;
                *pooled_blocks = keep_blocks;
                if keep_blocks == 0 {
                    *pooled = None;
                } else if let Some(p) = pooled {
                    if p.shape()[1] > keep_blocks {
                        let sliced = p.slice_axis(1, 0, keep_blocks)?.contiguous()?;
                        trimmed_pooled.push(sliced.clone());
                        *p = sliced;
                    }
                }
            }
        }
        if !trimmed_pooled.is_empty() {
            self.stream.eval(&trimmed_pooled)?;
        }
        self.position = cp_pos;
        self.cached_tokens.truncate(cp_pos);
        self.checkpoints.truncate(cp_idx + 1);
        self.invalid = None;
        Ok(cp_pos)
    }

    /// Rewind all four state classes atomically to the highest retained
    /// checkpoint at or below `lcp`. Never falls back to KV-only trim: if no
    /// atomic non-KV checkpoint exists `<= lcp`, resets cleanly to `0`.
    pub fn trim_to_checkpoint(&mut self, lcp: usize) -> Result<usize> {
        if let Some(reason) = &self.invalid {
            return Err(Error::Other(format!("session is poisoned: {reason}")));
        }
        if lcp > self.position {
            return Err(Error::Other(format!(
                "trim_to_checkpoint({lcp}) exceeds current position {}",
                self.position
            )));
        }
        if lcp == 0 {
            self.reset();
            return Ok(0);
        }
        if let Some(cp_idx) = self.checkpoints.iter().rposition(|c| c.position <= lcp) {
            return self.restore_checkpoint_index(cp_idx);
        }
        self.reset();
        Ok(0)
    }

    /// Rewind all four mutable state classes atomically to exact token position
    /// `lcp` (restoring the highest atomic checkpoint `<= lcp` and replaying
    /// any delta `cp..lcp` cleanly; never leaves GDN/conv1d/PLE/pooled stale).
    pub fn trim_to(&mut self, lcp: usize) -> Result<usize> {
        if let Some(reason) = &self.invalid {
            return Err(Error::Other(format!("session is poisoned: {reason}")));
        }
        if lcp > self.position {
            return Err(Error::Other(format!(
                "trim_to({lcp}) exceeds current position {}",
                self.position
            )));
        }
        if lcp == self.position {
            self.eval_state()?;
            return Ok(lcp);
        }
        if lcp == 0 {
            self.reset();
            return Ok(0);
        }
        let saved_prefix = self.cached_tokens[..lcp].to_vec();
        let cp_pos = self.trim_to_checkpoint(lcp)?;
        if cp_pos < lcp {
            self.prefill_prefix(&saved_prefix[cp_pos..lcp])?;
        }
        Ok(self.position)
    }

    /// Prefill `token_ids` without scoring logits, using the configured chunk
    /// schedule and recording an atomic non-KV checkpoint at each chunk end.
    pub fn prefill_prefix(&mut self, token_ids: &[u32]) -> Result<()> {
        if let Some(reason) = &self.invalid {
            return Err(Error::Other(format!("session is poisoned: {reason}")));
        }
        if token_ids.is_empty() {
            return Ok(());
        }
        let result = self.prefill_chunks(token_ids, true);
        if let Err(ref error) = result {
            self.invalid = Some(error.to_string());
        }
        result
    }

    fn prefill_chunks(&mut self, prefix: &[u32], record_checkpoints: bool) -> Result<()> {
        let mut pos = 0;
        while pos < prefix.len() {
            let abs_pos = self.position;
            let remaining = prefix.len() - pos;
            let (chunk_len, is_global) = match self.prefix_checkpoint_stride {
                Some(stride) => {
                    let next_global = ((abs_pos / stride) + 1) * stride;
                    let to_global = next_global - abs_pos;
                    if remaining >= to_global {
                        (to_global, true)
                    } else {
                        (remaining, false)
                    }
                }
                None => {
                    let len = PREFILL_STEP.min(remaining);
                    (len, (abs_pos + len) % PREFILL_STEP == 0)
                }
            };
            let end = pos + chunk_len;
            let _ = self.forward_hidden(&prefix[pos..end], false)?;
            self.position += chunk_len;
            self.cached_tokens.extend_from_slice(&prefix[pos..end]);
            self.eval_state()?;
            apxinf_mlx::clear_cache()?;
            if record_checkpoints {
                self.record_non_kv_checkpoint(is_global)?;
            }
            pos = end;
        }
        Ok(())
    }

    fn score_final_token_greedy(&mut self, last_token: u32) -> Result<u32> {
        let last = self
            .forward_hidden(std::slice::from_ref(&last_token), true)?
            .ok_or_else(|| Error::Other("final step produced no hidden row".into()))?;
        self.position += 1;
        self.cached_tokens.push(last_token);
        if let Some(screen) = &self.lm_head_screen {
            self.lm_head_certified_calls += 1;
            let cert = screen.argmax_certified(&last)?;
            self.eval_step_with_gdn_state(&cert)?;
            let id = cert.to_i32_scalar_ready()?;
            if id >= 0 {
                return Ok(id as u32);
            }
            self.lm_head_certified_fallbacks += 1;
            let logits = screen.full_logits(&last)?;
            let next = logits.argmax(-1)?;
            self.stream.eval_nosync(std::slice::from_ref(&next))?;
            return next.to_u32_scalar_ready();
        }
        let logits = self.weights.lm_head.call(&last)?;
        let next = logits.argmax(-1)?;
        self.eval_step_with_gdn_state(&next)?;
        next.to_u32_scalar_ready()
    }

    /// Multi-turn prefix-reusing greedy step over `full_prompt`.
    ///
    /// Computes the longest common prefix with `self.cached_tokens`, restores
    /// the highest matching atomic checkpoint (all 30L GDN + 1L PLE + trimmed
    /// 10L QSA KV/index/pooled), prefills only the uncached suffix along the
    /// same chunk geometry, and returns `(next_token_id, reused_prompt_tokens)`.
    pub fn step_cached(&mut self, full_prompt: &[u32]) -> Result<(u32, usize)> {
        if let Some(reason) = &self.invalid {
            return Err(Error::Other(format!("session is poisoned: {reason}")));
        }
        if full_prompt.is_empty() {
            return Err(Error::Other("step_cached needs at least one token".into()));
        }
        let result = (|| -> Result<(u32, usize)> {
            let max_reuse = self
                .cached_tokens
                .len()
                .min(full_prompt.len().saturating_sub(1));
            let mut lcp = 0usize;
            while lcp < max_reuse && self.cached_tokens[lcp] == full_prompt[lcp] {
                lcp += 1;
            }
            let exact_prompt_boundary = lcp == full_prompt.len() - 1;
            let cp_idx = if lcp == 0 {
                None
            } else if exact_prompt_boundary {
                self.checkpoints.iter().rposition(|c| c.position == lcp)
                    .or_else(|| {
                        if self.prefix_checkpoint_stride.is_some() {
                            self.checkpoints
                                .iter()
                                .rposition(|c| c.global_boundary && c.position <= lcp)
                        } else {
                            self.checkpoints.iter().rposition(|c| c.position <= lcp)
                        }
                    })
            } else if self.prefix_checkpoint_stride.is_some() {
                self.checkpoints
                    .iter()
                    .rposition(|c| c.global_boundary && c.position <= lcp)
            } else {
                self.checkpoints.iter().rposition(|c| c.position <= lcp)
            };
            let reused = match cp_idx {
                Some(idx) => self.restore_checkpoint_index(idx)?,
                None => {
                    if self.position > 0 {
                        self.reset();
                    }
                    0
                }
            };
            if full_prompt.len() - 1 > reused {
                self.prefill_chunks(&full_prompt[reused..full_prompt.len() - 1], true)?;
            }
            let tok = self.score_final_token_greedy(full_prompt[full_prompt.len() - 1])?;
            self.last_reused_prompt_tokens = reused;
            Ok((tok, reused))
        })();
        match result {
            Ok(pair) => Ok(pair),
            Err(error) => {
                self.invalid = Some(error.to_string());
                Err(error)
            }
        }
    }

    /// Multi-turn prefix-reusing full-BF16 logits step over `full_prompt`.
    /// Returns `(logits [1, 1, vocab_size], reused_prompt_tokens)`.
    pub fn forward_logits_cached(&mut self, full_prompt: &[u32]) -> Result<(Array, usize)> {
        if let Some(reason) = &self.invalid {
            return Err(Error::Other(format!("session is poisoned: {reason}")));
        }
        if full_prompt.is_empty() {
            return Err(Error::Other(
                "forward_logits_cached needs at least one token".into(),
            ));
        }
        let result = (|| -> Result<(Array, usize)> {
            let max_reuse = self
                .cached_tokens
                .len()
                .min(full_prompt.len().saturating_sub(1));
            let mut lcp = 0usize;
            while lcp < max_reuse && self.cached_tokens[lcp] == full_prompt[lcp] {
                lcp += 1;
            }
            let exact_prompt_boundary = lcp == full_prompt.len() - 1;
            let cp_idx = if lcp == 0 {
                None
            } else if exact_prompt_boundary {
                self.checkpoints.iter().rposition(|c| c.position == lcp)
                    .or_else(|| {
                        if self.prefix_checkpoint_stride.is_some() {
                            self.checkpoints
                                .iter()
                                .rposition(|c| c.global_boundary && c.position <= lcp)
                        } else {
                            self.checkpoints.iter().rposition(|c| c.position <= lcp)
                        }
                    })
            } else if self.prefix_checkpoint_stride.is_some() {
                self.checkpoints
                    .iter()
                    .rposition(|c| c.global_boundary && c.position <= lcp)
            } else {
                self.checkpoints.iter().rposition(|c| c.position <= lcp)
            };
            let reused = match cp_idx {
                Some(idx) => self.restore_checkpoint_index(idx)?,
                None => {
                    if self.position > 0 {
                        self.reset();
                    }
                    0
                }
            };
            if full_prompt.len() - 1 > reused {
                self.prefill_chunks(&full_prompt[reused..full_prompt.len() - 1], true)?;
            }
            let last_tok = full_prompt[full_prompt.len() - 1];
            let last = self
                .forward_hidden(std::slice::from_ref(&last_tok), true)?
                .ok_or_else(|| Error::Other("final step produced no hidden row".into()))?;
            self.position += 1;
            self.cached_tokens.push(last_tok);
            self.last_reused_prompt_tokens = reused;
            let logits = self.weights.lm_head.call(&last)?;
            Ok((logits, reused))
        })();
        match result {
            Ok(pair) => Ok(pair),
            Err(error) => {
                self.invalid = Some(error.to_string());
                Err(error)
            }
        }
    }

    pub fn stream(&self) -> &Stream {
        &self.stream
    }

    /// `(certified_calls, certified_fallbacks)` observed on greedy `step()` rows.
    pub fn lm_head_certified_stats(&self) -> (u64, u64) {
        (self.lm_head_certified_calls, self.lm_head_certified_fallbacks)
    }

    /// Reset certified screen call/fallback counters (e.g. between requests).
    pub fn reset_lm_head_certified_stats(&mut self) {
        self.lm_head_certified_calls = 0;
        self.lm_head_certified_fallbacks = 0;
    }

    fn eval_state(&self) -> Result<()> {
        let mut arrays = Vec::with_capacity(self.state.len() * 3 + 2);
        for layer_state in &self.state {
            match layer_state {
                LayerState::GatedDelta { conv, recurrent } => {
                    arrays.push(conv.clone());
                    arrays.push(recurrent.clone());
                }
                LayerState::Attention {
                    keys,
                    values,
                    index_keys,
                    pooled,
                    ..
                } => {
                    arrays.push(keys.clone());
                    arrays.push(values.clone());
                    arrays.push(index_keys.clone());
                    if let Some(p) = pooled {
                        arrays.push(p.clone());
                    }
                }
            }
        }
        if let Some(ple) = &self.ple_state {
            arrays.push(ple.conv.clone());
        }
        self.stream.eval_nosync(&arrays)
    }

    /// Evaluate `target` together with all GDN recurrent/conv states and PLE
    /// conv state in one synchronous barrier before returning from `step()`.
    fn eval_step_with_gdn_state(&self, target: &Array) -> Result<()> {
        let mut arrays = Vec::with_capacity(self.state.len() * 2 + 2);
        arrays.push(target.clone());
        for layer_state in &self.state {
            if let LayerState::GatedDelta { conv, recurrent } = layer_state {
                arrays.push(conv.clone());
                arrays.push(recurrent.clone());
            }
        }
        if let Some(ple) = &self.ple_state {
            arrays.push(ple.conv.clone());
        }
        self.stream.eval_nosync(&arrays)
    }

    /// Run one greedy (`T = 0`) step over `token_ids` and return the next token id.
    ///
    /// Multi-token prompts prefill `token_ids[..len - 1]` in bounded chunks
    /// matching the reference implementation's prefill schedule (flushing state
    /// and allocator cache between chunks) and then score the final prompt
    /// token. Single-token decode calls run directly.
    ///
    /// Greedy steps use the certified q8 g64 argmax screen when prepared, falling
    /// back cleanly to the full BF16 head if the certificate ever fails (`-1`).
    /// Non-greedy sampling (`T > 0`, `top_k`, `top_p`, `logprobs`) must call
    /// [`forward_logits`](Self::forward_logits) to obtain full BF16 logits.
    pub fn step(&mut self, token_ids: &[u32]) -> Result<u32> {
        if let Some(reason) = &self.invalid {
            return Err(Error::Other(format!("session is poisoned: {reason}")));
        }
        let tokens = token_ids.len();
        if tokens == 0 {
            return Err(Error::Other("step needs at least one token".into()));
        }
        let result = (|| -> Result<u32> {
            if tokens > 1 {
                let record = self.prefix_checkpoint_stride.is_some();
                self.prefill_chunks(&token_ids[..tokens - 1], record)?;
            }
            self.score_final_token_greedy(token_ids[tokens - 1])
        })();
        match result {
            Ok(id) => Ok(id),
            Err(error) => {
                self.invalid = Some(error.to_string());
                Err(error)
            }
        }
    }

    /// Run one step over `token_ids` and return the full `[1, 1, vocab_size]`
    /// BF16 logits without invoking the greedy argmax screen. Used for non-greedy
    /// sampling (`T > 0`, `top_k`, `top_p`, `logprobs`).
    pub fn forward_logits(&mut self, token_ids: &[u32]) -> Result<Array> {
        if let Some(reason) = &self.invalid {
            return Err(Error::Other(format!("session is poisoned: {reason}")));
        }
        let tokens = token_ids.len();
        if tokens == 0 {
            return Err(Error::Other("forward_logits needs at least one token".into()));
        }
        let result = (|| -> Result<Array> {
            if tokens > 1 {
                let record = self.prefix_checkpoint_stride.is_some();
                self.prefill_chunks(&token_ids[..tokens - 1], record)?;
            }
            let last_tok = token_ids[tokens - 1];
            let last = self
                .forward_hidden(std::slice::from_ref(&last_tok), true)?
                .ok_or_else(|| Error::Other("final step produced no hidden row".into()))?;
            self.position += 1;
            self.cached_tokens.push(last_tok);
            self.weights.lm_head.call(&last)
        })();
        match result {
            Ok(logits) => Ok(logits),
            Err(error) => {
                self.invalid = Some(error.to_string());
                Err(error)
            }
        }
    }

    fn forward_hidden(&mut self, token_ids: &[u32], need_last: bool) -> Result<Option<Array>> {
        let t = &self.config.text;
        let tokens = token_ids.len();
        let groups = t.hc_count;
        let width = t.hidden_size;
        let hc_hidden = self.config.hc_hidden();

        let ids: Vec<i32> = token_ids
            .iter()
            .map(|&id| i32::try_from(id).map_err(|_| Error::Other("token id exceeds i32".into())))
            .collect::<Result<_>>()?;
        let ids_array = Array::from_i32(&self.stream, &[1, tokens], &ids)?;
        let mut hidden = self
            .weights
            .embed
            .take(&ids_array, 0)?
            .reshape(&[1, tokens, width])?
            .tile(&[1, 1, groups])?;
        if hidden.shape() != [1, tokens, hc_hidden] {
            return Err(Error::Other(format!(
                "embedding stream has shape {:?}, expected [1, {tokens}, {hc_hidden}]",
                hidden.shape()
            )));
        }

        // A pending write from the previous block is applied inside the next
        // hyper-connection norm, or by the per-layer embedding when present.
        let mut pending: Option<(Array, Array)> = None;
        let mut next_state = Vec::with_capacity(self.state.len());
        let previous = std::mem::take(&mut self.state);
        let mut previous_ple = self.ple_state.take();
        let mut next_ple = None;
        let mut async_flush = if tokens == 1 {
            Vec::with_capacity(12)
        } else {
            Vec::new()
        };
        let capture_taps = !self.tap_layers.is_empty();
        let mut step_taps: Vec<Array> = if capture_taps {
            Vec::with_capacity(self.tap_layers.len())
        } else {
            Vec::new()
        };
        let mut next_tap_cursor = 0usize;

        for (index, (layer, state)) in self.weights.layers.iter().zip(previous).enumerate() {
            if let Some(ple) = &layer.ple {
                if let Some((branch, gate)) = pending.take() {
                    hidden = hyper_write(&hidden, &branch, &gate, groups, width)?;
                }
                let (added, ple_next) = self.per_layer_embedding(
                    ple,
                    &hidden,
                    token_ids,
                    previous_ple.take(),
                )?;
                hidden = hidden.add(&added)?;
                if tokens == 1 {
                    async_flush.push(ple_next.conv.clone());
                }
                next_ple = Some(ple_next);
            }

            let (mixed, injection) = if let Some((branch, gate)) = pending.take() {
                let (written, m, inj) =
                    self.hc[index].attn.write_and_read(&hidden, &branch, &gate)?;
                hidden = written;
                (m, inj)
            } else {
                self.hc[index].attn.read(&hidden)?
            };
            let injection = injection.ok_or_else(|| {
                Error::Other("attention hyper-connection must produce an injection gate".into())
            })?;
            if capture_taps
                && next_tap_cursor < self.tap_layers.len()
                && self.tap_layers[next_tap_cursor] == index
            {
                step_taps.push(mixed.clone());
                next_tap_cursor += 1;
            }

            let (branch, next_layer_state) = match &layer.mixer {
                Mixer::GatedDelta(_) => {
                    let LayerState::GatedDelta { conv, recurrent } = state else {
                        return Err(Error::Other("layer state does not match its mixer".into()));
                    };
                    let seam = self.gated[index]
                        .as_ref()
                        .ok_or_else(|| Error::Other("gated layer has no seam".into()))?;
                    let (out, next_conv, next_recurrent) =
                        seam.call(&mixed, &conv, &recurrent, tokens >= 64)?;
                    if tokens == 1 {
                        async_flush.push(next_conv.clone());
                        async_flush.push(next_recurrent.clone());
                    }
                    (
                        out,
                        LayerState::GatedDelta {
                            conv: next_conv,
                            recurrent: next_recurrent,
                        },
                    )
                }
                Mixer::SparseAttention(a) => {
                    let flush_gathered = tokens >= 2048
                        && self.position + tokens > 16384
                        && (need_last || index + 1 < self.weights.layers.len());
                    self.sparse_attention(a, &mixed, tokens, state, flush_gathered, false)?
                }
            };
            next_state.push(next_layer_state);

            // Both attention and MLP hyper-connections fuse any pending write
            // into the grouped RMSNorm kernel on single-token decode.
            let (written, mixed, injection) =
                self.hc[index].mlp.write_and_read(&hidden, &branch, &injection)?;
            let injection = injection.ok_or_else(|| {
                Error::Other("MLP hyper-connection must produce an injection gate".into())
            })?;
            let branch = self.experts[index].read(&mixed)?;
            pending = Some((branch, injection));
            hidden = written;

            if tokens == 1
                && (index < EAGER_DISPATCH_WARMUP || index % EAGER_DISPATCH_EVERY == 0)
            {
                async_flush.push(hidden.clone());
                if let Some((ref br, ref gt)) = pending {
                    async_flush.push(br.clone());
                    async_flush.push(gt.clone());
                }
                self.stream.async_eval(&async_flush)?;
                async_flush.clear();
            } else if tokens >= 2048
                && index + 1 < self.weights.layers.len()
                && matches!(layer.mixer, Mixer::SparseAttention(_))
            {
                // Flush at each live QSA attention boundary (every 4 layers, 9 evals
                // per chunk) during long multi-token prefill, including the preceding
                // GDN layers' states, so scratch buffers are freed per 4-layer group
                // rather than held across all 40 layers (bit-exact).
                let group_start = index.saturating_sub(3);
                let mut flush = Vec::with_capacity(16);
                flush.push(hidden.clone());
                if let Some((ref br, ref gt)) = pending {
                    flush.push(br.clone());
                    flush.push(gt.clone());
                }
                for st in &next_state[group_start..] {
                    match st {
                        LayerState::GatedDelta { conv, recurrent } => {
                            flush.push(conv.clone());
                            flush.push(recurrent.clone());
                        }
                        LayerState::Attention {
                            keys,
                            values,
                            index_keys,
                            pooled,
                            ..
                        } => {
                            flush.push(keys.clone());
                            flush.push(values.clone());
                            flush.push(index_keys.clone());
                            if let Some(p) = pooled {
                                flush.push(p.clone());
                            }
                        }
                    }
                }
                if let Some(ref ple) = next_ple {
                    flush.push(ple.conv.clone());
                }
                self.stream.eval(&flush)?;
                if self.position + tokens > 16384 {
                    apxinf_mlx::clear_cache()?;
                }
            }
        }

        if tokens == 1 && !async_flush.is_empty() {
            self.stream.async_eval(&async_flush)?;
            async_flush.clear();
        }

        self.state = next_state;
        self.ple_state = next_ple;
        if capture_taps {
            if step_taps.len() != self.tap_layers.len() {
                return Err(Error::Other(format!(
                    "captured {} tap layers, expected {}",
                    step_taps.len(),
                    self.tap_layers.len()
                )));
            }
            let refs: Vec<&Array> = step_taps.iter().collect();
            let cat = Array::concat(&refs, 2)?;
            if tokens > 1 {
                self.stream.eval(std::slice::from_ref(&cat))?;
            }
            self.captured_taps.push(cat);
            self.trim_captured_taps_tail()?;
        }
        let _ = hc_hidden;
        if !need_last {
            return Ok(None);
        }

        let (mixed, _) = if let Some((branch, gate)) = pending.take() {
            let (_written, m, _) = self.mixer_hc.write_and_read(&hidden, &branch, &gate)?;
            (m, None)
        } else {
            self.mixer_hc.read(&hidden)?
        };

        // The final row alone is needed to choose the next token.
        let last = mixed.slice_axis(1, tokens - 1, tokens)?;
        Ok(Some(last))
    }

    /// Per-layer embedding: host-side hashed n-gram lookup (zero mid-graph GPU
    /// sync), gated value, dilated convolution. Returns the additive
    /// contribution and the next state.
    fn per_layer_embedding(
        &self,
        ple: &PerLayerEmbedding,
        hidden: &Array,
        token_ids: &[u32],
        state: Option<PleState>,
    ) -> Result<(Array, PleState)> {
        let t = &self.config.text;
        let tokens = token_ids.len();
        let groups = t.hc_count;
        let width = t.hidden_size;
        let heads = self.config.ngram_heads();
        let context = t.ngram_size - 1;
        let state_len = self.config.ple_state_len();
        let eos = t.eos_token_id as i64;

        let mut history_ids = Vec::with_capacity(context + tokens);
        match &state {
            Some(s) => history_ids.extend_from_slice(&s.history),
            None => history_ids.resize(context, eos),
        }
        history_ids.extend(token_ids.iter().map(|&id| id as i64));
        let total = history_ids.len();
        let next_history = history_ids[total - context..].to_vec();

        // Compute n-gram hash indices on the host and read the addressed rows
        // straight from the host-resident shard table without syncing the GPU.
        let host_indices = ngram_indices_host(
            &history_ids,
            tokens,
            ple,
            t.ngram_size,
            t.heads_per_ngram,
            eos,
        );
        let head_dim = ple.head_dim;
        let mut gathered = Vec::with_capacity(tokens * heads * head_dim);
        for token in 0..tokens {
            for head in 0..heads {
                let row = host_indices[token * heads + head];
                if row < 0 {
                    return Err(Error::Other(format!(
                        "per-layer embedding row {row} is negative"
                    )));
                }
                let row = row as usize;
                let shard = row / ple.shard_rows;
                let local = row % ple.shard_rows;
                let table = ple.shards.get(shard).ok_or_else(|| {
                    Error::Other(format!(
                        "per-layer embedding row {row} falls outside the {}-shard table",
                        ple.shards.len()
                    ))
                })?;
                let start = local * head_dim;
                gathered.extend_from_slice(&table[start..start + head_dim]);
            }
        }
        let stacked = Array::from_bytes(
            &self.stream,
            &[1, tokens, heads, head_dim],
            MlxDType::U8,
            &gathered,
        )?;
        if tokens == 1 {
            if let Some(ple_compiled) = &self.ple_decode {
                let channels = groups * width;
                let conv_state = match &state {
                    Some(s) => s.conv.clone(),
                    None => Array::zeros(&self.stream, &[1, state_len, channels], MlxDType::BF16)?,
                };
                let mut out = ple_compiled.call(&[stacked, hidden.clone(), conv_state])?;
                let next_conv = out.pop().unwrap();
                let total = out.pop().unwrap();
                return Ok((
                    total,
                    PleState {
                        conv: next_conv,
                        history: next_history,
                    },
                ));
            }
        }
        let decoded = stacked.from_fp8(MlxDType::BF16)?;
        let embeddings = reshape_at(
            "ple embeddings",
            &decoded.mul(&Array::scalar(&self.stream, ple.scale, MlxDType::BF16)?)?,
            &[1, tokens, heads * head_dim],
        )?;

        let keys = reshape_at(
            "ple keys",
            &hyper_norm(
                &ple.key.call(&embeddings)?,
                &ple.norm_key,
                groups,
                width,
                t.rms_norm_eps,
            )?,
            &[1, tokens, groups, width],
        )?;
        let values = ple.value.call(&embeddings)?;
        let queries = reshape_at(
            "ple queries",
            &hyper_norm(hidden, &ple.norm_query, groups, width, t.rms_norm_eps)?,
            &[1, tokens, groups, width],
        )?;
        let gate = keys.mul(&queries)?.sum(&[-1], true)?;
        let gate = gate.div(&scalar(&gate, (width as f64).sqrt())?)?;
        // Signed square-root soft clip, then sigmoid.
        let clipped = gate
            .sign()?
            .mul(&gate.abs()?.maximum(&scalar(&gate, 1e-6)?)?.sqrt()?)?;
        let gated = clipped
            .sigmoid()?
            .mul(&reshape_at("ple values", &values, &[1, tokens, 1, width])?)?;
        let gated = reshape_at("ple gated", &gated, &[1, tokens, groups * width])?;
        let normed = hyper_norm(&gated, &ple.norm_conv, groups, width, t.rms_norm_eps)?;

        // Dilated causal convolution with `taps` taps at stride `dilation`.
        let taps = t.ple_conv_kernel_size;
        let dilation = t.ngram_size;
        let channels = groups * width;
        let normed_bf16 = normed.cast(MlxDType::BF16)?;
        let conv_state = match &state {
            Some(s) => s.conv.clone(),
            None => Array::zeros(&self.stream, &[1, state_len, channels], MlxDType::BF16)?,
        };
        // `conv_state` holds the last `state_len = (taps - 1) * dilation` rows.
        let history = Array::concat(&[&conv_state, &normed_bf16], 1)?;
        let conv_out = if tokens == 1 {
            let mut taps_rows = Vec::with_capacity(taps);
            for tap in 0..taps {
                let at = state_len - tap * dilation;
                taps_rows.push(history.slice_axis(1, at, at + 1)?);
            }
            let window = Array::concat(&taps_rows.iter().rev().collect::<Vec<_>>(), 1)?;
            let conv_full = self.depthwise.call(&window, &ple.conv.weight)?;
            silu(&conv_full.slice_axis(1, taps - 1, taps)?)?
        } else {
            let mut windows = Vec::with_capacity(tokens);
            for row in 0..tokens {
                let end = row + state_len + 1;
                let mut taps_rows = Vec::with_capacity(taps);
                for tap in 0..taps {
                    let at = end - 1 - tap * dilation;
                    taps_rows.push(history.slice_axis(1, at, at + 1)?);
                }
                let window = Array::concat(&taps_rows.iter().rev().collect::<Vec<_>>(), 1)?;
                windows.push(window);
            }
            let stacked = Array::concat(&windows.iter().collect::<Vec<_>>(), 1)?;
            let conv_full = self.depthwise.call(&stacked.cast(MlxDType::BF16)?, &ple.conv.weight)?;
            let mut rows = Vec::with_capacity(tokens);
            for window in 0..tokens {
                let at = window * taps + (taps - 1);
                rows.push(conv_full.slice_axis(1, at, at + 1)?);
            }
            silu(&Array::concat(&rows.iter().collect::<Vec<_>>(), 1)?)?
        };
        let next_conv = history.slice_axis(1, history.shape()[1] - state_len, history.shape()[1])?;
        let total = gated.add(&conv_out)?;
        Ok((
            total,
            PleState {
                conv: next_conv,
                history: next_history,
            },
        ))
    }

    /// Same as `per_layer_embedding` for multi-row speculative verify, also
    /// returning `(conv_history, history_ids)` for O(1) rollback.
    fn per_layer_embedding_with_history(
        &self,
        ple: &PerLayerEmbedding,
        hidden: &Array,
        token_ids: &[u32],
        state: Option<PleState>,
    ) -> Result<(Array, PleState, Array, Vec<i64>)> {
        let t = &self.config.text;
        let tokens = token_ids.len();
        let groups = t.hc_count;
        let width = t.hidden_size;
        let heads = self.config.ngram_heads();
        let context = t.ngram_size - 1;
        let state_len = self.config.ple_state_len();
        let eos = t.eos_token_id as i64;

        let mut history_ids = Vec::with_capacity(context + tokens);
        match &state {
            Some(s) => history_ids.extend_from_slice(&s.history),
            None => history_ids.resize(context, eos),
        }
        history_ids.extend(token_ids.iter().map(|&id| id as i64));
        let total_ids = history_ids.len();
        let next_history = history_ids[total_ids - context..].to_vec();

        let host_indices = ngram_indices_host(
            &history_ids,
            tokens,
            ple,
            t.ngram_size,
            t.heads_per_ngram,
            eos,
        );
        let head_dim = ple.head_dim;
        let mut gathered = Vec::with_capacity(tokens * heads * head_dim);
        for token in 0..tokens {
            for head in 0..heads {
                let row = host_indices[token * heads + head];
                if row < 0 {
                    return Err(Error::Other(format!(
                        "per-layer embedding row {row} is negative"
                    )));
                }
                let row = row as usize;
                let shard = row / ple.shard_rows;
                let local = row % ple.shard_rows;
                let table = ple.shards.get(shard).ok_or_else(|| {
                    Error::Other(format!(
                        "per-layer embedding row {row} falls outside the {}-shard table",
                        ple.shards.len()
                    ))
                })?;
                let start = local * head_dim;
                gathered.extend_from_slice(&table[start..start + head_dim]);
            }
        }
        let stacked = Array::from_bytes(
            &self.stream,
            &[1, tokens, heads, head_dim],
            MlxDType::U8,
            &gathered,
        )?;
        let decoded = stacked.from_fp8(MlxDType::BF16)?;
        let embeddings = reshape_at(
            "ple embeddings",
            &decoded.mul(&Array::scalar(&self.stream, ple.scale, MlxDType::BF16)?)?,
            &[1, tokens, heads * head_dim],
        )?;

        let keys = reshape_at(
            "ple keys",
            &hyper_norm(
                &ple.key.call(&embeddings)?,
                &ple.norm_key,
                groups,
                width,
                t.rms_norm_eps,
            )?,
            &[1, tokens, groups, width],
        )?;
        let values = ple.value.call(&embeddings)?;
        let queries = reshape_at(
            "ple queries",
            &hyper_norm(hidden, &ple.norm_query, groups, width, t.rms_norm_eps)?,
            &[1, tokens, groups, width],
        )?;
        let gate = keys.mul(&queries)?.sum(&[-1], true)?;
        let gate = gate.div(&scalar(&gate, (width as f64).sqrt())?)?;
        let clipped = gate
            .sign()?
            .mul(&gate.abs()?.maximum(&scalar(&gate, 1e-6)?)?.sqrt()?)?;
        let gated = clipped
            .sigmoid()?
            .mul(&reshape_at("ple values", &values, &[1, tokens, 1, width])?)?;
        let gated = reshape_at("ple gated", &gated, &[1, tokens, groups * width])?;
        let normed = hyper_norm(&gated, &ple.norm_conv, groups, width, t.rms_norm_eps)?;

        let taps = t.ple_conv_kernel_size;
        let dilation = t.ngram_size;
        let channels = groups * width;
        let normed_bf16 = normed.cast(MlxDType::BF16)?;
        let conv_state = match &state {
            Some(s) => s.conv.clone(),
            None => Array::zeros(&self.stream, &[1, state_len, channels], MlxDType::BF16)?,
        };
        let history = Array::concat(&[&conv_state, &normed_bf16], 1)?;
        let mut windows = Vec::with_capacity(tokens);
        for row in 0..tokens {
            let end = row + state_len + 1;
            let mut taps_rows = Vec::with_capacity(taps);
            for tap in 0..taps {
                let at = end - 1 - tap * dilation;
                taps_rows.push(history.slice_axis(1, at, at + 1)?);
            }
            let window = Array::concat(&taps_rows.iter().rev().collect::<Vec<_>>(), 1)?;
            windows.push(window);
        }
        let stacked_w = Array::concat(&windows.iter().collect::<Vec<_>>(), 1)?;
        let conv_full = self.depthwise.call(&stacked_w.cast(MlxDType::BF16)?, &ple.conv.weight)?;
        let mut rows = Vec::with_capacity(tokens);
        for window in 0..tokens {
            let at = window * taps + (taps - 1);
            rows.push(conv_full.slice_axis(1, at, at + 1)?);
        }
        let conv_out = silu(&Array::concat(&rows.iter().collect::<Vec<_>>(), 1)?)?;
        let next_conv = history.slice_axis(1, history.shape()[1] - state_len, history.shape()[1])?;
        let total = gated.add(&conv_out)?;
        Ok((
            total,
            PleState {
                conv: next_conv,
                history: next_history,
            },
            history,
            history_ids,
        ))
    }

    /// Expose the per-layer embedding at `layer` for a direct numerical
    /// comparison against the reference.
    pub fn per_layer_embedding_probe_at(
        &self,
        layer: usize,
        hidden: &Array,
        ids: &Array,
        _tokens: usize,
    ) -> Result<Array> {
        let ple = self.weights.layers[layer]
            .ple
            .as_ref()
            .ok_or_else(|| Error::Other(format!("layer {layer} has no per-layer embedding")))?;
        let bytes = ids.cast(MlxDType::I32)?.to_bytes()?;
        let token_ids: Vec<u32> = bytes
            .chunks_exact(4)
            .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]) as u32)
            .collect();
        let (out, _) = self.per_layer_embedding(ple, hidden, &token_ids, None)?;
        Ok(out)
    }

    /// One sparse-attention step. Returns the branch and the next state.
    fn sparse_attention(
        &self,
        weights: &SparseAttention,
        x: &Array,
        tokens: usize,
        state: LayerState,
        flush_gathered: bool,
        verifying: bool,
    ) -> Result<(Array, LayerState)> {
        let t = &self.config.text;
        let heads = t.num_attention_heads;
        let kv_heads = t.num_key_value_heads;
        let head_dim = t.head_dim;
        let index_heads = t.indexer_n_heads;
        let index_kv_heads = t.indexer_kv_heads;
        let index_dim = t.indexer_head_dim;
        let compress_ratio = t.indexer_compress_ratio;
        let block_topk = self.config.block_topk();
        let eps = t.rms_norm_eps;
        let scale = (head_dim as f64).powf(-0.5);

        let LayerState::Attention {
            keys,
            values,
            index_keys,
            index_capacity,
            mut pooled,
            mut pooled_blocks,
            offset: past_len,
            capacity,
        } = state
        else {
            return Err(Error::Other("attention layer has no attention state".into()));
        };

        // The query projection carries a fused output gate. For single-token
        // BF16 decode, fuse `[q, k, v, index_qk]` into one GEMV and run fused
        // Q/K RMSNorm + HalfSplitRope + transpose (`prep_qk`).
        let q_rows = heads * head_dim * 2;
        let k_rows = kv_heads * head_dim;
        let v_rows = kv_heads * head_dim;
        let idx_rows = (index_heads + index_kv_heads) * index_dim;
        let qkv_idx_ready = match &weights.input {
            QsaInputProj::Bf16 { qkv_idx, .. } => {
                qkv_idx.weight.shape()[0] == q_rows + k_rows + v_rows + idx_rows
            }
            QsaInputProj::QuantCat {
                q_rows: qr,
                k_rows: kr,
                v_rows: vr,
                idx_rows: ir,
                ..
            } => *qr == q_rows && *kr == k_rows && *vr == v_rows && *ir == idx_rows,
        };
        let fused_decode = (1..=8).contains(&tokens)
            && x.dtype() == MlxDType::BF16
            && head_dim == 256
            && index_kv_heads == 1
            && qkv_idx_ready;

        let (q_projected, k_projected, v_projected, index_qk_raw_opt) = match &weights.input {
            QsaInputProj::Bf16 {
                q,
                k,
                v,
                qkv_idx,
                ..
            } => {
                if fused_decode {
                    let qkv_idx_out = if verifying {
                        verify_projection(x, |input| qkv_idx.call(input))?
                    } else {
                        qkv_idx.call(x)?
                    };
                    let o1 = q_rows;
                    let o2 = o1 + k_rows;
                    let o3 = o2 + v_rows;
                    let o4 = o3 + idx_rows;
                    (
                        qkv_idx_out.slice_axis(2, 0, o1)?,
                        qkv_idx_out.slice_axis(2, o1, o2)?,
                        qkv_idx_out.slice_axis(2, o2, o3)?,
                        Some(qkv_idx_out.slice_axis(2, o3, o4)?),
                    )
                } else {
                    (q.call(x)?, k.call(x)?, v.call(x)?, None)
                }
            }
            QsaInputProj::QuantCat { qkv_idx, .. } => {
                let qkv_idx_out = if verifying {
                    verify_projection(x, |input| qkv_idx.call(input))?
                } else {
                    qkv_idx.call(x)?
                };
                let o1 = q_rows;
                let o2 = o1 + k_rows;
                let o3 = o2 + v_rows;
                let o4 = o3 + idx_rows;
                (
                    qkv_idx_out.slice_axis(2, 0, o1)?,
                    qkv_idx_out.slice_axis(2, o1, o2)?,
                    qkv_idx_out.slice_axis(2, o2, o3)?,
                    Some(qkv_idx_out.slice_axis(2, o3, o4)?),
                )
            }
        };

        let (q, k, v, pos_id_opt) = if fused_decode {
            let pos_vec: Vec<i32> = (0..tokens).map(|i| (past_len + i) as i32).collect();
            let pos_id = Array::from_i32(&self.stream, &[tokens], &pos_vec)?;
            let (q, k) = self.fused_qsa.prep_qk(
                &q_projected,
                &k_projected,
                &weights.q_norm,
                &weights.k_norm,
                &pos_id,
                &self.inv_freq,
                heads,
                kv_heads,
                head_dim,
                self.config.rotary_dim(),
            )?;
            let v = if tokens == 1 {
                reshape_at("attn v", &v_projected, &[1, kv_heads, 1, head_dim])?
            } else {
                reshape_at("attn v", &v_projected, &[1, tokens, kv_heads, head_dim])?
                    .transpose(&[0, 2, 1, 3])?
            };
            (q, k, v, Some(pos_id))
        } else {
            let projected = reshape_at("attn q", &q_projected, &[1, tokens, heads, 2 * head_dim])?;
            let queries = projected.slice_axis(3, 0, head_dim)?;
            let keys_new = reshape_at("attn k", &k_projected, &[1, tokens, kv_heads, head_dim])?;
            let values_new = reshape_at("attn v", &v_projected, &[1, tokens, kv_heads, head_dim])?;

            // The scale is FP32, so the fused norm promotes the result to FP32.
            // Round back to the activation dtype before rotary embedding.
            let q = queries
                .fast_rms_norm(&weights.q_norm, eps)?
                .cast(queries.dtype())?
                .transpose(&[0, 2, 1, 3])?;
            let k = keys_new
                .fast_rms_norm(&weights.k_norm, eps)?
                .cast(keys_new.dtype())?
                .transpose(&[0, 2, 1, 3])?;
            let v = values_new.transpose(&[0, 2, 1, 3])?;

            let q = self.apply_rope(&q, past_len, tokens)?;
            let k = self.apply_rope(&k, past_len, tokens)?;
            (q, k, v, None)
        };

        let (keys, values, capacity) =
            append_kv(&self.stream, keys, values, &k, &v, past_len, capacity)?;
        let key_len = past_len + tokens;
        let live_keys = keys.slice_axis(2, 0, key_len)?;
        let live_values = values.slice_axis(2, 0, key_len)?;

        // Update raw indexer keys and check whether the block budget is exceeded.
        let (index_qk_raw, index_k_new) = if let Some(raw) = index_qk_raw_opt {
            let k_new = if tokens == 1 {
                raw.slice_axis(
                    2,
                    index_heads * index_dim,
                    (index_heads + index_kv_heads) * index_dim,
                )?
            } else {
                let index_qk = reshape_at(
                    "indexer qk",
                    &raw,
                    &[1, tokens, index_heads + index_kv_heads, index_dim],
                )?;
                index_qk
                    .slice_axis(2, index_heads, index_heads + index_kv_heads)?
                    .squeeze(&[2])?
            };
            (raw, k_new)
        } else {
            let QsaInputProj::Bf16 { index_qk: idx_lin, .. } = &weights.input else {
                return Err(Error::Other("quantized QSA must provide index_qk_raw".into()));
            };
            let raw = idx_lin.call(x)?;
            let index_qk = reshape_at(
                "indexer qk",
                &raw,
                &[1, tokens, index_heads + index_kv_heads, index_dim],
            )?;
            let k_new = index_qk
                .slice_axis(2, index_heads, index_heads + index_kv_heads)?
                .squeeze(&[2])?;
            (raw, k_new)
        };
        let (index_keys, index_capacity) =
            append_index_raw(&self.stream, index_keys, &index_k_new, past_len, index_capacity)?;

        let max_complete_blocks = key_len / compress_ratio;
        let mut fused_gated: Option<Array> = None;
        let output_opt = if max_complete_blocks <= block_topk {
            if fused_decode {
                fused_gated = self.fused_qsa.dense_decode_sdpa_gate(
                    &q,
                    &live_keys,
                    &live_values,
                    &q_projected,
                )?;
            }
            if fused_gated.is_some() {
                None
            } else {
                // All blocks fit within the sparse budget: dense causal attention.
                // Multi-row prefill requires the causal mask; single-row decode
                // attends over the full live prefix with no mask.
                Some(q.sdpa(&live_keys, &live_values, scale as f32, tokens > 1, None)?)
            }
        } else {
            // Pool, normalize, and rotate newly completed blocks at their
            // block-start token positions.
            if max_complete_blocks > pooled_blocks {
                let start_block = pooled_blocks;
                let block_count = max_complete_blocks - start_block;
                let raw_start = start_block * compress_ratio;
                let raw_stop = max_complete_blocks * compress_ratio;
                let raw_slice = index_keys.slice_axis(1, raw_start, raw_stop)?.reshape(&[
                    1,
                    block_count,
                    compress_ratio,
                    index_dim,
                ])?;
                let mean = raw_slice
                    .cast(MlxDType::F32)?
                    .mean(&[-2], false)?
                    .cast(index_keys.dtype())?;
                let normed = mean
                    .fast_rms_norm(&weights.index_k_norm, eps)?
                    .cast(index_keys.dtype())?;
                let block_starts = Array::arange(
                    &self.stream,
                    raw_start as f32,
                    raw_stop as f32,
                    compress_ratio as f32,
                    MlxDType::I32,
                )?
                .reshape(&[1, block_count])?;
                let rotated = self
                    .apply_rope_positions(&normed.expand_dims(&[1])?, &block_starts)?
                    .squeeze(&[1])?;
                pooled = Some(match pooled {
                    Some(prev) => Array::concat(&[&prev, &rotated], 1)?,
                    None => rotated,
                });
                pooled_blocks = max_complete_blocks;
            }

            let pooled_ref = pooled
                .as_ref()
                .ok_or_else(|| Error::Other("missing pooled indexer keys".into()))?;

            if fused_decode && past_len == key_len - 1 {
                if let Some(pos_id) = &pos_id_opt {
                    if let Some(mask) = self.fused_qsa.decode_index_score_and_mask(
                        &index_qk_raw,
                        pooled_ref,
                        &weights.index_q_norm,
                        pos_id,
                        &self.inv_freq,
                        key_len,
                        compress_ratio,
                        block_topk,
                    )? {
                        fused_gated = self.fused_qsa.masked_decode_sdpa_gate(
                            &q,
                            &live_keys,
                            &live_values,
                            &mask,
                            &q_projected,
                        )?;
                    }
                }
            }

            if fused_gated.is_some() {
                None
            } else {
                // Normalize and rotate indexer queries.
                let index_qk = reshape_at(
                    "indexer qk",
                    &index_qk_raw,
                    &[1, tokens, index_heads + index_kv_heads, index_dim],
                )?;
                let index_q_raw = index_qk.slice_axis(2, 0, index_heads)?;
                let index_q = index_q_raw
                    .fast_rms_norm(&weights.index_q_norm, eps)?
                    .cast(index_q_raw.dtype())?
                    .transpose(&[0, 2, 1, 3])?;
                let index_q = self.apply_rope(&index_q, past_len, tokens)?;

                let pooled_t = pooled_ref
                    .expand_dims(&[1])?
                    .cast(MlxDType::F32)?
                    .transpose(&[0, 1, 3, 2])?;

                let zero_f32 = Array::scalar(&self.stream, 0.0, MlxDType::F32)?;
                let neg_inf_f32 = Array::scalar(&self.stream, f32::NEG_INFINITY, MlxDType::F32)?;
                let sqrt_d_f32 =
                    Array::scalar(&self.stream, (index_dim as f64).sqrt() as f32, MlxDType::F32)?;
                let true_bool = Array::scalar(&self.stream, 1.0, MlxDType::Bool)?;
                let complete_key_len = max_complete_blocks * compress_ratio;

                Some(if tokens == 1 && past_len == key_len - 1 {
                    // Single aligned decode row: every complete block is causal and
                    // the incomplete tail stays visible.
                    let scores = index_q
                        .cast(MlxDType::F32)?
                        .matmul(&pooled_t)?
                        .maximum(&zero_f32)?
                        .sum(&[1], false)?
                        .div(&sqrt_d_f32)?;
                    let block_hits = scores.top_k_bool_mask(block_topk, -1)?;
                    let mut mask = block_hits.repeat(compress_ratio, -1)?;
                    if complete_key_len < key_len {
                        let tail = Array::full(
                            &self.stream,
                            &[1, 1, key_len - complete_key_len],
                            &true_bool,
                            MlxDType::Bool,
                        )?;
                        mask = Array::concat(&[&mask, &tail], 2)?;
                    }
                    let qsa_mask = mask.expand_dims(&[1])?;
                    q.sdpa(&live_keys, &live_values, scale as f32, false, Some(&qsa_mask))?
                } else {
                // Rows that see at most the block budget select every visible
                // block, so they are plain causal attention over the cached
                // prefix. Those rows must take the unmasked causal kernel: a
                // materialized boolean mask over the same keys is a different
                // kernel plan with a different reduction order, and the two do
                // not agree bit for bit.
                let budget_rows = block_topk * compress_ratio + compress_ratio - 1;
                let mut dense_rows = tokens.min(budget_rows.saturating_sub(past_len));
                if tokens - dense_rows == 1 {
                    // The gathered arm needs at least two query rows.
                    dense_rows -= 1;
                }

                let mut pieces = Vec::new();
                if dense_rows > 0 {
                    let prefix_keys = keys.slice_axis(2, 0, past_len + dense_rows)?;
                    let prefix_values = values.slice_axis(2, 0, past_len + dense_rows)?;
                    let prefix_q = q.slice_axis(2, 0, dense_rows)?;
                    pieces.push(prefix_q.sdpa(
                        &prefix_keys,
                        &prefix_values,
                        scale as f32,
                        true,
                        None,
                    )?);
                }
                if dense_rows >= tokens {
                    Array::concat(&pieces.iter().collect::<Vec<_>>(), 2)?
                } else {
                    // Prefill with sparse block selection for the remaining rows,
                    // chunked along query rows to keep the score sheet and
                    // boolean mask bounded in memory.
                    let ratio_i32 = Array::from_i32(&self.stream, &[], &[compress_ratio as i32])?;
                    let topk_i32 = Array::from_i32(&self.stream, &[], &[block_topk as i32])?;
                    let block_arange = Array::arange(
                        &self.stream,
                        0.0,
                        max_complete_blocks as f32,
                        1.0,
                        MlxDType::I32,
                    )?
                    .reshape(&[1, 1, max_complete_blocks])?;

                    let qsa_opt = QsaPrefillOpt::from_env();
                    let mut chunks = Vec::new();
                    let mut q0 = dense_rows;
                    while q0 < tokens {
                        let q1 = (q0 + qsa_query_chunk(key_len)).min(tokens);
                        let chunk_len = q1 - q0;
                        let chunk_past = past_len + q0;
                        let iq = index_q.slice_axis(2, q0, q1)?;

                        let query_ends = Array::arange(
                            &self.stream,
                            (chunk_past + 1) as f32,
                            (chunk_past + chunk_len + 1) as f32,
                            1.0,
                            MlxDType::I32,
                        )?;
                        let complete_counts = query_ends.floor_divide(&ratio_i32)?;
                        let masked_scores = if chunk_len >= 32
                            && index_heads == 4
                            && index_dim == 128
                            && iq.dtype() == MlxDType::BF16
                            && pooled_ref.dtype() == MlxDType::BF16
                        {
                            let tiled = if qsa_opt.tiled_scores && chunk_len >= 4 {
                                self.qsa_scores_tiled.call(
                                    &iq,
                                    pooled_ref,
                                    compress_ratio,
                                    chunk_past,
                                    4,
                                )?
                            } else {
                                None
                            };
                            match tiled {
                                Some(scores) => scores,
                                None => self.qsa_scores.call(
                                    &iq,
                                    pooled_ref,
                                    compress_ratio,
                                    chunk_past,
                                )?,
                            }
                        } else {
                            let scores = iq
                                .cast(MlxDType::F32)?
                                .matmul(&pooled_t)?
                                .maximum(&zero_f32)?
                                .sum(&[1], false)?
                                .div(&sqrt_d_f32)?;
                            let valid_blocks = block_arange
                                .less(&complete_counts.reshape(&[1, chunk_len, 1])?)?;
                            valid_blocks.where_select(&scores, &neg_inf_f32)?
                        };

                        // Token indices of the selected blocks, plus the
                        // zero-to-three visible tail rows after the last
                        // complete block. The fused select emits both tensors
                        // directly; every other call keeps the portable chain.
                        let fused_selection = if qsa_opt.fused_select {
                            self.qsa_select.call(
                                &masked_scores,
                                compress_ratio,
                                chunk_past,
                                block_topk,
                            )?
                        } else {
                            None
                        };
                        let (sel_indices, sel_valid) = match fused_selection {
                            Some(selection) => selection,
                            None => portable_qsa_selection(
                                &self.stream,
                                &masked_scores,
                                &complete_counts,
                                &query_ends,
                                &ratio_i32,
                                &topk_i32,
                                max_complete_blocks,
                                block_topk,
                                chunk_len,
                                compress_ratio,
                            )?,
                        };
                        let zero_i32 = Array::scalar(&self.stream, 0.0, MlxDType::I32)?;
                        let safe_indices = sel_valid.where_select(&sel_indices, &zero_i32)?;

                        // The fused path loads the selected K/V rows straight into
                        // the matmul operand tiles; every shape it does not
                        // accept keeps the portable gather + reduce chain below.
                        if qsa_opt.fused_gather {
                            if let Some(fused_out) = self.qsa_sparse_prefill.call(
                                &q,
                                q0,
                                q1,
                                &live_keys,
                                &live_values,
                                &safe_indices,
                                &sel_valid,
                            )? {
                                chunks.push(fused_out);
                                q0 = q1;
                                continue;
                            }
                        }

                        // Gather the selected K/V rows per query and reduce in
                        // FP32, exactly as the reference's portable arm does.
                        // `take_along_axis` needs matching ranks, so the cache is
                        // viewed as [1, kv_heads, 1, key_len, head_dim] and the
                        // per-query selection as [1, 1, chunk_len, S, 1], gathered
                        // along the token axis and broadcast over heads and lanes.
                        let selected = sel_indices.shape()[2];
                        let gather = safe_indices
                            .reshape(&[1, 1, chunk_len, selected, 1])?
                            .broadcast_to(&[1, kv_heads, chunk_len, selected, head_dim])?;
                        let keys_5d = live_keys.expand_dims(&[2])?;
                        let values_5d = live_values.expand_dims(&[2])?;
                        // [1, kv_heads, chunk_len, S, D] -> [1, chunk_len, kv_heads, S, D]
                        let sel_keys = keys_5d.take_along_axis(&gather, 3)?.transpose(&[0, 2, 1, 3, 4])?;
                        let sel_values = values_5d.take_along_axis(&gather, 3)?.transpose(&[0, 2, 1, 3, 4])?;

                        let q_sub = q.slice_axis(2, q0, q1)?.transpose(&[0, 2, 1, 3])?;
                        let grouped_q = q_sub.reshape(&[1, chunk_len, kv_heads, heads / kv_heads, head_dim])?;
                        let sel_keys_t = sel_keys
                            .cast(MlxDType::F32)?
                            .transpose(&[0, 1, 2, 4, 3])?;
                        let scores_g = grouped_q
                            .cast(MlxDType::F32)?
                            .matmul(&sel_keys_t)?
                            .div(&Array::scalar(
                                &self.stream,
                                (head_dim as f64).sqrt() as f32,
                                MlxDType::F32,
                            )?)?;
                        let min_f32 =
                            Array::scalar(&self.stream, f32::MIN, MlxDType::F32)?;
                        let sel_valid_5d = sel_valid.reshape(&[
                            1,
                            chunk_len,
                            1,
                            1,
                            sel_indices.shape()[2],
                        ])?;
                        let scores_g = sel_valid_5d.where_select(&scores_g, &min_f32)?;
                        let probs = scores_g
                            .softmax(-1)?
                            .cast(q_sub.dtype())?;
                        let out = probs.matmul(&sel_values)?;
                        chunks.push(
                            out.reshape(&[1, chunk_len, heads, head_dim])?
                                .transpose(&[0, 2, 1, 3])?,
                        );
                        // Bound gathered QSA scratch during >16K long-context prefill
                        // (where query chunk width jumps to 128) by evaluating every 2
                        // live chunks (bit-exact; zero extra syncs at <=16K or decode).
                        if flush_gathered && chunks.len() % 2 == 0 {
                            let start = chunks.len() - 2;
                            self.stream.eval(&chunks[start..])?;
                        }
                        q0 = q1;
                    }
                    if chunks.len() == 1 {
                        pieces.push(chunks.pop().unwrap());
                    } else {
                        pieces.push(Array::concat(&chunks.iter().collect::<Vec<_>>(), 2)?);
                    }
                    Array::concat(&pieces.iter().collect::<Vec<_>>(), 2)?
                }
            })
            }
        };

        let gated = if let Some(g) = fused_gated {
            g
        } else {
            let output = output_opt
                .ok_or_else(|| Error::Other("sparse attention produced no output".into()))?
                .transpose(&[0, 2, 1, 3])?
                .reshape(&[1, tokens, heads * head_dim])?;
            let projected = reshape_at("attn q", &q_projected, &[1, tokens, heads, 2 * head_dim])?;
            let gate = projected.slice_axis(3, head_dim, 2 * head_dim)?;
            output.mul(&gate.reshape(&[1, tokens, heads * head_dim])?.sigmoid()?)?
        };
        let branch = if verifying {
            verify_projection(&gated, |input| weights.o.call(input))?
        } else {
            weights.o.call(&gated)?
        };

        Ok((
            branch,
            LayerState::Attention {
                keys,
                values,
                index_keys,
                index_capacity,
                pooled,
                pooled_blocks,
                offset: key_len,
                capacity,
            },
        ))
    }

    /// Partial rotary embedding over the first `rotary_dim` channels of each head.
    fn apply_rope(&self, x: &Array, offset: usize, tokens: usize) -> Result<Array> {
        let positions = Array::arange(
            &self.stream,
            offset as f32,
            (offset + tokens) as f32,
            1.0,
            MlxDType::I32,
        )?
        .reshape(&[1, tokens])?;
        self.apply_rope_positions(x, &positions)
    }

    /// Partial rotary embedding at arbitrary I32 `positions` `[1, len]`.
    ///
    /// The rotation runs in a fused kernel whose angle is `position *
    /// inv_freq[i]` in FP32 with `metal::cos`/`metal::sin`, and whose
    /// multiply-add contracts into one FMA before the single rounding to the
    /// activation dtype. Composing the same expression from array operations
    /// rounds each product first and flips the stored value of roughly one
    /// query element in four hundred thousand on a 1024-token prompt.
    fn apply_rope_positions(&self, x: &Array, positions: &Array) -> Result<Array> {
        self.rope.call(x, positions, &self.inv_freq)
    }
}

/// Append one step to a key/value buffer, growing it geometrically.
///
/// The buffer is kept at its allocated capacity and the logical prefix is
/// sliced out of it, so a step never reallocates once capacity is sufficient.
fn append_kv(
    stream: &Stream,
    keys: Array,
    values: Array,
    k: &Array,
    v: &Array,
    offset: usize,
    capacity: usize,
) -> Result<(Array, Array, usize)> {
    let tokens = k.shape()[2];
    let needed = offset + tokens;
    let heads = k.shape()[1];
    let width = k.shape()[3];

    let mut keys = keys;
    let mut values = values;
    let mut capacity = capacity;
    if needed > capacity {
        // Grow geometrically at short contexts (<= 4096) to avoid frequent
        // decode reallocations, then step linearly so 64K decode does not
        // double capacity to 128K (+1.41 GiB wasted KV/index allocation).
        let grow = if capacity < 4096 {
            capacity * 2
        } else if capacity < 16384 {
            capacity + 4096
        } else {
            capacity + 1024
        };
        capacity = needed.max(grow).div_ceil(256) * 256;
        let grown_keys = Array::zeros(stream, &[1, heads, capacity, width], k.dtype())?;
        let grown_values = Array::zeros(stream, &[1, heads, capacity, width], v.dtype())?;
        if offset > 0 {
            let live_keys = keys.slice_axis(2, 0, offset)?;
            let live_values = values.slice_axis(2, 0, offset)?;
            let zero = Array::from_i32(stream, &[4], &[0, 0, 0, 0])?;
            keys = grown_keys.slice_update(&live_keys, &zero, &[0, 1, 2, 3])?;
            values = grown_values.slice_update(&live_values, &zero, &[0, 1, 2, 3])?;
        } else {
            keys = grown_keys;
            values = grown_values;
        }
    }

    let start = Array::from_i32(stream, &[4], &[0, 0, offset as i32, 0])?;
    let keys = keys.slice_update(k, &start, &[0, 1, 2, 3])?;
    let values = values.slice_update(v, &start, &[0, 1, 2, 3])?;
    Ok((keys, values, capacity))
}

/// Append raw indexer keys into a capacity-grown `[1, capacity, dim]` buffer.
fn append_index_raw(
    stream: &Stream,
    index_keys: Array,
    new: &Array,
    offset: usize,
    capacity: usize,
) -> Result<(Array, usize)> {
    let tokens = new.shape()[1];
    let needed = offset + tokens;
    let dim = new.shape()[2];

    let mut keys = index_keys;
    let mut capacity = capacity;
    if needed > capacity {
        let grow = if capacity < 4096 {
            capacity * 2
        } else if capacity < 16384 {
            capacity + 4096
        } else {
            capacity + 1024
        };
        capacity = needed.max(grow).div_ceil(256) * 256;
        let grown = Array::zeros(stream, &[1, capacity, dim], new.dtype())?;
        if offset > 0 {
            let live = keys.slice_axis(1, 0, offset)?;
            let zero = Array::from_i32(stream, &[3], &[0, 0, 0])?;
            keys = grown.slice_update(&live, &zero, &[0, 1, 2])?;
        } else {
            keys = grown;
        }
    }

    let start = Array::from_i32(stream, &[3], &[0, offset as i32, 0])?;
    let keys = keys.slice_update(new, &start, &[0, 1, 2])?;
    Ok((keys, capacity))
}
