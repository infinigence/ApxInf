//! Whisper decode as a captured CUDA graph: the single-token decoder
//! step is captured once and replayed for every generated token.
//!
//! The eager decode step is ~72 launches; a segment measurement put the
//! decode segment's inter-launch gap at 18.48 ms of a 189.3 ms decode. A
//! captured step collapses each token to one `cudaGraphLaunch` while keeping
//! the exact kernel sequence, buffer set and order, so the token stream stays
//! bit-identical to the eager path.
//!
//! Graph-safety requirements and where each is met:
//!
//! * **Fixed addresses for every intermediate** — [`DecoderSpace`] already
//!   owns every decode buffer; the position row, its device index and the
//!   host staging words are added there.
//! * **Position as a device value** — [`DecoderSpace::set_position`] writes
//!   the position into a host-mapped staging word and copies it
//!   (stream-ordered) into the persistent `[1]` I32 `pos_ids`; the embedding
//!   gather and the KV row appends read it on the device.
//! * **KV row write** — `ops::cache_append_row_dual` scatters the K and V
//!   rows at the device-side row index, replacing the host-offset views.
//! * **Attention length/position** — `KvCacheAttentionArgs::graph_meta`
//!   publishes the runtime `[valid_key_tokens, query_start]` words through
//!   staging slot 0, so the one captured async copy always reads the current
//!   step's words.
//! * **Greedy token** — `whisper_argmax` writes the persistent `index`, and
//!   the next replay's gather reads it, so the token chain stays on device.
//!   The host reads it back after each replay (the single per-step sync).
//!
//! Step 0 (the first predicted token) stays eager: it applies the
//! begin-suppress bias, whose buffer address differs from the every-step bias
//! the captured step must carry, and one captured step carries one fixed
//! address. Capture therefore starts at step 1 and is prompt-length-agnostic:
//! the row written and the attention length both come from device-side
//! values, and the staging slot the captured position copy reads is fixed at
//! capture time (recorded as `position_slot`). An explicit prepared plan
//! captures at decoder position 4 (`capture_for_plan`) with a placeholder
//! first token; each request's eager language/task prelude seeds the real
//! first token and position before replaying that captured graph.
//!
//! # WHILE variant
//!
//! The whole loop runs as one replay of a CUDA 13 conditional graph (the
//! default; `APXINF_WHISPER_DECODE_WHILE=0` re-replays a per-step graph from
//! the host instead): the body is the same step, followed by a device
//! advance kernel ([`apxinf_cuda_new::WhisperDecodeAdvance`]) that appends
//! the token, moves `pos_ids` and every layer's attention words, and sets the
//! condition handle. Nothing host-side runs between steps, so the host staging
//! publication above is switched off for the capture (a [`DeviceMetaGuard`]
//! spans both traversals) and the body must contain no memcpy node at all —
//! [`DecodeGraph::capture_while`] audits that.

use apxinf_core::{Error, Result};
use apxinf_cuda_new::{
    whisper_argmax, whisper_while_graph_create, CudaContext as Context, ExecutionSession,
    PreparedPhase, WhisperDecodeAdvance, WhileHandle,
};

use super::decoder::{id_to_host, ids_to_device_into, Decoder, DecoderLayerCache, DecoderSpace};
use super::generation::{GenerationScratch, EOS, MAX_TOKENS};

/// Graph diagnostics, off unless `APXINF_WHISPER_SESSION_STATS=1`.
///
/// These used to print on every capture and every replay round; a production
/// transcription therefore wrote to stderr unconditionally.
fn diagnostics(args: std::fmt::Arguments<'_>) {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let enabled = *ENABLED.get_or_init(|| {
        matches!(
            std::env::var("APXINF_WHISPER_SESSION_STATS"),
            Ok(value) if value == "1"
        )
    });
    if enabled {
        eprintln!("[apxinf-whisper-graph] {args}");
    }
}
use super::ops;
use super::weights::Weights;
use crate::asr_trait::AsrStopReason;

/// Arena reservation for the captured step's own session. Every decode
/// output is a caller-owned [`DecoderSpace`] buffer, so the arena only
/// carries operator-internal scratch of one step.
const PHASE_WORKSPACE_BYTES: usize = 16 * 1024 * 1024;

/// State carried from the eager prelude into the graph loop.
pub(crate) struct GraphStart {
    prefix_len: usize,
    cap: usize,
    requested_total: usize,
    tokens: Vec<i32>,
    done: bool,
}

/// Eager prelude, run inside the relaxed session: forced-prefix K/V warm-up
/// and the first prediction with the begin-suppress bias. Mirrors the head of
/// `generation::greedy_from_prompt`, so both paths push identical tokens.
#[allow(clippy::too_many_arguments)]
pub(crate) fn prelude(
    ctx: &Context,
    weights: &mut Weights,
    decoder: &Decoder,
    caches: &mut [DecoderLayerCache],
    prompt: &[i32],
    requested_total: usize,
    scratch: &mut GenerationScratch,
    space: &mut DecoderSpace,
) -> Result<GraphStart> {
    let prefix_len = prompt.len();
    if prefix_len == 0 {
        return Err(Error::Other(
            "decode graph needs a non-empty prompt prefix".into(),
        ));
    }
    if prefix_len >= MAX_TOKENS {
        return Err(Error::Other(format!(
            "prompt prefix of {prefix_len} tokens leaves no decoder positions"
        )));
    }
    if requested_total <= prefix_len {
        return Err(Error::Other(
            "whisper max_new_tokens must be at least 1".into(),
        ));
    }
    let cap = requested_total.clamp(prefix_len + 1, MAX_TOKENS);
    let mut tokens: Vec<i32> = prompt.to_vec();
    // The first prefix_len-1 forced tokens warm the self-attention cache;
    // their logits are inputs, not predictions, and are discarded.
    for (position, token) in prompt.iter().enumerate().take(prefix_len - 1) {
        ids_to_device_into(ctx, &[*token], &scratch.ids)?;
        let _ = decoder.forward_into_ws(
            ctx,
            weights,
            caches,
            &scratch.ids,
            position,
            false,
            &mut scratch.logits,
            space,
        )?;
    }
    // The last prefix token predicts the first free token (begin-suppress).
    ids_to_device_into(ctx, &[prompt[prefix_len - 1]], &scratch.ids)?;
    let _ = decoder.forward_into_ws(
        ctx,
        weights,
        caches,
        &scratch.ids,
        prefix_len - 1,
        false,
        &mut scratch.logits,
        space,
    )?;
    ops::add_into(
        ctx,
        &scratch.logits,
        &scratch.begin_bias,
        &mut scratch.masked,
    )?;
    whisper_argmax(ctx, &scratch.masked, &scratch.index)?;
    let id = id_to_host(ctx, &scratch.index)?;
    tokens.push(id);
    let done = id == EOS || tokens.len() >= cap;
    Ok(GraphStart {
        prefix_len,
        cap,
        requested_total,
        tokens,
        done,
    })
}

/// Steps per replay: `APXINF_WHISPER_UNROLL` (default 1). Above 1 the
/// per-step path captures one straight-line graph holding that many steps.
fn unroll_factor() -> usize {
    static VALUE: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *VALUE.get_or_init(|| {
        std::env::var("APXINF_WHISPER_UNROLL")
            .ok()
            .and_then(|value| value.parse::<usize>().ok())
            .filter(|value| *value >= 1)
            .unwrap_or(1)
    })
}

/// Captured decode step.
///
/// [`Self::PerStep`] is the host-looped step and the staging slot its position
/// copy reads; [`Self::While`] is the one-replay conditional graph; [`Self::Block`]
/// is the straight-line form of [`Self::PerStep`] with several steps per graph.
pub(crate) enum DecodeGraph {
    PerStep {
        phase: PreparedPhase,
        position_slot: usize,
    },
    While {
        phase: PreparedPhase,
        ctrl: WhisperDecodeAdvance,
        /// `(nodes, memcpys)` of the captured body, audited at capture; the
        /// memcpy count must stay zero (see [`Self::capture_while`]).
        audit: (i64, i64),
    },
    /// `k` steps per replay, chained on the device by the advance step alone.
    Block {
        phase: PreparedPhase,
        ctrl: WhisperDecodeAdvance,
        k: usize,
        /// `(nodes, memcpys)` of the captured block; the memcpy count must stay
        /// zero (see [`Self::capture_block`]).
        audit: (i64, i64),
    },
}

/// One decode step's kernels: gather the token, four layers, bias + argmax,
/// and — in a WHILE body — the device advance that closes the loop. Every
/// buffer it touches is owned by the caller for the model's lifetime.
#[allow(clippy::too_many_arguments)]
fn step_body(
    ctx: &Context,
    weights: &mut Weights,
    decoder: &Decoder,
    caches: &mut [DecoderLayerCache],
    scratch: &mut GenerationScratch,
    space: &mut DecoderSpace,
    position: usize,
    advance: Option<(&WhisperDecodeAdvance, Option<WhileHandle>)>,
) -> Result<()> {
    let _ = decoder.forward_into_ws(
        ctx,
        weights,
        caches,
        &scratch.index,
        position,
        true,
        &mut scratch.logits,
        space,
    )?;
    if let Some((ctrl, handle)) = advance {
        if ops::fuse_argadv() {
            ctrl.argmax_advance(
                ctx,
                handle,
                &scratch.logits,
                &scratch.bias,
                &scratch.index,
                &space.pos_ids,
                EOS,
            )?;
        } else {
            ops::add_into(ctx, &scratch.logits, &scratch.bias, &mut scratch.masked)?;
            whisper_argmax(ctx, &scratch.masked, &scratch.index)?;
            ctrl.advance(ctx, handle, &space.pos_ids, &scratch.index, EOS)?;
        }
    } else {
        ops::add_into(ctx, &scratch.logits, &scratch.bias, &mut scratch.masked)?;
        whisper_argmax(ctx, &scratch.masked, &scratch.index)?;
    }
    Ok(())
}

impl DecodeGraph {
    /// Capture the step that consumes `first_token` at row `first_position`.
    ///
    /// The prepare traversal runs the step for real (leaving `scratch.index`
    /// holding its argmax) and the capture traversal records the same
    /// launches; [`decode`] rewinds `index` to `first_token` before the first
    /// replay, which then repeats the prepare traversal's step.
    ///
    /// Capture and replay failures are fatal under `APXINF_WHISPER_GRAPH=1` by
    /// design: an operator that cannot be captured must be fixed, not silently
    /// paid for by dropping back to the eager loop.
    #[allow(clippy::too_many_arguments)]
    fn capture(
        ctx: &Context,
        weights: &mut Weights,
        decoder: &Decoder,
        caches: &mut [DecoderLayerCache],
        scratch: &mut GenerationScratch,
        space: &mut DecoderSpace,
        first_token: i32,
        first_position: usize,
    ) -> Result<Self> {
        if first_position + 1 > MAX_TOKENS {
            return Err(Error::Other(format!(
                "decode graph position {first_position} exceeds the {MAX_TOKENS}-row decoder cache"
            )));
        }
        ids_to_device_into(ctx, &[first_token], &scratch.index)?;
        let session = ExecutionSession::with_capacity(PHASE_WORKSPACE_BYTES, ctx.device_id())?;
        let phase = PreparedPhase::prepare_and_capture(ctx, session, || {
            step_body(
                ctx,
                weights,
                decoder,
                caches,
                scratch,
                space,
                first_position,
                None,
            )
        })?;
        Ok(Self::PerStep {
            phase,
            position_slot: first_position,
        })
    }

    /// Capture the whole loop as one CUDA 13 WHILE conditional graph.
    ///
    /// `first_token` is what the first body iteration consumes and
    /// `first_position` the row it writes, matching the host-looped step.
    #[allow(clippy::too_many_arguments)]
    fn capture_while(
        ctx: &Context,
        weights: &mut Weights,
        decoder: &Decoder,
        caches: &mut [DecoderLayerCache],
        scratch: &mut GenerationScratch,
        space: &mut DecoderSpace,
        first_token: i32,
        first_position: usize,
    ) -> Result<Self> {
        if first_position + 1 > MAX_TOKENS {
            return Err(Error::Other(format!(
                "decode graph position {first_position} exceeds the {MAX_TOKENS}-row decoder cache"
            )));
        }
        // The loop-carried device state (`pos_ids`, the attention words) is
        // seeded by [`decode_while`] before every capture or replay; the
        // prepare traversal below reads it as the first body iteration would.
        ids_to_device_into(ctx, &[first_token], &scratch.index)?;
        let metas: Vec<_> = caches
            .iter()
            .map(|cache| cache.decode_meta.clone())
            .collect();
        let ctrl = WhisperDecodeAdvance::new(ctx, &metas)?;
        let while_graph = whisper_while_graph_create(ctx)?;
        let session = ExecutionSession::with_capacity(PHASE_WORKSPACE_BYTES, ctx.device_id())?;
        let phase =
            PreparedPhase::prepare_and_capture_while(ctx, session, while_graph, |handle| {
                step_body(
                    ctx,
                    weights,
                    decoder,
                    caches,
                    scratch,
                    space,
                    first_position,
                    handle.map(|handle| (&ctrl, Some(handle))),
                )
            })?;
        let (nodes, memcpys) = phase
            .body_audit()?
            .ok_or_else(|| Error::Other("WHILE phase produced no body graph".into()))?;
        if memcpys != 0 {
            return Err(Error::Other(format!(
                "WHILE decode body has {memcpys} memcpy node(s) of {nodes}: a captured body must \
                 advance every loop-carried word on the device"
            )));
        }
        Ok(Self::While {
            phase,
            ctrl,
            audit: (nodes, memcpys),
        })
    }

    /// Capture `k` straight-line steps as one graph.
    ///
    /// Every step publishes nothing from the host: the advance step moves
    /// `pos_ids` and the attention words on the device, and writes the token
    /// into the host-mapped control block, so the captured block carries no
    /// host copy and replays without a per-step round trip.
    #[allow(clippy::too_many_arguments)]
    fn capture_block(
        ctx: &Context,
        weights: &mut Weights,
        decoder: &Decoder,
        caches: &mut [DecoderLayerCache],
        scratch: &mut GenerationScratch,
        space: &mut DecoderSpace,
        first_token: i32,
        first_position: usize,
        k: usize,
    ) -> Result<Self> {
        if k < 2 {
            return Err(Error::Other(format!(
                "decode block needs at least two steps, got {k}"
            )));
        }
        if first_position + k > MAX_TOKENS {
            return Err(Error::Other(format!(
                "decode block of {k} at position {first_position} exceeds the {MAX_TOKENS}-row \
                 decoder cache"
            )));
        }
        ids_to_device_into(ctx, &[first_token], &scratch.index)?;
        let metas: Vec<_> = caches
            .iter()
            .map(|cache| cache.decode_meta.clone())
            .collect();
        let ctrl = WhisperDecodeAdvance::new(ctx, &metas)?;
        // The prepare traversal launches the advance step for real; seed it so
        // the eager block walks the rows the replay will.
        ctrl.prepare(first_position, k)?;
        let session = ExecutionSession::with_capacity(PHASE_WORKSPACE_BYTES, ctx.device_id())?;
        let phase = PreparedPhase::prepare_and_capture_device_meta(ctx, session, || {
            for _ in 0..k {
                step_body(
                    ctx,
                    weights,
                    decoder,
                    caches,
                    scratch,
                    space,
                    first_position,
                    Some((&ctrl, None)),
                )?;
            }
            Ok(())
        })?;
        let (nodes, memcpys) = phase.audit()?;
        if memcpys != 0 {
            return Err(Error::Other(format!(
                "decode block has {memcpys} memcpy node(s) of {nodes}: a captured block must \
                 advance every loop-carried word on the device"
            )));
        }
        Ok(Self::Block {
            phase,
            ctrl,
            k,
            audit: (nodes, memcpys),
        })
    }
}

/// Capture a decode graph for the configured loop variant.
#[allow(clippy::too_many_arguments)]
fn capture_graph(
    ctx: &Context,
    weights: &mut Weights,
    decoder: &Decoder,
    caches: &mut [DecoderLayerCache],
    scratch: &mut GenerationScratch,
    space: &mut DecoderSpace,
    first_token: i32,
    first_position: usize,
) -> Result<DecodeGraph> {
    let unroll = unroll_factor();
    if unroll > 1 && ops::decode_while() {
        return Err(Error::Other(
            "APXINF_WHISPER_UNROLL > 1 requires APXINF_WHISPER_DECODE_WHILE=0".into(),
        ));
    }
    if ops::decode_while() {
        seed_device_state(ctx, caches, space, first_position)?;
        DecodeGraph::capture_while(
            ctx,
            weights,
            decoder,
            caches,
            scratch,
            space,
            first_token,
            first_position,
        )
    } else if unroll > 1 {
        seed_device_state(ctx, caches, space, first_position)?;
        DecodeGraph::capture_block(
            ctx,
            weights,
            decoder,
            caches,
            scratch,
            space,
            first_token,
            first_position,
            unroll,
        )
    } else {
        DecodeGraph::capture(
            ctx,
            weights,
            decoder,
            caches,
            scratch,
            space,
            first_token,
            first_position,
        )
    }
}

/// Capture the decode graph once for an explicitly prepared plan.
#[allow(clippy::too_many_arguments)]
pub(crate) fn capture_for_plan(
    ctx: &Context,
    weights: &mut Weights,
    decoder: &Decoder,
    caches: &mut [DecoderLayerCache],
    scratch: &mut GenerationScratch,
    space: &mut DecoderSpace,
    prefix_len: usize,
) -> Result<DecodeGraph> {
    if prefix_len == 0 || prefix_len >= MAX_TOKENS {
        return Err(Error::Other(format!(
            "decode graph prefix of {prefix_len} tokens leaves no decoder positions"
        )));
    }
    let first_position = prefix_len;
    let first_token = 0i32;
    let graph = capture_graph(
        ctx,
        weights,
        decoder,
        caches,
        scratch,
        space,
        first_token,
        first_position,
    )
    .map_err(|error| {
        Error::Other(format!(
            "whisper prepared decode graph capture failed: {error}"
        ))
    })?;
    // `capture_block`'s prepare traversal runs the device advance eagerly, so
    // the loop-carried position/metadata have moved on; re-seed them for the
    // first request's replay.
    seed_device_state(ctx, caches, space, first_position)?;
    ids_to_device_into(ctx, &[first_token], &scratch.index)?;
    Ok(graph)
}

/// Publish the loop-carried device state at `first_position`.
fn seed_device_state(
    ctx: &Context,
    caches: &mut [DecoderLayerCache],
    space: &mut DecoderSpace,
    first_position: usize,
) -> Result<()> {
    space.set_position(ctx, first_position)?;
    for cache in caches.iter() {
        // Unconditional: a block capture's prepare traversal runs the device
        // advance kernel eagerly, which overwrites the mapped words without
        // updating the host memoization in `update`.
        cache
            .decode_meta
            .force_update(first_position + 1, first_position)?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn replay_per_step(
    ctx: &Context,
    caches: &mut [DecoderLayerCache],
    space: &mut DecoderSpace,
    scratch: &mut GenerationScratch,
    phase: &PreparedPhase,
    position_slot: usize,
    first_token: i32,
    prefix_len: usize,
    total_steps: usize,
) -> Result<Vec<i32>> {
    // The capture traversal advanced `index` to the step's own argmax; rewind
    // it to the token the first replay must consume.
    ids_to_device_into(ctx, &[first_token], &scratch.index)?;
    let mut run = Vec::new();
    let mut step = 1usize;
    while step < total_steps {
        let position = prefix_len - 1 + step;
        for cache in caches.iter() {
            cache
                .decode_meta
                .write_staging_graph(position + 1, position)?;
        }
        space.write_position_staging(position_slot, position)?;
        phase.replay()?;
        // The single per-step sync: it also orders the next step's metadata
        // and position writes after this replay's kernels.
        let id = id_to_host(ctx, &scratch.index)?;
        run.push(id);
        if id == EOS {
            break;
        }
        step += 1;
    }
    Ok(run)
}

#[allow(clippy::too_many_arguments)]
fn replay_while(
    ctx: &Context,
    caches: &mut [DecoderLayerCache],
    space: &mut DecoderSpace,
    scratch: &mut GenerationScratch,
    phase: &PreparedPhase,
    ctrl: &WhisperDecodeAdvance,
    first_token: i32,
    first_position: usize,
    total_steps: usize,
) -> Result<Vec<i32>> {
    if total_steps < 2 {
        return Err(Error::Other(format!(
            "WHILE decode needs at least two steps, got {total_steps}"
        )));
    }
    seed_device_state(ctx, caches, space, first_position)?;
    ids_to_device_into(ctx, &[first_token], &scratch.index)?;
    ctrl.prepare(first_position, total_steps - 1)?;
    phase.replay()?;
    let result = ctrl.wait_and_read()?;
    if result.count == 0 || result.count > total_steps - 1 {
        return Err(Error::Other(format!(
            "WHILE decode advanced {} steps, expected 1..={}",
            result.count,
            total_steps - 1
        )));
    }
    if !result.stop {
        return Err(Error::Other(format!(
            "WHILE decode stopped early after {} of {} steps without setting the stop flag",
            result.count,
            total_steps - 1
        )));
    }
    Ok(result.tokens)
}

#[allow(clippy::too_many_arguments)]
fn replay_block(
    ctx: &Context,
    caches: &mut [DecoderLayerCache],
    space: &mut DecoderSpace,
    scratch: &mut GenerationScratch,
    phase: &PreparedPhase,
    ctrl: &WhisperDecodeAdvance,
    block: usize,
    first_token: i32,
    prefix_len: usize,
    total_steps: usize,
) -> Result<Vec<i32>> {
    seed_device_state(ctx, caches, space, prefix_len)?;
    ids_to_device_into(ctx, &[first_token], &scratch.index)?;
    let mut run = Vec::new();
    let mut step = 1usize;
    let mut replays = 0usize;
    let mut counts: Vec<usize> = Vec::new();
    while step < total_steps {
        let position = prefix_len - 1 + step;
        ctrl.prepare(position, total_steps - step)?;
        phase.replay()?;
        // One stream sync per block via `wait_and_read`: the advance step
        // fenced its control-block writes, so the snapshot is readable once
        // this returns. Synchronizes only the producing stream, never the
        // whole device.
        let result = ctrl.wait_and_read()?;
        replays += 1;
        counts.push(result.count);
        if result.count == 0 || result.count > block {
            return Err(Error::Other(format!(
                "decode block advanced {} steps, expected 1..={block}",
                result.count
            )));
        }
        run.extend(result.tokens);
        if result.stop {
            break;
        }
        step += result.count;
    }
    diagnostics(format_args!(
        "decode=block replays={replays} steps={} counts={:?}",
        step - 1,
        counts
    ));
    Ok(run)
}

#[allow(clippy::too_many_arguments)]
fn replay_selected(
    ctx: &Context,
    caches: &mut [DecoderLayerCache],
    space: &mut DecoderSpace,
    scratch: &mut GenerationScratch,
    graph: &DecodeGraph,
    first_token: i32,
    prefix_len: usize,
    total_steps: usize,
) -> Result<Vec<i32>> {
    let first_position = prefix_len;
    match graph {
        DecodeGraph::PerStep {
            phase,
            position_slot,
        } => {
            diagnostics(format_args!("decode=per_step position_slot={position_slot}"));
            if let Ok((nodes, memcpys)) = phase.audit() {
                diagnostics(format_args!(
                    "decode=per_step nodes={nodes} memcpys={memcpys}"
                ));
            }
            replay_per_step(
                ctx,
                caches,
                space,
                scratch,
                phase,
                *position_slot,
                first_token,
                prefix_len,
                total_steps,
            )
        }
        DecodeGraph::While { phase, ctrl, audit } => {
            diagnostics(format_args!(
                "decode=while nodes={} memcpys={}",
                audit.0, audit.1
            ));
            replay_while(
                ctx,
                caches,
                space,
                scratch,
                phase,
                ctrl,
                first_token,
                first_position,
                total_steps,
            )
        }
        DecodeGraph::Block {
            phase,
            ctrl,
            k,
            audit,
        } => {
            diagnostics(format_args!(
                "decode=block k={k} nodes={} memcpys={}",
                audit.0, audit.1
            ));
            replay_block(
                ctx,
                caches,
                space,
                scratch,
                phase,
                ctrl,
                *k,
                first_token,
                prefix_len,
                total_steps,
            )
        }
    }
}

/// Replay an already-captured decode graph (explicitly prepared plan).
#[allow(clippy::too_many_arguments)]
pub(crate) fn replay_captured(
    ctx: &Context,
    start: GraphStart,
    scratch: &mut GenerationScratch,
    space: &mut DecoderSpace,
    caches: &mut [DecoderLayerCache],
    graph: &DecodeGraph,
) -> Result<(Vec<i32>, AsrStopReason)> {
    let GraphStart {
        prefix_len,
        cap,
        requested_total,
        mut tokens,
        done,
    } = start;
    if done {
        return Ok(finish(tokens, prefix_len, requested_total));
    }
    let total_steps = cap - prefix_len;
    let first_token = *tokens
        .last()
        .ok_or_else(|| Error::Other("decode graph lost its first token".into()))?;
    let run = replay_selected(
        ctx,
        caches,
        space,
        scratch,
        graph,
        first_token,
        prefix_len,
        total_steps,
    )?;
    tokens.extend(run);
    Ok(finish(tokens, prefix_len, requested_total))
}

/// Graph decode loop. The prelude already produced the first token; this
/// captures (once per model) and replays the step for every later token.
#[allow(clippy::too_many_arguments)]
pub(crate) fn decode(
    ctx: &Context,
    weights: &mut Weights,
    decoder: &Decoder,
    caches: &mut [DecoderLayerCache],
    start: GraphStart,
    scratch: &mut GenerationScratch,
    space: &mut DecoderSpace,
    graph: &mut Option<DecodeGraph>,
) -> Result<(Vec<i32>, AsrStopReason)> {
    let GraphStart {
        prefix_len,
        cap,
        requested_total,
        mut tokens,
        done,
    } = start;
    if done {
        return Ok(finish(tokens, prefix_len, requested_total));
    }
    let total_steps = cap - prefix_len;
    let first_position = prefix_len;
    let first_token = *tokens
        .last()
        .ok_or_else(|| Error::Other("decode graph lost its first token".into()))?;
    if graph.is_none() {
        *graph = Some(
            capture_graph(
                ctx,
                weights,
                decoder,
                caches,
                scratch,
                space,
                first_token,
                first_position,
            )
            .map_err(|error| {
                Error::Other(format!(
                    "decode graph capture failed (GRAPH=1 is fatal by design, no eager fallback): \
                     {error}"
                ))
            })?,
        );
    }
    let captured = graph
        .as_ref()
        .ok_or_else(|| Error::Other("decode graph capture failed".into()))?;
    let run = replay_selected(
        ctx,
        caches,
        space,
        scratch,
        captured,
        first_token,
        prefix_len,
        total_steps,
    )?;
    tokens.extend(run);
    Ok(finish(tokens, prefix_len, requested_total))
}

fn finish(tokens: Vec<i32>, prefix_len: usize, requested_total: usize) -> (Vec<i32>, AsrStopReason) {
    let stopped_by_eos = tokens.last() == Some(&EOS);
    let reason = if stopped_by_eos {
        AsrStopReason::Eos
    } else if requested_total <= MAX_TOKENS {
        // The request's own max_new_tokens bound (prefix + max_new) was the
        // binding constraint.
        AsrStopReason::MaxTokens
    } else {
        // The decoder position limit (448) was the binding constraint.
        AsrStopReason::PositionCap
    };
    (tokens[prefix_len..].to_vec(), reason)
}

#[cfg(test)]
mod tests {
    use super::{finish, EOS, MAX_TOKENS};
    use crate::asr_trait::AsrStopReason;

    #[test]
    fn finish_reports_eos_when_the_last_token_is_eos() {
        let tokens = vec![10, 11, 12, EOS];
        let (tail, reason) = finish(tokens, 2, 3);
        assert_eq!(tail, vec![12, EOS]);
        assert_eq!(reason, AsrStopReason::Eos);
    }

    #[test]
    fn finish_reports_max_tokens_when_the_request_bound_is_within_the_window() {
        let tokens = vec![10, 11, 12, 13];
        let (tail, reason) = finish(tokens, 1, 3);
        assert_eq!(tail, vec![11, 12, 13]);
        assert_eq!(reason, AsrStopReason::MaxTokens);
    }

    #[test]
    fn finish_reports_position_cap_when_the_decoder_window_binds() {
        let tokens = vec![10, 11, 12];
        let (tail, reason) = finish(tokens, 1, MAX_TOKENS + 1);
        assert_eq!(tail, vec![11, 12]);
        assert_eq!(reason, AsrStopReason::PositionCap);
    }
}
