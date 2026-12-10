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
//! capture time (recorded as `position_slot`).
//!
//! # WHILE variant
//!
//! The whole loop runs as one replay of a CUDA 13 conditional graph (the
//! default; `APXINF_WHISPER_DECODE_WHILE=0` re-replays a per-step graph from
//! the host instead): the body is the same step, followed by a device
//! advance kernel ([`apxinf_cuda_new::whisper_decode_advance`]) that appends
//! the token, moves `pos_ids` and every layer's attention words, and sets the
//! condition handle. Nothing host-side runs between steps, so the host staging
//! publication above is switched off for the capture (a [`DeviceMetaGuard`]
//! spans both traversals) and the body must contain no memcpy node at all —
//! [`DecodeGraph::capture_while`] audits that.

use apxinf_core::{Error, Result};
use apxinf_cuda_new::{
    whisper_argmax, whisper_argmax_advance, whisper_decode_advance, whisper_graph_audit,
    whisper_while_graph_create, CudaContext as Context, ExecutionSession, HostMappedBuffer,
    PreparedPhase,
};

use super::decoder::{id_to_host, ids_to_device_into, Decoder, DecoderLayerCache, DecoderSpace};
use super::generation::{GenerationScratch, EOS, MAX_TOKENS};
use super::ops;
use super::weights::Weights;
use crate::asr_trait::AsrStopReason;

/// Arena reservation for the captured step's own session. Every decode
/// output is a caller-owned [`DecoderSpace`] buffer, so the arena only
/// carries operator-internal scratch of one step.
const PHASE_WORKSPACE_BYTES: usize = 16 * 1024 * 1024;

/// Run list cap: one word per decoder position.
const ADVANCE_TOKENS: usize = MAX_TOKENS;

/// State carried from the eager prelude into the graph loop.
pub(crate) struct GraphStart {
    prefix_len: usize,
    cap: usize,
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
    max_total: usize,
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
    let cap = max_total.clamp(prefix_len + 1, MAX_TOKENS);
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
        tokens,
        done,
    })
}

/// Host-mapped run list the WHILE body's advance step appends to, plus the
/// device-side array of layer metadata pointers it walks.
///
/// Words: `[start_position, limit, count, stop, tokens[..]]`. The device owns
/// `count`, `stop` and the token words; the host seeds the first two before a
/// replay and reads the rest after it.
struct AdvanceCtrl {
    buffer: HostMappedBuffer,
    /// `[layers]` 64-bit device pointers, one per decoder layer's metadata
    /// words. Mapped, so the device step reads it directly; the pointers are
    /// fixed for the model's lifetime, so it is written once.
    pointers: HostMappedBuffer,
}

impl AdvanceCtrl {
    fn new(device: usize, layers: usize) -> Result<Self> {
        let words = 4 + ADVANCE_TOKENS;
        Ok(Self {
            buffer: HostMappedBuffer::alloc(words * std::mem::size_of::<u32>(), device)
                .map_err(Error::Cuda)?,
            pointers: HostMappedBuffer::alloc(layers * std::mem::size_of::<u64>(), device)
                .map_err(Error::Cuda)?,
        })
    }

    /// Record the per-layer metadata addresses the advance step writes.
    fn bind_layers(&self, ordered: &[u64]) -> Result<()> {
        let mut words = Vec::with_capacity(ordered.len() * 2);
        for &value in ordered {
            words.push(value as u32);
            words.push((value >> 32) as u32);
        }
        self.pointers.write_u32s_at(0, &words).map_err(Error::Cuda)
    }

    /// Seed the loop for a replay that must generate `limit` more tokens
    /// starting at `start_position`.
    fn prepare(&self, start_position: usize, limit: usize) -> Result<()> {
        let start = u32::try_from(start_position)
            .map_err(|_| Error::Other("decode advance start exceeds u32".into()))?;
        let limit = u32::try_from(limit)
            .map_err(|_| Error::Other("decode advance limit exceeds u32".into()))?;
        self.buffer
            .write_u32s_at(0, &[start, limit, 0, 0])
            .map_err(Error::Cuda)
    }

    fn count(&self) -> Result<usize> {
        Ok(self.buffer.read_u32(2).map_err(Error::Cuda)? as usize)
    }

    fn stop(&self) -> Result<bool> {
        Ok(self.buffer.read_u32(3).map_err(Error::Cuda)? != 0)
    }

    fn tokens(&self, count: usize) -> Result<Vec<i32>> {
        if count > ADVANCE_TOKENS {
            return Err(Error::Other(format!(
                "decode advance produced {count} tokens, more than {ADVANCE_TOKENS}"
            )));
        }
        let mut run = Vec::with_capacity(count);
        for index in 0..count {
            let word = self.buffer.read_u32(4 + index).map_err(Error::Cuda)?;
            run.push(word as i32);
        }
        Ok(run)
    }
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
        ctrl: AdvanceCtrl,
        /// `(nodes, memcpys)` of the captured body, audited at capture; the
        /// memcpy count must stay zero (see [`Self::capture_while`]).
        audit: (i64, i64),
    },
    /// `k` steps per replay, chained on the device by the advance step alone.
    Block {
        phase: PreparedPhase,
        ctrl: AdvanceCtrl,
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
    advance: Option<(&AdvanceCtrl, u64)>,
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
            whisper_argmax_advance(
                ctx,
                handle,
                &scratch.logits,
                &scratch.bias,
                &scratch.index,
                &space.pos_ids,
                &ctrl.pointers,
                caches.len(),
                &ctrl.buffer,
                EOS,
            )?;
        } else {
            ops::add_into(ctx, &scratch.logits, &scratch.bias, &mut scratch.masked)?;
            whisper_argmax(ctx, &scratch.masked, &scratch.index)?;
            whisper_decode_advance(
                ctx,
                handle,
                &space.pos_ids,
                &ctrl.pointers,
                caches.len(),
                &scratch.index,
                &ctrl.buffer,
                EOS,
            )?;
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
        let ctrl = AdvanceCtrl::new(ctx.device_id(), caches.len())?;
        let ordered: Vec<u64> = caches
            .iter()
            .map(|cache| cache.decode_meta.graph_words())
            .collect();
        ctrl.bind_layers(&ordered)?;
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
                    handle.map(|handle| (&ctrl, handle)),
                )
            })?;
        let body = phase
            .body_graph()
            .ok_or_else(|| Error::Other("WHILE phase produced no body graph".into()))?;
        let (nodes, memcpys) = whisper_graph_audit(body)?;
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
        let ctrl = AdvanceCtrl::new(ctx.device_id(), caches.len())?;
        let ordered: Vec<u64> = caches
            .iter()
            .map(|cache| cache.decode_meta.graph_words())
            .collect();
        ctrl.bind_layers(&ordered)?;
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
                    Some((&ctrl, 0)),
                )?;
            }
            Ok(())
        })?;
        let (nodes, memcpys) = whisper_graph_audit(phase.graph())?;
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
        mut tokens,
        done,
    } = start;
    if done {
        return Ok(finish(tokens, prefix_len, cap));
    }
    let total_steps = cap - prefix_len;
    let first_position = prefix_len;
    let first_token = *tokens
        .last()
        .ok_or_else(|| Error::Other("decode graph lost its first token".into()))?;
    let unroll = unroll_factor();
    if unroll > 1 && ops::decode_while() {
        return Err(Error::Other(
            "APXINF_WHISPER_UNROLL > 1 requires APXINF_WHISPER_DECODE_WHILE=0".into(),
        ));
    }
    if !ops::decode_while() && unroll > 1 {
        return decode_block(
            ctx,
            weights,
            decoder,
            caches,
            tokens,
            (prefix_len, cap),
            scratch,
            space,
            graph,
            first_token,
            first_position,
            total_steps,
            unroll,
        );
    }
    if ops::decode_while() {
        return decode_while(
            ctx,
            weights,
            decoder,
            caches,
            tokens,
            (prefix_len, cap),
            scratch,
            space,
            graph,
            first_token,
            first_position,
            total_steps,
        );
    }
    if graph.is_none() {
        *graph = Some(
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
            .map_err(|error| {
                Error::Other(format!(
                    "decode graph capture failed (GRAPH=1 is fatal by design, no eager fallback): \
                 {error}"
                ))
            })?,
        );
    }
    let graph = graph
        .as_ref()
        .ok_or_else(|| Error::Other("decode graph capture failed".into()))?;
    let (phase, position_slot) = match graph {
        DecodeGraph::PerStep {
            phase,
            position_slot,
        } => (phase, *position_slot),
        DecodeGraph::Block { .. } => {
            return Err(Error::Other(
                "decode graph was captured as a block but the loop ran per step".into(),
            ))
        }
        DecodeGraph::While { .. } => {
            return Err(Error::Other(
                "decode graph was captured as a WHILE body but the loop ran per step".into(),
            ))
        }
    };
    eprintln!("[apxinf-whisper-graph] decode=per_step position_slot={position_slot}");
    if let Ok((nodes, memcpys)) = whisper_graph_audit(phase.graph()) {
        eprintln!("[apxinf-whisper-graph] decode=per_step nodes={nodes} memcpys={memcpys}");
    }
    // The capture traversal advanced `index` to the step's own argmax; rewind
    // it to the token the first replay must consume.
    ids_to_device_into(ctx, &[first_token], &scratch.index)?;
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
        tokens.push(id);
        if id == EOS {
            break;
        }
        step += 1;
    }
    Ok(finish(tokens, prefix_len, cap))
}

/// One-replay WHILE decode: capture the conditional graph, seed the device
/// state, replay once, and read the run list back.
#[allow(clippy::too_many_arguments)]
fn decode_while(
    ctx: &Context,
    weights: &mut Weights,
    decoder: &Decoder,
    caches: &mut [DecoderLayerCache],
    mut tokens: Vec<i32>,
    (prefix_len, cap): (usize, usize),
    scratch: &mut GenerationScratch,
    space: &mut DecoderSpace,
    graph: &mut Option<DecodeGraph>,
    first_token: i32,
    first_position: usize,
    total_steps: usize,
) -> Result<(Vec<i32>, AsrStopReason)> {
    // Seed the loop-carried device state the host loop would publish before
    // each replay. A model can decode several prompts, so this runs for every
    // call, not only when the body is first captured. These are plain stream
    // operations issued before capture or replay, never body nodes.
    space.set_position(ctx, first_position)?;
    for cache in caches.iter() {
        cache
            .decode_meta
            .update(first_position + 1, first_position)?;
    }
    if graph.is_none() {
        *graph = Some(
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
            .map_err(|error| {
                Error::Other(format!(
                    "WHILE decode graph capture failed (GRAPH=1 is fatal by design, no eager \
                     fallback): {error}"
                ))
            })?,
        );
    }
    let graph = graph
        .as_ref()
        .ok_or_else(|| Error::Other("WHILE decode graph capture failed".into()))?;
    let (phase, ctrl, audit) = match graph {
        DecodeGraph::While { phase, ctrl, audit } => (phase, ctrl, *audit),
        DecodeGraph::PerStep { .. } | DecodeGraph::Block { .. } => {
            return Err(Error::Other(
                "decode graph was captured per step but the loop ran as a WHILE body".into(),
            ))
        }
    };
    eprintln!(
        "[apxinf-whisper-graph] decode=while nodes={} memcpys={}",
        audit.0, audit.1
    );
    // The capture traversal consumed `first_token` and wrote the step's own
    // argmax into `index`; rewind it so the replay's first body iteration
    // consumes the token the host loop would have.
    ids_to_device_into(ctx, &[first_token], &scratch.index)?;
    ctrl.prepare(first_position, total_steps - 1)?;
    phase.replay()?;
    ctx.synchronize().map_err(Error::Cuda)?;
    let count = ctrl.count()?;
    if count == 0 || count > total_steps - 1 {
        return Err(Error::Other(format!(
            "WHILE decode advanced {count} steps, expected 1..={}",
            total_steps - 1
        )));
    }
    tokens.extend(ctrl.tokens(count)?);
    let stopped = ctrl.stop()?;
    if !stopped {
        return Err(Error::Other(format!(
            "WHILE decode stopped early after {count} of {} steps without setting the stop flag",
            total_steps - 1
        )));
    }
    Ok(finish(tokens, prefix_len, cap))
}

/// Block decode: replay the captured `k`-step graph until the device advance
/// sets the stop flag, reading the run list out of the host-mapped control
/// block after each replay.
#[allow(clippy::too_many_arguments)]
fn decode_block(
    ctx: &Context,
    weights: &mut Weights,
    decoder: &Decoder,
    caches: &mut [DecoderLayerCache],
    mut tokens: Vec<i32>,
    (prefix_len, cap): (usize, usize),
    scratch: &mut GenerationScratch,
    space: &mut DecoderSpace,
    graph: &mut Option<DecodeGraph>,
    first_token: i32,
    first_position: usize,
    total_steps: usize,
    k: usize,
) -> Result<(Vec<i32>, AsrStopReason)> {
    // Seed the loop-carried device state the host loop would publish before
    // each replay. Every block after the first one is seeded by the advance
    // step of the block before it.
    space.set_position(ctx, first_position)?;
    for cache in caches.iter() {
        cache
            .decode_meta
            .update(first_position + 1, first_position)?;
    }
    if graph.is_none() {
        *graph = Some(
            DecodeGraph::capture_block(
                ctx,
                weights,
                decoder,
                caches,
                scratch,
                space,
                first_token,
                first_position,
                k,
            )
            .map_err(|error| {
                Error::Other(format!(
                    "decode block graph capture failed (GRAPH=1 is fatal by design, no eager \
                     fallback): {error}"
                ))
            })?,
        );
    }
    let graph = graph
        .as_ref()
        .ok_or_else(|| Error::Other("decode block graph capture failed".into()))?;
    let (phase, ctrl, block, audit) = match graph {
        DecodeGraph::Block {
            phase,
            ctrl,
            k,
            audit,
        } => (phase, ctrl, *k, *audit),
        _ => {
            return Err(Error::Other(
                "decode graph was not captured as a block".into(),
            ))
        }
    };
    eprintln!(
        "[apxinf-whisper-graph] decode=block k={block} nodes={} memcpys={}",
        audit.0, audit.1
    );
    // The capture traversal consumed `first_token`; rewind it so the first
    // block consumes the token the host loop would have.
    ids_to_device_into(ctx, &[first_token], &scratch.index)?;
    let mut step = 1usize;
    let mut replays = 0usize;
    let mut counts: Vec<usize> = Vec::new();
    while step < total_steps {
        let position = prefix_len - 1 + step;
        ctrl.prepare(position, total_steps - step)?;
        phase.replay()?;
        // One stream sync per block: the advance step fenced its control-block
        // writes, so the run list is readable once this returns.
        ctx.synchronize().map_err(Error::Cuda)?;
        let count = ctrl.count()?;
        replays += 1;
        counts.push(count);
        if count == 0 || count > block {
            return Err(Error::Other(format!(
                "decode block advanced {count} steps, expected 1..={block}"
            )));
        }
        tokens.extend(ctrl.tokens(count)?);
        if ctrl.stop()? {
            break;
        }
        step += count;
    }
    eprintln!(
        "[apxinf-whisper-graph] decode=block replays={replays} steps={} counts={:?}",
        step - 1,
        counts
    );
    Ok(finish(tokens, prefix_len, cap))
}

fn finish(tokens: Vec<i32>, prefix_len: usize, cap: usize) -> (Vec<i32>, AsrStopReason) {
    let stopped_by_eos = tokens.last() == Some(&EOS);
    let reason = if stopped_by_eos {
        AsrStopReason::Eos
    } else if cap < MAX_TOKENS {
        AsrStopReason::MaxTokens
    } else {
        AsrStopReason::PositionCap
    };
    (tokens[prefix_len..].to_vec(), reason)
}
