//! CUDA Graph decode for qwen3-asr: capture one decode step, replay it for
//! every generated token.
//!
//! The decode loop's ~170 launches/step are pure launch-gap overhead on
//! Orin (48 steps x ~170 launches ≈ 1.3 s of the 3.21 s total, quantified by
//! the torch.compile + CUDA Graph baseline at 1.89 s). A captured graph
//! collapses each step to one `cudaGraphLaunch`.
//!
//! Graph-safety requirements, and where each is met:
//!
//! * **Fixed addresses for every intermediate** — the persistent
//!   [`StepWorkspace`] (introduced for the relaxed-session cache in v1) is
//!   exactly the precondition capture needs; the per-head q/k norm outputs
//!   move from fresh allocations into fixed `q_normed`/`k_normed` buffers.
//! * **Token id and position as device values** — persistent `[1]` I32
//!   tensors (`ws.token`, `ws.positions`). The next input token id is handed
//!   off entirely on device: [`step_body`] ends with a graph-captured D2D
//!   copy from the argmax output `ws.index` into `ws.token`, and the first
//!   replay is seeded by a D2D copy from prefill's argmax tensor. The host
//!   only updates the 4-byte position loop counter (`ws.positions`) between
//!   replays; the embedding gather and both RoPE kernels read these tensors
//!   at kernel runtime.
//! * **KV-cache row write** — `ops::cache_append_row` scatters one row at
//!   the index read from device memory, replacing the host-offset
//!   `copy_cuda_to_cuda` views that would need recapture per position.
//! * **Attention length/position** — `ops::kv_cache_attention` in dynamic
//!   decode mode over the *full-capacity* cache, with the runtime
//!   `[valid_key_tokens, query_start]` read from fixed-address
//!   [`KvCacheDecodeMeta`].
//! * **Greedy token** — `ops::argmax` writes into the persistent `ws.index`
//!   inside the graph; the host reads it back after each replay via the
//!   stream-ordered `copy_to_host_on(ctx.stream())` (the runner-stream
//!   readback sync, which also orders the next step's metadata/position
//!   updates against attention kernels still in flight) solely to check EOS
//!   and stop bounds. Text tokenization runs once on CPU after generation ends.
//!
//! Capture runs in `DecodeGraph::capture` via
//! [`PreparedPhase::prepare_and_capture`]: the prepare traversal executes the
//! first decode step for real (preparing every native execution at the
//! workspace's addresses) and leaves the step's greedy argmax in `ws.index`;
//! the capture traversal then records the same launches without executing
//! them. `PreparedPhase` must not be built inside another execution session
//! (nested sessions are rejected), so the model runs frontend + encoder +
//! prefill under its relaxed session and only then captures.

use apxinf_core::{Error, Result, Tensor};
use apxinf_cuda_new::profiler::CudaEventTimer;
use apxinf_cuda_new::{CudaContext as Context, ExecutionSession, PreparedPhase};

use crate::cuda_qwen3_asr::config::*;
use crate::cuda_qwen3_asr::model::decode_step::step_body;
use crate::cuda_qwen3_asr::model::decoder::{
    id_to_host, Decoder, KvCaches, PrefillWorkspace, StepWorkspace,
};
use crate::cuda_qwen3_asr::weights::Weights;

/// Arena reservation for the graph's own execution session. Every step
/// output is a caller-owned workspace tensor, so the arena is only used by
/// operator-internal scratch during the prepare traversal; 4 MiB covers it
/// with the same margin qwen38's phases use.
const PHASE_WORKSPACE_BYTES: usize = 4 * 1024 * 1024;

/// Persistent decode state owned by the model and shared across
/// transcriptions: the full-capacity KV caches, the fixed-address step
/// workspace, and (captured once, lazily) the decode graph.
///
/// Persisting them is what makes the whole scheme sound:
///
/// * the captured graph addresses caches/workspace/weight tensors directly,
///   so they must live as long as the model — re-allocating per
///   transcription would invalidate every captured pointer;
/// * the relaxed session's execution cache is keyed on binding addresses, so
///   fixed workspace/cache addresses make the keys recur between
///   transcriptions (fresh per-transcription allocations changed the
///   addresses, prepared a whole new set of native executions each
///   transcription, and leaked their cuBLASLt workspaces — ~5 GiB per call
///   on orin, exhausting the heap after ~5 transcriptions);
/// * capture runs once, not per transcription, so its prepare cost is paid
///   on the first decode only.
///
/// The graph itself is prompt-length-agnostic: the cache row to write and
/// the attention length come from device-side values, so one capture serves
/// every transcription (bounded by `KV_CAPACITY`).
pub(crate) struct DecodeState {
    /// Captured decode graph; declared first so CUDA destroys the captured
    /// exec before the caches/workspaces whose addresses its nodes reference.
    graph: Option<DecodeGraph>,
    /// Full-capacity KV caches; prefill rewrites rows `[0, T)` each
    /// transcription (rows above `T` are stale but never read).
    pub(crate) caches: KvCaches,
    /// Fixed-address decode intermediates, also used by the eager path.
    pub(crate) ws: StepWorkspace,
    /// Persistent prefill (m=T) workspace, for the same reasons as `ws`: fixed
    /// intermediate addresses drop the `cudaMalloc` calls and make the
    /// execution cache recur between transcriptions. Built lazily for the
    /// prompt length T and rebuilt when it changes (decided at the prefill
    /// entry point), then reused across transcriptions for the model's
    /// lifetime.
    pub(crate) prefill_ws: Option<PrefillWorkspace>,
}

impl DecodeState {
    pub(crate) fn alloc(ctx: &Context) -> Result<Self> {
        Ok(Self {
            graph: None,
            caches: KvCaches::alloc(ctx)?,
            ws: StepWorkspace::alloc(ctx)?,
            prefill_ws: None,
        })
    }
}

/// The captured decode step. `ws`, the KV caches and the weight tensors are
/// owned by the caller and must outlive this object (the graph's captured
/// nodes address them directly); `generate_graph` guarantees that by owning
/// all three for the duration of the loop.
pub(crate) struct DecodeGraph {
    phase: PreparedPhase,
}

/// Host-observed timing components of one replayed decode step (microseconds
/// unless noted). Only collected when `APXINF_QWEN3ASR_TIMING` is set.
#[derive(Clone, Copy, Default)]
pub(crate) struct StepTiming {
    /// Mapped attention-metadata write + 4-byte position loop-counter upload.
    pub(crate) publish_us: u64,
    /// Host enqueue time of `PreparedPhase::replay()`.
    pub(crate) launch_us: u64,
    /// Stream-ordered 4-byte argmax readback (`copy_to_host_on` + stream
    /// synchronize); includes waiting for the replay to complete.
    pub(crate) readback_wait_us: u64,
    /// GPU execution duration between CUDA events bracketing the replay.
    pub(crate) gpu_ms: Option<f64>,
}

#[derive(Default)]
struct ReplayTotals {
    steps: usize,
    wall_us: u64,
    publish_us: u64,
    launch_us: u64,
    readback_wait_us: u64,
    gpu_ms: f64,
    gpu_samples: usize,
}

impl DecodeGraph {
    /// Capture the decode step for `first_token` writing cache row
    /// `first_position`.
    ///
    /// The prepare traversal runs that step for real — preparing every
    /// native execution at the workspace's fixed addresses and leaving the
    /// step's greedy argmax in `ws.index` — and the capture traversal
    /// records the identical launches.
    pub(crate) fn capture(
        ctx: &Context,
        weights: &mut Weights,
        caches: &KvCaches,
        ws: &mut StepWorkspace,
        first_token: i32,
        first_position: usize,
    ) -> Result<Self> {
        if first_position + 1 > KV_CAPACITY {
            return Err(Error::Other(format!(
                "kv cache overflow: {} rows exceed capacity {KV_CAPACITY}",
                first_position + 1
            )));
        }
        ws.set_token(ctx, first_token)?;
        ws.set_position(ctx, first_position)?;
        let session = ExecutionSession::with_capacity(PHASE_WORKSPACE_BYTES, ctx.device_id())?;
        let phase = PreparedPhase::prepare_and_capture(ctx, session, || {
            step_body(ctx, weights, caches, ws, first_position)
        })?;
        if std::env::var("APXINF_QWEN3ASR_TIMING").is_ok() {
            eprintln!(
                "[qwen3-asr] decode graph captured: workspace {}/{} bytes",
                phase.workspace_used(),
                phase.workspace_capacity()
            );
        }
        Ok(Self { phase })
    }

    /// Replay one decode step at cache row `position`; returns the greedy next
    /// token on the host (used only for the EOS / stop-bounds check).
    ///
    /// The next-step input token is already in `ws.token` on device: the
    /// previous replay's argmax was copied device-to-device at the end of the
    /// captured step (`decode_step::step_body`), and the first replay is
    /// seeded from prefill's argmax tensor by [`Decoder::replay_graph`].
    /// Per-step host traffic is therefore limited to:
    ///
    /// * an 8-byte write to the host-mapped attention metadata
    ///   (`[valid_key_tokens, query_start]`),
    /// * a 4-byte position loop-counter upload (`ws.positions`) on the
    ///   context stream,
    /// * a 4-byte stream-ordered argmax readback for the EOS check.
    ///
    /// The metadata/position updates are safe against the previous replay:
    /// `step` is only ever called after the previous step's `id_to_host`
    /// synchronized the context stream.
    pub(crate) fn step(
        &self,
        ctx: &Context,
        ws: &mut StepWorkspace,
        position: usize,
    ) -> Result<i32> {
        self.step_inner(ctx, ws, position, false, None)
            .map(|(next, _)| next)
    }

    /// [`Self::step`] with per-component timing (`publish` / `launch` /
    /// `readback` host walls and optional CUDA-event GPU duration).
    fn step_timed(
        &self,
        ctx: &Context,
        ws: &mut StepWorkspace,
        position: usize,
        gpu_timer: Option<&CudaEventTimer>,
    ) -> Result<(i32, StepTiming)> {
        self.step_inner(ctx, ws, position, true, gpu_timer)
    }

    fn step_inner(
        &self,
        ctx: &Context,
        ws: &mut StepWorkspace,
        position: usize,
        measure: bool,
        gpu_timer: Option<&CudaEventTimer>,
    ) -> Result<(i32, StepTiming)> {
        let mut timing = StepTiming::default();
        let t_publish = if measure {
            Some(std::time::Instant::now())
        } else {
            None
        };
        ws.decode_meta
            .update(position + 1, position)
            .map_err(|e| Error::Other(format!("decode meta update: {e}")))?;
        ws.set_position(ctx, position)?;
        if let Some(t) = t_publish {
            timing.publish_us = t.elapsed().as_micros() as u64;
        }
        let t_launch = if measure {
            Some(std::time::Instant::now())
        } else {
            None
        };
        let mut gpu_event_started = false;
        if let Some(timer) = gpu_timer {
            if timer.start(ctx).is_ok() {
                gpu_event_started = true;
            }
        }
        self.phase.replay()?;
        if gpu_event_started {
            if let Some(timer) = gpu_timer {
                if timer.stop(ctx).is_err() {
                    gpu_event_started = false;
                }
            }
        }
        if let Some(t) = t_launch {
            timing.launch_us = t.elapsed().as_micros() as u64;
        }
        let t_readback = if measure {
            Some(std::time::Instant::now())
        } else {
            None
        };
        let next = id_to_host(ctx, &ws.index)?;
        if let Some(t) = t_readback {
            timing.readback_wait_us = t.elapsed().as_micros() as u64;
        }
        if gpu_event_started {
            if let Some(timer) = gpu_timer {
                if let Ok(ms) = timer.elapsed_ms() {
                    timing.gpu_ms = Some(ms);
                }
            }
        }
        crate::cuda_qwen3_asr::model::decoder::dump_logits_step(ctx, ws)?;
        Ok((next, timing))
    }
}

impl Decoder {
    /// Replay a pre-captured [`DecodeGraph`] from prefill's `first_token`
    /// without touching [`Weights`] or capturing again. Shared between
    /// [`Self::generate_graph`] and `Qwen3AsrPrepared::run`.
    ///
    /// `first_token_tensor` is the device I32 `[1]` argmax tensor produced by
    /// prefill (holding the same value as `first_token`, which the caller read
    /// on the host for the EOS / bounds check). It seeds `ws.token` via a
    /// device-to-device copy on the context stream, so the first replay
    /// consumes the token with no H2D token upload; later replays get their
    /// token from the captured `ws.index -> ws.token` copy.
    pub(crate) fn replay_graph(
        &self,
        ctx: &Context,
        graph: &DecodeGraph,
        ws: &mut StepWorkspace,
        first_token_tensor: &Tensor,
        first_token: i32,
        prompt_len: usize,
        max_new_tokens: usize,
        eos_tokens: &[u32],
    ) -> Result<Vec<u32>> {
        if prompt_len + 1 >= KV_CAPACITY {
            return Err(Error::Other(format!(
                "kv cache overflow: prompt {prompt_len} rows leave no decode room in capacity {KV_CAPACITY}"
            )));
        }
        let mut generated: Vec<u32> = Vec::with_capacity(max_new_tokens);
        // The prefill token itself: same loop-entry bookkeeping as the eager
        // path, so both modes push the identical sequence.
        if eos_tokens.contains(&(first_token as u32)) {
            generated.push(first_token as u32);
            return Ok(generated);
        }
        generated.push(first_token as u32);
        if generated.len() >= max_new_tokens {
            return Ok(generated);
        }

        // Seed the first decode step's device token buffer from prefill's
        // argmax tensor (graph-safe D2D on the context stream; the caller's
        // stream-ordered `id_to_host` already completed the prefill stream).
        ws.set_token_device(ctx, first_token_tensor)?;

        let timing = std::env::var("APXINF_QWEN3ASR_TIMING").is_ok();
        let gpu_timer = if timing {
            CudaEventTimer::new_on(ctx.device_id()).ok()
        } else {
            None
        };
        let mut totals = ReplayTotals::default();

        // First decode step. When called right after capture this replays the
        // step the prepare traversal already ran — idempotent (same token,
        // same cache row, same logits) — keeping one path across capture and
        // prepared replay.
        let mut next = self.replay_step(
            ctx,
            graph,
            ws,
            prompt_len,
            timing,
            gpu_timer.as_ref(),
            &mut totals,
        )?;
        let mut position = prompt_len + 1;
        loop {
            if eos_tokens.contains(&(next as u32)) {
                generated.push(next as u32);
                break;
            }
            generated.push(next as u32);
            if generated.len() >= max_new_tokens {
                break;
            }
            if position + 1 >= KV_CAPACITY {
                // Position cap: stop without consuming another row.
                break;
            }
            next = self.replay_step(
                ctx,
                graph,
                ws,
                position,
                timing,
                gpu_timer.as_ref(),
                &mut totals,
            )?;
            position += 1;
        }
        if timing && totals.steps > 0 {
            let steps = totals.steps as f64;
            let avg_wall = totals.wall_us as f64 / steps;
            let avg_publish = totals.publish_us as f64 / steps;
            let avg_launch = totals.launch_us as f64 / steps;
            let avg_readback = totals.readback_wait_us as f64 / steps;
            if totals.gpu_samples > 0 {
                let avg_gpu = totals.gpu_ms * 1000.0 / totals.gpu_samples as f64;
                eprintln!(
                    "[qwen3-asr] decode replay: steps={} total={:.3}ms avg={:.1}us/step gpu_replay={:.1}us/step host_sync_overhead={:.1}us/step (publish={:.1}us launch={:.1}us readback_sync={:.1}us)",
                    totals.steps,
                    totals.wall_us as f64 / 1000.0,
                    avg_wall,
                    avg_gpu,
                    (avg_wall - avg_gpu).max(0.0),
                    avg_publish,
                    avg_launch,
                    avg_readback,
                );
            } else {
                eprintln!(
                    "[qwen3-asr] decode replay: steps={} total={:.3}ms avg={:.1}us/step (publish={:.1}us launch={:.1}us readback_sync={:.1}us)",
                    totals.steps,
                    totals.wall_us as f64 / 1000.0,
                    avg_wall,
                    avg_publish,
                    avg_launch,
                    avg_readback,
                );
            }
        }
        Ok(generated)
    }

    fn replay_step(
        &self,
        ctx: &Context,
        graph: &DecodeGraph,
        ws: &mut StepWorkspace,
        position: usize,
        timing: bool,
        gpu_timer: Option<&CudaEventTimer>,
        totals: &mut ReplayTotals,
    ) -> Result<i32> {
        if timing {
            let t_step = std::time::Instant::now();
            let (next, component) = graph.step_timed(ctx, ws, position, gpu_timer)?;
            totals.wall_us += t_step.elapsed().as_micros() as u64;
            totals.steps += 1;
            totals.publish_us += component.publish_us;
            totals.launch_us += component.launch_us;
            totals.readback_wait_us += component.readback_wait_us;
            if let Some(ms) = component.gpu_ms {
                totals.gpu_ms += ms;
                totals.gpu_samples += 1;
            }
            Ok(next)
        } else {
            let next = graph.step(ctx, ws, position)?;
            totals.steps += 1;
            Ok(next)
        }
    }

    /// Greedy decode loop with the step captured as one CUDA Graph
    /// (APXINF_QWEN3ASR_GRAPH=0 selects the eager [`Decoder::decode_eager`]
    /// path instead). Prefill has already run into `state.caches`:
    /// `first_token` is the token its argmax selected and `prompt_len` the
    /// row the first step writes. Returns the generated ids (EOS included).
    ///
    /// The graph is captured once, on the first transcription that reaches
    /// decode; every later transcription (any prompt length) replays it.
    pub(crate) fn generate_graph(
        &self,
        ctx: &Context,
        weights: &mut Weights,
        state: &mut DecodeState,
        first_token: i32,
        prompt_len: usize,
        max_new_tokens: usize,
        eos_tokens: &[u32],
    ) -> Result<Vec<u32>> {
        if prompt_len + 1 >= KV_CAPACITY {
            return Err(Error::Other(format!(
                "kv cache overflow: prompt {prompt_len} rows leave no decode room in capacity {KV_CAPACITY}"
            )));
        }
        if eos_tokens.contains(&(first_token as u32)) || max_new_tokens <= 1 {
            let mut generated = Vec::with_capacity(1);
            generated.push(first_token as u32);
            return Ok(generated);
        }

        // Split borrows: capture needs caches+ws+weights, replays need
        // graph+ws+prefill's argmax tensor.
        let DecodeState {
            caches,
            ws,
            graph,
            prefill_ws,
        } = state;
        if graph.is_none() {
            let captured =
                DecodeGraph::capture(ctx, weights, caches, ws, first_token, prompt_len)?;
            *graph = Some(captured);
        }
        let first_token_tensor = &prefill_ws
            .as_ref()
            .ok_or_else(|| Error::Other("qwen3-asr prefill workspace missing".into()))?
            .index;
        let graph = graph.as_ref().expect("captured above");
        self.replay_graph(
            ctx,
            graph,
            ws,
            first_token_tensor,
            first_token,
            prompt_len,
            max_new_tokens,
            eos_tokens,
        )
    }
}

impl Decoder {
    /// Greedy decode loop, eager mode (no CUDA Graph): every step runs
    /// op-by-op through [`crate::cuda_qwen3_asr::model::decode_step::step_body`].
    /// Prefill has already run; `first_token` is the token its argmax
    /// selected and `prompt_len` the row the first step writes. Returns the
    /// generated ids (EOS included).
    pub(crate) fn decode_eager(
        &self,
        ctx: &Context,
        weights: &mut Weights,
        state: &mut DecodeState,
        first_token: i32,
        prompt_len: usize,
        max_new_tokens: usize,
        eos_tokens: &[u32],
    ) -> Result<Vec<u32>> {
        let mut next = first_token;
        let mut generated: Vec<u32> = Vec::with_capacity(max_new_tokens);
        let mut position = prompt_len;
        let timing = std::env::var("APXINF_QWEN3ASR_TIMING").is_ok();
        let mut steps: usize = 0;
        let mut step_us: u128 = 0;
        // Persistent decode workspace (model-level DecodeState): every step
        // reuses the same intermediate addresses, which is also what makes
        // the relaxed session's execution-cache keys recur between
        // transcriptions.
        let DecodeState { caches, ws, .. } = state;
        loop {
            if eos_tokens.contains(&(next as u32)) {
                generated.push(next as u32);
                return Ok(generated);
            }
            generated.push(next as u32);
            if generated.len() >= max_new_tokens {
                return Ok(generated);
            }
            if position + 1 >= KV_CAPACITY {
                // Position cap: stop without consuming another row.
                return Ok(generated);
            }
            let t_step = std::time::Instant::now();
            next = self.step_fast(ctx, weights, caches, ws, next, position)?;
            step_us += t_step.elapsed().as_micros();
            steps += 1;
            position += 1;
            if timing && steps % 16 == 0 {
                eprintln!(
                    "[qwen3_asr] decode step {steps} cumulative={:?}",
                    std::time::Duration::from_micros(step_us as u64)
                );
            }
        }
    }

    /// One eager decode step: publish the token/position (4-byte H2D on the
    /// context stream; eager is the explicit fallback, not the prepared
    /// graph path), run
    /// [`crate::cuda_qwen3_asr::model::decode_step::step_body`], and read the
    /// greedy next token back (the stream-ordered `id_to_host` sync is also
    /// what orders the next step's `KvCacheDecodeMeta` update against kernels
    /// still in flight).
    fn step_fast(
        &self,
        ctx: &Context,
        weights: &mut Weights,
        caches: &mut KvCaches,
        ws: &mut StepWorkspace,
        token: i32,
        position: usize,
    ) -> Result<i32> {
        let kv_len = position + 1;
        if kv_len > KV_CAPACITY {
            return Err(Error::Other(format!(
                "kv cache overflow: {kv_len} rows exceed capacity {KV_CAPACITY}"
            )));
        }
        ws.set_token(ctx, token)?;
        ws.set_position(ctx, position)?;
        step_body(ctx, weights, caches, ws, position)?;
        let next = id_to_host(ctx, &ws.index)?;
        crate::cuda_qwen3_asr::model::decoder::dump_logits_step(ctx, ws)?;
        Ok(next)
    }
}
