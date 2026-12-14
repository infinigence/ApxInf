//! CUDA Graph decode for the Qwen3-TTS talker: capture one decode step,
//! replay it for every generated frame.
//!
//! One frame = one talker step: the step input is the fixed-address `x`
//! buffer (the next frame's embedding sum; from P1-b on, the embedding
//! assembly kernel writes it on the device — for now the host rewrites it
//! between replays), the output is the codec-head argmax. Everything
//! position-dependent is a device value, so the captured graph serves every
//! frame up to `KV_CAPACITY` with a single `cudaGraphLaunch`.
//!
//! Graph-safety requirements, and where each is met (same scheme as the
//! qwen3-asr decode graph):
//!
//! * **Fixed addresses for every intermediate** — the persistent
//!   [`StepWorkspace`]; per-head q/k norm outputs live in fixed
//!   `q_normed`/`k_normed` buffers.
//! * **Step input and position as device values** — `ws.x` is a
//!   fixed-address buffer the caller rewrites between replays; `ws.positions`
//!   is a persistent `[1]` I32 tensor rewritten by a 4-byte host copy. The
//!   RoPE kernels and the KV-cache row scatter read them at kernel runtime.
//! * **KV-cache row write** — `ops::cache_append_row` scatters one row at
//!   the index read from device memory, replacing the host-offset
//!   `copy_cuda_to_cuda` views that would need recapture per position.
//! * **Attention length/position** — `ops::kv_cache_attention` in dynamic
//!   decode mode over the *full-capacity* cache, with the runtime
//!   `[valid_key_tokens, query_start]` read from fixed-address
//!   [`KvCacheDecodeMeta`].
//! * **Greedy code** — `ops::argmax` writes into the persistent `ws.index`
//!   inside the graph; the host reads it back after each replay (the single
//!   per-step sync, which also orders the next step's metadata update
//!   against attention kernels still in flight).
//!
//! Capture runs in `DecodeGraph::capture` via
//! [`PreparedPhase::prepare_and_capture`]: the prepare traversal executes
//! the first decode step for real (preparing every native execution at the
//! workspace's addresses) and leaves the step's greedy argmax in `ws.index`;
//! the capture traversal then records the same launches without executing
//! them. `PreparedPhase` must not be built inside another execution session
//! (nested sessions are rejected), so the model runs prefill under its
//! relaxed session and only then captures.

use apxinf_core::{Error, Result, Shape};
use apxinf_cuda_new::ops::{self, ArgmaxArgs, KvCacheAttentionArgs, decode_attention_dynamic};
use apxinf_cuda_new::transfers::copy_cuda_to_cuda;
use apxinf_cuda_new::{CudaContext as Context, ExecutionSession, PreparedPhase};

use super::config::*;
use super::decoder::{
    KvCaches, PrefillWorkspace, StepWorkspace, add_into, gemm_into, id_to_host,
    residual_add_norm_into, rms_norm_into, view_cols, view_rows,
};
use super::weights::Weights;

/// Arena reservation for the graph's own execution session. Every step
/// output is a caller-owned workspace tensor, so the arena is only used by
/// operator-internal scratch during the prepare traversal; 4 MiB covers it
/// with the same margin qwen38's phases use.
const PHASE_WORKSPACE_BYTES: usize = 4 * 1024 * 1024;

/// Attention implementation baked into the captured decode step.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum AttnMode {
    /// Generic KV-cache attention in dynamic-metadata mode. Keys recipes by
    /// capacity, and a capacity-shaped view drops decode onto the
    /// correctness fallback kernel whose cost grows with KV length.
    Naive,
    /// FA2 decode with a capacity-fixed grid; the valid length is read from
    /// the fixed-address decode metadata inside the kernel.
    Fa2,
}

impl AttnMode {
    /// `APXINF_QWEN3TTS_ATTN=naive` selects the old path; anything else
    /// selects FA2 when the build has it.
    pub(crate) fn from_env() -> Self {
        match std::env::var("APXINF_QWEN3TTS_ATTN").as_deref() {
            Ok("naive") => AttnMode::Naive,
            _ => {
                if apxinf_cuda_new::FA2_DECODE {
                    AttnMode::Fa2
                } else {
                    AttnMode::Naive
                }
            }
        }
    }
}

/// One CUDA-graph-capturable decode step: copy the fixed-address step input
/// `ws.x` into the hidden buffer, run the 28 layers, codec-head logits +
/// greedy argmax into `ws.index`. No host synchronization, no allocation, no
/// H2D copy inside the step.
///
/// `position` (the cache row this step writes) is a host-side parameter used
/// only to seed the attention spec and its prepare-time metadata write; the
/// captured kernels never see it directly.
pub(crate) fn step_body(
    ctx: &Context,
    weights: &mut Weights,
    caches: &KvCaches,
    ws: &mut StepWorkspace,
    position: usize,
    attn: AttnMode,
) -> Result<()> {
    let kv_len = position + 1;
    // 构造期定下的开关快照（不可变）：capture 录的是当时走的那条分支。
    let switches = weights.switches();
    // Step input -> hidden[0] (fixed addresses on both sides).
    copy_cuda_to_cuda(ctx, &ws.x, &mut ws.hidden[0])
        .map_err(|e| Error::Other(format!("step input copy: {e}")))?;
    let mut cur = 0usize;

    // Layer 0's input norm runs once here; every later layer's input norm is
    // fused into the previous layer's post-MLP residual add, so `ws.normed` is
    // live at the top of each iteration.
    let iln0 = weights.get(ctx, "text.layers.0.input_layernorm.w")?;
    rms_norm_into(ctx, &ws.hidden[cur], &iln0, &mut ws.normed)?;

    for layer in 0..TXT_LAYERS {
        let p = format!("text.layers.{layer}");
        // Shallow clone sharing the current slot's storage; the add below
        // targets the other slot, so it stays a safe snapshot.
        let residual = ws.hidden[cur].clone();

        // Q/K/V projections (no bias). With the pack switch on: one gemm over
        // the packed weight, then the q | k | v column views of its single
        // output row. Off: the three projections into their own buffers, as
        // in the unfused build. The clones share storage, so the tensors
        // below address exactly what each path wrote.
        let (q, k, v) = if switches.qkv_pack {
            let qkv_w = weights.get(ctx, &format!("{p}.self_attn.qkv.w"))?;
            gemm_into(ctx, weights, &ws.normed, &qkv_w, &mut ws.qkv)?; // [1, 4096]
            (
                view_cols(&ws.qkv, 0, TXT_HIDDEN)?,
                view_cols(&ws.qkv, TXT_HIDDEN, TXT_KV_HEADS * TXT_HEAD_DIM)?,
                view_cols(
                    &ws.qkv,
                    TXT_HIDDEN + TXT_KV_HEADS * TXT_HEAD_DIM,
                    TXT_KV_HEADS * TXT_HEAD_DIM,
                )?,
            )
        } else {
            let qw = weights.get(ctx, &format!("{p}.self_attn.q.w"))?;
            let kw = weights.get(ctx, &format!("{p}.self_attn.k.w"))?;
            let vw = weights.get(ctx, &format!("{p}.self_attn.v.w"))?;
            gemm_into(ctx, weights, &ws.normed, &qw, &mut ws.q)?; // [1, 2048]
            gemm_into(ctx, weights, &ws.normed, &kw, &mut ws.k)?; // [1, 1024]
            gemm_into(ctx, weights, &ws.normed, &vw, &mut ws.v)?; // [1, 1024]
            (ws.q.clone(), ws.k.clone(), ws.v.clone())
        };

        // Per-head q_norm / k_norm. Fused with the full-width rope behind the
        // rope switch: one launch for q and k together with the pair switch
        // on, one launch per side otherwise. Both are plain-weight RMSNorm
        // over the flattened heads, then the same rope on the single new
        // position, read from the persistent position tensor; bit-identical
        // to the rms_norm_into + partial_rope pair they replace (same
        // 256-thread reduction, same bf16 round trip before the rope stage).
        // Either way the results land in the fixed `q_normed`/`k_normed`
        // buffers, so the captured graph's addresses stay valid.
        let q_flat = q.reshape(Shape::new(vec![TXT_HEADS, TXT_HEAD_DIM]))?;
        let k_flat = k.reshape(Shape::new(vec![TXT_KV_HEADS, TXT_HEAD_DIM]))?;
        let q_norm_w = weights.get(ctx, &format!("{p}.self_attn.q_norm.w"))?;
        let k_norm_w = weights.get(ctx, &format!("{p}.self_attn.k_norm.w"))?;
        let (q_heads, k_heads) = if switches.qk_norm_rope && switches.qk_rope_pair {
            ops::qk_norm_rope_pair(
                ctx,
                &q_flat,
                &k_flat,
                &q_norm_w,
                &k_norm_w,
                &mut ws.q_normed,
                &mut ws.k_normed,
                &ws.positions,
                TXT_HEADS,
                TXT_KV_HEADS,
                TXT_HEAD_DIM,
                TXT_HEAD_DIM,
                ROPE_THETA,
                RMS_EPS,
            )
            .map_err(|e| Error::Other(format!("layer {layer} qk norm+rope pair: {e}")))?;
            (
                ws.q_normed
                    .reshape(Shape::new(vec![1, TXT_HEADS, TXT_HEAD_DIM]))?,
                ws.k_normed
                    .reshape(Shape::new(vec![1, TXT_KV_HEADS, TXT_HEAD_DIM]))?,
            )
        } else if switches.qk_norm_rope {
            ops::qk_norm_rope(
                ctx,
                &q_flat,
                &q_norm_w,
                &mut ws.q_normed,
                &ws.positions,
                TXT_HEADS,
                TXT_HEAD_DIM,
                TXT_HEAD_DIM,
                ROPE_THETA,
                RMS_EPS,
            )
            .map_err(|e| Error::Other(format!("layer {layer} q norm+rope: {e}")))?;
            ops::qk_norm_rope(
                ctx,
                &k_flat,
                &k_norm_w,
                &mut ws.k_normed,
                &ws.positions,
                TXT_KV_HEADS,
                TXT_HEAD_DIM,
                TXT_HEAD_DIM,
                ROPE_THETA,
                RMS_EPS,
            )
            .map_err(|e| Error::Other(format!("layer {layer} k norm+rope: {e}")))?;
            (
                ws.q_normed
                    .reshape(Shape::new(vec![1, TXT_HEADS, TXT_HEAD_DIM]))?,
                ws.k_normed
                    .reshape(Shape::new(vec![1, TXT_KV_HEADS, TXT_HEAD_DIM]))?,
            )
        } else {
            rms_norm_into(ctx, &q_flat, &q_norm_w, &mut ws.q_normed)?;
            rms_norm_into(ctx, &k_flat, &k_norm_w, &mut ws.k_normed)?;
            let q_heads = ws
                .q_normed
                .reshape(Shape::new(vec![1, TXT_HEADS, TXT_HEAD_DIM]))?;
            let k_heads = ws
                .k_normed
                .reshape(Shape::new(vec![1, TXT_KV_HEADS, TXT_HEAD_DIM]))?;
            ops::partial_rope(ctx, &q_heads, &ws.positions, TXT_HEAD_DIM, ROPE_THETA)
                .map_err(|e| Error::Other(format!("layer {layer} q rope: {e}")))?;
            ops::partial_rope(ctx, &k_heads, &ws.positions, TXT_HEAD_DIM, ROPE_THETA)
                .map_err(|e| Error::Other(format!("layer {layer} k rope: {e}")))?;
            (q_heads, k_heads)
        };

        // K/V into the cache row `position`: the scatter kernel reads the
        // row index from device memory, so the captured launch is valid for
        // every later position too.
        let k_row = k_heads.reshape(Shape::new(vec![1, TXT_KV_HEADS * TXT_HEAD_DIM]))?;
        ops::cache_append_row(ctx, &k_row, &caches.keys[layer], &ws.positions)
            .map_err(|e| Error::Other(format!("layer {layer} k cache append: {e}")))?;
        ops::cache_append_row(ctx, &v, &caches.values[layer], &ws.positions)
            .map_err(|e| Error::Other(format!("layer {layer} v cache append: {e}")))?;

        // Attention over the full-capacity cache; the runtime length and
        // query position come from the fixed-address decode metadata, read
        // by the kernel during replay.
        let k_cache = caches.key_view(layer, 0, KV_CAPACITY)?;
        let v_cache = caches.value_view(layer, 0, KV_CAPACITY)?;
        let q_attn = q_heads.reshape(Shape::new(vec![1, 1, TXT_HEADS, TXT_HEAD_DIM]))?;
        {
            let mut out_heads =
                ws.attn_out
                    .reshape(Shape::new(vec![1, 1, TXT_HEADS, TXT_HEAD_DIM]))?;
            match attn {
                AttnMode::Fa2 => {
                    decode_attention_dynamic(
                        ctx,
                        &q_attn,
                        &k_cache,
                        &v_cache,
                        &out_heads,
                        &ws.attn_ws,
                        &ws.decode_meta,
                        1.0 / (TXT_HEAD_DIM as f32).sqrt(),
                    )
                    .map_err(|e| {
                        Error::Other(format!("layer {layer} fa2 decode attention: {e}"))
                    })?;
                }
                AttnMode::Naive => {
                    let mut args =
                        KvCacheAttentionArgs::new(&q_attn, &k_cache, &v_cache, &mut out_heads)
                            .with_decode_meta(&ws.decode_meta);
                    // Seeds the prepare traversal's metadata write; during
                    // capture the spec records capacity/0 and the kernel
                    // reads the live values instead.
                    args.valid_key_tokens = kv_len;
                    args.query_start = position;
                    ops::kv_cache_attention(ctx, args).map_err(|e| {
                        Error::Other(format!("layer {layer} kv attention (kv_len {kv_len}): {e}"))
                    })?;
                }
            }
        }
        let ow = weights.get(ctx, &format!("{p}.self_attn.o.w"))?;
        gemm_into(ctx, weights, &ws.attn_out, &ow, &mut ws.attn_proj)?;
        // Residual add into the other hidden slot, fused with the
        // post-attention norm that reads that slot back.
        let pln_w = weights.get(ctx, &format!("{p}.post_attention_layernorm.w"))?;
        residual_add_norm_into(
            ctx,
            &ws.attn_proj,
            &residual,
            &ws.hidden[(cur + 1) % 2],
            &pln_w,
            &mut ws.normed2,
        )?;
        cur = (cur + 1) % 2;

        // MLP: fused gate+up -> SwiGLU -> down.
        let residual2 = ws.hidden[cur].clone();
        let guw = weights.get(ctx, &format!("{p}.mlp.gate_up.w"))?;
        let dw = weights.get(ctx, &format!("{p}.mlp.down.w"))?;
        gemm_into(ctx, weights, &ws.normed2, &guw, &mut ws.fused)?; // [1, 12288]
        ops::swiglu_into(ctx, &ws.fused, &ws.inner)
            .map_err(|e| Error::Other(format!("layer {layer} swiglu: {e}")))?;
        gemm_into(ctx, weights, &ws.inner, &dw, &mut ws.outer)?;
        if layer + 1 < TXT_LAYERS {
            let next_iln =
                weights.get(ctx, &format!("text.layers.{}.input_layernorm.w", layer + 1))?;
            residual_add_norm_into(
                ctx,
                &ws.outer,
                &residual2,
                &ws.hidden[(cur + 1) % 2],
                &next_iln,
                &mut ws.normed,
            )?;
        } else {
            add_into(ctx, &residual2, &ws.outer, &mut ws.hidden[(cur + 1) % 2])?;
        }
        cur = (cur + 1) % 2;
    }

    let norm_w = weights.get(ctx, "text.norm.w")?;
    rms_norm_into(ctx, &ws.hidden[cur], &norm_w, &mut ws.final_norm)?;
    // Codec head logits + argmax into the workspace buffers.
    let last = view_rows(&ws.final_norm, 0, 1, TXT_HIDDEN)?;
    let codec_head = weights.get(ctx, "codec.head.w")?; // [TXT_HIDDEN, CODEC_VOCAB]
    gemm_into(ctx, weights, &last, &codec_head, &mut ws.logits)?;
    ops::argmax(ctx, ArgmaxArgs::new(&ws.logits, &ws.index))
        .map_err(|e| Error::Other(format!("argmax: {e}")))?;
    Ok(())
}

/// Persistent decode state owned by the model and shared across runs: the
/// full-capacity KV caches, the fixed-address step workspace, the persistent
/// prefill workspace (built lazily per embeds length), and (captured once,
/// lazily) the decode graph.
///
/// Persisting them is what makes the whole scheme sound (same reasoning as
/// qwen3-asr):
///
/// * the captured graph addresses caches/workspace/weight tensors directly,
///   so they must live as long as the model — re-allocating per run would
///   invalidate every captured pointer;
/// * the relaxed session's execution cache is keyed on binding addresses, so
///   fixed workspace/cache addresses make the keys recur between runs (fresh
///   per-run allocations re-prepare a whole new set of native executions
///   each run and leak their cuBLASLt workspaces — ~5 GiB per call on orin
///   in the qwen3-asr measurements);
/// * capture runs once, not per run, so its prepare cost is paid on the
///   first decode step only.
///
/// The graph itself is prefill-length-agnostic: the cache row to write and
/// the attention length come from device-side values, so one capture serves
/// every run (bounded by `KV_CAPACITY`).
pub(crate) struct DecodeState {
    /// Full-capacity KV caches; prefill rewrites rows `[0, T)` each run
    /// (rows above `T` are stale but never read).
    pub(crate) caches: KvCaches,
    /// Fixed-address decode intermediates, also used by the eager path.
    pub(crate) ws: StepWorkspace,
    /// prefill（m=T）持久工作区：与 `ws` 同一动机——固定中间量地址免
    /// cudaMalloc、且让 relaxed session 的执行缓存跨运行命中。按 embeds
    /// 长度 T 签名惰性建立/重建（prefill 入口判断），挂在模型级状态里
    /// 跨运行复用。
    pub(crate) prefill_ws: Option<PrefillWorkspace>,
    pub(crate) graph: Option<DecodeGraph>,
    /// Attention path baked into the next capture.
    pub(crate) attn: AttnMode,
}

impl DecodeState {
    pub(crate) fn alloc(ctx: &Context) -> Result<Self> {
        Ok(Self {
            caches: KvCaches::alloc(ctx)?,
            ws: StepWorkspace::alloc(ctx)?,
            prefill_ws: None,
            graph: None,
            attn: AttnMode::from_env(),
        })
    }
}

/// The captured decode step. `ws`, the KV caches and the weight tensors are
/// owned by the caller and must outlive this object (the graph's captured
/// nodes address them directly); the model's `DecodeState` guarantees that.
pub(crate) struct DecodeGraph {
    phase: PreparedPhase,
}

impl DecodeGraph {
    /// Capture the decode step writing cache row `first_position`. The
    /// caller has already published the step input in `ws.x`; this function
    /// publishes the position and decode metadata itself, mirroring the
    /// qwen3-asr capture (which calls `ws.set_token` + `ws.set_position`
    /// internally before prepare). The prepare traversal runs that step for
    /// real — preparing every native execution at the workspace's fixed
    /// addresses and leaving the step's greedy argmax in `ws.index` — and
    /// the capture traversal records the identical launches.
    pub(crate) fn capture(
        ctx: &Context,
        weights: &mut Weights,
        caches: &KvCaches,
        ws: &mut StepWorkspace,
        first_position: usize,
        attn: AttnMode,
    ) -> Result<Self> {
        if first_position + 1 > KV_CAPACITY {
            return Err(Error::Other(format!(
                "kv cache overflow: {} rows exceed capacity {KV_CAPACITY}",
                first_position + 1
            )));
        }
        // Prepare 是真实执行：RoPE 读 ws.positions、cache_append_row 的行
        // 号也读它，必须先发布；decode_meta 同步更新（qwen3-asr 的 prepare
        // 侧元数据靠 step_body 里 args.valid_key_tokens/query_start 播种，
        // 这里显式 update 到设备内存，两条路都正确）。
        ws.set_position(ctx, first_position)?;
        ws.decode_meta
            .update(first_position + 1, first_position)
            .map_err(|e| Error::Other(format!("decode meta update: {e}")))?;
        let session = ExecutionSession::with_capacity(PHASE_WORKSPACE_BYTES, ctx.device_id())?;
        let phase = PreparedPhase::prepare_and_capture(ctx, session, || {
            step_body(ctx, weights, caches, ws, first_position, attn)
        })?;
        if std::env::var("APXINF_QWEN3TTS_TIMING").is_ok() {
            let nodes = phase.node_count().unwrap_or(0);
            eprintln!(
                "[qwen3-tts] decode graph captured: {nodes} nodes, workspace {}/{} bytes",
                phase.workspace_used(),
                phase.workspace_capacity()
            );
        }
        Ok(Self { phase })
    }

    /// Replay one decode step at cache row `position`; greedy code back on
    /// the host. The caller has already published the step input in `ws.x`.
    ///
    /// The metadata update is safe against the previous replay: `step` is
    /// only ever called after the previous step's `id_to_host` synchronized
    /// the stream.
    pub(crate) fn step(
        &self,
        ctx: &Context,
        ws: &mut StepWorkspace,
        position: usize,
    ) -> Result<i32> {
        self.replay_at(ctx, ws, position)?;
        id_to_host(ctx, &ws.index)
    }

    pub(crate) fn replay_at(
        &self,
        ctx: &Context,
        ws: &mut StepWorkspace,
        position: usize,
    ) -> Result<()> {
        // set_position waits on the context stream before returning. Earlier
        // replays must finish reading the mapped metadata before it is changed.
        ws.set_position(ctx, position)?;
        ws.decode_meta
            .update(position + 1, position)
            .map_err(|e| Error::Other(format!("decode meta update: {e}")))?;
        self.phase.replay()
    }
}
