//! Qwen3-TTS talker text decoder (Qwen3 dense, 28 layers) with explicit KV
//! cache, BF16 on apxinf-cuda-new.
//!
//! Layout facts (checkpoint-validated): hidden 2048, GQA 16 q / 8 kv heads,
//! head_dim 128 (full-width rope, theta 1e6), MLP 2048->12288 fused
//! gate+up -> SwiGLU -> 6144 -> 2048, no attention or MLP bias, per-head
//! q_norm/k_norm RMSNorm before rope. Inputs are external embeddings: prefill
//! takes `inputs_embeds [T, TXT_HIDDEN]`, one decode step takes the
//! fixed-address `x [1, TXT_HIDDEN]` buffer. The output head is the codec
//! head `[TXT_HIDDEN, CODEC_VOCAB]` (the talker has no 151936-token text
//! lm_head).

use apxinf_core::{DType, Error, Result, Shape, Tensor};
use apxinf_cuda_new::ops::{
    self, ArgmaxArgs, AttentionArgs, GemmArgs, KvCacheDecodeMeta, NormArgs,
};
use apxinf_cuda_new::transfers::copy_cuda_to_cuda;
use apxinf_cuda_new::{CudaBuffer, CudaContext as Context};
use half::bf16;

use super::config::*;
use super::weights::{Weights, DTYPE};

fn alloc(ctx: &Context, dims: &[usize]) -> Result<Tensor> {
    ctx.allocate_output(Shape::new(dims.to_vec()), DTYPE)
}

/// Gemm without bias, into a caller-provided output buffer. Reused outputs
/// keep the a/output addresses step-invariant so the Execution cache hits;
/// the buffer is assumed pre-shaped `[M, N]` by the caller.
pub(crate) fn gemm_into(ctx: &Context, a: &Tensor, b: &Tensor, out: &mut Tensor) -> Result<()> {
    let a_dims = a.shape().dims().to_vec();
    let b_dims = b.shape().dims().to_vec();
    if a_dims.len() != 2 || b_dims.len() != 2 || a_dims[1] != b_dims[0] {
        return Err(Error::Other(format!(
            "qwen3-tts text gemm shape mismatch: a={a_dims:?} b={b_dims:?}"
        )));
    }
    if a_dims[0] == 2 && row_gemv_rows2_enabled(a, b, out) && super::w8::find(b).is_none() {
        if ops::gemv_stream_pair(ctx, b, a, out, 1.0).is_ok() {
            return Ok(());
        }
    }
    if row_gemv_enabled(a, b, out) {
        if let Some((weight, scale)) = super::w8::find(b) {
            ops::gemv_stream_quantized(ctx, &weight, &scale, a, out, 1.0).map_err(|e| {
                Error::Other(format!("text int8 gemv a={a_dims:?} b={b_dims:?}: {e}"))
            })?;
            return Ok(());
        }
        ops::gemv_stream(ctx, b, a, out, 1.0)
            .map_err(|e| Error::Other(format!("text gemv a={a_dims:?} b={b_dims:?}: {e}")))?;
        return Ok(());
    }
    ops::gemm(ctx, GemmArgs::new(a, b, out))
        .map_err(|e| Error::Other(format!("text gemm a={a_dims:?} b={b_dims:?}: {e}")))?;
    Ok(())
}

/// Single-row decode projections take the streaming GEMV instead of a
/// provider GEMM: same weight layout, no repack, and the K reduction is
/// summed in a fixed warp order so the result does not depend on scheduling.
/// Shapes the kernel does not tile exactly stay on the provider.
fn row_gemv_enabled(a: &Tensor, b: &Tensor, out: &Tensor) -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ENABLED.get_or_init(|| {
        std::env::var("APXINF_QWEN3TTS_GEMV")
            .map(|v| v == "1")
            .unwrap_or(true)
    }) {
        return false;
    }
    let a_dims = a.shape().dims();
    let b_dims = b.shape().dims();
    if a_dims.first() != Some(&1) || b_dims.len() != 2 || b_dims[0] % 32 != 0 || b_dims[1] % 64 != 0
    {
        return false;
    }
    [a, b, out]
        .iter()
        .all(|t| t.dtype() == apxinf_core::DType::BF16)
}

/// Two-row decode projections (the code predictor's prefix) take the paired
/// streaming GEMV: the weight vector is read once for both rows, which a
/// provider GEMM at M=2 cannot do. Shapes the kernel does not tile exactly
/// stay on the provider.
fn row_gemv_rows2_enabled(a: &Tensor, b: &Tensor, out: &Tensor) -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ENABLED.get_or_init(|| {
        let on = |name: &str| std::env::var(name).map(|v| v != "0").unwrap_or(true);
        on("APXINF_QWEN3TTS_GEMV")
            && std::env::var("APXINF_TTS_GEMV_ROWS2")
                .map(|v| v != "0")
                .unwrap_or(false)
    }) {
        return false;
    }
    let a_dims = a.shape().dims();
    let b_dims = b.shape().dims();
    if a_dims.first() != Some(&2) || b_dims.len() != 2 || b_dims[0] % 32 != 0 || b_dims[1] % 64 != 0
    {
        return false;
    }
    [a, b, out]
        .iter()
        .all(|t| t.dtype() == apxinf_core::DType::BF16)
}

/// RMSNorm into a caller-provided output buffer (same shape as `input`).
/// See [`gemm_into`] for why the output is reused.
pub(crate) fn rms_norm_into(
    ctx: &Context,
    input: &Tensor,
    weight: &Tensor,
    out: &mut Tensor,
) -> Result<()> {
    let dims = input.shape().dims().to_vec();
    ops::norm::norm(ctx, NormArgs::rms(input, weight, out, RMS_EPS))
        .map_err(|e| Error::Other(format!("rms_norm in={dims:?}: {e}")))?;
    Ok(())
}

/// Residual add fused with the RMSNorm that consumes it: `sum = delta +
/// residual` is materialised in `sum`, `out` holds `rms_norm(sum, weight)`.
/// One launch where `add_into` + `rms_norm_into` took two, with the same
/// numerics: the add rounds to bf16 first and the norm reduces that rounded
/// value, exactly what the fused kernel does.
pub(crate) fn residual_add_norm_into(
    ctx: &Context,
    delta: &Tensor,
    residual: &Tensor,
    sum: &Tensor,
    weight: &Tensor,
    out: &mut Tensor,
) -> Result<()> {
    let dims = residual.shape().dims().to_vec();
    ops::fused_add_norm(
        ctx,
        ops::FusedAddNormArgs {
            input: delta,
            bias: None,
            residual,
            gate: None,
            hidden: sum,
            normalized: Some(&*out),
            kind: ops::NormKind::Rms,
            affine: ops::Affine::Weight {
                weight,
                bias: None,
                offset: false,
            },
            quantized: None,
            numerics: ops::NormNumerics::Flexible,
            bias_order: ops::BiasOrder::SingleRound,
            eps: RMS_EPS,
        },
    )
    .map_err(|e| Error::Other(format!("residual add + rms_norm in={dims:?}: {e}")))?;
    Ok(())
}

/// Device I32 `[1]` -> host value.
pub(crate) fn id_to_host(ctx: &Context, tensor: &Tensor) -> Result<i32> {
    let _ = ctx;
    apxinf_cuda_new::transfers::synchronize_device()
        .map_err(|e| Error::Other(format!("id read sync: {e}")))?;
    let buffer = CudaBuffer::from_tensor(tensor).map_err(Error::Cuda)?;
    let mut bytes = [0u8; 4];
    buffer
        .copy_to_host(&mut bytes)
        .map_err(|e| Error::Other(format!("id read: {e}")))?;
    Ok(i32::from_le_bytes(bytes))
}

/// Elementwise `a + b` into a caller-provided output buffer. The same aliasing
/// discipline as the fresh-alloc form applies: the output must never share
/// storage with either input — in the workspaces the target is always the
/// *other* rotating hidden slot, distinct from the residual (the current slot,
/// held via a shallow clone) and from the projected activation (its own
/// workspace buffer).
pub(crate) fn add_into(ctx: &Context, a: &Tensor, b: &Tensor, out: &mut Tensor) -> Result<()> {
    let dims = a.shape().dims().to_vec();
    if dims != b.shape().dims() {
        return Err(Error::Other(format!(
            "text add shape mismatch {dims:?} vs {:?}",
            b.shape().dims()
        )));
    }
    ops::elementwise::add(ctx, a, b, out).map_err(|e| Error::Other(format!("text add: {e}")))?;
    Ok(())
}

/// Deep copy (fresh device allocation) — `Tensor::clone` shares storage, so
/// stage captures of tensors mutated in place later must be deep. The
/// persistent prefill workspace rewrites every buffer in place, so all stage
/// captures taken from it go through here.
pub(crate) fn deep_clone(ctx: &Context, tensor: &Tensor) -> Result<Tensor> {
    let dims = tensor.shape().dims().to_vec();
    let out = alloc(ctx, &dims)?;
    copy_cuda_to_cuda(ctx, tensor, &out).map_err(|e| Error::Other(format!("deep_clone: {e}")))?;
    Ok(out)
}

/// Row-range view `[count, cols]` of a contiguous BF16 `[rows, cols]` tensor.
pub(crate) fn view_rows(
    tensor: &Tensor,
    start: usize,
    count: usize,
    cols: usize,
) -> Result<Tensor> {
    let buffer = CudaBuffer::from_tensor(tensor).map_err(Error::Cuda)?;
    let view = buffer
        .view(start * cols * 2, count * cols * 2)
        .map_err(|e| Error::Other(format!("decoder view_rows: {e}")))?;
    view.as_tensor(Shape::new(vec![count, cols]), DTYPE)
        .map_err(|e| Error::Other(format!("decoder view_rows as_tensor: {e}")))
}

/// Column-range view `[1, count]` of a contiguous BF16 `[1, cols]` tensor,
/// starting at element `start`. Byte-offset based, so the result aliases the
/// source storage and must stay ≥16 B aligned (`start * 2`).
pub(crate) fn view_cols(tensor: &Tensor, start: usize, count: usize) -> Result<Tensor> {
    let buffer = CudaBuffer::from_tensor(tensor).map_err(Error::Cuda)?;
    let view = buffer
        .view(start * 2, count * 2)
        .map_err(|e| Error::Other(format!("decoder view_cols: {e}")))?;
    view.as_tensor(Shape::new(vec![1, count]), DTYPE)
        .map_err(|e| Error::Other(format!("decoder view_cols as_tensor: {e}")))
}

/// Per-layer KV cache rows `[KV_CAPACITY, kv_heads * head_dim]`.
pub struct KvCaches {
    pub(crate) keys: Vec<Tensor>,
    pub(crate) values: Vec<Tensor>,
}

impl KvCaches {
    pub fn alloc(ctx: &Context) -> Result<Self> {
        let mut keys = Vec::with_capacity(TXT_LAYERS);
        let mut values = Vec::with_capacity(TXT_LAYERS);
        for _ in 0..TXT_LAYERS {
            keys.push(alloc(ctx, &[KV_CAPACITY, TXT_KV_HEADS * TXT_HEAD_DIM])?);
            values.push(alloc(ctx, &[KV_CAPACITY, TXT_KV_HEADS * TXT_HEAD_DIM])?);
        }
        Ok(Self { keys, values })
    }

    /// `[1, len, kv_heads, head_dim]` view of rows `[start, start+len)`.
    fn view(&self, tensor: &Tensor, start: usize, len: usize) -> Result<Tensor> {
        let rows = view_rows(tensor, start, len, TXT_KV_HEADS * TXT_HEAD_DIM)?;
        rows.reshape(Shape::new(vec![1, len, TXT_KV_HEADS, TXT_HEAD_DIM]))
    }

    pub(crate) fn key_view(&self, layer: usize, start: usize, len: usize) -> Result<Tensor> {
        self.view(&self.keys[layer], start, len)
    }

    pub(crate) fn value_view(&self, layer: usize, start: usize, len: usize) -> Result<Tensor> {
        self.view(&self.values[layer], start, len)
    }
}

/// Persistent per-step scratch buffers for the decode (m=1) path.
///
/// Decode runs every operator once per step, and the Execution cache keys
/// native prepares on the bare addresses of the spec's a/b/output tensors.
/// Freshly allocated intermediates churn those addresses every step, so the
/// cache misses and each of the 28 layers x 7 gemms re-prepares — the
/// dominant decode cost. These buffers are allocated once and written in
/// place every step, making the a/output addresses step-invariant; address
/// reproducibility is precisely what makes the cache hit.
///
/// `hidden` is a rotating double buffer. Each residual is a shallow clone
/// sharing the current slot's storage, and the residual add writes the
/// *other* slot — so the add output never aliases either of its inputs
/// (see the `add_into` discipline above), and every layer hands the next
/// layer a stable hidden address too.
///
/// `x` is the step input (the next frame's embedding sum), a fixed-address
/// buffer the caller rewrites between steps — the graph-shaped contract
/// keeps every position-dependent value on the device side.
pub(crate) struct StepWorkspace {
    /// Step input `[1, TXT_HIDDEN]`, fixed address; the caller (later the
    /// embedding-assembly kernel) rewrites its contents between steps.
    pub(crate) x: Tensor,
    /// Rotating hidden double buffer; residual = hidden[cur] shares storage.
    pub(crate) hidden: [Tensor; 2],
    /// input_layernorm output `[1, TXT_HIDDEN]` (a of the q/k/v gemms).
    pub(crate) normed: Tensor,
    /// q projection output `[1, TXT_HIDDEN]` (per-head norm + rope run on
    /// `q_normed` downstream; this buffer itself is never mutated).
    pub(crate) q: Tensor,
    /// k projection output `[1, TXT_KV_HEADS * TXT_HEAD_DIM]`.
    pub(crate) k: Tensor,
    /// v projection output `[1, TXT_KV_HEADS * TXT_HEAD_DIM]`; a distinct
    /// buffer from `k` because both are live simultaneously (cache write).
    pub(crate) v: Tensor,
    /// Packed q/k/v projection output `[1, TXT_HIDDEN + 2 * kv]`, the
    /// single-gemm alternative to `q | k | v` when `APXINF_TTS_QKV_PACK` is
    /// on: the contiguous `q`, `k`, `v` column ranges are read back as views
    /// (per-head norm + rope run on the q/k ranges downstream; the buffer
    /// itself is never mutated). Allocated unconditionally — the switch only
    /// chooses which path writes it — but `alloc` requests it *after* every
    /// other buffer, so allocating it cannot shift the
    /// addresses the all-off arm shares with the unfused build (a shift would
    /// change gemm `alignment_class` and with it the tuned recipe keys).
    pub(crate) qkv: Tensor,
    /// q after per-head norm `[TXT_HEADS, TXT_HEAD_DIM]` — a fixed buffer so
    /// its address is step-stable for the captured decode graph.
    pub(crate) q_normed: Tensor,
    /// k after per-head norm `[TXT_KV_HEADS, TXT_HEAD_DIM]` (same reason).
    pub(crate) k_normed: Tensor,
    /// Attention output `[1, TXT_HIDDEN]` (a of the o gemm).
    pub(crate) attn_out: Tensor,
    /// o projection output `[1, TXT_HIDDEN]`.
    pub(crate) attn_proj: Tensor,
    /// post_attention_layernorm output `[1, TXT_HIDDEN]` (a of gate_up).
    pub(crate) normed2: Tensor,
    /// gate_up output `[1, 2 * TXT_INTER]`.
    pub(crate) fused: Tensor,
    /// swiglu output `[1, TXT_INTER]` (a of the down gemm).
    pub(crate) inner: Tensor,
    /// down projection output `[1, TXT_HIDDEN]`.
    pub(crate) outer: Tensor,
    /// Final norm output `[1, TXT_HIDDEN]` (a of the codec head gemm).
    pub(crate) final_norm: Tensor,
    /// Codec logits `[1, CODEC_VOCAB]`.
    pub(crate) logits: Tensor,
    /// Argmax index `[1]`, DType::I32.
    pub(crate) index: Tensor,
    /// Current position `[1]` I32, persistent device tensor. Read by the
    /// RoPE kernels and by the KV-cache row scatter at kernel runtime.
    pub(crate) positions: Tensor,
    /// Fixed-address decode metadata: the attention kernels read the runtime
    /// KV length and query position from it during graph replay.
    pub(crate) decode_meta: KvCacheDecodeMeta,
    /// FA2 dynamic-decode scratch (F32). The 41344-byte requirement is
    /// rounded up to a 256-byte boundary (41472) so the arena entry shares
    /// no cacheline with its neighbours.
    pub(crate) attn_ws: Tensor,
}

impl StepWorkspace {
    pub fn alloc(ctx: &Context) -> Result<Self> {
        let kv = TXT_KV_HEADS * TXT_HEAD_DIM;
        let attn_ws_elems =
            apxinf_cuda_new::ops::decode_attention_dynamic_workspace_bytes().div_ceil(256) * 256
                / 4;
        Ok(Self {
            x: alloc(ctx, &[1, TXT_HIDDEN])?,
            hidden: [alloc(ctx, &[1, TXT_HIDDEN])?, alloc(ctx, &[1, TXT_HIDDEN])?],
            normed: alloc(ctx, &[1, TXT_HIDDEN])?,
            q: alloc(ctx, &[1, TXT_HIDDEN])?,
            k: alloc(ctx, &[1, kv])?,
            v: alloc(ctx, &[1, kv])?,
            q_normed: alloc(ctx, &[TXT_HEADS, TXT_HEAD_DIM])?,
            k_normed: alloc(ctx, &[TXT_KV_HEADS, TXT_HEAD_DIM])?,
            attn_out: alloc(ctx, &[1, TXT_HIDDEN])?,
            attn_proj: alloc(ctx, &[1, TXT_HIDDEN])?,
            normed2: alloc(ctx, &[1, TXT_HIDDEN])?,
            fused: alloc(ctx, &[1, 2 * TXT_INTER])?,
            inner: alloc(ctx, &[1, TXT_INTER])?,
            outer: alloc(ctx, &[1, TXT_HIDDEN])?,
            final_norm: alloc(ctx, &[1, TXT_HIDDEN])?,
            logits: alloc(ctx, &[1, CODEC_VOCAB])?,
            // I32, unlike every other buffer (BF16): `alloc` pins DTYPE.
            index: ctx.allocate_output(Shape::new(vec![1]), DType::I32)?,
            positions: ctx.allocate_output(Shape::new(vec![1]), DType::I32)?,
            decode_meta: KvCacheDecodeMeta::new(ctx.device_id(), KV_CAPACITY)
                .map_err(|e| Error::Other(format!("decode meta alloc: {e}")))?,
            attn_ws: ctx.allocate_output(Shape::new(vec![attn_ws_elems]), DType::F32)?,
            // Last on purpose: an extra allocation appended at the end cannot
            // move any buffer the unfused path already used.
            qkv: alloc(ctx, &[1, TXT_HIDDEN + 2 * kv])?,
        })
    }

    /// Rewrite the step-input buffer from the host (synchronous H2D; called
    /// between graph replays / eager steps, never during capture).
    pub(crate) fn set_x(&mut self, ctx: &Context, x: &[bf16]) -> Result<()> {
        if x.len() != TXT_HIDDEN {
            return Err(Error::Other(format!(
                "x len {} does not match hidden size {TXT_HIDDEN}",
                x.len()
            )));
        }
        let bytes: Vec<u8> = x.iter().flat_map(|v| v.to_le_bytes()).collect();
        let buffer = CudaBuffer::from_tensor(&self.x).map_err(Error::Cuda)?;
        buffer
            .copy_from_host_on(&bytes, ctx.stream())
            .map_err(|e| Error::Other(format!("x upload: {e}")))?;
        Ok(())
    }

    /// Rewrite the persistent position tensor from the host (same contract).
    pub(crate) fn set_position(&mut self, ctx: &Context, position: usize) -> Result<()> {
        let buffer = CudaBuffer::from_tensor(&self.positions).map_err(Error::Cuda)?;
        buffer
            .copy_from_host_on(&(position as i32).to_le_bytes(), ctx.stream())
            .map_err(|e| Error::Other(format!("position upload: {e}")))?;
        Ok(())
    }
}

/// Prefill (m=T) path's persistent workspace.
///
/// All intermediates are written into persistent buffers (fixed addresses):
/// fresh allocations would churn the relaxed ExecutionSession's execution
/// cache (keyed on the bare a/b/out addresses) and re-prepare every gemm per
/// transcription. Shapes are keyed on the embeds length T; the caller drops
/// and rebuilds the workspace when T changes.
///
/// `hidden` is a rotating double buffer with the same discipline as
/// [`StepWorkspace`]: residuals shallow-clone the current slot, the add
/// writes the other slot. `hidden[0]` doubles as the prefill input buffer
/// (`inputs_embeds` is copied into it before the layers run).
pub(crate) struct PrefillWorkspace {
    /// Shape signature: embeds length T.
    pub(crate) tokens: usize,
    /// Rotating hidden double buffer `[T, TXT_HIDDEN]`.
    pub(crate) hidden: [Tensor; 2],
    /// input_layernorm output `[T, TXT_HIDDEN]` (q/k/v gemm's a).
    pub(crate) normed: Tensor,
    /// q projection output `[T, TXT_HIDDEN]`.
    pub(crate) q: Tensor,
    /// k projection output `[T, TXT_KV_HEADS * TXT_HEAD_DIM]`.
    pub(crate) k: Tensor,
    /// v projection output `[T, TXT_KV_HEADS * TXT_HEAD_DIM]`; a distinct
    /// buffer from `k` because both are live simultaneously (cache write).
    pub(crate) v: Tensor,
    /// q per-head norm output `[T * TXT_HEADS, TXT_HEAD_DIM]` (rank-2; the
    /// `[T, H, D]` layout is reshaped into views at the use sites).
    pub(crate) q_normed: Tensor,
    /// k per-head norm output `[T * TXT_KV_HEADS, TXT_HEAD_DIM]`.
    pub(crate) k_normed: Tensor,
    /// attention output `[T, TXT_HIDDEN]` (o projection's a).
    pub(crate) attn_out: Tensor,
    /// o projection output `[T, TXT_HIDDEN]`.
    pub(crate) attn_proj: Tensor,
    /// post_attention_layernorm output `[T, TXT_HIDDEN]` (gate_up's a).
    pub(crate) normed2: Tensor,
    /// gate_up fused output `[T, 2 * TXT_INTER]`.
    pub(crate) fused: Tensor,
    /// SwiGLU output `[T, TXT_INTER]` (down projection's a).
    pub(crate) inner: Tensor,
    /// down projection output `[T, TXT_HIDDEN]`.
    pub(crate) outer: Tensor,
    /// final norm output `[T, TXT_HIDDEN]` (the codec head reads the last
    /// row view).
    pub(crate) final_norm: Tensor,
    /// codec logits `[1, CODEC_VOCAB]` (prefill only scores the last row).
    pub(crate) logits: Tensor,
    /// argmax output `[1]` I32.
    pub(crate) index: Tensor,
    /// positions `[T]` I32: persistent device buffer, RoPE reads it; the
    /// entry rewrites it as `[kv_offset, kv_offset+T)`.
    pub(crate) positions: Tensor,
}

impl PrefillWorkspace {
    pub fn alloc(ctx: &Context, tokens: usize) -> Result<Self> {
        let kv = TXT_KV_HEADS * TXT_HEAD_DIM;
        Ok(Self {
            tokens,
            hidden: [
                alloc(ctx, &[tokens, TXT_HIDDEN])?,
                alloc(ctx, &[tokens, TXT_HIDDEN])?,
            ],
            normed: alloc(ctx, &[tokens, TXT_HIDDEN])?,
            q: alloc(ctx, &[tokens, TXT_HIDDEN])?,
            k: alloc(ctx, &[tokens, kv])?,
            v: alloc(ctx, &[tokens, kv])?,
            q_normed: alloc(ctx, &[tokens * TXT_HEADS, TXT_HEAD_DIM])?,
            k_normed: alloc(ctx, &[tokens * TXT_KV_HEADS, TXT_HEAD_DIM])?,
            attn_out: alloc(ctx, &[tokens, TXT_HIDDEN])?,
            attn_proj: alloc(ctx, &[tokens, TXT_HIDDEN])?,
            normed2: alloc(ctx, &[tokens, TXT_HIDDEN])?,
            fused: alloc(ctx, &[tokens, 2 * TXT_INTER])?,
            inner: alloc(ctx, &[tokens, TXT_INTER])?,
            outer: alloc(ctx, &[tokens, TXT_HIDDEN])?,
            final_norm: alloc(ctx, &[tokens, TXT_HIDDEN])?,
            logits: alloc(ctx, &[1, CODEC_VOCAB])?,
            // I32（`alloc` 钉死 BF16）。
            index: ctx.allocate_output(Shape::new(vec![1]), DType::I32)?,
            positions: ctx.allocate_output(Shape::new(vec![tokens]), DType::I32)?,
        })
    }

    /// host 重写 positions 缓冲为 `[kv_offset, kv_offset + tokens)`。
    pub(crate) fn set_positions(&mut self, kv_offset: usize, tokens: usize) -> Result<()> {
        if tokens != self.tokens {
            return Err(Error::Other(format!(
                "prefill positions len {tokens} does not match workspace signature {}",
                self.tokens
            )));
        }
        let values: Vec<i32> = (kv_offset as i32..(kv_offset + tokens) as i32).collect();
        let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        let buffer = CudaBuffer::from_tensor(&self.positions).map_err(Error::Cuda)?;
        buffer
            .copy_from_host(&bytes)
            .map_err(|e| Error::Other(format!("prefill positions upload: {e}")))?;
        Ok(())
    }
}

/// Intermediate tensors captured for parity/debug runs. Captures go through
/// [`deep_clone`]: the prefill workspace buffers are rewritten in place by
/// later layers and later runs, so shallow clones would follow along.
pub struct DecoderStages {
    /// Hidden after each transformer layer, `[T, TXT_HIDDEN]`, layer-major.
    pub layers: Vec<Tensor>,
    /// Final-norm output, `[T, TXT_HIDDEN]`.
    pub final_norm: Option<Tensor>,
    /// Codec-head logits of the last prefill row, `[1, CODEC_VOCAB]`.
    pub logits: Option<Tensor>,
}

impl DecoderStages {
    pub fn new() -> Self {
        Self {
            layers: Vec::new(),
            final_norm: None,
            logits: None,
        }
    }
}

impl Default for DecoderStages {
    fn default() -> Self {
        Self::new()
    }
}

/// Stateless Qwen3 talker decoder; all mutable state lives in [`KvCaches`]
/// （prefill 中间量状态在调用方传入的 [`PrefillWorkspace`] 里）。
pub struct Decoder;

impl Decoder {
    pub fn new() -> Self {
        Self
    }

    /// Prefill external `inputs_embeds` `[T, TXT_HIDDEN]` (BF16, on device):
    /// copied into the workspace's hidden buffer, the 28 layers run with a
    /// causal mask, and the last row's codec-head logits are argmaxed.
    /// Returns the first greedily-selected codec code.
    ///
    /// 所有中间量写入 `prefill_ws` 的持久缓冲——稳态（等长 embeds）下逐次
    /// cudaMalloc 趋近 0，绑定地址在 relaxed session 的执行缓存里复现；
    /// 签名（T）不匹配时 drop 重建。KV cache 写入逻辑不变。
    pub(crate) fn prefill(
        &self,
        ctx: &Context,
        weights: &mut Weights,
        caches: &mut KvCaches,
        prefill_ws: &mut Option<PrefillWorkspace>,
        inputs_embeds: &Tensor,
        mut stages: Option<&mut DecoderStages>,
    ) -> Result<i32> {
        let dims = inputs_embeds.shape().dims().to_vec();
        if dims.len() != 2 || dims[1] != TXT_HIDDEN {
            return Err(Error::Other(format!(
                "inputs_embeds shape {dims:?}, expected [T, {TXT_HIDDEN}]"
            )));
        }
        let tokens = dims[0];
        if tokens + 1 > KV_CAPACITY {
            return Err(Error::Other(format!(
                "kv cache overflow: prefill {tokens} rows exceed capacity {KV_CAPACITY}"
            )));
        }

        // 形状签名（embeds 长度 T）不匹配 → drop 重建；稳态等长则零重建、
        // 地址不变。
        if prefill_ws.as_ref().map_or(true, |w| w.tokens != tokens) {
            *prefill_ws = Some(PrefillWorkspace::alloc(ctx, tokens)?);
        }
        let ws = prefill_ws.as_mut().expect("allocated above");

        let dest = view_rows(&ws.hidden[0], 0, tokens, TXT_HIDDEN)?;
        copy_cuda_to_cuda(ctx, inputs_embeds, &dest)
            .map_err(|e| Error::Other(format!("inputs_embeds copy: {e}")))?;

        self.layers_staged(ctx, weights, caches, ws, 0, true, stages.as_deref_mut())?;
        // 末行 codec-head logits → argmax，全部写持久缓冲。
        let first = self.codec_logits_argmax_into(
            ctx,
            weights,
            &ws.final_norm,
            tokens - 1,
            &mut ws.logits,
            &ws.index,
        )?;
        if let Some(st) = stages.as_deref_mut() {
            st.logits = Some(deep_clone(ctx, &ws.logits)?);
        }
        Ok(first)
    }

    /// Run the 28 transformer layers over the persistent prefill workspace.
    /// `kv_offset` is the cache row the new tokens start at; `causal` selects
    /// the prefill attention mask. 入口把 `ws.positions` 重写为
    /// `[kv_offset, kv_offset + T)`；hidden 在 `ws.hidden` 双缓冲里轮转
    /// （纪律同 [`StepWorkspace`]）。KV cache 写入逻辑不变。
    ///
    /// `stages` 捕获路径：捕获一律 deep_clone（工作区缓冲会被原地改写，
    /// 浅 clone 会跟着变）。本函数只被 prefill 调用（decode 走 step_body，
    /// 不经过这里）。
    pub(crate) fn layers_staged(
        &self,
        ctx: &Context,
        weights: &mut Weights,
        caches: &mut KvCaches,
        ws: &mut PrefillWorkspace,
        kv_offset: usize,
        causal: bool,
        mut stages: Option<&mut DecoderStages>,
    ) -> Result<()> {
        let tokens = ws.tokens;
        let kv_len = kv_offset + tokens;
        if kv_len > KV_CAPACITY {
            return Err(Error::Other(format!(
                "kv cache overflow: {kv_len} rows exceed capacity {KV_CAPACITY}"
            )));
        }
        ws.set_positions(kv_offset, tokens)?;
        let mut cur = 0usize;
        // 第 0 层的 input norm 单独跑一次；之后每层的 input norm 都并进上一层
        // MLP 后的残差加法（见循环尾），所以进入循环体时 `ws.normed` 已就绪。
        let iln0 = weights.get(ctx, "text.layers.0.input_layernorm.w")?;
        rms_norm_into(ctx, &ws.hidden[cur], &iln0, &mut ws.normed)?;
        for layer in 0..TXT_LAYERS {
            let p = format!("text.layers.{layer}");
            // 残差 = 当前槽的浅 clone（共享存储）；本层加法写另一槽，
            // 快照安全 —— 与 step_body 同一套旋转纪律。
            let residual = ws.hidden[cur].clone();

            // Q/K/V projections (no bias) —— 全部写持久缓冲。
            let qw = weights.get(ctx, &format!("{p}.self_attn.q.w"))?;
            let kw = weights.get(ctx, &format!("{p}.self_attn.k.w"))?;
            let vw = weights.get(ctx, &format!("{p}.self_attn.v.w"))?;
            gemm_into(ctx, &ws.normed, &qw, &mut ws.q)?; // [T, 2048]
            gemm_into(ctx, &ws.normed, &kw, &mut ws.k)?; // [T, 1024]
            gemm_into(ctx, &ws.normed, &vw, &mut ws.v)?; // [T, 1024]

            // Per-head q_norm / k_norm. Qwen3's RMSNorm multiplies the weight
            // directly, but `head_rms_norm` applies (1 + w), so the plain
            // rank-2 RMSNorm over the flattened heads is used instead.
            let q_flat =
                ws.q.reshape(Shape::new(vec![tokens * TXT_HEADS, TXT_HEAD_DIM]))?;
            let k_flat =
                ws.k.reshape(Shape::new(vec![tokens * TXT_KV_HEADS, TXT_HEAD_DIM]))?;
            let q_norm_w = weights.get(ctx, &format!("{p}.self_attn.q_norm.w"))?;
            let k_norm_w = weights.get(ctx, &format!("{p}.self_attn.k_norm.w"))?;
            rms_norm_into(ctx, &q_flat, &q_norm_w, &mut ws.q_normed)?;
            rms_norm_into(ctx, &k_flat, &k_norm_w, &mut ws.k_normed)?;
            let q_heads = ws
                .q_normed
                .reshape(Shape::new(vec![tokens, TXT_HEADS, TXT_HEAD_DIM]))?;
            let k_heads =
                ws.k_normed
                    .reshape(Shape::new(vec![tokens, TXT_KV_HEADS, TXT_HEAD_DIM]))?;

            // Full-width rope on positions [kv_offset, kv_offset + T).
            ops::partial_rope(ctx, &q_heads, &ws.positions, TXT_HEAD_DIM, ROPE_THETA)
                .map_err(|e| Error::Other(format!("layer {layer} q rope: {e}")))?;
            ops::partial_rope(ctx, &k_heads, &ws.positions, TXT_HEAD_DIM, ROPE_THETA)
                .map_err(|e| Error::Other(format!("layer {layer} k rope: {e}")))?;

            // Write K/V into the cache rows [kv_offset, kv_offset + T).
            let k_src = k_heads.reshape(Shape::new(vec![1, tokens, TXT_KV_HEADS, TXT_HEAD_DIM]))?;
            let v_src =
                ws.v.reshape(Shape::new(vec![1, tokens, TXT_KV_HEADS, TXT_HEAD_DIM]))?;
            let k_dst = caches.key_view(layer, kv_offset, tokens)?;
            let v_dst = caches.value_view(layer, kv_offset, tokens)?;
            copy_cuda_to_cuda(ctx, &k_src, &k_dst)
                .map_err(|e| Error::Other(format!("layer {layer} k cache write: {e}")))?;
            copy_cuda_to_cuda(ctx, &v_src, &v_dst)
                .map_err(|e| Error::Other(format!("layer {layer} v cache write: {e}")))?;

            // Attention over the whole cached range —— out 写 ws.attn_out。
            let k_cache = caches.key_view(layer, 0, kv_len)?;
            let v_cache = caches.value_view(layer, 0, kv_len)?;
            let q_attn = q_heads.reshape(Shape::new(vec![1, tokens, TXT_HEADS, TXT_HEAD_DIM]))?;
            {
                let mut out_heads =
                    ws.attn_out
                        .reshape(Shape::new(vec![1, tokens, TXT_HEADS, TXT_HEAD_DIM]))?;
                let mut args = AttentionArgs::new(&q_attn, &k_cache, &v_cache, &mut out_heads);
                if causal && tokens > 1 {
                    args = args.causal();
                }
                ops::attention(ctx, args).map_err(|e| {
                    Error::Other(format!(
                        "layer {layer} text attention (kv_len {kv_len}): {e}"
                    ))
                })?;
            }
            let ow = weights.get(ctx, &format!("{p}.self_attn.o.w"))?;
            gemm_into(ctx, &ws.attn_out, &ow, &mut ws.attn_proj)?;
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

            // MLP: fused gate+up -> SwiGLU -> down —— 全部持久缓冲。
            let residual2 = ws.hidden[cur].clone();
            let guw = weights.get(ctx, &format!("{p}.mlp.gate_up.w"))?;
            let dw = weights.get(ctx, &format!("{p}.mlp.down.w"))?;
            gemm_into(ctx, &ws.normed2, &guw, &mut ws.fused)?; // [T, 12288]
            ops::swiglu_into(ctx, &ws.fused, &ws.inner)
                .map_err(|e| Error::Other(format!("layer {layer} swiglu: {e}")))?;
            gemm_into(ctx, &ws.inner, &dw, &mut ws.outer)?;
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
            if let Some(st) = stages.as_deref_mut() {
                st.layers.push(deep_clone(ctx, &ws.hidden[cur])?);
            }
        }

        let norm_w = weights.get(ctx, "text.norm.w")?;
        rms_norm_into(ctx, &ws.hidden[cur], &norm_w, &mut ws.final_norm)?;
        if let Some(st) = stages.as_deref_mut() {
            st.final_norm = Some(deep_clone(ctx, &ws.final_norm)?);
        }
        Ok(())
    }

    /// Row `row` of `final_hidden` -> codec-head logits + greedy argmax,
    /// 全部写调用方提供的（工作区）缓冲。prefill 热路径与冒烟入口共用。
    pub(crate) fn codec_logits_argmax_into(
        &self,
        ctx: &Context,
        weights: &mut Weights,
        final_hidden: &Tensor,
        row: usize,
        logits: &mut Tensor,
        index: &Tensor,
    ) -> Result<i32> {
        let last = view_rows(final_hidden, row, 1, TXT_HIDDEN)?;
        let codec_head = weights.get(ctx, "codec.head.w")?; // [TXT_HIDDEN, CODEC_VOCAB]
        gemm_into(ctx, &last, &codec_head, logits)
            .map_err(|e| Error::Other(format!("codec head gemm: {e}")))?;
        let _ = index;
        apxinf_cuda_new::transfers::synchronize_device()
            .map_err(|e| Error::Other(format!("logits sync: {e}")))?;
        let buffer = CudaBuffer::from_tensor(logits).map_err(Error::Cuda)?;
        let mut bytes = vec![0u8; 3072 * 2];
        buffer
            .copy_to_host(&mut bytes)
            .map_err(|e| Error::Other(format!("logits read: {e}")))?;
        let mut best_id = 0i32;
        let mut best_val = f32::NEG_INFINITY;
        for (idx, chunk) in bytes.chunks_exact(2).enumerate() {
            if idx >= 2048 && idx != 2150 {
                continue;
            }
            let val = bf16::from_le_bytes([chunk[0], chunk[1]]).to_f32();
            if val > best_val {
                best_val = val;
                best_id = idx as i32;
            }
        }
        Ok(best_id)
    }
}
