//! MiniCPM5-2B decode workspace + CUDA Graph capture.
//!
//! Copied from `llama/decode_graph.rs` and renamed for this family. Q, QKV and
//! attention-output buffers are sized as `n_heads * head_dim` rather than
//! `hidden_size`. For the official 2B those widths coincide (2048).

#![cfg(feature = "cuda")]

use apxinf_core::{Backend as _, DType, Error, Graph, KvCache, Result, RopeKind, Shape, Tensor};

use apxinf_cuda_new::{
    ops, CublasTranspose, CudaBuffer, CudaContext, CudaEvent, CudaKvCache as CudaKVCache,
    CudaNewBackend as CudaBackend, HostMappedBuffer,
};

/// Ampere BF16 tensor cores want M multiple of 8. Decode `M=1` packed QKV
/// (1×2560×2048) is the remaining `gemvNSP` on Orin; `wo` already picked
/// Ampere at M=1, but padding both keeps one tile family. Extra rows are
/// zeros, so row 0 is unchanged and weight traffic is identical.
const AMPERE_GEMM_ROWS: usize = 8;

#[cfg(test)]
thread_local! {
    static FAIL_PUBLISH: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    pub(crate) static FAIL_AFTER_EMBEDDING: std::cell::Cell<bool> =
        const { std::cell::Cell::new(false) };
    static TOKEN_SNAPSHOT: std::cell::RefCell<Option<CudaBuffer>> =
        const { std::cell::RefCell::new(None) };
    static STREAM_DELAY: std::cell::RefCell<Option<CudaBuffer>> =
        const { std::cell::RefCell::new(None) };
}

#[cfg(test)]
pub(crate) fn inject_fail_after_embedding() {
    FAIL_AFTER_EMBEDDING.with(|f| f.set(true));
}

// ── Config + weight view types (model-level, not backend) ───────────────

/// Model dimensions needed to build a decode workspace/graph.
/// Primitive-only so the model layer has no backend-type dependency.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct DecodeGraphConfig {
    pub n_layers: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub vocab_size: usize,
    pub max_seq_len: usize,
    pub rope_theta: f32,
    pub rms_norm_eps: f32,
    pub dtype: DType,
    pub rope_kind: RopeKind,
    pub qk_norm: bool,
    pub tie_embeddings: bool,
}

impl DecodeGraphConfig {
    pub fn llama_like(
        n_layers: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        hidden_size: usize,
        intermediate_size: usize,
        vocab_size: usize,
        max_seq_len: usize,
        rope_theta: f32,
        rms_norm_eps: f32,
        dtype: DType,
    ) -> Self {
        Self {
            n_layers,
            n_heads,
            n_kv_heads,
            head_dim,
            hidden_size,
            intermediate_size,
            vocab_size,
            max_seq_len,
            rope_theta,
            rms_norm_eps,
            dtype,
            rope_kind: RopeKind::OneD { theta: rope_theta },
            qk_norm: false,
            tie_embeddings: false,
        }
    }
}

/// Weight tensors for a decode forward, passed by reference.
/// All tensors must already reside on the target backend's device.
pub struct DecodeGraphWeights<'a> {
    pub token_embedding: &'a Tensor,
    pub layers: Vec<DecodeLayerWeights<'a>>,
    pub output_norm_weight: &'a Tensor,
    pub output_weight: &'a Tensor,
}

/// Weights for one transformer layer (Llama-style: RMSNorm + GQA attention + SwiGLU MLP).
pub struct DecodeLayerWeights<'a> {
    pub attn_norm_weight: &'a Tensor,
    pub wq: &'a Tensor,
    pub wk: &'a Tensor,
    pub wv: &'a Tensor,
    pub wo: &'a Tensor,
    pub ffn_norm_weight: &'a Tensor,
    pub w_gate: &'a Tensor,
    pub w_up: &'a Tensor,
    pub w_down: &'a Tensor,
    pub q_norm_weight: Option<&'a Tensor>,
    pub k_norm_weight: Option<&'a Tensor>,
    pub qkv_packed: Option<&'a Tensor>,
    pub gate_up_packed: Option<&'a Tensor>,
    /// Gate256/up256 interleave for the fused SwiGLU prefill epilogue. Decode
    /// keeps using `gate_up_packed`: it is a plain GEMM at seq_len=1.
    pub gate_up_fused: Option<&'a Tensor>,
}

// ── Workspace ────────────────────────────────────────────────────────────

/// Pre-allocated activation buffers for allocation-free decode (seq_len=1).
/// Reused across tokens and layers. Zero `cudaMalloc` per token.
struct DecodeWorkspace {
    dtype: DType,
    x: CudaBuffer,      // [hidden] flowing residual
    logits: CudaBuffer, // [vocab] — device mem (GPU→host mapped write is
    // slower on Tegra due to coherency; D2H copy wins)
    // Padded to 8 rows so packed QKV uses Ampere GEMM. RMS / RoPE / lm_head
    // only touch row 0; rows 1–7 stay zero.
    norm_out: CudaBuffer, // [AMPERE_GEMM_ROWS * hidden]
    q: CudaBuffer,        // [n_heads * head_dim]
    k: CudaBuffer,        // [n_kv_heads*head_dim]
    v: CudaBuffer,        // [n_kv_heads*head_dim]
    qkv: CudaBuffer,      // [AMPERE_GEMM_ROWS * (q_dim + 2*kv_proj)]
    gate_up: CudaBuffer,      // [2*intermediate] fused Gate/Up output
    q_rope: CudaBuffer,       // [n_heads * head_dim]
    k_rope: CudaBuffer,       // [n_kv_heads*head_dim]
    scores: CudaBuffer,       // [n_heads * max_seq_len]
    attn_weights: CudaBuffer, // [n_heads * max_seq_len]
    attn_out: CudaBuffer,  // [AMPERE_GEMM_ROWS * n_heads * head_dim]
    attn_proj: CudaBuffer, // [AMPERE_GEMM_ROWS * hidden] (wo output)
    ffn_norm_out: CudaBuffer, // [hidden]
    gate: CudaBuffer,         // [intermediate]
    gate_silu: CudaBuffer,    // [intermediate]
    up: CudaBuffer,           // [intermediate]
    mlp_hidden: CudaBuffer,   // [intermediate]
    mlp_out: CudaBuffer,      // [hidden]
    // Split-KV flash partials + completion counters; zero-filled once, the
    // kernel leaves the counters at zero after every launch.
    attn_split: CudaBuffer,
    token_buf: HostMappedBuffer, // [1] u32 — zero-copy host-write, device-read
    pos_buf: HostMappedBuffer, // [1] u32
}

impl DecodeWorkspace {
    fn new(device_id: usize, cfg: &DecodeGraphConfig) -> std::result::Result<Self, String> {
        let h = cfg.hidden_size;
        let q_dim = cfg.n_heads * cfg.head_dim;
        let kv = cfg.n_kv_heads * cfg.head_dim;
        let inter = cfg.intermediate_size;
        let scores_n = cfg.n_heads * cfg.max_seq_len;
        let vocab = cfg.vocab_size;
        let elem = cfg.dtype.size_in_bytes();
        let f = |n: usize| CudaBuffer::alloc_zeros(n * elem, device_id);
        Ok(Self {
            dtype: cfg.dtype,
            x: f(h)?,
            logits: f(vocab)?,
            norm_out: f(AMPERE_GEMM_ROWS * h)?,
            q: f(q_dim)?,
            k: f(kv)?,
            v: f(kv)?,
            qkv: f(AMPERE_GEMM_ROWS * (q_dim + 2 * kv))?,
            gate_up: f(2 * inter)?,
            q_rope: f(q_dim)?,
            k_rope: f(kv)?,
            scores: f(scores_n)?,
            attn_weights: f(scores_n)?,
            attn_out: f(AMPERE_GEMM_ROWS * q_dim)?,
            attn_proj: f(AMPERE_GEMM_ROWS * h)?,
            ffn_norm_out: f(h)?,
            gate: f(inter)?,
            gate_silu: f(inter)?,
            up: f(inter)?,
            mlp_hidden: f(inter)?,
            mlp_out: f(h)?,
            attn_split: CudaBuffer::alloc_zeros(
                apxinf_cuda_new::runtime::attention::flash_split_workspace_bytes(
                    cfg.n_kv_heads,
                    cfg.head_dim,
                ),
                device_id,
            )?,
            token_buf: HostMappedBuffer::alloc(4, device_id)?,
            pos_buf: HostMappedBuffer::alloc(4, device_id)?,
        })
    }

    fn dtype(&self) -> DType {
        self.dtype
    }
}

// ── Helpers ──────────────────────────────────────────────────────────────

fn weight_view(tensor: &Tensor, device_id: usize) -> Result<CudaBuffer> {
    let buffer = CudaBuffer::from_tensor(tensor).map_err(Error::Cuda)?;
    if buffer.device() != device_id {
        return Err(Error::Other(format!(
            "weight is on CUDA {}, expected CUDA {device_id}",
            buffer.device()
        )));
    }
    Ok(buffer)
}

fn activation_view(buffer: &CudaBuffer, elements: usize, dtype: DType) -> Result<Tensor> {
    buffer
        .as_tensor(Shape::new(vec![elements]), dtype)
        .map_err(Error::Cuda)
}

/// First row of an Ampere-padded activation. RMS / RoPE / lm_head need an
/// exact-size view; `as_tensor` rejects a longer buffer.
fn row0(buffer: &CudaBuffer, cols: usize, dtype: DType) -> Result<CudaBuffer> {
    buffer
        .view(0, cols * dtype.size_in_bytes())
        .map_err(Error::Cuda)
}

fn norm_matrix_view(buffer: &CudaBuffer, rows: usize, cols: usize, dtype: DType) -> Result<Tensor> {
    buffer
        .as_tensor(Shape::new(vec![rows, cols]), dtype)
        .map_err(Error::Cuda)
}

fn stable_rms_norm(
    ctx: &CudaContext,
    dtype: DType,
    input: &CudaBuffer,
    weight: &Tensor,
    output: &CudaBuffer,
    rows: usize,
    cols: usize,
    eps: f32,
) -> Result<()> {
    let input = norm_matrix_view(input, rows, cols, dtype)?;
    let output = norm_matrix_view(output, rows, cols, dtype)?;
    let mut args = ops::NormArgs::rms(&input, weight, &output, eps);
    args.numerics = ops::NormNumerics::StableDecode;
    ops::norm::norm(ctx, args)
}

fn stable_residual_rms_norm(
    ctx: &CudaContext,
    residual: &CudaBuffer,
    delta: &CudaBuffer,
    weight: &Tensor,
    output: &CudaBuffer,
    rows: usize,
    cols: usize,
    eps: f32,
) -> Result<()> {
    let residual = norm_matrix_view(residual, rows, cols, DType::BF16)?;
    let delta = norm_matrix_view(delta, rows, cols, DType::BF16)?;
    let output = norm_matrix_view(output, rows, cols, DType::BF16)?;
    ops::fused_add_norm(
        ctx,
        ops::FusedAddNormArgs {
            input: &delta,
            bias: None,
            residual: &residual,
            gate: None,
            hidden: &residual,
            normalized: Some(&output),
            kind: ops::NormKind::Rms,
            affine: ops::Affine::Weight {
                weight,
                bias: None,
                offset: false,
            },
            quantized: None,
            numerics: ops::NormNumerics::StableDecode,
            bias_order: ops::BiasOrder::SingleRound,
            eps,
        },
    )
}

/// Write a u32 into a zero-copy host-mapped buffer. The CPU store lands in
/// shared physical memory (Tegra/Thor UMA) so the GPU reads it with no
/// `cudaMemcpy`. `cudaGraphLaunch` provides the host→device ordering
/// boundary; the fence keeps the compiler from hoisting the store and
/// flushes the store buffer on ARM.
fn write_u32_mapped(buf: &HostMappedBuffer, val: u32) {
    buf.write_u32(val)
        .expect("decode control buffer is allocated as one u32");
}

/// Copy workspace logits into a fresh tensor. The decode workspace is reused
/// on the next call; `LlmTrait::forward` still returns an independently held
/// result.
fn device_logits(ctx: &CudaContext, ws: &DecodeWorkspace, vocab: usize) -> Result<Tensor> {
    ws.logits
        .to_owned_tensor(Shape::new(vec![1, vocab]), ws.dtype(), ctx.stream())
        .map_err(Error::Cuda)
}

// ── Decode forward (graph body) ──────────────────────────────────────────

fn decode_forward_capturable(
    ctx: &CudaContext,
    ws: &DecodeWorkspace,
    weights: &DecodeGraphWeights,
    kv: &mut dyn KvCache,
    cfg: &DecodeGraphConfig,
    bucket_kv_len: usize,
) -> Result<()> {
    let device_id = ctx.device_id();
    let hidden = cfg.hidden_size;
    let n_heads = cfg.n_heads;
    let n_kv_heads = cfg.n_kv_heads;
    let head_dim = cfg.head_dim;
    let q_dim = n_heads * head_dim;
    let gqa_ratio = n_heads / n_kv_heads;
    let inter = cfg.intermediate_size;
    let vocab = cfg.vocab_size;
    let max_seq = cfg.max_seq_len;
    let scale = 1.0 / (head_dim as f32).sqrt();
    let position = ws.pos_buf.address();
    let elem = cfg.dtype.size_in_bytes();
    let dtype = cfg.dtype;
    let is_bf16 = dtype == DType::BF16;

    let cache = kv
        .as_any_mut()
        .downcast_mut::<CudaKVCache>()
        .ok_or_else(|| Error::Other("expected CudaKVCache".into()))?;

    // Embedding lookup
    let token_embedding = weight_view(weights.token_embedding, device_id)?;
    ops::embedding::lookup_into(
        ctx,
        dtype,
        &token_embedding,
        ws.token_buf.address(),
        &ws.x,
        hidden,
        1,
    )?;
    #[cfg(test)]
    if FAIL_AFTER_EMBEDDING.with(|f| f.replace(false)) {
        // Keep a later mapped-token reader queued behind a long memset so a
        // premature host overwrite would be visible to that reader.
        if let Some(delay) = STREAM_DELAY.with(|slot| slot.borrow().clone()) {
            delay.zero_async(ctx.stream()).map_err(Error::Cuda)?;
        }
        if let Some(snapshot) = TOKEN_SNAPSHOT.with(|slot| slot.borrow().clone()) {
            ws.token_buf
                .copy_u32_to_device_on(&snapshot, ctx.stream())
                .map_err(Error::Cuda)?;
        }
        return Err(Error::Cuda("injected post-embedding failure".into()));
    }

    // Layer 0 pre-attention norm (standalone — subsequent layers' norms are
    // fused into the previous layer's post-FFN rms_norm_add).
    let norm_row = row0(&ws.norm_out, hidden, dtype)?;
    stable_rms_norm(
        ctx,
        dtype,
        &ws.x,
        weights.layers[0].attn_norm_weight,
        &norm_row,
        1,
        hidden,
        cfg.rms_norm_eps,
    )?;

    for (i, layer) in weights.layers.iter().enumerate() {
        let kv_proj = n_kv_heads * head_dim;
        let (q_view, k_view, v_view) = if let Some(qkv_w) = layer.qkv_packed {
            let fused_n = q_dim + 2 * kv_proj;
            // M is padded to AMPERE_GEMM_ROWS so cuBLAS uses Ampere tensor
            // GEMM instead of gemvNSP. Only row 0 of norm_out is live. The
            // tuned L3 GEMM picks a tile whose block count fills the SMs; the
            // default 128-wide tile leaves N=2560 as 20 blocks on Orin's 16.
            let input = ws
                .norm_out
                .as_tensor(Shape::new(vec![AMPERE_GEMM_ROWS, hidden]), dtype)
                .map_err(Error::Cuda)?;
            let mut output = ws
                .qkv
                .as_tensor(Shape::new(vec![AMPERE_GEMM_ROWS, fused_n]), dtype)
                .map_err(Error::Cuda)?;
            let mut args = ops::GemmArgs::new(&input, qkv_w, &mut output);
            args.weight_version = Some(ops::WeightVersion::new(1));
            ops::gemm(ctx, args)?;
            (
                ws.qkv.view(0, q_dim * elem).map_err(Error::Cuda)?,
                ws.qkv
                    .view(q_dim * elem, kv_proj * elem)
                    .map_err(Error::Cuda)?,
                ws.qkv
                    .view((q_dim + kv_proj) * elem, kv_proj * elem)
                    .map_err(Error::Cuda)?,
            )
        } else {
            let norm_view = row0(&ws.norm_out, hidden, dtype)?;
            let wq_v = weight_view(layer.wq, device_id)?;
            let wk_v = weight_view(layer.wk, device_id)?;
            let wv_v = weight_view(layer.wv, device_id)?;
            ops::gemm::write(
                ctx, dtype, 1, q_dim, hidden, 1.0, &norm_view, &wq_v, 0.0, &ws.q,
            )?;
            ops::gemm::write(
                ctx, dtype, 1, kv_proj, hidden, 1.0, &norm_view, &wk_v, 0.0, &ws.k,
            )?;
            ops::gemm::write(
                ctx, dtype, 1, kv_proj, hidden, 1.0, &norm_view, &wv_v, 0.0, &ws.v,
            )?;
            (
                ws.q.view(0, ws.q.len()).map_err(Error::Cuda)?,
                ws.k.view(0, ws.k.len()).map_err(Error::Cuda)?,
                ws.v.view(0, ws.v.len()).map_err(Error::Cuda)?,
            )
        };

        // RoPE + KV cache append. BF16 uses the complete semantic operation;
        // F32 preserves the existing standalone rotation + append launches.
        if is_bf16 {
            let query = q_view
                .as_tensor(Shape::new(vec![1, 1, n_heads, head_dim]), dtype)
                .map_err(Error::Cuda)?;
            let key = k_view
                .as_tensor(Shape::new(vec![1, 1, n_kv_heads, head_dim]), dtype)
                .map_err(Error::Cuda)?;
            let value = v_view
                .as_tensor(Shape::new(vec![1, 1, n_kv_heads, head_dim]), dtype)
                .map_err(Error::Cuda)?;
            let mut query_out = ws
                .q_rope
                .as_tensor(Shape::new(vec![1, 1, n_heads, head_dim]), dtype)
                .map_err(Error::Cuda)?;
            // CudaKvCache intentionally reserves four bytes per element so
            // one stable allocation can serve F32 and BF16. Bind only the
            // logical BF16 extent to the Tensor API.
            let cache_bytes = n_kv_heads * max_seq * head_dim * dtype.size_in_bytes();
            let key_cache_view = cache
                .k_buffer(i)
                .view(0, cache_bytes)
                .map_err(Error::Cuda)?;
            let value_cache_view = cache
                .v_buffer(i)
                .view(0, cache_bytes)
                .map_err(Error::Cuda)?;
            let mut key_cache = key_cache_view
                .as_tensor(Shape::new(vec![1, n_kv_heads, max_seq, head_dim]), dtype)
                .map_err(Error::Cuda)?;
            let mut value_cache = value_cache_view
                .as_tensor(Shape::new(vec![1, n_kv_heads, max_seq, head_dim]), dtype)
                .map_err(Error::Cuda)?;
            ops::rope::decode_rope(
                ctx,
                ops::rope::DecodeRopeArgs::new(
                    &query,
                    &key,
                    &value,
                    &mut query_out,
                    &mut key_cache,
                    &mut value_cache,
                    position,
                    cfg.rope_theta,
                ),
            )?;
        } else {
            let query = activation_view(&q_view, n_heads * head_dim, dtype)?
                .reshape(vec![n_heads, head_dim])?;
            let mut query_out = activation_view(&ws.q_rope, n_heads * head_dim, dtype)?
                .reshape(vec![n_heads, head_dim])?;
            ops::rope::decode_rotation(
                ctx,
                ops::rope::DecodeRotationArgs {
                    input: &query,
                    output: &mut query_out,
                    heads: n_heads,
                    head_dim,
                    theta: cfg.rope_theta,
                    position: ops::rope::DecodeRotationPosition::OneDimensional(position),
                },
            )?;
            let key = activation_view(&k_view, n_kv_heads * head_dim, dtype)?
                .reshape(vec![n_kv_heads, head_dim])?;
            let mut key_out = activation_view(&ws.k_rope, n_kv_heads * head_dim, dtype)?
                .reshape(vec![n_kv_heads, head_dim])?;
            ops::rope::decode_rotation(
                ctx,
                ops::rope::DecodeRotationArgs {
                    input: &key,
                    output: &mut key_out,
                    heads: n_kv_heads,
                    head_dim,
                    theta: cfg.rope_theta,
                    position: ops::rope::DecodeRotationPosition::OneDimensional(position),
                },
            )?;
            ops::cache::append_at(
                ctx,
                dtype,
                cache.k_buffer(i),
                &ws.k_rope,
                n_kv_heads,
                head_dim,
                max_seq,
                position,
            )?;
            ops::cache::append_at(
                ctx,
                dtype,
                cache.v_buffer(i),
                &v_view,
                n_kv_heads,
                head_dim,
                max_seq,
                position,
            )?;
        }

        // Attention. bf16: split-KV flash decode (1 kernel). fp32: 17-kernel fallback.
        if is_bf16 {
            let num_splits = apxinf_cuda_new::runtime::attention::flash_split_num_splits(
                bucket_kv_len,
                n_kv_heads,
                ctx.caps().multiprocessor_count,
            );
            apxinf_cuda_new::runtime::attention::flash_split_into(
                ctx,
                &ws.q_rope,
                cache.k_buffer(i),
                cache.v_buffer(i),
                &ws.attn_out,
                &ws.attn_split,
                n_heads,
                n_kv_heads,
                head_dim,
                bucket_kv_len,
                max_seq,
                num_splits,
                scale,
                position,
            )?;
        } else {
            for kv_h in 0..n_kv_heads {
                let q_offset = (kv_h * gqa_ratio) * head_dim;
                let scores_offset = (kv_h * gqa_ratio) * bucket_kv_len;
                let k_offset = kv_h * max_seq * head_dim;
                let q_group = ws
                    .q_rope
                    .view(q_offset * elem, gqa_ratio * head_dim * elem)
                    .map_err(Error::Cuda)?;
                let k_block = cache
                    .k_buffer(i)
                    .view(k_offset * elem, bucket_kv_len * head_dim * elem)
                    .map_err(Error::Cuda)?;
                let scores_block = ws
                    .scores
                    .view(scores_offset * elem, gqa_ratio * bucket_kv_len * elem)
                    .map_err(Error::Cuda)?;
                ops::gemm::write_ex(
                    ctx,
                    dtype,
                    CublasTranspose::None,
                    CublasTranspose::Transpose,
                    gqa_ratio,
                    bucket_kv_len,
                    head_dim,
                    scale,
                    &q_group,
                    head_dim as i32,
                    &k_block,
                    head_dim as i32,
                    0.0,
                    &scores_block,
                    bucket_kv_len as i32,
                )?;
            }
            apxinf_cuda_new::runtime::attention::softmax_into(
                ctx,
                &ws.scores,
                &ws.attn_weights,
                bucket_kv_len,
                n_heads,
                position,
            )?;
            for kv_h in 0..n_kv_heads {
                let attn_offset = (kv_h * gqa_ratio) * bucket_kv_len;
                let v_offset = kv_h * max_seq * head_dim;
                let out_offset = (kv_h * gqa_ratio) * head_dim;
                let attn_group = ws
                    .attn_weights
                    .view(attn_offset * elem, gqa_ratio * bucket_kv_len * elem)
                    .map_err(Error::Cuda)?;
                let v_block = cache
                    .v_buffer(i)
                    .view(v_offset * elem, bucket_kv_len * head_dim * elem)
                    .map_err(Error::Cuda)?;
                let out_block = ws
                    .attn_out
                    .view(out_offset * elem, gqa_ratio * head_dim * elem)
                    .map_err(Error::Cuda)?;
                ops::gemm::write_ex(
                    ctx,
                    dtype,
                    CublasTranspose::None,
                    CublasTranspose::None,
                    gqa_ratio,
                    head_dim,
                    bucket_kv_len,
                    1.0,
                    &attn_group,
                    bucket_kv_len as i32,
                    &v_block,
                    head_dim as i32,
                    0.0,
                    &out_block,
                    head_dim as i32,
                )?;
            }
        }

        // wo projection. M is padded to AMPERE_GEMM_ROWS so cuBLAS uses Ampere
        // tensor GEMM; only row 0 of attn_out is live (zeros below).
        let ao_view = ws
            .attn_out
            .view(0, ws.attn_out.len())
            .map_err(Error::Cuda)?;
        let wo_v = weight_view(layer.wo, device_id)?;
        ops::gemm::write(
            ctx,
            dtype,
            AMPERE_GEMM_ROWS,
            hidden,
            q_dim,
            1.0,
            &ao_view,
            &wo_v,
            0.0,
            &ws.attn_proj,
        )?;
        let attn_proj_row = ws
            .attn_proj
            .view(0, hidden * elem)
            .map_err(Error::Cuda)?;

        // Fused post-attn residual add + pre-FFN norm
        if is_bf16 {
            stable_residual_rms_norm(
                ctx,
                &ws.x,
                &attn_proj_row,
                layer.ffn_norm_weight,
                &ws.ffn_norm_out,
                1,
                hidden,
                cfg.rms_norm_eps,
            )?;
        } else {
            let residual = activation_view(&ws.x, hidden, dtype)?;
            let projected = activation_view(&attn_proj_row, hidden, dtype)?;
            ops::elementwise::add(ctx, &residual, &projected, &residual)?;
            stable_rms_norm(
                ctx,
                dtype,
                &ws.x,
                layer.ffn_norm_weight,
                &ws.ffn_norm_out,
                1,
                hidden,
                cfg.rms_norm_eps,
            )?;
        }

        let fn_view = ws
            .ffn_norm_out
            .view(0, ws.ffn_norm_out.len())
            .map_err(Error::Cuda)?;
        if let Some(gate_up_w) = layer.gate_up_packed {
            let gu_wv = weight_view(gate_up_w, device_id)?;
            ops::gemm::write(
                ctx,
                dtype,
                1,
                2 * inter,
                hidden,
                1.0,
                &fn_view,
                &gu_wv,
                0.0,
                &ws.gate_up,
            )?;
            let up_view = ws
                .gate_up
                .view(inter * elem, inter * elem)
                .map_err(Error::Cuda)?;
            if is_bf16 {
                ops::pointwise::silu_mul_into(ctx, &ws.gate_up, &ws.mlp_hidden, inter)?;
            } else {
                ops::pointwise::silu_into(ctx, dtype, &ws.gate_up, &ws.gate_silu, inter)?;
                let gate = activation_view(&ws.gate_silu, inter, dtype)?;
                let up = activation_view(&up_view, inter, dtype)?;
                let output = activation_view(&ws.mlp_hidden, inter, dtype)?;
                ops::elementwise::mul(ctx, &gate, &up, &output)?;
            }
        } else {
            let wg_v = weight_view(layer.w_gate, device_id)?;
            let wu_v = weight_view(layer.w_up, device_id)?;
            ops::gemm::write(
                ctx, dtype, 1, inter, hidden, 1.0, &fn_view, &wg_v, 0.0, &ws.gate,
            )?;
            ops::gemm::write(
                ctx, dtype, 1, inter, hidden, 1.0, &fn_view, &wu_v, 0.0, &ws.up,
            )?;
            ops::pointwise::silu_into(ctx, dtype, &ws.gate, &ws.gate_silu, inter)?;
            let gate = activation_view(&ws.gate_silu, inter, dtype)?;
            let up = activation_view(&ws.up, inter, dtype)?;
            let output = activation_view(&ws.mlp_hidden, inter, dtype)?;
            ops::elementwise::mul(ctx, &gate, &up, &output)?;
        }
        let mh_view = ws
            .mlp_hidden
            .view(0, ws.mlp_hidden.len())
            .map_err(Error::Cuda)?;
        let wd_v = weight_view(layer.w_down, device_id)?;
        ops::gemm::write(
            ctx,
            dtype,
            1,
            hidden,
            inter,
            1.0,
            &mh_view,
            &wd_v,
            0.0,
            &ws.mlp_out,
        )?;

        // Fused post-FFN residual add + next layer's pre-attn norm (or final output norm)
        let next_norm_w = if i + 1 < weights.layers.len() {
            weights.layers[i + 1].attn_norm_weight
        } else {
            weights.output_norm_weight
        };
        if is_bf16 {
            stable_residual_rms_norm(
                ctx,
                &ws.x,
                &ws.mlp_out,
                next_norm_w,
                &norm_row,
                1,
                hidden,
                cfg.rms_norm_eps,
            )?;
        } else {
            let residual = activation_view(&ws.x, hidden, dtype)?;
            let projected = activation_view(&ws.mlp_out, hidden, dtype)?;
            ops::elementwise::add(ctx, &residual, &projected, &residual)?;
            stable_rms_norm(
                ctx,
                dtype,
                &ws.x,
                next_norm_w,
                &norm_row,
                1,
                hidden,
                cfg.rms_norm_eps,
            )?;
        }
    }

    // lm_head stays M=1: padding it to 8 rows would reread the 267M vocab
    // weights eight times (~4.3 GB/tok).
    let no_view = row0(&ws.norm_out, hidden, dtype)?;
    let ow_v = weight_view(weights.output_weight, device_id)?;
    ops::gemm::write(
        ctx, dtype, 1, vocab, hidden, 1.0, &no_view, &ow_v, 0.0, &ws.logits,
    )?;

    // NOTE: a single-block GPU argmax over [vocab] was tried here but is
    // net-negative on Thor (14 SMs): one block under-occupies the GPU and
    // costs more than the CPU scan it would replace. A multi-block 2-stage
    // argmax would tip it positive — left as a TODO. CPU argmax wins for now.

    Ok(())
}

// ── Graph capture/replay ─────────────────────────────────────────────────

struct BucketGraph {
    bucket_kv_len: usize,
    graph: Box<dyn Graph>,
}

/// Arena for L3 executions (tuned QKV GEMM) prepared inside the decode session.
const DECODE_SESSION_ARENA: usize = 64 * 1024 * 1024;

/// Manages one captured CUDA Graph per kv_len bucket (powers of two).
/// First visit to a bucket warms up (real forward → cuBLAS workspace alloc
/// + this token's logits) then captures; subsequent tokens in the bucket
/// replay.
pub struct DecodeGraph {
    config: DecodeGraphConfig,
    workspace: DecodeWorkspace,
    buckets: Vec<BucketGraph>,
    // L3 operators must be prepared once, then captured/replayed in the same
    // order inside this session.
    session: ops::ExecutionSession,
    prepared: bool,
    /// Completes after the latest launch has read `token_buf` / `pos_buf`.
    param_consumed: Option<CudaEvent>,
}

impl DecodeGraph {
    pub fn new(backend: &CudaBackend, cfg: DecodeGraphConfig) -> Result<Self> {
        let ws = DecodeWorkspace::new(backend.device_id(), &cfg).map_err(Error::Other)?;
        Ok(Self {
            config: cfg,
            workspace: ws,
            buckets: Vec::new(),
            session: ops::ExecutionSession::with_capacity(
                DECODE_SESSION_ARENA,
                backend.device_id(),
            )?,
            prepared: false,
            param_consumed: None,
        })
    }

    fn bind_controls(&mut self, token: u32, pos: u32) -> Result<()> {
        if let Some(event) = &self.param_consumed {
            event.synchronize().map_err(Error::Cuda)?;
        }
        write_u32_mapped(&self.workspace.token_buf, token);
        write_u32_mapped(&self.workspace.pos_buf, pos);
        Ok(())
    }

    fn publish_controls(&mut self, backend: &CudaBackend) -> Result<()> {
        #[cfg(test)]
        if FAIL_PUBLISH.with(|f| f.replace(false)) {
            return Err(Error::Cuda("injected publish failure".into()));
        }
        let ctx = backend.context();
        if self.param_consumed.is_none() {
            self.param_consumed =
                Some(CudaEvent::new(ctx.device_id()).map_err(Error::Cuda)?);
        }
        ctx.stream()
            .record(self.param_consumed.as_ref().unwrap())
            .map_err(Error::Cuda)
    }

    /// After a launch that may have queued readers of mapped token/pos, record
    /// the consume event. On any error, wait so a retry cannot overwrite
    /// in-flight parameters.
    fn settle_launch(&mut self, backend: &CudaBackend, launched: Result<()>) -> Result<()> {
        match launched {
            Ok(()) => match self.publish_controls(backend) {
                Ok(()) => Ok(()),
                Err(error) => {
                    let _ = backend.synchronize();
                    Err(error)
                }
            },
            Err(error) => {
                if self.publish_controls(backend).is_ok() {
                    if let Some(event) = &self.param_consumed {
                        let _ = event.synchronize();
                    }
                } else {
                    let _ = backend.synchronize();
                }
                Err(error)
            }
        }
    }

    /// Run one eager decode forward: the first one prepares (and tunes) the
    /// session's L3 executions, later ones reuse them.
    fn forward_eager(
        &mut self,
        ctx: &CudaContext,
        weights: &DecodeGraphWeights,
        kv: &mut dyn KvCache,
        bucket_kv_len: usize,
    ) -> Result<()> {
        let (ws, cfg) = (&self.workspace, &self.config);
        let forward = || decode_forward_capturable(ctx, ws, weights, kv, cfg, bucket_kv_len);
        if self.prepared {
            ops::with_session(&self.session, forward)
        } else {
            ops::prepare_with_session(&self.session, forward)?;
            self.prepared = true;
            Ok(())
        }
    }

    fn capture(
        &self,
        backend: &CudaBackend,
        weights: &DecodeGraphWeights,
        kv: &mut dyn KvCache,
        bucket_kv_len: usize,
    ) -> Result<Box<dyn Graph>> {
        let ctx = backend.context();
        backend.begin_capture()?;
        let cap_res = ops::with_session(&self.session, || {
            decode_forward_capturable(ctx, &self.workspace, weights, kv, &self.config, bucket_kv_len)
        });
        let graph = backend.end_capture()?;
        cap_res?;
        Ok(graph)
    }

    fn bucket_for(&self, _pos: u32) -> usize {
        // Single bucket: the attention kernel loops to `valid_len` (read from
        // pos_ptr at replay time), so bucket_kv_len is just an upper bound.
        // One captured graph serves every decode position — no per-bucket
        // recapture, and no wasted attention iterations on padded tails.
        self.config.max_seq_len.max(1)
    }

    /// Pre-capture the CUDA graph for every distinct bucket that decode will
    /// hit in positions `0..=max_pos`. Capture records the kernel launches
    /// but does NOT execute them, so this leaves the workspace and KV cache
    /// untouched. Paying the (expensive, ~ms-per-bucket) `cudaGraphInstantiate`
    /// cost up front keeps it out of the per-token TPOT — without this, the
    /// first token of each new power-of-two bucket pays capture cost and
    /// drags the average decode latency well above steady-state.
    pub fn prewarm(
        &mut self,
        backend: &CudaBackend,
        weights: &DecodeGraphWeights,
        kv: &mut dyn KvCache,
        max_pos: u32,
    ) -> Result<()> {
        let ctx = backend.context();
        let mut seen: std::collections::HashSet<usize> =
            self.buckets.iter().map(|b| b.bucket_kv_len).collect();
        let mut warmed = false;
        for pos in 0..=max_pos {
            let bkl = self.bucket_for(pos);
            if !seen.insert(bkl) {
                continue;
            }
            // cuda-new captures in thread-local mode (the legacy backend used
            // relaxed mode, which tolerates cuBLAS allocating its workspace
            // mid-capture). Run the forward once eagerly so every lazy cuBLAS
            // resource exists before recording. The run is harmless: it
            // replays the token/position currently in the mapped control
            // buffers, so the K/V row it writes is either position 0 of a
            // fresh cache (overwritten by prefill) or a bit-identical rewrite
            // of the last decoded token's row.
            if !warmed {
                let eager = self.forward_eager(ctx, weights, kv, bkl);
                self.settle_launch(backend, eager)?;
                backend.synchronize()?;
                warmed = true;
            }
            let graph = self.capture(backend, weights, kv, bkl)?;
            self.buckets.push(BucketGraph {
                bucket_kv_len: bkl,
                graph,
            });
        }
        Ok(())
    }

    pub fn decode(
        &mut self,
        backend: &CudaBackend,
        weights: &DecodeGraphWeights,
        kv: &mut dyn KvCache,
        token: u32,
        pos: u32,
    ) -> Result<Tensor> {
        super::config::validate_kv_capacity(pos as usize, 1, self.config.max_seq_len)?;
        if pos as usize != kv.seq_len() {
            return Err(Error::Other(format!(
                "MiniCPM5 start_pos {pos} does not match KV cursor {}",
                kv.seq_len()
            )));
        }
        let ctx = backend.context();
        let bucket_kv_len = self.bucket_for(pos);
        let vocab = self.config.vocab_size;
        let have = self
            .buckets
            .iter()
            .any(|b| b.bucket_kv_len == bucket_kv_len);

        if !have {
            self.bind_controls(token, pos)?;
            let eager = self.forward_eager(ctx, weights, kv, bucket_kv_len);
            self.settle_launch(backend, eager)?;
            backend.synchronize()?;
            let logits = device_logits(ctx, &self.workspace, vocab)?;

            let graph = self.capture(backend, weights, kv, bucket_kv_len)?;
            self.buckets.push(BucketGraph {
                bucket_kv_len,
                graph,
            });
            return Ok(logits);
        }

        self.bind_controls(token, pos)?;
        // APXINF_NO_GRAPH: bypass graph replay and re-run the layer loop live.
        // Lets nsys see every per-token kernel (graph-replayed ops are
        // undercounted in the CUPTI activity trace). Profiling-only — do not
        // use in production (loses the launch-overhead amortization).
        let launched = if std::env::var("APXINF_NO_GRAPH")
            .map(|v| !v.is_empty())
            .unwrap_or(false)
        {
            self.forward_eager(ctx, weights, kv, bucket_kv_len)
        } else {
            self.buckets
                .iter()
                .find(|bucket| bucket.bucket_kv_len == bucket_kv_len)
                .unwrap()
                .graph
                .replay()
        };
        self.settle_launch(backend, launched)?;
        // Sampling is enqueued on this same CUDA stream. Its tiny D2H result
        // is the only synchronization needed in the steady-state loop. Mapped
        // token/position slots still wait on `param_consumed` before reuse, so
        // a continuous forward without sampling cannot overwrite in-flight
        // parameters. Logits are copied out so a kept Tensor survives the
        // next decode.
        device_logits(ctx, &self.workspace, vocab)
    }
}

#[cfg(test)]
mod control_tests {
    use super::{DecodeGraph, DecodeGraphConfig, FAIL_PUBLISH};
    use crate::accelerator::{create_backend, downcast_cuda_new};
    use apxinf_core::{Device, DType, Error};

    fn tiny_graph() -> (std::sync::Arc<dyn apxinf_core::Backend>, DecodeGraph) {
        let backend = create_backend(Device::Cuda(0)).unwrap();
        let cb = downcast_cuda_new(&*backend).expect("cuda-new");
        let cfg = DecodeGraphConfig::llama_like(
            1, 2, 1, 8, 16, 32, 8, 64, 10_000.0, 1e-5, DType::BF16,
        );
        let graph = DecodeGraph::new(cb, cfg).unwrap();
        (backend, graph)
    }

    #[test]
    fn launch_error_waits_before_mapped_reuse() {
        let (backend, mut graph) = tiny_graph();
        let cb = downcast_cuda_new(&*backend).unwrap();
        graph.bind_controls(1, 0).unwrap();
        let error = graph
            .settle_launch(cb, Err(Error::Other("injected launch failure".into())))
            .unwrap_err();
        assert!(error.to_string().contains("injected launch failure"), "{error}");
        graph.bind_controls(2, 1).unwrap();
    }

    #[test]
    fn publish_failure_after_launch_still_synchronizes() {
        let (backend, mut graph) = tiny_graph();
        let cb = downcast_cuda_new(&*backend).unwrap();
        graph.bind_controls(1, 0).unwrap();
        FAIL_PUBLISH.with(|f| f.set(true));
        let error = graph.settle_launch(cb, Ok(())).unwrap_err();
        assert!(error.to_string().contains("injected publish failure"), "{error}");
        graph.bind_controls(2, 1).unwrap();
    }

    #[test]
    fn cold_prewarm_failure_keeps_mapped_token_for_queued_reader() {
        use super::{
            inject_fail_after_embedding, DecodeGraphWeights, DecodeLayerWeights, STREAM_DELAY,
            TOKEN_SNAPSHOT,
        };
        use apxinf_core::{Backend as _, Tensor};
        use apxinf_cuda_new::CudaBuffer;

        let (backend, mut graph) = tiny_graph();
        let cb = downcast_cuda_new(&*backend).unwrap();
        let upload = |shape: Vec<usize>| {
            backend
                .to_device(&Tensor::zeros(shape, DType::BF16))
                .unwrap()
        };
        let embed = upload(vec![64, 16]);
        let hidden = upload(vec![16]);
        let wq = upload(vec![16, 16]);
        let wk = upload(vec![16, 8]);
        let wv = upload(vec![16, 8]);
        let wo = upload(vec![16, 16]);
        let wg = upload(vec![16, 32]);
        let wu = upload(vec![16, 32]);
        let wd = upload(vec![32, 16]);
        let out_w = upload(vec![16, 64]);
        let weights = DecodeGraphWeights {
            token_embedding: &embed,
            layers: vec![DecodeLayerWeights {
                attn_norm_weight: &hidden,
                wq: &wq,
                wk: &wk,
                wv: &wv,
                wo: &wo,
                ffn_norm_weight: &hidden,
                w_gate: &wg,
                w_up: &wu,
                w_down: &wd,
                q_norm_weight: None,
                k_norm_weight: None,
                qkv_packed: None,
                gate_up_packed: None,
                gate_up_fused: None,
            }],
            output_norm_weight: &hidden,
            output_weight: &out_w,
        };
        let mut kv = backend.create_kv_cache(1, 1, 8, 64);
        let delay = CudaBuffer::alloc(64 * 1024 * 1024, cb.device_id()).unwrap();
        let snapshot = CudaBuffer::alloc(4, cb.device_id()).unwrap();
        STREAM_DELAY.with(|slot| *slot.borrow_mut() = Some(delay));
        TOKEN_SNAPSHOT.with(|slot| *slot.borrow_mut() = Some(snapshot.clone()));

        graph.bind_controls(0, 0).unwrap();
        inject_fail_after_embedding();
        let error = graph.prewarm(cb, &weights, &mut *kv, 0).unwrap_err();
        assert!(
            error.to_string().contains("injected post-embedding failure"),
            "{error}"
        );
        graph.bind_controls(7, 0).unwrap();
        cb.synchronize().unwrap();
        let mut bytes = [0u8; 4];
        snapshot.copy_to_host(&mut bytes).unwrap();
        assert_eq!(
            u32::from_le_bytes(bytes),
            0,
            "queued reader must still observe the prewarm token"
        );
        STREAM_DELAY.with(|slot| *slot.borrow_mut() = None);
        TOKEN_SNAPSHOT.with(|slot| *slot.borrow_mut() = None);
    }
}
