//! Whisper decoder (eager), matching `transformers` 4.57.3
//! `WhisperDecoder.forward` in F16 on CUDA.
//!
//! Pipeline: `embed_tokens[ids] + positions[past:past+T]` (no embed scale —
//! `scale_embedding` is false) -> 4 pre-norm layers -> final LayerNorm ->
//! `proj_out` (tied vocabulary projection). Per layer:
//! LN1 (self_attn_layer_norm) -> self-attention over the KV cache (Q
//! pre-scaled by 0.125, attention scale 1.0, causal) -> o-proj -> residual
//! add with F16 clamp; LN3 (encoder_attn_layer_norm) -> cross-attention
//! (Q from the current token, K/V projected once from the encoder memory
//! and cached) -> cross_o -> residual add; LN2 (final_layer_norm) -> fc1 ->
//! exact GELU -> fc2 -> residual add.
//!
//! The self-attention KV cache is `[1, 448, 20, 64]` per layer (decoder
//! max_target_positions); the cross-attention K/V are `[1, 1500, 20, 64]`
//! per layer, computed once per encoder memory and reused for every token.

use apxinf_core::{Device, Error, Result, Shape, Tensor};
use apxinf_cuda_new::ops::{AttentionArgs, AttentionMask, KvCacheAttentionArgs, KvCacheDecodeMeta};
use apxinf_cuda_new::{
    whisper_add, whisper_add_layer_norm, whisper_argmax, whisper_cross_attn_reorder,
    whisper_embed_add, whisper_embed_add_layer_norm, whisper_gather, whisper_gather_into,
    whisper_gemv, whisper_gemv_supported, whisper_qkv_split, whisper_qkv_split_into,
    whisper_qkv_split_scale_append_into, whisper_qkv_split_scale_into, whisper_scale, CudaBuffer,
    CudaContext as Context, HostMappedBuffer,
};

use super::encoder::ENC_FRAMES;
use super::ops::{self, DTYPE};
use super::weights::Weights;

use super::shape::{CROSS_SPLITS, HEAD_DIM, HEADS};

/// Decoder `max_target_positions`, re-exported for tests and the graph layer.
pub use super::shape::MAX_TARGET_POSITIONS;

const Q_SCALE: f32 = 0.125; // head_dim^-0.5; exact power of two in F16
const LN_EPS: f32 = 1e-5;

/// Per-layer decoder state: a self-attention KV cache (capacity 448) and
/// the cross-attention K/V projected from one encoder memory (1500 tokens).
pub struct DecoderLayerCache {
    pub self_k: Tensor,
    pub self_v: Tensor,
    pub cross_k: Tensor,
    pub cross_v: Tensor,
    /// Head-major `[20, 1500, 64]` copies of `cross_k`/`cross_v`, written by
    /// the encoder bind when the decode cross-attention layout selects them.
    pub cross_k_reorder: Tensor,
    pub cross_v_reorder: Tensor,
    /// Fixed-address split-KV scratch for the decode cross-attention.
    pub cross_acc: Tensor,
    pub cross_ml: Tensor,
    /// Fixed-address `[valid_key_tokens, query_start]` words for the
    /// capacity-keyed self-attention decode execution.
    pub decode_meta: KvCacheDecodeMeta,
}

/// Greedy decoding state for one sequence.
pub struct DecodeState {
    pub tokens: Vec<i32>,
    /// Number of tokens whose self-attention K/V are valid in the cache.
    pub valid: usize,
}

pub struct Decoder {
    num_layers: usize,
}

impl Decoder {
    pub fn new(num_layers: usize) -> Self {
        Self { num_layers }
    }

    /// Allocate the per-layer caches. The cross-attention K/V stay zero
    /// until [`Self::bind_encoder`] projects them from an encoder memory.
    pub fn alloc_caches(&self, ctx: &Context) -> Result<Vec<DecoderLayerCache>> {
        let mut caches = Vec::with_capacity(self.num_layers);
        for _ in 0..self.num_layers {
            let self_k = ops::alloc(ctx, &[1, MAX_TARGET_POSITIONS, HEADS, HEAD_DIM])?;
            let self_v = ops::alloc(ctx, &[1, MAX_TARGET_POSITIONS, HEADS, HEAD_DIM])?;
            let cross_k = ops::alloc(ctx, &[1, ENC_FRAMES, HEADS, HEAD_DIM])?;
            let cross_v = ops::alloc(ctx, &[1, ENC_FRAMES, HEADS, HEAD_DIM])?;
            let cross_k_reorder = ops::alloc(ctx, &[HEADS, ENC_FRAMES, HEAD_DIM])?;
            let cross_v_reorder = ops::alloc(ctx, &[HEADS, ENC_FRAMES, HEAD_DIM])?;
            let cross_acc = ctx.allocate_output(
                Shape::new(vec![CROSS_SPLITS, HEADS, HEAD_DIM]),
                apxinf_core::DType::F32,
            )?;
            let cross_ml = ctx.allocate_output(
                Shape::new(vec![CROSS_SPLITS, HEADS, 2]),
                apxinf_core::DType::F32,
            )?;
            let decode_meta = KvCacheDecodeMeta::new(ctx.device_id(), MAX_TARGET_POSITIONS)?;
            caches.push(DecoderLayerCache {
                self_k,
                self_v,
                cross_k,
                cross_v,
                cross_k_reorder,
                cross_v_reorder,
                cross_acc,
                cross_ml,
                decode_meta,
            });
        }
        Ok(caches)
    }

    /// Project the cross-attention K/V for every layer from the encoder
    /// memory `[1, 1500, 1280]` and write them into the caches. Must run
    /// once per encoder memory, before the first decode step.
    pub fn bind_encoder(
        &self,
        ctx: &Context,
        weights: &mut Weights,
        caches: &mut [DecoderLayerCache],
        memory: &Tensor,
    ) -> Result<()> {
        let dims = memory.shape().dims().to_vec();
        if dims != [1, ENC_FRAMES, 1280] || memory.dtype() != DTYPE {
            return Err(Error::Other(format!(
                "decoder expects encoder memory [1, 1500, 1280] F16, got {dims:?} {:?}",
                memory.dtype()
            )));
        }
        if memory.device() != Device::Cuda(ctx.device_id()) {
            return Err(Error::Other(format!(
                "decoder expects encoder memory on {:?}, got {:?}",
                Device::Cuda(ctx.device_id()),
                memory.device()
            )));
        }
        if caches.len() != self.num_layers {
            return Err(Error::Other(format!(
                "decoder expects {} layer caches, got {}",
                self.num_layers,
                caches.len()
            )));
        }
        let flat = memory.reshape(Shape::new(vec![ENC_FRAMES, 1280]))?;
        for layer in 0..self.num_layers {
            let p = format!("decoder.layers.{layer}");
            let k_w = weights.get(ctx, &format!("{p}.cross_k.w"))?;
            // Cross-attn k_proj has NO bias in Whisper (only q/v do).
            let k = ops::gemm(ctx, &flat, &k_w, None)?;
            let k = k.reshape(Shape::new(vec![1, ENC_FRAMES, HEADS, HEAD_DIM]))?;
            let v_w = weights.get(ctx, &format!("{p}.cross_v.w"))?;
            let v_b = weights.get(ctx, &format!("{p}.cross_v.b"))?;
            let v = ops::gemm(ctx, &flat, &v_w, Some(&v_b))?;
            let v = v.reshape(Shape::new(vec![1, ENC_FRAMES, HEADS, HEAD_DIM]))?;
            // [1500, 1280] -> [1, 1500, 20, 64] view into the cache.
            copy_f16(ctx, &k, &caches[layer].cross_k)?;
            copy_f16(ctx, &v, &caches[layer].cross_v)?;
        }
        reorder_cross(ctx, caches)?;
        Ok(())
    }

    /// Embedding for token positions `[past, past+T)`: gather + learned
    /// positions, `[T, 1280]` F16.
    pub(crate) fn embed(
        &self,
        ctx: &Context,
        weights: &mut Weights,
        ids: &Tensor,
        past: usize,
        tokens: usize,
    ) -> Result<Tensor> {
        let table = weights.get(ctx, "decoder.embed_tokens")?;
        let gathered = whisper_gather(ctx, &table, ids, tokens)?;
        let positions = weights.get(ctx, "decoder.positions")?;
        let pos_dims = positions.shape().dims().to_vec();
        if pos_dims != [MAX_TARGET_POSITIONS, 1280] {
            return Err(Error::Other(format!(
                "decoder positions must be [448, 1280], got {pos_dims:?}"
            )));
        }
        // positions[past:past+T, :] view.
        let pos_rows = view_rows(&positions, past, tokens, 1280)?;
        add_clamped(ctx, &gathered, &pos_rows)
    }

    /// One decoder layer over `[T, 1280]` input. `position` is the cache
    /// index of the first token (query_start); self-attention reads
    /// `[0, position+T)` from the cache. Returns the layer output and
    /// mutates the self-attention cache (K/V for the new tokens).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn layer(
        &self,
        ctx: &Context,
        weights: &mut Weights,
        caches: &mut [DecoderLayerCache],
        layer: usize,
        input: &Tensor,
        position: usize,
        mut debug: Option<&mut Vec<Tensor>>,
    ) -> Result<Tensor> {
        if layer >= self.num_layers || caches.len() < self.num_layers {
            return Err(Error::Other(format!(
                "decoder layer {layer} out of range for {} layers and {} caches",
                self.num_layers,
                caches.len()
            )));
        }
        let p = format!("decoder.layers.{layer}");
        let dims = input.shape().dims().to_vec();
        if dims.len() != 2 || dims[0] == 0 {
            return Err(Error::Other(format!(
                "decoder layer input must be [tokens, 1280], got {dims:?}"
            )));
        }
        let tokens = dims[0];

        // --- Self-attention block ---
        let residual = input.clone();
        let ln1_w = weights.get(ctx, &format!("{p}.ln1.w"))?;
        let ln1_b = weights.get(ctx, &format!("{p}.ln1.b"))?;
        let normed = ops::layer_norm(ctx, input, &ln1_w, &ln1_b, LN_EPS)?;

        let qkv_w = weights.get(ctx, &format!("{p}.qkv.w"))?;
        let qkv_b = weights.get(ctx, &format!("{p}.qkv.b"))?;
        let qkv = ops::gemm(ctx, &normed, &qkv_w, Some(&qkv_b))?; // [T, 3E]
        let (mut q, k, v) = whisper_qkv_split(ctx, &qkv, 1, tokens, HEADS, HEAD_DIM)?;
        whisper_scale(ctx, &mut q, Q_SCALE)?;

        // Write K/V into the cache at [position, position+tokens).
        let embed = HEADS * HEAD_DIM;
        let k_rows = k.reshape(Shape::new(vec![1, tokens, HEADS, HEAD_DIM]))?;
        let v_rows = v.reshape(Shape::new(vec![1, tokens, HEADS, HEAD_DIM]))?;
        {
            let cache_k = cache_rows_f16(&caches[layer].self_k, position, tokens)?;
            let cache_v = cache_rows_f16(&caches[layer].self_v, position, tokens)?;
            copy_f16(ctx, &k_rows, &cache_k)?;
            copy_f16(ctx, &v_rows, &cache_v)?;
        }

        // Attention over the valid cache rows [0, position+tokens).
        // Prefill (position 0, T>1) is causal over the T keys; a decode
        // step (T==1) attends all valid rows, where None is equivalent.
        let valid = position + tokens;
        if position != 0 && tokens > 1 {
            return Err(Error::Other(format!(
                "decoder layer {layer}: chunked multi-token forward at position {position} unsupported"
            )));
        }
        let mut attn_out = ops::alloc(ctx, &[1, tokens, HEADS, HEAD_DIM])?;
        if tokens == 1 {
            // Decode: attend the full-capacity cache through the fixed
            // host-mapped [valid_key_tokens, query_start] words, so the
            // execution key is stable across steps.
            let mut args = KvCacheAttentionArgs::new(
                &q,
                &caches[layer].self_k,
                &caches[layer].self_v,
                &mut attn_out,
            )
            .with_decode_meta(&caches[layer].decode_meta);
            args.valid_key_tokens = valid;
            args.query_start = position;
            args.scale = 1.0;
            apxinf_cuda_new::ops::kv_cache_attention(ctx, args)
                .map_err(|e| Error::Other(format!("decoder layer {layer} self-attn: {e}")))?;
        } else {
            // Prefill: attend the freshly split K/V directly (the cache
            // rows were just written from them).
            apxinf_cuda_new::ops::attention(
                ctx,
                AttentionArgs {
                    mask: AttentionMask::Causal,
                    scale: 1.0,
                    ..AttentionArgs::new(&q, &k_rows, &v_rows, &mut attn_out)
                },
            )
            .map_err(|e| Error::Other(format!("decoder layer {layer} self-attn: {e}")))?;
        }
        let attn_flat = attn_out.reshape(Shape::new(vec![tokens, embed]))?;

        let o_w = weights.get(ctx, &format!("{p}.o.w"))?;
        let o_b = weights.get(ctx, &format!("{p}.o.b"))?;
        let projected = ops::gemm(ctx, &attn_flat, &o_w, Some(&o_b))?;
        let attn_residual = add_clamped(ctx, &residual, &projected)?;
        if let Some(d) = debug.as_deref_mut() {
            d.push(attn_residual.clone());
        }

        // --- Cross-attention block ---
        let residual2 = attn_residual.clone();
        // Converter naming: ln2 = encoder_attn (cross), ln3 = final (MLP).
        let ln3_w = weights.get(ctx, &format!("{p}.ln2.w"))?;
        let ln3_b = weights.get(ctx, &format!("{p}.ln2.b"))?;
        let normed2 = ops::layer_norm(ctx, &attn_residual, &ln3_w, &ln3_b, LN_EPS)?;

        let premul_cq = ops::fuse_cq_scale();
        announce_cq_scale(premul_cq);
        let cq_w = if premul_cq {
            weights.get_scaled(ctx, &format!("{p}.cross_q.w"), Q_SCALE)?
        } else {
            weights.get(ctx, &format!("{p}.cross_q.w"))?
        };
        let cq_b = if premul_cq {
            weights.get_scaled(ctx, &format!("{p}.cross_q.b"), Q_SCALE)?
        } else {
            weights.get(ctx, &format!("{p}.cross_q.b"))?
        };
        let cq = ops::gemm(ctx, &normed2, &cq_w, Some(&cq_b))?; // [T, E]
        let mut q2 = cq.reshape(Shape::new(vec![1, tokens, HEADS, HEAD_DIM]))?;
        if !premul_cq {
            whisper_scale(ctx, &mut q2, Q_SCALE)?;
        }

        let mut cross_out = ops::alloc(ctx, &[1, tokens, HEADS, HEAD_DIM])?;
        announce_decode_attn(ops::decode_attn());
        {
            let cache = &mut caches[layer];
            ops::cross_attention_into(
                ctx,
                &q2,
                &cache.cross_k,
                &cache.cross_v,
                Some((&cache.cross_k_reorder, &cache.cross_v_reorder)),
                &mut cross_out,
                &mut cache.cross_acc,
                &mut cache.cross_ml,
            )
            .map_err(|e| Error::Other(format!("decoder layer {layer} cross-attn: {e}")))?;
        }
        let cross_flat = cross_out.reshape(Shape::new(vec![tokens, embed]))?;
        let co_w = weights.get(ctx, &format!("{p}.cross_o.w"))?;
        let co_b = weights.get(ctx, &format!("{p}.cross_o.b"))?;
        let cross_projected = ops::gemm(ctx, &cross_flat, &co_w, Some(&co_b))?;
        let cross_residual = add_clamped(ctx, &residual2, &cross_projected)?;
        if let Some(d) = debug.as_deref_mut() {
            d.push(cross_residual.clone());
        }

        // --- FFN block ---
        let residual3 = cross_residual.clone();
        let ln2_w = weights.get(ctx, &format!("{p}.ln3.w"))?;
        let ln2_b = weights.get(ctx, &format!("{p}.ln3.b"))?;
        let normed3 = ops::layer_norm(ctx, &cross_residual, &ln2_w, &ln2_b, LN_EPS)?;

        let fc1_w = weights.get(ctx, &format!("{p}.fc1.w"))?;
        let fc1_b = weights.get(ctx, &format!("{p}.fc1.b"))?;
        let inner = ops::gemm(ctx, &normed3, &fc1_w, Some(&fc1_b))?;
        let inner = ops::gelu_exact(ctx, &inner)?;
        let fc2_w = weights.get(ctx, &format!("{p}.fc2.w"))?;
        let fc2_b = weights.get(ctx, &format!("{p}.fc2.b"))?;
        let outer = ops::gemm(ctx, &inner, &fc2_w, Some(&fc2_b))?;

        add_clamped(ctx, &residual3, &outer)
    }

    /// Full forward over the token range `[past, past+T)` given `ids`
    /// (device I32 `[T]`): returns the final-hidden `[T, 1280]` and the
    /// logits `[T, 51866]`. Updates the self-attention caches.
    #[allow(clippy::too_many_arguments)]
    pub fn forward(
        &self,
        ctx: &Context,
        weights: &mut Weights,
        caches: &mut [DecoderLayerCache],
        ids: &Tensor,
        past: usize,
    ) -> Result<(Tensor, Tensor)> {
        let dims = ids.shape().dims().to_vec();
        if dims.len() != 1 || dims[0] == 0 {
            return Err(Error::Other(format!(
                "decoder ids must be [tokens] I32, got {dims:?}"
            )));
        }
        let tokens = dims[0];
        let mut logits = ops::alloc(ctx, &[tokens, super::generation::VOCAB])?;
        let hidden = self.forward_into(ctx, weights, caches, ids, past, &mut logits)?;
        Ok((hidden, logits))
    }

    /// [`Self::forward`] writing the logits into a caller-owned
    /// `[T, 51866]` F16 buffer (a persistent session buffer whose address
    /// must stay fixed); returns the final-hidden `[T, 1280]`.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_into(
        &self,
        ctx: &Context,
        weights: &mut Weights,
        caches: &mut [DecoderLayerCache],
        ids: &Tensor,
        past: usize,
        logits: &mut Tensor,
    ) -> Result<Tensor> {
        let id_dims = ids.shape().dims().to_vec();
        if id_dims.len() != 1 || id_dims[0] == 0 {
            return Err(Error::Other(format!(
                "decoder ids must be [tokens] I32, got {id_dims:?}"
            )));
        }
        let tokens = id_dims[0];
        if ids.dtype() != apxinf_core::DType::I32
            || ids.device() != Device::Cuda(ctx.device_id())
        {
            return Err(Error::Other(format!(
                "decoder ids must be I32 on {:?}, got {:?} {:?}",
                Device::Cuda(ctx.device_id()),
                ids.dtype(),
                ids.device()
            )));
        }
        let end = past.checked_add(tokens).ok_or_else(|| {
            Error::Other(format!("decoder position {past}+{tokens} overflows"))
        })?;
        if end > MAX_TARGET_POSITIONS {
            return Err(Error::Other(format!(
                "decoder position {past}+{tokens} exceeds {MAX_TARGET_POSITIONS}"
            )));
        }
        if caches.len() != self.num_layers {
            return Err(Error::Other(format!(
                "decoder expects {} layer caches, got {}",
                self.num_layers,
                caches.len()
            )));
        }
        if logits.device() != Device::Cuda(ctx.device_id()) {
            return Err(Error::Other(format!(
                "decoder logits buffer must be on {:?}, got {:?}",
                Device::Cuda(ctx.device_id()),
                logits.device()
            )));
        }
        if logits.dtype() != DTYPE || logits.shape().dims() != [tokens, super::generation::VOCAB] {
            return Err(Error::Other(format!(
                "decoder logits buffer must be [{tokens}, {}] {DTYPE:?}, got {:?} {:?}",
                super::generation::VOCAB,
                logits.shape().dims(),
                logits.dtype()
            )));
        }
        let mut hidden = self.embed(ctx, weights, ids, past, tokens)?;
        for layer in 0..self.num_layers {
            hidden = self.layer(ctx, weights, caches, layer, &hidden, past, None)?;
        }
        let final_w = weights.get(ctx, "decoder.final_ln.w")?;
        let final_b = weights.get(ctx, "decoder.final_ln.b")?;
        let hidden = ops::layer_norm(ctx, &hidden, &final_w, &final_b, LN_EPS)?;
        let proj_w = weights.get(ctx, "proj_out.w")?;
        ops::gemm_into(ctx, &hidden, &proj_w, None, logits)?;
        Ok(hidden)
    }

    /// Greedy decode step for the token at cache position `position`
    /// (device I32 `[1]` id): returns the argmax token id (device I32
    /// `[1]` tensor) after updating the caches.
    pub fn step(
        &self,
        ctx: &Context,
        weights: &mut Weights,
        caches: &mut [DecoderLayerCache],
        ids: &Tensor,
        position: usize,
    ) -> Result<Tensor> {
        let (_, logits) = self.forward(ctx, weights, caches, ids, position)?;
        let index = ctx
            .allocate_output(Shape::new(vec![1]), apxinf_core::DType::I32)
            .map_err(|e| Error::Other(format!("argmax alloc: {e}")))?;
        whisper_argmax(ctx, &logits, &index)?;
        Ok(index)
    }
}

/// Fixed-address buffers for single-token decoder steps, allocated once per
/// model load so the relaxed session's operator cache keys recur across
/// transcriptions. Layer outputs ping-pong between `hid_a` and `hid_b`.
pub struct DecoderSpace {
    /// `[1, E]` embedding gather output.
    pub gather: Tensor,
    /// `[1, E]` layer output (even layers).
    pub hid_a: Tensor,
    /// `[1, E]` layer output (odd layers).
    pub hid_b: Tensor,
    /// `[1, E]` LayerNorm output (reused by all three LNs).
    pub ln: Tensor,
    /// `[1, 3E]` packed QKV projection.
    pub qkv: Tensor,
    /// `[1, 1, H, D]` self-attention Q/K/V.
    pub q: Tensor,
    pub k: Tensor,
    pub v: Tensor,
    /// `[1, 1, H, D]` self-attention output.
    pub attn: Tensor,
    /// `[1, E]` self-attention out-projection.
    pub proj: Tensor,
    /// `[1, E]` self-attention residual sum.
    pub res1: Tensor,
    /// `[1, E]` cross-attention query projection.
    pub cq: Tensor,
    /// `[1, 1, H, D]` cross-attention output.
    pub cross_attn: Tensor,
    /// `[1, E]` cross-attention out-projection.
    pub cross_proj: Tensor,
    /// `[1, E]` cross-attention residual sum.
    pub res2: Tensor,
    /// `[1, 4E]` fc1 output.
    pub fc_in: Tensor,
    /// `[1, 4E]` GELU(fc1).
    pub gelu: Tensor,
    /// `[1, E]` fc2 output.
    pub ffn: Tensor,
    /// `[1, E]` final LayerNorm output.
    pub final_hidden: Tensor,
    /// `[1, E]` learned-position row at the current decode position.
    pub pos_row: Tensor,
    /// `[1]` I32 decode position (embedding gather index and KV cache row).
    pub pos_ids: Tensor,
    /// `MAX_TARGET_POSITIONS` u32 staging words for `pos_ids`.
    pub pos_staging: HostMappedBuffer,
}

impl DecoderSpace {
    pub fn new(ctx: &Context) -> Result<Self> {
        let f16_alloc = |dims: &[usize], label: &str| -> Result<Tensor> {
            ctx.allocate_output(Shape::new(dims.to_vec()), DTYPE)
                .map_err(|e| Error::Other(format!("whisper decoder space {label}: {e}")))
        };
        let embed = HEADS * HEAD_DIM;
        let head = [1, 1, HEADS, HEAD_DIM];
        Ok(Self {
            gather: f16_alloc(&[1, embed], "gather")?,
            hid_a: f16_alloc(&[1, embed], "hid_a")?,
            hid_b: f16_alloc(&[1, embed], "hid_b")?,
            ln: f16_alloc(&[1, embed], "ln")?,
            qkv: f16_alloc(&[1, 3 * embed], "qkv")?,
            q: f16_alloc(&head, "q")?,
            k: f16_alloc(&head, "k")?,
            v: f16_alloc(&head, "v")?,
            attn: f16_alloc(&head, "attn")?,
            proj: f16_alloc(&[1, embed], "proj")?,
            res1: f16_alloc(&[1, embed], "res1")?,
            cq: f16_alloc(&[1, embed], "cq")?,
            cross_attn: f16_alloc(&head, "cross_attn")?,
            cross_proj: f16_alloc(&[1, embed], "cross_proj")?,
            res2: f16_alloc(&[1, embed], "res2")?,
            fc_in: f16_alloc(&[1, 4 * embed], "fc_in")?,
            gelu: f16_alloc(&[1, 4 * embed], "gelu")?,
            ffn: f16_alloc(&[1, embed], "ffn")?,
            final_hidden: f16_alloc(&[1, embed], "final_hidden")?,
            pos_row: f16_alloc(&[1, embed], "pos_row")?,
            pos_ids: ctx
                .allocate_output(Shape::new(vec![1]), apxinf_core::DType::I32)
                .map_err(|e| Error::Other(format!("whisper decoder space pos_ids: {e}")))?,
            pos_staging: HostMappedBuffer::alloc(
                MAX_TARGET_POSITIONS * std::mem::size_of::<u32>(),
                ctx.device_id(),
            )
            .map_err(|e| Error::Other(format!("whisper decoder space pos staging: {e}")))?,
        })
    }

    /// Publish `position` for the next decode step: the host writes the
    /// staging word and copies it (stream-ordered, 4 B) into the device
    /// `[1]` I32 that the embedding gather and the KV row appends read.
    pub fn set_position(&self, ctx: &Context, position: usize) -> Result<()> {
        self.write_position_staging(position, position)?;
        let ids = CudaBuffer::from_tensor(&self.pos_ids).map_err(Error::Cuda)?;
        ids.copy_from_host_async(
            ctx,
            0,
            &self.pos_staging,
            position * std::mem::size_of::<u32>(),
            std::mem::size_of::<u32>(),
        )
        .map_err(Error::Cuda)
    }

    /// Rewrite staging slot `slot` with `position` (host side only).
    pub fn write_position_staging(&self, slot: usize, position: usize) -> Result<()> {
        let position = u32::try_from(position)
            .map_err(|_| Error::Other("decode position exceeds u32".into()))?;
        self.pos_staging
            .write_u32s_at(slot, &[position])
            .map_err(Error::Cuda)
    }
}

impl Decoder {
    /// [`Self::bind_encoder`] with the cross-attention K/V projections
    /// written straight into the cache slots (no intermediate buffer and no
    /// device copy).
    pub fn bind_encoder_into(
        &self,
        ctx: &Context,
        weights: &mut Weights,
        caches: &mut [DecoderLayerCache],
        memory: &Tensor,
    ) -> Result<()> {
        let dims = memory.shape().dims().to_vec();
        if dims != [1, ENC_FRAMES, 1280] || memory.dtype() != DTYPE {
            return Err(Error::Other(format!(
                "decoder expects encoder memory [1, 1500, 1280] F16, got {dims:?} {:?}",
                memory.dtype()
            )));
        }
        if memory.device() != Device::Cuda(ctx.device_id()) {
            return Err(Error::Other(format!(
                "decoder expects encoder memory on {:?}, got {:?}",
                Device::Cuda(ctx.device_id()),
                memory.device()
            )));
        }
        if caches.len() != self.num_layers {
            return Err(Error::Other(format!(
                "decoder expects {} layer caches, got {}",
                self.num_layers,
                caches.len()
            )));
        }
        let flat = memory.reshape(Shape::new(vec![ENC_FRAMES, 1280]))?;
        for layer in 0..self.num_layers {
            let p = format!("decoder.layers.{layer}");
            let k_w = weights.get(ctx, &format!("{p}.cross_k.w"))?;
            let mut k_flat = cache_flat_f16(&caches[layer].cross_k)?;
            ops::gemm_into(ctx, &flat, &k_w, None, &mut k_flat)?;
            let v_w = weights.get(ctx, &format!("{p}.cross_v.w"))?;
            let v_b = weights.get(ctx, &format!("{p}.cross_v.b"))?;
            let mut v_flat = cache_flat_f16(&caches[layer].cross_v)?;
            ops::gemm_into(ctx, &flat, &v_w, Some(&v_b), &mut v_flat)?;
        }
        reorder_cross(ctx, caches)?;
        Ok(())
    }

    /// [`Self::embed`] over a caller-owned [`DecoderSpace`] (single token).
    pub(crate) fn embed_into(
        &self,
        ctx: &Context,
        weights: &mut Weights,
        ids: &Tensor,
        past: usize,
        tokens: usize,
        space: &mut DecoderSpace,
        out: &mut Tensor,
    ) -> Result<()> {
        if tokens != 1 {
            return Err(Error::Other(format!(
                "decoder embed_into supports one token per step, got {tokens}"
            )));
        }
        let fuse_ln = ops::fuse_embed_ln();
        let fuse_embed = fuse_ln || ops::fuse_embed();
        let table = weights.get(ctx, "decoder.embed_tokens")?;
        if !fuse_embed {
            whisper_gather_into(ctx, &table, ids, tokens, &mut space.gather)?;
        }
        let positions = weights.get(ctx, "decoder.positions")?;
        let pos_dims = positions.shape().dims().to_vec();
        if pos_dims != [MAX_TARGET_POSITIONS, 1280] {
            return Err(Error::Other(format!(
                "decoder positions must be [448, 1280], got {pos_dims:?}"
            )));
        }
        // Publish the position, then gather the learned-position row
        // with a device-side row index, so a captured step covers every
        // position. Inside a WHILE decode body the device advance step owns
        // `pos_ids`; issuing the 4 B H2D here would capture a host write into
        // the body and fight that step.
        if !apxinf_cuda_new::device_meta() {
            space.set_position(ctx, past)?;
        }
        if fuse_ln {
            let ln1_w = weights.get(ctx, "decoder.layers.0.ln1.w")?;
            let ln1_b = weights.get(ctx, "decoder.layers.0.ln1.b")?;
            return whisper_embed_add_layer_norm(
                ctx,
                &table,
                ids,
                &positions,
                &space.pos_ids,
                &ln1_w,
                &ln1_b,
                out,
                &mut space.ln,
                LN_EPS,
            );
        }
        if fuse_embed {
            return whisper_embed_add(ctx, &table, ids, &positions, &space.pos_ids, out);
        }
        whisper_gather_into(ctx, &positions, &space.pos_ids, tokens, &mut space.pos_row)?;
        ops::add_into(ctx, &space.gather, &space.pos_row, out)
    }

    /// One decoder layer over a single-token `[1, E]` input, writing `out`
    /// (a caller-owned buffer distinct from `input`). With `normed_input`,
    /// `space.ln` already holds LN1(input) from the previous layer's fused
    /// boundary.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn layer_ws(
        &self,
        ctx: &Context,
        weights: &mut Weights,
        caches: &mut [DecoderLayerCache],
        layer: usize,
        input: &Tensor,
        position: usize,
        graph_meta: bool,
        space: &mut DecoderSpace,
        out: &Tensor,
        normed_input: bool,
        tail: DecoderTail,
    ) -> Result<()> {
        if layer >= self.num_layers || caches.len() < self.num_layers {
            return Err(Error::Other(format!(
                "decoder layer {layer} out of range for {} layers and {} caches",
                self.num_layers,
                caches.len()
            )));
        }
        let p = format!("decoder.layers.{layer}");
        let dims = input.shape().dims().to_vec();
        if dims.len() != 2 {
            return Err(Error::Other(format!(
                "decoder layer_ws input must be [1, 1280], got {dims:?}"
            )));
        }
        let tokens = dims[0];
        if tokens != 1 {
            return Err(Error::Other(format!(
                "decoder layer_ws supports one token per step, got {tokens}"
            )));
        }
        let embed = HEADS * HEAD_DIM;

        // --- Self-attention block ---
        if !normed_input {
            let ln1_w = weights.get(ctx, &format!("{p}.ln1.w"))?;
            let ln1_b = weights.get(ctx, &format!("{p}.ln1.b"))?;
            ops::layer_norm_into(ctx, input, &ln1_w, &ln1_b, LN_EPS, &mut space.ln)?;
        }

        let qkv_w = weights.get(ctx, &format!("{p}.qkv.w"))?;
        let qkv_b = weights.get(ctx, &format!("{p}.qkv.b"))?;
        ops::gemm_into(ctx, &space.ln, &qkv_w, Some(&qkv_b), &mut space.qkv)?;
        announce_split_append(ops::fuse_split_append());
        if ops::fuse_split_append() {
            // Split + Q scale + K/V row scatter in one launch; K/V go straight
            // into the layer cache rows this token owns.
            debug_assert_eq!(tokens, 1, "fused split+append writes exactly one row");
            whisper_qkv_split_scale_append_into(
                ctx,
                &space.qkv,
                1,
                tokens,
                HEADS,
                HEAD_DIM,
                Q_SCALE,
                &mut space.q,
                &mut space.k,
                &mut space.v,
                &caches[layer].self_k,
                &caches[layer].self_v,
                &space.pos_ids,
            )?;
        } else {
            if ops::fuse_qkv() {
                whisper_qkv_split_scale_into(
                    ctx,
                    &space.qkv,
                    1,
                    tokens,
                    HEADS,
                    HEAD_DIM,
                    Q_SCALE,
                    &mut space.q,
                    &mut space.k,
                    &mut space.v,
                )?;
            } else {
                whisper_qkv_split_into(
                    ctx,
                    &space.qkv,
                    1,
                    tokens,
                    HEADS,
                    HEAD_DIM,
                    &mut space.q,
                    &mut space.k,
                    &mut space.v,
                )?;
                whisper_scale(ctx, &mut space.q, Q_SCALE)?;
            }

            debug_assert_eq!(tokens, 1, "cache append dual writes exactly one row");
            apxinf_cuda_new::ops::cache_append_row_dual(
                ctx,
                &space.k,
                &space.v,
                &caches[layer].self_k,
                &caches[layer].self_v,
                &space.pos_ids,
            )?;
        }

        let valid = position + tokens;
        // Decode: attend the full-capacity cache through the fixed
        // host-mapped [valid_key_tokens, query_start] words, so the
        // execution key is stable across steps.
        let mut args = KvCacheAttentionArgs::new(
            &space.q,
            &caches[layer].self_k,
            &caches[layer].self_v,
            &mut space.attn,
        )
        .with_decode_meta(&caches[layer].decode_meta);
        args.valid_key_tokens = valid;
        args.query_start = position;
        args.scale = 1.0;
        args.graph_meta = graph_meta;
        apxinf_cuda_new::ops::kv_cache_attention(ctx, args)
            .map_err(|e| Error::Other(format!("decoder layer {layer} self-attn: {e}")))?;
        let attn_flat = space.attn.reshape(Shape::new(vec![tokens, embed]))?;

        let o_w = weights.get(ctx, &format!("{p}.o.w"))?;
        let o_b = weights.get(ctx, &format!("{p}.o.b"))?;
        ops::gemm_into(ctx, &attn_flat, &o_w, Some(&o_b), &mut space.proj)?;

        // --- Cross-attention block ---
        let ln3_w = weights.get(ctx, &format!("{p}.ln2.w"))?;
        let ln3_b = weights.get(ctx, &format!("{p}.ln2.b"))?;
        if ops::fuse_add_ln() {
            whisper_add_layer_norm(
                ctx,
                input,
                &space.proj,
                &ln3_w,
                &ln3_b,
                &mut space.res1,
                &mut space.ln,
                tokens,
                embed,
                LN_EPS,
            )?;
        } else {
            whisper_add(ctx, input, &space.proj, &mut space.res1)?;
            ops::layer_norm_into(ctx, &space.res1, &ln3_w, &ln3_b, LN_EPS, &mut space.ln)?;
        }

        let premul_cq = ops::fuse_cq_scale();
        announce_cq_scale(premul_cq);
        let cq_w = if premul_cq {
            weights.get_scaled(ctx, &format!("{p}.cross_q.w"), Q_SCALE)?
        } else {
            weights.get(ctx, &format!("{p}.cross_q.w"))?
        };
        let cq_b = if premul_cq {
            weights.get_scaled(ctx, &format!("{p}.cross_q.b"), Q_SCALE)?
        } else {
            weights.get(ctx, &format!("{p}.cross_q.b"))?
        };
        ops::gemm_into(ctx, &space.ln, &cq_w, Some(&cq_b), &mut space.cq)?;
        let mut q2 = space
            .cq
            .reshape(Shape::new(vec![1, tokens, HEADS, HEAD_DIM]))?;
        if !premul_cq {
            whisper_scale(ctx, &mut q2, Q_SCALE)?;
        }

        announce_decode_attn(ops::decode_attn());
        {
            let cache = &mut caches[layer];
            ops::cross_attention_into(
                ctx,
                &q2,
                &cache.cross_k,
                &cache.cross_v,
                Some((&cache.cross_k_reorder, &cache.cross_v_reorder)),
                &mut space.cross_attn,
                &mut cache.cross_acc,
                &mut cache.cross_ml,
            )
            .map_err(|e| Error::Other(format!("decoder layer {layer} cross-attn: {e}")))?;
        }
        let cross_flat = space.cross_attn.reshape(Shape::new(vec![tokens, embed]))?;
        let co_w = weights.get(ctx, &format!("{p}.cross_o.w"))?;
        let co_b = weights.get(ctx, &format!("{p}.cross_o.b"))?;
        ops::gemm_into(ctx, &cross_flat, &co_w, Some(&co_b), &mut space.cross_proj)?;

        // --- FFN block ---
        let ln2_w = weights.get(ctx, &format!("{p}.ln3.w"))?;
        let ln2_b = weights.get(ctx, &format!("{p}.ln3.b"))?;
        if ops::fuse_add_ln() {
            whisper_add_layer_norm(
                ctx,
                &space.res1,
                &space.cross_proj,
                &ln2_w,
                &ln2_b,
                &mut space.res2,
                &mut space.ln,
                tokens,
                embed,
                LN_EPS,
            )?;
        } else {
            whisper_add(ctx, &space.res1, &space.cross_proj, &mut space.res2)?;
            ops::layer_norm_into(ctx, &space.res2, &ln2_w, &ln2_b, LN_EPS, &mut space.ln)?;
        }

        let fc1_w = weights.get(ctx, &format!("{p}.fc1.w"))?;
        let fc1_b = weights.get(ctx, &format!("{p}.fc1.b"))?;
        ops::gemm_into(ctx, &space.ln, &fc1_w, Some(&fc1_b), &mut space.fc_in)?;
        ops::gelu_into(ctx, &space.fc_in, &mut space.gelu)?;
        let fc2_w = weights.get(ctx, &format!("{p}.fc2.w"))?;
        let fc2_b = weights.get(ctx, &format!("{p}.fc2.b"))?;
        ops::gemm_into(ctx, &space.gelu, &fc2_w, Some(&fc2_b), &mut space.ffn)?;

        let mut out = out.clone();
        match tail {
            DecoderTail::Split => whisper_add(ctx, &space.res2, &space.ffn, &mut out),
            DecoderTail::FusedNext { ln_w, ln_b } => whisper_add_layer_norm(
                ctx,
                &space.res2,
                &space.ffn,
                &ln_w,
                &ln_b,
                &mut out,
                &mut space.ln,
                tokens,
                embed,
                LN_EPS,
            ),
            DecoderTail::FusedFinal {
                ln_w,
                ln_b,
                out: dst,
            } => {
                let mut dst = dst;
                whisper_add_layer_norm(
                    ctx,
                    &space.res2,
                    &space.ffn,
                    &ln_w,
                    &ln_b,
                    &mut out,
                    &mut dst,
                    tokens,
                    embed,
                    LN_EPS,
                )
            }
        }
    }

    /// [`Self::forward_into`] over a caller-owned [`DecoderSpace`]
    /// (single-token step): every intermediate lands in a fixed buffer.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_into_ws(
        &self,
        ctx: &Context,
        weights: &mut Weights,
        caches: &mut [DecoderLayerCache],
        ids: &Tensor,
        past: usize,
        graph_meta: bool,
        logits: &mut Tensor,
        space: &mut DecoderSpace,
    ) -> Result<Tensor> {
        let id_dims = ids.shape().dims().to_vec();
        if id_dims != [1] {
            return Err(Error::Other(format!(
                "decoder forward_into_ws supports one token per step, got {id_dims:?}"
            )));
        }
        if ids.dtype() != apxinf_core::DType::I32
            || ids.device() != Device::Cuda(ctx.device_id())
        {
            return Err(Error::Other(format!(
                "decoder ids must be I32 on {:?}, got {:?} {:?}",
                Device::Cuda(ctx.device_id()),
                ids.dtype(),
                ids.device()
            )));
        }
        let tokens = 1usize;
        let end = past.checked_add(tokens).ok_or_else(|| {
            Error::Other(format!("decoder position {past}+{tokens} overflows"))
        })?;
        if end > MAX_TARGET_POSITIONS {
            return Err(Error::Other(format!(
                "decoder position {past}+{tokens} exceeds {MAX_TARGET_POSITIONS}"
            )));
        }
        if caches.len() != self.num_layers {
            return Err(Error::Other(format!(
                "decoder expects {} layer caches, got {}",
                self.num_layers,
                caches.len()
            )));
        }
        if logits.device() != Device::Cuda(ctx.device_id()) {
            return Err(Error::Other(format!(
                "decoder logits buffer must be on {:?}, got {:?}",
                Device::Cuda(ctx.device_id()),
                logits.device()
            )));
        }
        if logits.dtype() != DTYPE || logits.shape().dims() != [tokens, super::generation::VOCAB] {
            return Err(Error::Other(format!(
                "decoder logits buffer must be [{tokens}, {}] {DTYPE:?}, got {:?} {:?}",
                super::generation::VOCAB,
                logits.shape().dims(),
                logits.dtype()
            )));
        }
        let fuse = ops::fuse_decoder_ln();
        announce_boundary_ln(fuse);
        let mut cur = space.hid_a.clone();
        self.embed_into(ctx, weights, ids, past, tokens, space, &mut cur)?;
        let mut normed = ops::fuse_embed_ln();
        for layer in 0..self.num_layers {
            let next = if layer % 2 == 0 {
                space.hid_b.clone()
            } else {
                space.hid_a.clone()
            };
            let tail = if !fuse {
                DecoderTail::Split
            } else if layer + 1 < self.num_layers {
                DecoderTail::FusedNext {
                    ln_w: weights.get(ctx, &format!("decoder.layers.{}.ln1.w", layer + 1))?,
                    ln_b: weights.get(ctx, &format!("decoder.layers.{}.ln1.b", layer + 1))?,
                }
            } else {
                DecoderTail::FusedFinal {
                    ln_w: weights.get(ctx, "decoder.final_ln.w")?,
                    ln_b: weights.get(ctx, "decoder.final_ln.b")?,
                    out: space.final_hidden.clone(),
                }
            };
            self.layer_ws(
                ctx, weights, caches, layer, &cur, past, graph_meta, space, &next, normed, tail,
            )?;
            cur = next;
            normed = fuse;
        }
        if !fuse {
            let final_w = weights.get(ctx, "decoder.final_ln.w")?;
            let final_b = weights.get(ctx, "decoder.final_ln.b")?;
            ops::layer_norm_into(
                ctx,
                &cur,
                &final_w,
                &final_b,
                LN_EPS,
                &mut space.final_hidden,
            )?;
        }
        let proj_w = weights.get(ctx, "proj_out.w")?;
        if ops::gemv_lm_head() && whisper_gemv_supported(&space.final_hidden, &proj_w, logits, None)
        {
            whisper_gemv(ctx, &space.final_hidden, &proj_w, logits, None)?;
        } else {
            ops::gemm_into(ctx, &space.final_hidden, &proj_w, None, logits)?;
        }
        Ok(space.final_hidden.clone())
    }
}

/// Where a decoder layer's residual add lands: alone into `out`, fused with the
/// next layer's LN1 into `out` + `space.ln`, or fused with the final LayerNorm
/// into `out` (hidden scratch) + `dst` (normalized).
pub(crate) enum DecoderTail {
    Split,
    FusedNext {
        ln_w: Tensor,
        ln_b: Tensor,
    },
    FusedFinal {
        ln_w: Tensor,
        ln_b: Tensor,
        out: Tensor,
    },
}

/// Diagnostics for the selected decode profile.
///
/// Off by default: these fired on every model load and were the only
/// unconditional stdout/stderr the family produced. `APXINF_WHISPER_SESSION_STATS=1`
/// turns them on (the same flag that enables the operator-cache counters).
fn announce(message: std::fmt::Arguments<'_>) {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let enabled = *ENABLED.get_or_init(|| {
        matches!(
            std::env::var("APXINF_WHISPER_SESSION_STATS"),
            Ok(value) if value == "1"
        )
    });
    if enabled {
        eprintln!("[apxinf-whisper] {message}");
    }
}

fn announce_boundary_ln(enabled: bool) {
    announce(format_args!("boundary_ln={}", if enabled { "on" } else { "off" }));
}

fn announce_cq_scale(premul: bool) {
    announce(format_args!("cq_scale={}", if premul { "premul" } else { "launch" }));
}

fn announce_split_append(merged: bool) {
    announce(format_args!("split_append={}", if merged { "merged" } else { "split" }));
}

fn announce_decode_attn(splitkv: bool) {
    announce(format_args!("decode_attn={}", if splitkv { "splitkv" } else { "fa2" }));
}

fn add_clamped(ctx: &Context, a: &Tensor, b: &Tensor) -> Result<Tensor> {
    let dims = a.shape().dims().to_vec();
    let mut out = ops::alloc(ctx, &dims)?;
    whisper_add(ctx, a, b, &mut out)?;
    Ok(out)
}

/// A `[rows, cols]` F16 view of rows `[start, start+count)`.
fn view_rows(tensor: &Tensor, start: usize, count: usize, cols: usize) -> Result<Tensor> {
    let element = 2usize;
    let buffer = CudaBuffer::from_tensor(tensor).map_err(Error::Cuda)?;
    let offset = start
        .checked_mul(cols)
        .and_then(|v| v.checked_mul(element))
        .ok_or_else(|| Error::Other("view_rows offset overflow".into()))?;
    let span = count
        .checked_mul(cols)
        .and_then(|v| v.checked_mul(element))
        .ok_or_else(|| Error::Other("view_rows span overflow".into()))?;
    if offset
        .checked_add(span)
        .map_or(true, |end| end > buffer.len())
    {
        return Err(Error::Other(format!(
            "view_rows [{start}, +{count}) exceeds buffer of {} bytes",
            buffer.len()
        )));
    }
    let view = buffer
        .view(offset, span)
        .map_err(|e| Error::Other(format!("view_rows: {e}")))?;
    view.as_tensor(Shape::new(vec![count, cols]), DTYPE)
        .map_err(|e| Error::Other(format!("view_rows as_tensor: {e}")))
}

/// A `[1, count, HEADS, HEAD_DIM]` F16 view of cache rows
/// `[start, start+count)`.
fn cache_rows_f16(tensor: &Tensor, start: usize, count: usize) -> Result<Tensor> {
    let element = 2usize;
    let span = count
        .checked_mul(HEADS)
        .and_then(|v| v.checked_mul(HEAD_DIM))
        .and_then(|v| v.checked_mul(element))
        .ok_or_else(|| Error::Other("cache_rows span overflow".into()))?;
    let offset = start
        .checked_mul(HEADS)
        .and_then(|v| v.checked_mul(HEAD_DIM))
        .and_then(|v| v.checked_mul(element))
        .ok_or_else(|| Error::Other("cache_rows offset overflow".into()))?;
    let buffer = CudaBuffer::from_tensor(tensor).map_err(Error::Cuda)?;
    if offset
        .checked_add(span)
        .map_or(true, |end| end > buffer.len())
    {
        return Err(Error::Other(format!(
            "cache_rows [{start}, +{count}) exceeds buffer of {} bytes",
            buffer.len()
        )));
    }
    let view = buffer
        .view(offset, span)
        .map_err(|e| Error::Other(format!("cache_rows: {e}")))?;
    view.as_tensor(Shape::new(vec![1, count, HEADS, HEAD_DIM]), DTYPE)
        .map_err(|e| Error::Other(format!("cache_rows as_tensor: {e}")))
}

/// A `[ENC_FRAMES, HEADS*HEAD_DIM]` F16 view of a whole cross-attention
/// cache (same bytes as `[1, ENC_FRAMES, HEADS, HEAD_DIM]`).
fn cache_flat_f16(tensor: &Tensor) -> Result<Tensor> {
    CudaBuffer::from_tensor(tensor)
        .map_err(Error::Cuda)?
        .as_tensor(Shape::new(vec![ENC_FRAMES, HEADS * HEAD_DIM]), DTYPE)
        .map_err(|e| Error::Other(format!("cache_flat as_tensor: {e}")))
}

/// Copy an F16 tensor into a same-shaped F16 destination view
/// (stream-ordered device-to-device).
fn copy_f16(ctx: &Context, src: &Tensor, dst: &Tensor) -> Result<()> {
    apxinf_cuda_new::transfers::copy_cuda_to_cuda(ctx, src, dst)
}

/// Host -> device I32 id upload.
pub fn ids_to_device(ctx: &Context, ids: &[i32]) -> Result<Tensor> {
    let host = Tensor::from_raw(
        Shape::new(vec![ids.len()]),
        apxinf_core::DType::I32,
        apxinf_core::Device::Cpu,
        ids.iter().flat_map(|v| v.to_le_bytes()).collect(),
    )?;
    // Stream-ordered: every consumer of this buffer is a launch on the
    // context's non-blocking stream (#219 P1).
    apxinf_cuda_new::transfers::to_cuda_on(ctx, &host)
}

/// Host -> device I32 id upload into a fixed-address buffer, issued on the
/// context stream.
pub fn ids_to_device_into(ctx: &Context, ids: &[i32], out: &Tensor) -> Result<()> {
    if out.dtype() != apxinf_core::DType::I32 || out.shape().dims() != [ids.len()] {
        return Err(Error::Other(format!(
            "id buffer must be [{}] I32, got {:?} {:?}",
            ids.len(),
            out.shape().dims(),
            out.dtype()
        )));
    }
    let host = Tensor::from_raw(
        Shape::new(vec![ids.len()]),
        apxinf_core::DType::I32,
        apxinf_core::Device::Cpu,
        ids.iter().flat_map(|v| v.to_le_bytes()).collect(),
    )?;
    ops::upload_into(ctx, &host, out)
}

/// Device I32 `[1]` -> host value.
///
/// Stream-ordered: the copy is issued on the context stream and synchronizes
/// that stream only (no device-wide `cudaDeviceSynchronize`).
pub fn id_to_host(ctx: &Context, tensor: &Tensor) -> Result<i32> {
    let expected = Device::Cuda(ctx.device_id());
    if tensor.dtype() != apxinf_core::DType::I32
        || tensor.device() != expected
        || tensor.shape().dims() != [1]
    {
        return Err(Error::Other(format!(
            "id readback expects [1] I32 on {expected:?}, got {:?} {:?}",
            tensor.shape().dims(),
            tensor.dtype()
        )));
    }
    let buffer = CudaBuffer::from_tensor(tensor).map_err(Error::Cuda)?;
    if buffer.len() < 4 {
        return Err(Error::Other(format!(
            "id readback buffer is {} bytes, expected at least 4",
            buffer.len()
        )));
    }
    let mut bytes = [0u8; 4];
    buffer
        .copy_to_host_on(&mut bytes, ctx.stream())
        .map_err(|e| Error::Other(format!("id read: {e}")))?;
    Ok(i32::from_le_bytes(bytes))
}

/// Rewrite the head-major K/V copies the decode cross-attention reads when
/// `APXINF_WHISPER_DECODE_ATTN_LAYOUT=reorder` selects layout 1. Runs once per
/// encoder memory, after every layer's `cross_k`/`cross_v` are written.
fn reorder_cross(ctx: &Context, caches: &mut [DecoderLayerCache]) -> Result<()> {
    if ops::decode_attn_layout() != ops::DecodeAttnLayout::Reorder {
        return Ok(());
    }
    for cache in caches.iter_mut() {
        whisper_cross_attn_reorder(ctx, &cache.cross_k, &mut cache.cross_k_reorder)?;
        whisper_cross_attn_reorder(ctx, &cache.cross_v, &mut cache.cross_v_reorder)?;
    }
    Ok(())
}
