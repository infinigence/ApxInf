//! Allocation-free MiniCPM5-2B prefill.
//!
//! Grows a persistent activation workspace to the request sequence, then
//! reuses it. Packed QKV / gate_up GEMMs and fused SiLU×up match the decode
//! path. Attention still goes through the existing FA2 sdpa helper.

#![cfg(feature = "cuda")]

use apxinf_core::{DType, Error, KvCache, Result, Shape, Tensor};

use apxinf_cuda_new::{
    ops, CudaBuffer, CudaContext, CudaKvCache as CudaKVCache, CudaNewBackend as CudaBackend,
};

use super::decode_graph::{DecodeGraphConfig, DecodeGraphWeights};

pub struct PrefillWorkspace {
    cfg: DecodeGraphConfig,
    cap: usize,
    tokens: Option<CudaBuffer>,
    x: Option<CudaBuffer>,
    norm: Option<CudaBuffer>,
    qkv: Option<CudaBuffer>,
    q: Option<CudaBuffer>,
    k: Option<CudaBuffer>,
    v: Option<CudaBuffer>,
    attn_proj: Option<CudaBuffer>,
    ffn_norm: Option<CudaBuffer>,
    gate_up: Option<CudaBuffer>,
    mlp_hidden: Option<CudaBuffer>,
    mlp_out: Option<CudaBuffer>,
    logits: Option<CudaBuffer>,
    logits_full: Option<CudaBuffer>,
}

impl PrefillWorkspace {
    pub fn new(cfg: DecodeGraphConfig) -> Self {
        Self {
            cfg,
            cap: 0,
            tokens: None,
            x: None,
            norm: None,
            qkv: None,
            q: None,
            k: None,
            v: None,
            attn_proj: None,
            ffn_norm: None,
            gate_up: None,
            mlp_hidden: None,
            mlp_out: None,
            logits: None,
            logits_full: None,
        }
    }

    pub fn last_logits(
        &mut self,
        backend: &CudaBackend,
        weights: &DecodeGraphWeights<'_>,
        kv: &mut dyn KvCache,
        token_ids: &[u32],
        start_pos: u32,
    ) -> Result<Tensor> {
        let seq = self.run_layers(backend, weights, kv, token_ids, start_pos, None)?;
        self.apply_head(backend, weights, seq, false)
    }

    pub fn full_logits(
        &mut self,
        backend: &CudaBackend,
        weights: &DecodeGraphWeights<'_>,
        kv: &mut dyn KvCache,
        token_ids: &[u32],
        start_pos: u32,
    ) -> Result<Tensor> {
        let seq = self.run_layers(backend, weights, kv, token_ids, start_pos, None)?;
        self.apply_head(backend, weights, seq, true)
    }

    pub fn last_hidden_rows(
        &mut self,
        backend: &CudaBackend,
        weights: &DecodeGraphWeights<'_>,
        kv: &mut dyn KvCache,
        token_ids: &[u32],
        to_cpu: impl Fn(&Tensor) -> Result<Tensor>,
    ) -> Result<Vec<Tensor>> {
        let mut rows = Vec::with_capacity(self.cfg.n_layers + 1);
        let mut hook = |layer: usize, hidden: &Tensor| -> Result<()> {
            rows.push(to_cpu(hidden)?);
            let _ = layer;
            Ok(())
        };
        let seq = self.run_layers(
            backend,
            weights,
            kv,
            token_ids,
            0,
            Some(&mut hook),
        )?;
        let _ = seq;
        Ok(rows)
    }

    fn ensure(&mut self, device_id: usize, seq: usize, full_logits: bool) -> Result<()> {
        let cap = seq.next_power_of_two().max(128);
        let cfg = self.cfg;
        let elem = cfg.dtype.size_in_bytes();
        let hidden = cfg.hidden_size;
        let q_dim = cfg.n_heads * cfg.head_dim;
        let kv = cfg.n_kv_heads * cfg.head_dim;
        let inter = cfg.intermediate_size;
        let fused_qkv = q_dim + 2 * kv;
        let f = |n: usize| CudaBuffer::alloc_zeros(n * elem, device_id).map_err(Error::Cuda);
        if self.cap < cap {
            self.tokens = Some(CudaBuffer::alloc(cap * 4, device_id).map_err(Error::Cuda)?);
            self.x = Some(f(cap * hidden)?);
            self.norm = Some(f(cap * hidden)?);
            self.qkv = Some(f(cap * fused_qkv)?);
            self.q = Some(f(cap * q_dim)?);
            self.k = Some(f(cap * kv)?);
            self.v = Some(f(cap * kv)?);
            self.attn_proj = Some(f(cap * hidden)?);
            self.ffn_norm = Some(f(cap * hidden)?);
            self.gate_up = Some(f(cap * 2 * inter)?);
            self.mlp_hidden = Some(f(cap * inter)?);
            self.mlp_out = Some(f(cap * hidden)?);
            self.logits = Some(f(cfg.vocab_size)?);
            self.cap = cap;
        }
        if full_logits {
            let need = cap * cfg.vocab_size * elem;
            let have = self.logits_full.as_ref().map(CudaBuffer::len).unwrap_or(0);
            if have < need {
                self.logits_full = Some(f(cap * cfg.vocab_size)?);
            }
        }
        Ok(())
    }

    fn run_layers(
        &mut self,
        backend: &CudaBackend,
        weights: &DecodeGraphWeights<'_>,
        kv: &mut dyn KvCache,
        token_ids: &[u32],
        start_pos: u32,
        mut hidden_hook: Option<&mut dyn FnMut(usize, &Tensor) -> Result<()>>,
    ) -> Result<usize> {
        let seq = token_ids.len();
        if seq == 0 {
            return Err(Error::Other("prefill: empty token_ids".into()));
        }
        let ctx = backend.context();
        self.ensure(ctx.device_id(), seq, false)?;
        let cfg = self.cfg;
        let dtype = cfg.dtype;
        let elem = dtype.size_in_bytes();
        let hidden = cfg.hidden_size;
        let n_heads = cfg.n_heads;
        let n_kv_heads = cfg.n_kv_heads;
        let head_dim = cfg.head_dim;
        let q_dim = n_heads * head_dim;
        let kv_proj = n_kv_heads * head_dim;
        let fused_qkv = q_dim + 2 * kv_proj;
        let inter = cfg.intermediate_size;
        let max_seq = cfg.max_seq_len;
        let cache_len = kv.seq_len();
        let kv_len = cache_len + seq;

        let bytes: Vec<u8> = token_ids.iter().flat_map(|id| id.to_le_bytes()).collect();
        self.tokens
            .as_ref()
            .unwrap()
            .copy_from_host_on(&bytes, ctx.stream())
            .map_err(Error::Cuda)?;

        let x = view(self.x.as_ref().unwrap(), 0, seq * hidden * elem)?;
        let table = weight_view(weights.token_embedding, ctx.device_id())?;
        ops::embedding::lookup_into(
            ctx,
            dtype,
            &table,
            self.tokens.as_ref().unwrap().address(),
            &x,
            hidden,
            seq,
        )?;

        if let Some(hook) = hidden_hook.as_mut() {
            let embed = matrix(&x, seq, hidden, dtype)?;
            hook(0, &super::backend::last_row(&embed)?)?;
        }

        let cache = kv
            .as_any_mut()
            .downcast_mut::<CudaKVCache>()
            .ok_or_else(|| Error::Other("expected CudaKvCache".into()))?;

        for (layer_idx, layer) in weights.layers.iter().enumerate() {
            let norm = view(self.norm.as_ref().unwrap(), 0, seq * hidden * elem)?;
            rms(ctx, dtype, &x, layer.attn_norm_weight, &norm, seq, hidden, cfg.rms_norm_eps)?;

            let qkv = view(self.qkv.as_ref().unwrap(), 0, seq * fused_qkv * elem)?;
            let q = view(self.q.as_ref().unwrap(), 0, seq * q_dim * elem)?;
            let k = view(self.k.as_ref().unwrap(), 0, seq * kv_proj * elem)?;
            let v = view(self.v.as_ref().unwrap(), 0, seq * kv_proj * elem)?;
            let Some(qkv_w) = layer.qkv_packed else {
                return Err(Error::Contract("MiniCPM5 prefill requires packed QKV weights"));
            };
            let qkv_weight = weight_view(qkv_w, ctx.device_id())?;
            ops::gemm::write(
                ctx, dtype, seq, fused_qkv, hidden, 1.0, &norm, &qkv_weight, 0.0, &qkv,
            )?;

            let qkv_t = matrix(&qkv, seq, fused_qkv, dtype)?;
            let mut q_t = matrix(&q, seq, q_dim, dtype)?;
            let mut k_t = matrix(&k, seq, kv_proj, dtype)?;
            let mut v_t = matrix(&v, seq, kv_proj, dtype)?;
            ops::rope::rope(
                ctx,
                ops::RopeArgs {
                    semantic: ops::RopeSemantic::SplitQkvRope,
                    qkv: &qkv_t,
                    bias: None,
                    q: &mut q_t,
                    k: &mut k_t,
                    v: &mut v_t,
                    q_heads: n_heads,
                    kv_heads: n_kv_heads,
                    head_dim,
                    theta: cfg.rope_theta,
                    position_offset: start_pos as usize,
                    kv_output_offset: 0,
                },
            )?;

            let k_3d = k_t.reshape(vec![seq, n_kv_heads, head_dim])?;
            let v_3d = v_t.reshape(vec![seq, n_kv_heads, head_dim])?;
            CudaKVCache::append(cache, ctx, layer_idx, &k_3d, &v_3d, seq)?;

            let q_3d = q_t.reshape(vec![seq, n_heads, head_dim])?;
            let attn = apxinf_cuda_new::runtime::attention::sdpa(
                ctx,
                &q_3d,
                cache,
                layer_idx,
                n_heads,
                n_kv_heads,
                head_dim,
                kv_len,
                max_seq,
                cache_len as u32,
            )?;

            let attn_buf = CudaBuffer::from_tensor(&attn).map_err(Error::Cuda)?;
            let attn_proj = view(self.attn_proj.as_ref().unwrap(), 0, seq * hidden * elem)?;
            let wo = weight_view(layer.wo, ctx.device_id())?;
            ops::gemm::write(
                ctx, dtype, seq, hidden, q_dim, 1.0, &attn_buf, &wo, 0.0, &attn_proj,
            )?;

            let x_t = matrix(&x, seq, hidden, dtype)?;
            let delta = matrix(&attn_proj, seq, hidden, dtype)?;
            ops::add_into(ctx, &delta, &x_t)?;

            let ffn_norm = view(self.ffn_norm.as_ref().unwrap(), 0, seq * hidden * elem)?;
            rms(
                ctx,
                dtype,
                &x,
                layer.ffn_norm_weight,
                &ffn_norm,
                seq,
                hidden,
                cfg.rms_norm_eps,
            )?;

            let Some(gate_up_w) = layer.gate_up_packed else {
                return Err(Error::Contract(
                    "MiniCPM5 prefill requires packed gate_up weights",
                ));
            };
            let gate_up = view(self.gate_up.as_ref().unwrap(), 0, seq * 2 * inter * elem)?;
            let gu_w = weight_view(gate_up_w, ctx.device_id())?;
            ops::gemm::write(
                ctx, dtype, seq, 2 * inter, hidden, 1.0, &ffn_norm, &gu_w, 0.0, &gate_up,
            )?;
            let mlp_hidden = view(self.mlp_hidden.as_ref().unwrap(), 0, seq * inter * elem)?;
            ops::pointwise::silu_mul_rows_into(ctx, &gate_up, &mlp_hidden, seq, inter)?;

            let mlp_out = view(self.mlp_out.as_ref().unwrap(), 0, seq * hidden * elem)?;
            let wd = weight_view(layer.w_down, ctx.device_id())?;
            ops::gemm::write(
                ctx, dtype, seq, hidden, inter, 1.0, &mlp_hidden, &wd, 0.0, &mlp_out,
            )?;
            let down = matrix(&mlp_out, seq, hidden, dtype)?;
            ops::add_into(ctx, &down, &x_t)?;

            if let Some(hook) = hidden_hook.as_mut() {
                if layer_idx + 1 == weights.layers.len() {
                    rms(
                        ctx,
                        dtype,
                        &x,
                        weights.output_norm_weight,
                        &norm,
                        seq,
                        hidden,
                        cfg.rms_norm_eps,
                    )?;
                    let normed = matrix(&norm, seq, hidden, dtype)?;
                    hook(layer_idx + 1, &super::backend::last_row(&normed)?)?;
                } else {
                    hook(layer_idx + 1, &super::backend::last_row(&x_t)?)?;
                }
            }
        }

        cache.advance(seq);
        Ok(seq)
    }

    fn apply_head(
        &mut self,
        backend: &CudaBackend,
        weights: &DecodeGraphWeights<'_>,
        seq: usize,
        full: bool,
    ) -> Result<Tensor> {
        let ctx = backend.context();
        if full {
            self.ensure(ctx.device_id(), seq, true)?;
        }
        let cfg = self.cfg;
        let dtype = cfg.dtype;
        let elem = dtype.size_in_bytes();
        let hidden = cfg.hidden_size;
        let vocab = cfg.vocab_size;
        let x = view(self.x.as_ref().unwrap(), 0, seq * hidden * elem)?;
        let norm = view(self.norm.as_ref().unwrap(), 0, seq * hidden * elem)?;
        rms(
            ctx,
            dtype,
            &x,
            weights.output_norm_weight,
            &norm,
            seq,
            hidden,
            cfg.rms_norm_eps,
        )?;
        let ow = weight_view(weights.output_weight, ctx.device_id())?;
        if full {
            let logits = view(
                self.logits_full.as_ref().unwrap(),
                0,
                seq * vocab * elem,
            )?;
            ops::gemm::write(ctx, dtype, seq, vocab, hidden, 1.0, &norm, &ow, 0.0, &logits)?;
            matrix(&logits, seq, vocab, dtype)
        } else {
            let last = view(&norm, (seq - 1) * hidden * elem, hidden * elem)?;
            let logits = self.logits.as_ref().unwrap();
            ops::gemm::write(ctx, dtype, 1, vocab, hidden, 1.0, &last, &ow, 0.0, logits)?;
            logits
                .as_tensor(Shape::new(vec![1, vocab]), dtype)
                .map_err(Error::Cuda)
        }
    }
}

fn view(buffer: &CudaBuffer, offset: usize, len: usize) -> Result<CudaBuffer> {
    buffer.view(offset, len).map_err(Error::Cuda)
}

fn matrix(buffer: &CudaBuffer, rows: usize, cols: usize, dtype: DType) -> Result<Tensor> {
    buffer
        .as_tensor(Shape::new(vec![rows, cols]), dtype)
        .map_err(Error::Cuda)
}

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

fn rms(
    ctx: &CudaContext,
    dtype: DType,
    input: &CudaBuffer,
    weight: &Tensor,
    output: &CudaBuffer,
    rows: usize,
    cols: usize,
    eps: f32,
) -> Result<()> {
    let input = matrix(input, rows, cols, dtype)?;
    let output = matrix(output, rows, cols, dtype)?;
    ops::norm::norm(ctx, ops::NormArgs::rms(&input, weight, &output, eps))
}
