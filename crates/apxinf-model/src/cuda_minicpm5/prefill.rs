//! Allocation-free MiniCPM5-2B prefill.
//!
//! Grows a persistent activation workspace to the request sequence, then
//! reuses it. Packed QKV / gate_up / wo / down GEMMs use L3 `ops::gemm` (with
//! an ExecutionSession) so cublasLt can cache tile choices; fused SiLU×up,
//! RoPE+KV append, and residual+RMS match the decode-side fusion pattern.
//! FA2 attention writes into preallocated buffers and reuses provider scratch.

#![cfg(feature = "cuda")]

use apxinf_core::{DType, Error, KvCache, Result, Shape, Tensor};

use apxinf_cuda_new::{
    ops, CudaBuffer, CudaContext, CudaKvCache as CudaKVCache, CudaNewBackend as CudaBackend,
    CudaStream, ExecutionSession,
};

use super::decode_graph::{DecodeGraphConfig, DecodeGraphWeights};

/// Arena for FA2 LSE + cublasLt GEMM scratch (same order as decode session).
/// Activations stay in `PrefillWorkspace` buffers.
const PREFILL_ATTN_SESSION_ARENA: usize = 64 * 1024 * 1024;

/// Immutable packed / projection weights for L3 GEMM recipe caching.
const PREFILL_WEIGHT_VERSION: ops::WeightVersion = ops::WeightVersion::new(1);

/// Width of the gate tile each up tile follows in `gate_up_fused`.
const SWIGLU_PAIR_WIDTH: usize = 256;

/// The fused SwiGLU epilogue pays at every prompt length once its tile
/// rasterization groups M tiles onto one weight tile
/// (`reports/pb_raster.md`): 0.67/1.25/2.63/5.10/10.89/21.54 ms per layer at
/// 2K..64K, always ahead of the plain gate_up GEMM plus `silu_mul`. Before the
/// raster fix it collapsed from 1.43x at 2048 to 0.55x at 65536
/// (`reports/p4_mlp_ab.md`), which is why an M ceiling used to exist.

/// Row tile of the fused epilogue. A tile-aligned M is what lets it write the
/// caller's buffer in place instead of going through a padded staging buffer;
/// other shapes would fall back to a slower staging candidate, so they keep the
/// plain path.
const FUSED_SWIGLU_TILE_M: usize = 256;

fn workspace_capacity(seq: usize) -> usize {
    seq.next_power_of_two().max(128)
}

#[cfg(test)]
thread_local! {
    pub(crate) static ALLOC_FAIL_AT: std::cell::Cell<Option<usize>> =
        const { std::cell::Cell::new(None) };
    pub(crate) static ALLOC_COUNT: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
pub(crate) fn inject_real_prefill_oom_at(n: usize) {
    ALLOC_COUNT.with(|c| c.set(0));
    ALLOC_FAIL_AT.with(|f| f.set(Some(n)));
}

fn counted_alloc(bytes: usize, device_id: usize, zero: bool) -> Result<CudaBuffer> {
    #[cfg(test)]
    {
        let n = ALLOC_COUNT.with(|c| {
            let n = c.get() + 1;
            c.set(n);
            n
        });
        if ALLOC_FAIL_AT.with(|f| f.get()) == Some(n) {
            ALLOC_FAIL_AT.with(|f| f.set(None));
            // Real cudaMalloc OOM (error 2), not a synthetic Err. The sticky
            // last-error must be cleared by `CudaBuffer::alloc` or the next
            // embedding launch check reports this failure as its own.
            return CudaBuffer::alloc(1usize << 40, device_id).map_err(Error::Cuda);
        }
    }
    if zero {
        CudaBuffer::alloc_zeros(bytes, device_id).map_err(Error::Cuda)
    } else {
        CudaBuffer::alloc(bytes, device_id).map_err(Error::Cuda)
    }
}

fn fuse_swiglu(dtype: DType, seq: usize) -> bool {
    // `APXINF_MINICPM5_FUSED_SWIGLU=0` forces the plain path. It exists so the
    // two can be compared on identical inputs (golden A/B), and as the escape
    // hatch if the fused epilogue ever regresses on a shape nobody measured.
    let disabled = std::env::var_os("APXINF_MINICPM5_FUSED_SWIGLU").is_some_and(|v| v == "0");
    !disabled && dtype == DType::BF16 && seq % FUSED_SWIGLU_TILE_M == 0
}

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
    attn_out: Option<CudaBuffer>,
    gather_k: Option<CudaBuffer>,
    gather_v: Option<CudaBuffer>,
    attn_session: Option<ExecutionSession>,
    attn_session_key: Option<(usize, usize, u32, bool)>,
    /// Sticky: the fused SwiGLU candidate is Thor-only. Ampere falls back to
    /// packed gate_up + `silu_mul` after the first "no candidate" error so a
    /// 64K Orin prefill does not die on the interleaved layout.
    fused_swiglu_disabled: bool,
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
            attn_out: None,
            gather_k: None,
            gather_v: None,
            attn_session: None,
            attn_session_key: None,
            fused_swiglu_disabled: false,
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
        let seq = self.run_layers(backend, weights, kv, token_ids, start_pos, false, None)?;
        let logits = self.apply_head(backend, weights, seq, false)?;
        kv.advance(seq);
        Ok(logits)
    }

    pub fn full_logits(
        &mut self,
        backend: &CudaBackend,
        weights: &DecodeGraphWeights<'_>,
        kv: &mut dyn KvCache,
        token_ids: &[u32],
        start_pos: u32,
    ) -> Result<Tensor> {
        let seq = self.run_layers(backend, weights, kv, token_ids, start_pos, true, None)?;
        let logits = self.apply_head(backend, weights, seq, true)?;
        kv.advance(seq);
        Ok(logits)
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
            true,
            Some(&mut hook),
        )?;
        kv.advance(seq);
        Ok(rows)
    }

    fn ensure(&mut self, device_id: usize, seq: usize, full_logits: bool) -> Result<()> {
        let cap = workspace_capacity(seq);
        let cfg = self.cfg;
        let elem = cfg.dtype.size_in_bytes();
        let hidden = cfg.hidden_size;
        let q_dim = cfg.n_heads * cfg.head_dim;
        let kv = cfg.n_kv_heads * cfg.head_dim;
        let inter = cfg.intermediate_size;
        let fused_qkv = q_dim + 2 * kv;
        let zeros = |n: usize| counted_alloc(n * elem, device_id, true);
        if self.cap < cap {
            let tokens = counted_alloc(cap * 4, device_id, false)?;
            let x = zeros(cap * hidden)?;
            let norm = zeros(cap * hidden)?;
            let qkv = zeros(cap * fused_qkv)?;
            let q = zeros(cap * q_dim)?;
            let k = zeros(cap * kv)?;
            let v = zeros(cap * kv)?;
            let attn_proj = zeros(cap * hidden)?;
            let ffn_norm = zeros(cap * hidden)?;
            let gate_up = zeros(cap * 2 * inter)?;
            let mlp_hidden = zeros(cap * inter)?;
            let mlp_out = zeros(cap * hidden)?;
            let logits = zeros(cfg.vocab_size)?;
            let attn_elems = cap * q_dim;
            let needs_gather = !apxinf_cuda_new::FA2_DECODE
                || cfg.dtype != DType::BF16
                || cfg.head_dim != 128
                || std::env::var_os("APXINF_PREFILL_SDPA_LEGACY").is_some();
            let gather_elems = if needs_gather {
                cfg.max_seq_len * kv
            } else {
                16
            };
            let attn_out = zeros(attn_elems)?;
            let gather = if self
                .gather_k
                .as_ref()
                .map(CudaBuffer::len)
                .unwrap_or(0)
                < gather_elems * elem
            {
                Some((zeros(gather_elems)?, zeros(gather_elems)?))
            } else {
                None
            };
            self.tokens = Some(tokens);
            self.x = Some(x);
            self.norm = Some(norm);
            self.qkv = Some(qkv);
            self.q = Some(q);
            self.k = Some(k);
            self.v = Some(v);
            self.attn_proj = Some(attn_proj);
            self.ffn_norm = Some(ffn_norm);
            self.gate_up = Some(gate_up);
            self.mlp_hidden = Some(mlp_hidden);
            self.mlp_out = Some(mlp_out);
            self.logits = Some(logits);
            self.attn_out = Some(attn_out);
            if let Some((gather_k, gather_v)) = gather {
                self.gather_k = Some(gather_k);
                self.gather_v = Some(gather_v);
            }
            self.cap = cap;
            self.attn_session_key = None;
        }
        if self.attn_session.is_none() {
            self.attn_session =
                Some(ExecutionSession::with_capacity(PREFILL_ATTN_SESSION_ARENA, device_id)?);
        }
        if full_logits {
            let need = cap * cfg.vocab_size * elem;
            let have = self.logits_full.as_ref().map(CudaBuffer::len).unwrap_or(0);
            if have < need {
                self.logits_full = Some(zeros(cap * cfg.vocab_size)?);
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
        full_output: bool,
        mut hidden_hook: Option<&mut dyn FnMut(usize, &Tensor) -> Result<()>>,
    ) -> Result<usize> {
        let seq = token_ids.len();
        if seq == 0 {
            return Err(Error::Other("prefill: empty token_ids".into()));
        }
        super::config::validate_kv_capacity(start_pos as usize, seq, self.cfg.max_seq_len)?;
        if start_pos as usize != kv.seq_len() {
            return Err(Error::Other(format!(
                "MiniCPM5 start_pos {start_pos} does not match KV cursor {}",
                kv.seq_len()
            )));
        }
        let ctx = backend.context();
        self.ensure(ctx.device_id(), seq, false)?;
        let cache_len_preview = kv.seq_len();
        let kv_len_preview = cache_len_preview + seq;
        let full_norm = full_output || hidden_hook.is_some();
        let session_key = (seq, kv_len_preview, start_pos, full_norm);
        let reuse = self.attn_session_key == Some(session_key);
        // Clone the Rc-backed session so the closure can uniquely borrow `self`.
        let session = self
            .attn_session
            .as_ref()
            .expect("prefill attn session")
            .clone();
        let run = || {
            self.run_layers_inner(
                backend,
                weights,
                kv,
                token_ids,
                start_pos,
                full_norm,
                &mut hidden_hook,
            )
        };
        if reuse {
            ops::with_session(&session, run)
        } else {
            match ops::prepare_with_session(&session, run) {
                Ok(out) => {
                    self.attn_session_key = Some(session_key);
                    Ok(out)
                }
                Err(error) => {
                    self.attn_session_key = None;
                    self.attn_session = Some(ExecutionSession::with_capacity(
                        PREFILL_ATTN_SESSION_ARENA,
                        ctx.device_id(),
                    )?);
                    Err(error)
                }
            }
        }
    }

    fn run_layers_inner(
        &mut self,
        backend: &CudaBackend,
        weights: &DecodeGraphWeights<'_>,
        kv: &mut dyn KvCache,
        token_ids: &[u32],
        start_pos: u32,
        full_norm: bool,
        hidden_hook: &mut Option<&mut dyn FnMut(usize, &Tensor) -> Result<()>>,
    ) -> Result<usize> {
        let seq = token_ids.len();
        let ctx = backend.context();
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

        if dtype == DType::BF16 {
            if let Some(first_layer) = weights.layers.first() {
                let norm = view(self.norm.as_ref().unwrap(), 0, seq * hidden * elem)?;
                rms(
                    ctx,
                    dtype,
                    &x,
                    first_layer.attn_norm_weight,
                    &norm,
                    seq,
                    hidden,
                    cfg.rms_norm_eps,
                )?;
            }
        }

        for (layer_idx, layer) in weights.layers.iter().enumerate() {
            let norm = view(self.norm.as_ref().unwrap(), 0, seq * hidden * elem)?;
            if dtype != DType::BF16 {
                rms(
                    ctx,
                    dtype,
                    &x,
                    layer.attn_norm_weight,
                    &norm,
                    seq,
                    hidden,
                    cfg.rms_norm_eps,
                )?;
            }

            let qkv = view(self.qkv.as_ref().unwrap(), 0, seq * fused_qkv * elem)?;
            let q = view(self.q.as_ref().unwrap(), 0, seq * q_dim * elem)?;
            let k = view(self.k.as_ref().unwrap(), 0, seq * kv_proj * elem)?;
            let v = view(self.v.as_ref().unwrap(), 0, seq * kv_proj * elem)?;
            let Some(qkv_w) = layer.qkv_packed else {
                return Err(Error::Contract("MiniCPM5 prefill requires packed QKV weights"));
            };
            tuned_gemm(ctx, dtype, &norm, qkv_w, &qkv, seq, fused_qkv, hidden)?;

            let qkv_t = matrix(&qkv, seq, fused_qkv, dtype)?;
            let q_3d = if dtype == DType::BF16 {
                let mut q_t = matrix(&q, seq, q_dim, dtype)?
                    .reshape(vec![seq, n_heads, head_dim])?;
                let cache_bytes = n_kv_heads * max_seq * head_dim * elem;
                let key_cache_view = cache
                    .k_buffer(layer_idx)
                    .view(0, cache_bytes)
                    .map_err(Error::Cuda)?;
                let value_cache_view = cache
                    .v_buffer(layer_idx)
                    .view(0, cache_bytes)
                    .map_err(Error::Cuda)?;
                let mut key_cache = key_cache_view
                    .as_tensor(
                        Shape::new(vec![1, n_kv_heads, max_seq, head_dim]),
                        dtype,
                    )
                    .map_err(Error::Cuda)?;
                let mut value_cache = value_cache_view
                    .as_tensor(
                        Shape::new(vec![1, n_kv_heads, max_seq, head_dim]),
                        dtype,
                    )
                    .map_err(Error::Cuda)?;
                ops::rope::split_qkv_rope_append(
                    ctx,
                    ops::rope::SplitQkvRopeAppendArgs {
                        qkv: &qkv_t,
                        q: &mut q_t,
                        key_cache: &mut key_cache,
                        value_cache: &mut value_cache,
                        q_heads: n_heads,
                        kv_heads: n_kv_heads,
                        head_dim,
                        max_seq_len: max_seq,
                        theta: cfg.rope_theta,
                        position_offset: start_pos as usize,
                        cache_offset: cache_len,
                    },
                )?;
                q_t
            } else {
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
                q_t.reshape(vec![seq, n_heads, head_dim])?
            };
            let attn_out = view(self.attn_out.as_ref().unwrap(), 0, seq * q_dim * elem)?;
            let gather_k = self.gather_k.as_ref().unwrap();
            let gather_v = self.gather_v.as_ref().unwrap();
            // Dense-KV skip-gather is unused on MiniCPM5 BF16 (fused rope already
            // wrote head-major cache). Keep the hook as None to avoid short-lived
            // reshape borrows.
            let attn_buf = if dtype == DType::BF16 && head_dim == 128 {
                let mut attn_t = attn_out
                    .as_tensor(Shape::new(vec![seq, n_heads, head_dim]), dtype)
                    .map_err(Error::Cuda)?;
                apxinf_cuda_new::runtime::attention::sdpa_prefill_into(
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
                    None,
                    gather_k,
                    gather_v,
                    &mut attn_t,
                )?;
                attn_out
            } else {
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
                CudaBuffer::from_tensor(&attn).map_err(Error::Cuda)?
            };

            let attn_proj = view(self.attn_proj.as_ref().unwrap(), 0, seq * hidden * elem)?;
            tuned_gemm(ctx, dtype, &attn_buf, layer.wo, &attn_proj, seq, hidden, q_dim)?;

            let ffn_norm = view(self.ffn_norm.as_ref().unwrap(), 0, seq * hidden * elem)?;
            if dtype == DType::BF16 {
                fused_residual_rms_norm(
                    ctx,
                    &x,
                    &attn_proj,
                    layer.ffn_norm_weight,
                    &ffn_norm,
                    seq,
                    hidden,
                    cfg.rms_norm_eps,
                )?;
            } else {
                let x_t = matrix(&x, seq, hidden, dtype)?;
                let delta = matrix(&attn_proj, seq, hidden, dtype)?;
                ops::add_into(ctx, &delta, &x_t)?;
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
            }

            let mlp_hidden = view(self.mlp_hidden.as_ref().unwrap(), 0, seq * inter * elem)?;
            let fused_w = if fuse_swiglu(dtype, seq) && !self.fused_swiglu_disabled {
                layer.gate_up_fused.as_ref()
            } else {
                None
            };
            let fused_ok = if let Some(fused_w) = fused_w {
                // Fused epilogue: one dual GEMM that writes `silu(gate) * up`
                // straight into `mlp_hidden`, so the `[seq, 2*inter]` product
                // is never materialised.
                let ffn = matrix(&ffn_norm, seq, hidden, dtype)?;
                let mut hidden_t = matrix(&mlp_hidden, seq, inter, dtype)?;
                let mut args = ops::GemmArgs::new(&ffn, fused_w, &mut hidden_t);
                args.weight_layout = ops::GemmWeightLayout::GateUpPairs {
                    pair_width: SWIGLU_PAIR_WIDTH,
                };
                args.weight_version = Some(PREFILL_WEIGHT_VERSION);
                match ops::gemm_swiglu(ctx, ops::GemmSwiGluArgs::new(args)) {
                    Ok(()) => true,
                    Err(error) if format!("{error}").contains("no candidate") => {
                        eprintln!(
                            "minicpm5: fused SwiGLU has no candidate at seq={seq}; using packed gate_up"
                        );
                        self.fused_swiglu_disabled = true;
                        false
                    }
                    Err(error) => return Err(error),
                }
            } else {
                false
            };
            if !fused_ok {
                let Some(gate_up_w) = layer.gate_up_packed else {
                    return Err(Error::Contract(
                        "MiniCPM5 prefill requires packed gate_up weights",
                    ));
                };
                let gate_up = view(self.gate_up.as_ref().unwrap(), 0, seq * 2 * inter * elem)?;
                tuned_gemm(
                    ctx,
                    dtype,
                    &ffn_norm,
                    gate_up_w,
                    &gate_up,
                    seq,
                    2 * inter,
                    hidden,
                )?;
                ops::pointwise::silu_mul_rows_into(ctx, &gate_up, &mlp_hidden, seq, inter)?;
            }

            let mlp_out = view(self.mlp_out.as_ref().unwrap(), 0, seq * hidden * elem)?;
            tuned_gemm(
                ctx,
                dtype,
                &mlp_hidden,
                layer.w_down,
                &mlp_out,
                seq,
                hidden,
                inter,
            )?;
            if dtype == DType::BF16 {
                if layer_idx + 1 < weights.layers.len() {
                    fused_residual_rms_norm(
                        ctx,
                        &x,
                        &mlp_out,
                        weights.layers[layer_idx + 1].attn_norm_weight,
                        &norm,
                        seq,
                        hidden,
                        cfg.rms_norm_eps,
                    )?;
                    if let Some(hook) = hidden_hook.as_mut() {
                        let x_t = matrix(&x, seq, hidden, dtype)?;
                        hook(layer_idx + 1, &super::backend::last_row(&x_t)?)?;
                    }
                } else if full_norm {
                    fused_residual_rms_norm(
                        ctx,
                        &x,
                        &mlp_out,
                        weights.output_norm_weight,
                        &norm,
                        seq,
                        hidden,
                        cfg.rms_norm_eps,
                    )?;
                    if let Some(hook) = hidden_hook.as_mut() {
                        let normed = matrix(&norm, seq, hidden, dtype)?;
                        hook(layer_idx + 1, &super::backend::last_row(&normed)?)?;
                    }
                } else {
                    let last_off = (seq - 1) * hidden * elem;
                    let last_x = view(&x, last_off, hidden * elem)?;
                    let last_mlp = view(&mlp_out, last_off, hidden * elem)?;
                    let last_norm = view(&norm, last_off, hidden * elem)?;
                    fused_residual_rms_norm(
                        ctx,
                        &last_x,
                        &last_mlp,
                        weights.output_norm_weight,
                        &last_norm,
                        1,
                        hidden,
                        cfg.rms_norm_eps,
                    )?;
                }
            } else {
                let x_t = matrix(&x, seq, hidden, dtype)?;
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
        }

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
        if dtype != DType::BF16 || weights.layers.is_empty() {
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
        }
        let ow = weight_view(weights.output_weight, ctx.device_id())?;
        if full {
            let logits = view(
                self.logits_full.as_ref().unwrap(),
                0,
                seq * vocab * elem,
            )?;
            ops::gemm::write(ctx, dtype, seq, vocab, hidden, 1.0, &norm, &ow, 0.0, &logits)?;
            owned_matrix(&logits, seq, vocab, dtype, ctx.stream())
        } else {
            let last = view(&norm, (seq - 1) * hidden * elem, hidden * elem)?;
            let logits = self.logits.as_ref().unwrap();
            ops::gemm::write(ctx, dtype, 1, vocab, hidden, 1.0, &last, &ow, 0.0, logits)?;
            logits
                .to_owned_tensor(Shape::new(vec![1, vocab]), dtype, ctx.stream())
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

fn owned_matrix(
    buffer: &CudaBuffer,
    rows: usize,
    cols: usize,
    dtype: DType,
    stream: &CudaStream,
) -> Result<Tensor> {
    buffer
        .to_owned_tensor(Shape::new(vec![rows, cols]), dtype, stream)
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

/// BF16: L3 `ops::gemm` + immutable weight version so cublasLt recipes can
/// fix large-M `down_gemm` regressions. Other dtypes keep raw `gemm::write`.
#[allow(clippy::too_many_arguments)]
fn tuned_gemm(
    ctx: &CudaContext,
    dtype: DType,
    a: &CudaBuffer,
    weight: &Tensor,
    out: &CudaBuffer,
    m: usize,
    n: usize,
    k: usize,
) -> Result<()> {
    if dtype != DType::BF16 {
        let w = weight_view(weight, ctx.device_id())?;
        return ops::gemm::write(ctx, dtype, m, n, k, 1.0, a, &w, 0.0, out);
    }
    if weight.device() != apxinf_core::Device::Cuda(ctx.device_id()) {
        return Err(Error::Other(format!(
            "weight is on {}, expected CUDA {}",
            weight.device(),
            ctx.device_id()
        )));
    }
    let a_t = matrix(a, m, k, dtype)?;
    let mut out_t = matrix(out, m, n, dtype)?;
    let mut args = ops::GemmArgs::new(&a_t, weight, &mut out_t);
    args.weight_version = Some(PREFILL_WEIGHT_VERSION);
    ops::gemm(ctx, args)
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

/// Fused residual add + RMSNorm for BF16 prefill. Uses `NormNumerics::Flexible`
/// to match historical standalone `norm` + `add_into` golden numerics (decode
/// uses `StableDecode`, which is stricter).
fn fused_residual_rms_norm(
    ctx: &CudaContext,
    residual: &CudaBuffer,
    delta: &CudaBuffer,
    weight: &Tensor,
    output: &CudaBuffer,
    rows: usize,
    cols: usize,
    eps: f32,
) -> Result<()> {
    let residual = matrix(residual, rows, cols, DType::BF16)?;
    let delta = matrix(delta, rows, cols, DType::BF16)?;
    let output = matrix(output, rows, cols, DType::BF16)?;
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
            numerics: ops::NormNumerics::Flexible,
            bias_order: ops::BiasOrder::SingleRound,
            eps,
        },
    )
}

#[cfg(test)]
mod workspace_tests {
    use super::workspace_capacity;
    use apxinf_core::DType;

    #[test]
    fn odd_prompt_lengths_need_a_strict_view() {
        let hidden = 2048;
        let elem = DType::BF16.size_in_bytes();
        for seq in [127, 129, 513] {
            let cap = workspace_capacity(seq);
            assert_ne!(
                cap,
                seq,
                "seq={seq} must round up so the full buffer is larger than the live rows"
            );
            assert_ne!(
                seq * hidden * elem,
                cap * hidden * elem,
                "seq={seq}: fused RMS as_tensor would reject the unviewed buffer"
            );
        }
        let long_cap = workspace_capacity(2048);
        let short = 129;
        assert!(long_cap > short);
        assert_ne!(
            short * hidden * elem,
            long_cap * hidden * elem,
            "a 2048-token workspace reused for 129 tokens still needs the seq-length view"
        );
    }

    #[test]
    fn grow_failure_keeps_previous_workspace_and_session_key() {
        use super::{PrefillWorkspace, ALLOC_COUNT, ALLOC_FAIL_AT};
        use crate::cuda_minicpm5::decode_graph::DecodeGraphConfig;
        use apxinf_core::DType;

        let ctx = apxinf_cuda_new::CudaContext::new(0).unwrap();
        let cfg = DecodeGraphConfig::llama_like(
            1, 2, 1, 8, 16, 32, 8, 64, 10_000.0, 1e-5, DType::BF16,
        );
        let mut ws = PrefillWorkspace::new(cfg);
        ws.ensure(ctx.device_id(), 128, false).unwrap();
        let x_len = ws.x.as_ref().unwrap().len();
        ws.attn_session_key = Some((128, 128, 0, false));

        ALLOC_COUNT.with(|c| c.set(0));
        ALLOC_FAIL_AT.with(|f| f.set(Some(3)));
        let error = ws.ensure(ctx.device_id(), 256, false).unwrap_err();
        let message = error.to_string();
        assert!(
            message.contains("CUDA error 2") || message.to_lowercase().contains("memory"),
            "{error}"
        );
        assert_eq!(ws.cap, 128);
        assert_eq!(ws.x.as_ref().unwrap().len(), x_len);
        assert_eq!(ws.attn_session_key, Some((128, 128, 0, false)));
        assert!(ws.ensure(ctx.device_id(), 128, false).is_ok());
        assert_eq!(ws.cap, 128);
        ALLOC_FAIL_AT.with(|f| f.set(None));
    }
}
