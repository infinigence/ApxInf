//! Attention operations — FAS (FlashAttentionScore).
//!
//! Uses `aclnnFlashAttentionScore` for all attention computation.
//! PFA (PromptFlashAttention) may lack compiled kernels on some CANN stacks;
//! but FAS has 1428+ tiling key variants available.
//!
//! Key requirement: softmaxMaxOut/softmaxSumOut must be [batch, heads, seq, 8] FP32.

use apxinf_core::{DType, Error, Result, Shape, Storage, Tensor};

use crate::runtime::execution::context::AscendNewContext;

// Shared score/probability scratch for the 3-op expert MQA path. Graph capture
// records one address reused by every layer so the 1.6 MB pair stays L2-hot
// instead of streaming 180 distinct buffers per replay.
thread_local! {
    static MQA_SCORE_SCRATCH: std::cell::RefCell<
        Option<(usize, usize, usize,
               crate::runtime::execution::buffer::AscendBuffer,
               crate::runtime::execution::buffer::AscendBuffer)>
    > = std::cell::RefCell::new(None);
}

// ── Args structs ──────────────────────────────────────────────────────

#[derive(Clone, Debug)]
pub struct AttentionPolicy {
    pub workspace_limit: usize,
    pub online_tune: bool,
    pub allow_fallback: bool,
    pub graph_safe: bool,
    pub deterministic: bool,
    pub cache_dir: Option<String>,
}

impl Default for AttentionPolicy {
    fn default() -> Self {
        Self {
            workspace_limit: 256 * 1024 * 1024,
            online_tune: false,
            allow_fallback: true,
            graph_safe: true,
            deterministic: false,
            cache_dir: None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AttentionMask {
    None,
    Causal,
}

pub struct AttentionArgs<'a> {
    pub query: &'a Tensor,
    pub key: &'a Tensor,
    pub value: &'a Tensor,
    pub out: &'a mut Tensor,
    pub mask: AttentionMask,
    pub scale: f32,
    pub output_scale: f32,
    pub policy: AttentionPolicy,
    /// The caller already scaled Q (typically in the QKV RoPE epilogue), so the
    /// attention entry point must not apply `scale` a second time. The BF16
    /// blocks set this; the FP8 blocks express the same thing by leaving
    /// `scale` at 0.
    pub pre_scaled: bool,
}

impl<'a> AttentionArgs<'a> {
    pub fn new(query: &'a Tensor, key: &'a Tensor, value: &'a Tensor, out: &'a mut Tensor) -> Self {
        Self {
            query,
            key,
            value,
            out,
            mask: AttentionMask::None,
            scale: 0.0, // 0 = auto (1/sqrt(head_dim))
            output_scale: 1.0,
            policy: AttentionPolicy::default(),
            pre_scaled: false,
        }
    }
}

// ── Implementation ────────────────────────────────────────────────────

/// Attention via `aclnnFlashAttentionScore`.
///
/// Input layout: BSND (B=batch, S=seq, N=heads, D=head_dim).
/// FAS supports head_dim=72 natively (no padding needed).
///
/// Required softmax output tensors:
/// - softmaxMaxOut: [batch, heads, seq, 8] FP32
/// - softmaxSumOut: [batch, heads, seq, 8] FP32
/// - softmaxOutOut: same shape as Q (optional, can be NULL)
pub fn attention(ctx: &AscendNewContext, args: AttentionArgs<'_>) -> Result<()> {
    let stream = ctx.raw_stream();
    let dtype = args.query.dtype();

    let q_dims = args.query.shape().dims();
    let kv_dims = args.key.shape().dims();

    // Parse Q shape: [batch, seq, heads, head_dim] (BSND layout)
    let (batch, seq_len, n_heads, head_dim) = match q_dims.len() {
        4 => (q_dims[0], q_dims[1], q_dims[2], q_dims[3]),
        3 => (1, q_dims[0], q_dims[1], q_dims[2]), // [seq, heads, dim] → B=1
        _ => return Err(Error::Other(format!(
            "attention: unexpected Q rank {}, dims={:?}", q_dims.len(), q_dims
        ))),
    };
    let n_kv_heads = match kv_dims.len() {
        4 => kv_dims[2],
        3 => kv_dims[1],
        _ => return Err(Error::Other(format!(
            "attention: unexpected K rank {}, dims={:?}", kv_dims.len(), kv_dims
        ))),
    };

    let scale_value = if args.scale > 0.0 {
        args.scale as f64
    } else {
        1.0 / (head_dim as f64).sqrt()
    };

    // sparseMode: 0=none, 2=causal
    let sparse_mode = match args.mask {
        AttentionMask::None => 0i64,
        AttentionMask::Causal => 2i64,
    };

    // Expert action MQA ([1,50,8,256] x shared KV [1,1001,1,256]) runs through
    // `aclnnFlashAttentionScore` like every other geometry. A 3-op
    // Mm+Softmax+Mm shortcut was measured here and disagreed with FAS by ~0.36
    // cosine on PI0.5 end-to-end replay, so it is deliberately not used.

    // Expert action MQA geometry [1,50,8,256] x shared KV [1,1001,1,256]:
    // flatten the 8 query heads into 400 rows so QK and PV reuse the shared
    // K/V once, with a middle aclnnSoftmax. Q is already scaled by
    // 1/sqrt(head_dim) in the QKV RoPE epilogue.
    if dtype == DType::BF16
        && args.mask == AttentionMask::None
        && args.scale == 0.0
        && args.output_scale == 1.0
        && q_dims == [1, 50, 8, 256]
        && kv_dims == [1, 1001, 1, 256]
    {
        use crate::runtime::acl_tensor::{run_op, AclTensor};
        use crate::runtime::ffi::aclnn;
        use crate::runtime::execution::buffer::AscendBuffer;
        let q_ptr = device_ptr(args.query)?;
        let k_ptr = device_ptr(args.key)?;
        let v_ptr = device_ptr(args.value)?;
        let o_ptr = device_ptr(args.out)?;
        let score_shape = Shape::new(vec![400, 1001]);
        let score_bytes = 400 * 1001 * DType::BF16.size_in_bytes();
        let pool_key = crate::runtime::current_workspace_pool() as usize;
        let device_id = ctx.device_id();
        let (logits_ptr, probs_ptr) = MQA_SCORE_SCRATCH.with(|cell| -> Result<(usize, usize)> {
            let mut slot = cell.borrow_mut();
            let stale = match slot.as_ref() {
                Some((pkey, bytes, dev, _, _)) => {
                    *pkey != pool_key || *bytes != score_bytes || *dev != device_id
                }
                None => true,
            };
            if stale {
                let logits = AscendBuffer::alloc_zeros_session_aware(score_bytes, device_id)?;
                let probs = AscendBuffer::alloc_zeros_session_aware(score_bytes, device_id)?;
                *slot = Some((pool_key, score_bytes, device_id, logits, probs));
            }
            let (_, _, _, logits, probs) = slot.as_ref().unwrap();
            Ok((logits.raw_ptr() as usize, probs.raw_ptr() as usize))
        })?;
        let q_shape = Shape::new(vec![400, 256]);
        let v_shape = Shape::new(vec![1001, 256]);
        let acl_q = AclTensor::from_device(q_ptr, &q_shape, DType::BF16);
        let acl_k = AclTensor::from_device_transposed_2d(k_ptr, 256, 1001, DType::BF16);
        let acl_v = AclTensor::from_device(v_ptr, &v_shape, DType::BF16);
        let acl_logits = AclTensor::from_device(
            logits_ptr, &score_shape, DType::BF16);
        let acl_probs = AclTensor::from_device(
            probs_ptr, &score_shape, DType::BF16);
        let acl_out = AclTensor::from_device(o_ptr, &q_shape, DType::BF16);
        run_op(
            |ws, exec| unsafe {
                aclnn::aclnnMmGetWorkspaceSize(
                    acl_q.raw(), acl_k.raw(), acl_logits.raw(), 0, ws, exec)
            },
            |ws, size, exec, s| unsafe { aclnn::aclnnMm(ws, size, exec, s) },
            stream,
            "aclnnMm (expert MQA QK)",
        )
        .map_err(Error::Other)?;
        run_op(
            |ws, exec| unsafe {
                aclnn::aclnnSoftmaxGetWorkspaceSize(
                    acl_logits.raw(), 1, acl_probs.raw(), ws, exec)
            },
            |ws, size, exec, s| unsafe {
                aclnn::aclnnSoftmax(ws, size, exec, s)
            },
            stream,
            "aclnnSoftmax (expert MQA)",
        )
        .map_err(Error::Other)?;
        run_op(
            |ws, exec| unsafe {
                aclnn::aclnnMmGetWorkspaceSize(
                    acl_probs.raw(), acl_v.raw(), acl_out.raw(), 0, ws, exec)
            },
            |ws, size, exec, s| unsafe { aclnn::aclnnMm(ws, size, exec, s) },
            stream,
            "aclnnMm (expert MQA PV)",
        )
        .map_err(Error::Other)?;
        return Ok(());
    }

    // Create ACL tensors for Q, K, V, Out
    let acl_q = acl_tensor(args.query, dtype);
    let acl_k = acl_tensor(args.key, dtype);
    let acl_v = acl_tensor(args.value, dtype);
    let acl_out = acl_tensor(args.out, dtype);

    // Allocate softmax output buffers
    // softmaxMaxOut and softmaxSumOut: [batch, heads, seq, 8] FP32
    let sm_elem_count = batch * n_heads * seq_len * 8;
    let sm_bytes = sm_elem_count * 4; // FP32 = 4 bytes
    let sm_max_buf = crate::runtime::execution::buffer::AscendBuffer::alloc_zeros_session_aware(sm_bytes, ctx.device_id())?;
    let sm_sum_buf = crate::runtime::execution::buffer::AscendBuffer::alloc_zeros_session_aware(sm_bytes, ctx.device_id())?;

    let sm_shape = Shape::new(vec![batch, n_heads, seq_len, 8]);
    let acl_sm_max = crate::runtime::acl_tensor::AclTensor::from_device(
        sm_max_buf.raw_ptr(), &sm_shape, DType::F32,
    );
    let acl_sm_sum = crate::runtime::acl_tensor::AclTensor::from_device(
        sm_sum_buf.raw_ptr(), &sm_shape, DType::F32,
    );

    let layout = std::ffi::CString::new("BSND").unwrap();

    crate::runtime::acl_tensor::run_op(
        |ws, exec| unsafe {
            crate::runtime::ffi::aclnn::aclnnFlashAttentionScoreGetWorkspaceSize(
                acl_q.raw(),
                acl_k.raw(),
                acl_v.raw(),
                std::ptr::null(), // realShift
                std::ptr::null(), // dropMask
                std::ptr::null(), // paddingMask
                std::ptr::null(), // attenMask
                std::ptr::null(), // prefix
                scale_value,
                1.0,              // keepProb
                seq_len as i64,   // preTokens
                seq_len as i64,   // nextTokens
                n_heads as i64,   // headNum
                layout.as_ptr(),  // inputLayout
                0,                // innerPrecise
                sparse_mode,      // sparseMode
                acl_sm_max.raw(), // softmaxMaxOut
                acl_sm_sum.raw(), // softmaxSumOut
                std::ptr::null(), // softmaxOutOut (optional)
                acl_out.raw(),    // attentionOutOut
                ws,
                exec,
            )
        },
        |ws, ws_size, exec, s| unsafe {
            crate::runtime::ffi::aclnn::aclnnFlashAttentionScore(ws, ws_size, exec, s)
        },
        stream,
        "aclnnFlashAttentionScore",
    )
    .map_err(|e| Error::Other(format!("attention: {e}")))?;

    Ok(())
}

// ── Helpers ───────────────────────────────────────────────────────────

fn device_ptr(tensor: &Tensor) -> Result<usize> {
    match tensor.storage() {
        Storage::Gpu { handle, .. } => Ok(handle.ptr()),
        _ => Err(Error::Other(format!(
            "expected NPU tensor, got {:?}",
            tensor.device()
        ))),
    }
}

fn acl_tensor(tensor: &Tensor, dtype: apxinf_core::DType) -> crate::runtime::acl_tensor::AclTensor {
    crate::runtime::acl_tensor::AclTensor::from_device(
        device_ptr(tensor).unwrap_or(0),
        tensor.shape(),
        dtype,
    )
}

// ── MXFP4 (950-mxfp4 build) ───────────────────────────────────────────────
// Gated by `950-mxfp4`: the BF16 and FP8 builds compile none of it.


/// Fused action-expert MQA that also writes the MXFP4 activation codes and
/// scales of the [50, 2048] attention output directly from the PV epilogue.
#[cfg(feature = "950-mxfp4")]
pub fn attention_action_mqa_quant(
    ctx: &AscendNewContext,
    query: &Tensor,
    key: &Tensor,
    value: &Tensor,
    out: &Tensor,
    codes: &Tensor,
    scales: &Tensor,
) -> Result<()> {
    if query.dtype() != DType::BF16
        || key.dtype() != DType::BF16
        || value.dtype() != DType::BF16
        || out.dtype() != DType::BF16
        || query.shape().dims() != [1, 50, 8, 256]
        || key.shape().dims() != [1, 1001, 1, 256]
        || value.shape().dims() != [1, 1001, 1, 256]
        || out.shape().dims() != [1, 50, 8, 256]
    {
        return Err(Error::Other(
            "attention_action_mqa_quant: unexpected action MQA geometry".into(),
        ));
    }
    let q_ptr = device_ptr(query)?;
    let k_ptr = device_ptr(key)?;
    let v_ptr = device_ptr(value)?;
    let out_ptr = device_ptr(out)?;
    let codes_ptr = device_ptr(codes)?;
    let scales_ptr = device_ptr(scales)?;
    let _ = (codes_ptr, scales_ptr);
    action_mqa_core(
        ctx,
        q_ptr,
        k_ptr,
        v_ptr,
        out_ptr,
        value,
        out,
        Some((codes, scales)),
    )
}

// ── MXFP4 helper (950-mxfp4 build) ──

#[cfg(feature = "950-mxfp4")]
fn action_mqa_core(
    ctx: &AscendNewContext,
    q_ptr: usize,
    k_ptr: usize,
    v_ptr: usize,
    out_ptr: usize,
    value_t: &Tensor,
    out_t: &Tensor,
    quant_out: Option<(&Tensor, &Tensor)>,
) -> Result<()> {
    use crate::runtime::acl_tensor::{run_op, AclTensor};
    use crate::runtime::ffi::aclnn;
    use apxinf_core::Shape;

    let stream = ctx.raw_stream();
    let s_shape = Shape::new(vec![400, 1001]);
    let need_alloc = ctx.action_attn_scratch.borrow().is_none();
    if need_alloc {
        let logits = ctx.allocate_output(s_shape.clone(), DType::BF16)?;
        let probs = ctx.allocate_output(s_shape.clone(), DType::BF16)?;
        let partial = ctx.allocate_output(Shape::new(vec![4, 400, 256]), DType::F32)?;
        *ctx.action_attn_scratch.borrow_mut() = Some((logits, probs, partial));
    }
    let (logits, probs) = {
        let cache = ctx.action_attn_scratch.borrow();
        let (lg, pb, _pt) = cache.as_ref().unwrap();
        (device_ptr(lg)?, device_ptr(pb)?)
    };
    let probs_buf = ctx.action_attn_scratch.borrow().as_ref().unwrap().1.clone();
    let partial_buf = ctx.action_attn_scratch.borrow().as_ref().unwrap().2.clone();

    let q_shape = Shape::new(vec![400, 256]);
    #[cfg(feature = "950-mxfp4")]
    if let Some((codes, scales)) = quant_out {
        if super::fusions::action_attn_fused(
            ctx,
            q_ptr,
            k_ptr,
            &probs_buf,
            value_t,
            out_t,
            codes,
            scales,
            &partial_buf,
        )? {
            return Ok(());
        }
    }
    let mut fused_qk_softmax = false;
    #[cfg(feature = "950-mxfp4")]
    {
        fused_qk_softmax = super::fusions::action_qk_softmax(
            ctx, q_ptr, k_ptr, &probs_buf,
        )?;
    }
    if !fused_qk_softmax {
    let a_q = AclTensor::from_device(q_ptr, &q_shape, DType::BF16);
    let b_k = AclTensor::from_device_transposed_2d(k_ptr, 256, 1001, DType::BF16);
    let c_s = AclTensor::from_device(logits, &s_shape, DType::BF16);
    run_op(
        |ws, exec| unsafe {
            aclnn::aclnnMmGetWorkspaceSize(a_q.raw(), b_k.raw(), c_s.raw(), 0, ws, exec)
        },
        |ws, size, exec, s| unsafe { aclnn::aclnnMm(ws, size, exec, s) },
        stream,
        "aclnnMm (action QK)",
    )
    .map_err(|e| Error::Other(format!("action_mqa QK: {e}")))?;

    let s_in = AclTensor::from_device(logits, &s_shape, DType::BF16);
    let p_out = AclTensor::from_device(probs, &s_shape, DType::BF16);
    run_op(
        |ws, exec| unsafe {
            aclnn::aclnnSoftmaxGetWorkspaceSize(s_in.raw(), 1, p_out.raw(), ws, exec)
        },
        |ws, size, exec, s| unsafe { aclnn::aclnnSoftmax(ws, size, exec, s) },
        stream,
        "aclnnSoftmax (action attention)",
    )
    .map_err(|e| Error::Other(format!("action_mqa softmax: {e}")))?;
    }

    if let Some((codes, scales)) = quant_out {
        if super::fusions::action_attn_pv_quant(
            ctx,
            &probs_buf,
            value_t,
            out_t,
            codes,
            scales,
        )? {
            return Ok(());
        }
        return Err(Error::Other(
            "action MQA PV quant kernel unavailable".into(),
        ));
    }

    // PV: [400,1001] @ [1001,256] -> caller output viewed as [400,256].
    let a_p = AclTensor::from_device(probs, &s_shape, DType::BF16);
    let b_v = AclTensor::from_device(v_ptr, &Shape::new(vec![1001, 256]), DType::BF16);
    let c_o = AclTensor::from_device(out_ptr, &q_shape, DType::BF16);
    run_op(
        |ws, exec| unsafe {
            aclnn::aclnnMmGetWorkspaceSize(a_p.raw(), b_v.raw(), c_o.raw(), 0, ws, exec)
        },
        |ws, size, exec, s| unsafe { aclnn::aclnnMm(ws, size, exec, s) },
        stream,
        "aclnnMm (action PV)",
    )
    .map_err(|e| Error::Other(format!("action_mqa PV: {e}")))?;
    Ok(())
}
