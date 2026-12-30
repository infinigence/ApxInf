//! Attention operations — FAS (FlashAttentionScore).
//!
//! Uses `aclnnFlashAttentionScore` and a shape-specific 910B4 multi-query path.
//! PFA (PromptFlashAttention) may lack compiled kernels on some CANN stacks;
//! but FAS has 1428+ tiling key variants available.
//!
//! Key requirement: softmaxMaxOut/softmaxSumOut must be [batch, heads, seq, 8] FP32.

use apxinf_core::{DType, Error, Result, Shape, Storage, Tensor};

use crate::runtime::execution::context::AscendNewContext;

#[cfg(feature = "910b-selective-int8")]
const SMALL_MQA_LIVE_KEYS: usize = 1001;
#[cfg(feature = "910b-selective-int8")]
pub(in crate::ops::npu910) const SMALL_MQA_PADDED_KEYS: usize = 1024;
#[cfg(feature = "910b-selective-int8")]
pub(in crate::ops::npu910) const SMALL_MQA_PACKED_VALUE_SHAPE: [usize; 4] = [16, 64, 16, 16];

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
        }
    }
}

/// Caller-owned FlashAttentionScore statistics buffers.
///
/// Consecutive calls can reuse these outputs on the same stream. The caller
/// must keep their storage alive until the queued work and any graph replays finish.
pub struct FlashAttentionStats {
    max: Tensor,
    sum: Tensor,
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
    attention_impl(ctx, args, None, None)
}

/// Use a device-resident [query rows, key rows] boolean mask (true hides a key).
/// Keep this buffer alive through graph replay and update its contents between requests.
pub fn attention_with_padding_mask(
    ctx: &AscendNewContext,
    args: AttentionArgs<'_>,
    mask: &crate::runtime::execution::buffer::AscendBuffer,
) -> Result<()> {
    attention_impl(ctx, args, None, Some(mask))
}

/// Run FlashAttentionScore with reusable max and sum output storage.
/// An empty slot is initialized for the query shape on its first call.
pub fn attention_with_stats(
    ctx: &AscendNewContext,
    args: AttentionArgs<'_>,
    stats: &mut Option<FlashAttentionStats>,
) -> Result<()> {
    attention_impl(ctx, args, Some(stats), None)
}

fn attention_impl(
    ctx: &AscendNewContext,
    args: AttentionArgs<'_>,
    stats: Option<&mut Option<FlashAttentionStats>>,
    mask: Option<&crate::runtime::execution::buffer::AscendBuffer>,
) -> Result<()> {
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

    #[cfg(feature = "910b-selective-int8")]
    if stats.is_none()
        && mask.is_none()
        && q_dims == [1, 50, 8, 256]
        && kv_dims == [1, SMALL_MQA_LIVE_KEYS, 1, 256]
        && args.value.shape() == args.key.shape()
        && args.out.shape() == args.query.shape()
        && [args.query, args.key, args.value, args.out]
            .iter()
            .all(|tensor| tensor.dtype() == DType::BF16)
        && args.mask == AttentionMask::None
        && scale_value == 0.0625
        && args.output_scale == 1.0
        && super::super::fusions::prefer_small_mqa()
    {
        return small_mqa(ctx, args, SMALL_MQA_LIVE_KEYS, None, None, false, None);
    }

    // In unmasked MQA, all eight heads use the same K/V rows and each
    // query has its own softmax. BSND is already contiguous in that order.
    // Folding the heads into the query sequence selects a faster CANN tiling
    // for the PI0.5 prefix on 910B4 without moving any data.
    #[cfg(feature = "910b-selective-int8")]
    let fold_query_heads = mask.is_none() && q_dims == [1, 951, 8, 256]
        && kv_dims == [1, 951, 1, 256]
        && args.value.shape() == args.key.shape()
        && args.out.shape() == args.query.shape()
        && [args.query, args.key, args.value, args.out]
            .iter()
            .all(|tensor| tensor.dtype() == DType::BF16)
        && args.mask == AttentionMask::None
        && scale_value == 0.0625
        && args.output_scale == 1.0
        && super::super::fusions::supports_native_fusions();
    #[cfg(not(feature = "910b-selective-int8"))]
    let fold_query_heads = false;

    let (seq_len, n_heads, acl_q, acl_out) = if fold_query_heads {
        let rows = seq_len * n_heads;
        let shape = Shape::new(vec![batch, rows, 1, head_dim]);
        (
            rows,
            1,
            crate::runtime::acl_tensor::AclTensor::from_device(device_ptr(args.query)?, &shape, dtype),
            crate::runtime::acl_tensor::AclTensor::from_device(device_ptr(args.out)?, &shape, dtype),
        )
    } else {
        (
            seq_len,
            n_heads,
            acl_tensor(args.query, dtype),
            acl_tensor(args.out, dtype),
        )
    };
    let acl_k = acl_tensor(args.key, dtype);
    let acl_v = acl_tensor(args.value, dtype);

    let sm_shape = Shape::new(vec![batch, n_heads, seq_len, 8]);
    let (sm_max_buf, sm_sum_buf);
    let (max_ptr, sum_ptr) = if let Some(slot) = stats {
        let stats = match slot {
            Some(stats) => stats,
            None => slot.insert(FlashAttentionStats {
                max: ctx.allocate_output(sm_shape.clone(), DType::F32)?,
                sum: ctx.allocate_output(sm_shape.clone(), DType::F32)?,
            }),
        };
        if stats.max.shape() != &sm_shape {
            return Err(Error::Other("invalid FlashAttentionScore statistics shape".into()));
        }
        super::super::gemm::validate_bindings(
            ctx,
            &[args.query, args.key, args.value],
            &[args.out, &stats.max, &stats.sum],
        )?;
        (device_ptr(&stats.max)?, device_ptr(&stats.sum)?)
    } else {
        use crate::runtime::execution::buffer::AscendBuffer;

        let sm_bytes = sm_shape.numel() * DType::F32.size_in_bytes();
        sm_max_buf = AscendBuffer::alloc_zeros_session_aware(sm_bytes, ctx.device_id())?;
        sm_sum_buf = AscendBuffer::alloc_zeros_session_aware(sm_bytes, ctx.device_id())?;
        (sm_max_buf.raw_ptr(), sm_sum_buf.raw_ptr())
    };
    let acl_sm_max = crate::runtime::acl_tensor::AclTensor::from_device(max_ptr, &sm_shape, DType::F32);
    let acl_sm_sum = crate::runtime::acl_tensor::AclTensor::from_device(sum_ptr, &sm_shape, DType::F32);

    let acl_mask = if let Some(mask) = mask {
        let key_rows = kv_dims[kv_dims.len() - 3];
        if mask.device_id() != ctx.device_id() || mask.size() != seq_len * key_rows {
            return Err(Error::Other("FlashAttentionScore: invalid padding mask binding".into()));
        }
        Some(crate::runtime::acl_tensor::AclTensor::from_device_bool(
            mask.raw_ptr(), seq_len, key_rows,
        ))
    } else {
        None
    };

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
                acl_mask.as_ref().map_or(std::ptr::null(), |mask| mask.raw()), // attenMask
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

/// Storage rows for the 910B4 padded short-query MQA path.
#[cfg(feature = "910b-selective-int8")]
pub fn padded_small_mqa_rows(query: &[usize], live_keys: usize, kv_heads: usize) -> Option<usize> {
    (query == [50, 8, 256]
        && live_keys == SMALL_MQA_LIVE_KEYS
        && kv_heads == 1
        && super::super::fusions::prefer_small_mqa())
    .then_some(SMALL_MQA_PADDED_KEYS)
}

/// Zero the padding in two physical [1024,256] BF16 KV buffers.
#[cfg(feature = "910b-selective-int8")]
pub fn init_padded_small_mqa_cache(
    ctx: &AscendNewContext,
    key: &mut Tensor,
    value: &mut Tensor,
) -> Result<()> {
    if [key as &Tensor, value as &Tensor].iter().any(|tensor| {
        tensor.dtype() != DType::BF16 || tensor.shape().dims() != [SMALL_MQA_PADDED_KEYS, 256]
    }) || !super::super::fusions::prefer_small_mqa()
    {
        return Err(Error::Other("invalid padded small MQA cache".into()));
    }
    super::super::gemm::validate_bindings(ctx, &[], &[key, value])?;
    super::super::fusions::enqueue_init_padded_small_mqa_cache(ctx, key, value)
}

/// Pack the 951 BF16 prefix rows into the padded MQA PV operand and zero
/// the remaining rows. Action RoPE replaces rows 951 through 1000 per step.
#[cfg(feature = "910b-selective-int8")]
pub fn try_pack_padded_small_mqa_value(
    ctx: &AscendNewContext,
    value: &Tensor,
) -> Result<Option<Tensor>> {
    #[cfg(apxinf_910b4_rope_vector)]
    if super::super::fusions::prefer_packed_small_mqa_value()
        && value.shape().dims() == [SMALL_MQA_PADDED_KEYS, 256]
        && value.dtype() == DType::BF16
    {
        let packed = ctx.allocate_output(Shape::new(SMALL_MQA_PACKED_VALUE_SHAPE.to_vec()), DType::BF16)?;
        super::super::gemm::validate_bindings(ctx, &[value], &[&packed])?;
        super::super::fusions::enqueue_pack_padded_mqa_value(ctx, value, &packed)?;
        return Ok(Some(packed));
    }
    let _ = (ctx, value);
    Ok(None)
}

/// Run unmasked, scaled BF16 MQA with initialized padding in the physical KV buffers.
#[cfg(feature = "910b-selective-int8")]
pub fn padded_small_mqa(
    ctx: &AscendNewContext,
    args: AttentionArgs<'_>,
    live_keys: usize,
) -> Result<()> {
    padded_small_mqa_with_scratch(ctx, args, live_keys, None)
}

/// Run padded MQA with optional caller-owned BF16 [400,1024] score storage.
/// The storage can be reused after PV on the same stream.
#[cfg(feature = "910b-selective-int8")]
pub fn padded_small_mqa_with_scratch(
    ctx: &AscendNewContext,
    args: AttentionArgs<'_>,
    live_keys: usize,
    scores: Option<&mut Tensor>,
) -> Result<()> {
    padded_small_mqa_with_packed_value(ctx, args, live_keys, scores, None)
}

/// Run padded MQA, optionally taking the value rows from the BF16 NZ cache
/// initialized by `try_pack_padded_small_mqa_value` and updated by action RoPE.
#[cfg(feature = "910b-selective-int8")]
pub fn padded_small_mqa_with_packed_value(
    ctx: &AscendNewContext,
    args: AttentionArgs<'_>,
    live_keys: usize,
    scores: Option<&mut Tensor>,
    packed_value: Option<&Tensor>,
) -> Result<()> {
    padded_small_mqa_with_schedule(ctx, args, live_keys, scores, packed_value, false)
}

/// Run padded MQA with the native scheduling policy for a concurrently replayed prefix.
#[cfg(feature = "910b-selective-int8")]
pub fn padded_small_mqa_with_schedule(
    ctx: &AscendNewContext,
    args: AttentionArgs<'_>,
    live_keys: usize,
    scores: Option<&mut Tensor>,
    packed_value: Option<&Tensor>,
    overlaps_prefix: bool,
) -> Result<()> {
    padded_small_mqa_impl(ctx, args, live_keys, scores, packed_value, overlaps_prefix, None)
}

#[cfg(feature = "910b-selective-int8")]
pub fn padded_small_mqa_with_valid_prefix(
    ctx: &AscendNewContext,
    args: AttentionArgs<'_>,
    scores: Option<&mut Tensor>,
    packed_value: Option<&Tensor>,
    overlaps_prefix: bool,
    valid_prefix: &crate::runtime::execution::buffer::AscendBuffer,
) -> Result<()> {
    if valid_prefix.device_id() != ctx.device_id() || valid_prefix.size() != 4 {
        return Err(Error::Other("invalid small MQA prefix length buffer".into()));
    }
    padded_small_mqa_impl(
        ctx, args, SMALL_MQA_LIVE_KEYS, scores, packed_value, overlaps_prefix, Some(valid_prefix),
    )
}

#[cfg(feature = "910b-selective-int8")]
fn padded_small_mqa_impl(
    ctx: &AscendNewContext,
    args: AttentionArgs<'_>,
    live_keys: usize,
    scores: Option<&mut Tensor>,
    packed_value: Option<&Tensor>,
    overlaps_prefix: bool,
    valid_prefix: Option<&crate::runtime::execution::buffer::AscendBuffer>,
) -> Result<()> {
    if padded_small_mqa_rows(&[50, 8, 256], live_keys, 1).is_none()
        || args.query.shape().dims() != [1, 50, 8, 256]
        || args.key.shape().dims() != [1, SMALL_MQA_PADDED_KEYS, 1, 256]
        || args.value.shape() != args.key.shape()
        || args.out.shape() != args.query.shape()
        || [args.query, args.key, args.value, args.out as &Tensor]
            .iter()
            .any(|tensor| tensor.dtype() != DType::BF16)
        || args.mask != AttentionMask::None
        || !matches!(args.scale, 0.0 | 0.0625)
        || args.output_scale != 1.0
        || packed_value.is_some_and(|value| {
            value.dtype() != DType::BF16 || value.shape().dims() != SMALL_MQA_PACKED_VALUE_SHAPE
        })
    {
        return Err(Error::Other("invalid padded small MQA bindings".into()));
    }
    small_mqa(ctx, args, SMALL_MQA_PADDED_KEYS, scores, packed_value, overlaps_prefix, valid_prefix)
}

// All eight query heads share one key/value head. Flattening S and H
// gives independent query rows in the original BSND output order.
#[cfg(feature = "910b-selective-int8")]
fn small_mqa(
    ctx: &AscendNewContext,
    args: AttentionArgs<'_>,
    kv_rows: usize,
    scores: Option<&mut Tensor>,
    packed_value: Option<&Tensor>,
    overlaps_prefix: bool,
    valid_prefix: Option<&crate::runtime::execution::buffer::AscendBuffer>,
) -> Result<()> {
    use crate::runtime::acl_tensor::AclTensor;
    use crate::runtime::ffi::aclnn;

    let inputs = [args.query, args.key, packed_value.unwrap_or(args.value)];
    let q_shape = Shape::new(vec![400, 256]);
    let score_shape = Shape::new(vec![400, kv_rows]);
    let kv_shape = Shape::new(vec![kv_rows, 256]);
    let kv_storage_rows = kv_rows as i64;
    let padded = kv_rows == SMALL_MQA_PADDED_KEYS;
    let mut allocated_scores;
    let logits = if let Some(scores) = scores {
        if scores.shape() != &score_shape || scores.dtype() != DType::BF16 {
            return Err(Error::Other("invalid padded small MQA score storage".into()));
        }
        super::super::gemm::validate_bindings(ctx, &inputs, &[args.out, scores])?;
        scores
    } else {
        super::super::gemm::validate_bindings(ctx, &inputs, &[args.out])?;
        allocated_scores = ctx.allocate_output(score_shape.clone(), DType::BF16)?;
        &mut allocated_scores
    };
    // The padded softmax stages whole rows in UB before overwriting them.
    // PV is the next consumer and can read its probabilities from the same buffer.
    let mut probs = if padded {
        None
    } else {
        Some(ctx.allocate_output(score_shape.clone(), DType::BF16)?)
    };
    let desc = |tensor: &Tensor, shape: &Shape, storage: &[i64]| -> Result<AclTensor> {
        Ok(AclTensor::from_device_with_storage(
            device_ptr(tensor)?,
            shape,
            DType::BF16,
            storage,
        ))
    };
    let mm = |a: &AclTensor, b: &AclTensor, out: &AclTensor, name| {
        crate::runtime::acl_tensor::run_op(
            |ws, exec| unsafe {
                aclnn::aclnnMmGetWorkspaceSize(a.raw(), b.raw(), out.raw(), 0, ws, exec)
            },
            |ws, size, exec, stream| unsafe { aclnn::aclnnMm(ws, size, exec, stream) },
            ctx.raw_stream(),
            name,
        )
        .map_err(Error::Other)
    };
    if !padded
        || !super::super::fusions::try_padded_small_mqa_qk(
            ctx, args.query, args.key, logits, overlaps_prefix,
        )?
    {
        let q = desc(args.query, &q_shape, &[400, 256])?;
        let k_t = AclTensor::from_device_transposed_2d(
            device_ptr(args.key)?, 256, kv_rows, DType::BF16,
        );
        let score = desc(logits, &score_shape, &[400, kv_storage_rows])?;
        mm(&q, &k_t, &score, "aclnnMm (MQA QK)")?;
    }
    super::super::fusions::enqueue_small_mqa_scaled_softmax(ctx, logits, probs.as_mut(), valid_prefix)?;
    let probabilities = probs.as_ref().unwrap_or(logits);
    let value = if let Some(packed) = packed_value {
        if padded
            && super::super::fusions::try_padded_small_mqa_pv(
                ctx, probabilities, packed, args.out, overlaps_prefix,
            )?
        {
            return Ok(());
        }
        AclTensor::from_device_nz_bf16(device_ptr(packed)?, kv_rows, 256)
    } else {
        desc(args.value, &kv_shape, &[kv_storage_rows, 256])?
    };
    mm(
        &desc(probabilities, &score_shape, &[400, kv_storage_rows])?,
        &value,
        &desc(args.out, &q_shape, &[400, 256])?,
        "aclnnMm (MQA PV)",
    )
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
