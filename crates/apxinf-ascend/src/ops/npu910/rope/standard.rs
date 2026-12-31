//! RoPE (Rotary Position Embedding) operations.
//!
//! Uses `aclnnApplyRotaryPosEmb` for the rotation. QKV splitting and
//! KV cache writes are handled via D2D copies.
//!
//! cos/sin tables are cached in a thread-local keyed by
//! `(seq_len, head_dim, theta, position_offset, n_heads)` so that
//! graph capture can reuse the warmup-pass device buffers without
//! re-issuing H2D transfers (forbidden during RI capture).

use std::cell::RefCell;

use apxinf_core::{DType, Device, Error, Result, Shape, Storage, Tensor};

use crate::runtime::execution::context::AscendNewContext;

// ── Args structs ──────────────────────────────────────────────────────

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RopeSemantic {
    /// Grouped-query split with rotary embedding on Q and K.
    SplitQkvRope,
    /// Vision MHA split with optional bias, no rotation.
    SplitQkvBias,
}

pub struct RopeArgs<'a> {
    pub semantic: RopeSemantic,
    pub qkv: &'a Tensor,
    pub bias: Option<&'a Tensor>,
    pub q: &'a mut Tensor,
    pub k: &'a mut Tensor,
    pub v: &'a mut Tensor,
    pub q_heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub theta: f32,
    pub position_offset: usize,
    pub kv_output_offset: usize,
}

// ── cos/sin device cache (RI-capture compatible) ─────────────────────

use std::collections::HashMap;

struct CosSinEntry {
    cos_ptr: usize,
    sin_ptr: usize,
    // Keep device buffers alive
    _cos_buf: crate::runtime::execution::buffer::AscendBuffer,
    _sin_buf: crate::runtime::execution::buffer::AscendBuffer,
}

thread_local! {
    static COS_SIN_CACHE: RefCell<HashMap<(usize, usize, u32, usize, usize), CosSinEntry>> =
        RefCell::new(HashMap::new());
}

/// Compute cos/sin on CPU, H2D to device, and cache the device buffers.
/// On subsequent calls with the same key, returns cached pointers
/// without any H2D transfer — safe for RI capture.
fn get_or_compute_cos_sin(
    ctx: &AscendNewContext,
    seq_len: usize,
    head_dim: usize,
    theta: f32,
    position_offset: usize,
    n_heads: usize,
) -> Result<(usize, usize)> {
    let key = (seq_len, head_dim, theta.to_bits(), position_offset, n_heads);

    // Check cache
    let cached = COS_SIN_CACHE.with(|c| c.borrow().contains_key(&key));
    if cached {
        return COS_SIN_CACHE.with(|c| {
            let map = c.borrow();
            let entry = map.get(&key).unwrap();
            let result = (entry.cos_ptr, entry.sin_ptr);
            Ok(result)
        });
    }

    // Compute cos/sin on CPU
    let half_dim = head_dim / 2;
    let mut cos_half = Vec::with_capacity(seq_len * half_dim);
    let mut sin_half = Vec::with_capacity(seq_len * half_dim);
    for s in 0..seq_len {
        let pos = (position_offset + s) as f64;
        for i in 0..half_dim {
            let freq = (theta as f64).powf(-2.0 * (i as f64) / (head_dim as f64));
            let angle = pos * freq;
            cos_half.push(angle.cos() as f32);
            sin_half.push(angle.sin() as f32);
        }
    }

    // cos_n1_fix_applied: aclnnRotaryPositionEmbedding expects cos/sin N axis = 1
    // (broadcast to all heads). Filling [seq, 1, head_dim] instead of [seq, n_heads, head_dim].
    // Build full head_dim cos/sin in HALF layout: [c0,c1,...,c127, c0,c1,...,c127]
    // This matches Gemma's `cat((freqs, freqs), dim=-1)` and ACL mode=0 (half).
    let total_elems = seq_len * head_dim;
    let mut cos_bf16: Vec<u16> = Vec::with_capacity(total_elems);
    let mut sin_bf16: Vec<u16> = Vec::with_capacity(total_elems);
    for s in 0..seq_len {
        // First half: c0, c1, ..., c(half_dim-1)
        for i in 0..half_dim {
            let c_bits = cos_half[s * half_dim + i].to_bits();
            let c_bf16 = (c_bits >> 16) as u16;
            cos_bf16.push(c_bf16);
        }
        // Second half: repeat c0, c1, ..., c(half_dim-1)
        for i in 0..half_dim {
            let c_bits = cos_half[s * half_dim + i].to_bits();
            let c_bf16 = (c_bits >> 16) as u16;
            cos_bf16.push(c_bf16);
        }
        // Same for sin
        for i in 0..half_dim {
            let s_bits = sin_half[s * half_dim + i].to_bits();
            let s_bf16 = (s_bits >> 16) as u16;
            sin_bf16.push(s_bf16);
        }
        for i in 0..half_dim {
            let s_bits = sin_half[s * half_dim + i].to_bits();
            let s_bf16 = (s_bits >> 16) as u16;
            sin_bf16.push(s_bf16);
        }
    }

    let cos_bytes_vec: Vec<u8> = bytemuck::cast_slice(&cos_bf16).to_vec();
    let sin_bytes_vec: Vec<u8> = bytemuck::cast_slice(&sin_bf16).to_vec();
    let cos_bytes_len = cos_bytes_vec.len();
    let sin_bytes_len = sin_bytes_vec.len();

    // H2D transfer (outside RI capture — warmup path).
    // Use session-aware alloc to avoid aclrtMemset during RI capture.
    let cos_buf = crate::runtime::execution::buffer::AscendBuffer::alloc_zeros(cos_bytes_len, ctx.device_id())?;
    let sin_buf = crate::runtime::execution::buffer::AscendBuffer::alloc_zeros(sin_bytes_len, ctx.device_id())?;
    cos_buf.copy_host_bytes_blocking(&cos_bytes_vec)?;
    sin_buf.copy_host_bytes_blocking(&sin_bytes_vec)?;

    let cos_ptr = cos_buf.raw_ptr();
    let sin_ptr = sin_buf.raw_ptr();

    // Cache the device buffers
    COS_SIN_CACHE.with(|c| {
        c.borrow_mut().insert(key, CosSinEntry {
            cos_ptr,
            sin_ptr,
            _cos_buf: cos_buf,
            _sin_buf: sin_buf,
        });
    });

    Ok((cos_ptr, sin_ptr))
}

// ── Implementation ────────────────────────────────────────────────────

/// Whether prefix RoPE can publish the packed value cache directly.
#[cfg(feature = "910b-selective-int8")]
pub fn supports_rope_packed_prefix_value() -> bool {
    #[cfg(apxinf_910b4_rope_vector)]
    return super::super::fusions::prefer_rope_packed_prefix_value();
    #[cfg(not(apxinf_910b4_rope_vector))]
    false
}

/// Allocate the NZ value cache for the 951-row prefix RoPE path.
#[cfg(feature = "910b-selective-int8")]
pub fn try_allocate_rope_packed_prefix_value(ctx: &AscendNewContext) -> Result<Option<Tensor>> {
    if supports_rope_packed_prefix_value() {
        return ctx
            .allocate_output(
                Shape::new(super::super::attention::SMALL_MQA_PACKED_VALUE_SHAPE.to_vec()),
                DType::BF16,
            )
            .map(Some);
    }
    Ok(None)
}

/// Write dense prefix K/V and the NZ value cache for action PV.
/// Clear the physical tail in both layouts when the dense caches have 1024 rows.
#[cfg(feature = "910b-selective-int8")]
pub fn rope_with_packed_prefix_value(
    ctx: &AscendNewContext,
    args: RopeArgs<'_>,
    packed_value: &mut Tensor,
) -> Result<()> {
    #[cfg(apxinf_910b4_rope_vector)]
    if super::super::fusions::prefer_packed_small_mqa_value()
        && args.semantic == RopeSemantic::SplitQkvRope
        && args.bias.is_none()
        && args.qkv.shape().dims() == [951, 2560]
        && args.q_heads == 8
        && args.kv_heads == 1
        && args.kv_output_offset == 0
        && packed_value.shape().dims() == super::super::attention::SMALL_MQA_PACKED_VALUE_SHAPE
        && packed_value.dtype() == DType::BF16
        && super::super::fusions::supports_rope(ctx, &args)
    {
        super::super::gemm::validate_bindings(ctx, &[args.qkv], &[args.q, args.k, args.v, packed_value])?;
        let (cos, sin) = get_or_compute_cos_sin(
            ctx, 951, args.head_dim, args.theta, args.position_offset, args.q_heads,
        )?;
        return super::super::fusions::enqueue_rope_with_packed_prefix_value(
            ctx, &args, packed_value, cos, sin,
        );
    }
    let _ = (ctx, args, packed_value);
    Err(Error::Other("invalid padded MQA prefix RoPE bindings".into()))
}

/// Write the action suffix to both the ND and the padded NZ value caches.
#[cfg(feature = "910b-selective-int8")]
pub fn rope_with_packed_action_value(
    ctx: &AscendNewContext,
    args: RopeArgs<'_>,
    packed_value: &Tensor,
) -> Result<()> {
    rope_with_action_value_layout(ctx, args, packed_value, true)
}

/// Write the action value suffix only to the NZ cache consumed by padded MQA.
#[cfg(feature = "910b-selective-int8")]
pub fn rope_with_nz_action_value(
    ctx: &AscendNewContext,
    args: RopeArgs<'_>,
    packed_value: &Tensor,
) -> Result<()> {
    rope_with_action_value_layout(ctx, args, packed_value, false)
}

#[cfg(feature = "910b-selective-int8")]
fn rope_with_action_value_layout(
    ctx: &AscendNewContext,
    args: RopeArgs<'_>,
    packed_value: &Tensor,
    store_dense_value: bool,
) -> Result<()> {
    #[cfg(apxinf_910b4_rope_vector)]
    if super::super::fusions::prefer_packed_small_mqa_value()
        && args.semantic == RopeSemantic::SplitQkvRope
        && args.bias.is_none()
        && args.qkv.shape().dims() == [50, 2560]
        && args.q_heads == 8
        && args.kv_heads == 1
        && args.kv_output_offset == 951
        && packed_value.shape().dims() == super::super::attention::SMALL_MQA_PACKED_VALUE_SHAPE
        && packed_value.dtype() == DType::BF16
        && super::super::fusions::supports_rope(ctx, &args)
    {
        super::super::gemm::validate_bindings(ctx, &[args.qkv], &[args.q, args.k, args.v, packed_value])?;
        let (cos, sin) = get_or_compute_cos_sin(
            ctx, 50, args.head_dim, args.theta, args.position_offset, args.q_heads,
        )?;
        return super::super::fusions::enqueue_rope_with_packed_action_value(
            ctx, &args, packed_value, cos, sin, store_dense_value,
        );
    }
    let _ = (ctx, args, packed_value, store_dense_value);
    Err(Error::Other("invalid padded MQA action RoPE bindings".into()))
}

/// Width supported by the FP32 half-rotation path for packed heads.
#[cfg(feature = "910b-bf16-cann")]
pub fn supports_f32_half_rotation(width: usize) -> bool {
    width == 64
}

/// Apply half-layout RoPE with FP32 activations and coefficients. Tables have
/// shape [tokens, 1, width] and repeat each sine and cosine half.
#[cfg(feature = "910b-bf16-cann")]
pub fn rotate_half_f32(
    ctx: &AscendNewContext,
    input: &Tensor,
    cos: &Tensor,
    sin: &Tensor,
    output: &mut Tensor,
) -> Result<()> {
    use crate::runtime::{
        acl_tensor::{run_op, AclTensor},
        ffi::aclnn,
    };

    let &[tokens, heads, width] = input.shape().dims() else {
        return Err(Error::Contract("FP32 half rotation requires TND input"));
    };
    if tokens == 0
        || heads == 0
        || !supports_f32_half_rotation(width)
        || output.shape() != input.shape()
        || cos.shape().dims() != [tokens, 1, width]
        || sin.shape() != cos.shape()
        || [input, cos, sin, output]
            .iter()
            .any(|t| t.dtype() != DType::F32)
    {
        return Err(Error::Contract("incompatible FP32 half rotation operands"));
    }
    super::super::gemm::validate_bindings(ctx, &[input, cos, sin], &[output])?;
    let descriptor = |t: &Tensor| -> Result<AclTensor> {
        Ok(AclTensor::from_device(
            device_ptr(t)?,
            t.shape(),
            DType::F32,
        ))
    };
    let (input, cos, sin, output) = (
        descriptor(input)?,
        descriptor(cos)?,
        descriptor(sin)?,
        descriptor(output)?,
    );
    run_op(
        |ws, exec| unsafe {
            aclnn::aclnnRotaryPositionEmbeddingGetWorkspaceSize(
                input.raw(),
                cos.raw(),
                sin.raw(),
                0,
                output.raw(),
                ws,
                exec,
            )
        },
        |ws, bytes, exec, stream| unsafe {
            aclnn::aclnnRotaryPositionEmbedding(ws, bytes, exec, stream)
        },
        ctx.raw_stream(),
        "aclnnRotaryPositionEmbedding(FP32)",
    )
    .map_err(Error::Other)
}

/// RoPE: split QKV, apply rotary embedding, optionally write K/V to cache.
///
/// QKV layout: [seq_len, (q_heads + 2*kv_heads) * head_dim]  (2D contiguous)
/// Q output: [seq_len, q_heads, head_dim]  (contiguous)
/// K output: [seq_len, kv_heads, head_dim] (contiguous)
/// V output: [seq_len, kv_heads, head_dim] (contiguous)
///
/// QKV split uses `aclnnSplitWithSize` (single op, replaces per-token D2D loop).
/// Bias add uses `aclnnAdd` with broadcasting (replaces per-token add_inplace loop).
pub fn rope(ctx: &AscendNewContext, args: RopeArgs<'_>) -> Result<()> {
    let stream = ctx.raw_stream();
    let dtype = args.qkv.dtype();

    let qkv_dims = args.qkv.shape().dims();
    let seq_len = qkv_dims[0];
    let head_dim = args.head_dim;
    let kv_heads = args.kv_heads;
    let q_heads = args.q_heads;

    let elem_size = dtype.size_in_bytes();
    let q_cols = q_heads * head_dim;
    let kv_cols = kv_heads * head_dim;
    let total_cols = q_cols + 2 * kv_cols;

    let qkv_ptr = device_ptr(args.qkv)?;
    let q_out_ptr = device_ptr(args.q)?;
    let k_out_base = device_ptr(args.k)?;
    let v_out_base = device_ptr(args.v)?;

    // Apply kv_output_offset: when writing K/V into a persistent cache, the
    // caller passes the row offset where this call's K/V should be written
    // (e.g. after the prefix rows). cuda-new handles this in its ABI kernel;
    // ascend must shift the destination pointer manually. Without this, every
    // denoise step would overwrite the prefix K/V at the cache start instead
    // of appending after it.
    let kv_row_bytes = kv_cols * elem_size;
    let kv_offset_bytes = args.kv_output_offset * kv_row_bytes;
    let k_out_ptr = k_out_base + kv_offset_bytes;
    let v_out_ptr = v_out_base + kv_offset_bytes;

    #[cfg(feature = "910b-selective-int8")]
    if args.semantic == RopeSemantic::SplitQkvRope && args.bias.is_none()
        && super::super::fusions::experiment_flag("l_rope_v2")
        && super::super::fusions::supports_rope_v2(ctx, &args)
    {
        let (cos,sin) = get_or_compute_cos_sin(ctx, seq_len, head_dim, args.theta, args.position_offset, q_heads)?;
        super::super::fusions::enqueue_rope_v2(ctx, &args, cos, sin)?;
        return Ok(());
    }
    #[cfg(feature = "910b-selective-int8")]
    if args.semantic == RopeSemantic::SplitQkvRope && args.bias.is_none()
        && super::super::fusions::supports_rope(ctx, &args)
    {
        let (cos,sin) = get_or_compute_cos_sin(ctx, seq_len, head_dim, args.theta, args.position_offset, q_heads)?;
        super::super::fusions::enqueue_rope(ctx, &args, cos, sin)?;
        return Ok(());
    }
    // Apply bias while splitting vision QKV.
    #[cfg(feature = "910b-selective-int8")]
    let use_fused_bias = args.semantic == RopeSemantic::SplitQkvBias
        && super::super::fusions::prefer_qkv_bias_fusion(seq_len);
    #[cfg(feature = "910b-selective-int8")]
    if use_fused_bias && super::super::fusions::use_qkv_bias_v2(ctx, &args) {
        super::super::fusions::enqueue_qkv_bias_v2(ctx, &args)?;
        return Ok(());
    }
    #[cfg(feature = "910b-selective-int8")]
    if use_fused_bias && super::super::fusions::supports_qkv_bias(ctx, &args) {
        super::super::fusions::enqueue_qkv_bias(ctx, &args)?;
        return Ok(());
    }
    // Split Q, K, V out of the contiguous QKV buffer.
    //
    // iter_27: this used to be three `aclnnSlice` launches. The comment that stood here said
    // `aclnnSplitWithSize` SIGSEGVs on this stack, citing "iter4 + iter8" -- but that comment
    // predates both of those rounds (it arrived with the initial `release` commit on 2026-11-18,
    // ten days before iter_4), and a direct probe on this device returns
    // GetWorkspaceSize rc=0 / SplitWithSize rc=0 / sync rc=0. The crash never reproduced here,
    // so the claim was never evidence for anything in this repository.
    //
    // One launch instead of three matters because each of those slices measured only 3.02 us
    // for a 768x1152 copy, which is launch-bound rather than copy-bound: the data movement is
    // the same either way, so all this can save is the two extra launch/prologue sequences.
    let qkv_shape = Shape::new(vec![seq_len, total_cols]);
    // APXINF_QKV_SPLIT=slice restores the three-launch path; anything else uses the single
    // launch. An error is propagated rather than retried: a failed split may have already
    // written part of the outputs, so running the slices afterwards would copy over them.
    let split_once = std::env::var("APXINF_QKV_SPLIT").map(|v| v != "slice").unwrap_or(true);
    if split_once {
        super::super::aclnn_split_with_size(
            qkv_ptr,
            &qkv_shape,
            &[q_out_ptr, k_out_ptr, v_out_ptr],
            &[q_cols as i64, kv_cols as i64, kv_cols as i64],
            dtype,
            stream,
        )?;
    } else {
        super::super::aclnn_slice_2d(qkv_ptr, &qkv_shape, q_out_ptr, seq_len, q_cols, 0, dtype, stream)?;
        super::super::aclnn_slice_2d(qkv_ptr, &qkv_shape, k_out_ptr, seq_len, kv_cols, q_cols as i64, dtype, stream)?;
        super::super::aclnn_slice_2d(qkv_ptr, &qkv_shape, v_out_ptr, seq_len, kv_cols, (q_cols + kv_cols) as i64, dtype, stream)?;
    }

    // Add bias if present (for SplitQkvBias semantic). Works in place on each
    // output segment — when q/k/v are QKV views, this adds into the QKV buffer.
    if let Some(bias) = args.bias {
        let bias_ptr = device_ptr(bias)?;
        add_inplace_2d(ctx, q_out_ptr, bias_ptr, seq_len, q_cols, dtype)?;
        add_inplace_2d(ctx, k_out_ptr, bias_ptr + q_cols * elem_size, seq_len, kv_cols, dtype)?;
        add_inplace_2d(ctx, v_out_ptr, bias_ptr + (q_cols + kv_cols) * elem_size, seq_len, kv_cols, dtype)?;
    }

    // Apply RoPE to Q and K (SplitQkvRope).
    //
    // Default path: a single fused `aclnnApplyRotaryPosEmb` (TND layout=4)
    // rotates Q and K in one kernel.  Set APXINF_ROPE_OP=split
    // to fall back to the two-call path.
    //
    // NOTE (root cause of the earlier "apply != RPE" observation): the cos/sin
    // tables MUST be full head_dim [S,1,D] with the half frequencies repeated.
    // A half-length [S,1,D/2] table makes ApplyRotaryPosEmb run in partial-rope
    // mode (rotates only the first D/2 columns, tail pass-through) -> wrong
    // values. Our cached tables are full-D (cat(freqs, freqs)), so the apply
    // path is bitwise-safe.
    if args.semantic == RopeSemantic::SplitQkvRope {
        // cos/sin are cached on device — warmup pass computes + H2D,
        // capture pass reuses cached device pointers (no H2D during RI capture).
        let (cos_ptr, sin_ptr) = get_or_compute_cos_sin(
            ctx, seq_len, head_dim, args.theta, args.position_offset, q_heads,
        )?;

        let cos_shape = Shape::new(vec![seq_len, 1, head_dim]);
        let sin_shape = Shape::new(vec![seq_len, 1, head_dim]);
        let q_shape = Shape::new(vec![seq_len, q_heads, head_dim]);
        let k_shape = Shape::new(vec![seq_len, kv_heads, head_dim]);
        let use_apply =
            matches!(std::env::var("APXINF_ROPE_OP").as_deref(), Ok("apply") | Err(_));

        if use_apply {
            // One fused op: query + key rotated in place by a single kernel.
            let acl_q = crate::runtime::acl_tensor::AclTensor::from_device(q_out_ptr, &q_shape, dtype);
            let acl_k = crate::runtime::acl_tensor::AclTensor::from_device(k_out_ptr, &k_shape, dtype);
            let acl_cos = crate::runtime::acl_tensor::AclTensor::from_device(cos_ptr, &cos_shape, dtype);
            let acl_sin = crate::runtime::acl_tensor::AclTensor::from_device(sin_ptr, &sin_shape, dtype);
            crate::runtime::acl_tensor::run_op(
                |ws, exec| unsafe {
                    crate::runtime::ffi::aclnn::aclnnApplyRotaryPosEmbGetWorkspaceSize(
                        acl_q.raw(),
                        acl_k.raw(),
                        acl_cos.raw(),
                        acl_sin.raw(),
                        4, // TND: [T,N,D] q/k + [T,1,D] cos/sin
                        ws,
                        exec,
                    )
                },
                |ws, ws_size, exec, s| unsafe {
                    crate::runtime::ffi::aclnn::aclnnApplyRotaryPosEmb(ws, ws_size, exec, s)
                },
                stream,
                "aclnnApplyRotaryPosEmb(QK)",
            )
            .map_err(|e| Error::Other(format!("rope apply(QK): {e}")))?;
        } else {
            // Legacy two-call path: RPE(Q) then RPE(K), mode=0 (half).
            let acl_q = crate::runtime::acl_tensor::AclTensor::from_device(q_out_ptr, &q_shape, dtype);
            let acl_cos = crate::runtime::acl_tensor::AclTensor::from_device(cos_ptr, &cos_shape, dtype);
            let acl_sin = crate::runtime::acl_tensor::AclTensor::from_device(sin_ptr, &sin_shape, dtype);
            crate::runtime::acl_tensor::run_op(
                |ws, exec| unsafe {
                    crate::runtime::ffi::aclnn::aclnnRotaryPositionEmbeddingGetWorkspaceSize(
                        acl_q.raw(),
                        acl_cos.raw(),
                        acl_sin.raw(),
                        0,
                        acl_q.raw(),
                        ws,
                        exec,
                    )
                },
                |ws, ws_size, exec, s| unsafe {
                    crate::runtime::ffi::aclnn::aclnnRotaryPositionEmbedding(ws, ws_size, exec, s)
                },
                stream,
                "aclnnRotaryPositionEmbedding(Q)",
            )
            .map_err(|e| Error::Other(format!("rope Q: {e}")))?;

            // RoPE(K) is in-place on k_out: when k is a QKV-view, k_out IS the
            // QKV K segment; when k is a cache, the slice above already filled it.
            let acl_k = crate::runtime::acl_tensor::AclTensor::from_device(k_out_ptr, &k_shape, dtype);
            crate::runtime::acl_tensor::run_op(
                |ws, exec| unsafe {
                    crate::runtime::ffi::aclnn::aclnnRotaryPositionEmbeddingGetWorkspaceSize(
                        acl_k.raw(),
                        acl_cos.raw(),
                        acl_sin.raw(),
                        0,
                        acl_k.raw(),
                        ws,
                        exec,
                    )
                },
                |ws, ws_size, exec, s| unsafe {
                    crate::runtime::ffi::aclnn::aclnnRotaryPositionEmbedding(ws, ws_size, exec, s)
                },
                stream,
                "aclnnRotaryPositionEmbedding(K)",
            )
            .map_err(|e| Error::Other(format!("rope K: {e}")))?;
        }
    }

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

/// Element-wise add: dst[seq_len, cols] += bias[1, cols] (broadcast).
/// Uses aclnnInplaceAdd with broadcasting — ONE op instead of the previous
/// Expand-tile + InplaceAdd pair (skill MEM: avoid materialized broadcast).
/// Same per-element BF16 add, so bitwise output is unchanged (verify-gated).
fn add_inplace_2d(
    ctx: &AscendNewContext,
    dst: usize,
    bias: usize,
    seq_len: usize,
    cols: usize,
    dtype: DType,
) -> Result<()> {
    let out_shape = Shape::new(vec![seq_len, cols]);
    let bias_shape = Shape::new(vec![1, cols]);
    super::super::aclnn_inplace_add(dst, bias, &out_shape, &bias_shape, dtype, ctx.raw_stream())
        .map_err(|e| Error::Other(format!("rope add_inplace_2d broadcast: {e}")))
}
