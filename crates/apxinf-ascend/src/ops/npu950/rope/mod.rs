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
#[allow(unused_imports)]
use std::ffi::c_void;

use apxinf_core::{DType, Device, Error, Result, Shape, Storage, Tensor};

use crate::runtime::execution::context::AscendNewContext;

// ── Args structs ──────────────────────────────────────────────────────

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RopeSemantic {
    /// Grouped-query split with rotary embedding on Q and K.
    SplitQkvRope,
    /// Vision MHA split with optional bias, no rotation.
    SplitQkvBias,
    /// Split into K/V only, with rotary embedding on K (the action expert's
    /// shared-score path reads Q from the gate projection instead).
    SplitKvRope,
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
    cos_f32_ptr: usize,
    sin_f32_ptr: usize,
    // Keep device buffers alive
    _cos_buf: crate::runtime::execution::buffer::AscendBuffer,
    _sin_buf: crate::runtime::execution::buffer::AscendBuffer,
    _cos_f32_buf: crate::runtime::execution::buffer::AscendBuffer,
    _sin_f32_buf: crate::runtime::execution::buffer::AscendBuffer,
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

    // Pre-widened FP32 copies of the exact BF16-rounded tables, for the
    // fused LM QKV+RoPE epilogue (bf16 -> f32 is an exact high-word expansion).
    let cos_f32: Vec<f32> = cos_bf16
        .iter()
        .map(|&b| f32::from_bits((b as u32) << 16))
        .collect();
    let sin_f32: Vec<f32> = sin_bf16
        .iter()
        .map(|&b| f32::from_bits((b as u32) << 16))
        .collect();
    let cos_f32_bytes: &[u8] = bytemuck::cast_slice(&cos_f32);
    let sin_f32_bytes: &[u8] = bytemuck::cast_slice(&sin_f32);
    let cos_f32_buf =
        crate::runtime::execution::buffer::AscendBuffer::alloc_zeros(cos_f32_bytes.len(), ctx.device_id())?;
    let sin_f32_buf =
        crate::runtime::execution::buffer::AscendBuffer::alloc_zeros(sin_f32_bytes.len(), ctx.device_id())?;
    cos_f32_buf.copy_host_bytes_blocking(cos_f32_bytes)?;
    sin_f32_buf.copy_host_bytes_blocking(sin_f32_bytes)?;
    let cos_f32_ptr = cos_f32_buf.raw_ptr();
    let sin_f32_ptr = sin_f32_buf.raw_ptr();

    // Cache the device buffers
    COS_SIN_CACHE.with(|c| {
        c.borrow_mut().insert(key, CosSinEntry {
            cos_ptr,
            sin_ptr,
            cos_f32_ptr,
            sin_f32_ptr,
            _cos_buf: cos_buf,
            _sin_buf: sin_buf,
            _cos_f32_buf: cos_f32_buf,
            _sin_f32_buf: sin_f32_buf,
        });
    });

    Ok((cos_ptr, sin_ptr))
}

fn get_or_compute_cos_sin_f32(
    ctx: &AscendNewContext,
    seq_len: usize,
    head_dim: usize,
    theta: f32,
    position_offset: usize,
    n_heads: usize,
) -> Result<(usize, usize)> {
    let _ = get_or_compute_cos_sin(ctx, seq_len, head_dim, theta, position_offset, n_heads)?;
    let key = (seq_len, head_dim, theta.to_bits(), position_offset, n_heads);
    COS_SIN_CACHE.with(|c| {
        let map = c.borrow();
        let entry = map.get(&key).unwrap();
        Ok((entry.cos_f32_ptr, entry.sin_f32_ptr))
    })
}

/// Fused LM QKV projection + split + RoPE for the fixed 951-row prefix shape.
/// Returns Ok(false) when the shapes do not match so the caller keeps the
/// generic GEMM + split/rope chain.
#[cfg(feature = "950-bf16")]
pub fn try_lm_qkv_rope(
    ctx: &AscendNewContext,
    input: &Tensor,
    weight: &Tensor,
    bias: Option<&Tensor>,
    q: &Tensor,
    key_cache: &Tensor,
    value_cache: &Tensor,
    q_heads: usize,
    kv_heads: usize,
    head_dim: usize,
    theta: f32,
    position_offset: usize,
) -> Result<bool> {
    let a = input.shape().dims();
    let b = weight.shape().dims();
    if !cfg!(any(feature = "950-bf16", feature = "950-fp8", feature = "950-mxfp4"))
        || bias.is_some()
        || q_heads != 8
        || kv_heads != 1
        || head_dim != 256
        || position_offset != 0
        || a != [951, 2048]
        || b != [2048, 2560]
        || q.shape().dims() != [951, 8, 256]
        || input.dtype() != DType::BF16
        || weight.dtype() != DType::BF16
        || q.dtype() != DType::BF16
        || key_cache.dtype() != DType::BF16
        || value_cache.dtype() != DType::BF16
        || key_cache.numel() < 951 * 256
        || value_cache.numel() < 951 * 256
        || input.device() != Device::Npu(ctx.device_id())
        || weight.device() != Device::Npu(ctx.device_id())
        || q.device() != Device::Npu(ctx.device_id())
        || key_cache.device() != Device::Npu(ctx.device_id())
        || value_cache.device() != Device::Npu(ctx.device_id())
    {
        return Ok(false);
    }
    let (cos, sin) = get_or_compute_cos_sin_f32(ctx, 951, 256, theta, position_offset, q_heads)?;
    // Pack the immutable QKV weight once into the zN layout the MIX kernel reads.
    let packed = super::gemm::nz_bf16_weight(ctx, weight, super::gemm::WeightVersion::new(1))?;
    super::fusions::enqueue_lm_qkv_rope(
        ctx, input, &packed, cos, sin, q, key_cache, value_cache,
    )?;
    Ok(true)
}

/// Fused action QKV projection + bias + split + RoPE into the persistent KV
/// cache for the fixed 50-row expert shape. Returns Ok(false) when the shapes
/// do not match so the caller keeps the generic GEMM + split/rope chain.
#[allow(clippy::too_many_arguments)]
#[cfg(feature = "950-bf16")]
pub fn try_action_qkv_rope(
    ctx: &AscendNewContext,
    input: &Tensor,
    weight: &Tensor,
    bias: &Tensor,
    q: &Tensor,
    key_cache: &Tensor,
    value_cache: &Tensor,
    q_heads: usize,
    kv_heads: usize,
    head_dim: usize,
    theta: f32,
    position_offset: usize,
    kv_cache_offset: usize,
) -> Result<bool> {
    let a = input.shape().dims();
    let b = weight.shape().dims();
    if !cfg!(any(feature = "950-bf16", feature = "950-fp8", feature = "950-mxfp4"))
        || q_heads != 8
        || kv_heads != 1
        || head_dim != 256
        || a != [50, 1024]
        || b != [1024, 2560]
        || q.shape().dims() != [50, 8, 256]
        || bias.shape().dims() != [2560]
        || input.dtype() != DType::BF16
        || weight.dtype() != DType::BF16
        || bias.dtype() != DType::BF16
        || q.dtype() != DType::BF16
        || key_cache.dtype() != DType::BF16
        || value_cache.dtype() != DType::BF16
        || key_cache.shape().dims().len() != 2
        || value_cache.shape().dims().len() != 2
        || key_cache.shape().dims()[1] != 256
        || value_cache.shape().dims()[1] != 256
        || key_cache.shape().dims()[0] < kv_cache_offset + 50
        || value_cache.shape().dims()[0] < kv_cache_offset + 50
        || input.device() != Device::Npu(ctx.device_id())
        || weight.device() != Device::Npu(ctx.device_id())
        || bias.device() != Device::Npu(ctx.device_id())
        || q.device() != Device::Npu(ctx.device_id())
        || key_cache.device() != Device::Npu(ctx.device_id())
        || value_cache.device() != Device::Npu(ctx.device_id())
    {
        return Ok(false);
    }
    let (cos, sin) = get_or_compute_cos_sin_f32(ctx, 50, 256, theta, position_offset, q_heads)?;
    let kv_offset_bytes = kv_cache_offset * 256 * DType::BF16.size_in_bytes();
    let key_ptr = device_ptr(key_cache)? + kv_offset_bytes;
    let value_ptr = device_ptr(value_cache)? + kv_offset_bytes;
    // Pack the immutable QKV weight once into the zN layout the MIX kernel reads.
    let packed = super::gemm::nz_bf16_weight(ctx, weight, super::gemm::WeightVersion::new(1))?;
    super::fusions::enqueue_action_qkv_rope(
        ctx, input, &packed, bias, cos, sin, q, key_ptr, value_ptr,
    )?;
    Ok(true)
}

/// Fused deferred post-MLP gated residual + RMS norm into the action QKV
/// projection + bias + split + RoPE launch. Returns Ok(false) when any shape
/// or dtype is outside the fixed action-expert contract.
#[allow(clippy::too_many_arguments)]
#[cfg(feature = "950-bf16")]
pub fn try_action_norm_qkv_rope(
    ctx: &AscendNewContext,
    x: &Tensor,
    residual: &Tensor,
    gate: &Tensor,
    norm_weight: &Tensor,
    hidden: &Tensor,
    normalized: &Tensor,
    weight: &Tensor,
    bias: &Tensor,
    eps: f32,
    q: &Tensor,
    key_cache: &Tensor,
    value_cache: &Tensor,
    q_heads: usize,
    kv_heads: usize,
    head_dim: usize,
    theta: f32,
    position_offset: usize,
    kv_cache_offset: usize,
) -> Result<bool> {
    let a = x.shape().dims();
    let b = weight.shape().dims();
    if !cfg!(any(feature = "950-bf16", feature = "950-fp8", feature = "950-mxfp4"))
        || q_heads != 8
        || kv_heads != 1
        || head_dim != 256
        || a != [50, 1024]
        || b != [1024, 2560]
        || residual.shape().dims() != [50, 1024]
        || hidden.shape().dims() != [50, 1024]
        || normalized.shape().dims() != [50, 1024]
        || gate.shape().numel() != 1024
        || norm_weight.shape().numel() != 1024
        || q.shape().dims() != [50, 8, 256]
        || bias.shape().dims() != [2560]
        || x.dtype() != DType::BF16
        || residual.dtype() != DType::BF16
        || gate.dtype() != DType::BF16
        || norm_weight.dtype() != DType::BF16
        || hidden.dtype() != DType::BF16
        || normalized.dtype() != DType::BF16
        || weight.dtype() != DType::BF16
        || bias.dtype() != DType::BF16
        || q.dtype() != DType::BF16
        || key_cache.dtype() != DType::BF16
        || value_cache.dtype() != DType::BF16
        || key_cache.shape().dims().len() != 2
        || value_cache.shape().dims().len() != 2
        || key_cache.shape().dims()[1] != 256
        || value_cache.shape().dims()[1] != 256
        || key_cache.shape().dims()[0] < kv_cache_offset + 50
        || value_cache.shape().dims()[0] < kv_cache_offset + 50
        || !eps.is_finite()
        || eps <= 0.0
        || x.device() != Device::Npu(ctx.device_id())
        || weight.device() != Device::Npu(ctx.device_id())
        || bias.device() != Device::Npu(ctx.device_id())
        || q.device() != Device::Npu(ctx.device_id())
        || key_cache.device() != Device::Npu(ctx.device_id())
        || value_cache.device() != Device::Npu(ctx.device_id())
    {
        return Ok(false);
    }
    let (cos, sin) = get_or_compute_cos_sin_f32(ctx, 50, 256, theta, position_offset, q_heads)?;
    let kv_offset_bytes = kv_cache_offset * 256 * DType::BF16.size_in_bytes();
    let key_ptr = device_ptr(key_cache)? + kv_offset_bytes;
    let value_ptr = device_ptr(value_cache)? + kv_offset_bytes;
    let packed = super::gemm::nz_bf16_weight(ctx, weight, super::gemm::WeightVersion::new(1))?;
    super::fusions::enqueue_action_norm_qkv_rope(
        ctx, normalized, &packed, bias, cos, sin, q, key_ptr, value_ptr,
        x, residual, gate, norm_weight, hidden, eps,
    )?;
    Ok(true)
}

/// Fused pre-attention RMS norm into the action QKV projection + bias + split
/// + RoPE launch for the fixed layer-0 shape. Returns Ok(false) when any shape
/// or dtype is outside the fixed action-expert contract.
#[allow(clippy::too_many_arguments)]
#[cfg(feature = "950-bf16")]
pub fn try_action_norm_only_qkv_rope(
    ctx: &AscendNewContext,
    input: &Tensor,
    norm_weight: &Tensor,
    normalized: &Tensor,
    weight: &Tensor,
    bias: &Tensor,
    eps: f32,
    q: &Tensor,
    key_cache: &Tensor,
    value_cache: &Tensor,
    q_heads: usize,
    kv_heads: usize,
    head_dim: usize,
    theta: f32,
    position_offset: usize,
    kv_cache_offset: usize,
) -> Result<bool> {
    let a = input.shape().dims();
    let b = weight.shape().dims();
    if !cfg!(any(feature = "950-bf16", feature = "950-fp8", feature = "950-mxfp4"))
        || q_heads != 8
        || kv_heads != 1
        || head_dim != 256
        || a != [50, 1024]
        || b != [1024, 2560]
        || normalized.shape().dims() != [50, 1024]
        || norm_weight.shape().numel() != 1024
        || q.shape().dims() != [50, 8, 256]
        || bias.shape().dims() != [2560]
        || input.dtype() != DType::BF16
        || norm_weight.dtype() != DType::BF16
        || normalized.dtype() != DType::BF16
        || weight.dtype() != DType::BF16
        || bias.dtype() != DType::BF16
        || q.dtype() != DType::BF16
        || key_cache.dtype() != DType::BF16
        || value_cache.dtype() != DType::BF16
        || key_cache.shape().dims().len() != 2
        || value_cache.shape().dims().len() != 2
        || key_cache.shape().dims()[1] != 256
        || value_cache.shape().dims()[1] != 256
        || key_cache.shape().dims()[0] < kv_cache_offset + 50
        || value_cache.shape().dims()[0] < kv_cache_offset + 50
        || !eps.is_finite()
        || eps <= 0.0
        || input.device() != Device::Npu(ctx.device_id())
        || norm_weight.device() != Device::Npu(ctx.device_id())
        || normalized.device() != Device::Npu(ctx.device_id())
        || weight.device() != Device::Npu(ctx.device_id())
        || bias.device() != Device::Npu(ctx.device_id())
        || q.device() != Device::Npu(ctx.device_id())
        || key_cache.device() != Device::Npu(ctx.device_id())
        || value_cache.device() != Device::Npu(ctx.device_id())
    {
        return Ok(false);
    }
    let (cos, sin) = get_or_compute_cos_sin_f32(ctx, 50, 256, theta, position_offset, q_heads)?;
    let kv_offset_bytes = kv_cache_offset * 256 * DType::BF16.size_in_bytes();
    let key_ptr = device_ptr(key_cache)? + kv_offset_bytes;
    let value_ptr = device_ptr(value_cache)? + kv_offset_bytes;
    let packed = super::gemm::nz_bf16_weight(ctx, weight, super::gemm::WeightVersion::new(1))?;
    super::fusions::enqueue_action_norm_only_qkv_rope(
        ctx, normalized, &packed, bias, cos, sin, q, key_ptr, value_ptr,
        input, norm_weight, eps,
    )?;
    Ok(true)
}

// ── Implementation ────────────────────────────────────────────────────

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

    #[cfg(any(feature = "950-bf16", feature = "950-fp8", feature = "950-mxfp4"))]
    if args.semantic == RopeSemantic::SplitQkvRope && args.bias.is_none()
        && super::fusions::experiment_flag("l_rope_v2")
        && super::fusions::supports_rope_v2(ctx, &args)
    {
        let (cos,sin) = get_or_compute_cos_sin(ctx, seq_len, head_dim, args.theta, args.position_offset, q_heads)?;
        super::fusions::enqueue_rope_v2(ctx, &args, cos, sin)?;
        return Ok(());
    }
    // CatLASS SplitQkv+RoPE for the multi-row language prefix: one AIC/AIV
    // kernel does the QKV split, the RoPE rotation and the KV-cache scatter.
    // Gated on `rows > 64` because the fused kernel targets the prefill shape;
    // the single-row decode step keeps the vector `enqueue_rope` below.
    #[cfg(all(apxinf_catlass_gemm, feature = "950-mxfp4"))]
    if args.semantic == RopeSemantic::SplitQkvRope
        && args.bias.is_none()
        && args.qkv.shape().dims().first().copied().unwrap_or(0) > 64
        && super::fusions::supports_rope(ctx, &args)
    {
        let (cos, sin) = get_or_compute_cos_sin(
            ctx, seq_len, head_dim, args.theta, args.position_offset, q_heads,
        )?;
        if super::fusions::try_language_qkv_rope(ctx, &args, cos, sin)? {
            return Ok(());
        }
    }
    // `SplitKvRope` is the last-language-layer KV-only variant of the same
    // fused split+rotate kernel, so it shares this branch. Testing only for
    // `SplitQkvRope` here silently pushes that one layer onto the
    // SplitWithSize + per-half RoPE fallback.
    let fused_split = matches!(
        args.semantic,
        RopeSemantic::SplitQkvRope | RopeSemantic::SplitKvRope
    );
    #[cfg(any(feature = "950-bf16", feature = "950-fp8", feature = "950-mxfp4"))]
    if fused_split && args.bias.is_none()
        && super::fusions::supports_rope(ctx, &args)
    {
        let (cos,sin) = get_or_compute_cos_sin(ctx, seq_len, head_dim, args.theta, args.position_offset, q_heads)?;
        super::fusions::enqueue_rope(ctx, &args, cos, sin)?;
        return Ok(());
    }
    // Vision split+bias: one vector pass replaces SplitWithSize + 3 bias Adds.
    #[cfg(any(feature = "950-bf16", feature = "950-fp8", feature = "950-mxfp4"))]
    if args.semantic == RopeSemantic::SplitQkvBias
        && super::fusions::experiment_flag("v_qkv_bias")
        && super::fusions::experiment_flag("v_qkv_bias_v2")
        && super::fusions::supports_qkv_bias_v2(ctx, &args)
    {
        super::fusions::enqueue_qkv_bias_v2(ctx, &args)?;
        return Ok(());
    }
    #[cfg(any(feature = "950-bf16", feature = "950-fp8", feature = "950-mxfp4"))]
    if args.semantic == RopeSemantic::SplitQkvBias
        && super::fusions::experiment_flag("v_qkv_bias")
        && super::fusions::supports_qkv_bias(ctx, &args)
    {
        super::fusions::enqueue_qkv_bias(ctx, &args)?;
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
        super::aclnn_split_with_size(
            qkv_ptr,
            &qkv_shape,
            &[q_out_ptr, k_out_ptr, v_out_ptr],
            &[q_cols as i64, kv_cols as i64, kv_cols as i64],
            dtype,
            stream,
        )?;
    } else {
        super::aclnn_slice_2d(qkv_ptr, &qkv_shape, q_out_ptr, seq_len, q_cols, 0, dtype, stream)?;
        super::aclnn_slice_2d(qkv_ptr, &qkv_shape, k_out_ptr, seq_len, kv_cols, q_cols as i64, dtype, stream)?;
        super::aclnn_slice_2d(qkv_ptr, &qkv_shape, v_out_ptr, seq_len, kv_cols, (q_cols + kv_cols) as i64, dtype, stream)?;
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
    super::aclnn_inplace_add(dst, bias, &out_shape, &bias_shape, dtype, ctx.raw_stream())
        .map_err(|e| Error::Other(format!("rope add_inplace_2d broadcast: {e}")))
}

#[cfg(any(feature = "950-bf16", feature = "950-fp8", feature = "950-mxfp4"))]
pub(super) mod native;

// Kept from the FP8 entry points: the pointwise prologue reads the shared
// cos/sin tables through this helper.
pub(crate) fn cos_sin_pointers(
    ctx: &AscendNewContext,
    seq_len: usize,
    head_dim: usize,
    theta: f32,
    position_offset: usize,
    n_heads: usize,
) -> Result<(usize, usize)> {
    get_or_compute_cos_sin(ctx, seq_len, head_dim, theta, position_offset, n_heads)
}

// ── MXFP4 (950-mxfp4 build) ───────────────────────────────────────────────
// Gated by `950-mxfp4`: the BF16 and FP8 builds compile none of it.


/// Fused action QKV MXFP4 GEMM + bias + split + RoPE + Q pre-scale.
/// Returns `Ok(None)` when the geometry/backend cannot use the fused kernel
/// so the caller keeps the existing plain-GEMM + split/rope path.
#[cfg(all(feature = "950-mxfp4", apxinf_catlass_gemm))]
#[allow(clippy::too_many_arguments)]
pub fn action_qkv_mx_split_rope(
    ctx: &AscendNewContext,
    a_codes: &Tensor,
    a_scales: &Tensor,
    b_codes: &Tensor,
    b_scales: &Tensor,
    bias: &Tensor,
    q_heads: usize,
    kv_heads: usize,
    head_dim: usize,
    theta: f32,
    position_offset: usize,
    key_cache: &Tensor,
    value_cache: &Tensor,
    cache_offset: usize,
    rows: usize,
    k: usize,
    n: usize,
) -> Result<Option<Tensor>> {
    if rows != 50
        || q_heads != 8
        || kv_heads != 1
        || head_dim != 256
        || k != 1024
        || n != 2560
    {
        return Ok(None);
    }
    let Some(kv_rows) = cache_offset.checked_add(rows) else {
        return Ok(None);
    };
    let kv_elems = kv_rows
        .checked_mul(kv_heads)
        .and_then(|v| v.checked_mul(head_dim))
        .unwrap_or(usize::MAX);
    if key_cache.numel() < kv_elems || value_cache.numel() < kv_elems {
        return Ok(None);
    }
    let (cos, sin, _offsets) = get_or_compute_cos_sin_heads(
        ctx,
        rows,
        head_dim,
        theta,
        position_offset,
        1,
    )?;
    let mut q = ctx.allocate_output(
        Shape::new(vec![rows, q_heads, head_dim]),
        DType::BF16,
    )?;
    let kv_offset_bytes = cache_offset * kv_heads * head_dim * 2;
    let k_ptr = device_ptr(key_cache)? + kv_offset_bytes;
    let v_ptr = device_ptr(value_cache)? + kv_offset_bytes;
    if super::fusions::action_qkv_mx_split_rope(
        ctx,
        a_codes,
        a_scales,
        b_codes,
        b_scales,
        bias,
        cos,
        sin,
        &q,
        k_ptr,
        v_ptr,
        rows,
        k,
        n,
    )? {
        return Ok(Some(q));
    }
    Ok(None)
}


/// Fused language-prefix MXFP4 QKV GEMM + split + RoPE. Returns `Ok(None)`
/// when the shape/kernel is unavailable so the caller keeps the split path.
#[cfg(all(feature = "950-mxfp4", apxinf_catlass_gemm))]
#[allow(clippy::too_many_arguments)]
pub fn language_qkv_split_rope_mx(
    ctx: &AscendNewContext,
    a_codes: &Tensor,
    a_scales: &Tensor,
    w_codes: &Tensor,
    w_scales: &Tensor,
    q_heads: usize,
    kv_heads: usize,
    head_dim: usize,
    theta: f32,
    position_offset: usize,
    key_cache: &Tensor,
    value_cache: &Tensor,
    cache_offset: usize,
    rows: usize,
    k: usize,
    n: usize,
) -> Result<Option<Tensor>> {
    if rows < 128
        || q_heads != 8
        || kv_heads != 1
        || head_dim != 256
        || k != 2048
        || n != 2560
    {
        return Ok(None);
    }
    let Some(kv_rows) = cache_offset.checked_add(rows) else {
        return Ok(None);
    };
    let kv_elems = kv_rows
        .checked_mul(kv_heads)
        .and_then(|v| v.checked_mul(head_dim))
        .unwrap_or(usize::MAX);
    if key_cache.numel() < kv_elems || value_cache.numel() < kv_elems {
        return Ok(None);
    }
    let (cos, sin) = get_or_compute_cos_sin(
        ctx, rows, head_dim, theta, position_offset, q_heads,
    )?;
    let mut q = ctx.allocate_output(Shape::new(vec![rows, q_heads, head_dim]), DType::BF16)?;
    let kv_offset_bytes = cache_offset * kv_heads * head_dim * 2;
    let k_ptr = device_ptr(key_cache)? + kv_offset_bytes;
    let v_ptr = device_ptr(value_cache)? + kv_offset_bytes;
    if super::fusions::try_language_qkv_mx_split_rope(
        ctx, a_codes, a_scales, w_codes, w_scales, cos, sin,
        &q, k_ptr, v_ptr, rows, k, n,
    )? {
        return Ok(Some(q));
    }
    Ok(None)
}

// ── MXFP4 helper (950-mxfp4 build) ──

// ── Head-replicated cos/sin tables for the fused Catlass SplitQkv+RoPE ──

struct CosSinHeadsEntry {
    cos_ptr: usize,
    sin_ptr: usize,
    /// Byte-offset table for the fused SplitQkv+RoPE butterfly gather.
    offset_ptr: usize,
    // Keep device buffers alive
    _cos_buf: crate::runtime::execution::buffer::AscendBuffer,
    _sin_buf: crate::runtime::execution::buffer::AscendBuffer,
    _offset_buf: crate::runtime::execution::buffer::AscendBuffer,
}

thread_local! {
    /// Same tables replicated across `n_heads` for the fused SplitQkv+RoPE
    /// kernel, so RoPE cos/sin multiply is one vector op over all heads.
    static COS_SIN_HEADS_CACHE: RefCell<HashMap<(usize, usize, u32, usize, usize), CosSinHeadsEntry>> =
        RefCell::new(HashMap::new());
}

/// Build BF16 cos/sin tables in HALF layout, replicated `repeat` times per
/// position row. `negate_sin_second_half` flips the sign bit of the second
/// half, matching the fused kernel's butterfly rotation contract.
///
/// Ported unchanged from the model-opt-loop best stack (`a/best` l3/ops/rope.rs).
fn build_cos_sin_bf16(
    seq_len: usize,
    head_dim: usize,
    theta: f32,
    position_offset: usize,
    repeat: usize,
    negate_sin_second_half: bool,
) -> (Vec<u8>, Vec<u8>) {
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

    // Full head_dim row in HALF layout: [c0..c(half-1), c0..c(half-1)].
    let total_elems = seq_len * head_dim * repeat;
    let mut cos_bf16: Vec<u16> = Vec::with_capacity(total_elems);
    let mut sin_bf16: Vec<u16> = Vec::with_capacity(total_elems);
    for s in 0..seq_len {
        for _ in 0..repeat {
            for i in 0..half_dim {
                let c_bits = cos_half[s * half_dim + i].to_bits();
                cos_bf16.push((c_bits >> 16) as u16);
            }
            for i in 0..half_dim {
                let c_bits = cos_half[s * half_dim + i].to_bits();
                cos_bf16.push((c_bits >> 16) as u16);
            }
            for i in 0..half_dim {
                let s_bits = sin_half[s * half_dim + i].to_bits();
                sin_bf16.push((s_bits >> 16) as u16);
            }
            for i in 0..half_dim {
                let s_bits = sin_half[s * half_dim + i].to_bits();
                let mut encoded = (s_bits >> 16) as u16;
                if negate_sin_second_half {
                    encoded ^= 0x8000;
                }
                sin_bf16.push(encoded);
            }
        }
    }
    (
        bytemuck::cast_slice(&cos_bf16).to_vec(),
        bytemuck::cast_slice(&sin_bf16).to_vec(),
    )
}

/// Head-replicated cos/sin tables for the fused Catlass SplitQkv+RoPE
/// kernel. Ported unchanged from the model-opt-loop best stack (`a/best`
/// l3/ops/rope.rs); buffer paths adapted to this crate's runtime module.
pub(crate) fn get_or_compute_cos_sin_heads(
    ctx: &AscendNewContext,
    seq_len: usize,
    head_dim: usize,
    theta: f32,
    position_offset: usize,
    n_heads: usize,
) -> Result<(usize, usize, usize)> {
    let key = (seq_len, head_dim, theta.to_bits(), position_offset, n_heads);
    let cached = COS_SIN_HEADS_CACHE.with(|c| c.borrow().contains_key(&key));
    if cached {
        return COS_SIN_HEADS_CACHE.with(|c| {
            let map = c.borrow();
            let entry = map.get(&key).unwrap();
            Ok((entry.cos_ptr, entry.sin_ptr, entry.offset_ptr))
        });
    }

    let (cos_bytes_vec, sin_bytes_vec) =
        build_cos_sin_bf16(seq_len, head_dim, theta, position_offset, n_heads, true);
    let cos_bytes_len = cos_bytes_vec.len();
    let sin_bytes_len = sin_bytes_vec.len();
    let cos_buf = crate::runtime::execution::buffer::AscendBuffer::alloc_zeros(cos_bytes_len, ctx.device_id())?;
    let sin_buf = crate::runtime::execution::buffer::AscendBuffer::alloc_zeros(sin_bytes_len, ctx.device_id())?;
    cos_buf.copy_host_bytes_blocking(&cos_bytes_vec)?;
    sin_buf.copy_host_bytes_blocking(&sin_bytes_vec)?;
    // Butterfly offsets for the RoPE half rotation: within each head the
    // destination element j reads source element (j + head_dim/2) % dim.
    // The offset table is in BYTES; the source here is fp32.
    let half_dim = head_dim / 2;
    let elem_bytes = std::mem::size_of::<f32>();
    let mut offsets: Vec<u32> = Vec::with_capacity(n_heads * head_dim);
    for h in 0..n_heads {
        for j in 0..head_dim {
            offsets.push(((h * head_dim + (j + half_dim) % head_dim) * elem_bytes) as u32);
        }
    }
    let offsets_bytes = bytemuck::cast_slice(&offsets);
    let offset_buf =
        crate::runtime::execution::buffer::AscendBuffer::alloc_zeros(offsets_bytes.len(), ctx.device_id())?;
    offset_buf.copy_host_bytes_blocking(offsets_bytes)?;
    let cos_ptr = cos_buf.raw_ptr();
    let sin_ptr = sin_buf.raw_ptr();
    let offset_ptr = offset_buf.raw_ptr();
    COS_SIN_HEADS_CACHE.with(|c| {
        c.borrow_mut().insert(key, CosSinHeadsEntry {
            cos_ptr,
            sin_ptr,
            offset_ptr,
            _cos_buf: cos_buf,
            _sin_buf: sin_buf,
            _offset_buf: offset_buf,
        });
    });
    Ok((cos_ptr, sin_ptr, offset_ptr))
}

// ── In-place Q/K RoPE for the MXFP4 action path (950-mxfp4 build) ──

/// Apply RoPE in place to already-split contiguous Q `[S, q_heads, D]` and
/// K `[S, kv_heads, D]` buffers. Used when a fused QKV GEMM has written the
/// three destinations directly (so no SplitV/RoPE pair is needed).
pub fn rope_qk_inplace(
    ctx: &AscendNewContext,
    q: &Tensor,
    k: &Tensor,
    q_heads: usize,
    kv_heads: usize,
    head_dim: usize,
    theta: f32,
    position_offset: usize,
) -> Result<()> {
    let q_dims = q.shape().dims();
    let k_dims = k.shape().dims();
    if q_dims.len() != 3
        || k_dims.len() != 3
        || q_dims[1] != q_heads
        || k_dims[1] != kv_heads
        || q_dims[2] != head_dim
        || k_dims[2] != head_dim
        || q_dims[0] != k_dims[0]
    {
        return Err(Error::Other(
            "PI0.5 BF16 fused RoPE Q/K shape mismatch".into(),
        ));
    }
    let seq_len = q_dims[0];
    let dtype = q.dtype();
    let (cos_ptr, sin_ptr) = get_or_compute_cos_sin(
        ctx, seq_len, head_dim, theta, position_offset, q_heads,
    )?;
    let cos_shape = Shape::new(vec![seq_len, 1, head_dim]);
    let sin_shape = Shape::new(vec![seq_len, 1, head_dim]);
    let q_shape = Shape::new(vec![seq_len, q_heads, head_dim]);
    let k_shape = Shape::new(vec![seq_len, kv_heads, head_dim]);
    let acl_q = crate::runtime::acl_tensor::AclTensor::from_device(device_ptr(q)?, &q_shape, dtype);
    let acl_k = crate::runtime::acl_tensor::AclTensor::from_device(device_ptr(k)?, &k_shape, dtype);
    let acl_cos = crate::runtime::acl_tensor::AclTensor::from_device(cos_ptr, &cos_shape, dtype);
    let acl_sin = crate::runtime::acl_tensor::AclTensor::from_device(sin_ptr, &sin_shape, dtype);
    crate::runtime::acl_tensor::run_op(
        |ws, exec| unsafe {
            crate::runtime::ffi::aclnn::aclnnApplyRotaryPosEmbGetWorkspaceSize(
                acl_q.raw(),
                acl_k.raw(),
                acl_cos.raw(),
                acl_sin.raw(),
                4,
                ws,
                exec,
            )
        },
        |ws, ws_size, exec, s| unsafe {
            crate::runtime::ffi::aclnn::aclnnApplyRotaryPosEmb(ws, ws_size, exec, s)
        },
        ctx.raw_stream(),
        "aclnnApplyRotaryPosEmb(fused QK)",
    )
    .map_err(|e| Error::Other(format!("rope_qk_inplace: {e}")))
}
