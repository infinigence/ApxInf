use apxinf_core::{DType, Result, Tensor};

use super::contracts::{alignment_of, invalid, tensor_storage, Normalized};
use super::launch;
use crate::ffi::abi::rope as abi;
use crate::{CudaContext};

/// Packed QKV split, RoPE on Q/K, and head-major K/V cache append.
pub struct SplitQkvRopeAppendArgs<'a> {
    pub qkv: &'a Tensor,
    pub q: &'a mut Tensor,
    pub key_cache: &'a mut Tensor,
    pub value_cache: &'a mut Tensor,
    pub q_heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub max_seq_len: usize,
    pub theta: f32,
    pub position_offset: usize,
    pub cache_offset: usize,
}

pub(crate) fn normalize(ctx: &CudaContext, args: SplitQkvRopeAppendArgs<'_>) -> Result<Normalized> {
    let dims = args.qkv.shape().dims();
    if dims.len() != 2 {
        return Err(invalid("head-major cache RoPE qkv must be rank 2"));
    }
    let (tokens, fused_width) = (dims[0], dims[1]);
    if tokens == 0 {
        return Err(invalid("head-major cache RoPE qkv must be non-empty"));
    }
    if args.head_dim == 0 || args.head_dim > 2048 || args.head_dim % 2 != 0 {
        return Err(invalid("head-major cache RoPE head_dim invalid"));
    }
    if args.q_heads == 0 || args.kv_heads == 0 || args.q_heads % args.kv_heads != 0 {
        return Err(invalid("head-major cache RoPE head count invalid"));
    }
    let q_width = args
        .q_heads
        .checked_mul(args.head_dim)
        .ok_or_else(|| invalid("head-major cache RoPE Q width overflow"))?;
    let kv_width = args
        .kv_heads
        .checked_mul(args.head_dim)
        .ok_or_else(|| invalid("head-major cache RoPE KV width overflow"))?;
    let expected_fused = kv_width
        .checked_mul(2)
        .and_then(|kv| q_width.checked_add(kv))
        .ok_or_else(|| invalid("head-major cache RoPE fused width overflow"))?;
    if fused_width != expected_fused {
        return Err(invalid("head-major cache RoPE qkv width mismatch"));
    }
    if !(args.theta.is_finite() && args.theta > 0.0) {
        return Err(invalid("head-major cache RoPE theta invalid"));
    }
    if args.cache_offset + tokens > args.max_seq_len {
        return Err(invalid("head-major cache RoPE append would overflow cache"));
    }
    let cache_shape = args.key_cache.shape().dims();
    if cache_shape.len() != 4
        || cache_shape[0] != 1
        || cache_shape[1] != args.kv_heads
        || cache_shape[2] != args.max_seq_len
        || cache_shape[3] != args.head_dim
        || args.value_cache.shape().dims() != cache_shape
        || args.q.shape().dims() != [tokens, args.q_heads, args.head_dim]
    {
        return Err(invalid("head-major cache RoPE tensor shape mismatch"));
    }
    let dtype = DType::BF16;
    if args.qkv.dtype() != dtype {
        return Err(invalid("head-major cache RoPE requires BF16 qkv"));
    }

    let mut storage = Vec::new();
    let qkv_elements = tokens
        .checked_mul(fused_width)
        .ok_or_else(|| invalid("head-major cache RoPE size overflow"))?;
    let qkv_buffer = tensor_storage(ctx, args.qkv, dtype, qkv_elements)?;
    let qkv = qkv_buffer.ptr() as *const std::ffi::c_void;
    let qkv_alignment = alignment_of(qkv_buffer.ptr() as usize);
    storage.push(qkv_buffer);

    let q_elements = tokens
        .checked_mul(q_width)
        .ok_or_else(|| invalid("head-major cache RoPE Q size overflow"))?;
    let q_buffer = tensor_storage(ctx, args.q, dtype, q_elements)?;
    let q = q_buffer.ptr() as *mut std::ffi::c_void;
    let q_alignment = alignment_of(q_buffer.ptr() as usize);
    storage.push(q_buffer);

    let cache_elements = args
        .kv_heads
        .checked_mul(args.max_seq_len)
        .and_then(|n| n.checked_mul(args.head_dim))
        .ok_or_else(|| invalid("head-major cache RoPE cache size overflow"))?;
    let k_buffer = tensor_storage(ctx, args.key_cache, dtype, cache_elements)?;
    let k = k_buffer.ptr() as *mut std::ffi::c_void;
    let kv_alignment = alignment_of(k_buffer.ptr() as usize);
    storage.push(k_buffer);

    let v_buffer = tensor_storage(ctx, args.value_cache, dtype, cache_elements)?;
    let v = v_buffer.ptr() as *mut std::ffi::c_void;
    storage.push(v_buffer);

    let tokens_abi = i64::try_from(tokens).map_err(|_| invalid("token count out of range"))?;
    let max_seq_abi = i64::try_from(args.max_seq_len)
        .map_err(|_| invalid("max_seq_len out of range"))?;

    let spec = abi::Spec {
        version: abi::SPEC_VERSION,
        semantic: abi::SEMANTIC_SPLIT_QKV_ROPE_HEAD_MAJOR_CACHE,
        dtype: 2,
        has_bias: 0,
        layout: abi::LAYOUT_PACKED_QKV,
        cache_write: abi::CACHE_WRITE_HEAD_MAJOR,
        rotation_source: abi::ROTATION_POSITION_OFFSET,
        rotary_convention: abi::CONVENTION_HALF_SPLIT,
        q_heads: args.q_heads as u32,
        kv_heads: args.kv_heads as u32,
        head_dim: args.head_dim as u32,
        rotary_dim: 0,
        section_t: 0,
        section_h: 0,
        section_w: 0,
        qkv_alignment,
        bias_alignment: 256,
        q_alignment,
        kv_alignment,
        rotation_alignment: 256,
        tokens: tokens_abi,
        cache_capacity: max_seq_abi,
    };

    let bindings = abi::Bindings {
        qkv,
        bias: std::ptr::null(),
        q,
        k,
        v,
        key_input: std::ptr::null(),
        value_input: std::ptr::null(),
        position: std::ptr::null(),
        rotation_table: std::ptr::null(),
        stream: ctx.stream().handle(),
        theta: args.theta,
        position_offset: i32::try_from(args.position_offset)
            .map_err(|_| invalid("position offset out of range"))?,
        kv_output_offset: i32::try_from(args.cache_offset)
            .map_err(|_| invalid("cache offset out of range"))?,
    };

    Ok(Normalized {
        spec,
        bindings,
        storage,
    })
}

/// Split packed QKV, apply RoPE, and append K/V into head-major caches.
pub fn split_qkv_rope_append(ctx: &CudaContext, args: SplitQkvRopeAppendArgs<'_>) -> Result<()> {
    launch::execute(ctx, normalize(ctx, args)?)
}