//! Runtime-only head-major KV-cache and decode launchers.
//!
//! Formal model operators use `attention`, `kv_cache_attention`, or
//! `segmented_attention`; this module only preserves backend/decode storage
//! contracts that are not L3 model semantics.

use apxinf_core::{DType, Device, Error, KvCache, Result, Shape, Tensor};

use crate::cublas::CublasTranspose;
use crate::{ops, CudaBuffer, CudaContext, CudaKvCache};

fn tensor_slice(
    tensor: &Tensor,
    byte_offset: usize,
    len: usize,
    device_id: usize,
) -> Result<CudaBuffer> {
    if tensor.device() != Device::Cuda(device_id) {
        return Err(Error::DeviceMismatch {
            expected: Device::Cuda(device_id),
            got: tensor.device(),
        });
    }
    CudaBuffer::from_tensor(tensor)
        .and_then(|buffer| buffer.view(byte_offset, len))
        .map_err(Error::Cuda)
}

fn buffer_slice(buffer: &CudaBuffer, byte_offset: usize, len: usize) -> Result<CudaBuffer> {
    buffer.view(byte_offset, len).map_err(Error::Cuda)
}

#[allow(clippy::too_many_arguments)]
fn gqa_scores(
    ctx: &CudaContext,
    dtype: DType,
    query: &Tensor,
    query_offset: usize,
    key_cache: &CudaBuffer,
    key_offset: usize,
    scores: &CudaBuffer,
    scores_offset: usize,
    gqa_ratio: usize,
    kv_len: usize,
    head_dim: usize,
) -> Result<()> {
    let element_bytes = dtype.size_in_bytes();
    let query = tensor_slice(
        query,
        query_offset * element_bytes,
        gqa_ratio * head_dim * element_bytes,
        ctx.device_id(),
    )?;
    let key = buffer_slice(
        key_cache,
        key_offset * element_bytes,
        kv_len * head_dim * element_bytes,
    )?;
    let output = buffer_slice(
        scores,
        scores_offset * element_bytes,
        gqa_ratio * kv_len * element_bytes,
    )?;
    ctx.cublas()
        .gemm_ex(
            dtype,
            CublasTranspose::None,
            CublasTranspose::Transpose,
            gqa_ratio,
            kv_len,
            head_dim,
            1.0,
            &query,
            head_dim as i32,
            &key,
            head_dim as i32,
            0.0,
            &output,
            kv_len as i32,
        )
        .map_err(Error::Cuda)
}

#[allow(clippy::too_many_arguments)]
fn gqa_values(
    ctx: &CudaContext,
    dtype: DType,
    attention: &Tensor,
    attention_offset: usize,
    value_cache: &CudaBuffer,
    value_offset: usize,
    output: &CudaBuffer,
    output_offset: usize,
    gqa_ratio: usize,
    kv_len: usize,
    head_dim: usize,
) -> Result<()> {
    let element_bytes = dtype.size_in_bytes();
    let attention = tensor_slice(
        attention,
        attention_offset * element_bytes,
        gqa_ratio * kv_len * element_bytes,
        ctx.device_id(),
    )?;
    let value = buffer_slice(
        value_cache,
        value_offset * element_bytes,
        kv_len * head_dim * element_bytes,
    )?;
    let output = buffer_slice(
        output,
        output_offset * element_bytes,
        gqa_ratio * head_dim * element_bytes,
    )?;
    ctx.cublas()
        .gemm_ex(
            dtype,
            CublasTranspose::None,
            CublasTranspose::None,
            gqa_ratio,
            head_dim,
            kv_len,
            1.0,
            &attention,
            kv_len as i32,
            &value,
            head_dim as i32,
            0.0,
            &output,
            head_dim as i32,
        )
        .map_err(Error::Cuda)
}

fn scale_legacy(ctx: &CudaContext, input: Tensor, factor: f32) -> Result<Tensor> {
    use crate::ffi::abi::elementwise as abi;
    let dtype = input.dtype();
    let input_buffer = CudaBuffer::from_tensor(&input).map_err(Error::Cuda)?;
    let output = CudaBuffer::alloc(input.size_in_bytes(), ctx.device_id()).map_err(Error::Cuda)?;
    let count = u32::try_from(input.numel())
        .map_err(|_| Error::Other("attention score count exceeds u32".into()))?;
    unsafe {
        crate::ops::validation::check_cuda(match dtype {
            DType::F32 => abi::apxinf_elementwise_fixed_decode_scale_f32(
                input_buffer.ptr(),
                output.ptr(),
                count,
                factor,
                ctx.stream().handle(),
            ),
            DType::BF16 => abi::apxinf_elementwise_fixed_decode_scale_bf16(
                input_buffer.ptr(),
                output.ptr(),
                count,
                factor,
                ctx.stream().handle(),
            ),
            _ => {
                return Err(Error::Other(format!(
                    "attention scale does not support {dtype}"
                )))
            }
        })?;
    }
    Ok(output.into_tensor(input.shape().clone(), dtype))
}

fn softmax_causal_legacy(
    ctx: &CudaContext,
    input: &Tensor,
    kv_offset: u32,
    n_heads: u32,
) -> Result<Tensor> {
    use crate::ffi::abi::attention as abi;
    let dims = input.shape().dims();
    if dims.len() != 2 {
        return Err(Error::Other("attention softmax expects a matrix".into()));
    }
    let output = CudaBuffer::alloc(input.size_in_bytes(), ctx.device_id()).map_err(Error::Cuda)?;
    let input_buffer = CudaBuffer::from_tensor(input).map_err(Error::Cuda)?;
    let cols =
        u32::try_from(dims[1]).map_err(|_| Error::Other("attention columns exceed u32".into()))?;
    let rows =
        u32::try_from(dims[0]).map_err(|_| Error::Other("attention rows exceed u32".into()))?;
    unsafe {
        crate::ops::validation::check_cuda(match input.dtype() {
            DType::F32 => abi::apxinf_attention_fixed_decode_softmax_f32(
                input_buffer.ptr(),
                output.ptr(),
                cols,
                rows,
                kv_offset,
                n_heads,
                ctx.stream().handle(),
            ),
            DType::BF16 => abi::apxinf_attention_fixed_decode_softmax_bf16(
                input_buffer.ptr(),
                output.ptr(),
                cols,
                rows,
                kv_offset,
                n_heads,
                ctx.stream().handle(),
            ),
            dtype => {
                return Err(Error::Other(format!(
                    "attention softmax does not support {dtype}"
                )))
            }
        })?;
    }
    Ok(output.into_tensor(input.shape().clone(), input.dtype()))
}

fn validate_causal_prefill_shapes(query: &Tensor, key: &Tensor, value: &Tensor) -> Result<(Vec<usize>, Vec<usize>)> {
    let q = query.shape().dims();
    let k = key.shape().dims();
    if q.len() != 3
        || k.len() != 3
        || value.shape() != key.shape()
        || q.contains(&0)
        || k.contains(&0)
        || q[2] != k[2]
        || q[1] % k[1] != 0
        || k[0] < q[0]
    {
        return Err(Error::Other("causal attention shape mismatch".into()));
    }
    Ok((q.to_vec(), k.to_vec()))
}

/// Causal FA2 prefill into caller-owned `[seq, query_heads, head_dim]` storage.
pub fn causal_prefill_into(
    ctx: &CudaContext,
    query: &Tensor,
    key: &Tensor,
    value: &Tensor,
    output: &mut Tensor,
) -> Result<()> {
    let (q, k) = validate_causal_prefill_shapes(query, key, value)?;
    let query = query.reshape(vec![1, q[0], q[1], q[2]])?;
    let key = key.reshape(vec![1, k[0], k[1], k[2]])?;
    let value = value.reshape(vec![1, k[0], k[1], k[2]])?;
    let mut output = output.reshape(vec![1, q[0], q[1], q[2]])?;
    let mut args = ops::KvCacheAttentionArgs::new(&query, &key, &value, &mut output);
    args.valid_key_tokens = k[0];
    args.query_start = k[0] - q[0];
    args.numerics = ops::AttentionNumerics::Flexible;
    ops::kv_cache_attention(ctx, args)
}

fn causal_prefill(
    ctx: &CudaContext,
    query: &Tensor,
    key: &Tensor,
    value: &Tensor,
) -> Result<Tensor> {
    let (q, _k) = validate_causal_prefill_shapes(query, key, value)?;
    let query_4d = query.reshape(vec![1, q[0], q[1], q[2]])?;
    let mut output = ctx.allocate_output(query_4d.shape().clone(), query.dtype())?;
    let key = key.reshape(vec![1, _k[0], _k[1], _k[2]])?;
    let value = value.reshape(vec![1, _k[0], _k[1], _k[2]])?;
    let mut args = ops::KvCacheAttentionArgs::new(&query_4d, &key, &value, &mut output);
    args.valid_key_tokens = _k[0];
    args.query_start = _k[0] - q[0];
    args.numerics = ops::AttentionNumerics::Flexible;
    ops::kv_cache_attention(ctx, args)?;
    output.reshape(q)
}

#[allow(clippy::too_many_arguments)]
fn gather_kv_cache_bf16_into(
    ctx: &CudaContext,
    src: &CudaBuffer,
    dst: &CudaBuffer,
    seq_len: usize,
    n_kv_heads: usize,
    head_dim: usize,
    max_seq_len: usize,
    kv_offset: u32,
) -> Result<()> {
    use crate::ffi::abi::cache as abi;
    use crate::ops::validation::{check_cuda, checked_bytes, require_buffers};
    let src_bytes = checked_bytes(
        DType::BF16,
        &[n_kv_heads, max_seq_len, head_dim],
        "KV cache gather",
    )?;
    let dst_bytes = checked_bytes(
        DType::BF16,
        &[seq_len, n_kv_heads, head_dim],
        "KV cache gather",
    )?;
    require_buffers(
        ctx,
        "KV cache gather",
        &[("src", src, src_bytes), ("dst", dst, dst_bytes)],
    )?;
    if dst.len() < dst_bytes {
        return Err(Error::Other("KV gather destination is too small".into()));
    }
    unsafe {
        check_cuda(abi::apxinf_cache_fixed_decode_gather_bf16(
            src.ptr(),
            dst.ptr(),
            seq_len as u32,
            n_kv_heads as u32,
            head_dim as u32,
            max_seq_len as u32,
            kv_offset,
            ctx.stream().handle(),
        ))?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn bf16_fa2_prefill_kv(
    ctx: &CudaContext,
    cache: &CudaKvCache,
    layer_idx: usize,
    n_kv_heads: usize,
    head_dim: usize,
    kv_len: usize,
    max_seq_len: usize,
    kv_offset: u32,
    dense_kv: Option<(&Tensor, &Tensor)>,
    gather_k: &CudaBuffer,
    gather_v: &CudaBuffer,
) -> Result<(Tensor, Tensor)> {
    let shape = Shape::new(vec![kv_len, n_kv_heads, head_dim]);
    if let Some((key, value)) = dense_kv {
        return Ok((key.clone(), value.clone()));
    }
    gather_kv_cache_bf16_into(
        ctx,
        cache.k_buffer(layer_idx),
        gather_k,
        kv_len,
        n_kv_heads,
        head_dim,
        max_seq_len,
        kv_offset,
    )?;
    gather_kv_cache_bf16_into(
        ctx,
        cache.v_buffer(layer_idx),
        gather_v,
        kv_len,
        n_kv_heads,
        head_dim,
        max_seq_len,
        kv_offset,
    )?;
    Ok((
        gather_k.clone().into_tensor(shape.clone(), DType::BF16),
        gather_v.clone().into_tensor(shape, DType::BF16),
    ))
}

#[allow(clippy::too_many_arguments)]
fn prefill_head_major_fa2_into(
    ctx: &CudaContext,
    query: &Tensor,
    cache: &CudaKvCache,
    layer_idx: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    kv_len: usize,
    max_seq_len: usize,
    output: &mut Tensor,
) -> Result<()> {
    use crate::ffi::abi::{attention as abi, status};
    use crate::ops::validation::{checked_bytes, require_buffers};

    if n_kv_heads == 0 || n_heads == 0 || n_heads % n_kv_heads != 0 {
        return Err(Error::Other(format!(
            "attention requires non-zero divisible head counts, got {n_heads}/{n_kv_heads}"
        )));
    }
    let q_dims = query.shape().dims();
    if query.device() != Device::Cuda(ctx.device_id())
        || query.dtype() != DType::BF16
        || q_dims.len() != 3
        || q_dims[1] != n_heads
        || q_dims[2] != head_dim
        || output.device() != Device::Cuda(ctx.device_id())
        || output.dtype() != DType::BF16
        || output.shape().dims() != q_dims
    {
        return Err(Error::Other("head-major FA2 prefill tensor shape/dtype mismatch".into()));
    }
    let seq_len = q_dims[0];
    if seq_len == 0 || kv_len < seq_len || kv_len > max_seq_len {
        return Err(Error::Other(format!(
            "head-major FA2 prefill invalid seq_len={seq_len} kv_len={kv_len} max={max_seq_len}"
        )));
    }
    let q_bytes = checked_bytes(DType::BF16, q_dims, "head-major FA2 prefill")?;
    let cache_bytes = checked_bytes(
        DType::BF16,
        &[n_kv_heads, max_seq_len, head_dim],
        "head-major FA2 prefill",
    )?;
    let q_buf = CudaBuffer::from_tensor(query).map_err(Error::Cuda)?;
    let out_buf = CudaBuffer::from_tensor(output).map_err(Error::Cuda)?;
    let k_buf = cache.k_buffer(layer_idx);
    let v_buf = cache.v_buffer(layer_idx);
    require_buffers(
        ctx,
        "head-major FA2 prefill",
        &[
            ("query", &q_buf, q_bytes),
            ("output", &out_buf, q_bytes),
            ("key_cache", k_buf, cache_bytes),
            ("value_cache", v_buf, cache_bytes),
        ],
    )?;
    let lse_bytes = n_heads
        .checked_mul(seq_len)
        .and_then(|n| n.checked_mul(std::mem::size_of::<f32>()))
        .ok_or_else(|| Error::Other("head-major FA2 prefill LSE size overflow".into()))?;
    let lse_scratch = match crate::workspace::provider_scratch(ctx, lse_bytes)? {
        Some(buf) => buf,
        None => CudaBuffer::alloc(lse_bytes, ctx.device_id()).map_err(Error::Cuda)?,
    };
    let scale = 1.0f32 / (head_dim as f32).sqrt();
    status::check(unsafe {
        abi::apxinf_prefill_head_major_attention(
            ctx.runtime(),
            q_buf.ptr(),
            k_buf.ptr(),
            v_buf.ptr(),
            out_buf.ptr(),
            lse_scratch.ptr(),
            i64::try_from(lse_scratch.len())
                .map_err(|_| Error::Other("head-major FA2 LSE size overflow".into()))?,
            i64::try_from(seq_len).map_err(|_| Error::Other("seq_len overflow".into()))?,
            i64::try_from(kv_len).map_err(|_| Error::Other("kv_len overflow".into()))?,
            i64::try_from(max_seq_len).map_err(|_| Error::Other("max_seq_len overflow".into()))?,
            i64::try_from(n_heads).map_err(|_| Error::Other("n_heads overflow".into()))?,
            i64::try_from(n_kv_heads).map_err(|_| Error::Other("n_kv_heads overflow".into()))?,
            i64::try_from(head_dim).map_err(|_| Error::Other("head_dim overflow".into()))?,
            scale,
            ctx.stream().handle(),
        )
    })
}

/// BF16 FA2 prefill path using caller-owned gather and output buffers.
///
/// When `dense_kv` is `Some`, K/V are already token-major and the cache gather
/// is skipped (cold full prefill). When `dense_kv` is `None` and the build
/// enables FA2 (`apxinf_fa2_decode`) with 16B-aligned BF16 head-major caches,
/// FA2 reads the head-major KV cache directly with strides without gathering.
#[allow(clippy::too_many_arguments)]
pub fn sdpa_prefill_into(
    ctx: &CudaContext,
    query: &Tensor,
    kv: &dyn KvCache,
    layer_idx: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    kv_len: usize,
    max_seq_len: usize,
    kv_offset: u32,
    dense_kv: Option<(&Tensor, &Tensor)>,
    gather_k: &CudaBuffer,
    gather_v: &CudaBuffer,
    output: &mut Tensor,
) -> Result<()> {
    let cache = kv
        .as_any()
        .downcast_ref::<CudaKvCache>()
        .ok_or_else(|| Error::Other("expected a cuda-new KV cache".into()))?;
    if dense_kv.is_none()
        && cfg!(apxinf_fa2_decode)
        && query.dtype() == DType::BF16
        && output.dtype() == DType::BF16
        && head_dim > 0
        && head_dim <= 256
        && head_dim % 8 == 0
        && std::env::var_os("APXINF_PREFILL_SDPA_LEGACY").is_none()
    {
        return prefill_head_major_fa2_into(
            ctx,
            query,
            cache,
            layer_idx,
            n_heads,
            n_kv_heads,
            head_dim,
            kv_len,
            max_seq_len,
            output,
        );
    }
    let (key, value) = bf16_fa2_prefill_kv(
        ctx,
        cache,
        layer_idx,
        n_kv_heads,
        head_dim,
        kv_len,
        max_seq_len,
        kv_offset,
        dense_kv,
        gather_k,
        gather_v,
    )?;
    causal_prefill_into(ctx, query, &key, &value, output)
}

fn uses_bf16_fa2_prefill_fast_path(
    dtype: DType,
    head_dim: usize,
    kv_offset: u32,
    kv_len: usize,
    seq_len: usize,
) -> bool {
    #[cfg(apxinf_fa2_decode)]
    {
        dtype == DType::BF16
            && head_dim == 128
            && kv_offset == 0
            && kv_len == seq_len
            && std::env::var_os("APXINF_PREFILL_SDPA_LEGACY").is_none()
    }
    #[cfg(not(apxinf_fa2_decode))]
    {
        let _ = (dtype, head_dim, kv_offset, kv_len, seq_len);
        false
    }
}

pub fn sdpa(
    ctx: &CudaContext,
    query: &Tensor,
    kv: &dyn KvCache,
    layer_idx: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    kv_len: usize,
    max_seq_len: usize,
    kv_offset: u32,
) -> Result<Tensor> {
    if n_kv_heads == 0 || n_heads == 0 || n_heads % n_kv_heads != 0 {
        return Err(Error::Other(format!(
            "attention requires non-zero divisible head counts, got {n_heads}/{n_kv_heads}"
        )));
    }
    let query_dims = query.shape().dims();
    if query.device() != Device::Cuda(ctx.device_id())
        || query_dims.len() != 3
        || query_dims[1] != n_heads
        || query_dims[2] != head_dim
    {
        return Err(Error::Other(format!(
            "attention query must be CUDA{} [seq,{n_heads},{head_dim}], got {} {:?}",
            ctx.device_id(),
            query.device(),
            query_dims
        )));
    }
    if kv_len == 0 || kv_len > max_seq_len {
        return Err(Error::Other(format!(
            "attention kv_len {kv_len} is outside 1..={max_seq_len}"
        )));
    }
    let cache = kv
        .as_any()
        .downcast_ref::<CudaKvCache>()
        .ok_or_else(|| Error::Other("expected a cuda-new KV cache".into()))?;
    let seq_len = query_dims[0];
    if seq_len == 0 || kv_len < seq_len {
        return Err(Error::Other(
            "attention kv_len is smaller than the query".into(),
        ));
    }
    let gqa_ratio = n_heads / n_kv_heads;
    let dtype = query.dtype();
    if !matches!(dtype, DType::F32 | DType::BF16) {
        return Err(Error::Other(format!(
            "portable cache attention does not support {dtype}"
        )));
    }
    let element_bytes = dtype.size_in_bytes();

    // Preserve the legacy Qwen3-VL BF16 prefill fast path: gather the valid
    // head-major prefix into dense token-major K/V solely for the FA2 call.
    if uses_bf16_fa2_prefill_fast_path(dtype, head_dim, kv_offset, kv_len, seq_len) {
        let key_buf = CudaBuffer::alloc(
            kv_len * n_kv_heads * head_dim * element_bytes,
            ctx.device_id(),
        )
        .map_err(Error::Cuda)?;
        let value_buf = CudaBuffer::alloc(
            kv_len * n_kv_heads * head_dim * element_bytes,
            ctx.device_id(),
        )
        .map_err(Error::Cuda)?;
        let (key, value) = bf16_fa2_prefill_kv(
            ctx,
            cache,
            layer_idx,
            n_kv_heads,
            head_dim,
            kv_len,
            max_seq_len,
            kv_offset,
            None,
            &key_buf,
            &value_buf,
        )?;
        return causal_prefill(ctx, query, &key, &value)?
            .reshape(vec![seq_len, n_heads * head_dim]);
    }

    let scores = CudaBuffer::alloc(seq_len * n_heads * kv_len * element_bytes, ctx.device_id())
        .map_err(Error::Cuda)?;
    for kv_head in 0..n_kv_heads {
        for sequence in 0..seq_len {
            gqa_scores(
                ctx,
                dtype,
                query,
                (sequence * n_heads + kv_head * gqa_ratio) * head_dim,
                cache.k_buffer(layer_idx),
                kv_head * max_seq_len * head_dim,
                &scores,
                (sequence * n_heads + kv_head * gqa_ratio) * kv_len,
                gqa_ratio,
                kv_len,
                head_dim,
            )?;
        }
    }
    let scores = scores.into_tensor(Shape::new(vec![seq_len * n_heads, kv_len]), dtype);
    let scores = scale_legacy(ctx, scores, 1.0 / (head_dim as f32).sqrt())?;
    let attention = softmax_causal_legacy(ctx, &scores, kv_offset, n_heads as u32)?;

    let output = CudaBuffer::alloc(
        seq_len * n_heads * head_dim * element_bytes,
        ctx.device_id(),
    )
    .map_err(Error::Cuda)?;
    for kv_head in 0..n_kv_heads {
        for sequence in 0..seq_len {
            gqa_values(
                ctx,
                dtype,
                &attention,
                (sequence * n_heads + kv_head * gqa_ratio) * kv_len,
                cache.v_buffer(layer_idx),
                kv_head * max_seq_len * head_dim,
                &output,
                (sequence * n_heads + kv_head * gqa_ratio) * head_dim,
                gqa_ratio,
                kv_len,
                head_dim,
            )?;
        }
    }
    Ok(output.into_tensor(Shape::new(vec![seq_len, n_heads * head_dim]), dtype))
}

// ── Decode fast-path `_into` surface (caller-owned buffers, graph-safe) ───

/// F32 attention softmax into caller-owned storage using a device position.
pub fn softmax_into(
    ctx: &CudaContext,
    scores: &CudaBuffer,
    output: &CudaBuffer,
    cols: usize,
    heads: usize,
    position: crate::CudaDeviceAddress,
) -> Result<()> {
    use crate::ffi::abi::attention as abi;
    use crate::ops::validation::{check_cuda, checked_bytes, require_address, require_buffers};
    let bytes = checked_bytes(DType::F32, &[heads, cols], "attention softmax")?;
    require_buffers(
        ctx,
        "attention softmax",
        &[("scores", scores, bytes), ("output", output, bytes)],
    )?;
    require_address(ctx, "attention softmax", "position", position, 4)?;
    if crate::workspace::is_measurement() {
        return Ok(());
    }
    check_cuda(unsafe {
        abi::apxinf_attention_fixed_decode_softmax_decode_f32(
            scores.ptr(),
            output.ptr(),
            cols as u32,
            heads as u32,
            position.ptr(),
            ctx.stream().handle(),
        )
    })
}

/// Decode-time BF16 flash attention into caller-owned storage. KV caches are
/// head-major `[kv_heads, max_seq_len, head_dim]`.
#[allow(clippy::too_many_arguments)]
pub fn flash_into(
    ctx: &CudaContext,
    query: &CudaBuffer,
    key_cache: &CudaBuffer,
    value_cache: &CudaBuffer,
    output: &CudaBuffer,
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
    bucket_kv_len: usize,
    max_seq_len: usize,
    scale: f32,
    position: crate::CudaDeviceAddress,
) -> Result<()> {
    use crate::ffi::abi::attention as abi;
    use crate::ops::validation::{
        check_cuda, checked_bytes, require_address, require_buffers, require_finite,
    };
    require_finite("flash attention", &[scale])?;
    if heads == 0 || kv_heads == 0 || heads % kv_heads != 0 || bucket_kv_len > max_seq_len {
        return Err(Error::Other(
            "flash attention received invalid head or sequence dimensions".into(),
        ));
    }
    let query_size = checked_bytes(DType::BF16, &[heads, head_dim], "flash attention")?;
    let cache_size = checked_bytes(
        DType::BF16,
        &[kv_heads, max_seq_len, head_dim],
        "flash attention",
    )?;
    require_buffers(
        ctx,
        "flash attention",
        &[
            ("query", query, query_size),
            ("key cache", key_cache, cache_size),
            ("value cache", value_cache, cache_size),
            ("output", output, query_size),
        ],
    )?;
    require_address(ctx, "flash attention", "position", position, 4)?;
    if crate::workspace::is_measurement() {
        return Ok(());
    }
    check_cuda(unsafe {
        abi::apxinf_attention_fixed_decode_flash_attn_decode_bf16(
            query.ptr(),
            key_cache.ptr(),
            value_cache.ptr(),
            output.ptr(),
            heads as u32,
            kv_heads as u32,
            head_dim as u32,
            bucket_kv_len as u32,
            max_seq_len as u32,
            scale,
            position.ptr(),
            ctx.stream().handle(),
        )
    })
}

/// Maximum launch splits for [`flash_split_into`] (workspace sizing).
pub const FLASH_SPLITKV_MAX_SPLITS: usize = 64;
/// Minimum KV positions per split when the kernel derives the active split count.
pub const FLASH_SPLITKV_MIN_CHUNK: usize = 16;

/// Resident split-KV blocks per SM (the kernel's `__launch_bounds__` minimum).
const FLASH_SPLITKV_BLOCKS_PER_SM: usize = 2;

/// Choose a launch split count for graph capture / decode.
///
/// Launches one full wave: `kv_heads * num_splits` equals the resident block
/// capacity of the device, because a partial extra wave costs a whole wave of
/// latency. The kernel still shrinks the active split count for short
/// positions at replay time.
pub fn flash_split_num_splits(
    bucket_kv_len: usize,
    kv_heads: usize,
    multiprocessor_count: u32,
) -> usize {
    let sm = multiprocessor_count.max(1) as usize;
    let kv = kv_heads.max(1);
    let max_by_len = bucket_kv_len
        .div_ceil(FLASH_SPLITKV_MIN_CHUNK)
        .clamp(1, FLASH_SPLITKV_MAX_SPLITS);
    let wave = (FLASH_SPLITKV_BLOCKS_PER_SM * sm / kv).max(1);
    wave.min(max_by_len).clamp(1, FLASH_SPLITKV_MAX_SPLITS)
}

/// Bytes of caller-owned workspace required by [`flash_split_into`].
pub fn flash_split_workspace_bytes(kv_heads: usize, head_dim: usize) -> usize {
    use crate::ffi::abi::attention as abi;
    unsafe {
        abi::apxinf_attention_fixed_decode_flash_splitkv_workspace_bytes(
            kv_heads as u32,
            head_dim as u32,
        )
    }
}

/// Split-KV variant of [`flash_into`]: same semantics and cache
/// layout, but the KV range is split across blocks and one block serves a
/// whole GQA group, so long contexts use the whole GPU and each K/V row is
/// read once per group. Supports `head_dim` 64/128 and `heads / kv_heads <= 8`.
///
/// `workspace` holds per-split partials plus per-KV-head completion counters.
/// It must be zero-filled once at allocation; every launch leaves the counters
/// at zero again. Launches sharing a workspace must be stream-ordered.
#[allow(clippy::too_many_arguments)]
pub fn flash_split_into(
    ctx: &CudaContext,
    query: &CudaBuffer,
    key_cache: &CudaBuffer,
    value_cache: &CudaBuffer,
    output: &CudaBuffer,
    workspace: &CudaBuffer,
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
    bucket_kv_len: usize,
    max_seq_len: usize,
    num_splits: usize,
    scale: f32,
    position: crate::CudaDeviceAddress,
) -> Result<()> {
    use crate::ffi::abi::attention as abi;
    use crate::ops::validation::{
        check_cuda, checked_bytes, require_address, require_buffers, require_finite,
    };
    require_finite("split-KV flash attention", &[scale])?;
    if heads == 0
        || kv_heads == 0
        || heads % kv_heads != 0
        || heads / kv_heads > 8
        || !matches!(head_dim, 64 | 128)
        || bucket_kv_len > max_seq_len
        || num_splits == 0
        || num_splits > FLASH_SPLITKV_MAX_SPLITS
    {
        return Err(Error::Other(
            "split-KV flash attention received unsupported head or sequence dimensions".into(),
        ));
    }
    let query_size = checked_bytes(DType::BF16, &[heads, head_dim], "split-KV flash attention")?;
    let cache_size = checked_bytes(
        DType::BF16,
        &[kv_heads, max_seq_len, head_dim],
        "split-KV flash attention",
    )?;
    require_buffers(
        ctx,
        "split-KV flash attention",
        &[
            ("query", query, query_size),
            ("key cache", key_cache, cache_size),
            ("value cache", value_cache, cache_size),
            ("output", output, query_size),
            (
                "workspace",
                workspace,
                flash_split_workspace_bytes(kv_heads, head_dim),
            ),
        ],
    )?;
    require_address(ctx, "split-KV flash attention", "position", position, 4)?;
    check_cuda(unsafe {
        abi::apxinf_attention_fixed_decode_flash_splitkv_bf16(
            query.ptr(),
            key_cache.ptr(),
            value_cache.ptr(),
            output.ptr(),
            workspace.ptr(),
            heads as u32,
            kv_heads as u32,
            head_dim as u32,
            bucket_kv_len as u32,
            max_seq_len as u32,
            num_splits as u32,
            scale,
            position.ptr(),
            ctx.stream().handle(),
        )
    })
}
