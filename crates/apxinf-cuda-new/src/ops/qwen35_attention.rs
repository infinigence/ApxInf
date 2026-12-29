//! Batch-one full-attention core for Qwen3.5-35B-A3B.
//!
//! This module contains the legacy static-scale FP8 reference path plus the
//! dynamic cache path used by the Qwen3.5 backend. Dynamic K/V scales cover one
//! token and one KV head; decode consumes FP8 directly, while prefill may expand
//! the valid prefix for the existing FA2 kernel. MTP attention remains separate.
//! On Ampere and newer, prefixes of at least 256 tokens use BF16 Tensor Cores
//! on exactly converted raw E4M3 tiles. FP32 probability*V-scale is decomposed
//! into three BF16 components; unsafe components/products retain FP32 SIMT PV.
//! This preserves the operands, but FP32 accumulation order can differ from
//! the SIMT route. Short prefixes and older devices use the SIMT route.

use apxinf_core::{DType, Error, Result, Tensor};

use crate::ffi::abi::{qwen35_attention as abi, status};
use crate::ops::gemm::contracts::tensor_storage;
use crate::{CudaBuffer, CudaContext};

pub const QWEN35_ATTENTION_Q_HEADS: usize = 16;
pub const QWEN35_ATTENTION_KV_HEADS: usize = 2;
pub const QWEN35_ATTENTION_HEAD_DIM: usize = 256;
pub const QWEN35_ATTENTION_ROTARY_DIM: usize = 64;
pub const QWEN35_ATTENTION_Q_PROJECTION_WIDTH: usize =
    2 * QWEN35_ATTENTION_Q_HEADS * QWEN35_ATTENTION_HEAD_DIM;
pub const QWEN35_ATTENTION_KV_WIDTH: usize = QWEN35_ATTENTION_KV_HEADS * QWEN35_ATTENTION_HEAD_DIM;
pub const QWEN35_ATTENTION_RMS_EPSILON: f32 = 1.0e-6;
pub const FP8_E4M3_MAX_FINITE: f32 = 448.0;
pub const QWEN35_KV_CACHE_BLOCK_TOKENS: usize = 128;
pub const QWEN35_ATTENTION_MAX_SPLITS: usize = 32;

fn invalid(message: impl Into<String>) -> Error {
    Error::Other(message.into())
}
/// TensorRT Edge-LLM `scale_quant_orig` values used to dequantize the cache.
///
/// The model loader converts ModelOpt checkpoint amax once with
/// `scale = checkpoint_amax / 448`; this operator consumes that scale directly.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Qwen35KvCacheScales {
    pub key: f32,
    pub value: f32,
}

impl Qwen35KvCacheScales {
    pub fn validate(self) -> Result<()> {
        if !self.key.is_finite() || self.key <= 0.0 || !self.value.is_finite() || self.value <= 0.0
        {
            return Err(invalid(
                "Qwen3.5 K/V dequant scales must be finite and positive",
            ));
        }
        Ok(())
    }
}

/// Persistent state for one of the ten base full-attention layers.
pub struct Qwen35Fp8KvCache<'a> {
    /// F8E4M3 `[blocks, 128, 2, 256]`, token-major within each page.
    pub key: &'a Tensor,
    /// F8E4M3 `[blocks, 128, 2, 256]`, token-major within each page.
    pub value: &'a Tensor,
}

/// Allocation-free per-call scratch and output.
pub struct Qwen35AttentionScratch<'a> {
    /// BF16 `[tokens, 16, 256]` normalized and mRoPE-rotated queries.
    pub query: &'a Tensor,
    /// BF16 `[tokens, 16, 256]` unnormalized sigmoid gate logits.
    pub gate: &'a Tensor,
    /// BF16 `[tokens, 16, 256]` gated attention result for `o_proj`.
    pub output: &'a Tensor,
    /// FP32 `[tokens, 16, cache_capacity]` parallel attention scores.
    pub scores: &'a Tensor,
    /// FP32 `[tokens, 2, 32, 8, 256]` split-KV value accumulators.
    pub partial_output: &'a Tensor,
    /// FP32 `[tokens, 2, 32, 8, 2]` split maximum/denominator pairs.
    pub partial_stats: &'a Tensor,
}

pub struct Qwen35Fp8AttentionArgs<'a> {
    /// BF16 `[tokens, 8192]`; each head stores `[query(256), gate(256)]`.
    pub projected_query_gate: &'a Tensor,
    /// BF16 `[tokens, 512]`.
    pub projected_key: &'a Tensor,
    /// BF16 `[tokens, 512]`.
    pub projected_value: &'a Tensor,
    /// BF16 `[256]`, zero-centered (`effective_weight = 1 + weight`).
    pub query_norm: &'a Tensor,
    /// BF16 `[256]`, zero-centered (`effective_weight = 1 + weight`).
    pub key_norm: &'a Tensor,
    /// I32 `[3, tokens]`, temporal/height/width positions.
    pub positions: &'a Tensor,
    pub cache: Qwen35Fp8KvCache<'a>,
    pub scratch: Qwen35AttentionScratch<'a>,
    /// Number of already committed cache rows.  Prefill starts at zero;
    /// single-token decode appends at the prior sequence length.
    pub cache_offset: usize,
    pub scales: Qwen35KvCacheScales,
    pub rope_theta: f32,
}

/// Append K/V and evaluate causal grouped-query attention.
///
/// All device/dtype/shape/range checks happen before the cache is mutated.
/// `tokens > 1` is prompt prefill or chunk verification; `tokens == 1` is
/// decode.  Within a chunk, token `i` can attend through
/// `cache_offset + i`, so prefill and decode have identical update semantics.
pub fn qwen35_attention_static_cache(
    ctx: &CudaContext,
    tokens: usize,
    args: Qwen35Fp8AttentionArgs<'_>,
) -> Result<()> {
    attention_fp8(ctx, tokens, args, None)
}

/// Workspace size for draft attention at any live length up to physical capacity.
pub fn qwen35_draft_attention_workspace_elements(physical_capacity: usize) -> Result<usize> {
    if physical_capacity == 0 || i32::try_from(physical_capacity).is_err() {
        return Err(invalid("Qwen3.5 draft attention cache capacity is invalid"));
    }
    let splits = physical_capacity
        .min(8192)
        .div_ceil(abi::MIN_DECODE_SPLIT_TOKENS)
        .max(physical_capacity.div_ceil(abi::DECODE_SPLIT_TOKENS));
    splits
        .checked_mul(QWEN35_ATTENTION_Q_HEADS * (QWEN35_ATTENTION_HEAD_DIM + 2))
        .ok_or_else(|| invalid("Qwen3.5 draft attention workspace size overflow"))
}

/// Append one row and evaluate split-KV attention with unit-scale E4M3 draft KV.
/// The caller retains the workspace through execution on this CUDA stream.
pub fn qwen35_attention_draft_cache(
    ctx: &CudaContext,
    args: Qwen35Fp8AttentionArgs<'_>,
    workspace: &Tensor,
) -> Result<()> {
    if !matches!(ctx.caps().sm, 101 | 110) {
        return Err(invalid("Qwen3.5 draft split-KV attention requires Thor"));
    }
    if args.scales.key != 1.0 || args.scales.value != 1.0 {
        return Err(invalid(
            "Qwen3.5 draft split-KV attention requires unit K/V scales",
        ));
    }
    attention_fp8(ctx, 1, args, Some(workspace))
}

pub struct Qwen35StaticFp8KvAppendArgs<'a> {
    pub projected_key: &'a Tensor,
    pub projected_value: &'a Tensor,
    pub key_norm: &'a Tensor,
    pub positions: &'a Tensor,
    pub cache: Qwen35Fp8KvCache<'a>,
    pub cache_offset: usize,
    pub scales: Qwen35KvCacheScales,
    pub rope_theta: f32,
}

/// Apply the static FP8 attention path's K normalization, RoPE and cache write.
/// Uses the same BF16 rounding and FP8 conversion as full attention.
pub fn qwen35_static_kv_append(
    ctx: &CudaContext,
    tokens: usize,
    args: Qwen35StaticFp8KvAppendArgs<'_>,
) -> Result<()> {
    let spec = static_fp8_spec(
        tokens,
        &args.cache,
        args.cache_offset,
        args.scales,
        args.rope_theta,
    )?;
    let projection_shape = [tokens, QWEN35_ATTENTION_KV_WIDTH];
    let projected_key = tensor_storage(ctx, args.projected_key, DType::BF16, &projection_shape)?;
    let projected_value =
        tensor_storage(ctx, args.projected_value, DType::BF16, &projection_shape)?;
    let key_norm = tensor_storage(
        ctx,
        args.key_norm,
        DType::BF16,
        &[QWEN35_ATTENTION_HEAD_DIM],
    )?;
    let positions = tensor_storage(ctx, args.positions, DType::I32, &[3, tokens])?;
    let cache_shape = args.cache.key.shape().dims();
    let key_cache = tensor_storage(ctx, args.cache.key, DType::F8E4M3, cache_shape)?;
    let value_cache = tensor_storage(ctx, args.cache.value, DType::F8E4M3, cache_shape)?;
    validate_disjoint(
        &[&projected_key, &projected_value, &key_norm, &positions],
        &[&key_cache, &value_cache],
    )?;
    let bindings = abi::StaticKvBindings {
        projected_key: projected_key.ptr(),
        projected_value: projected_value.ptr(),
        key_norm: key_norm.ptr(),
        positions: positions.ptr(),
        key_cache: key_cache.ptr(),
        value_cache: value_cache.ptr(),
        stream: ctx.stream().handle(),
    };
    crate::workspace::validate_capture_target(ctx.device_id(), bindings.stream as usize)?;
    unsafe {
        status::check(abi::apxinf_qwen35_static_kv_append(
            ctx.runtime(),
            &spec,
            &bindings,
        ))
    }
}

fn static_fp8_spec(
    tokens: usize,
    cache: &Qwen35Fp8KvCache<'_>,
    cache_offset: usize,
    scales: Qwen35KvCacheScales,
    rope_theta: f32,
) -> Result<abi::Spec> {
    if tokens == 0 || i32::try_from(tokens).is_err() {
        return Err(invalid("Qwen3.5 attention token count is invalid"));
    }
    if !rope_theta.is_finite() || rope_theta <= 0.0 {
        return Err(invalid("Qwen3.5 attention RoPE theta is invalid"));
    }
    scales.validate()?;
    let cache_shape = cache.key.shape().dims();
    if cache_shape.len() != 4
        || cache_shape[1] != QWEN35_KV_CACHE_BLOCK_TOKENS
        || cache_shape[2..] != [QWEN35_ATTENTION_KV_HEADS, QWEN35_ATTENTION_HEAD_DIM]
        || cache_shape[0] == 0
        || cache_shape != cache.value.shape().dims()
    {
        return Err(invalid(
            "Qwen3.5 FP8 K/V caches must match [blocks, 128, 2, 256]",
        ));
    }
    let capacity = cache_shape[0]
        .checked_mul(QWEN35_KV_CACHE_BLOCK_TOKENS)
        .ok_or_else(|| invalid("Qwen3.5 attention cache capacity overflow"))?;
    let end = cache_offset
        .checked_add(tokens)
        .ok_or_else(|| invalid("Qwen3.5 attention cache range overflow"))?;
    if end > capacity || i32::try_from(cache_offset).is_err() || i32::try_from(capacity).is_err() {
        return Err(invalid("Qwen3.5 attention cache append exceeds capacity"));
    }

    Ok(abi::Spec {
        version: abi::SPEC_VERSION,
        tokens: tokens as u32,
        cache_offset: cache_offset as u32,
        cache_capacity: capacity as u32,
        rope_theta,
        rms_epsilon: QWEN35_ATTENTION_RMS_EPSILON,
        key_scale: scales.key,
        value_scale: scales.value,
    })
}

fn attention_fp8(
    ctx: &CudaContext,
    tokens: usize,
    args: Qwen35Fp8AttentionArgs<'_>,
    draft_workspace: Option<&Tensor>,
) -> Result<()> {
    let spec = static_fp8_spec(
        tokens,
        &args.cache,
        args.cache_offset,
        args.scales,
        args.rope_theta,
    )?;
    let cache_shape = args.cache.key.shape().dims();
    let capacity = spec.cache_capacity as usize;

    let projected_query_gate = tensor_storage(
        ctx,
        args.projected_query_gate,
        DType::BF16,
        &[tokens, QWEN35_ATTENTION_Q_PROJECTION_WIDTH],
    )?;
    let projected_key = tensor_storage(
        ctx,
        args.projected_key,
        DType::BF16,
        &[tokens, QWEN35_ATTENTION_KV_WIDTH],
    )?;
    let projected_value = tensor_storage(
        ctx,
        args.projected_value,
        DType::BF16,
        &[tokens, QWEN35_ATTENTION_KV_WIDTH],
    )?;
    let query_norm = tensor_storage(
        ctx,
        args.query_norm,
        DType::BF16,
        &[QWEN35_ATTENTION_HEAD_DIM],
    )?;
    let key_norm = tensor_storage(
        ctx,
        args.key_norm,
        DType::BF16,
        &[QWEN35_ATTENTION_HEAD_DIM],
    )?;
    let positions = tensor_storage(ctx, args.positions, DType::I32, &[3, tokens])?;
    let key_cache = tensor_storage(
        ctx,
        args.cache.key,
        DType::F8E4M3,
        &[
            cache_shape[0],
            QWEN35_KV_CACHE_BLOCK_TOKENS,
            QWEN35_ATTENTION_KV_HEADS,
            QWEN35_ATTENTION_HEAD_DIM,
        ],
    )?;
    let value_cache = tensor_storage(
        ctx,
        args.cache.value,
        DType::F8E4M3,
        &[
            cache_shape[0],
            QWEN35_KV_CACHE_BLOCK_TOKENS,
            QWEN35_ATTENTION_KV_HEADS,
            QWEN35_ATTENTION_HEAD_DIM,
        ],
    )?;
    let attention_shape = [tokens, QWEN35_ATTENTION_Q_HEADS, QWEN35_ATTENTION_HEAD_DIM];
    let query = tensor_storage(ctx, args.scratch.query, DType::BF16, &attention_shape)?;
    let gate = tensor_storage(ctx, args.scratch.gate, DType::BF16, &attention_shape)?;
    let output = tensor_storage(ctx, args.scratch.output, DType::BF16, &attention_shape)?;
    let scores = tensor_storage(
        ctx,
        args.scratch.scores,
        DType::F32,
        &[tokens, QWEN35_ATTENTION_Q_HEADS, capacity],
    )?;
    let partial_output = tensor_storage(
        ctx,
        args.scratch.partial_output,
        DType::F32,
        &[
            tokens,
            QWEN35_ATTENTION_KV_HEADS,
            QWEN35_ATTENTION_MAX_SPLITS,
            QWEN35_ATTENTION_Q_HEADS / QWEN35_ATTENTION_KV_HEADS,
            QWEN35_ATTENTION_HEAD_DIM,
        ],
    )?;
    let partial_stats = tensor_storage(
        ctx,
        args.scratch.partial_stats,
        DType::F32,
        &[
            tokens,
            QWEN35_ATTENTION_KV_HEADS,
            QWEN35_ATTENTION_MAX_SPLITS,
            QWEN35_ATTENTION_Q_HEADS / QWEN35_ATTENTION_KV_HEADS,
            2,
        ],
    )?;

    let draft_workspace = draft_workspace
        .map(|workspace| {
            let elements = qwen35_draft_attention_workspace_elements(capacity)?;
            if key_cache.ptr() as usize % 16 != 0 || value_cache.ptr() as usize % 16 != 0 {
                return Err(invalid(
                    "Qwen3.5 draft split-KV cache must be 16-byte aligned",
                ));
            }
            let storage = tensor_storage(ctx, workspace, DType::F32, &[elements])?;
            Ok((storage, elements))
        })
        .transpose()?;

    let read_only = [
        &projected_query_gate,
        &projected_key,
        &projected_value,
        &query_norm,
        &key_norm,
        &positions,
    ];
    let written = [
        &key_cache,
        &value_cache,
        &query,
        &gate,
        &output,
        &scores,
        &partial_output,
        &partial_stats,
    ];
    for (index, left) in written.iter().enumerate() {
        for right in written.iter().skip(index + 1).chain(read_only.iter()) {
            if storage_overlaps(left, right) {
                return Err(invalid(
                    "Qwen3.5 attention writable tensors must not overlap any binding",
                ));
            }
        }
    }

    if let Some((workspace, _)) = &draft_workspace {
        validate_disjoint(&read_only, &[workspace])?;
        validate_disjoint(&written, &[workspace])?;
    }

    let bindings = abi::Bindings {
        projected_query_gate: projected_query_gate.ptr(),
        projected_key: projected_key.ptr(),
        projected_value: projected_value.ptr(),
        query_norm: query_norm.ptr(),
        key_norm: key_norm.ptr(),
        positions: positions.ptr(),
        key_cache: key_cache.ptr(),
        value_cache: value_cache.ptr(),
        query: query.ptr(),
        gate: gate.ptr(),
        output: output.ptr(),
        scores: scores.ptr(),
        partial_output: partial_output.ptr(),
        partial_stats: partial_stats.ptr(),
        stream: ctx.stream().handle(),
    };
    crate::workspace::validate_capture_target(ctx.device_id(), bindings.stream as usize)?;
    unsafe {
        status::check(match draft_workspace {
            Some((workspace, elements)) => abi::apxinf_qwen35_attention_fp8_draft(
                ctx.runtime(),
                &spec,
                &bindings,
                workspace.ptr().cast(),
                elements,
            ),
            None => abi::apxinf_qwen35_attention_fp8(ctx.runtime(), &spec, &bindings),
        })
    }
}

/// Dynamic FP8 payload and scale storage for one full-attention layer.
///
/// Each FP32 scale covers exactly one token, one KV head and all 256 head
/// dimensions. K and V use independent scales.
pub struct Qwen35DynamicFp8KvCache<'a> {
    pub key: &'a Tensor,
    pub value: &'a Tensor,
    pub key_scales: &'a Tensor,
    pub value_scales: &'a Tensor,
}

pub struct Qwen35DynamicDecodeScratch<'a> {
    pub partial_max: &'a Tensor,
    pub partial_sum: &'a Tensor,
    pub partial_output: &'a Tensor,
}

pub const QWEN35_DECODE_SPLIT_TOKENS: usize = abi::DECODE_SPLIT_TOKENS;

/// Workspace bound for the minimum split size, including shorter live prefixes.
pub fn qwen35_dynamic_decode_max_splits(capacity: usize) -> Result<usize> {
    if capacity == 0 || i32::try_from(capacity).is_err() {
        return Err(invalid("Qwen3.5 dynamic decode capacity is invalid"));
    }
    Ok(capacity.div_ceil(abi::MIN_DECODE_SPLIT_TOKENS))
}

fn dynamic_cache_storage(
    ctx: &CudaContext,
    cache: Qwen35DynamicFp8KvCache<'_>,
) -> Result<(usize, CudaBuffer, CudaBuffer, CudaBuffer, CudaBuffer)> {
    let shape = cache.key.shape().dims();
    let (capacity, scale_shape) = match shape {
        [capacity, QWEN35_ATTENTION_KV_HEADS, QWEN35_ATTENTION_HEAD_DIM] if *capacity > 0 => {
            (*capacity, vec![*capacity, QWEN35_ATTENTION_KV_HEADS])
        }
        [blocks, QWEN35_KV_CACHE_BLOCK_TOKENS, QWEN35_ATTENTION_KV_HEADS, QWEN35_ATTENTION_HEAD_DIM]
            if *blocks > 0 =>
        {
            let capacity = blocks
                .checked_mul(QWEN35_KV_CACHE_BLOCK_TOKENS)
                .ok_or_else(|| invalid("dynamic cache physical capacity overflow"))?;
            (
                capacity,
                vec![
                    *blocks,
                    QWEN35_KV_CACHE_BLOCK_TOKENS,
                    QWEN35_ATTENTION_KV_HEADS,
                ],
            )
        }
        _ => {
            return Err(invalid(
                "Qwen3.5 dynamic FP8 K/V caches must be [capacity,2,256] or [blocks,128,2,256]",
            ));
        }
    };
    if cache.value.shape().dims() != shape {
        return Err(invalid("Qwen3.5 dynamic FP8 K/V cache shapes differ"));
    }
    if i32::try_from(capacity).is_err() {
        return Err(invalid("dynamic cache capacity exceeds native range"));
    }
    let key = tensor_storage(ctx, cache.key, DType::F8E4M3, shape)?;
    let value = tensor_storage(ctx, cache.value, DType::F8E4M3, shape)?;
    let key_scales = tensor_storage(ctx, cache.key_scales, DType::F32, &scale_shape)?;
    let value_scales = tensor_storage(ctx, cache.value_scales, DType::F32, &scale_shape)?;
    validate_disjoint(&[], &[&key, &value, &key_scales, &value_scales])?;
    Ok((capacity, key, value, key_scales, value_scales))
}

/// Compute one FP32 absmax scale per token and KV head, quantize post-RoPE K
/// and projected V to E4M3, and append payloads plus scales to the cache.
pub fn qwen35_dynamic_kv_append(
    ctx: &CudaContext,
    tokens: usize,
    cache_offset: usize,
    key: &Tensor,
    value: &Tensor,
    cache: Qwen35DynamicFp8KvCache<'_>,
) -> Result<()> {
    if tokens == 0 || i32::try_from(tokens).is_err() {
        return Err(invalid("Qwen3.5 dynamic KV append token count is invalid"));
    }
    let (capacity, key_cache, value_cache, key_scales, value_scales) =
        dynamic_cache_storage(ctx, cache)?;
    let end = cache_offset
        .checked_add(tokens)
        .ok_or_else(|| invalid("Qwen3.5 dynamic KV append range overflow"))?;
    if end > capacity || i32::try_from(cache_offset).is_err() {
        return Err(invalid("Qwen3.5 dynamic KV append exceeds capacity"));
    }
    let input_shape = [tokens, QWEN35_ATTENTION_KV_HEADS, QWEN35_ATTENTION_HEAD_DIM];
    let key = tensor_storage(ctx, key, DType::BF16, &input_shape)?;
    let value = tensor_storage(ctx, value, DType::BF16, &input_shape)?;
    validate_disjoint(
        &[&key, &value],
        &[&key_cache, &value_cache, &key_scales, &value_scales],
    )?;
    let spec = abi::DynamicKvSpec {
        version: abi::DYNAMIC_KV_SPEC_VERSION,
        tokens: tokens as u32,
        cache_offset: cache_offset as u32,
        cache_capacity: capacity as u32,
    };
    let bindings = abi::DynamicKvBindings {
        key: key.ptr(),
        value: value.ptr(),
        key_cache: key_cache.ptr(),
        value_cache: value_cache.ptr(),
        key_scales: key_scales.ptr(),
        value_scales: value_scales.ptr(),
        stream: ctx.stream().handle(),
    };
    crate::workspace::validate_capture_target(ctx.device_id(), bindings.stream as usize)?;
    unsafe {
        status::check(abi::apxinf_qwen35_dynamic_kv_append(
            ctx.runtime(),
            &spec,
            &bindings,
        ))
    }
}

/// Split projected Q/gate, apply Q RMSNorm and RoPE in one kernel.
/// Intermediate normalization and rotation results retain BF16 rounding.
#[allow(clippy::too_many_arguments)]
pub fn qwen35_query_prepare(
    ctx: &CudaContext,
    tokens: usize,
    projected: &Tensor,
    norm_weight: &Tensor,
    positions: &Tensor,
    rope_theta: f32,
    query: &Tensor,
    gate: &Tensor,
) -> Result<()> {
    if tokens == 0 || i32::try_from(tokens).is_err() || !rope_theta.is_finite() || rope_theta <= 0.0
    {
        return Err(invalid("invalid fused query preparation parameters"));
    }
    let projected = tensor_storage(
        ctx,
        projected,
        DType::BF16,
        &[
            tokens,
            QWEN35_ATTENTION_Q_HEADS,
            2 * QWEN35_ATTENTION_HEAD_DIM,
        ],
    )?;
    let norm_weight = tensor_storage(ctx, norm_weight, DType::BF16, &[QWEN35_ATTENTION_HEAD_DIM])?;
    let positions = tensor_storage(ctx, positions, DType::I32, &[3, tokens])?;
    let shape = [tokens, QWEN35_ATTENTION_Q_HEADS, QWEN35_ATTENTION_HEAD_DIM];
    let query = tensor_storage(ctx, query, DType::BF16, &shape)?;
    let gate = tensor_storage(ctx, gate, DType::BF16, &shape)?;
    validate_disjoint(&[&projected, &norm_weight, &positions], &[&query, &gate])?;
    let spec = abi::QueryPrepareSpec {
        version: abi::QUERY_PREPARE_SPEC_VERSION,
        tokens: tokens as u32,
        rope_theta,
        rms_epsilon: QWEN35_ATTENTION_RMS_EPSILON,
    };
    let bindings = abi::QueryPrepareBindings {
        projected_query_gate: projected.ptr(),
        norm_weight: norm_weight.ptr(),
        positions: positions.ptr(),
        query: query.ptr(),
        gate: gate.ptr(),
        stream: ctx.stream().handle(),
    };
    crate::workspace::validate_capture_target(ctx.device_id(), bindings.stream as usize)?;
    unsafe {
        status::check(abi::apxinf_qwen35_query_prepare(
            ctx.runtime(),
            &spec,
            &bindings,
        ))
    }
}

/// Fused K-Norm -> RoPE -> online per-token-per-head FP8 cache write.
/// BF16 rounding after normalization and RoPE is preserved in registers.
#[allow(clippy::too_many_arguments)]
pub fn qwen35_dynamic_kv_prepare(
    ctx: &CudaContext,
    tokens: usize,
    cache_offset: usize,
    key: &Tensor,
    value: &Tensor,
    norm_weight: &Tensor,
    positions: &Tensor,
    rope_theta: f32,
    cache: Qwen35DynamicFp8KvCache<'_>,
) -> Result<()> {
    if tokens == 0 || i32::try_from(tokens).is_err() || !rope_theta.is_finite() || rope_theta <= 0.0
    {
        return Err(invalid("invalid fused KV preparation parameters"));
    }
    let (capacity, key_cache, value_cache, key_scales, value_scales) =
        dynamic_cache_storage(ctx, cache)?;
    if cache_offset
        .checked_add(tokens)
        .is_none_or(|end| end > capacity)
    {
        return Err(invalid("fused KV preparation exceeds cache capacity"));
    }
    let shape = [tokens, QWEN35_ATTENTION_KV_HEADS, QWEN35_ATTENTION_HEAD_DIM];
    let key = tensor_storage(ctx, key, DType::BF16, &shape)?;
    let value = tensor_storage(ctx, value, DType::BF16, &shape)?;
    let norm_weight = tensor_storage(ctx, norm_weight, DType::BF16, &[QWEN35_ATTENTION_HEAD_DIM])?;
    let positions = tensor_storage(ctx, positions, DType::I32, &[3, tokens])?;
    validate_disjoint(
        &[&key, &value, &norm_weight, &positions],
        &[&key_cache, &value_cache, &key_scales, &value_scales],
    )?;
    let spec = abi::DynamicPrepareSpec {
        kv: abi::DynamicKvSpec {
            version: abi::DYNAMIC_KV_SPEC_VERSION,
            tokens: tokens as u32,
            cache_offset: cache_offset as u32,
            cache_capacity: capacity as u32,
        },
        rope_theta,
        rms_epsilon: QWEN35_ATTENTION_RMS_EPSILON,
    };
    let bindings = abi::DynamicPrepareBindings {
        kv: abi::DynamicKvBindings {
            key: key.ptr(),
            value: value.ptr(),
            key_cache: key_cache.ptr(),
            value_cache: value_cache.ptr(),
            key_scales: key_scales.ptr(),
            value_scales: value_scales.ptr(),
            stream: ctx.stream().handle(),
        },
        norm_weight: norm_weight.ptr(),
        positions: positions.ptr(),
    };
    crate::workspace::validate_capture_target(ctx.device_id(), bindings.kv.stream as usize)?;
    unsafe {
        status::check(abi::apxinf_qwen35_dynamic_kv_prepare(
            ctx.runtime(),
            &spec,
            &bindings,
        ))
    }
}

/// Numerical contract for direct dynamic FP8 causal decode.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u32)]
pub enum Qwen35DecodeNumerics {
    #[default]
    Default = 0,
    /// Match each row's selected scalar decoder, including its split schedule.
    ScalarOrder = 1,
}

/// Decode 1..=4 causal query rows ending at `valid_tokens` directly from dynamic
/// E4M3 K/V without materializing a BF16 cache.
pub fn qwen35_dynamic_decode_attention(
    ctx: &CudaContext,
    valid_tokens: usize,
    query: &Tensor,
    cache: Qwen35DynamicFp8KvCache<'_>,
    scratch: Qwen35DynamicDecodeScratch<'_>,
    output: &Tensor,
) -> Result<()> {
    qwen35_dynamic_decode_attention_with_numerics(
        ctx, valid_tokens, query, None, cache, scratch, output, Qwen35DecodeNumerics::Default,
    )
}

/// Direct dynamic FP8 decode with sigmoid gate fused into split reduction.
/// The attention result rounds to BF16 before gating, as in separate ops.
#[allow(clippy::too_many_arguments)]
pub fn qwen35_dynamic_decode_attention_gated(
    ctx: &CudaContext,
    valid_tokens: usize,
    query: &Tensor,
    gate: &Tensor,
    cache: Qwen35DynamicFp8KvCache<'_>,
    scratch: Qwen35DynamicDecodeScratch<'_>,
    output: &Tensor,
) -> Result<()> {
    qwen35_dynamic_decode_attention_with_numerics(
        ctx, valid_tokens, query, Some(gate), cache, scratch, output, Qwen35DecodeNumerics::Default,
    )
}

/// Direct dynamic attention with an explicit numerical contract. ScalarOrder
/// preserves scalar query-row arithmetic; grouping and boundary selection are
/// private native implementation details. Scratch remains [rows*16,max_splits].
#[allow(clippy::too_many_arguments)]
pub fn qwen35_dynamic_decode_attention_with_numerics(
    ctx: &CudaContext,
    valid_tokens: usize,
    query: &Tensor,
    gate: Option<&Tensor>,
    cache: Qwen35DynamicFp8KvCache<'_>,
    scratch: Qwen35DynamicDecodeScratch<'_>,
    output: &Tensor,
    numerics: Qwen35DecodeNumerics,
) -> Result<()> {
    let (capacity, key_cache, value_cache, key_scales, value_scales) =
        dynamic_cache_storage(ctx, cache)?;
    if valid_tokens == 0 || valid_tokens > capacity || i32::try_from(valid_tokens).is_err() {
        return Err(invalid("Qwen3.5 dynamic decode valid length is invalid"));
    }
    let rows = query.shape().dims().first().copied().unwrap_or(0);
    if rows == 0 || rows > abi::DYNAMIC_DECODE_MAX_ROWS || rows > valid_tokens {
        return Err(invalid("Qwen3.5 dynamic decode row count is invalid"));
    }
    let query_shape = [rows, QWEN35_ATTENTION_Q_HEADS, QWEN35_ATTENTION_HEAD_DIM];
    let query = tensor_storage(ctx, query, DType::BF16, &query_shape)?;
    let output = tensor_storage(ctx, output, DType::BF16, &query_shape)?;
    let gate = gate
        .map(|g| tensor_storage(ctx, g, DType::BF16, &query_shape))
        .transpose()?;

    let partial_shape = scratch.partial_max.shape().dims();
    if partial_shape.len() != 2
        || partial_shape[0] != rows * QWEN35_ATTENTION_Q_HEADS
        || partial_shape[1] == 0
        || scratch.partial_sum.shape().dims() != partial_shape
    {
        return Err(invalid(
            "Qwen3.5 dynamic decode partial statistics must match [rows*16,max_splits]",
        ));
    }
    let max_splits = partial_shape[1];
    if qwen35_dynamic_decode_max_splits(capacity)? > max_splits
        || i32::try_from(max_splits).is_err()
    {
        return Err(invalid(
            "Qwen3.5 dynamic decode workspace does not cover cache capacity",
        ));
    }
    let partial_max = tensor_storage(ctx, scratch.partial_max, DType::F32, partial_shape)?;
    let partial_sum = tensor_storage(ctx, scratch.partial_sum, DType::F32, partial_shape)?;
    let partial_output = tensor_storage(
        ctx,
        scratch.partial_output,
        DType::F32,
        &[
            rows * QWEN35_ATTENTION_Q_HEADS,
            max_splits,
            QWEN35_ATTENTION_HEAD_DIM,
        ],
    )?;
    validate_disjoint(
        &[&query, &key_cache, &value_cache, &key_scales, &value_scales],
        &[&partial_max, &partial_sum, &partial_output, &output],
    )?;
    if let Some(gate) = &gate {
        validate_disjoint(
            &[gate],
            &[&partial_max, &partial_sum, &partial_output, &output],
        )?;
    }
    let spec = abi::DynamicDecodeSpec {
        version: abi::DYNAMIC_DECODE_SPEC_VERSION,
        valid_tokens: valid_tokens as u32,
        cache_capacity: capacity as u32,
        max_splits: max_splits as u32,
        rows: rows as u32,
        numerics: numerics as u32,
    };
    let bindings = abi::DynamicDecodeBindings {
        query: query.ptr(),
        key_cache: key_cache.ptr(),
        value_cache: value_cache.ptr(),
        key_scales: key_scales.ptr(),
        value_scales: value_scales.ptr(),
        partial_max: partial_max.ptr(),
        partial_sum: partial_sum.ptr(),
        partial_output: partial_output.ptr(),
        gate: gate
            .as_ref()
            .map_or(std::ptr::null(), |g| g.ptr().cast_const()),
        output: output.ptr(),
        stream: ctx.stream().handle(),
    };
    crate::workspace::validate_capture_target(ctx.device_id(), bindings.stream as usize)?;
    unsafe {
        status::check(abi::apxinf_qwen35_dynamic_decode_attention(
            ctx.runtime(),
            &spec,
            &bindings,
        ))
    }
}

#[derive(Clone, Copy)]
pub struct Qwen35Fp16KvCache<'a> {
    pub key: &'a Tensor,
    pub value: &'a Tensor,
}

/// Prepared device words for stream-ordered four-row KV append and attention.
/// Reuse serially; positions must be contiguous and lie within the cache.
#[derive(Clone)]
pub struct Qwen35Fp16AppendState {
    storage: std::rc::Rc<CudaBuffer>,
    device: usize,
    capacity: usize,
}
impl Qwen35Fp16AppendState {
    /// Unsupported devices return None and retain the existing eager path.
    pub fn new(ctx: &CudaContext, capacity: usize) -> Result<Option<Self>> {
        if capacity < 4 || i32::try_from(capacity).is_err() {
            return Err(invalid("FP16 append capacity must be >=4 and fit i32"));
        }
        let mut supported = 0;
        unsafe {
            status::check(abi::apxinf_qwen35_f16_append_supported(
                ctx.device_id() as i32,
                &mut supported,
            ))?;
        }
        if supported == 0 {
            return Ok(None);
        }
        Ok(Some(Self {
            storage: std::rc::Rc::new(CudaBuffer::alloc(8, ctx.device_id()).map_err(Error::Cuda)?),
            device: ctx.device_id(),
            capacity,
        }))
    }
}

/// Append already-normalized/rotated four-row FP16 K and projected V, then
/// perform causal attention. Positions are contiguous I32[4]; all cache,
/// output and partial storage is writable and disjoint from read-only inputs.
pub struct Qwen35Fp16AppendArgs<'a> {
    pub query: &'a Tensor,
    pub gate: Option<&'a Tensor>,
    pub key: &'a Tensor,
    pub value: &'a Tensor,
    pub positions: &'a Tensor,
    pub cache: Qwen35Fp16KvCache<'a>,
    pub scratch: Qwen35DynamicDecodeScratch<'a>,
    pub output: &'a Tensor,
    pub state: &'a Qwen35Fp16AppendState,
}
struct F16Append<'a> {
    key: &'a Tensor,
    value: &'a Tensor,
    positions: &'a Tensor,
    state: &'a Qwen35Fp16AppendState,
}
pub fn qwen35_decode_attention_append(
    ctx: &CudaContext,
    args: Qwen35Fp16AppendArgs<'_>,
) -> Result<()> {
    let Qwen35Fp16AppendArgs {
        query,
        gate,
        key,
        value,
        positions,
        cache,
        scratch,
        output,
        state,
    } = args;
    let append = F16Append {
        key,
        value,
        positions,
        state,
    };
    f16_decode_attention_impl(
        ctx,
        state.capacity,
        query,
        gate,
        cache,
        None,
        scratch,
        output,
        Some(append),
    )
}

/// Fused FP16-cache causal attention for 1..=4 rows. Shares the FP8 core's
/// prefetch/GQA/split-softmax schedule. Optional runtime metadata is Q1-only;
/// callers retain all input/workspace/metadata storage through stream completion.
#[allow(clippy::too_many_arguments)]
pub fn qwen35_decode_attention(
    ctx: &CudaContext,
    valid_tokens: usize,
    query: &Tensor,
    gate: Option<&Tensor>,
    cache: Qwen35Fp16KvCache<'_>,
    decode_meta: Option<&super::KvCacheDecodeMeta>,
    scratch: Qwen35DynamicDecodeScratch<'_>,
    output: &Tensor,
) -> Result<()> {
    f16_decode_attention_impl(
        ctx,
        valid_tokens,
        query,
        gate,
        cache,
        decode_meta,
        scratch,
        output,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
fn f16_decode_attention_impl(
    ctx: &CudaContext,
    valid_tokens: usize,
    query: &Tensor,
    gate: Option<&Tensor>,
    cache: Qwen35Fp16KvCache<'_>,
    decode_meta: Option<&super::KvCacheDecodeMeta>,
    scratch: Qwen35DynamicDecodeScratch<'_>,
    output: &Tensor,
    append: Option<F16Append<'_>>,
) -> Result<()> {
    let shape = cache.key.shape().dims();
    let capacity = match shape {
        [c, 2, 256] if *c > 0 => *c,
        [b, 128, 2, 256] if *b > 0 => b
            .checked_mul(128)
            .ok_or_else(|| invalid("FP16 cache capacity overflow"))?,
        _ => {
            return Err(invalid(
                "FP16 fused cache must be [capacity,2,256] or [blocks,128,2,256]",
            ))
        }
    };
    let key_cache = tensor_storage(ctx, cache.key, DType::F16, shape)?;
    let value_cache = tensor_storage(ctx, cache.value, DType::F16, shape)?;
    if key_cache.ptr() as usize % 16 != 0 || value_cache.ptr() as usize % 16 != 0 {
        return Err(invalid("FP16 fused cache requires 16-byte alignment"));
    }
    let meta = if let Some(a) = &append {
        if a.state.capacity != capacity || a.state.device != ctx.device_id() {
            return Err(invalid(
                "FP16 append state device/capacity differs from cache",
            ));
        }
        Some(a.state.storage.ptr().cast_const().cast::<i32>())
    } else {
        decode_meta.map(|m| m.binding(ctx, capacity)).transpose()?
    };
    if valid_tokens == 0 || valid_tokens > capacity || i32::try_from(valid_tokens).is_err() {
        return Err(invalid("Qwen3.5 dynamic decode valid length is invalid"));
    }
    let rows = query.shape().dims().first().copied().unwrap_or(0);
    if rows == 0 || rows > abi::DYNAMIC_DECODE_MAX_ROWS || rows > valid_tokens {
        return Err(invalid("Qwen3.5 dynamic decode row count is invalid"));
    }
    if meta.is_some() && rows != 1 && append.is_none() {
        return Err(invalid("runtime metadata requires one FP16 query row"));
    }
    let query_shape = [rows, QWEN35_ATTENTION_Q_HEADS, QWEN35_ATTENTION_HEAD_DIM];
    let query = tensor_storage(ctx, query, DType::F16, &query_shape)?;
    let output = tensor_storage(ctx, output, DType::F16, &query_shape)?;
    let gate = gate
        .map(|g| tensor_storage(ctx, g, DType::F16, &query_shape))
        .transpose()?;

    let partial_shape = scratch.partial_max.shape().dims();
    if partial_shape.len() != 2
        || partial_shape[0] != rows * QWEN35_ATTENTION_Q_HEADS
        || partial_shape[1] == 0
        || scratch.partial_sum.shape().dims() != partial_shape
    {
        return Err(invalid(
            "Qwen3.5 dynamic decode partial statistics must match [rows*16,max_splits]",
        ));
    }
    let max_splits = partial_shape[1];
    if qwen35_dynamic_decode_max_splits(capacity)? > max_splits
        || i32::try_from(max_splits).is_err()
    {
        return Err(invalid(
            "Qwen3.5 dynamic decode workspace does not cover cache capacity",
        ));
    }
    let partial_max = tensor_storage(ctx, scratch.partial_max, DType::F32, partial_shape)?;
    let partial_sum = tensor_storage(ctx, scratch.partial_sum, DType::F32, partial_shape)?;
    let partial_output = tensor_storage(
        ctx,
        scratch.partial_output,
        DType::F32,
        &[
            rows * QWEN35_ATTENTION_Q_HEADS,
            max_splits,
            QWEN35_ATTENTION_HEAD_DIM,
        ],
    )?;
    validate_disjoint(
        &[&query, &key_cache, &value_cache],
        &[&partial_max, &partial_sum, &partial_output, &output],
    )?;
    if let Some(gate) = &gate {
        validate_disjoint(
            &[gate],
            &[&partial_max, &partial_sum, &partial_output, &output],
        )?;
    }
    let spec = abi::DynamicDecodeSpec {
        version: abi::DYNAMIC_DECODE_SPEC_VERSION,
        valid_tokens: if meta.is_some() {
            capacity as u32
        } else {
            valid_tokens as u32
        },
        cache_capacity: capacity as u32,
        max_splits: max_splits as u32,
        rows: rows as u32,
        numerics: Qwen35DecodeNumerics::Default as u32,
    };
    let bindings = abi::F16DecodeBindings {
        base: abi::DynamicDecodeBindings {
            query: query.ptr(),
            key_cache: key_cache.ptr(),
            value_cache: value_cache.ptr(),
            key_scales: std::ptr::null(),
            value_scales: std::ptr::null(),
            partial_max: partial_max.ptr(),
            partial_sum: partial_sum.ptr(),
            partial_output: partial_output.ptr(),
            gate: gate
                .as_ref()
                .map_or(std::ptr::null(), |g| g.ptr().cast_const()),
            output: output.ptr(),
            stream: ctx.stream().handle(),
        },
        decode_meta: meta.unwrap_or(std::ptr::null()),
    };
    crate::workspace::validate_capture_target(ctx.device_id(), bindings.base.stream as usize)?;
    if let Some(a) = append {
        if rows != 4 {
            return Err(invalid("FP16 append/decode requires four rows"));
        }
        let key = tensor_storage(ctx, a.key, DType::F16, &[4, 2, 256])?;
        let value = tensor_storage(ctx, a.value, DType::F16, &[4, 2, 256])?;
        let positions = tensor_storage(ctx, a.positions, DType::I32, &[4])?;
        let writable = [
            &key_cache,
            &value_cache,
            &partial_max,
            &partial_sum,
            &partial_output,
            &output,
            a.state.storage.as_ref(),
        ];
        validate_disjoint(&[&query, &key, &value, &positions], &writable)?;
        if let Some(g) = &gate {
            validate_disjoint(&[g], &writable)?;
        }
        if crate::workspace::is_capturing() {
            let mut retained = vec![
                query.clone(),
                key.clone(),
                value.clone(),
                positions.clone(),
                key_cache.clone(),
                value_cache.clone(),
                partial_max.clone(),
                partial_sum.clone(),
                partial_output.clone(),
                output.clone(),
                a.state.storage.as_ref().clone(),
            ];
            if let Some(g) = &gate {
                retained.push(g.clone());
            }
            crate::workspace::retain_resource(&std::rc::Rc::new(retained));
        }
        let args = abi::F16AppendDecodeBindings {
            decode: bindings,
            key: key.ptr(),
            value: value.ptr(),
            positions: positions.ptr().cast_const().cast(),
        };
        return unsafe {
            status::check(abi::apxinf_qwen35_f16_append_decode_attention(
                ctx.runtime(),
                &spec,
                &args,
            ))
        };
    }
    unsafe {
        status::check(abi::apxinf_qwen35_f16_decode_attention(
            ctx.runtime(),
            &spec,
            &bindings,
        ))
    }
}

/// Expand the valid dynamic FP8 prefix into BF16 buffers for prefill FA2.
pub fn qwen35_dynamic_kv_dequant(
    ctx: &CudaContext,
    valid_tokens: usize,
    cache: Qwen35DynamicFp8KvCache<'_>,
    key: &Tensor,
    value: &Tensor,
) -> Result<()> {
    let (capacity, key_cache, value_cache, key_scales, value_scales) =
        dynamic_cache_storage(ctx, cache)?;
    if valid_tokens == 0
        || valid_tokens > capacity
        || valid_tokens
            .checked_mul(QWEN35_ATTENTION_KV_WIDTH)
            .is_none_or(|n| i32::try_from(n).is_err())
    {
        return Err(invalid("Qwen3.5 dynamic dequant valid length is invalid"));
    }
    let output_shape = [
        1,
        valid_tokens,
        QWEN35_ATTENTION_KV_HEADS,
        QWEN35_ATTENTION_HEAD_DIM,
    ];
    let key = tensor_storage(ctx, key, DType::BF16, &output_shape)?;
    let value = tensor_storage(ctx, value, DType::BF16, &output_shape)?;
    validate_disjoint(
        &[&key_cache, &value_cache, &key_scales, &value_scales],
        &[&key, &value],
    )?;
    let spec = abi::DynamicDequantSpec {
        version: abi::DYNAMIC_KV_SPEC_VERSION,
        valid_tokens: valid_tokens as u32,
        cache_capacity: capacity as u32,
    };
    let bindings = abi::DynamicDequantBindings {
        key_cache: key_cache.ptr(),
        value_cache: value_cache.ptr(),
        key_scales: key_scales.ptr(),
        value_scales: value_scales.ptr(),
        key: key.ptr(),
        value: value.ptr(),
        stream: ctx.stream().handle(),
    };
    crate::workspace::validate_capture_target(ctx.device_id(), bindings.stream as usize)?;
    unsafe {
        status::check(abi::apxinf_qwen35_dynamic_kv_dequant(
            ctx.runtime(),
            &spec,
            &bindings,
        ))
    }
}

/// The Thor SM101 build provides the D256 suffix FMHA kernel.
pub const QWEN35_SUFFIX_FMHA_AVAILABLE: bool = cfg!(apxinf_qwen35_suffix_fmha);

/// Evaluate exact-live BF16 suffix-causal attention with scale 1/sqrt(256).
/// No online tuning or workspace allocation. The caller applies the output
/// gate after this operation materializes its BF16 result.
#[cfg(apxinf_qwen35_suffix_fmha)]
pub fn qwen35_suffix_fmha(
    ctx: &CudaContext,
    query: &Tensor,
    key: &Tensor,
    value: &Tensor,
    output: &mut Tensor,
) -> Result<()> {
    let dtype = query.dtype();
    if !matches!(dtype, DType::BF16 | DType::F16) {
        return Err(invalid("suffix FMHA requires BF16 or FP16"));
    }
    let query_tokens = query.shape().dims().get(1).copied().unwrap_or(0);
    let key_tokens = key.shape().dims().get(1).copied().unwrap_or(0);
    if query_tokens <= 4
        || key_tokens < query_tokens
        || key_tokens > 262_144
    {
        return Err(invalid("unsupported Qwen3.5 suffix FMHA shape"));
    }
    let query_shape = [
        1,
        query_tokens,
        QWEN35_ATTENTION_Q_HEADS,
        QWEN35_ATTENTION_HEAD_DIM,
    ];
    let key_shape = [
        1,
        key_tokens,
        QWEN35_ATTENTION_KV_HEADS,
        QWEN35_ATTENTION_HEAD_DIM,
    ];
    let query = tensor_storage(ctx, query, dtype, &query_shape)?;
    let key = tensor_storage(ctx, key, dtype, &key_shape)?;
    let value = tensor_storage(ctx, value, dtype, &key_shape)?;
    let output = tensor_storage(ctx, output, dtype, &query_shape)?;
    validate_disjoint(&[&query, &key, &value], &[&output])?;
    let spec = abi::SuffixFmhaSpec {
        version: abi::SUFFIX_FMHA_SPEC_VERSION,
        query_tokens: query_tokens as u32,
        key_tokens: key_tokens as u32,
    };
    let bindings = abi::SuffixFmhaBindings {
        query: query.ptr(),
        key: key.ptr(),
        value: value.ptr(),
        output: output.ptr(),
        stream: ctx.stream().handle(),
    };
    crate::workspace::validate_capture_target(ctx.device_id(), bindings.stream as usize)?;
    unsafe {
        status::check(if dtype == DType::F16 {
            abi::apxinf_qwen35_suffix_fmha_f16(ctx.runtime(), &spec, &bindings)
        } else {
            abi::apxinf_qwen35_suffix_fmha(ctx.runtime(), &spec, &bindings)
        })
    }
}

#[cfg(not(apxinf_qwen35_suffix_fmha))]
pub fn qwen35_suffix_fmha(
    _ctx: &CudaContext,
    _query: &Tensor,
    _key: &Tensor,
    _value: &Tensor,
    _output: &mut Tensor,
) -> Result<()> {
    Err(invalid(
        "Qwen3.5 suffix FMHA was not compiled for this target",
    ))
}

/// Single-row FP16 attention preparation. The cache offset is independent of
/// the RoPE position, which may be compressed after a multimodal prefix.
#[allow(clippy::too_many_arguments)]
pub fn qwen35_prepare_text_decode_f16(
    ctx: &CudaContext,
    qg: &Tensor,
    key: &Tensor,
    value: &Tensor,
    q_weight: &Tensor,
    k_weight: &Tensor,
    position: i32,
    query: &Tensor,
    gate: &Tensor,
    cache: Qwen35Fp16KvCache<'_>,
    offset: usize,
    theta: f32,
) -> Result<()> {
    let shape = cache.key.shape().dims();
    let capacity = match shape {
        [blocks, 128, 2, 256] => blocks.checked_mul(128),
        [tokens, 2, 256] => Some(*tokens),
        _ => None,
    }
    .ok_or_else(|| invalid("invalid FP16 decode cache shape"))?;
    if position < 0 || offset >= capacity || !theta.is_finite() || theta <= 0.0 {
        return Err(invalid("invalid FP16 decode position, offset or theta"));
    }
    let qg = tensor_storage(ctx, qg, DType::F16, &[1, 8192])?;
    let k = tensor_storage(ctx, key, DType::F16, &[1, 512])?;
    let v = tensor_storage(ctx, value, DType::F16, &[1, 512])?;
    let qw = tensor_storage(ctx, q_weight, DType::F16, &[256])?;
    let kw = tensor_storage(ctx, k_weight, DType::F16, &[256])?;
    let q = tensor_storage(ctx, query, DType::F16, &[1, 16, 256])?;
    let g = tensor_storage(ctx, gate, DType::F16, &[1, 16, 256])?;
    let kc = tensor_storage(ctx, cache.key, DType::F16, shape)?;
    let vc = tensor_storage(ctx, cache.value, DType::F16, shape)?;
    let inputs = [&qg, &k, &v, &qw, &kw];
    let outputs = [&q, &g, &kc, &vc];
    validate_disjoint(&inputs, &outputs)?;
    if crate::workspace::is_measurement() {
        return Ok(());
    }
    let stream = ctx.stream().handle();
    crate::workspace::validate_capture_target(ctx.device_id(), stream as usize)?;
    if crate::workspace::is_capturing() {
        for buffer in inputs.into_iter().chain(outputs) {
            crate::workspace::retain_buffer(buffer);
        }
    }
    unsafe {
        crate::ffi::check_cuda(abi::apxinf_qwen35_prepare_text_decode_scalar_f16(
            qg.ptr(), k.ptr(), v.ptr(), qw.ptr(), kw.ptr(), position,
            q.ptr(), g.ptr(), kc.ptr(), vc.ptr(), offset,
            QWEN35_ATTENTION_RMS_EPSILON, theta, stream,
        ))
        .map_err(Error::Cuda)
    }
}

fn validate_disjoint(inputs: &[&CudaBuffer], outputs: &[&CudaBuffer]) -> Result<()> {
    for (i, output) in outputs.iter().enumerate() {
        if inputs.iter().any(|input| storage_overlaps(input, output))
            || outputs[..i]
                .iter()
                .any(|other| storage_overlaps(other, output))
        {
            return Err(invalid("Qwen3.5 attention writable buffers overlap"));
        }
    }
    Ok(())
}

fn storage_overlaps(left: &CudaBuffer, right: &CudaBuffer) -> bool {
    let left_start = left.ptr() as usize;
    let right_start = right.ptr() as usize;
    let left_end = left_start.saturating_add(left.len());
    let right_end = right_start.saturating_add(right.len());
    left_start < right_end && right_start < left_end
}

/// CPU oracle input.  Shapes are the flattened equivalents of the CUDA API.
pub struct Qwen35AttentionReferenceArgs<'a> {
    pub tokens: usize,
    pub cache_offset: usize,
    pub cache_capacity: usize,
    pub projected_query_gate: &'a [f32],
    pub projected_key: &'a [f32],
    pub projected_value: &'a [f32],
    pub query_norm: &'a [f32],
    pub key_norm: &'a [f32],
    pub positions: &'a [i32],
    pub key_cache: &'a mut [u8],
    pub value_cache: &'a mut [u8],
    pub scales: Qwen35KvCacheScales,
    pub rope_theta: f32,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Qwen35AttentionReferenceOutput {
    pub query: Vec<f32>,
    pub gate: Vec<f32>,
    pub output: Vec<f32>,
}

/// Exact scalar oracle for normalization, interleaved partial mRoPE, static
/// E4M3 cache update, grouped-query causal attention, and sigmoid output gate.
pub fn qwen35_attention_reference(
    args: Qwen35AttentionReferenceArgs<'_>,
) -> Result<Qwen35AttentionReferenceOutput> {
    validate_reference(&args)?;
    args.scales.validate()?;
    let (key_scale, value_scale) = (args.scales.key, args.scales.value);
    let attention_elements = args.tokens * QWEN35_ATTENTION_Q_HEADS * QWEN35_ATTENTION_HEAD_DIM;
    let mut query = vec![0.0f32; attention_elements];
    let mut gate = vec![0.0f32; attention_elements];

    for token in 0..args.tokens {
        for head in 0..QWEN35_ATTENTION_Q_HEADS {
            let source =
                (token * QWEN35_ATTENTION_Q_HEADS + head) * (2 * QWEN35_ATTENTION_HEAD_DIM);
            let destination = (token * QWEN35_ATTENTION_Q_HEADS + head) * QWEN35_ATTENTION_HEAD_DIM;
            normalize_zero_centered(
                &args.projected_query_gate[source..source + QWEN35_ATTENTION_HEAD_DIM],
                args.query_norm,
                &mut query[destination..destination + QWEN35_ATTENTION_HEAD_DIM],
            );
            gate[destination..destination + QWEN35_ATTENTION_HEAD_DIM].copy_from_slice(
                &args.projected_query_gate
                    [source + QWEN35_ATTENTION_HEAD_DIM..source + 2 * QWEN35_ATTENTION_HEAD_DIM],
            );
            apply_mrope(
                &mut query[destination..destination + QWEN35_ATTENTION_HEAD_DIM],
                args.positions,
                args.tokens,
                token,
                args.rope_theta,
            );
        }
        for head in 0..QWEN35_ATTENTION_KV_HEADS {
            let source = (token * QWEN35_ATTENTION_KV_HEADS + head) * QWEN35_ATTENTION_HEAD_DIM;
            let cache = ((args.cache_offset + token) * QWEN35_ATTENTION_KV_HEADS + head)
                * QWEN35_ATTENTION_HEAD_DIM;
            let mut normalized = vec![0.0f32; QWEN35_ATTENTION_HEAD_DIM];
            normalize_zero_centered(
                &args.projected_key[source..source + QWEN35_ATTENTION_HEAD_DIM],
                args.key_norm,
                &mut normalized,
            );
            apply_mrope(
                &mut normalized,
                args.positions,
                args.tokens,
                token,
                args.rope_theta,
            );
            for dim in 0..QWEN35_ATTENTION_HEAD_DIM {
                args.key_cache[cache + dim] = encode_cache_element(normalized[dim] / key_scale);
                args.value_cache[cache + dim] =
                    encode_cache_element(args.projected_value[source + dim] / value_scale);
            }
        }
    }

    let mut output = vec![0.0f32; attention_elements];
    for token in 0..args.tokens {
        for q_head in 0..QWEN35_ATTENTION_Q_HEADS {
            let q_base = (token * QWEN35_ATTENTION_Q_HEADS + q_head) * QWEN35_ATTENTION_HEAD_DIM;
            let kv_head = q_head / (QWEN35_ATTENTION_Q_HEADS / QWEN35_ATTENTION_KV_HEADS);
            let length = args.cache_offset + token + 1;
            let mut scores = Vec::with_capacity(length);
            for position in 0..length {
                let cache =
                    (position * QWEN35_ATTENTION_KV_HEADS + kv_head) * QWEN35_ATTENTION_HEAD_DIM;
                let dot = (0..QWEN35_ATTENTION_HEAD_DIM)
                    .map(|dim| {
                        query[q_base + dim]
                            * decode_cache_element(args.key_cache[cache + dim])
                            * key_scale
                    })
                    .sum::<f32>();
                scores.push(dot / (QWEN35_ATTENTION_HEAD_DIM as f32).sqrt());
            }
            let maximum = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let denominator = scores
                .iter()
                .map(|score| (*score - maximum).exp())
                .sum::<f32>();
            for dim in 0..QWEN35_ATTENTION_HEAD_DIM {
                let attended = scores
                    .iter()
                    .enumerate()
                    .map(|(position, score)| {
                        let cache = (position * QWEN35_ATTENTION_KV_HEADS + kv_head)
                            * QWEN35_ATTENTION_HEAD_DIM;
                        ((*score - maximum).exp() / denominator)
                            * decode_cache_element(args.value_cache[cache + dim])
                            * value_scale
                    })
                    .sum::<f32>();
                output[q_base + dim] = round_bf16(attended * sigmoid(gate[q_base + dim]));
            }
        }
    }

    Ok(Qwen35AttentionReferenceOutput {
        query,
        gate,
        output,
    })
}

fn validate_reference(args: &Qwen35AttentionReferenceArgs<'_>) -> Result<()> {
    if args.tokens == 0
        || args.cache_capacity == 0
        || args
            .cache_offset
            .checked_add(args.tokens)
            .filter(|end| *end <= args.cache_capacity)
            .is_none()
        || !args.rope_theta.is_finite()
        || args.rope_theta <= 0.0
    {
        return Err(invalid("invalid Qwen3.5 attention reference geometry"));
    }
    args.scales.validate()?;
    let expected = [
        (
            args.projected_query_gate.len(),
            args.tokens * QWEN35_ATTENTION_Q_PROJECTION_WIDTH,
        ),
        (
            args.projected_key.len(),
            args.tokens * QWEN35_ATTENTION_KV_WIDTH,
        ),
        (
            args.projected_value.len(),
            args.tokens * QWEN35_ATTENTION_KV_WIDTH,
        ),
        (args.query_norm.len(), QWEN35_ATTENTION_HEAD_DIM),
        (args.key_norm.len(), QWEN35_ATTENTION_HEAD_DIM),
        (args.positions.len(), 3 * args.tokens),
        (
            args.key_cache.len(),
            args.cache_capacity * QWEN35_ATTENTION_KV_WIDTH,
        ),
        (
            args.value_cache.len(),
            args.cache_capacity * QWEN35_ATTENTION_KV_WIDTH,
        ),
    ];
    if expected.iter().any(|(actual, wanted)| actual != wanted) {
        return Err(invalid("Qwen3.5 attention reference shape mismatch"));
    }
    if args
        .projected_query_gate
        .iter()
        .chain(args.projected_key)
        .chain(args.projected_value)
        .chain(args.query_norm)
        .chain(args.key_norm)
        .any(|value| !value.is_finite())
    {
        return Err(invalid(
            "Qwen3.5 attention reference requires finite inputs",
        ));
    }
    Ok(())
}

fn normalize_zero_centered(input: &[f32], weight: &[f32], output: &mut [f32]) {
    let variance =
        input.iter().map(|value| value * value).sum::<f32>() / QWEN35_ATTENTION_HEAD_DIM as f32;
    let scale = (variance + QWEN35_ATTENTION_RMS_EPSILON).sqrt().recip();
    for ((output, input), weight) in output.iter_mut().zip(input).zip(weight) {
        *output = round_bf16(*input * scale * (1.0 + *weight));
    }
}

fn apply_mrope(data: &mut [f32], positions: &[i32], tokens: usize, token: usize, theta: f32) {
    let original = data[..QWEN35_ATTENTION_ROTARY_DIM].to_vec();
    let pairs = QWEN35_ATTENTION_ROTARY_DIM / 2;
    for pair in 0..pairs {
        let channel = pair % 3;
        let position = positions[channel * tokens + token] as f32;
        let frequency = theta.powf(-2.0 * pair as f32 / QWEN35_ATTENTION_ROTARY_DIM as f32);
        let (sine, cosine) = (position * frequency).sin_cos();
        let low = original[pair];
        let high = original[pairs + pair];
        data[pair] = round_bf16(low * cosine - high * sine);
        data[pairs + pair] = round_bf16(high * cosine + low * sine);
    }
}

fn sigmoid(value: f32) -> f32 {
    1.0 / (1.0 + (-value).exp())
}

fn round_bf16(value: f32) -> f32 {
    let bits = value.to_bits();
    let rounded = bits.wrapping_add(0x7fff + ((bits >> 16) & 1)) & 0xffff_0000;
    f32::from_bits(rounded)
}

/// Decode the CUDA-compatible finite E4M3 byte representation.
pub fn decode_cache_element(code: u8) -> f32 {
    let sign = if code & 0x80 == 0 { 1.0 } else { -1.0 };
    let magnitude = code & 0x7f;
    let exponent = (magnitude >> 3) & 0x0f;
    let mantissa = magnitude & 0x07;
    if exponent == 0 {
        sign * mantissa as f32 * 2.0f32.powi(-9)
    } else if exponent == 0x0f && mantissa == 0x07 {
        f32::NAN
    } else {
        sign * (1.0 + mantissa as f32 / 8.0) * 2.0f32.powi(exponent as i32 - 7)
    }
}

/// Round to nearest finite E4M3, ties to an even code, with saturation.
pub fn encode_cache_element(value: f32) -> u8 {
    if value.is_nan() {
        return 0x7f;
    }
    let sign = if value.is_sign_negative() { 0x80 } else { 0 };
    let magnitude = value.abs().min(FP8_E4M3_MAX_FINITE);
    let mut best_code = 0u8;
    let mut best_error = f32::INFINITY;
    for code in 0u8..=0x7e {
        let error = (decode_cache_element(code) - magnitude).abs();
        if error < best_error || (error == best_error && code & 1 == 0 && best_code & 1 != 0) {
            best_error = error;
            best_code = code;
        }
    }
    sign | best_code
}

#[cfg(test)]
mod tests {
    use super::*;

    fn reference_fixture(tokens: usize, capacity: usize) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        let query = (0..tokens * QWEN35_ATTENTION_Q_PROJECTION_WIDTH)
            .map(|index| ((index % 97) as f32 - 48.0) / 29.0)
            .collect();
        let key = (0..tokens * QWEN35_ATTENTION_KV_WIDTH)
            .map(|index| ((index % 53) as f32 - 26.0) / 17.0)
            .collect();
        let value = (0..tokens * QWEN35_ATTENTION_KV_WIDTH)
            .map(|index| ((index % 41) as f32 - 20.0) / 13.0)
            .collect();
        assert!(capacity >= tokens);
        (query, key, value)
    }

    #[test]
    fn e4m3_contract_has_cuda_range_and_ties_to_even() {
        assert_eq!(decode_cache_element(0x38), 1.0);
        assert_eq!(decode_cache_element(0x7e), 448.0);
        assert_eq!(encode_cache_element(1.0), 0x38);
        assert_eq!(encode_cache_element(1000.0), 0x7e);
        assert_eq!(encode_cache_element(-1000.0), 0xfe);
        // Midpoint between 1.0 (0x38, even) and 1.125 (0x39, odd).
        assert_eq!(encode_cache_element(1.0625), 0x38);
    }

    #[test]
    fn loader_converted_dequant_scale_is_used_directly() {
        let scales = Qwen35KvCacheScales {
            key: 0.5,
            value: 0.25,
        };
        assert_eq!((scales.key, scales.value), (0.5, 0.25));
        assert_eq!(
            decode_cache_element(encode_cache_element(2.0 / 0.5)) * 0.5,
            2.0
        );
    }

    #[test]
    fn reference_prefill_and_decode_have_identical_cache_semantics() {
        let tokens = 2;
        let capacity = 3;
        let (query, key, value) = reference_fixture(tokens, capacity);
        let norm = vec![0.0; QWEN35_ATTENTION_HEAD_DIM];
        let positions = vec![0, 1, 0, 1, 0, 1];
        let scales = Qwen35KvCacheScales {
            key: 8.0 / FP8_E4M3_MAX_FINITE,
            value: 8.0 / FP8_E4M3_MAX_FINITE,
        };
        let mut prefill_k = vec![0; capacity * QWEN35_ATTENTION_KV_WIDTH];
        let mut prefill_v = prefill_k.clone();
        let prefill = qwen35_attention_reference(Qwen35AttentionReferenceArgs {
            tokens,
            cache_offset: 0,
            cache_capacity: capacity,
            projected_query_gate: &query,
            projected_key: &key,
            projected_value: &value,
            query_norm: &norm,
            key_norm: &norm,
            positions: &positions,
            key_cache: &mut prefill_k,
            value_cache: &mut prefill_v,
            scales,
            rope_theta: 10_000_000.0,
        })
        .unwrap();

        let mut decode_k = vec![0; capacity * QWEN35_ATTENTION_KV_WIDTH];
        let mut decode_v = decode_k.clone();
        for token in 0..tokens {
            let q_start = token * QWEN35_ATTENTION_Q_PROJECTION_WIDTH;
            let kv_start = token * QWEN35_ATTENTION_KV_WIDTH;
            let one_positions = [
                positions[token],
                positions[tokens + token],
                positions[2 * tokens + token],
            ];
            let decode = qwen35_attention_reference(Qwen35AttentionReferenceArgs {
                tokens: 1,
                cache_offset: token,
                cache_capacity: capacity,
                projected_query_gate: &query
                    [q_start..q_start + QWEN35_ATTENTION_Q_PROJECTION_WIDTH],
                projected_key: &key[kv_start..kv_start + QWEN35_ATTENTION_KV_WIDTH],
                projected_value: &value[kv_start..kv_start + QWEN35_ATTENTION_KV_WIDTH],
                query_norm: &norm,
                key_norm: &norm,
                positions: &one_positions,
                key_cache: &mut decode_k,
                value_cache: &mut decode_v,
                scales,
                rope_theta: 10_000_000.0,
            })
            .unwrap();
            let output_start = token * QWEN35_ATTENTION_Q_HEADS * QWEN35_ATTENTION_HEAD_DIM;
            for (actual, expected) in decode.output.iter().zip(
                &prefill.output[output_start
                    ..output_start + QWEN35_ATTENTION_Q_HEADS * QWEN35_ATTENTION_HEAD_DIM],
            ) {
                assert!((actual - expected).abs() < 1e-5, "{actual} != {expected}");
            }
        }
        assert_eq!(prefill_k, decode_k);
        assert_eq!(prefill_v, decode_v);
    }

    #[test]
    fn mrope_uses_three_interleaved_position_channels() {
        let mut data = vec![0.0; QWEN35_ATTENTION_HEAD_DIM];
        for pair in 0..QWEN35_ATTENTION_ROTARY_DIM / 2 {
            data[pair] = 1.0;
        }
        apply_mrope(&mut data, &[1, 2, 3], 1, 0, 10_000.0);
        // With unit low halves and zero high halves, each pair becomes
        // cos(position[channel] * inv_freq); adjacent pairs use T/H/W.
        assert_eq!(data[0], round_bf16(1.0f32.cos()));
        let freq1 = 10_000.0f32.powf(-2.0 / 64.0);
        assert_eq!(data[1], round_bf16((2.0 * freq1).cos()));
        let freq2 = 10_000.0f32.powf(-4.0 / 64.0);
        assert_eq!(data[2], round_bf16((3.0 * freq2).cos()));
        // mrope_section=[11,11,10] leaves the final two pairs assigned to
        // temporal and height respectively: 10 complete THW groups, then T,H.
        let freq30 = 10_000.0f32.powf(-60.0 / 64.0);
        let freq31 = 10_000.0f32.powf(-62.0 / 64.0);
        assert_eq!(data[30], round_bf16((1.0 * freq30).cos()));
        assert_eq!(data[31], round_bf16((2.0 * freq31).cos()));
        assert_eq!(data[QWEN35_ATTENTION_ROTARY_DIM], 0.0);
    }
}
