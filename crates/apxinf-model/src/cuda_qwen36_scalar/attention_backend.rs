//! Concrete base-model full-attention backend for Qwen3.5-35B-A3B.
//!
//! The base checkpoint's ten full-attention layers use BF16 projections. Their
//! persistent K/V cache is selected at load time. BF16 and FP16 use FA2, fixed-scale
//! FP8 retains the checkpoint-calibrated path, and dynamic FP8 computes one
//! scale per token and KV head and reads the cache directly in decode.
//! MTP attention has a separate cache contract and is not handled here.

use std::cell::Cell;
use std::collections::HashMap;
use std::ops::Range;
use std::rc::Rc;

use apxinf_core::{DType, Device, Error, Result, Shape, Tensor};
use apxinf_cuda_new::{
    capture, ops, transfers, CapturedGraph, CudaBuffer, CudaContext, CudaDeviceAddress,
    ExecutionSession,
};

use super::architecture::AttentionGeometry;
use super::config::Qwen35MoeConfig;
use super::decoder::{DecoderPhase, FullAttentionBackend, FullAttentionRequest};
use super::device_weights::{DeviceAttentionWeights, DeviceStaticFp8Linear};
use super::execution::Qwen35KvCacheDType;
use super::forward::{project_static_fp8_prequantized, quantize_static_fp8};
use super::runtime_weights::KvCacheScales;

const TEXT_POSITION_CHANNELS: usize = 3;
const TARGET_HIDDEN_SIZE: usize = 2_048;
const TARGET_LAYERS: usize = 40;
const FULL_ATTENTION_INTERVAL: usize = 4;
const DECODE_PROJECTION_WORKSPACE: usize = 4 * 1024 * 1024;
/// Match TensorRT-LLM's engine configuration (`tokens_per_block=128`).
/// This constant is physical cache page granularity, not a scale group size.
pub const QWEN35_KV_CACHE_BLOCK_TOKENS: usize = 128;

/// Persistent cache for one base-model full-attention layer.
#[derive(Debug)]
pub struct Qwen35AttentionCache {
    layer_index: usize,
    geometry: AttentionGeometry,
    /// Logical token capacity admitted by the session.
    capacity: usize,
    /// Physical pages backing the logical token range.
    blocks: usize,
    scales: Option<KvCacheScales>,
    dtype: Qwen35KvCacheDType,
    key: Tensor,
    value: Tensor,
    dynamic_key_scales: Option<Tensor>,
    dynamic_value_scales: Option<Tensor>,
}

impl Qwen35AttentionCache {
    pub fn layer_index(&self) -> usize {
        self.layer_index
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    pub fn block_tokens(&self) -> usize {
        QWEN35_KV_CACHE_BLOCK_TOKENS
    }

    pub fn blocks(&self) -> usize {
        self.blocks
    }

    pub fn scales(&self) -> Option<KvCacheScales> {
        self.scales
    }

    pub fn dtype(&self) -> Qwen35KvCacheDType {
        self.dtype
    }

    pub fn key(&self) -> &Tensor {
        &self.key
    }

    pub fn value(&self) -> &Tensor {
        &self.value
    }

    pub fn dynamic_key_scales(&self) -> Option<&Tensor> {
        self.dynamic_key_scales.as_ref()
    }

    pub fn dynamic_value_scales(&self) -> Option<&Tensor> {
        self.dynamic_value_scales.as_ref()
    }

    fn dynamic_fp8_cache(&self) -> Result<ops::Qwen35DynamicFp8KvCache<'_>> {
        if self.dtype != Qwen35KvCacheDType::Fp8Dynamic {
            return Err(invalid("dynamic FP8 cache requested from another KV mode"));
        }
        Ok(ops::Qwen35DynamicFp8KvCache {
            key: &self.key,
            value: &self.value,
            key_scales: self
                .dynamic_key_scales
                .as_ref()
                .ok_or_else(|| invalid("missing dynamic K scales"))?,
            value_scales: self
                .dynamic_value_scales
                .as_ref()
                .ok_or_else(|| invalid("missing dynamic V scales"))?,
        })
    }
}

/// CUDA implementation of the decoder's target-specific attention boundary.
///
/// Scratch profiles are retained by token count, so ordinary one-token decode
/// does not allocate projection or attention buffers on every step.
pub struct Qwen35Fp8AttentionBackend {
    storage: DType,
    hidden_size: usize,
    rope_theta: f32,
    image_positions: Option<Rc<super::vision_input::ImagePositions>>,
    kv_cache_dtype: Qwen35KvCacheDType,
    scratch: HashMap<(usize, usize, usize, bool), AttentionScratch>,
    pre_projection_sessions: HashMap<(usize, usize, usize, bool), Rc<PreparedExecution>>,
    post_projection_sessions: HashMap<(usize, usize, usize, bool), Rc<PreparedExecution>>,
}

struct PreparedExecution {
    session: ExecutionSession,
    prepared: Cell<bool>,
}

impl PreparedExecution {
    fn new(device: usize) -> Result<Self> {
        Ok(Self {
            session: ExecutionSession::with_capacity(DECODE_PROJECTION_WORKSPACE, device)?,
            prepared: Cell::new(false),
        })
    }

    fn run<T>(&self, operation: impl FnOnce() -> Result<T>) -> Result<T> {
        if self.prepared.get() {
            self.session.run(operation)
        } else {
            let output = self.session.prepare(operation)?;
            self.prepared.set(true);
            Ok(output)
        }
    }
}

impl Qwen35Fp8AttentionBackend {
    pub(super) fn with_storage(mut self, storage: DType) -> Self {
        self.storage = storage;
        self
    }

    pub fn new(config: &Qwen35MoeConfig) -> Result<Self> {
        Self::with_kv_cache(config, Qwen35KvCacheDType::Bf16, None)
    }

    pub fn with_kv_cache(
        config: &Qwen35MoeConfig,
        kv_cache_dtype: Qwen35KvCacheDType,
        scales: Option<KvCacheScales>,
    ) -> Result<Self> {
        config.validate()?;
        match (kv_cache_dtype, scales) {
            (Qwen35KvCacheDType::Bf16, None) => {}
            (Qwen35KvCacheDType::Fp16, None) => {}
            (Qwen35KvCacheDType::Fp8Dynamic, None) => {}
            (Qwen35KvCacheDType::Fp8, Some(scales)) => validate_scales(scales)?,
            (Qwen35KvCacheDType::Fp8, None) => {
                return Err(invalid(
                    "Qwen3.6 FP8 KV cache requires TensorRT-compatible static scales",
                ));
            }
            (Qwen35KvCacheDType::Bf16, Some(_)) => {
                return Err(invalid("Qwen3.6 BF16 KV cache must not carry FP8 scales"));
            }
            (Qwen35KvCacheDType::Fp16, Some(_)) => {
                return Err(invalid("Qwen3.6 FP16 KV cache must not carry FP8 scales"));
            }
            (Qwen35KvCacheDType::Fp8Dynamic, Some(_)) => {
                return Err(invalid("dynamic FP8 KV cache must not carry fixed scales"));
            }
        }
        Ok(Self {
            storage: DType::BF16,
            hidden_size: TARGET_HIDDEN_SIZE,
            rope_theta: config.text_config.rope_parameters.rope_theta,
            image_positions: None,
            kv_cache_dtype,
            scratch: HashMap::new(),
            pre_projection_sessions: HashMap::new(),
            post_projection_sessions: HashMap::new(),
        })
    }

    pub(super) fn set_image_positions(
        &mut self,
        positions: Option<Rc<super::vision_input::ImagePositions>>,
    ) {
        self.replace_image_positions(positions);
    }

    pub(super) fn replace_image_positions(
        &mut self,
        positions: Option<Rc<super::vision_input::ImagePositions>>,
    ) -> Option<Rc<super::vision_input::ImagePositions>> {
        if self.image_positions.is_none() && positions.is_none() {
            return None;
        }
        let previous = std::mem::replace(&mut self.image_positions, positions);
        for scratch in self.scratch.values_mut() {
            scratch.positions_start = None;
            scratch.image_positions = None;
        }
        previous
    }

    pub fn retained_profiles(&self) -> usize {
        self.scratch.len()
    }

    fn scratch(
        &mut self,
        ctx: &CudaContext,
        tokens: usize,
        cache_capacity: usize,
        phase: DecoderPhase,
    ) -> Result<&mut AttentionScratch> {
        let dynamic_decode = self.kv_cache_dtype == Qwen35KvCacheDType::Fp8Dynamic
            && tokens <= super::MAX_BATCH_ROWS;
        let key = (ctx.device_id(), tokens, cache_capacity, dynamic_decode);
        if !self.scratch.contains_key(&key) {
            // Prefill lengths differ on almost every AIOS request. Each profile
            // owns full-capacity dequant buffers, so retaining one per length
            // grew device memory by ~140 MB per request until CUDA OOM. Keep
            // the fixed decode/verify profiles and at most one prefill profile.
            if tokens > super::MAX_BATCH_ROWS {
                self.scratch
                    .retain(|existing, _| existing.1 <= super::MAX_BATCH_ROWS);
            }
            let profile = AttentionScratch::with_storage(
                ctx,
                tokens,
                cache_capacity,
                self.kv_cache_dtype,
                phase,
                self.storage,
            )?;
            self.scratch.insert(key, profile);
        }
        Ok(self
            .scratch
            .get_mut(&key)
            .expect("Qwen3.5 attention scratch profile was just inserted"))
    }

    fn projection_session(
        sessions: &mut HashMap<(usize, usize, usize, bool), Rc<PreparedExecution>>,
        ctx: &CudaContext,
        layer_index: usize,
        phase: DecoderPhase,
        tokens: usize,
        persistent_bindings: bool,
        scalar_projection_order: bool,
    ) -> Result<Option<Rc<PreparedExecution>>> {
        let fixed_profile = phase == DecoderPhase::Decode
            || (phase == DecoderPhase::Prefill && tokens == super::MAX_BATCH_ROWS);
        if !fixed_profile || !persistent_bindings {
            return Ok(None);
        }
        let key = (
            ctx.device_id(),
            layer_index,
            tokens,
            scalar_projection_order,
        );
        if !sessions.contains_key(&key) {
            sessions.insert(key, Rc::new(PreparedExecution::new(ctx.device_id())?));
        }
        Ok(sessions.get(&key).cloned())
    }
}

/// Session-owned, fixed one-row views. Positions, KV pointers and live
/// lengths remain entirely in the eager core between graph launches.
pub struct DecodeProjections {
    input: Tensor,
    qg: Tensor,
    key: Tensor,
    value: Tensor,
    attended: Tensor,
    packed: Tensor,
}

impl DecodeProjections {
    pub(super) fn capture_qkv(
        &self,
        ctx: &CudaContext,
        weights: &DeviceAttentionWeights<DeviceStaticFp8Linear>,
        normalized: &Tensor,
    ) -> Result<()> {
        quantize_static_fp8(ctx, normalized, &self.input, weights.q_proj.input_scale)?;
        // These M1 GEMVs only share the read-only activation. They use no
        // provider workspace. Rejoin both branches before the eager KV append.
        let project = |w: &DeviceStaticFp8Linear, out: &Tensor| {
            ops::scaled_gemv(ctx, &w.weight, &self.input, out, w.alpha)
        };
        if !apxinf_cuda_new::capture_independent(
            ctx,
            &mut (),
            |_| project(&weights.q_proj, &self.qg),
            |_| {
                project(&weights.k_proj, &self.key)?;
                project(&weights.v_proj, &self.value)
            },
        )? {
            return Err(invalid("decode projection fork requires graph capture"));
        }
        Ok(())
    }

    pub(super) fn capture_output(
        &self,
        ctx: &CudaContext,
        weight: &DeviceStaticFp8Linear,
        output: &Tensor,
    ) -> Result<()> {
        quantize_static_fp8(ctx, &self.attended, &self.packed, weight.input_scale)?;
        ops::scaled_gemv(ctx, &weight.weight, &self.packed, output, weight.alpha)
    }
}

impl FullAttentionBackend for Qwen35Fp8AttentionBackend {
    fn prefill_execution_session_capacity(&self) -> Option<usize> {
        // Long prefill owns its GDN/attention tensors outside the arena, and
        // projection sessions below are restricted to decode/four-row verify.
        // Image positions live in attention scratch across this serial traversal.
        (matches!(
            self.kv_cache_dtype,
            Qwen35KvCacheDType::Bf16 | Qwen35KvCacheDType::Fp8Dynamic
        ) || self.storage == DType::F16)
        .then_some(DECODE_PROJECTION_WORKSPACE)
    }

    fn requires_rowwise_verification(&self) -> bool {
        self.kv_cache_dtype == Qwen35KvCacheDType::Fp8
    }

    fn uses_scalar_order_verification(&self) -> bool {
        matches!(
            self.kv_cache_dtype,
            Qwen35KvCacheDType::Bf16 | Qwen35KvCacheDType::Fp8Dynamic
        )
    }

    type Cache = Qwen35AttentionCache;

    fn allocate_cache(
        &mut self,
        ctx: &CudaContext,
        layer_index: usize,
        geometry: AttentionGeometry,
        capacity: usize,
        scales: Option<KvCacheScales>,
    ) -> Result<Self::Cache> {
        validate_full_attention_layer(layer_index)?;
        validate_cache_contract(geometry, capacity, scales, self.kv_cache_dtype)?;
        let (blocks, _physical_capacity) = cache_block_geometry(capacity)?;
        let shape = vec![
            blocks,
            QWEN35_KV_CACHE_BLOCK_TOKENS,
            ops::QWEN35_ATTENTION_KV_HEADS,
            ops::QWEN35_ATTENTION_HEAD_DIM,
        ];
        let dtype = self.kv_cache_dtype.tensor_dtype();
        let (dynamic_key_scales, dynamic_value_scales) =
            if self.kv_cache_dtype == Qwen35KvCacheDType::Fp8Dynamic {
                let scale_shape = vec![
                    blocks,
                    QWEN35_KV_CACHE_BLOCK_TOKENS,
                    ops::QWEN35_ATTENTION_KV_HEADS,
                ];
                (
                    Some(zeros(ctx, scale_shape.clone(), DType::F32)?),
                    Some(zeros(ctx, scale_shape, DType::F32)?),
                )
            } else {
                (None, None)
            };
        Ok(Qwen35AttentionCache {
            layer_index,
            geometry,
            capacity,
            blocks,
            scales,
            dtype: self.kv_cache_dtype,
            key: zeros(ctx, shape.clone(), dtype)?,
            value: zeros(ctx, shape, dtype)?,
            dynamic_key_scales,
            dynamic_value_scales,
        })
    }

    fn reset_cache(&mut self, ctx: &CudaContext, cache: &mut Self::Cache) -> Result<()> {
        validate_cache_device(ctx, cache)?;
        for tensor in [&cache.key, &cache.value]
            .into_iter()
            .chain(cache.dynamic_key_scales.iter())
            .chain(cache.dynamic_value_scales.iter())
        {
            CudaBuffer::from_tensor(tensor)
                .map_err(Error::Cuda)?
                .zero_async(ctx.stream())
                .map_err(Error::Cuda)?;
        }
        Ok(())
    }

    fn copy_cache_range(
        &mut self,
        ctx: &CudaContext,
        source: &Self::Cache,
        destination: &mut Self::Cache,
        positions: Range<usize>,
    ) -> Result<()> {
        validate_cache_pair(ctx, source, destination, &positions)?;
        if positions.is_empty() {
            return Ok(());
        }
        let rows = positions.end - positions.start;
        let (byte_offset, byte_len) = cache_byte_range(positions.clone(), source.dtype)?;
        let shape = Shape::new(vec![
            rows,
            ops::QWEN35_ATTENTION_KV_HEADS,
            ops::QWEN35_ATTENTION_HEAD_DIM,
        ]);
        for (source_tensor, destination_tensor) in [
            (&source.key, &destination.key),
            (&source.value, &destination.value),
        ] {
            let source_view = CudaBuffer::from_tensor(source_tensor)
                .map_err(Error::Cuda)?
                .view(byte_offset, byte_len)
                .map_err(Error::Cuda)?
                .as_tensor(shape.clone(), source.dtype.tensor_dtype())
                .map_err(Error::Cuda)?;
            let destination_view = CudaBuffer::from_tensor(destination_tensor)
                .map_err(Error::Cuda)?
                .view(byte_offset, byte_len)
                .map_err(Error::Cuda)?
                .as_tensor(shape.clone(), source.dtype.tensor_dtype())
                .map_err(Error::Cuda)?;
            transfers::copy_cuda_to_cuda(ctx, &source_view, &destination_view)?;
        }
        if source.dtype == Qwen35KvCacheDType::Fp8Dynamic {
            let row_bytes = ops::QWEN35_ATTENTION_KV_HEADS * DType::F32.size_in_bytes();
            let offset = positions.start * row_bytes;
            let len = rows * row_bytes;
            let shape = Shape::new(vec![rows, ops::QWEN35_ATTENTION_KV_HEADS]);
            for (src, dst) in [
                (
                    source.dynamic_key_scales.as_ref(),
                    destination.dynamic_key_scales.as_ref(),
                ),
                (
                    source.dynamic_value_scales.as_ref(),
                    destination.dynamic_value_scales.as_ref(),
                ),
            ] {
                let src = src.ok_or_else(|| invalid("missing source dynamic FP8 scale cache"))?;
                let dst =
                    dst.ok_or_else(|| invalid("missing destination dynamic FP8 scale cache"))?;
                let src_view = CudaBuffer::from_tensor(src)
                    .map_err(Error::Cuda)?
                    .view(offset, len)
                    .map_err(Error::Cuda)?
                    .as_tensor(shape.clone(), DType::F32)
                    .map_err(Error::Cuda)?;
                let dst_view = CudaBuffer::from_tensor(dst)
                    .map_err(Error::Cuda)?
                    .view(offset, len)
                    .map_err(Error::Cuda)?
                    .as_tensor(shape.clone(), DType::F32)
                    .map_err(Error::Cuda)?;
                transfers::copy_cuda_to_cuda(ctx, &src_view, &dst_view)?;
            }
        }
        Ok(())
    }

    fn decode_projections(
        &mut self,
        ctx: &CudaContext,
        capacity: usize,
    ) -> Result<Option<DecodeProjections>> {
        if self.storage != DType::F16 || self.kv_cache_dtype != Qwen35KvCacheDType::Fp16 {
            return Ok(None);
        }
        // scratch() retains the one-row profile for the entire session.
        let a = self.scratch(ctx, 1, capacity, DecoderPhase::Decode)?;
        Ok(Some(DecodeProjections {
            input: a.fp8_projection_input.clone(),
            qg: a.projected_query_gate.clone(),
            key: a.projected_key.clone(),
            value: a.projected_value.clone(),
            attended: view(&a.attention_output, vec![1, 4096], DType::F16)?,
            packed: a.fp8_output_input.clone(),
        }))
    }

    fn run(
        &mut self,
        ctx: &CudaContext,
        request: FullAttentionRequest<'_>,
        cache: &mut Self::Cache,
    ) -> Result<()> {
        let storage = request.normalized_hidden.dtype();
        let tokens = validate_request(ctx, self.hidden_size, &request, cache)?;
        if request.captured_projections
            && (request.phase != DecoderPhase::Decode || tokens != 1
                || storage != DType::F16 || cache.dtype != Qwen35KvCacheDType::Fp16
                || !request.persistent_projection_bindings)
        {
            return Err(invalid("invalid captured attention projection bindings"));
        }
        let rope_theta = self.rope_theta;
        // All ordinary prefix chunks own temporary decoder bindings, even
        // when they happen to have the verifier's four-row shape. Retain
        // sessions only for the decoder's explicitly persistent scratch.
        let continuation = self
            .image_positions
            .as_ref()
            .is_some_and(|plan| request.start_position >= plan.prompt.len());
        let image_prefill = self.image_positions.is_some()
            && request.phase == DecoderPhase::Prefill
            && !continuation;
        if fp16_attention_graph_enabled()
            && storage == DType::F16
            && cache.dtype == Qwen35KvCacheDType::Fp16
            && tokens == 4
            && request.persistent_projection_bindings
            && self.image_positions.is_none()
        {
            let scratch = self.scratch(ctx, tokens, cache.capacity, request.phase)?;
            if let Some(state) = scratch.fp16_append_state.clone() {
                scratch.ensure_text_positions(ctx, request.start_position)?;
                return run_fp16_attention_graph(ctx, &request, cache, scratch, rope_theta, &state);
            }
        }
        let pre_projection = Self::projection_session(
            &mut self.pre_projection_sessions,
            ctx,
            request.layer_index,
            request.phase,
            tokens,
            request.persistent_projection_bindings && !image_prefill && !request.captured_projections,
            request.scalar_projection_order,
        )?;
        let post_projection = Self::projection_session(
            &mut self.post_projection_sessions,
            ctx,
            request.layer_index,
            request.phase,
            tokens,
            request.persistent_projection_bindings && !image_prefill && !request.captured_projections,
            request.scalar_projection_order,
        )?;
        let image_positions = self.image_positions.clone();
        let scratch = self.scratch(ctx, tokens, cache.capacity, request.phase)?;
        // Text decode uses one identical coordinate for all three axes.
        // Pass it as a kernel argument so no position upload is needed.
        // After an image prefix, the effective position can differ from the
        // physical KV offset. Preserve the full plan for image prompt rows.
        let decode_position = if request.phase == DecoderPhase::Decode
            && tokens == 1
            && storage == DType::F16
            && cache.dtype == Qwen35KvCacheDType::Fp16
        {
            match image_positions.as_ref() {
                Some(plan) => plan.text_continuation_start(request.start_position, tokens)?,
                None => Some(request.start_position),
            }
        } else {
            None
        };
        if decode_position.is_none() {
            if let Some(plan) = image_positions.as_ref() {
                scratch.ensure_image_positions(ctx, request.start_position, plan)?;
            } else {
                scratch.ensure_text_positions(ctx, request.start_position)?;
            }
        }
        let profile_attention = tokens == super::MAX_BATCH_ROWS
            && std::env::var_os("APXINF_QWEN35_ATTENTION_TIMING").is_some();
        if profile_attention {
            ctx.synchronize().map_err(Error::Cuda)?;
        }
        let attention_started = std::time::Instant::now();

        // ---- q/k/v projection GEMMs ----
        let mut project_qkv =
            || project_attention_qkv(ctx, &request, scratch, tokens, image_prefill);
        if let Some(session) = pre_projection {
            session.run(project_qkv)?;
        } else if !request.captured_projections {
            project_qkv()?;
        }
        if profile_attention {
            ctx.synchronize().map_err(Error::Cuda)?;
            eprintln!(
                "[verify-attention] layer={} qkv_ms={:.3}",
                request.layer_index,
                attention_started.elapsed().as_secs_f64() * 1000.0
            );
        }
        let attention_core_started = std::time::Instant::now();

        if cache.dtype == Qwen35KvCacheDType::Fp8Dynamic {
            let scalar_attention = tokens > 1 && request.scalar_projection_order;
            return run_dynamic_fp8_attention(
                ctx,
                &request,
                cache,
                scratch,
                tokens,
                rope_theta,
                post_projection,
                scalar_attention,
            );
        }

        // Decode and fixed-row MTP verification consume the FP8 cache directly.
        // The native path fuses head RMSNorm, mRoPE, cache append, parallel
        // score/value reduction, and sigmoid gating. Larger prompt chunks keep
        // using FA2 below; launching one score grid per prompt row would be
        // wasteful for prefill.
        if cache.dtype == Qwen35KvCacheDType::Fp8
            && tokens <= super::MAX_BATCH_ROWS
            && std::env::var("APXINF_QWEN35_FP8_DIRECT_ATTENTION").as_deref() != Ok("0")
        {
            let scales = cache.scales.ok_or_else(|| {
                invalid("Qwen3.6 FP8 KV cache requested without static dequant scales")
            })?;
            ops::qwen35_attention_static_cache(
                ctx,
                tokens,
                ops::Qwen35Fp8AttentionArgs {
                    projected_query_gate: &scratch.projected_query_gate,
                    projected_key: &scratch.projected_key,
                    projected_value: &scratch.projected_value,
                    query_norm: &request.weights.q_norm,
                    key_norm: &request.weights.k_norm,
                    positions: &scratch.positions,
                    cache: ops::Qwen35Fp8KvCache {
                        key: &cache.key,
                        value: &cache.value,
                    },
                    scratch: ops::Qwen35AttentionScratch {
                        query: &scratch.query,
                        gate: &scratch.gate,
                        output: &scratch.attention_output,
                        scores: &scratch.fp8_scores,
                        partial_output: &scratch.fp8_partial_output,
                        partial_stats: &scratch.fp8_partial_stats,
                    },
                    cache_offset: request.start_position,
                    scales: ops::Qwen35KvCacheScales {
                        key: scales.key,
                        value: scales.value,
                    },
                    rope_theta,
                },
            )?;
            if profile_attention {
                ctx.synchronize().map_err(Error::Cuda)?;
                eprintln!(
                    "[verify-attention] layer={} core_ms={:.3}",
                    request.layer_index,
                    attention_core_started.elapsed().as_secs_f64() * 1000.0
                );
            }
            let output_projection_started = std::time::Instant::now();

            let attention_output = view(
                &scratch.attention_output,
                vec![
                    tokens,
                    ops::QWEN35_ATTENTION_Q_HEADS * ops::QWEN35_ATTENTION_HEAD_DIM,
                ],
                storage,
            )?;
            let mut output = request.output.clone();
            let mut project_output = || {
                quantize_static_fp8(
                    ctx,
                    &attention_output,
                    &scratch.fp8_output_input,
                    request.weights.o_proj.input_scale,
                )?;
                project_static_fp8_prequantized(
                    ctx,
                    &request.weights.o_proj,
                    &scratch.fp8_output_input,
                    &mut output,
                    tokens,
                    request.scalar_projection_order,
                )
            };
            let result = if let Some(session) = post_projection {
                session.run(project_output)
            } else {
                project_output()
            };
            if profile_attention {
                ctx.synchronize().map_err(Error::Cuda)?;
                eprintln!(
                    "[verify-attention] layer={} output_ms={:.3}",
                    request.layer_index,
                    output_projection_started.elapsed().as_secs_f64() * 1000.0
                );
            }
            return result;
        }

        // Long FP16 rows retain the gate in the projected query/gate buffer.
        // The single-row decode path materializes the gate during KV append.
        let mut projected_gate = None;
        if let Some(position) = decode_position {
            let position = i32::try_from(position)
                .map_err(|_| invalid("Qwen3.5 decode position exceeds i32"))?;
            ops::qwen35_prepare_text_decode_f16(
                ctx,
                &scratch.projected_query_gate,
                &scratch.projected_key,
                &scratch.projected_value,
                &request.weights.q_norm,
                &request.weights.k_norm,
                position,
                &scratch.query,
                &scratch.gate,
                ops::Qwen35Fp16KvCache {
                    key: &cache.key,
                    value: &cache.value,
                },
                request.start_position,
                rope_theta,
            )?;
        } else {
            // ---- Decomposed pre/post processing (shared with old scalar path) ----
            // Split fused query+gate → query / gate [tokens, Q_HEADS, HEAD_DIM]
            let q_fused = view(
                &scratch.projected_query_gate,
                vec![
                    tokens,
                    ops::QWEN35_ATTENTION_Q_HEADS,
                    2 * ops::QWEN35_ATTENTION_HEAD_DIM,
                ],
                storage,
            )?;
            let split_normalized = storage == DType::F16 && tokens > 4;
            if split_normalized {
                ops::attention::projected_query_norm_f16(ctx, &q_fused,
                    &request.weights.q_norm, &scratch.query,
                    ops::QWEN35_ATTENTION_RMS_EPSILON)?;
                projected_gate = Some(q_fused);
            } else {
                ops::split_query_and_gate(ctx, &q_fused, &scratch.query, &scratch.gate)?;
            }

            // Head RMSNorm: the kernel wants [rows, head_dim], so flatten the head
            // dimension before calling, then use the 3D views for the RoPE that
            // follows.
            let q_2d = view(
                &scratch.query,
                vec![
                    tokens * ops::QWEN35_ATTENTION_Q_HEADS,
                    ops::QWEN35_ATTENTION_HEAD_DIM,
                ],
                storage,
            )?;
            if !split_normalized {
                ops::head_rms_norm(
                    ctx,
                    &q_2d,
                    &request.weights.q_norm,
                    ops::QWEN35_ATTENTION_RMS_EPSILON,
                )?;
            }

            let key_heads = view(
                &scratch.projected_key,
                vec![
                    tokens,
                    ops::QWEN35_ATTENTION_KV_HEADS,
                    ops::QWEN35_ATTENTION_HEAD_DIM,
                ],
                storage,
            )?;
            let key_2d = view(
                &scratch.projected_key,
                vec![
                    tokens * ops::QWEN35_ATTENTION_KV_HEADS,
                    ops::QWEN35_ATTENTION_HEAD_DIM,
                ],
                storage,
            )?;
            ops::head_rms_norm(
                ctx,
                &key_2d,
                &request.weights.k_norm,
                ops::QWEN35_ATTENTION_RMS_EPSILON,
            )?;

            if let Some(positions) = scratch.image_positions.as_ref() {
                // BF16/general prefill needs all three axes, just like the fused FP8 paths.
                for mut data in [scratch.query.clone(), key_heads.clone()] {
                    ops::multimodal_rope(
                        ctx,
                        ops::MultimodalRopeArgs {
                            data: &mut data,
                            positions,
                            rotary_dim: ops::QWEN35_ATTENTION_ROTARY_DIM,
                            sections: [11, 11, 10],
                            theta: rope_theta,
                        },
                    )?;
                }
            } else {
                // Partial RoPE (mRoPE) on query and key.
                // `partial_rope` expects 1-D positions [tokens]; `ensure_text_positions`
                // fills [3, tokens] for mRoPE, whose three channels are identical in
                // text mode.  Take the first channel as a view.
                let pos_bytes = tokens * DType::I32.size_in_bytes();
                let positions_1d = CudaBuffer::from_tensor(&scratch.positions)
                    .map_err(Error::Cuda)?
                    .view(0, pos_bytes)
                    .map_err(Error::Cuda)?
                    .as_tensor(Shape::new(vec![tokens]), DType::I32)
                    .map_err(Error::Cuda)?;
                ops::partial_rope(
                    ctx,
                    &scratch.query,
                    &positions_1d,
                    ops::QWEN35_ATTENTION_ROTARY_DIM,
                    rope_theta,
                )?;
                ops::partial_rope(
                    ctx,
                    &key_heads,
                    &positions_1d,
                    ops::QWEN35_ATTENTION_ROTARY_DIM,
                    rope_theta,
                )?;
            }

            // ---- Append K/V using the selected runtime cache representation ----
            let cache_dtype = cache.dtype.tensor_dtype();
            let kv_elements = tokens * ops::QWEN35_ATTENTION_KV_WIDTH;
            let kv_bytes = kv_elements * cache_dtype.size_in_bytes();
            let cache_offset_bytes =
                request.start_position * ops::QWEN35_ATTENTION_KV_WIDTH * cache_dtype.size_in_bytes();
            for (src, dst_tensor, key) in [
                (&scratch.projected_key, &cache.key, true),
                (&scratch.projected_value, &cache.value, false),
            ] {
                let src_view = CudaBuffer::from_tensor(src)
                    .map_err(Error::Cuda)?
                    .as_tensor(
                        Shape::new(vec![tokens, ops::QWEN35_ATTENTION_KV_WIDTH]),
                        storage,
                    )
                    .map_err(Error::Cuda)?;
                let mut dst_view = CudaBuffer::from_tensor(dst_tensor)
                    .map_err(Error::Cuda)?
                    .view(cache_offset_bytes, kv_bytes)
                    .map_err(Error::Cuda)?
                    .as_tensor(
                        Shape::new(vec![tokens, ops::QWEN35_ATTENTION_KV_WIDTH]),
                        cache_dtype,
                    )
                    .map_err(Error::Cuda)?;
                match cache.dtype {
                    Qwen35KvCacheDType::Bf16 => {
                        transfers::copy_cuda_to_cuda(ctx, &src_view, &dst_view)?;
                    }
                    Qwen35KvCacheDType::Fp16 => {
                        super::forward::copy_half_storage(ctx, &src_view, &dst_view)?
                    }
                    Qwen35KvCacheDType::Fp8 => {
                        let scales = cache.scales.ok_or_else(|| {
                            invalid(
                                "Qwen3.6 FP8 KV cache requested without checkpoint calibration scales",
                            )
                        })?;
                        let scale = if key { scales.key } else { scales.value };
                        let mut args = ops::QuantizationArgs::new(
                            ops::QuantizationSemantic::FixedScaleE4m3,
                            &src_view,
                            &mut dst_view,
                        );
                        args.scale = scale;
                        ops::quantization(ctx, args)?;
                    }
                    Qwen35KvCacheDType::Fp8Dynamic => unreachable!("dynamic path returned above"),
                }
            }
        }

        // ---- FA2 attention over the full prefix ----
        let valid = request.start_position + tokens;
        let (key_prefix, value_prefix) = match cache.dtype {
            Qwen35KvCacheDType::Bf16 => (
                cache_prefix_view(
                    &cache.key,
                    valid,
                    ops::QWEN35_ATTENTION_KV_HEADS,
                    ops::QWEN35_ATTENTION_HEAD_DIM,
                    storage,
                )?,
                cache_prefix_view(
                    &cache.value,
                    valid,
                    ops::QWEN35_ATTENTION_KV_HEADS,
                    ops::QWEN35_ATTENTION_HEAD_DIM,
                    storage,
                )?,
            ),
            Qwen35KvCacheDType::Fp16 => (
                cache_prefix_view(
                    &cache.key,
                    valid,
                    ops::QWEN35_ATTENTION_KV_HEADS,
                    ops::QWEN35_ATTENTION_HEAD_DIM,
                    DType::F16,
                )?,
                cache_prefix_view(
                    &cache.value,
                    valid,
                    ops::QWEN35_ATTENTION_KV_HEADS,
                    ops::QWEN35_ATTENTION_HEAD_DIM,
                    DType::F16,
                )?,
            ),
            Qwen35KvCacheDType::Fp8 => {
                let key_fp8 = cache_prefix_view(
                    &cache.key,
                    valid,
                    ops::QWEN35_ATTENTION_KV_HEADS,
                    ops::QWEN35_ATTENTION_HEAD_DIM,
                    DType::F8E4M3,
                )?;
                let value_fp8 = cache_prefix_view(
                    &cache.value,
                    valid,
                    ops::QWEN35_ATTENTION_KV_HEADS,
                    ops::QWEN35_ATTENTION_HEAD_DIM,
                    DType::F8E4M3,
                )?;
                let mut key_bf16 = scratch.fp8_prefix_view(true, valid)?;
                let mut value_bf16 = scratch.fp8_prefix_view(false, valid)?;
                let scales = cache.scales.ok_or_else(|| {
                    invalid("Qwen3.6 FP8 KV cache requested without checkpoint calibration scales")
                })?;
                for (input, output, scale) in [
                    (&key_fp8, &mut key_bf16, scales.key),
                    (&value_fp8, &mut value_bf16, scales.value),
                ] {
                    let mut args = ops::QuantizationArgs::new(
                        ops::QuantizationSemantic::FixedScaleE4m3ToBf16,
                        input,
                        output,
                    );
                    args.scale = scale;
                    ops::quantization(ctx, args)?;
                }
                (key_bf16, value_bf16)
            }
            Qwen35KvCacheDType::Fp8Dynamic => unreachable!("dynamic path returned above"),
        };
        let attention_dtype = if cache.dtype == Qwen35KvCacheDType::Fp16 {
            DType::F16
        } else {
            storage
        };
        let fp16 = cache.dtype == Qwen35KvCacheDType::Fp16 && storage != DType::F16;
        if fp16 {
            ops::cast(
                ctx,
                &scratch.query,
                scratch.query_fp16.as_ref().expect("FP16 query scratch"),
            )?;
        }
        let query_fa2 = view(
            if fp16 {
                scratch.query_fp16.as_ref().unwrap()
            } else {
                &scratch.query
            },
            vec![
                1,
                tokens,
                ops::QWEN35_ATTENTION_Q_HEADS,
                ops::QWEN35_ATTENTION_HEAD_DIM,
            ],
            attention_dtype,
        )?;
        let mut attn_out = view(
            if fp16 {
                scratch.attention_output_fp16.as_ref().unwrap()
            } else {
                &scratch.attention_output
            },
            vec![
                1,
                tokens,
                ops::QWEN35_ATTENTION_Q_HEADS,
                ops::QWEN35_ATTENTION_HEAD_DIM,
            ],
            attention_dtype,
        )?;
        let scale = 1.0 / (ops::QWEN35_ATTENTION_HEAD_DIM as f32).sqrt();
        let mut fa2_args =
            ops::KvCacheAttentionArgs::new(&query_fa2, &key_prefix, &value_prefix, &mut attn_out);
        fa2_args.valid_key_tokens = valid;
        fa2_args.query_start = request.start_position;
        fa2_args.scale = scale;
        // An unseen append length can use fixed-config FA2 without tuning.
        // The native adapter selects FA2 before its scalar correctness fallback.
        fa2_args.policy.allow_fallback = true;
        // The live KV view changes on every decode step. Caching this execution
        // would require a capacity-shaped dynamic binding, which excludes FA2
        // and falls back to the scalar correctness kernel (seconds/token at
        // AIOS context lengths). Prefix snapshots do not require that execution
        // cache: keep the stable projection sessions, but launch attention from
        // the exact live view so the optimized FA2 provider remains eligible.
        let fused_gate =
            storage == DType::F16 && cache.dtype == Qwen35KvCacheDType::Fp16 && tokens <= 4;
        if fused_gate {
            ops::qwen35_decode_attention(
                ctx,
                valid,
                &scratch.query,
                Some(&scratch.gate),
                ops::Qwen35Fp16KvCache {
                    key: &cache.key,
                    value: &cache.value,
                },
                None,
                scratch.dynamic_decode_scratch()?,
                &scratch.attention_output,
            )?;
        } else if storage == DType::F16
            && request.phase == DecoderPhase::Prefill
            && ops::QWEN35_SUFFIX_FMHA_AVAILABLE
            && ctx.device_id() == 0
            && tokens > 4
        {
            ops::qwen35_suffix_fmha(ctx, &query_fa2, &key_prefix, &value_prefix, &mut attn_out)?;
        } else if cache.dtype == Qwen35KvCacheDType::Bf16
            && tokens > 1
            && request.scalar_projection_order
        {
            // Preserve independent scalar attention arithmetic while allowing
            // backend-qualified groups to share one attention execution.
            ops::kv_cache_attention_scalar_order(ctx, fa2_args)?;
        } else {
            ops::kv_cache_attention(ctx, fa2_args)?;
        }
        if fp16 {
            ops::cast(
                ctx,
                scratch.attention_output_fp16.as_ref().unwrap(),
                &scratch.attention_output,
            )?;
        }

        // ---- Output gate (sigmoid, not silu) ----
        let output_2d = view(
            &scratch.attention_output,
            vec![
                tokens * ops::QWEN35_ATTENTION_Q_HEADS,
                ops::QWEN35_ATTENTION_HEAD_DIM,
            ],
            storage,
        )?;
        let gate_quantized = projected_gate.is_some();
        if let Some(q_fused) = projected_gate {
            let quantized = view(&scratch.fp8_output_input,
                output_2d.shape().dims().to_vec(), DType::F8E4M3)?;
            ops::attention::projected_gate_fp8(ctx, &output_2d, &q_fused,
                &quantized, request.weights.o_proj.input_scale)?;
        } else if !fused_gate {
            let gate_2d = view(&scratch.gate, output_2d.shape().dims().to_vec(), storage)?;
            ops::apply_output_gate(ctx, ops::OutputGateArgs::new(&output_2d, &gate_2d))?;
        }

        if request.captured_projections {
            // The next span consumes attention_output on this same stream.
            return Ok(());
        }

        // ---- o_proj GEMM ----
        let attention_output = view(
            &scratch.attention_output,
            vec![
                tokens,
                ops::QWEN35_ATTENTION_Q_HEADS * ops::QWEN35_ATTENTION_HEAD_DIM,
            ],
            storage,
        )?;
        let mut output = request.output.clone();
        let mut project_output = || {
            if !gate_quantized {
                quantize_static_fp8(
                    ctx,
                    &attention_output,
                    &scratch.fp8_output_input,
                    request.weights.o_proj.input_scale,
                )?;
            }
            project_static_fp8_prequantized(
                ctx,
                &request.weights.o_proj,
                &scratch.fp8_output_input,
                &mut output,
                tokens,
                request.scalar_projection_order,
            )
        };
        if let Some(session) = post_projection {
            session.run(project_output)
        } else {
            project_output()
        }
    }
}

fn fp16_attention_graph_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("APXINF_QWEN35_FP16_ATTENTION_GRAPH").as_deref() != Ok("0")
            && std::env::var("APXINF_QWEN35_CUDA_GRAPHS").as_deref() == Ok("1")
    })
}

fn project_attention_qkv(
    ctx: &CudaContext,
    request: &FullAttentionRequest<'_>,
    scratch: &mut AttentionScratch,
    tokens: usize,
    image_prefill: bool,
) -> Result<()> {
    let storage = request.normalized_hidden.dtype();
    quantize_static_fp8(
        ctx,
        request.normalized_hidden,
        &scratch.fp8_projection_input,
        request.weights.q_proj.input_scale,
    )?;
    if uses_triple_projection(
        storage,
        tokens,
        request.persistent_projection_bindings,
        image_prefill,
    ) {
        ops::mlp::scaled_gemv_triple(
            ctx,
            [
                &request.weights.q_proj.weight,
                &request.weights.k_proj.weight,
                &request.weights.v_proj.weight,
            ],
            &scratch.fp8_projection_input,
            [
                &scratch.projected_query_gate,
                &scratch.projected_key,
                &scratch.projected_value,
            ],
            [
                request.weights.q_proj.alpha,
                request.weights.k_proj.alpha,
                request.weights.v_proj.alpha,
            ],
        )?;
    } else {
        for (linear, output) in [
            (&request.weights.q_proj, &mut scratch.projected_query_gate),
            (&request.weights.k_proj, &mut scratch.projected_key),
            (&request.weights.v_proj, &mut scratch.projected_value),
        ] {
            project_static_fp8_prequantized(
                ctx,
                linear,
                &scratch.fp8_projection_input,
                output,
                tokens,
                request.scalar_projection_order,
            )?;
        }
    }
    Ok(())
}

#[derive(PartialEq, Eq)]
struct Fp16AttentionGraphKey([CudaDeviceAddress; 12]);
struct Fp16AttentionGraph {
    // CUDA executables are destroyed before the tensors they reference.
    graph: CapturedGraph,
    key: Fp16AttentionGraphKey,
    _bindings: Vec<Tensor>,
}
fn run_fp16_attention_graph(
    ctx: &CudaContext,
    request: &FullAttentionRequest<'_>,
    cache: &Qwen35AttentionCache,
    scratch: &mut AttentionScratch,
    theta: f32,
    state: &ops::Qwen35Fp16AppendState,
) -> Result<()> {
    let tensors = [
        request.normalized_hidden,
        &*request.output,
        &cache.key,
        &cache.value,
        &scratch.positions,
        &request.weights.q_proj.weight,
        &request.weights.k_proj.weight,
        &request.weights.v_proj.weight,
        &request.weights.o_proj.weight,
        &request.weights.q_norm,
        &request.weights.k_norm,
        &scratch.query,
    ];
    let address = |t: &Tensor| {
        CudaBuffer::from_tensor(t)
            .map(|b| b.address())
            .map_err(Error::Cuda)
    };
    let key = Fp16AttentionGraphKey([
        address(tensors[0])?,
        address(tensors[1])?,
        address(tensors[2])?,
        address(tensors[3])?,
        address(tensors[4])?,
        address(tensors[5])?,
        address(tensors[6])?,
        address(tensors[7])?,
        address(tensors[8])?,
        address(tensors[9])?,
        address(tensors[10])?,
        address(tensors[11])?,
    ]);
    if let Some(entry) = scratch
        .full_attention_graphs
        .get(&request.layer_index)
        .and_then(|entries| entries.iter().find(|e| e.key == key))
    {
        return entry.graph.replay();
    }
    let mut bindings: Vec<Tensor> = tensors.into_iter().cloned().collect();
    bindings.extend(
        [
            &scratch.fp8_projection_input,
            &scratch.fp8_output_input,
            &scratch.projected_query_gate,
            &scratch.projected_key,
            &scratch.projected_value,
            &scratch.gate,
            &scratch.attention_output,
            scratch.dynamic_partial_max.as_ref().unwrap(),
            scratch.dynamic_partial_sum.as_ref().unwrap(),
            scratch.dynamic_partial_output.as_ref().unwrap(),
        ]
        .into_iter()
        .cloned(),
    );
    // Actual target sessions alternate two physical committed/shadow banks.
    // A later request can replace those bindings; bound retention before reuse.
    if scratch
        .full_attention_graphs
        .get(&request.layer_index)
        .is_some_and(|entries| entries.len() == 2)
    {
        ctx.synchronize().map_err(Error::Cuda)?;
        scratch
            .full_attention_graphs
            .get_mut(&request.layer_index)
            .unwrap()
            .remove(0);
    }
    run_fp16_attention_phase(ctx, request, cache, scratch, theta, state)?;
    ctx.synchronize().map_err(Error::Cuda)?;
    let graph = capture(ctx, || {
        run_fp16_attention_phase(ctx, request, cache, scratch, theta, state)
    })?;
    scratch
        .full_attention_graphs
        .entry(request.layer_index)
        .or_default()
        .push(Fp16AttentionGraph {
            graph,
            key,
            _bindings: bindings,
        });
    // Warm preparation already produced this invocation's result once.
    Ok(())
}
fn run_fp16_attention_phase(
    ctx: &CudaContext,
    request: &FullAttentionRequest<'_>,
    cache: &Qwen35AttentionCache,
    scratch: &mut AttentionScratch,
    theta: f32,
    state: &ops::Qwen35Fp16AppendState,
) -> Result<()> {
    project_attention_qkv(ctx, request, scratch, 4, false)?;
    let fused = view(&scratch.projected_query_gate, vec![4, 16, 512], DType::F16)?;
    ops::split_query_and_gate(ctx, &fused, &scratch.query, &scratch.gate)?;
    ops::head_rms_norm(
        ctx,
        &view(&scratch.query, vec![64, 256], DType::F16)?,
        &request.weights.q_norm,
        ops::QWEN35_ATTENTION_RMS_EPSILON,
    )?;
    ops::head_rms_norm(
        ctx,
        &view(&scratch.projected_key, vec![8, 256], DType::F16)?,
        &request.weights.k_norm,
        ops::QWEN35_ATTENTION_RMS_EPSILON,
    )?;
    let positions = CudaBuffer::from_tensor(&scratch.positions)
        .map_err(Error::Cuda)?
        .view(0, 16)
        .map_err(Error::Cuda)?
        .as_tensor(Shape::new(vec![4]), DType::I32)
        .map_err(Error::Cuda)?;
    let key = view(&scratch.projected_key, vec![4, 2, 256], DType::F16)?;
    let value = view(&scratch.projected_value, vec![4, 2, 256], DType::F16)?;
    ops::partial_rope(
        ctx,
        &scratch.query,
        &positions,
        ops::QWEN35_ATTENTION_ROTARY_DIM,
        theta,
    )?;
    ops::partial_rope(
        ctx,
        &key,
        &positions,
        ops::QWEN35_ATTENTION_ROTARY_DIM,
        theta,
    )?;
    ops::qwen35_decode_attention_append(
        ctx,
        ops::Qwen35Fp16AppendArgs {
            query: &scratch.query,
            gate: Some(&scratch.gate),
            key: &key,
            value: &value,
            positions: &positions,
            cache: ops::Qwen35Fp16KvCache {
                key: &cache.key,
                value: &cache.value,
            },
            scratch: scratch.dynamic_decode_scratch()?,
            output: &scratch.attention_output,
            state,
        },
    )?;
    let attention_output = view(&scratch.attention_output, vec![4, 4096], DType::F16)?;
    quantize_static_fp8(
        ctx,
        &attention_output,
        &scratch.fp8_output_input,
        request.weights.o_proj.input_scale,
    )?;
    project_static_fp8_prequantized(
        ctx,
        &request.weights.o_proj,
        &scratch.fp8_output_input,
        &mut request.output.clone(),
        4,
        false,
    )
}

/// The dynamic mode owns a separate path, leaving BF16 and calibrated FP8
/// dispatch identical to the 36d0d0f baseline.
fn run_dynamic_fp8_attention(
    ctx: &CudaContext,
    request: &FullAttentionRequest<'_>,
    cache: &Qwen35AttentionCache,
    scratch: &AttentionScratch,
    tokens: usize,
    rope_theta: f32,
    post_projection: Option<Rc<PreparedExecution>>,
    scalar_attention: bool,
) -> Result<()> {
    let query_gate = view(
        &scratch.projected_query_gate,
        vec![
            tokens,
            ops::QWEN35_ATTENTION_Q_HEADS,
            2 * ops::QWEN35_ATTENTION_HEAD_DIM,
        ],
        DType::BF16,
    )?;
    ops::qwen35_query_prepare(
        ctx,
        tokens,
        &query_gate,
        &request.weights.q_norm,
        &scratch.positions,
        rope_theta,
        &scratch.query,
        &scratch.gate,
    )?;
    let key_heads = view(
        &scratch.projected_key,
        vec![
            tokens,
            ops::QWEN35_ATTENTION_KV_HEADS,
            ops::QWEN35_ATTENTION_HEAD_DIM,
        ],
        DType::BF16,
    )?;
    let value_heads = view(
        &scratch.projected_value,
        vec![
            tokens,
            ops::QWEN35_ATTENTION_KV_HEADS,
            ops::QWEN35_ATTENTION_HEAD_DIM,
        ],
        DType::BF16,
    )?;
    ops::qwen35_dynamic_kv_prepare(
        ctx,
        tokens,
        request.start_position,
        &key_heads,
        &value_heads,
        &request.weights.k_norm,
        &scratch.positions,
        rope_theta,
        cache.dynamic_fp8_cache()?,
    )?;

    let valid = request.start_position + tokens;
    if tokens <= super::MAX_BATCH_ROWS {
        ops::qwen35_dynamic_decode_attention_with_numerics(
            ctx,
            valid,
            &scratch.query,
            Some(&scratch.gate),
            cache.dynamic_fp8_cache()?,
            scratch.dynamic_decode_scratch()?,
            &scratch.attention_output,
            if scalar_attention {
                ops::Qwen35DecodeNumerics::ScalarOrder
            } else {
                ops::Qwen35DecodeNumerics::Default
            },
        )?;
    } else {
        let key_bf16 = scratch.fp8_prefix_view(true, valid)?;
        let value_bf16 = scratch.fp8_prefix_view(false, valid)?;
        ops::qwen35_dynamic_kv_dequant(
            ctx,
            valid,
            cache.dynamic_fp8_cache()?,
            &key_bf16,
            &value_bf16,
        )?;
        let query = view(
            &scratch.query,
            vec![
                1,
                tokens,
                ops::QWEN35_ATTENTION_Q_HEADS,
                ops::QWEN35_ATTENTION_HEAD_DIM,
            ],
            DType::BF16,
        )?;
        let mut output = view(
            &scratch.attention_output,
            vec![
                1,
                tokens,
                ops::QWEN35_ATTENTION_Q_HEADS,
                ops::QWEN35_ATTENTION_HEAD_DIM,
            ],
            DType::BF16,
        )?;
        if request.phase == DecoderPhase::Prefill
            && ops::QWEN35_SUFFIX_FMHA_AVAILABLE
            && ctx.device_id() == 0
        {
            let _range = crate::profiling::trace::range("qwen35_suffix_fmha");
            ops::qwen35_suffix_fmha(ctx, &query, &key_bf16, &value_bf16, &mut output)?;
        } else {
            let mut args =
                ops::KvCacheAttentionArgs::new(&query, &key_bf16, &value_bf16, &mut output);
            args.valid_key_tokens = valid;
            args.query_start = request.start_position;
            args.scale = 1.0 / (ops::QWEN35_ATTENTION_HEAD_DIM as f32).sqrt();
            args.policy.allow_fallback = true;
            ops::kv_cache_attention(ctx, args)?;
        }
        let gate = view(
            &scratch.gate,
            vec![
                tokens * ops::QWEN35_ATTENTION_Q_HEADS,
                ops::QWEN35_ATTENTION_HEAD_DIM,
            ],
            DType::BF16,
        )?;
        let output = view(
            &scratch.attention_output,
            vec![
                tokens * ops::QWEN35_ATTENTION_Q_HEADS,
                ops::QWEN35_ATTENTION_HEAD_DIM,
            ],
            DType::BF16,
        )?;
        ops::apply_output_gate(ctx, ops::OutputGateArgs::new(&output, &gate))?;
    }

    let attention_output = view(
        &scratch.attention_output,
        vec![
            tokens,
            ops::QWEN35_ATTENTION_Q_HEADS * ops::QWEN35_ATTENTION_HEAD_DIM,
        ],
        DType::BF16,
    )?;
    let mut output = request.output.clone();
    let mut project_output = || {
        quantize_static_fp8(
            ctx,
            &attention_output,
            &scratch.fp8_output_input,
            request.weights.o_proj.input_scale,
        )?;
        project_static_fp8_prequantized(
            ctx,
            &request.weights.o_proj,
            &scratch.fp8_output_input,
            &mut output,
            tokens,
            request.scalar_projection_order,
        )
    };
    if let Some(session) = post_projection {
        session.run(project_output)
    } else {
        project_output()
    }
}

struct AttentionScratch {
    full_attention_graphs: HashMap<usize, Vec<Fp16AttentionGraph>>,
    fp16_append_state: Option<ops::Qwen35Fp16AppendState>,
    fp8_projection_input: Tensor,
    fp8_output_input: Tensor,
    projected_query_gate: Tensor,
    projected_key: Tensor,
    projected_value: Tensor,
    positions: Tensor,
    // Image uploads must never overwrite a readonly text-table view.
    uploaded_positions: Tensor,
    positions_are_image: bool,
    image_positions: Option<Tensor>,
    query: Tensor,
    query_fp16: Option<Tensor>,
    gate: Tensor,
    attention_output: Tensor,
    attention_output_fp16: Option<Tensor>,
    fp8_scores: Tensor,
    fp8_partial_output: Tensor,
    fp8_partial_stats: Tensor,
    fp8_key_bf16: Option<Tensor>,
    fp8_value_bf16: Option<Tensor>,
    dynamic_partial_max: Option<Tensor>,
    dynamic_partial_sum: Option<Tensor>,
    dynamic_partial_output: Option<Tensor>,
    tokens: usize,
    positions_start: Option<usize>,
    position_table: Option<Tensor>,
}

impl AttentionScratch {
    fn new(
        ctx: &CudaContext,
        tokens: usize,
        cache_capacity: usize,
        cache_dtype: Qwen35KvCacheDType,
        phase: DecoderPhase,
    ) -> Result<Self> {
        Self::with_storage(ctx, tokens, cache_capacity, cache_dtype, phase, DType::BF16)
    }

    fn with_storage(
        ctx: &CudaContext,
        tokens: usize,
        cache_capacity: usize,
        cache_dtype: Qwen35KvCacheDType,
        phase: DecoderPhase,
        storage: DType,
    ) -> Result<Self> {
        if tokens == 0
            || cache_capacity == 0
            || i32::try_from(tokens).is_err()
            || i32::try_from(cache_capacity).is_err()
        {
            return Err(invalid("Qwen3.5 attention profile token count is invalid"));
        }
        // Fixed decode/verify positions are integer metadata. Retaining every
        // valid text row removes the synchronous pageable H2D upload from each
        // round; the dynamic attention mixer consumes the selected view eagerly.
        let position_table = if cache_dtype == Qwen35KvCacheDType::Fp8Dynamic
            && tokens <= super::MAX_BATCH_ROWS
            && cache_capacity >= tokens
        {
            let starts = cache_capacity
                .checked_sub(tokens)
                .and_then(|n| n.checked_add(1))
                .ok_or_else(|| invalid("Qwen3.5 position table exceeds cache capacity"))?;
            let width = TEXT_POSITION_CHANNELS * tokens;
            let count = starts
                .checked_mul(width)
                .ok_or_else(|| invalid("Qwen3.5 position table size overflow"))?;
            let mut values = Vec::with_capacity(count);
            for start in 0..starts {
                values.extend(text_position_values(start, tokens)?);
            }
            Some(transfers::to_cuda_on_stream(
                ctx,
                Tensor::from_i32(vec![starts, width], &values)?,
            )?)
        } else {
            None
        };
        let attention_shape = vec![
            tokens,
            ops::QWEN35_ATTENTION_Q_HEADS,
            ops::QWEN35_ATTENTION_HEAD_DIM,
        ];
        let (_, physical_cache_capacity) = cache_block_geometry(cache_capacity)?;
        // The custom static-FP8 attention kernel is only selected for scalar
        // decode and the fixed MTP verifier. Prompt prefill uses FA2 and never
        // touches its score/split scratch. Do not reserve O(tokens * capacity)
        // dead storage for a 4K+ prefill profile (over 1 GiB at 4K/5K).
        let fp8_direct_tokens = if cache_dtype == Qwen35KvCacheDType::Fp8
            && tokens <= super::MAX_BATCH_ROWS
        {
            tokens
        } else {
            1
        };
        let fp8_cache_shape = vec![
            cache_capacity,
            ops::QWEN35_ATTENTION_KV_HEADS,
            ops::QWEN35_ATTENTION_HEAD_DIM,
        ];
        let (fp8_key_bf16, fp8_value_bf16) = if cache_dtype == Qwen35KvCacheDType::Fp8
            || (cache_dtype == Qwen35KvCacheDType::Fp8Dynamic
                && tokens > super::MAX_BATCH_ROWS)
        {
            (
                Some(zeros(ctx, fp8_cache_shape.clone(), storage)?),
                Some(zeros(ctx, fp8_cache_shape, storage)?),
            )
        } else {
            (None, None)
        };
        let (dynamic_partial_max, dynamic_partial_sum, dynamic_partial_output) = if (cache_dtype
            == Qwen35KvCacheDType::Fp8Dynamic
            || (cache_dtype == Qwen35KvCacheDType::Fp16 && storage == DType::F16))
            && tokens <= super::MAX_BATCH_ROWS
        {
            let max_splits = ops::qwen35_dynamic_decode_max_splits(physical_cache_capacity)?;
            let stats_shape = vec![tokens * ops::QWEN35_ATTENTION_Q_HEADS, max_splits];
            (
                Some(zeros(ctx, stats_shape.clone(), DType::F32)?),
                Some(zeros(ctx, stats_shape, DType::F32)?),
                Some(zeros(
                    ctx,
                    vec![
                        tokens * ops::QWEN35_ATTENTION_Q_HEADS,
                        max_splits,
                        ops::QWEN35_ATTENTION_HEAD_DIM,
                    ],
                    DType::F32,
                )?),
            )
        } else {
            (None, None, None)
        };
        let static_fp8_capacity = if cache_dtype == Qwen35KvCacheDType::Fp8Dynamic {
            1
        } else {
            physical_cache_capacity
        };
        let static_fp8_splits = if cache_dtype == Qwen35KvCacheDType::Fp8Dynamic {
            1
        } else {
            ops::QWEN35_ATTENTION_MAX_SPLITS
        };
        let uploaded_positions = zeros(ctx, vec![TEXT_POSITION_CHANNELS, tokens], DType::I32)?;
        Ok(Self {
            full_attention_graphs: HashMap::new(),
            fp16_append_state: if fp16_attention_graph_enabled()
                && tokens == 4
                && storage == DType::F16
                && cache_dtype == Qwen35KvCacheDType::Fp16
            {
                ops::Qwen35Fp16AppendState::new(ctx, physical_cache_capacity)?
            } else {
                None
            },
            fp8_projection_input: zeros(ctx, vec![tokens, TARGET_HIDDEN_SIZE], DType::F8E4M3)?,
            fp8_output_input: zeros(
                ctx,
                vec![
                    tokens,
                    ops::QWEN35_ATTENTION_Q_HEADS * ops::QWEN35_ATTENTION_HEAD_DIM,
                ],
                DType::F8E4M3,
            )?,
            projected_query_gate: zeros(
                ctx,
                vec![tokens, ops::QWEN35_ATTENTION_Q_PROJECTION_WIDTH],
                storage,
            )?,
            projected_key: zeros(ctx, vec![tokens, ops::QWEN35_ATTENTION_KV_WIDTH], storage)?,
            projected_value: zeros(ctx, vec![tokens, ops::QWEN35_ATTENTION_KV_WIDTH], storage)?,
            positions: uploaded_positions.clone(),
            uploaded_positions,
            positions_are_image: false,
            image_positions: None,
            query: zeros(ctx, attention_shape.clone(), storage)?,
            query_fp16: if cache_dtype == Qwen35KvCacheDType::Fp16 && storage != DType::F16 {
                Some(zeros(ctx, attention_shape.clone(), DType::F16)?)
            } else {
                None
            },
            gate: zeros(ctx, attention_shape.clone(), storage)?,
            attention_output: zeros(ctx, attention_shape.clone(), storage)?,
            attention_output_fp16: if cache_dtype == Qwen35KvCacheDType::Fp16
                && storage != DType::F16
            {
                Some(zeros(ctx, attention_shape, DType::F16)?)
            } else {
                None
            },
            fp8_scores: zeros(
                ctx,
                vec![
                    fp8_direct_tokens,
                    ops::QWEN35_ATTENTION_Q_HEADS,
                    static_fp8_capacity,
                ],
                DType::F32,
            )?,
            fp8_partial_output: zeros(
                ctx,
                vec![
                    fp8_direct_tokens,
                    ops::QWEN35_ATTENTION_KV_HEADS,
                    static_fp8_splits,
                    ops::QWEN35_ATTENTION_Q_HEADS / ops::QWEN35_ATTENTION_KV_HEADS,
                    ops::QWEN35_ATTENTION_HEAD_DIM,
                ],
                DType::F32,
            )?,
            fp8_partial_stats: zeros(
                ctx,
                vec![
                    fp8_direct_tokens,
                    ops::QWEN35_ATTENTION_KV_HEADS,
                    static_fp8_splits,
                    ops::QWEN35_ATTENTION_Q_HEADS / ops::QWEN35_ATTENTION_KV_HEADS,
                    2,
                ],
                DType::F32,
            )?,
            fp8_key_bf16,
            fp8_value_bf16,
            dynamic_partial_max,
            dynamic_partial_sum,
            dynamic_partial_output,
            tokens,
            positions_start: None,
            position_table,
        })
    }

    fn ensure_image_positions(
        &mut self,
        ctx: &CudaContext,
        start: usize,
        plan: &super::vision_input::ImagePositions,
    ) -> Result<()> {
        // A text continuation has equal T/H/W coordinates. Reuse the existing
        // integer table; ordinary image prompt rows keep their original plan.
        if let (Some(table), Some(effective)) = (
            self.position_table.as_ref(),
            plan.text_continuation_start(start, self.tokens)?,
        ) {
            if effective < table.shape().dims()[0] {
                self.image_positions = None;
                return self.ensure_text_positions(ctx, effective);
            }
        }
        if self.positions_start == Some(start) && self.positions_are_image {
            return Ok(());
        }
        self.positions = self.uploaded_positions.clone();
        let values = plan.values(start, self.tokens)?;
        let host = Tensor::from_i32(vec![3, self.tokens], &values)?;
        transfers::copy_cpu_to_cuda_on_stream(ctx, host, &self.positions)?;
        let interleaved: Vec<i32> = (0..self.tokens)
            .flat_map(|i| {
                [
                    values[i],
                    values[self.tokens + i],
                    values[2 * self.tokens + i],
                ]
            })
            .collect();
        let host = Tensor::from_i32(vec![self.tokens, 3], &interleaved)?;
        if self.image_positions.is_none() {
            self.image_positions = Some(zeros(ctx, vec![self.tokens, 3], DType::I32)?);
        }
        transfers::copy_cpu_to_cuda_on_stream(ctx, host, self.image_positions.as_ref().unwrap())?;
        self.positions_start = Some(start);
        self.positions_are_image = true;
        Ok(())
    }

    fn ensure_text_positions(&mut self, ctx: &CudaContext, start_position: usize) -> Result<()> {
        if self.positions_start == Some(start_position) && !self.positions_are_image {
            return Ok(());
        }
        if let Some(table) = &self.position_table {
            let starts = table.shape().dims()[0];
            if start_position >= starts {
                return Err(invalid(
                    "Qwen3.5 text position table index exceeds capacity",
                ));
            }
            let width = TEXT_POSITION_CHANNELS * self.tokens;
            self.positions = CudaBuffer::from_tensor(table)
                .map_err(Error::Cuda)?
                .view(
                    start_position * width * DType::I32.size_in_bytes(),
                    width * DType::I32.size_in_bytes(),
                )
                .map_err(Error::Cuda)?
                .as_tensor(
                    Shape::new(vec![TEXT_POSITION_CHANNELS, self.tokens]),
                    DType::I32,
                )
                .map_err(Error::Cuda)?;
            self.positions_start = Some(start_position);
            self.positions_are_image = false;
            return Ok(());
        }
        self.positions = self.uploaded_positions.clone();
        let values = text_position_values(start_position, self.tokens)?;
        let host = Tensor::from_i32(vec![TEXT_POSITION_CHANNELS, self.tokens], &values)?;
        transfers::copy_cpu_to_cuda_on_stream(ctx, host, &self.positions)?;
        self.positions_start = Some(start_position);
        self.positions_are_image = false;
        Ok(())
    }

    fn fp8_prefix_view(&self, key: bool, valid: usize) -> Result<Tensor> {
        let storage = self.query.dtype();
        let tensor = if key {
            self.fp8_key_bf16.as_ref()
        } else {
            self.fp8_value_bf16.as_ref()
        }
        .ok_or_else(|| invalid("Qwen3.5 FP8 cache dequantization scratch is unavailable"))?;
        cache_prefix_view(
            tensor,
            valid,
            ops::QWEN35_ATTENTION_KV_HEADS,
            ops::QWEN35_ATTENTION_HEAD_DIM,
            storage,
        )
    }

    fn dynamic_decode_scratch(&self) -> Result<ops::Qwen35DynamicDecodeScratch<'_>> {
        Ok(ops::Qwen35DynamicDecodeScratch {
            partial_max: self
                .dynamic_partial_max
                .as_ref()
                .ok_or_else(|| invalid("missing dynamic decode max scratch"))?,
            partial_sum: self
                .dynamic_partial_sum
                .as_ref()
                .ok_or_else(|| invalid("missing dynamic decode sum scratch"))?,
            partial_output: self
                .dynamic_partial_output
                .as_ref()
                .ok_or_else(|| invalid("missing dynamic decode output scratch"))?,
        })
    }
}

fn attention_rows_view(tensor: &Tensor, row: usize, rows: usize) -> Result<Tensor> {
    let shape = vec![
        rows,
        ops::QWEN35_ATTENTION_Q_HEADS,
        ops::QWEN35_ATTENTION_HEAD_DIM,
    ];
    let bytes = ops::QWEN35_ATTENTION_Q_HEADS
        * ops::QWEN35_ATTENTION_HEAD_DIM
        * DType::BF16.size_in_bytes();
    CudaBuffer::from_tensor(tensor)
        .map_err(Error::Cuda)?
        .view(row * bytes, rows * bytes)
        .map_err(Error::Cuda)?
        .as_tensor(Shape::new(shape), DType::BF16)
        .map_err(Error::Cuda)
}

fn validate_request(
    ctx: &CudaContext,
    hidden_size: usize,
    request: &FullAttentionRequest<'_>,
    cache: &Qwen35AttentionCache,
) -> Result<usize> {
    let storage = request.normalized_hidden.dtype();
    validate_geometry(request.geometry)?;
    validate_cache_device(ctx, cache)?;
    if cache.layer_index != request.layer_index || cache.geometry != request.geometry {
        return Err(invalid(
            "Qwen3.5 attention request does not match its layer cache",
        ));
    }
    let input_shape = request.normalized_hidden.shape().dims();
    if input_shape.len() != 2 || input_shape[1] != hidden_size {
        return Err(invalid(format!(
            "Qwen3.5 normalized hidden expected [tokens, {hidden_size}], got {input_shape:?}"
        )));
    }
    let tokens = input_shape[0];
    validate_phase_tokens(request.phase, tokens)?;
    let end = request
        .start_position
        .checked_add(tokens)
        .ok_or_else(|| invalid("Qwen3.5 attention position range overflow"))?;
    if end > cache.capacity || i32::try_from(end).is_err() {
        return Err(invalid("Qwen3.5 attention append exceeds cache capacity"));
    }
    validate_tensor(
        request.normalized_hidden,
        ctx,
        storage,
        &[tokens, hidden_size],
        "normalized hidden",
    )?;
    validate_tensor(
        request.output,
        ctx,
        storage,
        &[tokens, hidden_size],
        "mixer output",
    )?;
    validate_attention_weights(ctx, request.weights, hidden_size)?;
    if request.weights.kv_cache_scales != cache.scales {
        return Err(invalid(
            "Qwen3.5 attention weights and cache metadata use different K/V scales",
        ));
    }
    Ok(tokens)
}

fn validate_attention_weights(
    ctx: &CudaContext,
    weights: &DeviceAttentionWeights<DeviceStaticFp8Linear>,
    hidden_size: usize,
) -> Result<()> {
    let storage = weights.q_norm.dtype();
    for (linear, input, output, label) in [
        (
            &weights.q_proj,
            hidden_size,
            ops::QWEN35_ATTENTION_Q_PROJECTION_WIDTH,
            "q+gate projection",
        ),
        (
            &weights.k_proj,
            hidden_size,
            ops::QWEN35_ATTENTION_KV_WIDTH,
            "key projection",
        ),
        (
            &weights.v_proj,
            hidden_size,
            ops::QWEN35_ATTENTION_KV_WIDTH,
            "value projection",
        ),
        (
            &weights.o_proj,
            ops::QWEN35_ATTENTION_Q_HEADS * ops::QWEN35_ATTENTION_HEAD_DIM,
            hidden_size,
            "output projection",
        ),
    ] {
        validate_fp8_linear(ctx, linear, input, output, label)?;
    }
    validate_tensor(
        &weights.q_norm,
        ctx,
        storage,
        &[ops::QWEN35_ATTENTION_HEAD_DIM],
        "zero-centered query norm",
    )?;
    validate_tensor(
        &weights.k_norm,
        ctx,
        storage,
        &[ops::QWEN35_ATTENTION_HEAD_DIM],
        "zero-centered key norm",
    )
}

fn validate_fp8_linear(
    ctx: &CudaContext,
    linear: &DeviceStaticFp8Linear,
    input_features: usize,
    output_features: usize,
    label: &str,
) -> Result<()> {
    if linear.input_features != input_features || linear.output_features != output_features {
        return Err(invalid(format!(
            "Qwen3.5 {label} expected {input_features}->{output_features}, got {}->{}",
            linear.input_features, linear.output_features
        )));
    }
    validate_tensor(
        &linear.weight,
        ctx,
        DType::F8E4M3,
        &[output_features, input_features],
        label,
    )?;
    validate_tensor(
        &linear.transposed,
        ctx,
        DType::F8E4M3,
        &[input_features, output_features],
        label,
    )
}

fn validate_cache_contract(
    geometry: AttentionGeometry,
    capacity: usize,
    scales: Option<KvCacheScales>,
    dtype: Qwen35KvCacheDType,
) -> Result<()> {
    validate_geometry(geometry)?;
    if capacity == 0 || i32::try_from(capacity).is_err() {
        return Err(invalid("Qwen3.5 BF16 cache capacity is invalid"));
    }
    match (dtype, scales) {
        (Qwen35KvCacheDType::Bf16, None) => Ok(()),
        (Qwen35KvCacheDType::Fp16, None) => Ok(()),
        (Qwen35KvCacheDType::Fp8Dynamic, None) => Ok(()),
        (Qwen35KvCacheDType::Fp8, Some(scales)) => validate_scales(scales),
        (Qwen35KvCacheDType::Fp8, None) => Err(invalid(
            "Qwen3.6 checkpoint has no FP8 KV calibration scales; use BF16 KV cache",
        )),
        (Qwen35KvCacheDType::Bf16, Some(_)) => Err(invalid(
            "Qwen3.6 BF16 KV cache must not carry fabricated FP8 scales",
        )),
        (Qwen35KvCacheDType::Fp16, Some(_)) => {
            Err(invalid("Qwen3.6 FP16 KV cache must not carry FP8 scales"))
        }
        (Qwen35KvCacheDType::Fp8Dynamic, Some(_)) => Err(invalid(
            "Qwen3.6 dynamic FP8 KV cache must not carry fixed scales",
        )),
    }
}

fn uses_triple_projection(
    storage: DType,
    rows: usize,
    persistent: bool,
    image_prefill: bool,
) -> bool {
    storage == DType::F16 && rows == 4 && persistent && !image_prefill
}

fn validate_full_attention_layer(layer_index: usize) -> Result<()> {
    if layer_index >= TARGET_LAYERS || (layer_index + 1) % FULL_ATTENTION_INTERVAL != 0 {
        return Err(invalid(format!(
            "Qwen3.5 layer {layer_index} is not one of the ten base full-attention layers"
        )));
    }
    Ok(())
}

fn validate_geometry(geometry: AttentionGeometry) -> Result<()> {
    let exact = geometry.query_heads == ops::QWEN35_ATTENTION_Q_HEADS
        && geometry.kv_heads == ops::QWEN35_ATTENTION_KV_HEADS
        && geometry.head_dim == ops::QWEN35_ATTENTION_HEAD_DIM
        && geometry.rotary_dim == ops::QWEN35_ATTENTION_ROTARY_DIM
        && geometry.query_projection_width == ops::QWEN35_ATTENTION_Q_PROJECTION_WIDTH
        && geometry.kv_projection_width == ops::QWEN35_ATTENTION_KV_WIDTH
        && geometry.output_gate;
    if !exact {
        return Err(invalid("unsupported Qwen3.5 full-attention geometry"));
    }
    Ok(())
}

fn validate_scales(scales: KvCacheScales) -> Result<()> {
    // These are already dequantization scales. Do not divide by 448 here.
    ops::Qwen35KvCacheScales {
        key: scales.key,
        value: scales.value,
    }
    .validate()
}

fn validate_phase_tokens(phase: DecoderPhase, tokens: usize) -> Result<()> {
    if tokens == 0 || i32::try_from(tokens).is_err() {
        return Err(invalid("Qwen3.5 attention input must contain tokens"));
    }
    if phase == DecoderPhase::Decode && tokens != 1 {
        return Err(invalid(
            "Qwen3.5 full-attention decode requires exactly one token",
        ));
    }
    Ok(())
}

fn validate_cache_device(ctx: &CudaContext, cache: &Qwen35AttentionCache) -> Result<()> {
    let dtype = cache.dtype.tensor_dtype();
    let (blocks, _) = cache_block_geometry(cache.capacity)?;
    if cache.blocks != blocks {
        return Err(invalid("Qwen3.5 cache block count does not match capacity"));
    }
    validate_tensor(
        &cache.key,
        ctx,
        dtype,
        &[
            cache.blocks,
            QWEN35_KV_CACHE_BLOCK_TOKENS,
            ops::QWEN35_ATTENTION_KV_HEADS,
            ops::QWEN35_ATTENTION_HEAD_DIM,
        ],
        "key cache",
    )?;
    validate_tensor(
        &cache.value,
        ctx,
        dtype,
        &[
            cache.blocks,
            QWEN35_KV_CACHE_BLOCK_TOKENS,
            ops::QWEN35_ATTENTION_KV_HEADS,
            ops::QWEN35_ATTENTION_HEAD_DIM,
        ],
        "value cache",
    )?;
    if cache.dtype == Qwen35KvCacheDType::Fp8Dynamic {
        let scale_shape = [
            cache.blocks,
            QWEN35_KV_CACHE_BLOCK_TOKENS,
            ops::QWEN35_ATTENTION_KV_HEADS,
        ];
        validate_tensor(
            cache
                .dynamic_key_scales
                .as_ref()
                .ok_or_else(|| invalid("missing dynamic K scales"))?,
            ctx,
            DType::F32,
            &scale_shape,
            "dynamic K scales",
        )?;
        validate_tensor(
            cache
                .dynamic_value_scales
                .as_ref()
                .ok_or_else(|| invalid("missing dynamic V scales"))?,
            ctx,
            DType::F32,
            &scale_shape,
            "dynamic V scales",
        )?;
    } else if cache.dynamic_key_scales.is_some() || cache.dynamic_value_scales.is_some() {
        return Err(invalid("non-dynamic cache must not carry per-token scales"));
    }
    Ok(())
}

fn validate_cache_pair(
    ctx: &CudaContext,
    source: &Qwen35AttentionCache,
    destination: &Qwen35AttentionCache,
    positions: &Range<usize>,
) -> Result<()> {
    validate_cache_device(ctx, source)?;
    validate_cache_device(ctx, destination)?;
    if source.layer_index != destination.layer_index
        || source.geometry != destination.geometry
        || source.scales != destination.scales
        || source.dtype != destination.dtype
    {
        return Err(invalid(
            "Qwen3.5 cache copy requires matching dtype, layer, geometry and metadata",
        ));
    }
    // Prefix snapshots are intentionally sized to the reusable prefix while
    // the live session is sized to prompt + output admission.  Their physical
    // block counts therefore need not match; each token row has the same
    // contiguous layout and the range check below proves that both buffers
    // contain the copied rows.
    if positions.start > positions.end
        || positions.end > source.capacity
        || positions.end > destination.capacity
    {
        return Err(invalid("Qwen3.5 cache copy range is out of bounds"));
    }
    Ok(())
}

fn cache_block_geometry(capacity: usize) -> Result<(usize, usize)> {
    if capacity == 0 {
        return Err(invalid("Qwen3.5 cache capacity must be non-zero"));
    }
    let blocks = capacity
        .checked_add(QWEN35_KV_CACHE_BLOCK_TOKENS - 1)
        .ok_or_else(|| invalid("Qwen3.5 cache block rounding overflow"))?
        / QWEN35_KV_CACHE_BLOCK_TOKENS;
    let physical_capacity = blocks
        .checked_mul(QWEN35_KV_CACHE_BLOCK_TOKENS)
        .ok_or_else(|| invalid("Qwen3.5 physical cache capacity overflow"))?;
    Ok((blocks, physical_capacity))
}

fn cache_byte_range(positions: Range<usize>, dtype: Qwen35KvCacheDType) -> Result<(usize, usize)> {
    if positions.start > positions.end {
        return Err(invalid("Qwen3.5 cache copy range is reversed"));
    }
    let row_bytes = ops::QWEN35_ATTENTION_KV_HEADS
        .checked_mul(ops::QWEN35_ATTENTION_HEAD_DIM)
        .and_then(|elements| elements.checked_mul(dtype.tensor_dtype().size_in_bytes()))
        .ok_or_else(|| invalid("Qwen3.5 cache row size overflow"))?;
    let offset = positions
        .start
        .checked_mul(row_bytes)
        .ok_or_else(|| invalid("Qwen3.5 cache copy offset overflow"))?;
    let len = (positions.end - positions.start)
        .checked_mul(row_bytes)
        .ok_or_else(|| invalid("Qwen3.5 cache copy length overflow"))?;
    Ok((offset, len))
}

fn text_position_values(start_position: usize, tokens: usize) -> Result<Vec<i32>> {
    validate_phase_tokens(DecoderPhase::Prefill, tokens)?;
    let end = start_position
        .checked_add(tokens)
        .ok_or_else(|| invalid("Qwen3.5 text position range overflow"))?;
    if end > i32::MAX as usize + 1 {
        return Err(invalid("Qwen3.5 text positions exceed i32"));
    }
    let row = (start_position..end)
        .map(|position| {
            i32::try_from(position)
                .map_err(|_| invalid("Qwen3.5 text position does not fit in i32"))
        })
        .collect::<Result<Vec<_>>>()?;
    let mut values = Vec::with_capacity(TEXT_POSITION_CHANNELS * tokens);
    for _ in 0..TEXT_POSITION_CHANNELS {
        values.extend_from_slice(&row);
    }
    Ok(values)
}

fn validate_tensor(
    tensor: &Tensor,
    ctx: &CudaContext,
    dtype: DType,
    shape: &[usize],
    label: &str,
) -> Result<()> {
    if tensor.device() != Device::Cuda(ctx.device_id())
        || tensor.dtype() != dtype
        || tensor.shape().dims() != shape
    {
        return Err(invalid(format!(
            "Qwen3.5 {label} expected CUDA:{} {dtype} {shape:?}, got {:?} {} {:?}",
            ctx.device_id(),
            tensor.device(),
            tensor.dtype(),
            tensor.shape().dims()
        )));
    }
    Ok(())
}

fn zeros(ctx: &CudaContext, shape: Vec<usize>, dtype: DType) -> Result<Tensor> {
    let bytes = shape
        .iter()
        .try_fold(dtype.size_in_bytes(), |bytes, dimension| {
            bytes.checked_mul(*dimension)
        })
        .ok_or_else(|| invalid("Qwen3.5 attention CUDA allocation size overflow"))?;
    Ok(
        CudaBuffer::alloc_zeros_async(bytes, ctx.device_id(), ctx.stream())
            .map_err(Error::Cuda)?
            .as_tensor(Shape::new(shape), dtype)
            .map_err(Error::Cuda)?,
    )
}

fn view(tensor: &Tensor, shape: Vec<usize>, dtype: DType) -> Result<Tensor> {
    CudaBuffer::from_tensor(tensor)
        .map_err(Error::Cuda)?
        .as_tensor(Shape::new(shape), dtype)
        .map_err(Error::Cuda)
}

/// View of the first `valid` rows of a physically contiguous
/// `[blocks, 128, kv_heads, head_dim]` cache, flattened to
/// `[1, valid, kv_heads, head_dim]` for `ops::kv_cache_attention`.
fn cache_prefix_view(
    cache: &Tensor,
    valid: usize,
    kv_heads: usize,
    head_dim: usize,
    dtype: DType,
) -> Result<Tensor> {
    let bytes = valid
        .checked_mul(kv_heads)
        .and_then(|elements| elements.checked_mul(head_dim))
        .and_then(|elements| elements.checked_mul(dtype.size_in_bytes()))
        .ok_or_else(|| invalid("Qwen3.5 cache prefix size overflow"))?;
    CudaBuffer::from_tensor(cache)
        .map_err(Error::Cuda)?
        .view(0, bytes)
        .map_err(Error::Cuda)?
        .as_tensor(Shape::new(vec![1, valid, kv_heads, head_dim]), dtype)
        .map_err(Error::Cuda)
}

fn invalid(message: impl Into<String>) -> Error {
    Error::Other(message.into())
}
