//! Qwen3.5-35B-A3B text-mixer adapters.
//!
//! The low-level Gated DeltaNet kernels are shared with other Qwen3.5-family
//! models.  This module fixes their otherwise generic shape parameters to the
//! exact 35B-A3B checkpoint geometry and defines the state hand-off between
//! prompt prefill and single-token decode.  Keeping that contract in one
//! place prevents a caller from accidentally running the 48-value-head
//! Qwen3.8 geometry against this checkpoint.
//!
//! Scope: these entry points begin after the four BF16 GDN projections
//! (`in_proj_qkv`, `in_proj_z`, `in_proj_a`, `in_proj_b`) and end before the
//! BF16 `out_proj`.  They are real device-resident mixer execution, not a
//! model stub.  The projection and residual orchestration belongs to the
//! model runtime.

use apxinf_core::{DType, Error, Result, Shape, Tensor};

use crate::ops::gemm::contracts::tensor_storage;
use crate::{transfers, CudaBuffer, CudaContext};

use super::qwen35_gdn_compat::{
    gdn_causal_conv_scan, gdn_causal_conv_step, gdn_causal_conv_verify, gdn_conv_prepare,
    gdn_decay_and_beta, gdn_decay_and_beta_seq, gdn_gated_norm, gdn_gated_norm_quantize,
    gdn_gated_norm_seq, gdn_gated_norm_seq_f16, gdn_l2_normalize_heads, gdn_l2_normalize_heads_seq,
    gdn_prefill, gdn_recurrent_scan, gdn_recurrent_step, gdn_recurrent_verify,
};

pub const QWEN35_GDN_KEY_HEADS: usize = 16;
pub const QWEN35_GDN_VALUE_HEADS: usize = 32;
pub const QWEN35_GDN_HEAD_DIM: usize = 128;
pub const QWEN35_GDN_CONV_WIDTH: usize = 4;
pub const QWEN35_GDN_Q_WIDTH: usize = QWEN35_GDN_KEY_HEADS * QWEN35_GDN_HEAD_DIM;
pub const QWEN35_GDN_VALUE_WIDTH: usize = QWEN35_GDN_VALUE_HEADS * QWEN35_GDN_HEAD_DIM;
pub const QWEN35_GDN_QKV_WIDTH: usize = 2 * QWEN35_GDN_Q_WIDTH + QWEN35_GDN_VALUE_WIDTH;
pub const QWEN35_GDN_SCAN_CHUNK: usize = 64;
pub const QWEN35_GDN_EPSILON: f32 = 1.0e-6;

/// Device state retained by every Qwen3.5 GDN layer.
///
/// `conv` is `[8192, 4]` F32, oldest sample first. `recurrent` is
/// `[32, 128, 128]` F32 in ApxInf's transposed `[value_head, value_dim,
/// key_dim]` layout.  The checkpoint/reference representation is
/// `[value_head, key_dim, value_dim]`; the two 128-wide axes are transposed at
/// import/export boundaries, never between prefill and decode.
pub struct Qwen35GdnState<'a> {
    pub conv: &'a Tensor,
    pub recurrent: &'a Tensor,
}

/// Per-token GDN states produced by a short recurrent sequence.
///
/// Row `i` contains the state after consuming token `i`. Speculative target
/// verification uses these checkpoints to publish an accepted prefix without
/// replaying the target model one token at a time.
pub struct Qwen35GdnStateCheckpoints<'a> {
    pub conv: &'a Tensor,
    pub recurrent: &'a Tensor,
}

/// Non-projection weights consumed by the GDN core.
pub struct Qwen35GdnCoreWeights<'a> {
    /// Checkpoint-native BF16 `[8192, 1, 4]` depthwise-convolution weight.
    pub conv: &'a Tensor,
    pub a_log: &'a Tensor,
    pub dt_bias: &'a Tensor,
    /// Gated RMSNorm uses this weight directly.  Unlike the decoder's
    /// non-gated RMSNorm, it does not use Qwen3.5's `(1 + weight)` convention.
    pub norm: &'a Tensor,
}

/// Caller-owned scratch/output tensors for one decode token.
pub struct Qwen35GdnDecodeScratch<'a> {
    pub convolved_qkv: &'a Tensor,
    pub decay: &'a Tensor,
    pub beta: &'a Tensor,
    /// BF16 `[4096]`, flattened exactly as expected by `out_proj`.
    pub core_output: &'a Tensor,
    /// BF16 `[4096]`, flattened exactly as expected by `out_proj`.
    pub gated_output: &'a Tensor,
}

/// One-token GDN core invocation.
pub struct Qwen35GdnDecodeArgs<'a> {
    /// BF16 `[8192]`, output of `in_proj_qkv`.
    pub projected_qkv: &'a Tensor,
    /// BF16 `[4096]`, output of `in_proj_z`.
    pub z: &'a Tensor,
    /// BF16 `[32]`, output of `in_proj_a`.
    pub a: &'a Tensor,
    /// BF16 `[32]`, output of `in_proj_b`.
    pub b: &'a Tensor,
    pub weights: Qwen35GdnCoreWeights<'a>,
    pub state: Qwen35GdnState<'a>,
    pub scratch: Qwen35GdnDecodeScratch<'a>,
}

/// Caller-owned scratch/output tensors for a prompt.
pub struct Qwen35GdnPrefillScratch<'a> {
    pub convolved_qkv: &'a Tensor,
    pub decay: &'a Tensor,
    pub beta: &'a Tensor,
    /// BF16 `[tokens, 4096]`, flattened exactly as expected by `out_proj`.
    pub core_output: &'a Tensor,
    /// BF16 `[tokens, 4096]`, flattened exactly as expected by `out_proj`.
    pub gated_output: &'a Tensor,
}

/// FP16 buffers and side tables the FlashInfer Cake prefill kernel consumes.
///
/// Supplied together or not at all. `None` means the device predates Blackwell
/// and prefill must take the exact per-token path.
pub struct Qwen35GdnCakeScratch<'a> {
    /// F16 `[tokens, 16, 128]`, L2-normalized by the prepare op.
    pub q16: &'a Tensor,
    /// F16 `[tokens, 16, 128]`, L2-normalized by the prepare op.
    pub k16: &'a Tensor,
    /// F16 `[tokens, 32, 128]`.
    pub v16: &'a Tensor,
    /// F16 `[tokens, 32, 128]`, the kernel's readout.
    pub out16: &'a Tensor,
    /// F32 `[tokens, 32]`, linear-space decay the kernel reads as its gate.
    pub alpha: &'a Tensor,
    /// I32 `[2]`, filled with `[0, tokens]` per call.
    pub cu_seqlens: &'a Tensor,
    /// Scratch sized by `gdn_prefill_workspace_bytes`.
    pub workspace: &'a Tensor,
}

/// Prompt GDN core invocation.
pub struct Qwen35GdnPrefillArgs<'a> {
    /// BF16 `[tokens, 8192]`, output of `in_proj_qkv`.
    pub projected_qkv: &'a Tensor,
    /// BF16 `[tokens, 4096]`, output of `in_proj_z`.
    pub z: &'a Tensor,
    /// BF16 `[tokens, 32]`, output of `in_proj_a`.
    pub a: &'a Tensor,
    /// BF16 `[tokens, 32]`, output of `in_proj_b`.
    pub b: &'a Tensor,
    pub weights: Qwen35GdnCoreWeights<'a>,
    pub state: Qwen35GdnState<'a>,
    /// Optional state history. When present, every row is written after the
    /// corresponding recurrent transition.
    pub checkpoints: Option<Qwen35GdnStateCheckpoints<'a>>,
    pub scratch: Qwen35GdnPrefillScratch<'a>,
    /// Present on Blackwell, where the chunked prefill kernel exists.
    pub cake: Option<Qwen35GdnCakeScratch<'a>>,
}

/// Advance one Qwen3.5 GDN layer by one token.
///
/// Every tensor's device, dtype, shape, and backing range are validated before
/// the first state mutation.  On success the convolution and recurrent states
/// both represent the supplied token, and `gated_output` is the BF16 `[4096]`
/// input to `out_proj`.
pub fn qwen35_gdn_decode(ctx: &CudaContext, args: &Qwen35GdnDecodeArgs<'_>) -> Result<()> {
    validate_decode(ctx, args)?;
    run_decode(
        ctx,
        args.projected_qkv,
        args.z,
        args.a,
        args.b,
        &args.weights,
        &args.state,
        &args.scratch,
        None,
        None,
    )
}

/// Decode with the exact rounded gated output also quantized for its projection.
pub fn qwen35_gdn_decode_quantized(
    ctx: &CudaContext,
    args: &Qwen35GdnDecodeArgs<'_>,
    quantized: &Tensor,
    input_scale: f32,
) -> Result<()> {
    qwen35_gdn_decode_quantized_with_z(ctx, args, quantized, input_scale, None)
}

/// With a deferred Z projection, capture it alongside the independent recurrent
/// update. The caller owns the projection and must supply disjoint Z storage
/// and read-only inputs retained for the lifetime of the graph.
pub fn qwen35_gdn_decode_quantized_with_z(
    ctx: &CudaContext,
    args: &Qwen35GdnDecodeArgs<'_>,
    quantized: &Tensor,
    input_scale: f32,
    project_z: Option<&dyn Fn() -> Result<()>>,
) -> Result<()> {
    validate_decode(ctx, args)?;
    if args.projected_qkv.dtype() != DType::F16
        || !input_scale.is_finite()
        || input_scale <= 0.0
        || !(1.0 / input_scale).is_finite()
    {
        return Err(invalid(
            "quantized GDN decode requires FP16 and finite scale",
        ));
    }
    tensor_storage(
        ctx,
        quantized,
        DType::F8E4M3,
        &[1, QWEN35_GDN_VALUE_HEADS, QWEN35_GDN_HEAD_DIM],
    )?;
    run_decode(
        ctx,
        args.projected_qkv,
        args.z,
        args.a,
        args.b,
        &args.weights,
        &args.state,
        &args.scratch,
        Some((quantized, input_scale)),
        project_z,
    )
}

/// Run a new prompt through one Qwen3.5 GDN layer.
///
/// The caller must provide zero-initialized state for a new sequence.  A prompt
/// The complete 64-token chunks of a prompt take the FlashInfer Cake kernel
/// when the device and its FP16 scratch are both present; a partial final chunk
/// continues through the exact recurrent path rather than padding, because
/// padding would corrupt the causal-convolution window and therefore the first
/// decoded token. Both paths leave byte-compatible state for
/// `qwen35_gdn_decode`.
///
/// The hand-written `gdn_chunk_scan` is deliberately *not* reachable from here.
/// Its single launch grows with the sequence -- measured 48 ms for one layer at
/// 2,048 tokens -- which on Thor's shared-SoC GPU trips channel recovery and
/// resets the whole board. It survives only as the test oracle this path is
/// checked against; see `ops::gdn_chunk_scan`.
///
/// This API deliberately does not expose an attention KV cache: GDN layers
/// carry the two states above, while only the model's ten full-attention
/// layers own FP8 K/V state.
pub fn qwen35_gdn_prefill(
    ctx: &CudaContext,
    tokens: usize,
    args: &Qwen35GdnPrefillArgs<'_>,
) -> Result<()> {
    qwen35_gdn_prefill_impl(ctx, tokens, args, None, None)
}

/// Target verification reads immutable committed recurrent state and saves
/// only the partial-accept prefixes. All checks precede convolution writes.
pub fn qwen35_gdn_verify_from_source(
    ctx: &CudaContext,
    tokens: usize,
    args: &Qwen35GdnPrefillArgs<'_>,
    source: &Tensor,
) -> Result<()> {
    qwen35_gdn_prefill_impl(ctx, tokens, args, Some(source), None)
}

/// Complete FP16 Cake prefill with the rounded gated output also quantized
/// for its static FP8 output projection. The ordinary prefill API is unchanged.
pub fn qwen35_gdn_prefill_quantized(
    ctx: &CudaContext,
    tokens: usize,
    args: &Qwen35GdnPrefillArgs<'_>,
    quantized: &Tensor,
    input_scale: f32,
) -> Result<()> {
    qwen35_gdn_prefill_impl(ctx, tokens, args, None, Some((quantized, input_scale, true)))
}

/// Complete FP16 Cake prefill for a projection that consumes only E4M3.
/// The gated_output scratch is left untouched.
pub fn qwen35_gdn_prefill_quantized_only(
    ctx: &CudaContext,
    tokens: usize,
    args: &Qwen35GdnPrefillArgs<'_>,
    quantized: &Tensor,
    input_scale: f32,
) -> Result<()> {
    qwen35_gdn_prefill_impl(ctx, tokens, args, None, Some((quantized, input_scale, false)))
}

fn qwen35_gdn_prefill_impl(
    ctx: &CudaContext,
    tokens: usize,
    args: &Qwen35GdnPrefillArgs<'_>,
    source: Option<&Tensor>,
    quantized: Option<(&Tensor, f32, bool)>,
) -> Result<()> {
    let storage = super::mlp::storage_dtype(args.projected_qkv)?;
    let conv_storage = if storage == DType::F16 {
        DType::F16
    } else {
        DType::F32
    };
    validate_prefill(ctx, tokens, args)?;
    if let Some((quantized, input_scale, _)) = quantized {
        if storage != DType::F16
            || (tokens < QWEN35_GDN_SCAN_CHUNK || tokens % QWEN35_GDN_SCAN_CHUNK != 0)
            || args.cake.is_none()
            || args.checkpoints.is_some()
            || source.is_some()
            || !input_scale.is_finite()
            || input_scale <= 0.0
            || !(1.0 / input_scale).is_finite()
        {
            return Err(invalid(
                "quantized GDN prefill requires complete FP16 Cake rows and finite scale",
            ));
        }
        // Validate the extra destination before convolution or recurrent state changes.
        tensor_storage(
            ctx,
            quantized,
            DType::F8E4M3,
            &[tokens, QWEN35_GDN_VALUE_HEADS, QWEN35_GDN_HEAD_DIM],
        )?;
    }

    if let Some(source) = source {
        let checkpoints = args
            .checkpoints
            .as_ref()
            .ok_or_else(|| invalid("GDN storage policy requires verifier checkpoints"))?;
        if !(2..=4).contains(&tokens) {
            return Err(invalid("GDN verifier storage policy requires2..4 rows"));
        }
        super::gdn::validate_verify_storage_alignment(args.state.recurrent, checkpoints.recurrent)?;
        {
            super::gdn::validate_verify_source(
                ctx,
                source,
                args.state.recurrent,
                &[
                    args.state.conv,
                    args.state.recurrent,
                    args.scratch.convolved_qkv,
                    args.scratch.decay,
                    args.scratch.beta,
                    args.scratch.core_output,
                    args.scratch.gated_output,
                    checkpoints.conv,
                    checkpoints.recurrent,
                ],
            )?;
        }
    }

    if let Some(checkpoints) = args.checkpoints.as_ref() {
        // Target verification is only four rows, but the old path launched
        // every single-token primitive four times and copied both GDN states
        // after each row. These sequence kernels keep each recurrent row in
        // registers across all verifier tokens while preserving identical
        // post-row checkpoints for partial acceptance.
        let conv_weight = conv_weight_view(args.weights.conv)?;
        gdn_causal_conv_verify(
            ctx,
            args.state.conv,
            args.projected_qkv,
            &conv_weight,
            args.scratch.convolved_qkv,
            checkpoints.conv,
            tokens,
        )?;
        gdn_l2_normalize_heads_seq(
            ctx,
            args.scratch.convolved_qkv,
            tokens,
            QWEN35_GDN_KEY_HEADS,
            QWEN35_GDN_HEAD_DIM,
            QWEN35_GDN_QKV_WIDTH,
            0,
            QWEN35_GDN_EPSILON,
        )?;
        gdn_l2_normalize_heads_seq(
            ctx,
            args.scratch.convolved_qkv,
            tokens,
            QWEN35_GDN_KEY_HEADS,
            QWEN35_GDN_HEAD_DIM,
            QWEN35_GDN_QKV_WIDTH,
            QWEN35_GDN_Q_WIDTH,
            QWEN35_GDN_EPSILON,
        )?;
        gdn_decay_and_beta_seq(
            ctx,
            args.a,
            args.b,
            args.weights.a_log,
            args.weights.dt_bias,
            args.scratch.decay,
            args.scratch.beta,
            tokens,
            QWEN35_GDN_VALUE_HEADS,
        )?;
        let core_output = element_view(
            args.scratch.core_output,
            0,
            vec![tokens, QWEN35_GDN_VALUE_HEADS, QWEN35_GDN_HEAD_DIM],
            storage,
        )?;
        if let Some(source) = source {
            super::gdn::gdn_recurrent_verify_from_source(
                ctx,
                args.state.recurrent,
                args.scratch.convolved_qkv,
                args.scratch.decay,
                args.scratch.beta,
                &core_output,
                checkpoints.recurrent,
                tokens,
                QWEN35_GDN_VALUE_HEADS,
                QWEN35_GDN_KEY_HEADS,
                [0, QWEN35_GDN_Q_WIDTH, 2 * QWEN35_GDN_Q_WIDTH],
                QWEN35_GDN_QKV_WIDTH,
                source,
            )?;
        } else {
            gdn_recurrent_verify(
                ctx,
                args.state.recurrent,
                args.scratch.convolved_qkv,
                args.scratch.decay,
                args.scratch.beta,
                &core_output,
                checkpoints.recurrent,
                tokens,
                QWEN35_GDN_VALUE_HEADS,
                QWEN35_GDN_KEY_HEADS,
                [0, QWEN35_GDN_Q_WIDTH, 2 * QWEN35_GDN_Q_WIDTH],
                QWEN35_GDN_QKV_WIDTH,
            )?;
        }
        let z = element_view(
            args.z,
            0,
            vec![tokens, QWEN35_GDN_VALUE_HEADS, QWEN35_GDN_HEAD_DIM],
            storage,
        )?;
        let gated_output = element_view(
            args.scratch.gated_output,
            0,
            vec![tokens, QWEN35_GDN_VALUE_HEADS, QWEN35_GDN_HEAD_DIM],
            storage,
        )?;
        return gdn_gated_norm_seq(
            ctx,
            &core_output,
            &z,
            args.weights.norm,
            &gated_output,
            tokens,
            QWEN35_GDN_VALUE_HEADS,
            QWEN35_GDN_HEAD_DIM,
            QWEN35_GDN_EPSILON,
        );
    }

    let exact_start = if let (Some(cake), None) = (args.cake.as_ref(), args.checkpoints.as_ref()) {
        // Cake consumes complete 64-token scan chunks.  A variable-length
        // prompt used to send the *entire* sequence through the scalar
        // recurrent fallback whenever it had a partial final chunk (AIOS
        // tool-result turns are typically about 430 rows).  Advance every
        // complete chunk with Cake, then continue from the exact state with
        // only the short tail below.  This never pads the sequence, so the
        // convolution window and recurrent state retain their exact causal
        // semantics.
        let cake_tokens = tokens / QWEN35_GDN_SCAN_CHUNK * QWEN35_GDN_SCAN_CHUNK;
        if cake_tokens == 0 {
            0
        } else {
            let a = element_view(
                args.a,
                0,
                vec![cake_tokens, QWEN35_GDN_VALUE_HEADS],
                storage,
            )?;
            let b = element_view(
                args.b,
                0,
                vec![cake_tokens, QWEN35_GDN_VALUE_HEADS],
                storage,
            )?;
            let decay = element_view(
                args.scratch.decay,
                0,
                vec![cake_tokens, QWEN35_GDN_VALUE_HEADS],
                DType::F32,
            )?;
            let beta = element_view(
                args.scratch.beta,
                0,
                vec![cake_tokens, QWEN35_GDN_VALUE_HEADS],
                DType::F32,
            )?;
            let projected_qkv = element_view(
                args.projected_qkv,
                0,
                vec![cake_tokens, QWEN35_GDN_QKV_WIDTH],
                storage,
            )?;
            let q16 = element_view(
                cake.q16,
                0,
                vec![cake_tokens, QWEN35_GDN_KEY_HEADS, QWEN35_GDN_HEAD_DIM],
                DType::F16,
            )?;
            let k16 = element_view(
                cake.k16,
                0,
                vec![cake_tokens, QWEN35_GDN_KEY_HEADS, QWEN35_GDN_HEAD_DIM],
                DType::F16,
            )?;
            let v16 = element_view(
                cake.v16,
                0,
                vec![cake_tokens, QWEN35_GDN_VALUE_HEADS, QWEN35_GDN_HEAD_DIM],
                DType::F16,
            )?;
            let out16 = element_view(
                cake.out16,
                0,
                vec![cake_tokens, QWEN35_GDN_VALUE_HEADS, QWEN35_GDN_HEAD_DIM],
                DType::F16,
            )?;
            let alpha = element_view(
                cake.alpha,
                0,
                vec![cake_tokens, QWEN35_GDN_VALUE_HEADS],
                DType::F32,
            )?;

            gdn_decay_and_beta_seq(
                ctx,
                &a,
                &b,
                args.weights.a_log,
                args.weights.dt_bias,
                &decay,
                &beta,
                cake_tokens,
                QWEN35_GDN_VALUE_HEADS,
            )?;
            let conv_weight = conv_weight_view(args.weights.conv)?;
            gdn_conv_prepare(
                ctx,
                &projected_qkv,
                &conv_weight,
                args.state.conv,
                &q16,
                &k16,
                &v16,
                &decay,
                &alpha,
                cake_tokens,
                QWEN35_GDN_KEY_HEADS,
                QWEN35_GDN_VALUE_HEADS,
                QWEN35_GDN_EPSILON,
            )?;
            // Generate the two offsets on the consumer stream. A pageable
            // host upload would synchronize the stream at every GDN layer.
            let offsets = tensor_storage(ctx, cake.cu_seqlens, DType::I32, &[2])?;
            let end = i32::try_from(cake_tokens)
                .map_err(|_| invalid("Qwen3.5 GDN prompt exceeds i32"))?;
            unsafe {
                crate::ffi::check_cuda(crate::ffi::abi::gdn::apxinf_gdn_single_sequence_offsets(
                    offsets.ptr(),
                    end,
                    ctx.stream().handle(),
                ))
                .map_err(Error::Cuda)?;
            }
            gdn_prefill(
                ctx,
                &q16,
                &k16,
                &v16,
                &out16,
                &alpha,
                &beta,
                cake.cu_seqlens,
                args.state.recurrent,
                cake.workspace,
                cake_tokens,
                QWEN35_GDN_KEY_HEADS,
                QWEN35_GDN_VALUE_HEADS,
                1,
                1.0 / (QWEN35_GDN_HEAD_DIM as f32).sqrt(),
            )?;
            let z = element_view(
                args.z,
                0,
                vec![cake_tokens, QWEN35_GDN_VALUE_HEADS, QWEN35_GDN_HEAD_DIM],
                storage,
            )?;
            let gated_output = element_view(
                args.scratch.gated_output,
                0,
                vec![cake_tokens, QWEN35_GDN_VALUE_HEADS, QWEN35_GDN_HEAD_DIM],
                storage,
            )?;
            if let Some((quantized, input_scale, store_rounded)) = quantized {
                gdn_gated_norm_quantize(
                    ctx,
                    &out16,
                    &z,
                    args.weights.norm,
                    store_rounded.then_some(&gated_output),
                    quantized,
                    QWEN35_GDN_EPSILON,
                    input_scale,
                )?;
            } else {
                gdn_gated_norm_seq_f16(
                    ctx,
                    &out16,
                    &z,
                    args.weights.norm,
                    &gated_output,
                    cake_tokens,
                    QWEN35_GDN_VALUE_HEADS,
                    QWEN35_GDN_HEAD_DIM,
                    QWEN35_GDN_EPSILON,
                )?;
            }
            cake_tokens
        }
    } else {
        0
    };

    if exact_start == tokens {
        return Ok(());
    }

    // Independent preparation can cover the partial chunk together, while each
    // recurrent row advances tokens in the original scalar arithmetic order.
    let tail = tokens - exact_start;
    if storage == DType::F16
        && args.cake.is_some()
        && args.checkpoints.is_none()
        && source.is_none()
        && quantized.is_none()
        && (2..=63).contains(&tail)
    {
        let projected = element_view(
            args.projected_qkv,
            exact_start * QWEN35_GDN_QKV_WIDTH,
            vec![tail, QWEN35_GDN_QKV_WIDTH],
            storage,
        )?;
        let convolved = element_view(
            args.scratch.convolved_qkv,
            exact_start * QWEN35_GDN_QKV_WIDTH,
            vec![tail, QWEN35_GDN_QKV_WIDTH],
            storage,
        )?;
        let a = element_view(
            args.a,
            exact_start * QWEN35_GDN_VALUE_HEADS,
            vec![tail, QWEN35_GDN_VALUE_HEADS],
            storage,
        )?;
        let b = element_view(
            args.b,
            exact_start * QWEN35_GDN_VALUE_HEADS,
            vec![tail, QWEN35_GDN_VALUE_HEADS],
            storage,
        )?;
        let decay = element_view(
            args.scratch.decay,
            exact_start * QWEN35_GDN_VALUE_HEADS,
            vec![tail, QWEN35_GDN_VALUE_HEADS],
            DType::F32,
        )?;
        let beta = element_view(
            args.scratch.beta,
            exact_start * QWEN35_GDN_VALUE_HEADS,
            vec![tail, QWEN35_GDN_VALUE_HEADS],
            DType::F32,
        )?;
        let core = element_view(
            args.scratch.core_output,
            exact_start * QWEN35_GDN_VALUE_WIDTH,
            vec![tail, QWEN35_GDN_VALUE_HEADS, QWEN35_GDN_HEAD_DIM],
            storage,
        )?;
        let z = element_view(
            args.z,
            exact_start * QWEN35_GDN_VALUE_WIDTH,
            vec![tail, QWEN35_GDN_VALUE_HEADS, QWEN35_GDN_HEAD_DIM],
            storage,
        )?;
        let gated = element_view(
            args.scratch.gated_output,
            exact_start * QWEN35_GDN_VALUE_WIDTH,
            vec![tail, QWEN35_GDN_VALUE_HEADS, QWEN35_GDN_HEAD_DIM],
            storage,
        )?;
        let weight = conv_weight_view(args.weights.conv)?;
        gdn_causal_conv_scan(ctx, args.state.conv, &projected, &weight, &convolved, tail)?;
        gdn_l2_normalize_heads_seq(
            ctx,
            &convolved,
            tail,
            2 * QWEN35_GDN_KEY_HEADS,
            QWEN35_GDN_HEAD_DIM,
            QWEN35_GDN_QKV_WIDTH,
            0,
            QWEN35_GDN_EPSILON,
        )?;
        gdn_decay_and_beta_seq(
            ctx,
            &a,
            &b,
            args.weights.a_log,
            args.weights.dt_bias,
            &decay,
            &beta,
            tail,
            QWEN35_GDN_VALUE_HEADS,
        )?;
        gdn_recurrent_scan(
            ctx,
            args.state.recurrent,
            &convolved,
            &decay,
            &beta,
            &core,
            tail,
            QWEN35_GDN_VALUE_HEADS,
            QWEN35_GDN_KEY_HEADS,
            [0, QWEN35_GDN_Q_WIDTH, 2 * QWEN35_GDN_Q_WIDTH],
            QWEN35_GDN_QKV_WIDTH,
        )?;
        return gdn_gated_norm_seq(
            ctx,
            &core,
            &z,
            args.weights.norm,
            &gated,
            tail,
            QWEN35_GDN_VALUE_HEADS,
            QWEN35_GDN_HEAD_DIM,
            QWEN35_GDN_EPSILON,
        );
    }

    // Exact correctness path for a partial scan chunk.  It is intentionally
    // slower, but does not invent padding tokens or damage the decode state.
    for token in exact_start..tokens {
        let scratch = Qwen35GdnDecodeScratch {
            convolved_qkv: &row_view(
                args.scratch.convolved_qkv,
                token,
                QWEN35_GDN_QKV_WIDTH,
                vec![QWEN35_GDN_QKV_WIDTH],
                storage,
            )?,
            decay: &row_view(
                args.scratch.decay,
                token,
                QWEN35_GDN_VALUE_HEADS,
                vec![QWEN35_GDN_VALUE_HEADS],
                DType::F32,
            )?,
            beta: &row_view(
                args.scratch.beta,
                token,
                QWEN35_GDN_VALUE_HEADS,
                vec![QWEN35_GDN_VALUE_HEADS],
                DType::F32,
            )?,
            core_output: &row_view(
                args.scratch.core_output,
                token,
                QWEN35_GDN_VALUE_WIDTH,
                vec![QWEN35_GDN_VALUE_WIDTH],
                storage,
            )?,
            gated_output: &row_view(
                args.scratch.gated_output,
                token,
                QWEN35_GDN_VALUE_WIDTH,
                vec![QWEN35_GDN_VALUE_WIDTH],
                storage,
            )?,
        };
        run_decode(
            ctx,
            &row_view(
                args.projected_qkv,
                token,
                QWEN35_GDN_QKV_WIDTH,
                vec![QWEN35_GDN_QKV_WIDTH],
                storage,
            )?,
            &row_view(
                args.z,
                token,
                QWEN35_GDN_VALUE_WIDTH,
                vec![QWEN35_GDN_VALUE_WIDTH],
                storage,
            )?,
            &row_view(
                args.a,
                token,
                QWEN35_GDN_VALUE_HEADS,
                vec![QWEN35_GDN_VALUE_HEADS],
                storage,
            )?,
            &row_view(
                args.b,
                token,
                QWEN35_GDN_VALUE_HEADS,
                vec![QWEN35_GDN_VALUE_HEADS],
                storage,
            )?,
            &args.weights,
            &args.state,
            &scratch,
            None,
            None,
        )?;
        if let Some(checkpoints) = args.checkpoints.as_ref() {
            let conv = row_view(
                checkpoints.conv,
                token,
                QWEN35_GDN_QKV_WIDTH * QWEN35_GDN_CONV_WIDTH,
                vec![QWEN35_GDN_QKV_WIDTH, QWEN35_GDN_CONV_WIDTH],
                conv_storage,
            )?;
            let recurrent = row_view(
                checkpoints.recurrent,
                token,
                QWEN35_GDN_VALUE_HEADS * QWEN35_GDN_HEAD_DIM * QWEN35_GDN_HEAD_DIM,
                vec![
                    QWEN35_GDN_VALUE_HEADS,
                    QWEN35_GDN_HEAD_DIM,
                    QWEN35_GDN_HEAD_DIM,
                ],
                DType::F32,
            )?;
            transfers::copy_cuda_to_cuda(ctx, args.state.conv, &conv)?;
            transfers::copy_cuda_to_cuda(ctx, args.state.recurrent, &recurrent)?;
        }
    }
    Ok(())
}

// Called after validate_decode. The packed window and tap loads require
// eight-byte alignment. Retain serial ordering for overlapping views.
fn try_decode_conv_norm_gates(
    ctx: &CudaContext,
    projected_qkv: &Tensor,
    a: &Tensor,
    b: &Tensor,
    weights: &Qwen35GdnCoreWeights<'_>,
    state: &Qwen35GdnState<'_>,
    scratch: &Qwen35GdnDecodeScratch<'_>,
) -> Result<bool> {
    let tensors = [
        state.conv,
        projected_qkv,
        weights.conv,
        scratch.convolved_qkv,
        a,
        b,
        weights.a_log,
        weights.dt_bias,
        scratch.decay,
        scratch.beta,
    ];
    let mut ptrs = [std::ptr::null_mut(); 10];
    for (i, tensor) in tensors.iter().enumerate() {
        let buffer = CudaBuffer::from_tensor(tensor).map_err(Error::Cuda)?;
        ptrs[i] = buffer.ptr();
        let start = ptrs[i] as usize;
        for j in 0..i {
            let other = ptrs[j] as usize;
            if start < other + tensors[j].dtype().size_in_bytes() * tensors[j].numel()
                && other < start + tensor.dtype().size_in_bytes() * tensor.numel()
            {
                return Ok(false);
            }
        }
    }
    if (ptrs[0] as usize | ptrs[2] as usize) & 7 != 0 {
        return Ok(false);
    }
    unsafe {
        crate::ffi::check_cuda(crate::ffi::abi::gdn::apxinf_qwen35_decode_conv_norm_gates(
            ptrs[0],
            ptrs[1],
            ptrs[2],
            ptrs[3],
            ptrs[4],
            ptrs[5],
            ptrs[6],
            ptrs[7],
            ptrs[8],
            ptrs[9],
            QWEN35_GDN_EPSILON,
            ctx.stream().handle(),
        ))
        .map_err(Error::Cuda)?;
    }
    Ok(true)
}

fn run_recurrence(
    ctx: &CudaContext,
    projected_qkv: &Tensor,
    a: &Tensor,
    b: &Tensor,
    weights: &Qwen35GdnCoreWeights<'_>,
    state: &Qwen35GdnState<'_>,
    scratch: &Qwen35GdnDecodeScratch<'_>,
    quantized: bool,
    core_output: &Tensor,
) -> Result<()> {
    let storage = super::mlp::storage_dtype(projected_qkv)?;
    let q = element_view(
        scratch.convolved_qkv,
        0,
        vec![QWEN35_GDN_KEY_HEADS, QWEN35_GDN_HEAD_DIM],
        storage,
    )?;
    let k = element_view(
        scratch.convolved_qkv,
        QWEN35_GDN_Q_WIDTH,
        vec![QWEN35_GDN_KEY_HEADS, QWEN35_GDN_HEAD_DIM],
        storage,
    )?;
    let v = element_view(
        scratch.convolved_qkv,
        2 * QWEN35_GDN_Q_WIDTH,
        vec![QWEN35_GDN_VALUE_HEADS, QWEN35_GDN_HEAD_DIM],
        storage,
    )?;
    if !quantized
        || !try_decode_conv_norm_gates(ctx, projected_qkv, a, b, weights, state, scratch)?
    {
        let conv_weight = conv_weight_view(weights.conv)?;
        gdn_causal_conv_step(
            ctx,
            state.conv,
            projected_qkv,
            &conv_weight,
            scratch.convolved_qkv,
        )?;

        if storage == DType::F16 {
            let qk = element_view(
                scratch.convolved_qkv,
                0,
                vec![2 * QWEN35_GDN_KEY_HEADS, QWEN35_GDN_HEAD_DIM],
                storage,
            )?;
            gdn_l2_normalize_heads(ctx, &qk, QWEN35_GDN_EPSILON)?;
        } else {
            gdn_l2_normalize_heads(ctx, &q, QWEN35_GDN_EPSILON)?;
            gdn_l2_normalize_heads(ctx, &k, QWEN35_GDN_EPSILON)?;
        }
        gdn_decay_and_beta(
            ctx,
            a,
            b,
            weights.a_log,
            weights.dt_bias,
            scratch.decay,
            scratch.beta,
        )?;
    }
    gdn_recurrent_step(
        ctx,
        state.recurrent,
        &q,
        &k,
        &v,
        scratch.decay,
        scratch.beta,
        core_output,
        QWEN35_GDN_KEY_HEADS,
    )
}

fn run_decode(
    ctx: &CudaContext,
    projected_qkv: &Tensor,
    z: &Tensor,
    a: &Tensor,
    b: &Tensor,
    weights: &Qwen35GdnCoreWeights<'_>,
    state: &Qwen35GdnState<'_>,
    scratch: &Qwen35GdnDecodeScratch<'_>,
    quantized: Option<(&Tensor, f32)>,
    project_z: Option<&dyn Fn() -> Result<()>>,
) -> Result<()> {
    let storage = super::mlp::storage_dtype(projected_qkv)?;
    let core_output = element_view(
        scratch.core_output,
        0,
        vec![QWEN35_GDN_VALUE_HEADS, QWEN35_GDN_HEAD_DIM],
        storage,
    )?;
    let recur = || {
        run_recurrence(
            ctx, projected_qkv, a, b, weights, state, scratch,
            quantized.is_some(), &core_output,
        )
    };
    if let Some(project) = project_z {
        if !crate::capture_independent(ctx, &mut (), |_| recur(), |_| project())? {
            project()?;
            recur()?;
        }
    } else {
        recur()?;
    }
    let z = element_view(
        z,
        0,
        vec![QWEN35_GDN_VALUE_HEADS, QWEN35_GDN_HEAD_DIM],
        storage,
    )?;
    let gated_output = element_view(
        scratch.gated_output,
        0,
        vec![QWEN35_GDN_VALUE_HEADS, QWEN35_GDN_HEAD_DIM],
        storage,
    )?;
    if let Some((quantized, input_scale)) = quantized {
        let dims = vec![1, QWEN35_GDN_VALUE_HEADS, QWEN35_GDN_HEAD_DIM];
        let input = element_view(&core_output, 0, dims.clone(), storage)?;
        let gate = element_view(&z, 0, dims.clone(), storage)?;
        let output = element_view(&gated_output, 0, dims, storage)?;
        return gdn_gated_norm_quantize(
            ctx,
            &input,
            &gate,
            weights.norm,
            Some(&output),
            quantized,
            QWEN35_GDN_EPSILON,
            input_scale,
        );
    }
    gdn_gated_norm(
        ctx,
        &core_output,
        &z,
        weights.norm,
        &gated_output,
        QWEN35_GDN_EPSILON,
    )
}

fn validate_decode(ctx: &CudaContext, args: &Qwen35GdnDecodeArgs<'_>) -> Result<()> {
    validate_common(
        ctx,
        &args.weights,
        &args.state,
        args.projected_qkv,
        &[QWEN35_GDN_QKV_WIDTH],
        args.z,
        &[QWEN35_GDN_VALUE_WIDTH],
        args.a,
        &[QWEN35_GDN_VALUE_HEADS],
        args.b,
        &[QWEN35_GDN_VALUE_HEADS],
        args.scratch.convolved_qkv,
        &[QWEN35_GDN_QKV_WIDTH],
        args.scratch.decay,
        &[QWEN35_GDN_VALUE_HEADS],
        args.scratch.beta,
        &[QWEN35_GDN_VALUE_HEADS],
        args.scratch.core_output,
        &[QWEN35_GDN_VALUE_WIDTH],
        args.scratch.gated_output,
        &[QWEN35_GDN_VALUE_WIDTH],
    )
}

fn validate_prefill(
    ctx: &CudaContext,
    tokens: usize,
    args: &Qwen35GdnPrefillArgs<'_>,
) -> Result<()> {
    let storage = super::mlp::storage_dtype(args.projected_qkv)?;
    let conv_storage = if storage == DType::F16 {
        DType::F16
    } else {
        DType::F32
    };
    if tokens == 0 || tokens > i32::MAX as usize {
        return Err(invalid(
            "Qwen3.5 GDN prefill requires a positive i32 token count",
        ));
    }
    validate_common(
        ctx,
        &args.weights,
        &args.state,
        args.projected_qkv,
        &[tokens, QWEN35_GDN_QKV_WIDTH],
        args.z,
        &[tokens, QWEN35_GDN_VALUE_WIDTH],
        args.a,
        &[tokens, QWEN35_GDN_VALUE_HEADS],
        args.b,
        &[tokens, QWEN35_GDN_VALUE_HEADS],
        args.scratch.convolved_qkv,
        &[tokens, QWEN35_GDN_QKV_WIDTH],
        args.scratch.decay,
        &[tokens, QWEN35_GDN_VALUE_HEADS],
        args.scratch.beta,
        &[tokens, QWEN35_GDN_VALUE_HEADS],
        args.scratch.core_output,
        &[tokens, QWEN35_GDN_VALUE_WIDTH],
        args.scratch.gated_output,
        &[tokens, QWEN35_GDN_VALUE_WIDTH],
    )?;
    if let Some(checkpoints) = args.checkpoints.as_ref() {
        tensor_storage(
            ctx,
            checkpoints.conv,
            conv_storage,
            &[tokens, QWEN35_GDN_QKV_WIDTH, QWEN35_GDN_CONV_WIDTH],
        )?;
        tensor_storage(
            ctx,
            checkpoints.recurrent,
            DType::F32,
            &[
                tokens,
                QWEN35_GDN_VALUE_HEADS,
                QWEN35_GDN_HEAD_DIM,
                QWEN35_GDN_HEAD_DIM,
            ],
        )?;
    }
    // The Cake buffers are only read on the chunk-aligned fast path, but
    // validating them up front keeps the "nothing mutates before every tensor
    // is checked" contract that the per-token path also relies on.
    if let Some(cake) = args.cake.as_ref() {
        let key_dims = [tokens, QWEN35_GDN_KEY_HEADS, QWEN35_GDN_HEAD_DIM];
        let value_dims = [tokens, QWEN35_GDN_VALUE_HEADS, QWEN35_GDN_HEAD_DIM];
        for (tensor, dtype, shape) in [
            (cake.q16, DType::F16, &key_dims[..]),
            (cake.k16, DType::F16, &key_dims[..]),
            (cake.v16, DType::F16, &value_dims[..]),
            (cake.out16, DType::F16, &value_dims[..]),
            (
                cake.alpha,
                DType::F32,
                &[tokens, QWEN35_GDN_VALUE_HEADS][..],
            ),
            (cake.cu_seqlens, DType::I32, &[2][..]),
        ] {
            tensor_storage(ctx, tensor, dtype, shape)?;
        }
        if cake.workspace.device() != apxinf_core::Device::Cuda(ctx.device_id()) {
            return Err(invalid("Qwen3.5 GDN Cake workspace is on another device"));
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn validate_common(
    ctx: &CudaContext,
    weights: &Qwen35GdnCoreWeights<'_>,
    state: &Qwen35GdnState<'_>,
    projected_qkv: &Tensor,
    projected_qkv_shape: &[usize],
    z: &Tensor,
    z_shape: &[usize],
    a: &Tensor,
    a_shape: &[usize],
    b: &Tensor,
    b_shape: &[usize],
    convolved_qkv: &Tensor,
    convolved_qkv_shape: &[usize],
    decay: &Tensor,
    decay_shape: &[usize],
    beta: &Tensor,
    beta_shape: &[usize],
    core_output: &Tensor,
    core_output_shape: &[usize],
    gated_output: &Tensor,
    gated_output_shape: &[usize],
) -> Result<()> {
    let storage = super::mlp::storage_dtype(projected_qkv)?;
    let conv_storage = if storage == DType::F16 {
        DType::F16
    } else {
        DType::F32
    };
    for (tensor, dtype, shape) in [
        (projected_qkv, storage, projected_qkv_shape),
        (z, storage, z_shape),
        (a, storage, a_shape),
        (b, storage, b_shape),
        (
            weights.conv,
            storage,
            &[QWEN35_GDN_QKV_WIDTH, 1, QWEN35_GDN_CONV_WIDTH],
        ),
        (
            weights.a_log,
            if storage == DType::F16 {
                DType::F32
            } else {
                storage
            },
            &[QWEN35_GDN_VALUE_HEADS],
        ),
        (weights.dt_bias, storage, &[QWEN35_GDN_VALUE_HEADS]),
        (weights.norm, storage, &[QWEN35_GDN_HEAD_DIM]),
        (
            state.conv,
            conv_storage,
            &[QWEN35_GDN_QKV_WIDTH, QWEN35_GDN_CONV_WIDTH],
        ),
        (
            state.recurrent,
            DType::F32,
            &[
                QWEN35_GDN_VALUE_HEADS,
                QWEN35_GDN_HEAD_DIM,
                QWEN35_GDN_HEAD_DIM,
            ],
        ),
        (convolved_qkv, storage, convolved_qkv_shape),
        (decay, DType::F32, decay_shape),
        (beta, DType::F32, beta_shape),
        (core_output, storage, core_output_shape),
        (gated_output, storage, gated_output_shape),
    ] {
        tensor_storage(ctx, tensor, dtype, shape)?;
    }
    Ok(())
}

fn row_view(
    tensor: &Tensor,
    row: usize,
    row_elements: usize,
    shape: Vec<usize>,
    dtype: DType,
) -> Result<Tensor> {
    element_view(tensor, row * row_elements, shape, dtype)
}

fn conv_weight_view(tensor: &Tensor) -> Result<Tensor> {
    let storage = super::mlp::storage_dtype(tensor)?;
    element_view(
        tensor,
        0,
        vec![QWEN35_GDN_QKV_WIDTH, QWEN35_GDN_CONV_WIDTH],
        storage,
    )
}

fn element_view(
    tensor: &Tensor,
    element_offset: usize,
    shape: Vec<usize>,
    dtype: DType,
) -> Result<Tensor> {
    let element = dtype.size_in_bytes();
    let bytes = shape
        .iter()
        .try_fold(element, |bytes, dim| bytes.checked_mul(*dim))
        .ok_or_else(|| invalid("Qwen3.5 GDN tensor view size overflow"))?;
    let offset = element_offset
        .checked_mul(element)
        .ok_or_else(|| invalid("Qwen3.5 GDN tensor view offset overflow"))?;
    CudaBuffer::from_tensor(tensor)
        .map_err(Error::Cuda)?
        .view(offset, bytes)
        .map_err(Error::Cuda)?
        .as_tensor(Shape::new(shape), dtype)
        .map_err(Error::Cuda)
}

fn invalid(message: impl Into<String>) -> Error {
    Error::Other(message.into())
}
