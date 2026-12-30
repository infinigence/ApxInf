//! Executable CUDA slices of the Qwen3.5 text path.
//!
//! These kernels back the registered [`crate::llm_trait::LlmTrait`] runtime,
//! including the target full-attention/FP8-KV backend and BF16 MTP executor.
//! Together with `decoder`/`session`, they keep inputs,
//! intermediates, GDN state, routing, expert output, and logits on CUDA and use
//! only cuda-new's safe L3 interfaces.

use apxinf_core::{DType, Device, Error, Result, Shape, Tensor};
use apxinf_cuda_new::{
    ops, transfers, CudaBuffer, CudaContext, EdgeNvfp4MoeArgs, EdgeNvfp4MoeWeights,
    Nvfp4ExpertProjection, RoutedMoeAddSharedArgs, RoutedMoeCombineArgs, RoutedMoeConfig,
    RoutedMoeNvfp4ExpertsArgs, RoutedMoeRouteArgs, RoutedMoeRouteTopkArgs,
};

use super::device_weights::{
    DeviceGdnWeights, DeviceNvfp4Linear, DeviceNvfp4Moe, DeviceNvfp4RoutedExperts,
    DeviceStaticFp8Linear, Qwen35DeviceWeights,
};
use super::execution::Qwen35MoeActivation;

pub(super) fn copy_half_storage(ctx: &CudaContext, input: &Tensor, output: &Tensor) -> Result<()> {
    if !matches!(input.dtype(), DType::BF16 | DType::F16)
        || !matches!(output.dtype(), DType::BF16 | DType::F16)
    {
        return Err(invalid("half storage copy requires FP16/BF16 operands"));
    }
    if input.dtype() == output.dtype() {
        transfers::copy_cuda_to_cuda(ctx, input, output)
    } else {
        ops::cast(ctx, input, output)
    }
}

const NVFP4_BLOCK_SIZE: u32 = 16;

/// Stable buffers for checkpoint embedding and final normalization/head.
///
/// `logits` intentionally contains every row. This preserves the required
/// `LlmTrait::forward -> [sequence, vocab]` contract; the generation-oriented
/// prefill path projects only the final row separately.
#[derive(Debug)]
pub struct TextBoundaryScratch {
    token_ids: Tensor,
    hidden: Tensor,
    normalized: Tensor,
    logits: Tensor,
    tokens: usize,
    hidden_size: usize,
    vocab_size: usize,
}

impl TextBoundaryScratch {
    pub fn new(
        ctx: &CudaContext,
        tokens: usize,
        hidden_size: usize,
        vocab_size: usize,
    ) -> Result<Self> {
        Self::with_storage(ctx, tokens, hidden_size, vocab_size, DType::BF16)
    }

    pub fn with_storage(
        ctx: &CudaContext,
        tokens: usize,
        hidden_size: usize,
        vocab_size: usize,
        storage: DType,
    ) -> Result<Self> {
        if tokens == 0 || hidden_size == 0 || vocab_size == 0 {
            return Err(invalid("Qwen3.5 text boundary dimensions must be non-zero"));
        }
        Ok(Self {
            token_ids: zeros(ctx, vec![tokens], DType::I32)?,
            hidden: zeros(ctx, vec![tokens, hidden_size], storage)?,
            normalized: zeros(ctx, vec![tokens, hidden_size], storage)?,
            logits: zeros(ctx, vec![tokens, vocab_size], storage)?,
            tokens,
            hidden_size,
            vocab_size,
        })
    }

    pub fn write_token_ids(&self, ctx: &CudaContext, token_ids: &[u32]) -> Result<()> {
        if token_ids.len() != self.tokens {
            return Err(invalid(format!(
                "Qwen3.5 token count mismatch: prepared {}, got {}",
                self.tokens,
                token_ids.len()
            )));
        }
        let token_ids = token_ids
            .iter()
            .map(|&token| {
                i32::try_from(token)
                    .map_err(|_| invalid(format!("Qwen3.5 token ID {token} exceeds i32")))
            })
            .collect::<Result<Vec<_>>>()?;
        let host = Tensor::from_i32(vec![self.tokens], &token_ids)?;
        transfers::copy_cpu_to_cuda_on_stream(ctx, host, &self.token_ids)
    }

    /// Run checkpoint embedding lookup into resident hidden storage.
    pub fn embed(&self, ctx: &CudaContext, weights: &Qwen35DeviceWeights) -> Result<()> {
        let storage = self.hidden.dtype();
        validate_tensor(
            &weights.embedding,
            ctx,
            storage,
            &[self.vocab_size, self.hidden_size],
            "embedding",
        )?;
        ops::embedding_gather(ctx, &weights.embedding, &self.token_ids, &self.hidden)
    }

    /// Apply the final RMSNorm and untied language head on CUDA.
    pub fn finish(
        &mut self,
        ctx: &CudaContext,
        weights: &Qwen35DeviceWeights,
        eps: f32,
    ) -> Result<()> {
        let storage = self.hidden.dtype();
        validate_tensor(
            &weights.final_norm,
            ctx,
            storage,
            &[self.hidden_size],
            "final norm",
        )?;
        if weights.lm_head.input_features != self.hidden_size
            || weights.lm_head.output_features != self.vocab_size
        {
            return Err(invalid("Qwen3.6 lm_head geometry mismatch"));
        }
        // Qwen3.5's ordinary RMSNorm is zero-centered: the checkpoint stores
        // a delta and the effective affine is `(1 + weight)` in F32 before the
        // BF16 output cast. `ops::mlp::rms_norm` implements that exact rule;
        // the generic `ops::rms_norm` semantic multiplies by `weight` directly
        // and is therefore not interchangeable here.
        zero_centered_rms_norm(
            ctx,
            &self.hidden,
            &weights.final_norm,
            &self.normalized,
            eps,
        )?;
        project_lm_head(ctx, &weights.lm_head, &self.normalized, &mut self.logits)
    }

    pub fn hidden(&self) -> &Tensor {
        &self.hidden
    }

    pub fn hidden_mut(&mut self) -> &mut Tensor {
        &mut self.hidden
    }

    pub fn logits(&self) -> &Tensor {
        &self.logits
    }
}

/// Project BF16 hidden rows with checkpoint NVFP4 weights through GEMM.
/// Weight decoding, row tiling and kernel selection remain backend details.
pub(crate) fn project_lm_head(
    ctx: &CudaContext,
    head: &DeviceNvfp4Linear,
    input: &Tensor,
    output: &mut Tensor,
) -> Result<()> {
    let weight = head
        .a16
        .as_ref()
        .ok_or_else(|| invalid("Qwen3.6 lm_head W4A16 layout is unavailable"))?;
    if let Some(prepared) = &weight.prepared {
        return ops::gemm(
            ctx,
            ops::GemmArgs::prepared_weight_only(input, prepared, &weight.global_scale, output),
        );
    }
    ops::gemm(
        ctx,
        ops::GemmArgs::weight_only_block_quantized(
            input,
            &weight.qweight,
            &weight.block_scales,
            &weight.global_scale,
            output,
        ),
    )
}

pub(crate) fn quantize_static_fp8(
    ctx: &CudaContext,
    input: &Tensor,
    quantized: &Tensor,
    scale: f32,
) -> Result<()> {
    ops::quantize_activation_per_tensor(ctx, input, quantized, scale)
}

pub(crate) fn project_static_fp8_prequantized(
    ctx: &CudaContext,
    weight: &DeviceStaticFp8Linear,
    quantized: &Tensor,
    output: &mut Tensor,
    rows: usize,
    scalar_projection_order: bool,
) -> Result<()> {
    if rows == 1
        || ((2..=4).contains(&rows) && (scalar_projection_order || output.dtype() == DType::F16))
    {
        ops::scaled_gemv(ctx, &weight.weight, quantized, output, weight.alpha)
    } else {
        let mut args = ops::GemmArgs::new(quantized, &weight.transposed, output);
        args.quantization = ops::GemmQuantization::Fp8UnitScale;
        args.alpha = weight.alpha;
        ops::gemm(ctx, args)
    }
}

pub(crate) fn project_static_fp8(
    ctx: &CudaContext,
    weight: &DeviceStaticFp8Linear,
    input: &Tensor,
    quantized: &Tensor,
    output: &mut Tensor,
    rows: usize,
    scalar_projection_order: bool,
) -> Result<()> {
    quantize_static_fp8(ctx, input, quantized, weight.input_scale)?;
    project_static_fp8_prequantized(
        ctx,
        weight,
        quantized,
        output,
        rows,
        scalar_projection_order,
    )
}

// Batched verification retains the established BF16 gate reductions before
// forming recurrent or shared-expert gates, while batching independent rows.
fn project_bf16_gate(
    ctx: &CudaContext,
    input: &Tensor,
    weight: &Tensor,
    output: &mut Tensor,
    rows: usize,
    scalar_order: bool,
) -> Result<()> {
    let mut args = ops::GemmArgs::new(input, weight, output);
    if scalar_order && rows > 1 {
        args.policy.numerics = ops::GemmNumerics::LegacyCublas;
    }
    ops::gemm(ctx, args)
}

/// Stable, capture-compatible scratch for one base routed-MoE invocation.
///
/// The `expert_*` / `act_*` / `inter_*` fields back either the experimental
/// per-expert cuBLASLt path or the shared expert paired with the SM110 Edge
/// routed kernel. Unsupported builds keep the original warp-kernel fallback.
pub struct BaseMoeScratch {
    router_logits: Tensor,
    expert_ids: Tensor,
    expert_weights: Tensor,
    assignment_expert_ids: Tensor,
    assignment_token_ids: Tensor,
    assignment_slots: Tensor,
    token_assignment_indices: Tensor,
    assignment_weights: Tensor,
    expert_offsets: Tensor,
    // None only for an expanded-output decoder that cannot run the reference path.
    route_intermediate: Option<Tensor>,
    shared_intermediate: Tensor,
    assignment_output: Tensor,
    shared_output: Tensor,
    shared_gate_logits: Tensor,
    pub(super) scalar_projection_order: bool,
    output: Tensor,
    /// Per-expert gate+up interleaved workspace.  The first half is gate output,
    /// the second half is up output; `ops::swiglu` consumes this layout.
    expert_fused: Option<Tensor>,
    /// Packed activations use token rows for shared-only work and route rows otherwise.
    act_packed: Option<Tensor>,
    /// Block scales for the per-expert quantised activation, `[routes, hidden/16]` F8E4M3.
    act_scales: Option<Tensor>,
    /// Packed intermediate follows the activation row count.
    inter_packed: Option<Tensor>,
    /// Block scales for the per-expert quantised intermediate, `[routes, intermediate/16]` F8E4M3.
    inter_scales: Option<Tensor>,
    /// CuTeDSL scratch required by the SM110 TensorRT-Edge-LLM provider.
    edge_workspace: Option<CudaBuffer>,
    tokens: usize,
    hidden: usize,
    experts: usize,
    top_k: usize,
    intermediate: usize,
}

impl BaseMoeScratch {
    pub fn new(
        ctx: &CudaContext,
        tokens: usize,
        hidden: usize,
        experts: usize,
        top_k: usize,
        intermediate: usize,
    ) -> Result<Self> {
        Self::with_storage(
            ctx,
            tokens,
            hidden,
            experts,
            top_k,
            intermediate,
            DType::BF16,
        )
    }

    pub fn with_storage(
        ctx: &CudaContext,
        tokens: usize,
        hidden: usize,
        experts: usize,
        top_k: usize,
        intermediate: usize,
        storage: DType,
    ) -> Result<Self> {
        Self::allocate(
            ctx,
            tokens,
            hidden,
            RoutedMoeConfig::new(experts, top_k),
            intermediate,
            storage,
            false,
        )
    }

    /// Decoder layers always consume the MoE result in a residual operation.
    /// Keep a full workspace for decode, BF16 and reference execution.
    pub(super) fn for_residual(
        ctx: &CudaContext,
        tokens: usize,
        hidden: usize,
        experts: usize,
        top_k: usize,
        intermediate: usize,
        storage: DType,
    ) -> Result<Self> {
        let expanded_only = ops::fused_routed_moe_available()
            && Self::expanded_residual(storage, tokens)
            && (hidden, experts, top_k, intermediate) == (2048, 256, 8, 512);
        Self::allocate(
            ctx,
            tokens,
            hidden,
            RoutedMoeConfig::new(experts, top_k),
            intermediate,
            storage,
            expanded_only,
        )
    }

    fn expanded_residual(storage: DType, tokens: usize) -> bool {
        storage == DType::F16 && tokens > 4
    }

    fn allocate(
        ctx: &CudaContext,
        tokens: usize,
        hidden: usize,
        config: RoutedMoeConfig,
        intermediate: usize,
        storage: DType,
        expanded_only: bool,
    ) -> Result<Self> {
        config.validate()?;
        let (experts, top_k) = (config.experts, config.top_k);
        if tokens == 0 || hidden == 0 || intermediate == 0 {
            return Err(invalid("Qwen3.5 routed-MoE dimensions must be non-zero"));
        }
        if hidden % NVFP4_BLOCK_SIZE as usize != 0 || intermediate % NVFP4_BLOCK_SIZE as usize != 0
        {
            return Err(invalid(
                "Qwen3.5 routed-MoE hidden widths must be divisible by 16",
            ));
        }
        let routes = tokens
            .checked_mul(top_k)
            .ok_or_else(|| invalid("Qwen3.5 routed-MoE route count overflow"))?;
        // The Edge provider owns routed quantization. Only the shared expert
        // uses these three per-row buffers in the expanded decoder path.
        let edge_ok = ops::fused_routed_moe_available();
        let quant_rows = if expanded_only { tokens } else { routes };
        let edge_workspace = edge_ok
            .then(|| {
                let size = if expanded_only {
                    ops::moe::fused_routed_moe_expanded_workspace_size
                } else {
                    ops::fused_routed_moe_workspace_size
                };
                let bytes = size(config, tokens, hidden, intermediate)?;
                CudaBuffer::alloc(bytes, ctx.device_id()).map_err(Error::Cuda)
            })
            .transpose()?;
        Ok(Self {
            router_logits: zeros(ctx, vec![tokens, experts], storage)?,
            expert_ids: zeros(ctx, vec![tokens, top_k], DType::I32)?,
            expert_weights: zeros(ctx, vec![tokens, top_k], DType::F32)?,
            assignment_expert_ids: zeros(ctx, vec![routes], DType::I32)?,
            assignment_token_ids: zeros(ctx, vec![routes], DType::I32)?,
            assignment_slots: zeros(ctx, vec![routes], DType::I32)?,
            token_assignment_indices: zeros(ctx, vec![routes], DType::I32)?,
            assignment_weights: zeros(ctx, vec![routes], DType::F32)?,
            expert_offsets: zeros(ctx, vec![experts + 1], DType::I32)?,
            route_intermediate: (!expanded_only)
                .then(|| zeros(ctx, vec![routes, intermediate], storage))
                .transpose()?,
            shared_intermediate: zeros(ctx, vec![tokens, intermediate], storage)?,
            assignment_output: zeros(ctx, vec![routes, hidden], storage)?,
            shared_output: zeros(ctx, vec![tokens, hidden], storage)?,
            shared_gate_logits: zeros(ctx, vec![tokens, 1], storage)?,
            output: zeros(ctx, vec![tokens, hidden], storage)?,
            scalar_projection_order: false,
            expert_fused: Some(zeros(ctx, vec![quant_rows, 2 * intermediate], storage)?),
            act_packed: Some(zeros(ctx, vec![quant_rows, hidden / 2], DType::E2M1Pair)?),
            act_scales: if edge_ok {
                let bytes = ops::block_scale_buffer_bytes(tokens, hidden, NVFP4_BLOCK_SIZE)?;
                Some(zeros(ctx, vec![bytes], DType::F8E4M3)?)
            } else {
                Some(zeros(ctx, vec![quant_rows, hidden / 16], DType::F8E4M3)?)
            },
            inter_packed: Some(zeros(ctx, vec![quant_rows, intermediate / 2], DType::E2M1Pair)?),
            inter_scales: if edge_ok {
                let bytes = ops::block_scale_buffer_bytes(tokens, intermediate, NVFP4_BLOCK_SIZE)?;
                Some(zeros(ctx, vec![bytes], DType::F8E4M3)?)
            } else {
                Some(zeros(ctx, vec![quant_rows, intermediate / 16], DType::F8E4M3)?)
            },
            edge_workspace,
            tokens,
            hidden,
            experts,
            top_k,
            intermediate,
        })
    }

    /// Execute router, deterministic top-k assignment, routed/shared NVFP4
    /// SwiGLU experts, shared gating, and weighted combine entirely on CUDA.
    pub fn run(
        &mut self,
        ctx: &CudaContext,
        weights: &DeviceNvfp4Moe,
        input: &Tensor,
    ) -> Result<()> {
        self.run_impl(ctx, weights, input, None, None)
    }

    /// Add the rounded MoE result into a caller-owned residual.
    pub fn run_add_residual(
        &mut self,
        ctx: &CudaContext,
        weights: &DeviceNvfp4Moe,
        input: &Tensor,
        residual: &Tensor,
    ) -> Result<()> {
        if self.output.dtype() == DType::F16
            && matches!(&weights.routed_experts, DeviceNvfp4RoutedExperts::Edge(_))
        {
            validate_tensor(
                residual,
                ctx,
                DType::F16,
                &[self.tokens, self.hidden],
                "MoE residual",
            )?;
            let mut residual = view(residual, vec![self.tokens, self.hidden], DType::F16)?;
            self.run_impl(ctx, weights, input, Some(&mut residual), None)
        } else {
            self.run(ctx, weights, input)?;
            ops::add_into(ctx, &self.output, residual)
        }
    }

    /// The normalized input is dead after the shared gate projection. Reuse
    /// its storage for the next layer only after this MoE consumes it.
    pub(super) fn prefill_residual_norm(
        &mut self,
        ctx: &CudaContext,
        weights: &DeviceNvfp4Moe,
        normalized: &Tensor,
        residual: &Tensor,
        next_weight: &Tensor,
        epsilon: f32,
    ) -> Result<()> {
        if Self::expanded_residual(self.output.dtype(), self.tokens)
            && matches!(&weights.routed_experts, DeviceNvfp4RoutedExperts::Edge(_))
        {
            validate_tensor(residual, ctx, DType::F16, &[self.tokens, self.hidden], "MoE residual")?;
            let mut hidden = view(residual, vec![self.tokens, self.hidden], DType::F16)?;
            self.run_impl(ctx, weights, normalized, Some(&mut hidden), Some((next_weight, epsilon)))
        } else {
            self.run_add_residual(ctx, weights, normalized, residual)?;
            ops::mlp::rms_norm(ctx, residual, next_weight, normalized, epsilon)
        }
    }

    fn run_impl(
        &mut self,
        ctx: &CudaContext,
        weights: &DeviceNvfp4Moe,
        input: &Tensor,
        mut residual: Option<&mut Tensor>,
        next_norm: Option<(&Tensor, f32)>,
    ) -> Result<()> {
        let storage = self.output.dtype();
        self.validate(ctx, weights, input)?;
        let expanded = residual.is_some() && Self::expanded_residual(storage, self.tokens);
        if self.route_intermediate.is_none()
            && !(expanded && matches!(&weights.routed_experts, DeviceNvfp4RoutedExperts::Edge(_)))
        {
            return Err(invalid("decoder MoE scratch requires an expanded Edge residual"));
        }
        let config = RoutedMoeConfig::new(self.experts, self.top_k);
        let nvfp4_ok = weights.activation == Qwen35MoeActivation::Nvfp4;

        ops::gemm(
            ctx,
            ops::GemmArgs::new(input, &weights.router.weight, &mut self.router_logits),
        )?;
        // M1/M4 are the verified production shapes for the independent
        // routed/shared FFN capture. Eager and prepare execution remain serial.
        if matches!(self.tokens, 1 | 4) {
            if let DeviceNvfp4RoutedExperts::Edge(edge) = &weights.routed_experts {
                if self.run_edge_capture_fork(ctx, weights, edge, input, residual.as_deref_mut())? {
                    return Ok(());
                }
            }
        }
        if matches!(&weights.routed_experts, DeviceNvfp4RoutedExperts::Edge(_)) {
            ops::routed_moe_route_topk(
                ctx,
                RoutedMoeRouteTopkArgs {
                    config,
                    logits: &self.router_logits,
                    expert_ids: &mut self.expert_ids,
                    expert_weights: &mut self.expert_weights,
                },
            )?;
        } else {
            ops::routed_moe_route(
                ctx,
                RoutedMoeRouteArgs {
                    config,
                    logits: &self.router_logits,
                    expert_ids: &mut self.expert_ids,
                    expert_weights: &mut self.expert_weights,
                    assignment_expert_ids: &mut self.assignment_expert_ids,
                    assignment_token_ids: &mut self.assignment_token_ids,
                    assignment_slots: &mut self.assignment_slots,
                    token_assignment_indices: &mut self.token_assignment_indices,
                    assignment_weights: &mut self.assignment_weights,
                    expert_offsets: &mut self.expert_offsets,
                },
            )?;
        }
        if let DeviceNvfp4RoutedExperts::Edge(edge) = &weights.routed_experts {
            let workspace = self
                .edge_workspace
                .as_ref()
                .ok_or_else(|| invalid("SM110 Edge NVFP4 workspace is unavailable"))?;
            // Diagnostic only, default off. The decode layout kernel
            // (`small_batch_setup_kernel`, tokens <= 4) writes only the live
            // `tokens * top_k` permutation slots and leaves the padded
            // remainder of `permuted_m` untouched, unlike the prefill
            // `build_layout_kernel` which fills padding with -1 behind a
            // barrier. `permuted_m` is 32,640 for a single decode token, so
            // 32,632 slots carry whatever the previous call left behind.
            // Setting APXINF_QWEN35_MOE_WS_POISON=<byte> fills the whole
            // workspace before every MoE call; if two runs with different
            // poison bytes produce different tokens, the generated FC1/FC2
            // kernels are reading past `tile_limit`.
            if let Some(byte) = std::env::var("APXINF_QWEN35_MOE_WS_POISON")
                .ok()
                .and_then(|value| value.parse::<u8>().ok())
            {
                workspace
                    .memset_async(i32::from(byte), workspace.len(), ctx.stream())
                    .map_err(Error::Cuda)?;
            }
            let mut routed_output = CudaBuffer::from_tensor(&self.assignment_output)
                .map_err(Error::Cuda)?
                .view(
                    0,
                    self.tokens
                        * self.hidden
                        * storage.size_in_bytes()
                        * if expanded { 8 } else { 1 },
                )
                .map_err(Error::Cuda)?
                .as_tensor(
                    Shape::new(if expanded {
                        vec![self.tokens, 8, self.hidden]
                    } else {
                        vec![self.tokens, self.hidden]
                    }),
                    storage,
                )
                .map_err(Error::Cuda)?;
            (if expanded {
                ops::fused_routed_moe_expanded
            } else {
                ops::fused_routed_moe
            })(
                ctx,
                EdgeNvfp4MoeArgs {
                    config,
                    intermediate: self.intermediate,
                    input,
                    expert_ids: &self.expert_ids,
                    expert_weights: &self.expert_weights,
                    weights: EdgeNvfp4MoeWeights {
                        fc1_weight: &edge.fc1_weight,
                        fc1_scales: &edge.fc1_scales,
                        fc1_alpha: &edge.fc1_alpha,
                        input_global_scale: &edge.input_global_scale,
                        fc2_weight: &edge.fc2_weight,
                        fc2_scales: &edge.fc2_scales,
                        fc2_alpha: &edge.fc2_alpha,
                        down_input_scale: &edge.down_input_scale,
                    },
                    workspace,
                    output: &mut routed_output,
                },
            )?;
            self.run_shared_nvfp4(ctx, weights, input)?;
            project_bf16_gate(
                ctx,
                input,
                &weights.shared_expert_gate.weight,
                &mut self.shared_gate_logits,
                self.tokens,
                self.scalar_projection_order,
            )?;
            let shared_gate_logits = view(&self.shared_gate_logits, vec![self.tokens], storage)?;
            if let Some((weight, epsilon)) = next_norm {
                return ops::routed_moe_finish_norm(
                    ctx,
                    RoutedMoeAddSharedArgs {
                        routed_output: &routed_output,
                        shared_output: &self.shared_output,
                        shared_gate_logits: &shared_gate_logits,
                        output: residual.ok_or_else(|| invalid("missing prefill residual"))?,
                    },
                    weight,
                    input,
                    epsilon,
                );
            }
            return (if expanded {
                ops::routed_moe_reduce_shared_residual
            } else if residual.is_some() {
                ops::routed_moe_add_shared_residual
            } else {
                ops::routed_moe_add_shared
            })(
                ctx,
                RoutedMoeAddSharedArgs {
                    routed_output: &routed_output,
                    shared_output: &self.shared_output,
                    shared_gate_logits: &shared_gate_logits,
                    output: residual.unwrap_or(&mut self.output),
                },
            );
        }

        let route_intermediate = self
            .route_intermediate
            .as_mut()
            .ok_or_else(|| invalid("reference MoE intermediate is unavailable"))?;
        let (expert_gate, expert_up, expert_down) = match &weights.routed_experts {
            DeviceNvfp4RoutedExperts::Reference { gate, up, down } => (gate, up, down),
            DeviceNvfp4RoutedExperts::Edge(_) => unreachable!(),
        };
        if let (
            true,
            Some(expert_fused),
            Some(act_packed),
            Some(act_scales),
            Some(inter_packed),
            Some(inter_scales),
        ) = (
            nvfp4_ok,
            self.expert_fused.as_ref(),
            self.act_packed.as_ref(),
            self.act_scales.as_ref(),
            self.inter_packed.as_ref(),
            self.inter_scales.as_ref(),
        ) {
            // --- NVFP4 cuBLASLt per-expert path ---
            // D2H the expert offsets and per-expert scales so the CPU loop knows
            // how many tokens each expert owns and what its per-tensor alpha is.
            let host_offsets = transfers::to_cpu(&self.expert_offsets)?;
            let off: Vec<i32> = host_offsets.as_i32()?.to_vec();
            let host_scales = transfers::to_cpu(&expert_gate.input_scales)?;
            let input_scales: Vec<f32> = host_scales.as_f32()?.to_vec();
            let host_ws2_gate = transfers::to_cpu(&expert_gate.weight_scales_2)?;
            let ws2_gate: Vec<f32> = host_ws2_gate.as_f32()?.to_vec();
            let host_ws2_up = transfers::to_cpu(&expert_up.weight_scales_2)?;
            let ws2_up: Vec<f32> = host_ws2_up.as_f32()?.to_vec();
            let host_ws2_down = transfers::to_cpu(&expert_down.weight_scales_2)?;
            let ws2_down: Vec<f32> = host_ws2_down.as_f32()?.to_vec();

            fn nvfp4_gemm_expert(
                ctx: &CudaContext,
                a: &Tensor,
                a_s: &Tensor,
                b: &Tensor,
                b_s: &Tensor,
                alpha: f32,
                out: &mut Tensor,
            ) -> Result<()> {
                let args =
                    ops::GemmArgs::block_quantized(a, a_s, b, b_s, NVFP4_BLOCK_SIZE, alpha, out);
                ops::gemm(ctx, args)
            }

            // ---------- routed experts ----------
            for e in 0..self.experts {
                let start = off[e] as usize;
                let end = off.get(e + 1).copied().unwrap_or(0) as usize;
                let expert_tokens = end.saturating_sub(start);
                if expert_tokens == 0 {
                    continue;
                }
                let alpha_gate = input_scales[e] * ws2_gate[e];
                let alpha_up = input_scales[e] * ws2_up[e];
                let alpha_down = input_scales[e] * ws2_down[e];

                let ids_view = i32_slice(&self.assignment_token_ids, start, expert_tokens)?;
                let gather_offset = start * self.hidden * storage.size_in_bytes();
                let gather_bytes = expert_tokens * self.hidden * storage.size_in_bytes();
                let gather_out = CudaBuffer::from_tensor(&self.assignment_output)
                    .map_err(Error::Cuda)?
                    .view(gather_offset, gather_bytes)
                    .map_err(Error::Cuda)?
                    .as_tensor(Shape::new(vec![expert_tokens, self.hidden]), storage)
                    .map_err(Error::Cuda)?;
                ops::embedding_gather(ctx, input, &ids_view, &gather_out)?;
                // After gather, the expert's input is in the assignment_output
                // slice. Quantise it in-place inside the per-expert packed
                // workspace, then gate/up → swiglu → down writes the final
                // result back over the same slice.
                let packed_view = view(
                    act_packed,
                    vec![expert_tokens, self.hidden / 2],
                    DType::E2M1Pair,
                )?;
                let scales_view = view(
                    act_scales,
                    vec![expert_tokens, self.hidden / 16],
                    DType::F8E4M3,
                )?;
                ops::block_quantize(
                    ctx,
                    ops::BlockQuantizationArgs::activation(
                        &gather_out,
                        &packed_view,
                        &scales_view,
                        input_scales[e],
                        NVFP4_BLOCK_SIZE,
                        ops::ScaleLayout::RowMajor,
                    ),
                )?;

                let gw = expert_weight_view(
                    &expert_gate.packed_weight,
                    e,
                    self.intermediate,
                    self.hidden / 2,
                    DType::E2M1Pair,
                )?;
                let gws = expert_weight_view(
                    &expert_gate.block_scales,
                    e,
                    self.intermediate,
                    self.hidden / 16,
                    DType::F8E4M3,
                )?;
                let uw = expert_weight_view(
                    &expert_up.packed_weight,
                    e,
                    self.intermediate,
                    self.hidden / 2,
                    DType::E2M1Pair,
                )?;
                let uws = expert_weight_view(
                    &expert_up.block_scales,
                    e,
                    self.intermediate,
                    self.hidden / 16,
                    DType::F8E4M3,
                )?;
                let dw = expert_weight_view(
                    &expert_down.packed_weight,
                    e,
                    self.hidden,
                    self.intermediate / 2,
                    DType::E2M1Pair,
                )?;
                let dws = expert_weight_view(
                    &expert_down.block_scales,
                    e,
                    self.hidden,
                    self.intermediate / 16,
                    DType::F8E4M3,
                )?;

                let mut gate_out = view(
                    expert_fused,
                    vec![expert_tokens, self.intermediate],
                    storage,
                )?;
                nvfp4_gemm_expert(
                    ctx,
                    &packed_view,
                    &scales_view,
                    &gw,
                    &gws,
                    alpha_gate,
                    &mut gate_out,
                )?;
                let up_offset_bytes = expert_tokens * self.intermediate * storage.size_in_bytes();
                let mut up_out = CudaBuffer::from_tensor(expert_fused)
                    .map_err(Error::Cuda)?
                    .view(
                        up_offset_bytes,
                        expert_tokens * self.intermediate * storage.size_in_bytes(),
                    )
                    .map_err(Error::Cuda)?
                    .as_tensor(Shape::new(vec![expert_tokens, self.intermediate]), storage)
                    .map_err(Error::Cuda)?;
                nvfp4_gemm_expert(
                    ctx,
                    &packed_view,
                    &scales_view,
                    &uw,
                    &uws,
                    alpha_up,
                    &mut up_out,
                )?;

                let mut inter_out = view(
                    route_intermediate,
                    vec![expert_tokens, self.intermediate],
                    storage,
                )?;
                ops::swiglu_split(ctx, &gate_out, &up_out, &mut inter_out)?;

                let inter_p = view(
                    inter_packed,
                    vec![expert_tokens, self.intermediate / 2],
                    DType::E2M1Pair,
                )?;
                let inter_s = view(
                    inter_scales,
                    vec![expert_tokens, self.intermediate / 16],
                    DType::F8E4M3,
                )?;
                ops::block_quantize(
                    ctx,
                    ops::BlockQuantizationArgs::activation(
                        &inter_out,
                        &inter_p,
                        &inter_s,
                        1.0,
                        NVFP4_BLOCK_SIZE,
                        ops::ScaleLayout::RowMajor,
                    ),
                )?;

                let mut down_out = CudaBuffer::from_tensor(&self.assignment_output)
                    .map_err(Error::Cuda)?
                    .view(gather_offset, gather_bytes)
                    .map_err(Error::Cuda)?
                    .as_tensor(Shape::new(vec![expert_tokens, self.hidden]), storage)
                    .map_err(Error::Cuda)?;
                nvfp4_gemm_expert(
                    ctx,
                    &inter_p,
                    &inter_s,
                    &dw,
                    &dws,
                    alpha_down,
                    &mut down_out,
                )?;
            }

            // ---------- shared expert ----------
            let s_alpha_gate = weights.shared_gate.input_scale;
            let s_alpha_up = weights.shared_up.input_scale;
            let s_alpha_down = weights.shared_down.input_scale;

            let s_packed = view(
                act_packed,
                vec![self.tokens, self.hidden / 2],
                DType::E2M1Pair,
            )?;
            let s_scales = view(
                act_scales,
                vec![self.tokens, self.hidden / 16],
                DType::F8E4M3,
            )?;
            ops::block_quantize(
                ctx,
                ops::BlockQuantizationArgs::activation(
                    input,
                    &s_packed,
                    &s_scales,
                    s_alpha_gate,
                    NVFP4_BLOCK_SIZE,
                    ops::ScaleLayout::RowMajor,
                ),
            )?;

            let mut s_gate = view(expert_fused, vec![self.tokens, self.intermediate], storage)?;
            nvfp4_gemm_expert(
                ctx,
                &s_packed,
                &s_scales,
                &weights.shared_gate.packed_weight,
                &weights.shared_gate.block_scales,
                s_alpha_gate,
                &mut s_gate,
            )?;
            let s_up_offset = self.tokens * self.intermediate * storage.size_in_bytes();
            let mut s_up = CudaBuffer::from_tensor(expert_fused)
                .map_err(Error::Cuda)?
                .view(
                    s_up_offset,
                    self.tokens * self.intermediate * storage.size_in_bytes(),
                )
                .map_err(Error::Cuda)?
                .as_tensor(Shape::new(vec![self.tokens, self.intermediate]), storage)
                .map_err(Error::Cuda)?;
            nvfp4_gemm_expert(
                ctx,
                &s_packed,
                &s_scales,
                &weights.shared_up.packed_weight,
                &weights.shared_up.block_scales,
                s_alpha_up,
                &mut s_up,
            )?;

            ops::swiglu_split(ctx, &s_gate, &s_up, &self.shared_intermediate)?;

            let s_inter_p = view(
                inter_packed,
                vec![self.tokens, self.intermediate / 2],
                DType::E2M1Pair,
            )?;
            let s_inter_s = view(
                inter_scales,
                vec![self.tokens, self.intermediate / 16],
                DType::F8E4M3,
            )?;
            ops::block_quantize(
                ctx,
                ops::BlockQuantizationArgs::activation(
                    &self.shared_intermediate,
                    &s_inter_p,
                    &s_inter_s,
                    1.0,
                    NVFP4_BLOCK_SIZE,
                    ops::ScaleLayout::RowMajor,
                ),
            )?;

            nvfp4_gemm_expert(
                ctx,
                &s_inter_p,
                &s_inter_s,
                &weights.shared_down.packed_weight,
                &weights.shared_down.block_scales,
                s_alpha_down,
                &mut self.shared_output,
            )?;
        } else {
            // --- original correctness-first warp kernel ---
            ops::routed_moe_quantized_experts(
                ctx,
                RoutedMoeNvfp4ExpertsArgs {
                    config,
                    intermediate: self.intermediate,
                    block_size: NVFP4_BLOCK_SIZE,
                    scale_layout: ops::ScaleLayout::RowMajor,
                    input,
                    assignment_expert_ids: &self.assignment_expert_ids,
                    assignment_token_ids: &self.assignment_token_ids,
                    expert_gate: Nvfp4ExpertProjection {
                        packed_weight: &expert_gate.packed_weight,
                        block_scales: &expert_gate.block_scales,
                        alpha: &expert_gate.weight_scales_2,
                    },
                    expert_up: Nvfp4ExpertProjection {
                        packed_weight: &expert_up.packed_weight,
                        block_scales: &expert_up.block_scales,
                        alpha: &expert_up.weight_scales_2,
                    },
                    expert_down: Nvfp4ExpertProjection {
                        packed_weight: &expert_down.packed_weight,
                        block_scales: &expert_down.block_scales,
                        alpha: &expert_down.weight_scales_2,
                    },
                    shared_gate: Nvfp4ExpertProjection {
                        packed_weight: &weights.shared_gate.packed_weight,
                        block_scales: &weights.shared_gate.block_scales,
                        alpha: &weights.shared_gate.weight_scale_2,
                    },
                    shared_up: Nvfp4ExpertProjection {
                        packed_weight: &weights.shared_up.packed_weight,
                        block_scales: &weights.shared_up.block_scales,
                        alpha: &weights.shared_up.weight_scale_2,
                    },
                    shared_down: Nvfp4ExpertProjection {
                        packed_weight: &weights.shared_down.packed_weight,
                        block_scales: &weights.shared_down.block_scales,
                        alpha: &weights.shared_down.weight_scale_2,
                    },
                    route_intermediate,
                    shared_intermediate: &mut self.shared_intermediate,
                    assignment_output: &mut self.assignment_output,
                    shared_output: &mut self.shared_output,
                },
            )?;
        }
        project_bf16_gate(
            ctx,
            input,
            &weights.shared_expert_gate.weight,
            &mut self.shared_gate_logits,
            self.tokens,
            self.scalar_projection_order,
        )?;
        let shared_gate_logits = view(&self.shared_gate_logits, vec![self.tokens], storage)?;
        ops::routed_moe_combine(
            ctx,
            RoutedMoeCombineArgs {
                assignment_output: &self.assignment_output,
                assignment_token_ids: &self.assignment_token_ids,
                assignment_weights: &self.assignment_weights,
                token_assignment_indices: &self.token_assignment_indices,
                shared_output: &self.shared_output,
                shared_gate_logits: &shared_gate_logits,
                output: &mut self.output,
            },
        )
    }

    /// Same numerical operators and bindings as the serial Edge path.
    /// Capture forks routed/shared work and permits qualified M4 residency
    /// budgeting. Eager and preparation retain the serial full-grid path.
    fn run_edge_capture_fork(
        &mut self,
        ctx: &CudaContext,
        weights: &DeviceNvfp4Moe,
        edge: &super::device_weights::DeviceEdgeNvfp4Experts,
        input: &Tensor,
        residual: Option<&mut Tensor>,
    ) -> Result<bool> {
        let storage = self.output.dtype();
        let config = RoutedMoeConfig::new(self.experts, self.top_k);
        let mut routed_output = CudaBuffer::from_tensor(&self.assignment_output)
            .map_err(Error::Cuda)?
            .view(0, self.tokens * self.hidden * storage.size_in_bytes())
            .map_err(Error::Cuda)?
            .as_tensor(Shape::new(vec![self.tokens, self.hidden]), storage)
            .map_err(Error::Cuda)?;
        let fused_route=self.tokens==1 && storage==DType::F16 && ctx.caps().sm==110 && self.hidden==2048 && self.intermediate==512 && self.experts==256 && self.top_k==8 && edge.uniform_input_scale;
        let captured = apxinf_cuda_new::capture_independent(
            ctx,
            self,
            |state| {
                if !fused_route { ops::routed_moe_route_topk(
                    ctx,
                    RoutedMoeRouteTopkArgs {
                        config,
                        logits: &state.router_logits,
                        expert_ids: &mut state.expert_ids,
                        expert_weights: &mut state.expert_weights,
                    },
                )?;
                }
                let workspace = state
                    .edge_workspace
                    .as_ref()
                    .ok_or_else(|| invalid("SM110 Edge NVFP4 workspace is unavailable"))?;
                // Diagnostic only, default off. The decode layout kernel
                // (`small_batch_setup_kernel`, tokens <= 4) writes only the live
                // `tokens * top_k` permutation slots and leaves the padded
                // remainder of `permuted_m` untouched, unlike the prefill
                // `build_layout_kernel` which fills padding with -1 behind a
                // barrier. `permuted_m` is 32,640 for a single decode token, so
                // 32,632 slots carry whatever the previous call left behind.
                // Setting APXINF_QWEN35_MOE_WS_POISON=<byte> fills the whole
                // workspace before every MoE call; if two runs with different
                // poison bytes produce different tokens, the generated FC1/FC2
                // kernels are reading past `tile_limit`.
                if let Some(byte) = std::env::var("APXINF_QWEN35_MOE_WS_POISON")
                    .ok()
                    .and_then(|value| value.parse::<u8>().ok())
                {
                    workspace
                        .memset_async(i32::from(byte), workspace.len(), ctx.stream())
                        .map_err(Error::Cuda)?;
                }
                // The shared-expert peer below is independent. Its qualified
                // M4 provider can reserve resident SMs without changing math.
                let execute = |args| {
                    if fused_route {ops::fused_routed_moe_concurrent_routed(ctx,args,&state.router_logits)}
                    else {ops::fused_routed_moe_concurrent(ctx,args)}
                };
                execute(
                    EdgeNvfp4MoeArgs {
                        config,
                        intermediate: state.intermediate,
                        input,
                        expert_ids: &state.expert_ids,
                        expert_weights: &state.expert_weights,
                        weights: EdgeNvfp4MoeWeights {
                            fc1_weight: &edge.fc1_weight,
                            fc1_scales: &edge.fc1_scales,
                            fc1_alpha: &edge.fc1_alpha,
                            input_global_scale: &edge.input_global_scale,
                            fc2_weight: &edge.fc2_weight,
                            fc2_scales: &edge.fc2_scales,
                            fc2_alpha: &edge.fc2_alpha,
                            down_input_scale: &edge.down_input_scale,
                        },
                        workspace,
                        output: &mut routed_output,
                    },
                )?;
                Ok(())
            },
            |state| {
                state.run_shared_nvfp4(ctx, weights, input)?;
                project_bf16_gate(
                    ctx,
                    input,
                    &weights.shared_expert_gate.weight,
                    &mut state.shared_gate_logits,
                    state.tokens,
                    state.scalar_projection_order,
                )
            },
        )?;
        if !captured {
            return Ok(false);
        }
        let shared_gate_logits = view(&self.shared_gate_logits, vec![self.tokens], storage)?;
        (if residual.is_some() {
            ops::routed_moe_add_shared_residual
        } else {
            ops::routed_moe_add_shared
        })(
            ctx,
            RoutedMoeAddSharedArgs {
                routed_output: &routed_output,
                shared_output: &self.shared_output,
                shared_gate_logits: &shared_gate_logits,
                output: residual.unwrap_or(&mut self.output),
            },
        )?;
        Ok(true)
    }

    fn run_shared_nvfp4(
        &mut self,
        ctx: &CudaContext,
        weights: &DeviceNvfp4Moe,
        input: &Tensor,
    ) -> Result<()> {
        let storage = self.output.dtype();
        let expert_fused = self
            .expert_fused
            .as_ref()
            .ok_or_else(|| invalid("shared NVFP4 fused scratch is unavailable"))?;
        let act_packed = self
            .act_packed
            .as_ref()
            .ok_or_else(|| invalid("shared NVFP4 activation scratch is unavailable"))?;
        let act_scales = self
            .act_scales
            .as_ref()
            .ok_or_else(|| invalid("shared NVFP4 activation scales are unavailable"))?;
        let inter_packed = self
            .inter_packed
            .as_ref()
            .ok_or_else(|| invalid("shared NVFP4 intermediate scratch is unavailable"))?;
        let inter_scales = self
            .inter_scales
            .as_ref()
            .ok_or_else(|| invalid("shared NVFP4 intermediate scales are unavailable"))?;

        let nvfp4_gemm = |a: &Tensor,
                          a_scales: &Tensor,
                          b: &Tensor,
                          b_scales: &Tensor,
                          alpha: f32,
                          output: &mut Tensor|
         -> Result<()> {
            let args = ops::GemmArgs::block_quantized(
                a,
                a_scales,
                b,
                b_scales,
                NVFP4_BLOCK_SIZE,
                alpha,
                output,
            );
            ops::gemm(ctx, args)
        };

        let packed = view(
            act_packed,
            vec![self.tokens, self.hidden / 2],
            DType::E2M1Pair,
        )?;
        let scales = act_scales;
        let half_fused_bytes = self.tokens * self.intermediate * storage.size_in_bytes();
        let mut gate_output = CudaBuffer::from_tensor(expert_fused)
            .map_err(Error::Cuda)?
            .view(0, half_fused_bytes)
            .map_err(Error::Cuda)?
            .as_tensor(Shape::new(vec![self.tokens, self.intermediate]), storage)
            .map_err(Error::Cuda)?;
        ops::block_quantize(
            ctx,
            ops::BlockQuantizationArgs::activation(
                input,
                &packed,
                &scales,
                weights.shared_gate.input_scale,
                NVFP4_BLOCK_SIZE,
                ops::ScaleLayout::GemmAtom,
            ),
        )?;
        let gate_weight_scales = weights
            .shared_gate
            .gemm_block_scales
            .as_ref()
            .ok_or_else(|| invalid("shared gate GEMM scales are unavailable"))?;
        nvfp4_gemm(
            &packed,
            scales,
            &weights.shared_gate.packed_weight,
            gate_weight_scales,
            weights.shared_gate.input_scale * weights.shared_gate.weight_scale_2_value,
            &mut gate_output,
        )?;

        let up_offset = half_fused_bytes;
        let mut up_output = CudaBuffer::from_tensor(expert_fused)
            .map_err(Error::Cuda)?
            .view(
                up_offset,
                self.tokens * self.intermediate * storage.size_in_bytes(),
            )
            .map_err(Error::Cuda)?
            .as_tensor(Shape::new(vec![self.tokens, self.intermediate]), storage)
            .map_err(Error::Cuda)?;
        // The GEMM reads packed activations and scales without modifying them.
        // Reuse the gate quantization only for bit-identical input scales.
        if weights.shared_gate.input_scale.to_bits() != weights.shared_up.input_scale.to_bits() {
            ops::block_quantize(
                ctx,
                ops::BlockQuantizationArgs::activation(
                    input,
                    &packed,
                    &scales,
                    weights.shared_up.input_scale,
                    NVFP4_BLOCK_SIZE,
                    ops::ScaleLayout::GemmAtom,
                ),
            )?;
        }
        let up_weight_scales = weights
            .shared_up
            .gemm_block_scales
            .as_ref()
            .ok_or_else(|| invalid("shared up GEMM scales are unavailable"))?;
        nvfp4_gemm(
            &packed,
            scales,
            &weights.shared_up.packed_weight,
            up_weight_scales,
            weights.shared_up.input_scale * weights.shared_up.weight_scale_2_value,
            &mut up_output,
        )?;

        let inter_packed = view(
            inter_packed,
            vec![self.tokens, self.intermediate / 2],
            DType::E2M1Pair,
        )?;
        // One block can own the complete single-row scale atom padding.
        // Larger rows and BF16 retain the existing split producer.
        if self.tokens == 1 && storage == DType::F16
            && self.intermediate <= 512 && self.intermediate % 16 == 0
        {
            ops::swiglu_split_quantize_decode(
                ctx, &gate_output, &up_output, &inter_packed, inter_scales,
                weights.shared_down.input_scale,
            )?;
        } else {
            ops::swiglu_split(ctx, &gate_output, &up_output, &self.shared_intermediate)?;
            ops::block_quantize(
                ctx,
                ops::BlockQuantizationArgs::activation(
                    &self.shared_intermediate,
                    &inter_packed,
                    inter_scales,
                    weights.shared_down.input_scale,
                    NVFP4_BLOCK_SIZE,
                    ops::ScaleLayout::GemmAtom,
                ),
            )?;
        }
        let down_weight_scales = weights
            .shared_down
            .gemm_block_scales
            .as_ref()
            .ok_or_else(|| invalid("shared down GEMM scales are unavailable"))?;
        nvfp4_gemm(
            &inter_packed,
            inter_scales,
            &weights.shared_down.packed_weight,
            down_weight_scales,
            weights.shared_down.input_scale * weights.shared_down.weight_scale_2_value,
            &mut self.shared_output,
        )
    }

    pub fn output(&self) -> &Tensor {
        &self.output
    }

    fn validate(&self, ctx: &CudaContext, weights: &DeviceNvfp4Moe, input: &Tensor) -> Result<()> {
        let storage = self.output.dtype();
        validate_tensor(
            input,
            ctx,
            storage,
            &[self.tokens, self.hidden],
            "MoE input",
        )?;
        validate_linear(
            &weights.router.weight,
            ctx,
            self.hidden,
            self.experts,
            "MoE router",
        )?;
        validate_linear(
            &weights.shared_expert_gate.weight,
            ctx,
            self.hidden,
            1,
            "shared expert gate",
        )?;
        match &weights.routed_experts {
            DeviceNvfp4RoutedExperts::Reference { gate, up, down } => {
                for (projection, input_features, output_features, label) in [
                    (gate, self.hidden, self.intermediate, "expert gate"),
                    (up, self.hidden, self.intermediate, "expert up"),
                    (down, self.intermediate, self.hidden, "expert down"),
                ] {
                    if projection.experts != self.experts
                        || projection.input_features != input_features
                        || projection.output_features != output_features
                    {
                        return Err(invalid(format!("Qwen3.5 {label} geometry mismatch")));
                    }
                }
            }
            DeviceNvfp4RoutedExperts::Edge(edge) => {
                if weights.activation != Qwen35MoeActivation::Nvfp4 {
                    return Err(invalid(
                        "Qwen3.5 Edge NVFP4 experts require runtime NVFP4 activations",
                    ));
                }
                if edge.experts != self.experts
                    || edge.hidden != self.hidden
                    || edge.intermediate != self.intermediate
                {
                    return Err(invalid("Qwen3.5 Edge NVFP4 expert geometry mismatch"));
                }
            }
        }
        for (projection, input_features, output_features, label) in [
            (
                &weights.shared_gate,
                self.hidden,
                self.intermediate,
                "shared gate",
            ),
            (
                &weights.shared_up,
                self.hidden,
                self.intermediate,
                "shared up",
            ),
            (
                &weights.shared_down,
                self.intermediate,
                self.hidden,
                "shared down",
            ),
        ] {
            if projection.input_features != input_features
                || projection.output_features != output_features
            {
                return Err(invalid(format!("Qwen3.5 {label} geometry mismatch")));
            }
        }
        Ok(())
    }
}

/// Persistent recurrent state owned by one base GDN layer.
#[derive(Debug)]
pub struct GdnState {
    conv: Tensor,
    recurrent: Tensor,
    // Physical-bank binding, retained across committed/shadow vector swaps.
    verify_source: Option<Tensor>,
}

/// Four-row target verification checkpoints for one GDN layer.
#[derive(Debug)]
pub(super) struct GdnStateCheckpoints {
    conv: Tensor,
    recurrent: Tensor,
    rows: usize,
}

impl GdnStateCheckpoints {
    pub(super) fn new(ctx: &CudaContext, rows: usize) -> Result<Self> {
        Self::with_storage(ctx, rows, DType::BF16)
    }

    pub(super) fn with_storage(ctx: &CudaContext, rows: usize, storage: DType) -> Result<Self> {
        if rows == 0 {
            return Err(invalid("Qwen3.5 GDN checkpoints require at least one row"));
        }
        Ok(Self {
            conv: zeros(
                ctx,
                vec![rows, ops::QWEN35_GDN_QKV_WIDTH, ops::QWEN35_GDN_CONV_WIDTH],
                if storage == DType::F16 {
                    DType::F16
                } else {
                    DType::F32
                },
            )?,
            recurrent: zeros(
                ctx,
                vec![
                    rows,
                    ops::QWEN35_GDN_VALUE_HEADS,
                    ops::QWEN35_GDN_HEAD_DIM,
                    ops::QWEN35_GDN_HEAD_DIM,
                ],
                DType::F32,
            )?,
            rows,
        })
    }

    pub(super) fn copy_row_to(
        &self,
        ctx: &CudaContext,
        row: usize,
        destination: &GdnState,
    ) -> Result<()> {
        if row >= self.rows {
            return Err(invalid("Qwen3.5 GDN checkpoint row is out of range"));
        }
        let conv = tensor_row_view(
            &self.conv,
            row,
            ops::QWEN35_GDN_QKV_WIDTH * ops::QWEN35_GDN_CONV_WIDTH,
            vec![ops::QWEN35_GDN_QKV_WIDTH, ops::QWEN35_GDN_CONV_WIDTH],
            self.conv.dtype(),
        )?;
        let recurrent = tensor_row_view(
            &self.recurrent,
            row,
            ops::QWEN35_GDN_VALUE_HEADS * ops::QWEN35_GDN_HEAD_DIM * ops::QWEN35_GDN_HEAD_DIM,
            vec![
                ops::QWEN35_GDN_VALUE_HEADS,
                ops::QWEN35_GDN_HEAD_DIM,
                ops::QWEN35_GDN_HEAD_DIM,
            ],
            DType::F32,
        )?;
        transfers::copy_cuda_to_cuda(ctx, &conv, &destination.conv)?;
        transfers::copy_cuda_to_cuda(ctx, &recurrent, &destination.recurrent)
    }

    pub(super) fn copy_row_from(
        &self,
        ctx: &CudaContext,
        row: usize,
        source: &GdnState,
    ) -> Result<()> {
        if row >= self.rows {
            return Err(invalid("Qwen3.5 GDN checkpoint row is out of range"));
        }
        let conv = tensor_row_view(
            &self.conv,
            row,
            ops::QWEN35_GDN_QKV_WIDTH * ops::QWEN35_GDN_CONV_WIDTH,
            vec![ops::QWEN35_GDN_QKV_WIDTH, ops::QWEN35_GDN_CONV_WIDTH],
            self.conv.dtype(),
        )?;
        let recurrent = tensor_row_view(
            &self.recurrent,
            row,
            ops::QWEN35_GDN_VALUE_HEADS * ops::QWEN35_GDN_HEAD_DIM * ops::QWEN35_GDN_HEAD_DIM,
            vec![
                ops::QWEN35_GDN_VALUE_HEADS,
                ops::QWEN35_GDN_HEAD_DIM,
                ops::QWEN35_GDN_HEAD_DIM,
            ],
            DType::F32,
        )?;
        transfers::copy_cuda_to_cuda(ctx, &source.conv, &conv)?;
        transfers::copy_cuda_to_cuda(ctx, &source.recurrent, &recurrent)
    }

    fn core(&self) -> ops::Qwen35GdnStateCheckpoints<'_> {
        ops::Qwen35GdnStateCheckpoints {
            conv: &self.conv,
            recurrent: &self.recurrent,
        }
    }
}

impl GdnState {
    pub fn new(ctx: &CudaContext) -> Result<Self> {
        Self::with_storage(ctx, DType::BF16)
    }

    pub fn with_storage(ctx: &CudaContext, storage: DType) -> Result<Self> {
        if !matches!(storage, DType::F16 | DType::BF16) {
            return Err(invalid("GDN storage must be F16 or BF16"));
        }
        Ok(Self {
            verify_source: None,
            conv: zeros(
                ctx,
                vec![ops::QWEN35_GDN_QKV_WIDTH, ops::QWEN35_GDN_CONV_WIDTH],
                if storage == DType::F16 {
                    DType::F16
                } else {
                    DType::F32
                },
            )?,
            recurrent: zeros(
                ctx,
                vec![
                    ops::QWEN35_GDN_VALUE_HEADS,
                    ops::QWEN35_GDN_HEAD_DIM,
                    ops::QWEN35_GDN_HEAD_DIM,
                ],
                DType::F32,
            )?,
        })
    }

    /// Reset at a public sequence boundary without a host staging transfer.
    pub fn reset(&self, ctx: &CudaContext) -> Result<()> {
        for tensor in [&self.conv, &self.recurrent] {
            CudaBuffer::from_tensor(tensor)
                .map_err(Error::Cuda)?
                .zero_async(ctx.stream())
                .map_err(Error::Cuda)?;
        }
        Ok(())
    }

    /// Copy a committed recurrent state into a shadow state on the context
    /// stream.  Decoder transactions run exclusively against the shadow and
    /// swap it into the committed slot only after the outer CUDA synchronize
    /// succeeds, so a later layer failure cannot advance part of a sequence.
    pub fn copy_from(&self, ctx: &CudaContext, source: &Self) -> Result<()> {
        transfers::copy_cuda_to_cuda(ctx, &source.conv, &self.conv)?;
        transfers::copy_cuda_to_cuda(ctx, &source.recurrent, &self.recurrent)
    }

    /// Fixed source for the opposite bank's verifier graphs. Tensor clones
    /// retain storage without owning the other state object (no reference cycle).
    pub(super) fn bind_verify_source_from(&mut self, source: &Self) {
        self.verify_source = Some(source.recurrent.clone());
    }

    pub(super) fn copy_for_verify_from(&self, ctx: &CudaContext, source: &Self) -> Result<()> {
        // The verifier reads the immutable opposite bank directly. Its source
        // binding is installed before either bank's graphs are captured.
        if self.verify_source.is_none() {
            return Err(invalid("GDN verifier requires a bound committed state"));
        }
        transfers::copy_cuda_to_cuda(ctx, &source.conv, &self.conv)
    }

    pub(super) fn first_mismatch(
        &self,
        other: &Self,
    ) -> Result<Option<(&'static str, usize, u32, u32)>> {
        for (label, left, right) in [
            ("conv", &self.conv, &other.conv),
            ("recurrent", &self.recurrent, &other.recurrent),
        ] {
            let left = transfers::to_cpu(left)?;
            let right = transfers::to_cpu(right)?;
            let bits = |t: &Tensor| -> Result<Vec<u32>> {
                match t.dtype() {
                    DType::F16 => Ok(t.as_f16()?.iter().map(|v| u32::from(v.to_bits())).collect()),
                    DType::F32 => Ok(t.as_f32()?.iter().map(|v| v.to_bits()).collect()),
                    _ => Err(invalid("unexpected GDN state storage")),
                }
            };
            let a = bits(&left)?;
            let b = bits(&right)?;
            for (index, (&a, &b)) in a.iter().zip(&b).enumerate() {
                if a != b {
                    return Ok(Some((label, index, a, b)));
                }
            }
        }
        Ok(None)
    }
}

fn paired_gdn_input_scale(
    storage: DType,
    rows: usize,
    hidden: usize,
    first: f32,
    second: f32,
) -> Option<f32> {
    (storage == DType::F16
        && rows == 4
        && hidden == 2048
        && first.is_finite()
        && first > 0.0
        && first.to_bits() == second.to_bits())
    .then_some(first)
}

/// Projection, core, and output buffers for one base GDN layer/profile.
///
/// The `gdn_*16`/`cake_*` fields back the FlashInfer Cake prefill path and are
/// allocated only on Blackwell, where that kernel exists. Decode keeps using
/// `convolved_qkv`/`core_output`, so those stay regardless.
#[derive(Debug)]
pub struct GdnScratch {
    // Verifier arithmetic is a profile property; prompt tails retain ordinary GEMM.
    pub(super) scalar_projection_order: bool,
    fp8_qkv_input: Tensor,
    fp8_z_input: Tensor,
    fp8_output_input: Tensor,
    projected_qkv: Tensor,
    z: Tensor,
    a: Tensor,
    b: Tensor,
    convolved_qkv: Tensor,
    decay: Tensor,
    beta: Tensor,
    core_output: Tensor,
    gated_output: Tensor,
    output: Tensor,
    q16: Option<Tensor>,
    k16: Option<Tensor>,
    v16: Option<Tensor>,
    out16: Option<Tensor>,
    alpha: Option<Tensor>,
    cu_seqlens: Option<Tensor>,
    cake_workspace: Option<Tensor>,
    tokens: usize,
    hidden: usize,
}

impl GdnScratch {
    pub fn new(ctx: &CudaContext, tokens: usize, hidden: usize) -> Result<Self> {
        Self::with_storage(ctx, tokens, hidden, DType::BF16)
    }

    pub fn with_storage(
        ctx: &CudaContext,
        tokens: usize,
        hidden: usize,
        storage: DType,
    ) -> Result<Self> {
        if tokens == 0 || hidden == 0 {
            return Err(invalid("Qwen3.5 GDN profile dimensions must be non-zero"));
        }
        // The Cake prefill kernel is Blackwell-only, matching `d3`'s gate.
        let cake = ctx.caps().sm >= 100;
        let key_dims = vec![tokens, ops::QWEN35_GDN_KEY_HEADS, ops::QWEN35_GDN_HEAD_DIM];
        let value_dims = vec![
            tokens,
            ops::QWEN35_GDN_VALUE_HEADS,
            ops::QWEN35_GDN_HEAD_DIM,
        ];
        let workspace_bytes = ops::gdn_prefill_workspace_bytes(ops::QWEN35_GDN_VALUE_HEADS, 1);
        Ok(Self {
            scalar_projection_order: false,
            fp8_qkv_input: zeros(ctx, vec![tokens, hidden], DType::F8E4M3)?,
            fp8_z_input: zeros(ctx, vec![tokens, hidden], DType::F8E4M3)?,
            fp8_output_input: zeros(
                ctx,
                vec![tokens, ops::QWEN35_GDN_VALUE_WIDTH],
                DType::F8E4M3,
            )?,
            projected_qkv: zeros(ctx, vec![tokens, ops::QWEN35_GDN_QKV_WIDTH], storage)?,
            z: zeros(ctx, vec![tokens, ops::QWEN35_GDN_VALUE_WIDTH], storage)?,
            a: zeros(ctx, vec![tokens, ops::QWEN35_GDN_VALUE_HEADS], storage)?,
            b: zeros(ctx, vec![tokens, ops::QWEN35_GDN_VALUE_HEADS], storage)?,
            convolved_qkv: zeros(ctx, vec![tokens, ops::QWEN35_GDN_QKV_WIDTH], storage)?,
            decay: zeros(ctx, vec![tokens, ops::QWEN35_GDN_VALUE_HEADS], DType::F32)?,
            beta: zeros(ctx, vec![tokens, ops::QWEN35_GDN_VALUE_HEADS], DType::F32)?,
            core_output: zeros(ctx, vec![tokens, ops::QWEN35_GDN_VALUE_WIDTH], storage)?,
            gated_output: zeros(ctx, vec![tokens, ops::QWEN35_GDN_VALUE_WIDTH], storage)?,
            output: zeros(ctx, vec![tokens, hidden], storage)?,
            q16: cake
                .then(|| zeros(ctx, key_dims.clone(), DType::F16))
                .transpose()?,
            k16: cake.then(|| zeros(ctx, key_dims, DType::F16)).transpose()?,
            v16: cake
                .then(|| zeros(ctx, value_dims.clone(), DType::F16))
                .transpose()?,
            out16: cake
                .then(|| zeros(ctx, value_dims, DType::F16))
                .transpose()?,
            alpha: cake
                .then(|| zeros(ctx, vec![tokens, ops::QWEN35_GDN_VALUE_HEADS], DType::F32))
                .transpose()?,
            cu_seqlens: cake.then(|| zeros(ctx, vec![2], DType::I32)).transpose()?,
            cake_workspace: cake
                .then(|| zeros(ctx, vec![workspace_bytes.div_ceil(4)], DType::F32))
                .transpose()?,
            tokens,
            hidden,
        })
    }

    /// Run all four BF16 projections, exact prompt GDN state update, gated
    /// normalization, and the output projection on CUDA.
    pub fn prefill(
        &mut self,
        ctx: &CudaContext,
        weights: &DeviceGdnWeights,
        state: &GdnState,
        normalized_hidden: &Tensor,
    ) -> Result<()> {
        self.prefill_impl(ctx, weights, state, normalized_hidden, None)
    }

    pub(super) fn prefill_with_checkpoints(
        &mut self,
        ctx: &CudaContext,
        weights: &DeviceGdnWeights,
        state: &GdnState,
        normalized_hidden: &Tensor,
        checkpoints: &GdnStateCheckpoints,
    ) -> Result<()> {
        self.prefill_impl(ctx, weights, state, normalized_hidden, Some(checkpoints))
    }

    fn prefill_impl(
        &mut self,
        ctx: &CudaContext,
        weights: &DeviceGdnWeights,
        state: &GdnState,
        normalized_hidden: &Tensor,
        checkpoints: Option<&GdnStateCheckpoints>,
    ) -> Result<()> {
        let storage = self.output.dtype();
        self.validate(ctx, weights, state, normalized_hidden)?;
        if checkpoints.is_some_and(|checkpoints| checkpoints.rows != self.tokens) {
            return Err(invalid(
                "Qwen3.5 GDN checkpoint rows do not match the token profile",
            ));
        }
        self.project(ctx, weights, normalized_hidden)?;
        let z = view(
            &self.z,
            vec![self.tokens, ops::QWEN35_GDN_VALUE_WIDTH],
            storage,
        )?;
        let args = ops::Qwen35GdnPrefillArgs {
            projected_qkv: &self.projected_qkv,
            z: &z,
            a: &self.a,
            b: &self.b,
            weights: core_weights(weights),
            state: core_state(state),
            checkpoints: checkpoints.map(GdnStateCheckpoints::core),
            scratch: ops::Qwen35GdnPrefillScratch {
                convolved_qkv: &self.convolved_qkv,
                decay: &self.decay,
                beta: &self.beta,
                core_output: &self.core_output,
                gated_output: &self.gated_output,
            },
            cake: self.cake_scratch(),
        };
        let fused_output = storage == DType::F16
            && self.tokens >= ops::QWEN35_GDN_SCAN_CHUNK
            && self.tokens % ops::QWEN35_GDN_SCAN_CHUNK == 0
            && checkpoints.is_none()
            && args.cake.is_some();
        if fused_output {
            let quantized = view(
                &self.fp8_output_input,
                vec![
                    self.tokens,
                    ops::QWEN35_GDN_VALUE_HEADS,
                    ops::QWEN35_GDN_HEAD_DIM,
                ],
                DType::F8E4M3,
            )?;
            ops::qwen35_gdn_prefill_quantized_only(
                ctx,
                self.tokens,
                &args,
                &quantized,
                weights.out_proj.input_scale,
            )?;
        } else if checkpoints.is_some() {
            let source = state
                .verify_source
                .as_ref()
                .ok_or_else(|| invalid("GDN verifier requires a bound committed state"))?;
            ops::qwen35_gdn_verify_from_source(ctx, self.tokens, &args, source)?;
        } else {
            ops::qwen35_gdn_prefill(ctx, self.tokens, &args)?;
        }
        if fused_output {
            project_static_fp8_prequantized(
                ctx,
                &weights.out_proj,
                &self.fp8_output_input,
                &mut self.output,
                self.tokens,
                self.scalar_projection_order,
            )
        } else {
            self.output_projection(ctx, weights)
        }
    }

    /// The FP16 buffers the Cake prefill kernel needs, present together or not
    /// at all. `None` on pre-Blackwell devices, where prefill takes the exact
    /// per-token path instead.
    fn cake_scratch(&self) -> Option<ops::Qwen35GdnCakeScratch<'_>> {
        Some(ops::Qwen35GdnCakeScratch {
            q16: self.q16.as_ref()?,
            k16: self.k16.as_ref()?,
            v16: self.v16.as_ref()?,
            out16: self.out16.as_ref()?,
            alpha: self.alpha.as_ref()?,
            cu_seqlens: self.cu_seqlens.as_ref()?,
            workspace: self.cake_workspace.as_ref()?,
        })
    }

    /// Advance a prepared single-token profile from the current recurrent
    /// state. This is the decode counterpart of [`Self::prefill`].
    pub fn decode(
        &mut self,
        ctx: &CudaContext,
        weights: &DeviceGdnWeights,
        state: &GdnState,
        normalized_hidden: &Tensor,
    ) -> Result<()> {
        self.decode_core(ctx, weights, state, normalized_hidden)?;
        self.finish_decode_projection(ctx, weights)
    }

    pub(super) fn decode_core(
        &mut self,
        ctx: &CudaContext,
        weights: &DeviceGdnWeights,
        state: &GdnState,
        normalized_hidden: &Tensor,
    ) -> Result<()> {
        self.prepare_decode_inputs(ctx, weights, state, normalized_hidden)?;
        self.decode_prepared_core(ctx, weights, state)
    }

    pub(super) fn decode_core_from_hidden(
        &mut self,ctx:&CudaContext,weights:&DeviceGdnWeights,state:&GdnState,
        hidden:&Tensor,norm_weight:&Tensor,normalized:&mut Tensor,epsilon:f32,
    )->Result<()> {
        if self.tokens==1 && self.hidden==2048 && hidden.dtype()==DType::F16 && weights.in_proj_qkv.input_scale.to_bits()==weights.in_proj_z.input_scale.to_bits() {
            self.validate(ctx,weights,state,normalized)?;
            ops::mlp::rms_norm_static_quantize(ctx,hidden,norm_weight,normalized,&self.fp8_qkv_input,epsilon,weights.in_proj_qkv.input_scale)?;
            // A and B share a provider workspace. Only QKV is needed
            // with them to begin convolution and the recurrent update.
            let project_qkv = |scratch: &mut Self| {
                project_static_fp8_prequantized(
                    ctx,
                    &weights.in_proj_qkv,
                    &scratch.fp8_qkv_input,
                    &mut scratch.projected_qkv,
                    scratch.tokens,
                    scratch.scalar_projection_order,
                )
            };
            let captured = apxinf_cuda_new::capture_independent(
                ctx,
                self,
                |scratch| scratch.project_ab(ctx, weights, normalized),
                project_qkv,
            )?;
            if !captured {
                project_qkv(self)?;
                project_static_fp8_prequantized(
                    ctx,
                    &weights.in_proj_z,
                    &self.fp8_qkv_input,
                    &mut self.z,
                    self.tokens,
                    self.scalar_projection_order,
                )?;
                self.project_ab(ctx, weights, normalized)?;
            }
            self.decode_core_with_z(ctx, weights, state, captured)
        } else {
            zero_centered_rms_norm(ctx,hidden,norm_weight,normalized,epsilon)?;
            self.decode_core(ctx,weights,state,normalized)
        }
    }

    pub(super) fn prepare_decode_inputs(
        &mut self,
        ctx: &CudaContext,
        weights: &DeviceGdnWeights,
        state: &GdnState,
        normalized_hidden: &Tensor,
    ) -> Result<()> {
        if self.tokens != 1 {
            return Err(invalid(
                "Qwen3.5 GDN decode requires a one-token scratch profile",
            ));
        }
        self.validate(ctx, weights, state, normalized_hidden)?;
        self.project(ctx, weights, normalized_hidden)
    }

    /// Validate the fixed one-row projection contract before the projection
    /// GEMMs are split across two CUDA streams.
    pub(super) fn validate_parallel_decode_inputs(
        &self,
        ctx: &CudaContext,
        weights: &DeviceGdnWeights,
        state: &GdnState,
        normalized_hidden: &Tensor,
    ) -> Result<()> {
        if self.tokens != 1 {
            return Err(invalid(
                "Qwen3.5 parallel GDN decode requires a one-token scratch profile",
            ));
        }
        self.validate(ctx, weights, state, normalized_hidden)
    }

    /// Enqueue the widest GDN input projection. The caller owns the execution
    /// session and stream dependency.
    pub(super) fn project_decode_qkv(
        &mut self,
        ctx: &CudaContext,
        weights: &DeviceGdnWeights,
        input: &Tensor,
    ) -> Result<()> {
        project_static_fp8(
            ctx,
            &weights.in_proj_qkv,
            input,
            &self.fp8_qkv_input,
            &mut self.projected_qkv,
            self.tokens,
            self.scalar_projection_order,
        )
    }

    /// Enqueue the remaining independent GDN input projections. These share
    /// an auxiliary stream while QKV runs on the primary stream.
    pub(super) fn project_decode_zab(
        &mut self,
        ctx: &CudaContext,
        weights: &DeviceGdnWeights,
        input: &Tensor,
    ) -> Result<()> {
        project_static_fp8(
            ctx,
            &weights.in_proj_z,
            input,
            &self.fp8_z_input,
            &mut self.z,
            self.tokens,
            self.scalar_projection_order,
        )?;
        self.project_ab(ctx, weights, input)
    }

    fn project_ab(
        &mut self,
        ctx: &CudaContext,
        weights: &DeviceGdnWeights,
        input: &Tensor,
    ) -> Result<()> {
        for (weight, output) in [
            (&weights.in_proj_a.weight, &mut self.a),
            (&weights.in_proj_b.weight, &mut self.b),
        ] {
            project_bf16_gate(
                ctx,
                input,
                weight,
                output,
                self.tokens,
                self.scalar_projection_order,
            )?;
        }
        Ok(())
    }

    pub(super) fn decode_prepared_core(
        &mut self,
        ctx: &CudaContext,
        weights: &DeviceGdnWeights,
        state: &GdnState,
    ) -> Result<()> {
        self.decode_core_with_z(ctx, weights, state, false)
    }

    fn decode_core_with_z(
        &mut self,
        ctx: &CudaContext,
        weights: &DeviceGdnWeights,
        state: &GdnState,
        defer_z: bool,
    ) -> Result<()> {
        let storage = self.output.dtype();
        let projected_qkv = view(
            &self.projected_qkv,
            vec![ops::QWEN35_GDN_QKV_WIDTH],
            storage,
        )?;
        let z = view(&self.z, vec![ops::QWEN35_GDN_VALUE_WIDTH], storage)?;
        let a = view(&self.a, vec![ops::QWEN35_GDN_VALUE_HEADS], storage)?;
        let b = view(&self.b, vec![ops::QWEN35_GDN_VALUE_HEADS], storage)?;
        let convolved_qkv = view(
            &self.convolved_qkv,
            vec![ops::QWEN35_GDN_QKV_WIDTH],
            storage,
        )?;
        let decay = view(&self.decay, vec![ops::QWEN35_GDN_VALUE_HEADS], DType::F32)?;
        let beta = view(&self.beta, vec![ops::QWEN35_GDN_VALUE_HEADS], DType::F32)?;
        let core_output = view(
            &self.core_output,
            vec![ops::QWEN35_GDN_VALUE_WIDTH],
            storage,
        )?;
        let gated_output = view(
            &self.gated_output,
            vec![ops::QWEN35_GDN_VALUE_WIDTH],
            storage,
        )?;
        let args = ops::Qwen35GdnDecodeArgs {
            projected_qkv: &projected_qkv,
            z: &z,
            a: &a,
            b: &b,
            weights: core_weights(weights),
            state: core_state(state),
            scratch: ops::Qwen35GdnDecodeScratch {
                convolved_qkv: &convolved_qkv,
                decay: &decay,
                beta: &beta,
                core_output: &core_output,
                gated_output: &gated_output,
            },
        };
        if storage == DType::F16 {
            let quantized = view(
                &self.fp8_output_input,
                vec![1, ops::QWEN35_GDN_VALUE_HEADS, ops::QWEN35_GDN_HEAD_DIM],
                DType::F8E4M3,
            )?;
            // The one-row GEMV reads the same packed row as QKV, writes
            // only the separate Z allocation, and uses no provider scratch.
            let project_z = || {
                ops::scaled_gemv(
                    ctx,
                    &weights.in_proj_z.weight,
                    &self.fp8_qkv_input,
                    &self.z,
                    weights.in_proj_z.alpha,
                )
            };
            ops::qwen35_gdn_decode_quantized_with_z(
                ctx,
                &args,
                &quantized,
                weights.out_proj.input_scale,
                if defer_z { Some(&project_z) } else { None },
            )
        } else {
            ops::qwen35_gdn_decode(ctx, &args)
        }
    }

    pub(super) fn finish_decode_projection(
        &mut self,
        ctx: &CudaContext,
        weights: &DeviceGdnWeights,
    ) -> Result<()> {
        if self.output.dtype() == DType::F16 && self.tokens == 1 {
            project_static_fp8_prequantized(
                ctx,
                &weights.out_proj,
                &self.fp8_output_input,
                &mut self.output,
                self.tokens,
                self.scalar_projection_order,
            )
        } else {
            self.output_projection(ctx, weights)
        }
    }

    pub fn output(&self) -> &Tensor {
        &self.output
    }

    fn project(
        &mut self,
        ctx: &CudaContext,
        weights: &DeviceGdnWeights,
        input: &Tensor,
    ) -> Result<()> {
        if let Some(scale) = paired_gdn_input_scale(
            self.output.dtype(),
            self.tokens,
            self.hidden,
            weights.in_proj_qkv.input_scale,
            weights.in_proj_z.input_scale,
        ) {
            // This method is serial. The independently enqueued QKV/ZAB fork
            // methods keep separate quantization buffers and dependencies.
            quantize_static_fp8(ctx, input, &self.fp8_qkv_input, scale)?;
            ops::mlp::scaled_gemv_pair(
                ctx,
                [&weights.in_proj_qkv.weight, &weights.in_proj_z.weight],
                &self.fp8_qkv_input,
                [&self.projected_qkv, &self.z],
                [weights.in_proj_qkv.alpha, weights.in_proj_z.alpha],
            )?;
            self.project_ab(ctx, weights, input)
        } else if self.tokens > 4
            && weights.in_proj_qkv.input_scale.to_bits() == weights.in_proj_z.input_scale.to_bits()
        {
            // Serial prefill uses the same activation and scale for both
            // projections. Keep the GEMMs unchanged and quantize only once.
            self.project_decode_qkv(ctx, weights, input)?;
            project_static_fp8_prequantized(
                ctx,
                &weights.in_proj_z,
                &self.fp8_qkv_input,
                &mut self.z,
                self.tokens,
                self.scalar_projection_order,
            )?;
            self.project_ab(ctx, weights, input)
        } else {
            self.project_decode_qkv(ctx, weights, input)?;
            self.project_decode_zab(ctx, weights, input)
        }
    }

    fn output_projection(&mut self, ctx: &CudaContext, weights: &DeviceGdnWeights) -> Result<()> {
        let storage = self.output.dtype();
        let gated_output = view(
            &self.gated_output,
            vec![self.tokens, ops::QWEN35_GDN_VALUE_WIDTH],
            storage,
        )?;
        project_static_fp8(
            ctx,
            &weights.out_proj,
            &gated_output,
            &self.fp8_output_input,
            &mut self.output,
            self.tokens,
            self.scalar_projection_order,
        )
    }

    fn validate(
        &self,
        ctx: &CudaContext,
        weights: &DeviceGdnWeights,
        state: &GdnState,
        input: &Tensor,
    ) -> Result<()> {
        let storage = self.output.dtype();
        validate_tensor(
            input,
            ctx,
            storage,
            &[self.tokens, self.hidden],
            "GDN normalized hidden",
        )?;
        for (linear, input_features, output_features, label) in [
            (
                &weights.in_proj_qkv,
                self.hidden,
                ops::QWEN35_GDN_QKV_WIDTH,
                "GDN qkv projection",
            ),
            (
                &weights.in_proj_z,
                self.hidden,
                ops::QWEN35_GDN_VALUE_WIDTH,
                "GDN z projection",
            ),
            (
                &weights.out_proj,
                ops::QWEN35_GDN_VALUE_WIDTH,
                self.hidden,
                "GDN output projection",
            ),
        ] {
            if linear.input_features != input_features || linear.output_features != output_features
            {
                return Err(invalid(format!("Qwen3.5 {label} metadata mismatch")));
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
            )?;
        }
        for (linear, output_features, label) in [
            (
                &weights.in_proj_a,
                ops::QWEN35_GDN_VALUE_HEADS,
                "GDN a projection",
            ),
            (
                &weights.in_proj_b,
                ops::QWEN35_GDN_VALUE_HEADS,
                "GDN b projection",
            ),
        ] {
            if linear.input_features != self.hidden || linear.output_features != output_features {
                return Err(invalid(format!("Qwen3.6 {label} metadata mismatch")));
            }
            validate_linear(&linear.weight, ctx, self.hidden, output_features, label)?;
        }
        for (tensor, dtype, shape, label) in [
            (
                &weights.conv1d,
                storage,
                &[ops::QWEN35_GDN_QKV_WIDTH, 1, ops::QWEN35_GDN_CONV_WIDTH][..],
                "GDN conv",
            ),
            (
                &weights.a_log,
                if storage == DType::F16 {
                    DType::F32
                } else {
                    storage
                },
                &[ops::QWEN35_GDN_VALUE_HEADS][..],
                "GDN A_log",
            ),
            (
                &weights.dt_bias,
                storage,
                &[ops::QWEN35_GDN_VALUE_HEADS][..],
                "GDN dt_bias",
            ),
            (
                &weights.norm,
                storage,
                &[ops::QWEN35_GDN_HEAD_DIM][..],
                "GDN gated norm",
            ),
            (
                &state.conv,
                if storage == DType::F16 {
                    DType::F16
                } else {
                    DType::F32
                },
                &[ops::QWEN35_GDN_QKV_WIDTH, ops::QWEN35_GDN_CONV_WIDTH][..],
                "GDN convolution state",
            ),
            (
                &state.recurrent,
                DType::F32,
                &[
                    ops::QWEN35_GDN_VALUE_HEADS,
                    ops::QWEN35_GDN_HEAD_DIM,
                    ops::QWEN35_GDN_HEAD_DIM,
                ][..],
                "GDN recurrent state",
            ),
        ] {
            validate_tensor(tensor, ctx, dtype, shape, label)?;
        }
        Ok(())
    }
}

fn core_weights(weights: &DeviceGdnWeights) -> ops::Qwen35GdnCoreWeights<'_> {
    ops::Qwen35GdnCoreWeights {
        conv: &weights.conv1d,
        a_log: &weights.a_log,
        dt_bias: &weights.dt_bias,
        norm: &weights.norm,
    }
}

fn core_state(state: &GdnState) -> ops::Qwen35GdnState<'_> {
    ops::Qwen35GdnState {
        conv: &state.conv,
        recurrent: &state.recurrent,
    }
}

fn validate_linear(
    tensor: &Tensor,
    ctx: &CudaContext,
    input_features: usize,
    output_features: usize,
    label: &str,
) -> Result<()> {
    validate_tensor(
        tensor,
        ctx,
        tensor.dtype(),
        &[input_features, output_features],
        label,
    )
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
        .ok_or_else(|| invalid("Qwen3.5 CUDA allocation size overflow"))?;
    Ok(
        CudaBuffer::alloc_zeros_async(bytes, ctx.device_id(), ctx.stream())
            .map_err(Error::Cuda)?
            .as_tensor(Shape::new(shape), dtype)
            .map_err(Error::Cuda)?,
    )
}

fn view(tensor: &Tensor, shape: Vec<usize>, dtype: DType) -> Result<Tensor> {
    let bytes = shape
        .iter()
        .try_fold(dtype.size_in_bytes(), |bytes, dimension| {
            bytes.checked_mul(*dimension)
        })
        .ok_or_else(|| invalid("Qwen3.5 CUDA view size overflow"))?;
    CudaBuffer::from_tensor(tensor)
        .map_err(Error::Cuda)?
        .view(0, bytes)
        .map_err(Error::Cuda)?
        .as_tensor(Shape::new(shape), dtype)
        .map_err(Error::Cuda)
}

fn tensor_row_view(
    tensor: &Tensor,
    row: usize,
    row_elements: usize,
    shape: Vec<usize>,
    dtype: DType,
) -> Result<Tensor> {
    let element_size = dtype.size_in_bytes();
    let offset = row
        .checked_mul(row_elements)
        .and_then(|elements| elements.checked_mul(element_size))
        .ok_or_else(|| invalid("Qwen3.5 tensor row offset overflow"))?;
    let bytes = row_elements
        .checked_mul(element_size)
        .ok_or_else(|| invalid("Qwen3.5 tensor row size overflow"))?;
    CudaBuffer::from_tensor(tensor)
        .map_err(Error::Cuda)?
        .view(offset, bytes)
        .map_err(Error::Cuda)?
        .as_tensor(Shape::new(shape), dtype)
        .map_err(Error::Cuda)
}

/// A single expert's slice from a `[experts, rows, cols]` stacked tensor.
fn expert_weight_view(
    stacked: &Tensor,
    expert: usize,
    rows: usize,
    cols: usize,
    dtype: DType,
) -> Result<Tensor> {
    let elem_size = dtype.size_in_bytes();
    let expert_bytes = rows * cols * elem_size;
    let offset = expert * expert_bytes;
    CudaBuffer::from_tensor(stacked)
        .map_err(Error::Cuda)?
        .view(offset, expert_bytes)
        .map_err(Error::Cuda)?
        .as_tensor(Shape::new(vec![rows, cols]), dtype)
        .map_err(Error::Cuda)
}

/// View an `[N]` I32 tensor for `len` elements starting at `offset`.
fn i32_slice(tensor: &Tensor, offset: usize, len: usize) -> Result<Tensor> {
    let byte_offset = offset * 4;
    CudaBuffer::from_tensor(tensor)
        .map_err(Error::Cuda)?
        .view(byte_offset, len * 4)
        .map_err(Error::Cuda)?
        .as_tensor(Shape::new(vec![len]), DType::I32)
        .map_err(Error::Cuda)
}

fn invalid(message: impl Into<String>) -> Error {
    Error::Other(message.into())
}

fn zero_centered_rms_norm(
    ctx: &CudaContext,
    input: &Tensor,
    checkpoint_weight: &Tensor,
    output: &Tensor,
    eps: f32,
) -> Result<()> {
    ops::mlp::rms_norm(ctx, input, checkpoint_weight, output, eps)
}

#[cfg(test)]
#[test]
#[ignore = "requires a Thor CUDA device and the Edge provider"]
fn only_expanded_decoder_scratch_uses_shared_expert_rows() {
    assert!(ops::fused_routed_moe_available());
    let ctx = CudaContext::new(0).unwrap();
    for (storage, tokens, residual, compact) in [
        (DType::F16, 4, true, false),
        (DType::BF16, 64, true, false),
        (DType::F16, 64, false, false),
        (DType::F16, 5, true, true),
        (DType::F16, 64, true, true),
    ] {
        let allocate = if residual {
            BaseMoeScratch::for_residual
        } else {
            BaseMoeScratch::with_storage
        };
        let scratch = allocate(&ctx, tokens, 2048, 256, 8, 512, storage).unwrap();
        let rows = if compact { tokens } else { tokens * 8 };
        assert_eq!(scratch.route_intermediate.is_none(), compact);
        for buffer in [&scratch.expert_fused, &scratch.act_packed, &scratch.inter_packed] {
            assert_eq!(buffer.as_ref().unwrap().shape().dims()[0], rows);
        }
        assert_eq!(scratch.assignment_output.shape().dims(), &[tokens * 8, 2048]);
        let size = if compact {
            ops::moe::fused_routed_moe_expanded_workspace_size
        } else {
            ops::fused_routed_moe_workspace_size
        };
        let bytes = size(RoutedMoeConfig::new(256, 8), tokens, 2048, 512).unwrap();
        assert_eq!(scratch.edge_workspace.as_ref().unwrap().len(), bytes);
        ctx.synchronize().unwrap();
    }
}
