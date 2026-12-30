use apxinf_core::Result;

use super::cuda_contracts::{
    edge_bf16_decode_workspace_size as bf16_workspace_size,
    edge_nvfp4_workspace_size as workspace_size, normalize_add_shared, normalize_combine,
    normalize_edge_bf16_decode, normalize_edge_nvfp4, normalize_nvfp4_experts, normalize_route,
    normalize_route_topk, EdgeBf16DecodeMoeArgs, EdgeNvfp4MoeArgs, RoutedMoeAddSharedArgs,
    RoutedMoeCombineArgs, RoutedMoeNvfp4ExpertsArgs, RoutedMoeRouteArgs, RoutedMoeRouteTopkArgs,
};
use super::launch;
use super::RoutedMoeConfig;
use crate::CudaContext;

/// Execute deterministic softmax/top-k routing and build expert-major
/// assignments on the context stream.
pub fn routed_moe_route(ctx: &CudaContext, args: RoutedMoeRouteArgs<'_>) -> Result<()> {
    launch::route(ctx, normalize_route(ctx, args)?)
}

/// Execute only token-major softmax/top-k routing without expert-major dispatch.
pub fn routed_moe_route_topk(ctx: &CudaContext, args: RoutedMoeRouteTopkArgs<'_>) -> Result<()> {
    launch::route_topk(ctx, normalize_route_topk(ctx, args)?)
}

/// Combine expert-major outputs and add the sigmoid-gated shared expert.
pub fn routed_moe_combine(ctx: &CudaContext, args: RoutedMoeCombineArgs<'_>) -> Result<()> {
    launch::combine(ctx, normalize_combine(ctx, args)?)
}

/// Add the sigmoid-gated shared expert to a token-major routed contribution.
pub fn routed_moe_add_shared(ctx: &CudaContext, args: RoutedMoeAddSharedArgs<'_>) -> Result<()> {
    launch::add_shared(ctx, normalize_add_shared(ctx, args)?)
}

/// Round the combined routed/shared output, then add it into the residual output.
pub fn routed_moe_add_shared_residual(ctx: &CudaContext, args: RoutedMoeAddSharedArgs<'_>) -> Result<()> {
    launch::add_shared_residual(ctx, normalize_add_shared(ctx, args)?)
}

/// Run routed and shared NVFP4 SwiGLU experts without a host route round trip.
///
/// This fixed correctness candidate reads checkpoint-native row-major block
/// scales and writes BF16 outputs for [`routed_moe_combine`](super::routed_moe_combine).
pub fn routed_moe_quantized_experts(
    ctx: &CudaContext,
    args: RoutedMoeNvfp4ExpertsArgs<'_>,
) -> Result<()> {
    launch::nvfp4_experts(ctx, normalize_nvfp4_experts(ctx, args)?)
}

pub const fn fused_routed_moe_available() -> bool {
    cfg!(apxinf_edge_nvfp4_moe)
}

pub fn fused_routed_moe_workspace_size(
    config: RoutedMoeConfig,
    tokens: usize,
    hidden: usize,
    intermediate: usize,
) -> Result<usize> {
    workspace_size(config, tokens, hidden, intermediate)
}

/// Workspace for [`fused_routed_moe_expanded`] only. Callers sharing one
/// allocation with token-major execution must use [`fused_routed_moe_workspace_size`].
pub fn fused_routed_moe_expanded_workspace_size(
    config: RoutedMoeConfig,
    tokens: usize,
    hidden: usize,
    intermediate: usize,
) -> Result<usize> {
    super::cuda_contracts::expanded_workspace_size(config, tokens, hidden, intermediate)
}

/// Execute the SM110 TensorRT-Edge-LLM CuTeDSL routed NVFP4 MoE kernel.
///
/// The result already includes top-k routing weights and is token-major. The
/// caller remains responsible for adding the gated shared expert.
pub fn fused_routed_moe(ctx: &CudaContext, args: EdgeNvfp4MoeArgs<'_>) -> Result<()> {
    launch::edge_nvfp4(ctx, normalize_edge_nvfp4(ctx, args)?)
}

/// Execute routed MoE alongside independently captured peer work.
///
/// This creates no stream or peer operation. On qualified CUDA13.2+ SM110
/// hardware, the M4 Qwen geometry leaves two SMs for that peer. Other shapes
/// use the ordinary grid. Numerics, bindings and workspace are unchanged.
pub fn fused_routed_moe_concurrent(ctx: &CudaContext, args: EdgeNvfp4MoeArgs<'_>) -> Result<()> {
    launch::edge_nvfp4_concurrent(ctx, normalize_edge_nvfp4(ctx, args)?)
}

pub const fn small_routed_moe_available() -> bool {
    cfg!(apxinf_edge_bf16_moe)
}

pub fn small_routed_moe_workspace_size(
    config: RoutedMoeConfig,
    hidden: usize,
    intermediate: usize,
) -> Result<usize> {
    bf16_workspace_size(config, hidden, intermediate)
}

/// Execute one BF16 decode row through TensorRT-Edge-LLM's grouped Tensor
/// Core FC1/SwiGLU/FC2 path. The output contains only the weighted routed
/// contribution; the caller adds the gated shared expert.
pub fn small_routed_moe(ctx: &CudaContext, args: EdgeBf16DecodeMoeArgs<'_>) -> Result<()> {
    launch::edge_bf16_decode(ctx, normalize_edge_bf16_decode(ctx, args)?)
}

/// Produce the eight rounded FP16 route contributions without summing them.
pub fn fused_routed_moe_expanded(ctx: &CudaContext, args: EdgeNvfp4MoeArgs<'_>) -> Result<()> {
    launch::edge_nvfp4_expanded(ctx, super::cuda_contracts::normalize_edge_nvfp4_expanded(ctx, args)?)
}

pub fn routed_moe_reduce_shared_residual(ctx: &CudaContext, args: RoutedMoeAddSharedArgs<'_>) -> Result<()> {
    launch::reduce_shared_residual(ctx, super::cuda_contracts::normalize_reduce_shared_residual(ctx, args)?)
}

/// Single-row router, deterministic expert layout, and routed projection producer.
pub fn fused_routed_moe_concurrent_routed(ctx:&CudaContext,args:EdgeNvfp4MoeArgs<'_>,logits:&apxinf_core::Tensor)->Result<()> {
 use apxinf_core::DType;
 use crate::ops::gemm::contracts::{invalid,tensor_storage};
 if ctx.caps().sm!=110 || args.input.dtype()!=DType::F16 || args.input.shape().dims()!=[1,2048] || args.config.experts!=256 || args.config.top_k!=8 || args.intermediate!=512 {return Err(invalid("unsupported fused router geometry"));}
 super::cuda_contracts::validate_aliases(ctx,&[logits,args.input,args.weights.fc1_weight,args.weights.fc1_scales,args.weights.fc1_alpha,args.weights.input_global_scale,args.weights.fc2_weight,args.weights.fc2_scales,args.weights.fc2_alpha,args.weights.down_input_scale],&[args.expert_ids,args.expert_weights,args.output])?;
 let router=tensor_storage(ctx,logits,DType::F16,&[1,256])?;
 let renormalize=args.config.renormalize;
 let mut normalized=normalize_edge_nvfp4(ctx,args)?;
 normalized.storage.push(router.clone());
 launch::edge_nvfp4_routed(ctx,normalized,router,renormalize)
}

/// Update the FP16 residual and normalize its rounded value for the next mixer.
pub fn routed_moe_finish_norm(
    ctx: &CudaContext,
    args: RoutedMoeAddSharedArgs<'_>,
    weight: &apxinf_core::Tensor,
    normalized: &apxinf_core::Tensor,
    epsilon: f32,
) -> Result<()> {
    use crate::ffi::abi::{moe as abi, status};
    use crate::ops::gemm::contracts::tensor_storage;
    use apxinf_core::DType;

    super::cuda_contracts::validate_aliases(
        ctx,
        &[args.routed_output, args.shared_output, args.shared_gate_logits, weight],
        &[&*args.output, normalized],
    )?;
    let hidden = args.output.clone();
    let args = super::cuda_contracts::normalize_reduce_shared_residual(ctx, args)?;
    let rows = args.spec.tokens as usize;
    let w = tensor_storage(ctx, weight, DType::F16, &[2048])?;
    let y = tensor_storage(ctx, normalized, DType::F16, &[rows, 2048])?;
    let b = &args.bindings;
    let addresses = b.routed_output as usize | b.shared_output as usize
        | b.output as usize | w.ptr() as usize | y.ptr() as usize;
    if ctx.caps().sm != 110 || rows < 4096 || rows > i32::MAX as usize / 8192
        || epsilon != 1.0e-6 || addresses & 15 != 0
    {
        launch::reduce_shared_residual(ctx, args)?;
        return crate::ops::mlp::rms_norm(ctx, &hidden, weight, normalized, epsilon);
    }
    crate::workspace::validate_capture_target(ctx.device_id(), b.stream as usize)?;
    for buffer in args.storage.iter().chain([&w, &y]) {
        crate::workspace::retain_buffer(buffer);
    }
    unsafe {
        status::check(abi::apxinf_moe_finish_norm_f16(
            ctx.runtime(), &args.spec, b, w.ptr(), y.ptr(), epsilon,
        ))
    }
}
