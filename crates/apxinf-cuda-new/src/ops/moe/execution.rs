use super::cuda_contracts::*;
use super::launch;
use crate::CudaContext;
use apxinf_core::Result;
pub fn routed_moe_route(ctx: &CudaContext, args: RoutedMoeRouteArgs<'_>) -> Result<()> {
    launch::route(ctx, normalize_route(ctx, args)?)
}
pub fn routed_moe_route_topk(ctx: &CudaContext, args: RoutedMoeRouteTopkArgs<'_>) -> Result<()> {
    launch::route_topk(ctx, normalize_route_topk(ctx, args)?)
}
pub fn routed_moe_combine(ctx: &CudaContext, args: RoutedMoeCombineArgs<'_>) -> Result<()> {
    launch::combine(ctx, normalize_combine(ctx, args)?)
}
pub fn routed_moe_add_shared(ctx: &CudaContext, args: RoutedMoeAddSharedArgs<'_>) -> Result<()> {
    launch::add_shared(ctx, normalize_add_shared(ctx, args)?)
}
pub fn routed_moe_quantized_experts(
    ctx: &CudaContext,
    args: RoutedMoeNvfp4ExpertsArgs<'_>,
) -> Result<()> {
    launch::nvfp4_experts(ctx, normalize_nvfp4_experts(ctx, args)?)
}
