//! Fixed, model-neutral routed MoE baseline. NVFP4 weights use BF16 activations (W4A16).
//! This module does not include the fused W4A4 Edge implementation.
mod contracts;
mod cuda_contracts;
mod execution;
mod fixed_bf16;
mod launch;
mod reference;
pub use contracts::{
    ExpertAssignment, RoutePlan, RoutedMoeConfig, RoutedMoeSemantic, SharedExpertOutput,
};
pub use cuda_contracts::{
    Nvfp4ExpertProjection, RoutedMoeAddSharedArgs, RoutedMoeCombineArgs, RoutedMoeNvfp4ExpertsArgs,
    RoutedMoeRouteArgs, RoutedMoeRouteTopkArgs,
};
pub use execution::{
    routed_moe_add_shared, routed_moe_combine, routed_moe_quantized_experts, routed_moe_route,
    routed_moe_route_topk,
};
pub use fixed_bf16::{moe_route, moe_swiglu_scaled};
pub use reference::{combine_reference, route_topk_reference};
pub const DOC_IDS: &[&str] = &[
    "RoutedMoeRoute",
    "RoutedMoeRouteTopk",
    "RoutedMoeCombine",
    "RoutedMoeAddShared",
    "RoutedMoeNvfp4Experts",
];
