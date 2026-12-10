use super::cuda_contracts::*;
use crate::ffi::abi::{moe as abi, status};
use crate::CudaContext;
use apxinf_core::Result;
pub(crate) fn route(ctx: &CudaContext, normalized: NormalizedRoute) -> Result<()> {
    crate::workspace::validate_capture_target(
        ctx.device_id(),
        normalized.bindings.stream as usize,
    )?;
    for buffer in &normalized.storage {
        crate::workspace::retain_buffer(buffer);
    }
    unsafe {
        status::check(abi::apxinf_moe_route_topk(
            ctx.runtime(),
            &normalized.spec,
            &normalized.bindings,
        ))
    }
}
pub(crate) fn route_topk(ctx: &CudaContext, normalized: NormalizedRouteTopk) -> Result<()> {
    crate::workspace::validate_capture_target(
        ctx.device_id(),
        normalized.bindings.stream as usize,
    )?;
    for buffer in &normalized.storage {
        crate::workspace::retain_buffer(buffer);
    }
    unsafe {
        status::check(abi::apxinf_moe_route_topk_only(
            ctx.runtime(),
            &normalized.spec,
            &normalized.bindings,
        ))
    }
}
pub(crate) fn combine(ctx: &CudaContext, normalized: NormalizedCombine) -> Result<()> {
    crate::workspace::validate_capture_target(
        ctx.device_id(),
        normalized.bindings.stream as usize,
    )?;
    for buffer in &normalized.storage {
        crate::workspace::retain_buffer(buffer);
    }
    unsafe {
        status::check(abi::apxinf_moe_combine(
            ctx.runtime(),
            &normalized.spec,
            &normalized.bindings,
        ))
    }
}
pub(crate) fn add_shared(ctx: &CudaContext, normalized: NormalizedAddShared) -> Result<()> {
    crate::workspace::validate_capture_target(
        ctx.device_id(),
        normalized.bindings.stream as usize,
    )?;
    for buffer in &normalized.storage {
        crate::workspace::retain_buffer(buffer);
    }
    unsafe {
        status::check(abi::apxinf_moe_add_shared(
            ctx.runtime(),
            &normalized.spec,
            &normalized.bindings,
        ))
    }
}
pub(crate) fn nvfp4_experts(ctx: &CudaContext, normalized: NormalizedNvfp4Experts) -> Result<()> {
    crate::workspace::validate_capture_target(
        ctx.device_id(),
        normalized.bindings.stream as usize,
    )?;
    for buffer in &normalized.storage {
        crate::workspace::retain_buffer(buffer);
    }
    unsafe {
        status::check(abi::apxinf_moe_nvfp4_experts(
            ctx.runtime(),
            &normalized.spec,
            &normalized.bindings,
        ))
    }
}
