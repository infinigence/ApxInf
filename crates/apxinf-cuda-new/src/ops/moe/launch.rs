use apxinf_core::Result;

use super::cuda_contracts::{
    NormalizedAddShared, NormalizedCombine, NormalizedEdgeBf16Decode, NormalizedEdgeNvfp4,
    NormalizedNvfp4Experts, NormalizedRoute, NormalizedRouteTopk,
};
use crate::ffi::abi::{moe as abi, status};
use crate::CudaContext;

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

pub(crate) fn edge_bf16_decode(
    ctx: &CudaContext,
    normalized: NormalizedEdgeBf16Decode,
) -> Result<()> {
    crate::workspace::validate_capture_target(
        ctx.device_id(),
        normalized.bindings.stream as usize,
    )?;
    for buffer in &normalized.storage {
        crate::workspace::retain_buffer(buffer);
    }
    unsafe {
        status::check((if normalized.spec.dtype == 1 {
            abi::apxinf_moe_edge_bf16_decode_storage_f16
        } else {
            abi::apxinf_moe_edge_bf16_decode
        })(
            ctx.runtime(), &normalized.spec, &normalized.bindings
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

pub(crate) fn add_shared_residual(ctx: &CudaContext, normalized: NormalizedAddShared) -> Result<()> {
    crate::workspace::validate_capture_target(
        ctx.device_id(),
        normalized.bindings.stream as usize,
    )?;
    for buffer in &normalized.storage {
        crate::workspace::retain_buffer(buffer);
    }
    unsafe {
        status::check(abi::apxinf_moe_add_shared_residual(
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

pub(crate) fn edge_nvfp4(ctx: &CudaContext, normalized: NormalizedEdgeNvfp4) -> Result<()> {
    edge_nvfp4_scheduled(ctx, normalized, false)
}

pub(crate) fn edge_nvfp4_concurrent(ctx: &CudaContext, normalized: NormalizedEdgeNvfp4) -> Result<()> {
    edge_nvfp4_scheduled(ctx, normalized, true)
}

fn edge_nvfp4_scheduled(
    ctx: &CudaContext,
    normalized: NormalizedEdgeNvfp4,
    concurrent: bool,
) -> Result<()> {
    crate::workspace::validate_capture_target(
        ctx.device_id(),
        normalized.bindings.stream as usize,
    )?;
    for buffer in &normalized.storage {
        crate::workspace::retain_buffer(buffer);
    }
    unsafe {
        let execute = if normalized.spec.dtype == 1 {
            if concurrent {
                abi::apxinf_moe_edge_nvfp4_concurrent_storage_f16
            } else {
                abi::apxinf_moe_edge_nvfp4_storage_f16
            }
        } else if concurrent {
            abi::apxinf_moe_edge_nvfp4_concurrent
        } else {
            abi::apxinf_moe_edge_nvfp4
        };
        status::check(execute(ctx.runtime(), &normalized.spec, &normalized.bindings))
    }
}

pub(crate) fn edge_nvfp4_expanded(ctx: &CudaContext, normalized: NormalizedEdgeNvfp4) -> Result<()> {
    crate::workspace::validate_capture_target(ctx.device_id(), normalized.bindings.stream as usize)?;
    for buffer in &normalized.storage { crate::workspace::retain_buffer(buffer); }
    unsafe { status::check(abi::apxinf_moe_edge_nvfp4_expanded_storage_f16(
        ctx.runtime(), &normalized.spec, &normalized.bindings)) }
}

pub(crate) fn reduce_shared_residual(ctx: &CudaContext, normalized: NormalizedAddShared) -> Result<()> {
    crate::workspace::validate_capture_target(
        ctx.device_id(),
        normalized.bindings.stream as usize,
    )?;
    for buffer in &normalized.storage {
        crate::workspace::retain_buffer(buffer);
    }
    unsafe {
        status::check(abi::apxinf_moe_reduce_shared_residual(
            ctx.runtime(),
            &normalized.spec,
            &normalized.bindings,
        ))
    }
}

pub(crate) fn edge_nvfp4_routed(ctx:&CudaContext,normalized:NormalizedEdgeNvfp4,router:crate::CudaBuffer,renormalize:bool)->Result<()> {
 crate::workspace::validate_capture_target(ctx.device_id(),normalized.bindings.stream as usize)?;
 for buffer in &normalized.storage {crate::workspace::retain_buffer(buffer);}
 unsafe {status::check(abi::apxinf_moe_edge_nvfp4_routed_storage_f16(ctx.runtime(),&normalized.spec,&normalized.bindings,router.ptr(),i32::from(renormalize)))}
}
