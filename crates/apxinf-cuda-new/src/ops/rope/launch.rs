use apxinf_core::Result;

use super::contracts::Normalized;
use crate::ffi::abi::{rope as abi, status};
use crate::CudaContext;
use std::rc::Rc;

pub(crate) fn execute(ctx: &CudaContext, normalized: Normalized) -> Result<()> {
    if crate::workspace::is_measurement() {
        return Ok(());
    }
    crate::workspace::validate_capture_target(
        ctx.device_id(),
        normalized.bindings.stream as usize,
    )?;
    if normalized.spec.rotation_source == abi::ROTATION_MULTIMODAL_F32_IDS
        && crate::workspace::is_capturing()
    {
        // Captured kernels need the allocations, while preparation and capture
        // must be able to reuse the same arena blocks as tensor leases expire.
        let storage = Rc::new(
            normalized
                .storage
                .iter()
                .map(crate::CudaBuffer::retained_for_execution)
                .collect::<Vec<_>>(),
        );
        crate::workspace::retain_resource(&storage);
    }
    unsafe {
        status::check(abi::apxinf_rope_launch(
            ctx.runtime(),
            &normalized.spec,
            &normalized.bindings,
        ))
    }
}
