use apxinf_core::Result;

use super::contracts::Normalized;
use crate::ffi::abi::{norm as abi, status};
use crate::CudaContext;
use std::rc::Rc;

pub(crate) fn execute(ctx: &CudaContext, normalized: Normalized) -> Result<()> {
    crate::workspace::validate_capture_target(
        ctx.device_id(),
        normalized.bindings.stream as usize,
    )?;
    let storage = Rc::new(normalized.storage.iter().map(|buffer| buffer.retained_for_execution()).collect::<Vec<_>>());
    crate::workspace::retain_resource(&storage);
    unsafe {
        status::check(abi::apxinf_norm_launch(
            ctx.runtime(),
            &normalized.spec,
            &normalized.bindings,
        ))
    }
}
