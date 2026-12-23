//! L2 weight prefetch on a side branch of the context stream.
//!
//! A fork prefetches device ranges into L2 on a second stream once the work
//! already enqueued on the context stream completes; the context stream does
//! not wait for it until [`l2_prefetch_join`]. The prefetch reads only, so it
//! changes timing and never results. A CUDA Graph capture must join every
//! fork before it ends.

use apxinf_core::{Result, Tensor};

use crate::ffi::abi::prefetch as abi;
use crate::ops::gemm::contracts::invalid;
use crate::ops::validation::check_cuda;
use crate::{CudaBuffer, CudaContext};

/// Largest number of tensors one fork accepts.
pub const L2_PREFETCH_MAX_REGIONS: usize = 8;

/// One fork of [`l2_prefetch`]; valid for [`l2_prefetch_wait`] while it is
/// among the last 64 forks on the device. During activation measurement,
/// the ticket represents a skipped fork.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct L2PrefetchTicket(Option<u64>);

/// Fork a side-stream L2 prefetch of the whole storage of each tensor.
pub fn l2_prefetch(ctx: &CudaContext, tensors: &[&Tensor]) -> Result<L2PrefetchTicket> {
    if tensors.is_empty() {
        return Err(invalid("L2 prefetch needs at least one tensor"));
    }
    if tensors.len() > L2_PREFETCH_MAX_REGIONS {
        return Err(invalid(format!(
            "L2 prefetch accepts at most {L2_PREFETCH_MAX_REGIONS} tensors per fork"
        )));
    }
    let mut pointers = Vec::with_capacity(tensors.len());
    let mut bytes = Vec::with_capacity(tensors.len());
    for tensor in tensors {
        let buffer = CudaBuffer::from_tensor(tensor).map_err(apxinf_core::Error::Cuda)?;
        let len = tensor.shape().numel() * tensor.dtype().size_in_bytes();
        pointers.push(buffer.ptr() as *const std::ffi::c_void);
        bytes.push(len.min(buffer.len()) as u64);
    }
    if crate::workspace::is_measurement() {
        return Ok(L2PrefetchTicket(None));
    }
    ctx.stream()
        .set_current_device()
        .map_err(apxinf_core::Error::Cuda)?;
    let mut ticket = 0;
    unsafe {
        check_cuda(abi::apxinf_l2_prefetch_fork(
            ctx.stream().handle(),
            pointers.as_ptr(),
            bytes.as_ptr(),
            tensors.len() as i32,
            &mut ticket,
        ))?;
    }
    Ok(L2PrefetchTicket(Some(ticket)))
}

/// Make the context stream wait until the prefetch of `ticket` completes.
pub fn l2_prefetch_wait(ctx: &CudaContext, ticket: L2PrefetchTicket) -> Result<()> {
    let Some(ticket) = ticket.0 else {
        return Ok(());
    };
    if crate::workspace::is_measurement() {
        return Ok(());
    }
    ctx.stream()
        .set_current_device()
        .map_err(apxinf_core::Error::Cuda)?;
    unsafe { check_cuda(abi::apxinf_l2_prefetch_wait(ctx.stream().handle(), ticket)) }
}

/// Make the context stream wait for every side prefetch forked so far.
pub fn l2_prefetch_join(ctx: &CudaContext) -> Result<()> {
    if crate::workspace::is_measurement() {
        return Ok(());
    }
    ctx.stream()
        .set_current_device()
        .map_err(apxinf_core::Error::Cuda)?;
    unsafe { check_cuda(abi::apxinf_l2_prefetch_join(ctx.stream().handle())) }
}
