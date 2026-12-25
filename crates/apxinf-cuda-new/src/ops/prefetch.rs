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
    let regions: Vec<(&Tensor, usize)> = tensors.iter().map(|tensor| (*tensor, 0)).collect();
    l2_prefetch_ranges(ctx, &regions)
}

/// Fork a side-stream L2 prefetch of a bounded prefix of each tensor.
///
/// Each region is `(tensor, bytes)`; `bytes == 0` prefetches the whole
/// storage, otherwise the range starts at the tensor's allocation and is
/// capped to its length and rounded down to a 32-byte sector. At most
/// [`L2_PREFETCH_MAX_REGIONS`] regions per fork.
pub fn l2_prefetch_ranges(
    ctx: &CudaContext,
    regions: &[(&Tensor, usize)],
) -> Result<L2PrefetchTicket> {
    fork_regions(ctx, regions, true, false).map(|ticket| L2PrefetchTicket(ticket))
}

/// Fork a side-stream L2 prefetch of bounded tensor prefixes without a
/// ticket. The fork is ordered with the context stream only at
/// [`l2_prefetch_join`], which suits a pipeline that never waits on an
/// individual fork; a capture must join before it ends. The touched lines are
/// loaded with an `L2::evict_last` cache hint so they survive the streaming
/// reads that follow them. Each nonempty sector requires a 16-byte aligned base.
pub fn l2_prefetch_ranges_untracked(
    ctx: &CudaContext,
    regions: &[(&Tensor, usize)],
) -> Result<()> {
    fork_regions(ctx, regions, false, true).map(|_| ())
}

fn fork_regions(
    ctx: &CudaContext,
    regions: &[(&Tensor, usize)],
    tracked: bool,
    evict_last: bool,
) -> Result<Option<u64>> {
    if regions.is_empty() {
        return Err(invalid("L2 prefetch needs at least one tensor"));
    }
    if regions.len() > L2_PREFETCH_MAX_REGIONS {
        return Err(invalid(format!(
            "L2 prefetch accepts at most {L2_PREFETCH_MAX_REGIONS} tensors per fork"
        )));
    }
    let mut pointers = Vec::with_capacity(regions.len());
    let mut bytes = Vec::with_capacity(regions.len());
    for (tensor, requested) in regions {
        let buffer = CudaBuffer::from_tensor(tensor).map_err(apxinf_core::Error::Cuda)?;
        if tensor.device() != apxinf_core::Device::Cuda(ctx.device_id()) {
            return Err(invalid("L2 prefetch tensor is on another device"));
        }
        let len = tensor.shape().numel() * tensor.dtype().size_in_bytes();
        let len = len.min(buffer.len());
        let requested = if *requested == 0 {
            len
        } else {
            (*requested).min(len) & !31usize
        };
        // The hinted path uses a vectorized v4.u32 load per sector.
        let alignment = if evict_last { 16 } else { 4 };
        if requested >= 32 && (buffer.ptr() as usize) % alignment != 0 {
            return Err(invalid("unaligned L2 prefetch tensor"));
        }
        pointers.push(buffer.ptr() as *const std::ffi::c_void);
        bytes.push(requested as u64);
    }
    if crate::workspace::is_measurement() {
        return Ok(None);
    }
    ctx.stream()
        .set_current_device()
        .map_err(apxinf_core::Error::Cuda)?;
    let mut ticket = 0u64;
    let ticket_ptr = if tracked {
        &mut ticket as *mut u64
    } else {
        std::ptr::null_mut()
    };
    unsafe {
        if evict_last {
            check_cuda(abi::apxinf_l2_prefetch_fork_hint(
                ctx.stream().handle(),
                pointers.as_ptr(),
                bytes.as_ptr(),
                regions.len() as i32,
                ticket_ptr,
                1,
            ))?;
        } else {
            check_cuda(abi::apxinf_l2_prefetch_fork(
                ctx.stream().handle(),
                pointers.as_ptr(),
                bytes.as_ptr(),
                regions.len() as i32,
                ticket_ptr,
            ))?;
        }
    }
    Ok(tracked.then_some(ticket))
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
