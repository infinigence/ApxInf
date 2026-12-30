//! L2 warming on a side stream.
//!
//! `l2_warm` forks the context stream onto a side stream and reads the given
//! tensors there, so a later kernel finds them in L2. Inside CUDA Graph
//! capture this becomes a parallel branch that depends on the work enqueued
//! so far and overlaps what follows. It only reads, so results never change.
//! Every warm must be joined with `l2_warm_join` before the stream is
//! synchronized for results or a capture ends.

use std::sync::atomic::Ordering;

use apxinf_core::{Device, Error, Result, Tensor};

use crate::context::WarmStream;
use crate::ffi;
use crate::ffi::abi::cache as abi;
use crate::{CudaBuffer, CudaContext};

const MAX_RANGES: usize = 8;

/// Resolve the side stream for issuing a hint. The warm stream may only be
/// created outside CUDA graph capture: inside capture reuse an already
/// initialized stream, and skip the hint when it is absent.
fn warm_stream_for_hint(ctx: &CudaContext) -> Result<Option<&WarmStream>> {
    // Activation measurement traverses a synthetic arena: it must not create
    // a warm stream or submit any device work, initialized or not.
    if crate::workspace::is_measurement() {
        return Ok(None);
    }
    if let Some(warm) = ctx.warm_stream_ready() {
        return Ok(Some(warm));
    }
    if crate::workspace::is_capturing() {
        return Ok(None);
    }
    ctx.warm_stream().map(Some).map_err(Error::Cuda)
}

/// Fork a read of `tensors` (at most eight) onto the warming side stream.
/// `blocks` CTAs of 512 threads issue the loads; a few SMs suffice and leave
/// the rest to the compute stream.
pub fn l2_warm(ctx: &CudaContext, tensors: &[&Tensor], blocks: usize) -> Result<()> {
    if tensors.is_empty() || tensors.len() > MAX_RANGES || blocks == 0 || blocks > i32::MAX as usize
    {
        return Err(Error::Other(
            "L2 warm takes one to eight tensors and a positive block count".into(),
        ));
    }
    let mut pointers = [std::ptr::null::<std::ffi::c_void>(); MAX_RANGES];
    let mut bytes = [0usize; MAX_RANGES];
    for (index, tensor) in tensors.iter().enumerate() {
        if tensor.device() != Device::Cuda(ctx.device_id()) {
            return Err(Error::Other("L2 warm requires tensors on the context device".into()));
        }
        let buffer = CudaBuffer::from_tensor(tensor).map_err(Error::Cuda)?;
        pointers[index] = buffer.ptr() as *const _;
        bytes[index] = tensor.size_in_bytes().min(buffer.len());
    }
    let Some(warm) = warm_stream_for_hint(ctx)? else {
        return Ok(());
    };
    let main = ctx.stream().handle();
    let side = warm.stream.handle();
    unsafe {
        ffi::check_cuda(ffi::cudaEventRecord(warm.fork, main)).map_err(Error::Cuda)?;
        ffi::check_cuda(ffi::cudaStreamWaitEvent(side, warm.fork, 0)).map_err(Error::Cuda)?;
        ffi::check_cuda(abi::apxinf_cache_l2_warm(
            pointers.as_ptr(),
            bytes.as_ptr(),
            tensors.len() as i32,
            warm.sink.ptr(),
            blocks as i32,
            side,
        ))
        .map_err(Error::Cuda)?;
    }
    warm.pending.store(true, Ordering::Relaxed);
    Ok(())
}

/// Make the context stream wait for every warm forked so far. A no-op when
/// nothing is pending.
pub fn l2_warm_join(ctx: &CudaContext) -> Result<()> {
    // Measurement must not record or wait on events or touch streams.
    if crate::workspace::is_measurement() {
        return Ok(());
    }
    let Some(warm) = ctx.warm_stream_ready() else {
        return Ok(());
    };
    if !warm.pending.swap(false, Ordering::Relaxed) {
        return Ok(());
    }
    unsafe {
        ffi::check_cuda(ffi::cudaEventRecord(warm.join, warm.stream.handle()))
            .map_err(Error::Cuda)?;
        ffi::check_cuda(ffi::cudaStreamWaitEvent(ctx.stream().handle(), warm.join, 0))
            .map_err(Error::Cuda)
    }
}

/// Prefetch the aligned prefix of a weight on the context's warming stream.
/// Call l2_warm_join before finishing the enclosing CUDA graph.
pub fn l2_prefetch_prefix(ctx: &CudaContext, weight: &Tensor, limit: u64) -> Result<()> {
    if weight.device() != Device::Cuda(ctx.device_id()) {
        return Err(Error::Other("prefetch weight must be on the context device".into()));
    }
    let buffer = CudaBuffer::from_tensor(weight).map_err(Error::Cuda)?;
    let bytes = limit.min(weight.size_in_bytes().min(buffer.len()) as u64) & !15;
    if bytes == 0 { return Ok(()); }
    let Some(warm) = warm_stream_for_hint(ctx)? else {
        return Ok(());
    };
    let main = ctx.stream().handle();
    let side = warm.stream.handle();
    unsafe {
        ffi::check_cuda(ffi::cudaEventRecord(warm.fork, main)).map_err(Error::Cuda)?;
        ffi::check_cuda(ffi::cudaStreamWaitEvent(side, warm.fork, 0)).map_err(Error::Cuda)?;
        ffi::check_cuda(abi::apxinf_cache_bulk_prefetch(
            buffer.ptr(), bytes, 64 * 1024, 2, 64, side,
        ))
        .map_err(Error::Cuda)?;
    }
    warm.pending.store(true, Ordering::Relaxed);
    Ok(())
}
