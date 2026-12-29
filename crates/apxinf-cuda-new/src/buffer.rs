//! Safe wrapper around CUDA device memory.

use std::ffi::c_void;
use std::sync::Arc;

use apxinf_core::storage::{GpuStorageHandle, Storage};
use apxinf_core::{DType, Device, Shape, Tensor};

use crate::ffi;

#[derive(Clone, Copy, Debug)]
pub struct CudaDeviceAddress {
    ptr: *mut c_void,
    len: usize,
    device: usize,
}

impl CudaDeviceAddress {
    pub(crate) fn ptr(self) -> *mut c_void {
        self.ptr
    }

    pub fn len(self) -> usize {
        self.len
    }

    pub fn device(self) -> usize {
        self.device
    }
}

struct CudaAllocation {
    ptr: *mut c_void,
    device: usize,
}

// SAFETY: this allocation is released through the CUDA runtime and its raw
// device address may be shared across host threads.
unsafe impl Send for CudaAllocation {}
unsafe impl Sync for CudaAllocation {}

impl Drop for CudaAllocation {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe {
                let mut previous = 0i32;
                let queried = ffi::cudaGetDevice(&mut previous) == ffi::CUDA_SUCCESS;
                let switched = queried && ffi::cudaSetDevice(self.device as i32) == ffi::CUDA_SUCCESS;
                let _ = ffi::cudaFree(self.ptr);
                if switched && previous != self.device as i32 {
                    let _ = ffi::cudaSetDevice(previous);
                }
            }
        }
    }
}

/// Owns a block of GPU memory. Automatically freed on drop.
#[derive(Clone)]
pub struct CudaBuffer {
    ptr: *mut c_void,
    len: usize,
    device: usize,
    owner: Arc<dyn std::any::Any + Send + Sync>,
    retained_owner: Arc<dyn std::any::Any + Send + Sync>,
}

// SAFETY: CUDA device pointers can be sent between threads.
unsafe impl Send for CudaBuffer {}
unsafe impl Sync for CudaBuffer {}

impl CudaBuffer {
    /// Stable allocation owner, including buffers wrapped into tensor handles.
    pub(crate) fn allocation_owner(&self) -> &Arc<dyn std::any::Any + Send + Sync> {
        let mut owner = &self.owner;
        while let Some(buffer) = owner.downcast_ref::<CudaBuffer>() {
            owner = &buffer.owner;
        }
        owner
    }

    /// Allocate `num_bytes` of device memory.
    pub fn alloc(num_bytes: usize, device: usize) -> Result<Self, String> {
        if crate::workspace::is_measurement() {
            return Err("device allocation during activation measurement".into());
        }
        let mut previous = 0i32;
        unsafe {
            ffi::check_cuda(ffi::cudaGetDevice(&mut previous))?;
            let switched = previous != device as i32;
            if switched { ffi::check_cuda(ffi::cudaSetDevice(device as i32))?; }
            let mut ptr: *mut c_void = std::ptr::null_mut();
            let raw_status = ffi::cudaMalloc(&mut ptr, num_bytes);
            if raw_status != ffi::CUDA_SUCCESS {
                // cudaMalloc reports the failure in its return code and also leaves
                // it as the runtime last error. Callers that surface the Err must
                // not leak that sticky error into the next launch check.
                let _ = ffi::cudaGetLastError();
            }
            if switched { let _ = ffi::cudaSetDevice(previous); }
            ffi::check_cuda(raw_status)?;
            Ok(Self::from_allocation(ptr, num_bytes, device))
        }
    }

    /// Like [`alloc`](Self::alloc), but reports device out-of-memory as
    /// `Ok(None)` for callers that have a working fallback. The runtime records
    /// the failed `cudaMalloc` as the last error; it is cleared so a later
    /// launch check does not misattribute it. Other failures are returned.
    pub fn try_alloc(num_bytes: usize, device: usize) -> Result<Option<Self>, String> {
        if crate::workspace::is_measurement() {
            return Err("allocation during activation measurement".into());
        }
        let mut previous = 0i32;
        unsafe {
            ffi::check_cuda(ffi::cudaGetDevice(&mut previous))?;
            let switched = previous != device as i32;
            if switched { ffi::check_cuda(ffi::cudaSetDevice(device as i32))?; }
            let mut ptr: *mut c_void = std::ptr::null_mut();
            let status = ffi::cudaMalloc(&mut ptr, num_bytes);
            if status != ffi::CUDA_SUCCESS {
                let _ = ffi::cudaGetLastError();
            }
            if switched { let _ = ffi::cudaSetDevice(previous); }
            if status == ffi::CUDA_ERROR_MEMORY_ALLOCATION {
                return Ok(None);
            }
            ffi::check_cuda(status)?;
            Ok(Some(Self::from_allocation(ptr, num_bytes, device)))
        }
    }

    fn from_allocation(ptr: *mut c_void, num_bytes: usize, device: usize) -> Self {
        let owner: Arc<dyn std::any::Any + Send + Sync> = Arc::new(CudaAllocation { ptr, device });
        Self {
            ptr,
            len: num_bytes,
            device,
            owner: Arc::clone(&owner),
            retained_owner: owner,
        }
    }

    /// A synthetic-address buffer used only by a virtual measurement pass.
    ///
    /// The logical offset is tracked by the workspace state, not by this
    /// synthetic pointer, which must never be dereferenced. `owner` keeps
    /// the workspace lease alive so the block is returned to the free list on
    /// drop; `retained_owner` is a no-op because there is no device allocation
    /// to retain.
    pub(crate) fn dummy(
        len: usize,
        device: usize,
        offset: usize,
        owner: Arc<dyn std::any::Any + Send + Sync>,
    ) -> Self {
        let noop: Arc<dyn std::any::Any + Send + Sync> = Arc::new(());
        Self {
            ptr: (crate::workspace::VIRTUAL_ADDRESS_BASE + offset) as *mut c_void,
            len,
            device,
            owner,
            retained_owner: noop,
        }
    }

    /// Activation measurement submits no device work. A host upload into a
    /// synthetic arena view is skipped. One into real device memory is
    /// rejected: skipping it silently could leave a host-side cache describing
    /// data that never reached the device, so such uploads must happen before
    /// measurement. Device-side fills and copies are skipped for every buffer
    /// because the real traversal repeats them.
    fn skip_host_upload_during_measurement(&self) -> Result<bool, String> {
        if !crate::workspace::is_measurement() {
            return Ok(false);
        }
        if crate::workspace::is_synthetic_address(self.ptr as usize) {
            return Ok(true);
        }
        Err(
            "host upload into device memory during activation measurement; \
             upload persistent data before measuring"
                .into(),
        )
    }

    /// Allocate and zero-fill.
    pub fn alloc_zeros(num_bytes: usize, device: usize) -> Result<Self, String> {
        let buf = Self::alloc(num_bytes, device)?;
        buf.zero()?;
        Ok(buf)
    }

    /// Allocate and zero-fill asynchronously on the given stream.
    pub fn alloc_zeros_async(
        num_bytes: usize,
        device: usize,
        stream: &crate::CudaStream,
    ) -> Result<Self, String> {
        if stream.device() != device {
            return Err(format!(
                "CUDA buffer is on device {device}, but zero stream targets device {}",
                stream.device()
            ));
        }
        let buf = Self::alloc(num_bytes, device)?;
        buf.zero_async(stream)?;
        Ok(buf)
    }

    pub(crate) fn with_device<T>(
        &self,
        operation: impl FnOnce() -> Result<T, String>,
    ) -> Result<T, String> {
        let mut previous = 0i32;
        unsafe {
            ffi::check_cuda(ffi::cudaGetDevice(&mut previous))?;
            let switched = previous != self.device as i32;
            if switched { ffi::check_cuda(ffi::cudaSetDevice(self.device as i32))?; }
            struct Restore { previous: i32, device: i32 }
            impl Drop for Restore {
                fn drop(&mut self) {
                    if self.previous != self.device {
                        unsafe { let _ = ffi::cudaSetDevice(self.previous); }
                    }
                }
            }
            let _restore = Restore { previous, device: self.device as i32 };
            operation()
        }
    }
    /// Copy host data after earlier work on `stream`, and do not return until
    /// the pageable host slice is no longer needed by CUDA.
    pub fn copy_from_host_on(&self, src: &[u8], stream: &crate::CudaStream) -> Result<(), String> {
        if self.skip_host_upload_during_measurement()? {
            return Ok(());
        }
        if src.len() > self.len {
            return Err(format!(
                "source of {} bytes exceeds buffer size {}",
                src.len(), self.len
            ));
        }
        if stream.device() != self.device {
            return Err(format!(
                "CUDA buffer is on device {}, but copy stream targets device {}",
                self.device,
                stream.device()
            ));
        }
        stream.with_current_device(|| unsafe {
            ffi::check_cuda(ffi::cudaMemcpyAsync(
                self.ptr,
                src.as_ptr() as *const c_void,
                src.len(),
                ffi::cudaMemcpyKind::cudaMemcpyHostToDevice,
                stream.handle(),
            ))?;
            ffi::check_cuda(ffi::cudaStreamSynchronize(stream.handle()))
        })
    }

    /// Enqueue a copy of `region[src_offset..src_offset + len]` to `self[dst_offset..]` on `stream` and return without
    /// waiting for it (a region that is not page-locked may block this thread while the driver stages the bytes). The
    /// region stays valid until the copy completes: dropping it waits for the device. Order later work on the copy with
    /// a [`crate::CudaEvent`] recorded on `stream`.
    pub fn copy_from_region_async(
        &self,
        dst_offset: usize,
        region: &PinnedRegion,
        src_offset: usize,
        len: usize,
        stream: &crate::CudaStream,
    ) -> Result<(), String> {
        if self.skip_host_upload_during_measurement()? {
            return Ok(());
        }
        if src_offset
            .checked_add(len)
            .is_none_or(|end| end > region.len())
        {
            return Err(format!(
                "region copy [{src_offset}..+{len}] exceeds {} bytes",
                region.len()
            ));
        }
        if dst_offset.checked_add(len).is_none_or(|end| end > self.len) {
            return Err(format!(
                "region copy of {len} bytes at {dst_offset} exceeds the {}-byte buffer",
                self.len
            ));
        }
        if stream.device() != self.device {
            return Err(format!(
                "CUDA buffer is on device {}, but copy stream targets device {}",
                self.device,
                stream.device()
            ));
        }
        stream.with_current_device(|| unsafe {
            ffi::check_cuda(ffi::cudaMemcpyAsync(
                (self.ptr as *mut u8).add(dst_offset) as *mut c_void,
                region.bytes().as_ptr().add(src_offset) as *const c_void,
                len,
                ffi::cudaMemcpyKind::cudaMemcpyHostToDevice,
                stream.handle(),
            ))
        })
    }

    /// Queue a host-to-device copy of `len` bytes from pinned host memory.
    ///
    /// The copy is ordered on `ctx.stream()` instead of a synchronous
    /// default-stream `cudaMemcpy`: earlier kernels reading the same
    /// bytes still see the old contents, and later kernels see the new ones.
    /// The device reads the source when the copy executes, so the caller must
    /// keep `[source_byte_offset, source_byte_offset + len)` stable until then.
    pub fn copy_from_host_async(
        &self,
        ctx: &crate::CudaContext,
        byte_offset: usize,
        source: &crate::HostMappedBuffer,
        source_byte_offset: usize,
        len: usize,
    ) -> Result<(), String> {
        if source.device != self.device || self.device != ctx.device_id() {
            return Err("mapped copy device mismatch".into());
        }
        let end = byte_offset
            .checked_add(len)
            .ok_or_else(|| "mapped copy range overflow".to_string())?;
        if end > self.len {
            return Err(format!(
                "mapped copy [{byte_offset}..{end}] exceeds {} bytes",
                self.len
            ));
        }
        let source_end = source_byte_offset
            .checked_add(len)
            .ok_or_else(|| "mapped copy range overflow".to_string())?;
        if source_end > source.len {
            return Err(format!(
                "mapped copy source [{source_byte_offset}..{source_end}] exceeds {} bytes",
                source.len
            ));
        }
        ctx.stream().with_current_device(|| unsafe {
            ffi::check_cuda(ffi::cudaMemcpyAsync(
                (self.ptr as *mut u8).add(byte_offset).cast(),
                (source.host_ptr as *const u8).add(source_byte_offset).cast(),
                len,
                ffi::cudaMemcpyKind::cudaMemcpyHostToDevice,
                ctx.stream().handle(),
            ))
        })
    }

    /// Copy data from this device buffer to host.
    pub fn copy_to_host(&self, dst: &mut [u8]) -> Result<(), String> {
        if crate::workspace::is_measurement() {
            return Err("device readback during activation measurement".into());
        }
        if dst.len() > self.len {
            return Err(format!(
                "destination of {} bytes exceeds buffer size {}",
                dst.len(), self.len
            ));
        }
        self.with_device(|| unsafe {
            ffi::check_cuda(ffi::cudaMemcpy(
                dst.as_mut_ptr() as *mut c_void,
                self.ptr,
                dst.len(),
                ffi::cudaMemcpyKind::cudaMemcpyDeviceToHost,
            ))
        })
    }

    /// Copy device data after earlier work on `stream`, and do not return
    /// until `dst` contains the completed result.
    pub fn copy_to_host_on(
        &self,
        dst: &mut [u8],
        stream: &crate::CudaStream,
    ) -> Result<(), String> {
        if crate::workspace::is_measurement() {
            return Err("device readback during activation measurement".into());
        }
        if dst.len() > self.len {
            return Err(format!(
                "destination of {} bytes exceeds buffer size {}",
                dst.len(), self.len
            ));
        }
        if stream.device() != self.device {
            return Err(format!(
                "CUDA buffer is on device {}, but copy stream targets device {}",
                self.device,
                stream.device()
            ));
        }
        stream.with_current_device(|| unsafe {
            ffi::check_cuda(ffi::cudaMemcpyAsync(
                dst.as_mut_ptr() as *mut c_void,
                self.ptr,
                dst.len(),
                ffi::cudaMemcpyKind::cudaMemcpyDeviceToHost,
                stream.handle(),
            ))?;
            ffi::check_cuda(ffi::cudaStreamSynchronize(stream.handle()))
        })
    }

    /// Zero-fill the buffer on device, without a host staging allocation.
    pub fn zero(&self) -> Result<(), String> {
        if crate::workspace::is_measurement() {
            return Ok(());
        }
        self.with_device(|| unsafe { ffi::check_cuda(ffi::cudaMemset(self.ptr, 0, self.len)) })
    }

    /// Device-to-device async copy of `num_bytes` from `source` on `stream`.
    pub fn copy_from_device_async(
        &self,
        source: &CudaBuffer,
        num_bytes: usize,
        stream: &crate::CudaStream,
    ) -> Result<(), String> {
        if crate::workspace::is_measurement() {
            return Ok(());
        }
        if num_bytes > self.len || num_bytes > source.len {
            return Err(format!(
                "device copy of {num_bytes} bytes exceeds {} or {}",
                self.len, source.len
            ));
        }
        if source.device != self.device || stream.device() != self.device {
            return Err(format!(
                "device copy device mismatch: self={}, source={}, stream={}",
                self.device, source.device, stream.device()
            ));
        }
        stream.with_current_device(|| unsafe {
            ffi::check_cuda(ffi::cudaMemcpyAsync(
                self.ptr,
                source.ptr,
                num_bytes,
                ffi::cudaMemcpyKind::cudaMemcpyDeviceToDevice,
                stream.handle(),
            ))
        })
    }

    /// Fill the first `num_bytes` with `value` on `stream`.
    pub fn memset_async(
        &self,
        value: i32,
        num_bytes: usize,
        stream: &crate::CudaStream,
    ) -> Result<(), String> {
        if crate::workspace::is_measurement() {
            return Ok(());
        }
        if num_bytes > self.len {
            return Err(format!(
                "memset of {num_bytes} bytes exceeds the {} byte buffer",
                self.len
            ));
        }
        if stream.device() != self.device {
            return Err(format!(
                "CUDA buffer is on device {}, stream targets device {}",
                self.device, stream.device()
            ));
        }
        stream.with_current_device(|| unsafe {
            ffi::check_cuda(ffi::cudaMemsetAsync(
                self.ptr,
                value,
                num_bytes,
                stream.handle(),
            ))
        })
    }

    /// Fill `height` runs of `width` bytes, the first at `offset` and each
    /// `pitch` bytes after the last.
    pub fn memset_2d_async(
        &self,
        value: i32,
        offset: usize,
        pitch: usize,
        width: usize,
        height: usize,
        stream: &crate::CudaStream,
    ) -> Result<(), String> {
        if crate::workspace::is_measurement() {
            return Ok(());
        }
        if width > pitch {
            return Err(format!("memset2d width {width} exceeds pitch {pitch}"));
        }
        let span = match height.checked_sub(1).and_then(|last| {
            last.checked_mul(pitch)
                .and_then(|skip| skip.checked_add(width))
                .and_then(|end| end.checked_add(offset))
        }) {
            Some(span) => span,
            None if height == 0 => return Ok(()),
            None => return Err("memset2d extent overflow".into()),
        };
        if span > self.len {
            return Err(format!(
                "memset2d of {height}x{width} bytes at {offset} exceeds the {} byte buffer",
                self.len
            ));
        }
        if width == 0 {
            return Ok(());
        }
        if stream.device() != self.device {
            return Err(format!(
                "CUDA buffer is on device {}, stream targets device {}",
                self.device, stream.device()
            ));
        }
        stream.with_current_device(|| unsafe {
            ffi::check_cuda(ffi::cudaMemset2DAsync(
                (self.ptr as *mut u8).add(offset) as *mut c_void,
                pitch,
                value,
                width,
                height,
                stream.handle(),
            ))
        })
    }

    /// Enqueue a zero-fill on `stream`.
    ///
    /// Unlike [`Self::zero`], this operation participates in CUDA Graph
    /// capture and preserves ordering with kernels submitted to the stream.
    pub fn zero_async(&self, stream: &crate::CudaStream) -> Result<(), String> {
        if crate::workspace::is_measurement() {
            return Ok(());
        }
        if stream.device() != self.device {
            return Err(format!(
                "CUDA buffer is on device {}, but zero stream targets device {}",
                self.device,
                stream.device()
            ));
        }
        stream.with_current_device(|| unsafe {
            ffi::check_cuda(ffi::cudaMemsetAsync(self.ptr, 0, self.len, stream.handle()))
        })
    }

    /// Raw device pointer for crate-internal launch code.
    pub(crate) fn ptr(&self) -> *mut c_void {
        self.ptr
    }

    /// Number of allocated bytes.
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn device(&self) -> usize {
        self.device
    }

    pub fn address(&self) -> CudaDeviceAddress {
        CudaDeviceAddress {
            ptr: self.ptr,
            len: self.len,
            device: self.device,
        }
    }

    /// Create a bounds-checked view which keeps the parent allocation alive.
    pub fn view(&self, byte_offset: usize, len: usize) -> Result<Self, String> {
        let end = byte_offset
            .checked_add(len)
            .ok_or_else(|| "CUDA buffer view range overflow".to_string())?;
        if end > self.len {
            return Err(format!(
                "CUDA buffer view [{byte_offset}..{end}] exceeds {} bytes",
                self.len
            ));
        }
        let ptr = (self.ptr as *mut u8).wrapping_add(byte_offset) as *mut c_void;
        Ok(Self {
            ptr,
            len,
            device: self.device,
            owner: Arc::clone(&self.owner),
            retained_owner: Arc::clone(&self.retained_owner),
        })
    }

    /// Create a view with a custom owner. The owner must retain this
    /// allocation (directly or indirectly) for as long as the view is live.
    pub(crate) fn view_with_owner(
        &self,
        byte_offset: usize,
        len: usize,
        owner: Arc<dyn std::any::Any + Send + Sync>,
        retained_owner: Arc<dyn std::any::Any + Send + Sync>,
    ) -> Result<Self, String> {
        let end = byte_offset
            .checked_add(len)
            .ok_or_else(|| "CUDA buffer view range overflow".to_string())?;
        if end > self.len {
            return Err(format!(
                "CUDA buffer view [{byte_offset}..{end}] exceeds {} bytes",
                self.len
            ));
        }
        let ptr = (self.ptr as *mut u8).wrapping_add(byte_offset) as *mut c_void;
        Ok(Self {
            ptr,
            len,
            device: self.device,
            owner,
            retained_owner,
        })
    }

    /// Borrow CUDA tensor storage as a buffer while retaining its allocation.
    pub fn from_tensor(tensor: &Tensor) -> Result<Self, String> {
        let device = match tensor.device() {
            Device::Cuda(device) => device,
            device => return Err(format!("expected CUDA tensor, got {device:?}")),
        };
        let handle = tensor
            .storage()
            .as_gpu()
            .ok_or_else(|| "CUDA tensor has no GPU storage".to_string())?;
        let owner = handle
            .owner()
            .cloned()
            .ok_or_else(|| "CUDA tensor storage has no owning allocation".to_string())?;
        if let Some(parent) = owner.downcast_ref::<CudaBuffer>() {
            let offset = (handle.ptr() as usize)
                .checked_sub(parent.ptr as usize)
                .ok_or_else(|| "CUDA tensor pointer precedes its owning buffer".to_string())?;
            return parent.view(offset, handle.len());
        }
        Ok(Self {
            ptr: handle.ptr() as *mut c_void,
            len: handle.len(),
            device,
            retained_owner: Arc::clone(&owner),
            owner,
        })
    }

    /// Retain the backing allocation without pinning a workspace suballocation.
    /// Native executions hold raw pointers for graph replay; the graph-owned
    /// arena keeps those addresses valid while the tensor lease controls reuse.
    pub(crate) fn retained_for_execution(&self) -> Self {
        Self {
            ptr: self.ptr,
            len: self.len,
            device: self.device,
            owner: Arc::clone(&self.retained_owner),
            retained_owner: Arc::clone(&self.retained_owner),
        }
    }

    /// Turn an owned CUDA allocation into a Tensor while preserving ownership.
    pub(crate) fn into_tensor(self, shape: Shape, dtype: DType) -> Tensor {
        let device = Device::Cuda(self.device);
        // SAFETY: `self` owns this CUDA allocation and is retained by the
        // handle. `as_tensor` checks that shape and dtype exactly cover it.
        let handle = unsafe {
            GpuStorageHandle::from_raw_parts(self.ptr as usize, self.len, Some(Arc::new(self)))
        };
        // SAFETY: the handle and tensor use the same CUDA device, and the
        // allocation size was validated by `as_tensor`.
        unsafe {
            Tensor::from_raw_parts_unchecked(shape, dtype, device, Storage::Gpu { device, handle })
        }
    }

    /// Borrow this allocation as a tensor while retaining shared ownership.
    /// The caller must ensure the requested shape and dtype exactly describe
    /// the underlying bytes.
    pub fn as_tensor(&self, shape: Shape, dtype: DType) -> Result<Tensor, String> {
        let expected = shape
            .numel()
            .checked_mul(dtype.size_in_bytes())
            .ok_or_else(|| "CUDA tensor byte size overflow".to_string())?;
        if expected != self.len {
            return Err(format!(
                "CUDA tensor view needs {expected} bytes, buffer has {}",
                self.len
            ));
        }
        Ok(self.clone().into_tensor(shape, dtype))
    }

    /// Device-to-device copy into a fresh allocation. The returned tensor stays
    /// readable after later writes to `self` (unlike [`as_tensor`]).
    pub fn to_owned_tensor(
        &self,
        shape: Shape,
        dtype: DType,
        stream: &crate::CudaStream,
    ) -> Result<Tensor, String> {
        let expected = shape
            .numel()
            .checked_mul(dtype.size_in_bytes())
            .ok_or_else(|| "CUDA tensor byte size overflow".to_string())?;
        if expected != self.len {
            return Err(format!(
                "CUDA tensor copy needs {expected} bytes, buffer has {}",
                self.len
            ));
        }
        let owned = Self::alloc(expected, self.device)?;
        owned.copy_from_device_async(self, expected, stream)?;
        owned.as_tensor(shape, dtype)
    }
}

/// Host bytes that device copies read directly, optionally page-locked for DMA.
///
/// `owner` keeps the bytes alive (for example a read-only file map). [`Self::register`] page-locks them with
/// `cudaHostRegister`, so [`CudaBuffer::copy_from_region_async`] becomes a DMA with no CPU copy and no staging buffer.
/// An unregistered region is copied through the driver's pageable path, which is correct but slower and may block the
/// calling thread while it stages. Registration pins host memory until the region is dropped; dropping waits for the
/// device to finish every copy issued from it, then unregisters.
pub struct PinnedRegion {
    owner: Arc<dyn AsRef<[u8]> + Send + Sync>,
    device: usize,
    pinned: bool,
}

impl PinnedRegion {
    /// A region whose copies use the pageable path.
    pub fn unregistered(owner: Arc<dyn AsRef<[u8]> + Send + Sync>, device: usize) -> Self {
        Self { owner, device, pinned: false }
    }

    /// Page-lock the bytes. On failure nothing is registered; callers that can live without DMA fall back to
    /// [`Self::unregistered`] (the driver or file system may refuse, or host memory limits may be exceeded).
    pub fn register(owner: Arc<dyn AsRef<[u8]> + Send + Sync>, device: usize) -> Result<Self, String> {
        let bytes: &[u8] = (*owner).as_ref();
        if bytes.is_empty() {
            return Ok(Self::unregistered(owner, device));
        }
        unsafe {
            let mut previous = 0i32;
            ffi::check_cuda(ffi::cudaGetDevice(&mut previous))?;
            let switched = previous != device as i32;
            if switched { ffi::check_cuda(ffi::cudaSetDevice(device as i32))?; }
            // read-only: the device never writes through this registration, so read-only file maps are accepted
            let status = ffi::cudaHostRegister(
                bytes.as_ptr() as *mut c_void,
                bytes.len(),
                ffi::cudaHostRegisterPortable | ffi::cudaHostRegisterReadOnly,
            );
            if status != ffi::CUDA_SUCCESS {
                // A refused registration is recoverable (callers fall back to the pageable path), but the runtime
                // keeps the error pending and the next native call that checks `cudaGetLastError` would report it.
                let _ = ffi::cudaGetLastError();
            }
            if switched { let _ = ffi::cudaSetDevice(previous); }
            ffi::check_cuda(status)?;
        }
        Ok(Self { owner, device, pinned: true })
    }

    pub fn bytes(&self) -> &[u8] {
        (*self.owner).as_ref()
    }

    pub fn len(&self) -> usize {
        self.bytes().len()
    }

    pub fn is_empty(&self) -> bool {
        self.bytes().is_empty()
    }

    /// Whether copies from this region are DMA transfers.
    pub fn is_pinned(&self) -> bool {
        self.pinned
    }
}

impl Drop for PinnedRegion {
    fn drop(&mut self) {
        if !self.pinned {
            return;
        }
        unsafe {
            // copies issued from this region may still be in flight
            let mut previous = 0i32;
            let queried = ffi::cudaGetDevice(&mut previous) == ffi::CUDA_SUCCESS;
            let switched = queried && ffi::cudaSetDevice(self.device as i32) == ffi::CUDA_SUCCESS;
            let _ = ffi::cudaDeviceSynchronize();
            let _ = ffi::cudaHostUnregister(self.bytes().as_ptr() as *mut c_void);
            if switched && previous != self.device as i32 {
                let _ = ffi::cudaSetDevice(previous);
            }
        }
    }
}

/// Page-locked host memory mapped into the CUDA device address space.
///
/// This is used for small graph inputs (for example token and position IDs)
/// which the host updates between graph replays. The allocation is portable,
/// but its device address is resolved for one concrete CUDA device.
pub struct HostMappedBuffer {
    host_ptr: *mut c_void,
    device_ptr: *mut c_void,
    len: usize,
    device: usize,
}

// SAFETY: ownership can move between threads. The type is deliberately not
// Sync because `write_u32s(&self, ..)` mutates the mapped allocation.
unsafe impl Send for HostMappedBuffer {}

impl HostMappedBuffer {
    pub fn alloc(len: usize, device: usize) -> Result<Self, String> {
        if crate::workspace::is_measurement() {
            return Err("allocation during activation measurement".into());
        }
        if len == 0 {
            return Err("mapped CUDA allocation must be non-empty".into());
        }
        unsafe {
            let mut previous = 0i32;
            ffi::check_cuda(ffi::cudaGetDevice(&mut previous))?;
            let switched = previous != device as i32;
            if switched { ffi::check_cuda(ffi::cudaSetDevice(device as i32))?; }
            let mut host_ptr = std::ptr::null_mut();
            let status = (|| -> Result<Self, String> {
                ffi::check_cuda(ffi::cudaHostAlloc(
                    &mut host_ptr,
                    len,
                    ffi::cudaHostAllocMapped | ffi::cudaHostAllocPortable,
                ))?;
                let mut device_ptr = std::ptr::null_mut();
                if let Err(error) =
                    ffi::check_cuda(ffi::cudaHostGetDevicePointer(&mut device_ptr, host_ptr, 0))
                {
                    let _ = ffi::cudaFreeHost(host_ptr);
                    return Err(error);
                }
                std::ptr::write_bytes(host_ptr, 0, len);
                Ok(Self {
                    host_ptr,
                    device_ptr,
                    len,
                    device,
                })
            })();
            if switched { let _ = ffi::cudaSetDevice(previous); }
            status
        }
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        false
    }

    pub fn address(&self) -> CudaDeviceAddress {
        CudaDeviceAddress {
            ptr: self.device_ptr,
            len: self.len,
            device: self.device,
        }
    }

    pub fn write_u32(&self, value: u32) -> Result<(), String> {
        self.write_u32s(&[value])
    }

    /// Device-side copy of the first mapped `u32` into `dst`, ordered on `stream`.
    pub fn copy_u32_to_device_on(
        &self,
        dst: &CudaBuffer,
        stream: &crate::CudaStream,
    ) -> Result<(), String> {
        if self.len < 4 || dst.len() < 4 {
            return Err("mapped u32 copy needs 4-byte source and destination".into());
        }
        if stream.device() != self.device || dst.device() != self.device {
            return Err("mapped u32 copy device mismatch".into());
        }
        stream.with_current_device(|| unsafe {
            ffi::check_cuda(ffi::cudaMemcpyAsync(
                dst.ptr(),
                self.device_ptr,
                4,
                ffi::cudaMemcpyKind::cudaMemcpyDeviceToDevice,
                stream.handle(),
            ))
        })
    }

    pub fn write_u32s(&self, values: &[u32]) -> Result<(), String> {
        let bytes = values
            .len()
            .checked_mul(std::mem::size_of::<u32>())
            .ok_or_else(|| "mapped u32 write size overflow".to_string())?;
        if bytes > self.len {
            return Err(format!("mapped buffer is {} bytes, need {bytes}", self.len));
        }
        unsafe {
            for (index, value) in values.iter().copied().enumerate() {
                std::ptr::write_volatile((self.host_ptr as *mut u32).add(index), value);
            }
        }
        std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
        Ok(())
    }

    pub fn write_u32s_at(&self, word_offset: usize, values: &[u32]) -> Result<(), String> {
        let offset_bytes = word_offset
            .checked_mul(std::mem::size_of::<u32>())
            .ok_or_else(|| "mapped u32 write offset overflow".to_string())?;
        let bytes = values
            .len()
            .checked_mul(std::mem::size_of::<u32>())
            .ok_or_else(|| "mapped u32 write size overflow".to_string())?;
        let end = offset_bytes
            .checked_add(bytes)
            .ok_or_else(|| "mapped u32 write size overflow".to_string())?;
        if end > self.len {
            return Err(format!("mapped buffer is {} bytes, need {end}", self.len));
        }
        unsafe {
            for (index, value) in values.iter().copied().enumerate() {
                std::ptr::write_volatile((self.host_ptr as *mut u32).add(word_offset + index), value);
            }
        }
        std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
        Ok(())
    }

    pub fn write_f32s_at(&self, word_offset: usize, values: &[f32]) -> Result<(), String> {
        let offset_bytes = word_offset
            .checked_mul(std::mem::size_of::<f32>())
            .ok_or_else(|| "mapped f32 write offset overflow".to_string())?;
        let bytes = values
            .len()
            .checked_mul(std::mem::size_of::<f32>())
            .ok_or_else(|| "mapped f32 write size overflow".to_string())?;
        let end = offset_bytes
            .checked_add(bytes)
            .ok_or_else(|| "mapped f32 write size overflow".to_string())?;
        if end > self.len {
            return Err(format!("mapped buffer is {} bytes, need {end}", self.len));
        }
        unsafe {
            for (index, value) in values.iter().copied().enumerate() {
                std::ptr::write_volatile((self.host_ptr as *mut f32).add(word_offset + index), value);
            }
        }
        std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
        Ok(())
    }

    pub fn read_u32(&self, index: usize) -> Result<u32, String> {
        let end = index
            .checked_add(1)
            .and_then(|value| value.checked_mul(std::mem::size_of::<u32>()))
            .ok_or_else(|| "mapped u32 read overflow".to_string())?;
        if end > self.len {
            return Err(format!("mapped u32 index {index} exceeds {} bytes", self.len));
        }
        std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
        unsafe { Ok(std::ptr::read_volatile((self.host_ptr as *const u32).add(index))) }
    }

    /// Queue a device-to-host copy of `source` into this mapping at `byte_offset`.
    ///
    /// Ordered on `ctx.stream()` so the host may observe the result after the
    /// matching event synchronizes.
    pub fn copy_from_device_async(
        &self,
        ctx: &crate::CudaContext,
        byte_offset: usize,
        source: &Tensor,
    ) -> Result<(), String> {
        let bytes = source
            .shape()
            .dims()
            .iter()
            .try_fold(source.dtype().size_in_bytes(), |count, dim| count.checked_mul(*dim))
            .ok_or_else(|| "mapped copy logical size overflow".to_string())?;
        let source = CudaBuffer::from_tensor(source)?;
        if source.device() != self.device
            || self.device != ctx.device_id()
            || ctx.stream().device() != self.device
        {
            return Err("mapped copy device mismatch".into());
        }
        if source.len() < bytes {
            return Err("mapped copy source storage is smaller than its logical extent".into());
        }
        let end = byte_offset
            .checked_add(bytes)
            .ok_or_else(|| "mapped copy range overflow".to_string())?;
        if end > self.len {
            return Err(format!(
                "mapped copy [{byte_offset}..{end}] exceeds {} bytes",
                self.len
            ));
        }
        ctx.stream().with_current_device(|| unsafe {
            ffi::check_cuda(ffi::cudaMemcpyAsync(
                (self.host_ptr as *mut u8).add(byte_offset).cast(),
                source.ptr(),
                bytes,
                ffi::cudaMemcpyKind::cudaMemcpyDeviceToHost,
                ctx.stream().handle(),
            ))
        })
    }

    pub fn address_at(&self, byte_offset: usize, len: usize) -> Result<CudaDeviceAddress, String> {
        let end = byte_offset
            .checked_add(len)
            .ok_or_else(|| "mapped CUDA address range overflow".to_string())?;
        if end > self.len {
            return Err(format!(
                "mapped CUDA address [{byte_offset}..{end}] exceeds {} bytes",
                self.len
            ));
        }
        Ok(CudaDeviceAddress {
            ptr: unsafe { self.device_ptr.cast::<u8>().add(byte_offset).cast() },
            len,
            device: self.device,
        })
    }
}

impl Drop for HostMappedBuffer {
    fn drop(&mut self) {
        if self.host_ptr.is_null() {
            return;
        }
        unsafe {
            // cudaHostGetDevicePointer was resolved while this device was
            // current. Restore that association before releasing the mapping.
            let _ = ffi::cudaSetDevice(self.device as i32);
            let _ = ffi::cudaFreeHost(self.host_ptr);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stream_ordered_host_copies_observe_prior_work() {
        let _guard = crate::CUDA_TEST_LOCK.lock().unwrap();
        let ctx = crate::CudaContext::new(0).unwrap();
        let buffer = CudaBuffer::alloc(4096, 0).unwrap();
        let input = vec![0x5a; buffer.len()];
        buffer.copy_from_host_on(&input, ctx.stream()).unwrap();
        buffer.zero_async(ctx.stream()).unwrap();
        let mut output = vec![0xff; buffer.len()];
        buffer.copy_to_host_on(&mut output, ctx.stream()).unwrap();
        assert_eq!(output, vec![0; buffer.len()]);
    }

    /// A failed registration is an expected outcome (the driver may refuse, or the device may lack read-only
    /// registration), and callers continue on the pageable path. It must not leave the runtime's pending error behind:
    /// the next native call that checks `cudaGetLastError` would report it as its own failure.
    #[test]
    fn to_owned_tensor_survives_source_overwrite() {
        let _guard = crate::CUDA_TEST_LOCK.lock().unwrap();
        let ctx = crate::CudaContext::new(0).unwrap();
        let source = CudaBuffer::alloc(4, ctx.device_id()).unwrap();
        source.copy_from_host_on(&1i32.to_le_bytes(), ctx.stream()).unwrap();
        let kept = source
            .to_owned_tensor(
                Shape::new(vec![1]),
                DType::I32,
                ctx.stream(),
            )
            .unwrap();
        source.copy_from_host_on(&2i32.to_le_bytes(), ctx.stream()).unwrap();
        let aliased = source
            .as_tensor(Shape::new(vec![1]), DType::I32)
            .unwrap();
        ctx.synchronize().unwrap();
        let mut kept_bytes = [0u8; 4];
        let mut aliased_bytes = [0u8; 4];
        CudaBuffer::from_tensor(&kept)
            .unwrap()
            .copy_to_host(&mut kept_bytes)
            .unwrap();
        CudaBuffer::from_tensor(&aliased)
            .unwrap()
            .copy_to_host(&mut aliased_bytes)
            .unwrap();
        assert_eq!(i32::from_le_bytes(kept_bytes), 1);
        assert_eq!(i32::from_le_bytes(aliased_bytes), 2);
    }

    #[test]
    fn failed_alloc_leaves_no_pending_error() {
        let _guard = crate::CUDA_TEST_LOCK.lock().unwrap();
        let _ = unsafe { ffi::cudaGetLastError() };
        let error = match CudaBuffer::alloc(1usize << 40, 0) {
            Ok(_) => panic!("1TiB cudaMalloc unexpectedly succeeded"),
            Err(error) => error,
        };
        assert!(
            error.contains("CUDA error 2") || error.to_lowercase().contains("memory"),
            "{error}"
        );
        assert_eq!(unsafe { ffi::cudaPeekAtLastError() }, ffi::CUDA_SUCCESS);
        let recovered = CudaBuffer::alloc(4096, 0).expect("allocator usable after OOM");
        assert_eq!(recovered.len(), 4096);
    }

    #[test]
    fn failed_registration_leaves_no_pending_error() {
        let _guard = crate::CUDA_TEST_LOCK.lock().unwrap();
        let _ = unsafe { ffi::cudaGetLastError() };
        let owner: Arc<dyn AsRef<[u8]> + Send + Sync> = Arc::new(vec![0u8; 1 << 20]);
        // Registering the same bytes twice fails the second time on every device; a device without read-only
        // registration already fails the first.
        let first = PinnedRegion::register(Arc::clone(&owner), 0);
        let second = PinnedRegion::register(Arc::clone(&owner), 0);
        assert!(first.is_err() || second.is_err(), "no registration failed");
        assert_eq!(unsafe { ffi::cudaPeekAtLastError() }, ffi::CUDA_SUCCESS);
    }

    #[test]
    fn copy_from_host_on_rejects_oversized_source() {
        let _guard = crate::CUDA_TEST_LOCK.lock().unwrap();
        let ctx = crate::CudaContext::new(0).unwrap();
        let buffer = CudaBuffer::alloc(4, ctx.device_id()).unwrap();
        let oversized = vec![1u8; 8];
        let err = buffer
            .copy_from_host_on(&oversized, ctx.stream())
            .expect_err("oversized host slice must return Err");
        assert!(err.contains("exceeds buffer size"), "{err}");
    }
}
