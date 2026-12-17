//! DCU device context, stream, allocations, and the bridge to `Tensor`.

use std::ffi::c_void;
use std::sync::Arc;

use apxinf_core::storage::GpuStorageHandle;
use apxinf_core::{DType, Device, Error, Result, Shape, Storage, Tensor};

use crate::ffi::{self, check};

/// Device properties the backend acts on, queried once per context.
#[derive(Clone, Debug)]
pub struct DcuDeviceCaps {
    /// Full `gcnArchName`, e.g. `gfx936` or `gfx936:sramecc+:xnack-`.
    pub arch: String,
    pub name: String,
    /// The BW attention kernels require 64 lanes per wave.
    pub warp_size: u32,
    pub compute_units: u32,
    pub total_memory: u64,
    /// Whether `hipMallocAsync` is available; see [`DcuBuffer`].
    pub memory_pools: bool,
}

impl DcuDeviceCaps {
    /// The architecture without feature flags, as `--offload-arch` spells it.
    pub fn base_arch(&self) -> &str {
        self.arch.split(':').next().unwrap_or(&self.arch)
    }
}

/// The one stream every operation is issued on.
///
/// A single in-order stream is what makes the rest of this crate simple: an
/// output is never read before the kernel writing it, and a stream-ordered
/// free cannot overtake work that still uses the memory.
pub(crate) struct DcuStream {
    raw: *mut c_void,
}

// SAFETY: a HIP stream handle is an opaque token usable from any host thread.
// The backend is not designed for concurrent issue from several threads (same
// as apxinf-cuda); this only allows the handle to be owned by values that move
// between threads, such as tensor storage.
unsafe impl Send for DcuStream {}
unsafe impl Sync for DcuStream {}

impl DcuStream {
    pub(crate) fn raw(&self) -> *mut c_void {
        self.raw
    }
}

impl Drop for DcuStream {
    fn drop(&mut self) {
        // Nothing useful can be done with a failure while dropping.
        unsafe { ffi::apxinf_dcu_stream_destroy(self.raw) };
    }
}

struct BlasHandle {
    raw: *mut c_void,
}

// SAFETY: as for `DcuStream`; the handle is only used through the context.
unsafe impl Send for BlasHandle {}
unsafe impl Sync for BlasHandle {}

impl Drop for BlasHandle {
    fn drop(&mut self) {
        unsafe { ffi::apxinf_dcu_blas_destroy(self.raw) };
    }
}

/// The optional second GEMM provider.
///
/// Null when the crate was built against DTK without hipBLASLt, or when the
/// handle could not be created. Both cases are states, not errors:
/// `native::gemm` keeps using hipBLAS, which is the default provider anyway.
///
/// The handle owns the per-shape descriptor and tactic caches on the C++ side,
/// so it must outlive every GEMM issued through it and is dropped last.
struct BlasLtHandle {
    raw: *mut c_void,
}

// SAFETY: as for `BlasHandle`.
unsafe impl Send for BlasLtHandle {}
unsafe impl Sync for BlasLtHandle {}

impl Drop for BlasLtHandle {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            unsafe { ffi::apxinf_dcu_blaslt_destroy(self.raw) };
        }
    }
}

/// A device allocation, owned by the tensor storage that refers to it.
///
/// Holding an `Arc` to the stream keeps the stream alive as long as any tensor
/// allocated on it, so a tensor that outlives its backend still frees safely.
/// With memory pools the free is stream-ordered; otherwise `hipFree`
/// synchronizes the device first. Either way a pending kernel never loses the
/// memory it is reading.
pub(crate) struct DcuBuffer {
    ptr: *mut c_void,
    bytes: usize,
    stream: Arc<DcuStream>,
    stream_ordered: bool,
}

// SAFETY: the pointer is a device address, not host memory; it is freed exactly
// once, in `Drop`, on the stream that owns it.
unsafe impl Send for DcuBuffer {}
unsafe impl Sync for DcuBuffer {}

impl Drop for DcuBuffer {
    fn drop(&mut self) {
        unsafe { ffi::apxinf_dcu_free(self.ptr, self.stream_ordered as i32, self.stream.raw()) };
    }
}

impl DcuBuffer {
    pub(crate) fn ptr(&self) -> *mut c_void {
        self.ptr
    }
}

/// Everything one DCU device needs: its stream, BLAS handles and properties.
pub struct DcuContext {
    device_id: usize,
    stream: Arc<DcuStream>,
    blas: BlasHandle,
    blaslt: BlasLtHandle,
    caps: DcuDeviceCaps,
}

impl DcuContext {
    pub fn new(device_id: usize) -> Result<Self> {
        let device = i32::try_from(device_id).map_err(|_| {
            Error::Other(format!("apxinf-dcu: device index {device_id} is too large"))
        })?;

        let mut count = 0i32;
        let status = unsafe { ffi::apxinf_dcu_device_count(&mut count) };
        if status == ffi::NOT_COMPILED {
            return Err(Error::Other(
                "apxinf-dcu was built without DTK (no Hygon SDK found at build time); \
                 set DTK_PATH and rebuild to use a DCU"
                    .into(),
            ));
        }
        check("hipGetDeviceCount", status)?;
        if device >= count {
            return Err(Error::Other(format!(
                "apxinf-dcu: device dcu:{device_id} requested, {count} DCU device(s) visible"
            )));
        }
        check("hipSetDevice", unsafe {
            ffi::apxinf_dcu_set_device(device)
        })?;

        let caps = query_caps(device)?;
        let compiled = env!("APXINF_DCU_ARCH");
        if caps.base_arch() != compiled || caps.warp_size != 64 {
            return Err(Error::Other(format!(
                "apxinf-dcu: expected {compiled} wave64, got {} wave{} on dcu:{device_id} ({})",
                caps.base_arch(),
                caps.warp_size,
                caps.name
            )));
        }

        let mut raw_stream = std::ptr::null_mut();
        check("hipStreamCreate", unsafe {
            ffi::apxinf_dcu_stream_create(&mut raw_stream)
        })?;
        let stream = Arc::new(DcuStream { raw: raw_stream });

        // hipBLAS and hipBLASLt run initialization kernels on the legacy
        // default stream. Serialize handle creation against graph capture
        // to avoid issuing legacy-stream work during capture.
        let _library_init = crate::graph::allocation_exclusive()?;
        let mut raw_blas = std::ptr::null_mut();
        let status = unsafe { ffi::apxinf_dcu_blas_create(&mut raw_blas, stream.raw()) };
        // Wrap before checking so a handle created before `hipblasSetStream`
        // failed is still destroyed.
        let blas = BlasHandle { raw: raw_blas };
        check("hipblasCreate", status)?;

        // Not checked: DTK without hipBLASLt, or a handle that will not
        // create, leaves the provider unavailable rather than failing the
        // context. hipBLAS alone is a complete backend.
        let mut raw_blaslt = std::ptr::null_mut();
        let _ = unsafe { ffi::apxinf_dcu_blaslt_create(&mut raw_blaslt, stream.raw()) };
        let blaslt = BlasLtHandle { raw: raw_blaslt };
        drop(_library_init);

        Ok(Self {
            device_id,
            stream,
            blas,
            blaslt,
            caps,
        })
    }

    pub fn device_id(&self) -> usize {
        self.device_id
    }

    pub fn device(&self) -> Device {
        Device::Dcu(self.device_id)
    }

    pub fn caps(&self) -> &DcuDeviceCaps {
        &self.caps
    }

    pub(crate) fn stream(&self) -> *mut c_void {
        self.stream.raw()
    }

    pub(crate) fn blas(&self) -> *mut c_void {
        self.blas.raw
    }

    /// The hipBLASLt handle, or null when the provider is unavailable.
    pub(crate) fn blaslt(&self) -> *mut c_void {
        self.blaslt.raw
    }

    /// Make this device current on the calling thread. HIP's current device is
    /// per thread, so every entry point binds before issuing work.
    pub(crate) fn bind(&self) -> Result<()> {
        check("hipSetDevice", unsafe {
            ffi::apxinf_dcu_set_device(self.device_id as i32)
        })
    }

    pub fn synchronize(&self) -> Result<()> {
        self.bind()?;
        check("hipStreamSynchronize", unsafe {
            ffi::apxinf_dcu_stream_synchronize(self.stream())
        })
    }

    /// Probe the stream without disturbing it: `Ok(())` when it is idle and
    /// healthy, `Err` naming either pending work (`hipErrorNotReady`) or the
    /// first error latched on it. Unlike a real call, `hipStreamQuery` does
    /// not clear a latched error, so this is how a caller decides whether a
    /// failed capture left the stream usable for eager execution.
    pub fn stream_status(&self) -> Result<()> {
        self.bind()?;
        check("hipStreamQuery", unsafe {
            ffi::apxinf_dcu_stream_query(self.stream())
        })
    }

    pub(crate) fn alloc(&self, bytes: usize) -> Result<DcuBuffer> {
        // `hipMalloc` fails device-wide while a capture is open anywhere in
        // the process. When another thread is capturing, wait for it to close
        // and retry-fail loudly only if the wait itself was mistimed; when
        // this thread is capturing, the allocation is the contract violation
        // `DcuGraph::capture` documents and stays an error. See
        // `graph::allocation_exclusive`.
        let _exclusive = crate::graph::allocation_exclusive()?;
        let mut ptr = std::ptr::null_mut();
        check("hipMalloc", unsafe {
            ffi::apxinf_dcu_malloc(
                &mut ptr,
                bytes as u64,
                self.caps.memory_pools as i32,
                self.stream(),
            )
        })?;
        Ok(DcuBuffer {
            ptr,
            bytes,
            stream: Arc::clone(&self.stream),
            stream_ordered: self.caps.memory_pools,
        })
    }

    /// Allocate an uninitialized device tensor and return it with its address.
    pub(crate) fn empty(&self, dims: Vec<usize>, dtype: DType) -> Result<(Tensor, *mut c_void)> {
        let shape = Shape::new(dims);
        let bytes = shape
            .numel()
            .checked_mul(dtype.size_in_bytes())
            .ok_or_else(|| Error::Other("apxinf-dcu: tensor byte size overflows".into()))?;
        let buffer = self.alloc(bytes)?;
        let ptr = buffer.ptr();
        Ok((self.wrap(buffer, shape, dtype), ptr))
    }

    /// Hand an allocation to tensor storage, which owns it from here on.
    pub(crate) fn wrap(&self, buffer: DcuBuffer, shape: Shape, dtype: DType) -> Tensor {
        let (ptr, bytes) = (buffer.ptr() as usize, buffer.bytes);
        // SAFETY: `ptr..ptr+bytes` is a live device allocation on this device,
        // and the owner frees it only after the last handle drops.
        let handle =
            unsafe { GpuStorageHandle::from_raw_parts(ptr, bytes, Some(Arc::new(buffer))) };
        let storage = Storage::Gpu {
            device: self.device(),
            handle,
        };
        // SAFETY: the allocation holds exactly `numel * size_of(dtype)` bytes.
        unsafe { Tensor::from_raw_parts_unchecked(shape, dtype, self.device(), storage) }
    }

    /// Device address of a tensor that lives on this device.
    ///
    /// Rejects host tensors, tensors on another device (including CUDA ones),
    /// and storage too short for the declared shape — the checks that turn a
    /// misrouted tensor into an error instead of an illegal memory access.
    pub(crate) fn ptr(&self, tensor: &Tensor) -> Result<*mut c_void> {
        if tensor.device() != self.device() {
            return Err(Error::DeviceMismatch {
                expected: self.device(),
                got: tensor.device(),
            });
        }
        let handle = tensor.storage().as_gpu().ok_or(Error::DeviceMismatch {
            expected: self.device(),
            got: Device::Cpu,
        })?;
        if handle.len() < tensor.size_in_bytes() {
            return Err(Error::DataLengthMismatch {
                expected: tensor.size_in_bytes(),
                got: handle.len(),
            });
        }
        Ok(handle.ptr() as *mut c_void)
    }

    /// Copy host bytes into device memory and wait for the copy to finish.
    pub(crate) fn upload(&self, dst: *mut c_void, src: &[u8]) -> Result<()> {
        check("hipMemcpy H2D", unsafe {
            ffi::apxinf_dcu_memcpy_htod(dst, src.as_ptr().cast(), src.len() as u64, self.stream())
        })
    }

    /// Copy device memory to the host after all queued work has completed.
    pub(crate) fn download(&self, dst: &mut [u8], src: *const c_void) -> Result<()> {
        check("hipMemcpy D2H", unsafe {
            ffi::apxinf_dcu_memcpy_dtoh(
                dst.as_mut_ptr().cast(),
                src,
                dst.len() as u64,
                self.stream(),
            )
        })
    }

    pub(crate) fn copy_on_device(
        &self,
        dst: *mut c_void,
        src: *const c_void,
        bytes: usize,
    ) -> Result<()> {
        check("hipMemcpy D2D", unsafe {
            ffi::apxinf_dcu_memcpy_dtod(dst, src, bytes as u64, self.stream())
        })
    }

    /// Upload a host tensor, or return a tensor already on this device as is.
    pub fn to_device(&self, tensor: &Tensor) -> Result<Tensor> {
        if tensor.device() == self.device() {
            return Ok(tensor.clone());
        }
        let bytes = tensor
            .storage()
            .as_cpu()
            .ok_or(Error::UnsupportedDevice(tensor.device()))?;
        let len = tensor.size_in_bytes();
        if bytes.len() < len {
            return Err(Error::DataLengthMismatch {
                expected: len,
                got: bytes.len(),
            });
        }
        self.bind()?;
        let (out, ptr) = self.empty(tensor.shape().dims().to_vec(), tensor.dtype())?;
        self.upload(ptr, &bytes[..len])?;
        Ok(out)
    }

    /// Download a tensor on this device, or return a host tensor as is.
    pub fn to_cpu(&self, tensor: &Tensor) -> Result<Tensor> {
        if tensor.device() == Device::Cpu {
            return Ok(tensor.clone());
        }
        let src = self.ptr(tensor)?;
        self.bind()?;
        let mut bytes = vec![0u8; tensor.size_in_bytes()];
        self.download(&mut bytes, src)?;
        Tensor::from_raw(tensor.shape().clone(), tensor.dtype(), Device::Cpu, bytes)
    }
}

fn query_caps(device: i32) -> Result<DcuDeviceCaps> {
    let mut arch = [0u8; 256];
    let mut name = [0u8; 256];
    let (mut warp, mut cus, mut memory, mut pools) = (0i32, 0i32, 0u64, 0i32);
    check("hipGetDeviceProperties", unsafe {
        ffi::apxinf_dcu_device_info(
            device,
            arch.as_mut_ptr(),
            arch.len() as i32,
            name.as_mut_ptr(),
            name.len() as i32,
            &mut warp,
            &mut cus,
            &mut memory,
            &mut pools,
        )
    })?;
    Ok(DcuDeviceCaps {
        arch: c_string(&arch),
        name: c_string(&name),
        warp_size: warp as u32,
        compute_units: cus as u32,
        total_memory: memory,
        memory_pools: pools != 0,
    })
}

fn c_string(buf: &[u8]) -> String {
    let end = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
    String::from_utf8_lossy(&buf[..end]).into_owned()
}
