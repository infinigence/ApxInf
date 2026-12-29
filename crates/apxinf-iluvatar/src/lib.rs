//! Single-stream Iluvatar CoreX runtime for native BF16 PI0.5 inference.

mod ffi;
pub mod graph;
pub mod native;

use std::ffi::c_void;
use std::ptr::null_mut;
use std::sync::{Arc, Mutex, MutexGuard};

use apxinf_core::storage::GpuStorageHandle;
use apxinf_core::{DType, Device, Error, Result, Shape, Storage, Tensor};
use ffi::check;

struct Stream {
    device: i32,
    raw: *mut c_void,
    // Some while recording. A drop inside the capture closure cannot wait
    // for capture to end, so defer those frees until the stream is idle.
    capture: Mutex<Option<Vec<*mut c_void>>>,
}

// SAFETY: retained tensor storage can move between threads. Each use binds the
// owning device, and the last reference destroys the opaque stream handle.
unsafe impl Send for Stream {}
unsafe impl Sync for Stream {}

impl Stream {
    fn capture_state(&self) -> MutexGuard<'_, Option<Vec<*mut c_void>>> {
        self.capture.lock().unwrap_or_else(|e| e.into_inner())
    }

    // Hold the guard until a borrowed host pointer is no longer in flight.
    // A different thread can own a Tensor even though IluvatarContext is local.
    fn host_access(&self) -> Result<MutexGuard<'_, Option<Vec<*mut c_void>>>> {
        graph::ensure_eager()?;
        let state = self.capture_state();
        if state.is_some() {
            return Err(Error::Contract(
                "apxinf-iluvatar: stream is being captured",
            ));
        }
        Ok(state)
    }

    fn bind(&self) -> Result<*mut c_void> {
        check("cudaSetDevice", unsafe {
            ffi::apxinf_iluvatar_set_device(self.device)
        })?;
        Ok(self.raw)
    }

    fn upload(&self, dst: *mut c_void, src: &[u8]) -> Result<()> {
        let _guard = self.host_access()?;
        // The shim waits for the copy before the host slice goes out of scope.
        check("cudaMemcpy H2D", unsafe {
            ffi::apxinf_iluvatar_memcpy_htod(
                dst,
                src.as_ptr().cast(),
                src.len() as u64,
                self.bind()?,
            )
        })
    }
}

impl Drop for Stream {
    fn drop(&mut self) {
        if let Ok(stream) = self.bind() {
            unsafe { ffi::apxinf_iluvatar_stream_destroy(stream) };
        }
    }
}

/// A context owns its cuBLAS and optional cuinfer handles. Tensor storage
/// retains the stream separately so that actions can still be read back after
/// the model drops.
pub struct IluvatarContext {
    stream: Arc<Stream>,
    blas: *mut c_void,
    infer: *mut c_void,
    // All attention launches on this context share one ordered stream.
    attention_lse: Option<Arc<Buffer>>,
}

impl Drop for IluvatarContext {
    fn drop(&mut self) {
        if let Ok(stream) = self.stream.bind() {
            if self.stream.capture_state().is_none() {
                unsafe { ffi::apxinf_iluvatar_stream_synchronize(stream) };
            }
            if !self.infer.is_null() {
                unsafe { ffi::apxinf_iluvatar_infer_destroy(self.infer) };
            }
            if !self.blas.is_null() {
                unsafe { ffi::apxinf_iluvatar_blas_destroy(self.blas) };
            }
        }
    }
}

impl IluvatarContext {
    pub fn new(device_id: usize) -> Result<Self> {
        graph::ensure_eager()?;
        let device = i32::try_from(device_id)
            .map_err(|_| Error::Contract("apxinf-iluvatar: device index exceeds i32"))?;
        let mut count = 0;
        check("cudaGetDeviceCount", unsafe {
            ffi::apxinf_iluvatar_device_count(&mut count)
        })?;
        if device >= count {
            return Err(Error::Other(format!(
                "apxinf-iluvatar: requested iluvatar:{device}, {count} device(s) visible"
            )));
        }
        check("cudaSetDevice", unsafe {
            ffi::apxinf_iluvatar_set_device(device)
        })?;
        let mut raw = null_mut();
        check("cudaStreamCreate", unsafe {
            ffi::apxinf_iluvatar_stream_create(&mut raw)
        })?;
        let mut ctx = Self {
            stream: Arc::new(Stream {
                device,
                raw,
                capture: Mutex::new(None),
            }),
            blas: null_mut(),
            infer: null_mut(),
            attention_lse: None,
        };
        check("cublasCreate", unsafe {
            ffi::apxinf_iluvatar_blas_create(&mut ctx.blas, raw)
        })?;
        check("cuinferCreate", unsafe {
            ffi::apxinf_iluvatar_infer_create(&mut ctx.infer, raw)
        })?;
        // 16K FP32 log-sum-exp entries cover three 256-token, 16-head views.
        ctx.attention_lse = Some(ctx.alloc(16384 * size_of::<f32>())?);
        Ok(ctx)
    }

    pub fn device(&self) -> Device {
        Device::Iluvatar(self.stream.device as usize)
    }

    fn stream(&self) -> Result<*mut c_void> {
        self.stream.bind()
    }

    pub fn synchronize(&self) -> Result<()> {
        graph::ensure_eager()?;
        check("cudaStreamSynchronize", unsafe {
            ffi::apxinf_iluvatar_stream_synchronize(self.stream()?)
        })
    }

    fn alloc(&self, bytes: usize) -> Result<Arc<Buffer>> {
        graph::ensure_eager()?;
        let mut ptr = null_mut();
        check("cudaMalloc", unsafe {
            ffi::apxinf_iluvatar_malloc(&mut ptr, bytes.max(1) as u64, 0, self.stream()?)
        })?;
        Ok(Arc::new(Buffer {
            ptr,
            bytes,
            stream: Arc::clone(&self.stream),
        }))
    }

    fn ptr(&self, tensor: &Tensor) -> Result<*mut c_void> {
        let (owner, ptr) = allocation(tensor)?;
        owner.check_context(self)?;
        Ok(ptr)
    }

    pub fn to_device(&self, tensor: &Tensor) -> Result<Tensor> {
        if tensor.device() == self.device() {
            self.ptr(tensor)?;
            return Ok(tensor.clone());
        }
        let bytes = host_bytes(tensor)?;
        let buffer = self.alloc(bytes.len())?;
        self.stream.upload(buffer.ptr, bytes)?;
        buffer.tensor(0, tensor.shape().clone(), tensor.dtype())
    }

    pub fn to_cpu(&self, tensor: &Tensor) -> Result<Tensor> {
        if !matches!(tensor.device(), Device::Cpu) && tensor.device() != self.device() {
            return Err(Error::DeviceMismatch {
                expected: self.device(),
                got: tensor.device(),
            });
        }
        to_cpu(tensor)
    }
}

struct Buffer {
    ptr: *mut c_void,
    bytes: usize,
    stream: Arc<Stream>,
}

// SAFETY: the device address is never dereferenced on the host. All kernels
// use the owning stream and the synchronous free follows their queued work.
unsafe impl Send for Buffer {}
unsafe impl Sync for Buffer {}

impl Drop for Buffer {
    fn drop(&mut self) {
        let mut state = self.stream.capture_state();
        if let Some(pending) = state.as_mut() {
            pending.push(self.ptr);
        } else if let Ok(stream) = self.stream.bind() {
            unsafe { ffi::apxinf_iluvatar_free(self.ptr, 0, stream) };
        }
    }
}

impl Buffer {
    fn check_context(&self, ctx: &IluvatarContext) -> Result<()> {
        if !Arc::ptr_eq(&self.stream, &ctx.stream) {
            return Err(Error::Contract(
                "apxinf-iluvatar: buffer belongs to a different stream",
            ));
        }
        Ok(())
    }

    fn tensor(self: &Arc<Self>, offset: usize, shape: Shape, dtype: DType) -> Result<Tensor> {
        let bytes = byte_len(&shape, dtype)?;
        if offset > self.bytes || bytes > self.bytes - offset {
            return Err(Error::Other(format!(
                "apxinf-iluvatar: {bytes} bytes at offset {offset} exceed {} byte allocation",
                self.bytes
            )));
        }
        let device = Device::Iluvatar(self.stream.device as usize);
        let ptr = self.ptr as usize + offset;
        // SAFETY: the view's full byte range is in this allocation and the
        // storage handle keeps it alive until the last tensor drops.
        unsafe {
            let handle = GpuStorageHandle::from_raw_parts(ptr, bytes, Some(self.clone()));
            Ok(Tensor::from_raw_parts_unchecked(
                shape,
                dtype,
                device,
                Storage::Gpu { device, handle },
            ))
        }
    }
}

fn byte_len(shape: &Shape, dtype: DType) -> Result<usize> {
    shape
        .dims()
        .iter()
        .try_fold(dtype.size_in_bytes(), |bytes, &dim| {
            bytes
                .checked_mul(dim)
                .filter(|&n| n > 0)
                .ok_or(Error::Contract(
                    "apxinf-iluvatar: empty or overflowing tensor",
                ))
        })
}

fn host_bytes(tensor: &Tensor) -> Result<&[u8]> {
    if tensor.device() != Device::Cpu {
        return Err(Error::UnsupportedDevice(tensor.device()));
    }
    let bytes = tensor
        .storage()
        .as_cpu()
        .ok_or(Error::Contract("expected CPU storage"))?;
    let expected = byte_len(tensor.shape(), tensor.dtype())?;
    bytes.get(..expected).ok_or(Error::DataLengthMismatch {
        expected,
        got: bytes.len(),
    })
}

/// Validate the real allocation and byte interval before accepting a pointer.
fn allocation(tensor: &Tensor) -> Result<(&Buffer, *mut c_void)> {
    let Storage::Gpu { device, handle } = tensor.storage() else {
        return Err(Error::Contract("apxinf-iluvatar: expected GPU storage"));
    };
    let buffer = handle
        .owner()
        .and_then(|o| o.downcast_ref::<Buffer>())
        .ok_or(Error::Contract("apxinf-iluvatar: expected Iluvatar storage"))?;
    let bytes = byte_len(tensor.shape(), tensor.dtype())?;
    let offset = handle.ptr().wrapping_sub(buffer.ptr as usize);
    if tensor.device() != *device
        || *device != Device::Iluvatar(buffer.stream.device as usize)
        || offset > buffer.bytes
        || bytes > buffer.bytes - offset
        || bytes > handle.len()
        || offset % tensor.dtype().size_in_bytes() != 0
    {
        return Err(Error::Contract(
            "apxinf-iluvatar: invalid device tensor view",
        ));
    }
    Ok((buffer, handle.ptr() as *mut c_void))
}

/// Read a prepared model's action on the same stream that produced it.
pub fn to_cpu(tensor: &Tensor) -> Result<Tensor> {
    if tensor.device() == Device::Cpu {
        host_bytes(tensor)?;
        return Ok(tensor.clone());
    }
    let (buffer, ptr) = allocation(tensor)?;
    let _guard = buffer.stream.host_access()?;
    let mut bytes = vec![0u8; tensor.size_in_bytes()];
    check("cudaMemcpy D2H", unsafe {
        ffi::apxinf_iluvatar_memcpy_dtoh(
            bytes.as_mut_ptr().cast(),
            ptr,
            bytes.len() as u64,
            buffer.stream.bind()?,
        )
    })?;
    Tensor::from_raw(tensor.shape().clone(), tensor.dtype(), Device::Cpu, bytes)
}

#[cfg(all(test, not(apxinf_iluvatar_runtime)))]
#[test]
fn sdk_free_build_rejects_device_creation() {
    assert!(IluvatarContext::new(0).is_err_and(|e| e.to_string().contains("without CoreX")));
}

#[cfg(all(test, apxinf_iluvatar_runtime))]
#[test]
fn bf16_gemm_and_shared_kv_on_device() -> Result<()> {
    use native::{attention, embedding, gemm, AttentionGeometry, EmbeddingScale, IluvatarArena};

    let ctx = IluvatarContext::new(0)?;
    let arena = IluvatarArena::new(&ctx, 16 << 10)?;
    let upload = |shape: Shape, values: &[f32]| {
        let bytes = values
            .iter()
            .flat_map(|v| ((v.to_bits() >> 16) as u16).to_ne_bytes())
            .collect();
        ctx.to_device(&Tensor::from_raw(shape, DType::BF16, Device::Cpu, bytes)?)
    };
    let a = upload((2, 3).into(), &[1., 2., 3., 4., 5., 6.])?;
    let b = upload((3, 2).into(), &[1., 2., 3., 4., 5., 6.])?;
    let product = arena.tensor([2, 2], DType::BF16)?;
    gemm(&ctx, &a, &b, &product)?;
    assert_eq!(to_cpu(&product)?.to_f32_vec()?, [22., 28., 49., 64.]);
    assert!(gemm(&ctx, &product, &product, &product).is_err());
    let ids = native::IluvatarDeviceBytes::new(&ctx, 8)?;
    ids.upload_u32(&[1, 0])?;
    assert!(embedding(&ctx, &a, &ids, EmbeddingScale::None, &a).is_err());
    let rows = arena.tensor([2, 3], DType::BF16)?;
    embedding(&ctx, &a, &ids, EmbeddingScale::None, &rows)?;
    assert_eq!(to_cpu(&rows)?.to_f32_vec()?, [4., 5., 6., 1., 2., 3.]);
    let column = arena.tensor([2, 1], DType::BF16)?;
    assert!(native::split_qkv_bias(&ctx, &a, None, &column, &column, &column).is_err());

    let unused = ctx.alloc(8)?;
    // SAFETY: all GEMM operands and the context live through synchronization.
    let (graph, ()) = unsafe {
        graph::IluvatarGraph::capture(&ctx, || {
            std::thread::scope(|scope| {
                scope.spawn(|| assert!(matches!(to_cpu(&a), Err(Error::Contract(_)))));
            });
            drop(unused);
            gemm(&ctx, &a, &b, &product)
        })?
    };
    graph.launch(&ctx)?;
    ctx.synchronize()?;
    drop(graph);

    let packed = upload((1, 8192).into(), &[[1.; 4096], [2.; 4096]].concat())?;
    let activated = upload((1, 4096).into(), &[0.; 4096])?;
    native::geglu(&ctx, &packed, &activated)?;
    assert!(to_cpu(&activated)?
        .to_f32_vec()?
        .iter()
        .all(|&x| (x - 1.6824).abs() < 0.01));
    let short = upload(
        (10, 8192).into(),
        &[[1.; 4096], [2.; 4096]].concat().repeat(10),
    )?;
    let actions = upload((10, 4096).into(), &vec![0.; 40960])?;
    native::geglu(&ctx, &short, &actions)?;
    assert_eq!(
        to_cpu(&actions)?.to_f32_vec()?,
        to_cpu(&activated)?.to_f32_vec()?.repeat(10)
    );
    let weight = upload((1, 4096).into(), &[0.5; 4096])?;
    let normalized = upload((1, 4096).into(), &[0.; 4096])?;
    native::rms_norm(&ctx, &activated, &weight, 1e-6, &normalized)?;
    assert!(to_cpu(&normalized)?
        .to_f32_vec()?
        .iter()
        .all(|&x| x == 0.5));
    assert!(native::rms_norm(&ctx, &activated, &weight, 1e-6, &activated).is_err());

    // Zero scores give equal attention to both visible rows. The third row
    // models reserved action slots and must have no influence on the result.
    let q = upload((2, 8, 256).into(), &[0.; 4096])?;
    let k = upload((3, 1, 256).into(), &[0.; 768])?;
    let v = upload(
        (3, 1, 256).into(),
        &[[1.; 256], [3.; 256], [99.; 256]].concat(),
    )?;
    let out = arena.tensor([2, 8, 256], DType::BF16)?;
    let mut geometry = AttentionGeometry {
        batch: 1,
        q_tokens: 2,
        q_heads: 8,
        kv_heads: 1,
        head_dim: 256,
        kv_tokens: 2,
        causal_query_start: None,
    };
    attention(&ctx, &q, &k, &v, &geometry, &out)?;
    assert!(attention(&ctx, &q, &k, &v, &geometry, &q).is_err());
    geometry.kv_tokens = 4;
    assert!(attention(&ctx, &q, &k, &v, &geometry, &out).is_err());
    drop(arena);
    drop(ctx);
    assert!(to_cpu(&out)?.to_f32_vec()?.iter().all(|&v| v == 2.0));
    Ok(())
}
