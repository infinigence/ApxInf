//! CUDA device and stream context.

use std::ffi::CString;
use std::path::Path;
use std::sync::Arc;

use apxinf_core::{DType, Error, Result as CoreResult, Shape, Tensor};

use crate::ffi;
use crate::stream::CudaStream;
use crate::CudaDeviceCaps;

/// Owns the stream and opaque native runtime used by GEMM executions.
/// CUDA runtime and cuBLAS library versions, as the legacy context exposed
/// them. Used by gr00t's fixed-shape M41 FP8 gate.
#[derive(Clone, Debug)]
pub struct CudaLibraryVersions {
    pub cuda: String,
    pub cublas: String,
}

impl CudaLibraryVersions {
    fn query(cublas: &crate::cublas::CublasHandle) -> Result<Self, String> {
        let mut cuda = 0;
        unsafe {
            crate::ffi::raw::cuda_runtime::check_cuda(
                crate::ffi::raw::cuda_runtime::cudaRuntimeGetVersion(&mut cuda),
            )?;
        }
        Ok(Self {
            cuda: format_cuda_runtime_version(cuda)?,
            cublas: format_cublas_version(cublas.version()?)?,
        })
    }
}

fn format_version(major: i32, minor: i32, patch: i32) -> String {
    if patch == 0 {
        format!("{major}.{minor}")
    } else {
        format!("{major}.{minor}.{patch}")
    }
}

fn format_cuda_runtime_version(version: i32) -> Result<String, String> {
    if version <= 0 {
        return Err(format!("CUDA runtime returned invalid version {version}"));
    }
    Ok(format_version(
        version / 1000,
        (version % 1000) / 10,
        version % 10,
    ))
}

fn format_cublas_version(version: i32) -> Result<String, String> {
    if version <= 0 {
        return Err(format!("cuBLAS returned invalid version {version}"));
    }
    let (major, minor, patch) = if version >= 10_000 {
        (version / 10_000, (version % 10_000) / 100, version % 100)
    } else {
        (version / 1000, (version % 1000) / 100, version % 100)
    };
    Ok(format_version(major, minor, patch))
}

/// Side stream for L2 warming, forked from and joined back to the compute
/// stream with events (see `ops::l2_warm`).
pub(crate) struct WarmStream {
    pub(crate) stream: CudaStream,
    pub(crate) fork: ffi::cudaEvent_t,
    pub(crate) join: ffi::cudaEvent_t,
    pub(crate) sink: crate::CudaBuffer,
    pub(crate) pending: std::sync::atomic::AtomicBool,
}

unsafe impl Send for WarmStream {}
unsafe impl Sync for WarmStream {}

impl Drop for WarmStream {
    fn drop(&mut self) {
        unsafe {
            let _ = ffi::cudaEventDestroy(self.fork);
            let _ = ffi::cudaEventDestroy(self.join);
        }
    }
}

pub struct CudaContext {
    device_id: usize,
    stream: Arc<CudaStream>,
    warm: std::sync::OnceLock<WarmStream>,
    runtime: crate::ffi::abi::types::Runtime,
    caps: CudaDeviceCaps,
    cublas: crate::cublas::CublasHandle,
    library_versions: CudaLibraryVersions,
    recipe_cache_dir: Option<String>,
}

impl CudaContext {
    /// Create a context for the specified CUDA device.
    pub fn new(device_id: usize) -> Result<Self, String> {
        Self::new_with_autotune(device_id, true)
    }

    /// Create a context with an immutable permission for online tuning.
    ///
    /// Tuning requires both this permission and the operator policy's
    /// `online_tune`. Disabling it still permits reuse of persisted recipes.
    pub fn new_with_autotune(device_id: usize, allow_online_tune: bool) -> Result<Self, String> {
        Self::new_with_recipe_options(device_id, allow_online_tune, None)
    }

    /// Create a context with an explicit persistent recipe directory.
    pub fn new_with_options(device_id: usize, allow_online_tune: bool, cache_dir: Option<&Path>) -> Result<Self, String> {
        let cache_dir = cache_dir.map(|path| path.to_str().map(str::to_owned).ok_or_else(|| "CUDA tuning directory is not valid UTF-8".to_owned())).transpose()?;
        Self::new_with_recipe_options(device_id, allow_online_tune, cache_dir)
    }

    /// Create a context with model-load recipe policy.
    ///
    /// An explicit directory becomes the default for GEMM and Attention when
    /// an individual operation does not provide a narrower override.
    pub fn new_with_recipe_options(
        device_id: usize,
        allow_online_tune: bool,
        recipe_cache_dir: Option<String>,
    ) -> Result<Self, String> {
        let cache_dir = recipe_cache_dir.as_deref().map(CString::new).transpose()
            .map_err(|_| "CUDA tuning directory contains a NUL byte".to_owned())?;
        let device = i32::try_from(device_id)
            .map_err(|_| format!("CUDA device id {device_id} does not fit in i32"))?;
        unsafe {
            ffi::check_cuda(ffi::cudaSetDevice(device))?;
        }

        let stream = Arc::new(CudaStream::new_on(device_id)?);
        let mut runtime = std::ptr::null_mut();
        unsafe {
            crate::ffi::abi::status::check(
                crate::ffi::abi::runtime::apxinf_runtime_create_with_autotune(
                    device,
                    u32::from(allow_online_tune),
                    &mut runtime,
                ),
            )
            .map_err(|error| error.to_string())?;
        }
        if let Some(cache_dir) = cache_dir {
            let status = unsafe {
                crate::ffi::abi::runtime::apxinf_runtime_set_default_cache_dir(
                    runtime,
                    cache_dir.as_ptr(),
                )
            };
            if let Err(error) = crate::ffi::abi::status::check(status) {
                unsafe { crate::ffi::abi::runtime::apxinf_runtime_destroy(runtime) };
                return Err(error.to_string());
            }
        }
        let initialized = (|| {
            let caps = CudaDeviceCaps::query(runtime)?;
            let cublas = crate::cublas::CublasHandle::new()?;
            cublas.set_stream(&stream)?;
            let library_versions = CudaLibraryVersions::query(&cublas)?;
            Ok::<_, String>((caps, cublas, library_versions))
        })();
        let (caps, cublas, library_versions) = match initialized {
            Ok(initialized) => initialized,
            Err(error) => {
                unsafe { crate::ffi::abi::runtime::apxinf_runtime_destroy(runtime) };
                return Err(error);
            }
        };

        Ok(Self {
            device_id,
            stream,
            warm: std::sync::OnceLock::new(),
            runtime,
            caps,
            library_versions,
            cublas,
            recipe_cache_dir,
        })
    }

    pub fn device_id(&self) -> usize {
        self.device_id
    }
    /// Default recipe directory. Without an explicit runtime override this is
    /// relative to the process working directory; operator policy may override it.
    pub fn default_cache_dir(&self) -> &str {
        if let Some(directory) = self.recipe_cache_dir.as_deref() {
            return directory;
        }
        unsafe {
            std::ffi::CStr::from_ptr(crate::ffi::abi::runtime::apxinf_runtime_default_cache_dir(
                self.runtime,
            ))
        }
        .to_str()
        .expect("native default cache directory is ASCII")
    }
    pub(crate) fn recipe_cache_dir(&self) -> Option<&str> {
        self.recipe_cache_dir.as_deref()
    }
    pub fn stream(&self) -> &CudaStream {
        &self.stream
    }
    /// Raw cuBLAS handle bound to the context stream, for the direct-launch
    /// GEMM helpers that predate the tuned GEMM operator.
    pub fn cublas(&self) -> &crate::cublas::CublasHandle {
        &self.cublas
    }
    /// CUDA runtime and cuBLAS library versions.
    pub fn library_versions(&self) -> &CudaLibraryVersions {
        &self.library_versions
    }
    pub fn caps(&self) -> &CudaDeviceCaps {
        &self.caps
    }
    /// The L2-warming side stream if it has already been created.
    /// Non-creating: safe to call inside CUDA graph capture.
    pub(crate) fn warm_stream_ready(&self) -> Option<&WarmStream> {
        self.warm.get()
    }
    /// The L2-warming side stream, created on first use. Creation is only
    /// allowed outside CUDA graph capture; inside capture callers must reuse
    /// an initialized stream (see `warm_stream_ready`) or skip the hint.
    pub(crate) fn warm_stream(&self) -> Result<&WarmStream, String> {
        if let Some(warm) = self.warm.get() {
            return Ok(warm);
        }
        if crate::workspace::is_capturing() {
            return Err("L2 warm stream must be created before CUDA graph capture".into());
        }
        let stream = CudaStream::new_on(self.device_id)?;
        let mut fork = std::ptr::null_mut();
        let mut join = std::ptr::null_mut();
        unsafe {
            ffi::check_cuda(ffi::cudaEventCreateWithFlags(&mut fork, 0x02))?;
            if let Err(error) = ffi::check_cuda(ffi::cudaEventCreateWithFlags(&mut join, 0x02)) {
                let _ = ffi::cudaEventDestroy(fork);
                return Err(error);
            }
        }
        let sink = match crate::CudaBuffer::alloc(16, self.device_id) {
            Ok(sink) => sink,
            Err(error) => {
                unsafe {
                    let _ = ffi::cudaEventDestroy(fork);
                    let _ = ffi::cudaEventDestroy(join);
                }
                return Err(error);
            }
        };
        let _ = self.warm.set(WarmStream {
            stream,
            fork,
            join,
            sink,
            pending: std::sync::atomic::AtomicBool::new(false),
        });
        Ok(self.warm.get().expect("warm stream was just set"))
    }

    pub(crate) fn shared_stream(&self) -> Arc<CudaStream> {
        Arc::clone(&self.stream)
    }
    pub(crate) fn runtime(&self) -> crate::ffi::abi::types::Runtime {
        self.runtime
    }

    pub fn synchronize(&self) -> Result<(), String> {
        self.stream.synchronize()?;
        crate::transfers::retry_uploads(self, false)
    }

    /// Free and total device memory, in bytes.
    ///
    /// The counterpart to [`crate::GraphWorkspace::capacity`] for diagnostics
    /// that have to account for the whole process: graph instantiation and the
    /// native GEMM/Attention libraries allocate outside our arenas, so arena
    /// capacities alone cannot show whether a change moved the footprint.
    ///
    /// On unified-memory parts (Tegra/Thor) these are system-memory figures,
    /// not discrete VRAM. A caller should report the delta across the
    /// allocation it is measuring, not the absolute numbers.
    pub fn memory_info(&self) -> Result<(usize, usize), String> {
        self.stream.with_current_device(|| {
            let mut free = 0usize;
            let mut total = 0usize;
            unsafe { ffi::check_cuda(ffi::cudaMemGetInfo(&mut free, &mut total))? };
            Ok((free, total))
        })
    }

    /// Allocate caller-owned output storage for an L3 semantic operation.
    ///
    /// Inside an [`crate::ExecutionSession`] this sub-allocates from the
    /// deterministic graph arena. Outside a session it creates an ordinary
    /// zero-initialized device allocation. Operator selection remains in L3;
    /// this method only provides stable runtime-owned storage for its output
    /// binding.
    pub fn allocate_output(&self, shape: Shape, dtype: DType) -> CoreResult<Tensor> {
        let bytes = shape
            .numel()
            .checked_mul(dtype.size_in_bytes())
            .ok_or_else(|| Error::Other("CUDA output size overflow".into()))?;
        let buffer = crate::workspace::output_buffer(self, bytes)?;
        Ok(buffer.into_tensor(shape, dtype))
    }
}

impl Drop for CudaContext {
    fn drop(&mut self) {
        let _ = crate::transfers::retry_uploads(self, false);
        unsafe { crate::ffi::abi::runtime::apxinf_runtime_destroy(self.runtime) }
    }
}
