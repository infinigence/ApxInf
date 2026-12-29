//! Safe CUDA profiler capture boundaries and event timing, ported verbatim
//! from the legacy crate's `profiler.rs` over the cuda-new runtime FFI.

use crate::ffi::raw::cuda_runtime as ffi;

/// Start collection for profilers configured with
/// `--capture-range=cudaProfilerApi`.
pub fn start() -> Result<(), String> {
    unsafe { ffi::check_cuda(ffi::cudaProfilerStart()) }
}

/// Stop collection for profilers configured with
/// `--capture-range=cudaProfilerApi`.
pub fn stop() -> Result<(), String> {
    unsafe { ffi::check_cuda(ffi::cudaProfilerStop()) }
}

/// A pair of CUDA events used to measure a region on the runtime stream.
///
/// The stop event is synchronized only when elapsed time is requested, so
/// benchmark instrumentation does not serialize the measured inference.
pub struct CudaEventTimer {
    start: ffi::cudaEvent_t,
    stop: ffi::cudaEvent_t,
    device: i32,
}

/// Run `operation` with `device` current, restoring the caller's device on
/// return. Events are created per device and record/synchronize/destroy must
/// run on that same device when the caller thread targets another GPU.
fn with_device<T>(
    device: i32,
    operation: impl FnOnce() -> apxinf_core::Result<T>,
) -> apxinf_core::Result<T> {
    let mut previous = 0i32;
    unsafe {
        ffi::check_cuda(ffi::cudaGetDevice(&mut previous)).map_err(apxinf_core::Error::Cuda)?;
    }
    if previous != device {
        unsafe {
            ffi::check_cuda(ffi::cudaSetDevice(device)).map_err(apxinf_core::Error::Cuda)?;
        }
    }
    let result = operation();
    if previous != device {
        let restore = unsafe {
            ffi::check_cuda(ffi::cudaSetDevice(previous)).map_err(apxinf_core::Error::Cuda)
        };
        if result.is_ok() {
            restore?;
        }
    }
    result
}

impl CudaEventTimer {
    pub fn new() -> apxinf_core::Result<Self> {
        let mut device = 0i32;
        unsafe {
            ffi::check_cuda(ffi::cudaGetDevice(&mut device)).map_err(apxinf_core::Error::Cuda)?;
        }
        Self::new_on(device as usize)
    }

    /// Create the event pair on `device`, independent of the caller thread's
    /// current CUDA device.
    pub fn new_on(device: usize) -> apxinf_core::Result<Self> {
        let device = i32::try_from(device).map_err(|_| {
            apxinf_core::Error::Other(format!("CUDA event device {device} exceeds i32"))
        })?;
        let mut timer = Self {
            start: std::ptr::null_mut(),
            stop: std::ptr::null_mut(),
            device,
        };
        with_device(device, || unsafe {
            ffi::check_cuda(ffi::cudaEventCreate(&mut timer.start))
                .map_err(apxinf_core::Error::Cuda)?;
            if let Err(error) = ffi::check_cuda(ffi::cudaEventCreate(&mut timer.stop)) {
                let _ = ffi::cudaEventDestroy(timer.start);
                timer.start = std::ptr::null_mut();
                return Err(apxinf_core::Error::Cuda(error));
            }
            Ok(())
        })?;
        Ok(timer)
    }

    pub fn start(&self, context: &crate::context::CudaContext) -> apxinf_core::Result<()> {
        context
            .stream()
            .with_current_device(|| unsafe {
                ffi::check_cuda(ffi::cudaEventRecord(
                    self.start,
                    context.stream().handle(),
                ))
            })
            .map_err(apxinf_core::Error::Cuda)
    }

    pub fn stop(&self, context: &crate::context::CudaContext) -> apxinf_core::Result<()> {
        context
            .stream()
            .with_current_device(|| unsafe {
                ffi::check_cuda(ffi::cudaEventRecord(
                    self.stop,
                    context.stream().handle(),
                ))
            })
            .map_err(apxinf_core::Error::Cuda)
    }

    pub fn elapsed_ms(&self) -> apxinf_core::Result<f64> {
        with_device(self.device, || {
            let mut milliseconds = 0.0f32;
            unsafe {
                ffi::check_cuda(ffi::cudaEventSynchronize(self.stop))
                    .map_err(apxinf_core::Error::Cuda)?;
                ffi::check_cuda(ffi::cudaEventElapsedTime(
                    &mut milliseconds,
                    self.start,
                    self.stop,
                ))
                .map_err(apxinf_core::Error::Cuda)?;
            }
            Ok(f64::from(milliseconds))
        })
    }
}

impl Drop for CudaEventTimer {
    fn drop(&mut self) {
        let _ = with_device(self.device, || {
            unsafe {
                if !self.start.is_null() {
                    let _ = ffi::cudaEventDestroy(self.start);
                }
                if !self.stop.is_null() {
                    let _ = ffi::cudaEventDestroy(self.stop);
                }
            }
            Ok(())
        });
    }
}
