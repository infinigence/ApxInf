//! Concrete `apxinf-cuda-new` accelerator seam for CUDA model families.

#![allow(unsafe_code)]

use std::sync::Arc;

use apxinf_core::{Backend, Device, Error, Result};

/// Create a backend on the `apxinf-cuda-new` runtime.
pub(crate) fn create_cuda_new_backend_with_recipe_options(
    device: Device,
    allow_online_tune: bool,
    recipe_cache_dir: Option<String>,
) -> Result<Arc<dyn Backend>> {
    let Device::Cuda(id) = device else {
        return Err(Error::Other(
            "the cuda-new backend requires a CUDA device".into(),
        ));
    };
    Ok(Arc::new(
        apxinf_cuda_new::CudaNewBackend::new_with_recipe_options(
            id,
            allow_online_tune,
            recipe_cache_dir,
        )?,
    ))
}

#[cfg(test)]
pub(crate) fn create_backend(device: Device) -> Result<Arc<dyn Backend>> {
    create_cuda_new_backend_with_recipe_options(device, true, None)
}

/// Recover the concrete cuda-new backend from an `Arc<dyn Backend>`.
pub(crate) fn downcast_cuda_new_arc(
    backend: Arc<dyn Backend>,
) -> Option<Arc<apxinf_cuda_new::CudaNewBackend>> {
    backend
        .as_any()
        .downcast_ref::<apxinf_cuda_new::CudaNewBackend>()?;
    let raw = Arc::into_raw(backend);
    // SAFETY: the exact type was checked above. This keeps the same Arc
    // allocation and strong count while dropping only trait-object metadata.
    Some(unsafe { Arc::from_raw(raw as *const apxinf_cuda_new::CudaNewBackend) })
}

/// Borrow the concrete cuda-new backend from a `&dyn Backend`.
pub(crate) fn downcast_cuda_new(backend: &dyn Backend) -> Option<&apxinf_cuda_new::CudaNewBackend> {
    backend
        .as_any()
        .downcast_ref::<apxinf_cuda_new::CudaNewBackend>()
}
