//! Compile-time backend seam for X-VLA.
//!
//! Model code depends on this model-local alias and the model-neutral operator
//! contract. Adding another accelerator backend changes this seam, not the layer
//! topology.

pub(crate) use apxinf_cuda_new::{
    ops, transfers, CublasTranspose, CudaBuffer as DeviceBuffer, CudaContext as Context,
    CudaNewBackend as RuntimeBackend,
};
pub(crate) use crate::accelerator::downcast_cuda_new_arc as downcast_arc;
