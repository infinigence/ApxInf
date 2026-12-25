use super::types::{CudaStream, Runtime};
use std::ffi::c_void;

unsafe extern "C" {
    pub(crate) fn apxinf_sha256_tree(
        runtime: Runtime,
        stream: CudaStream,
        input: *const c_void,
        bytes: usize,
        scratch: *mut c_void,
        scratch_bytes: usize,
        digest: *mut c_void,
    ) -> i32;
    pub(crate) fn apxinf_tensor_nonfinite_f16(
        runtime: Runtime,
        stream: CudaStream,
        input: *const c_void,
        elements: usize,
        flag: *mut c_void,
    ) -> i32;
    pub(crate) fn apxinf_tensor_nonfinite(
        runtime: Runtime,
        stream: CudaStream,
        input: *const c_void,
        elements: usize,
        element_bytes: i32,
        flag: *mut c_void,
    ) -> i32;
}
