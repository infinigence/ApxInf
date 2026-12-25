use std::ffi::c_void;

use crate::ffi::raw::cuda_runtime::{cudaError_t, cudaStream_t};

device_work_abi! {
    pub(crate) fn apxinf_l2_prefetch_fork(
        stream: cudaStream_t,
        pointers: *const *const c_void,
        bytes: *const u64,
        count: i32,
        ticket: *mut u64,
    ) -> cudaError_t;
    pub(crate) fn apxinf_l2_prefetch_fork_hint(
        stream: cudaStream_t,
        pointers: *const *const c_void,
        bytes: *const u64,
        count: i32,
        ticket: *mut u64,
        evict_last: i32,
    ) -> cudaError_t;
    pub(crate) fn apxinf_l2_prefetch_wait(stream: cudaStream_t, ticket: u64) -> cudaError_t;
    pub(crate) fn apxinf_l2_prefetch_join(stream: cudaStream_t) -> cudaError_t;
}
