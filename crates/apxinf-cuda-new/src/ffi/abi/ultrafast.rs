// SPDX-License-Identifier: Apache-2.0
use std::ffi::c_void;

pub(crate) const SPEC_VERSION: u32 = 1;
pub(crate) const IMPLEMENTATION_VERSION: u32 = 1;
include!(concat!(env!("OUT_DIR"), "/ultrafast_build.rs"));

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct Spec {
    pub spec_version: u32,
    pub size: u32,
    pub rows: u32,
    pub implementation_version: u32,
    pub implementation: u64,
    pub build_id: [u64; 2],
}
const _: () = assert!(std::mem::size_of::<Spec>() == 40);

device_work_abi! {
    pub(crate) fn apxinf_ultrafast_prepare(
        spec: *const Spec,
        workspace_limit: u64,
        image: *const u8,
        image_bytes: u64,
        stream: *mut c_void,
        execution: *mut *mut c_void,
    ) -> i32;
    pub(crate) fn apxinf_ultrafast_enqueue(
        execution: *mut c_void,
        args: *const *mut c_void,
        count: u32,
        scratch: *mut c_void,
        bytes: u64,
        stream: *mut c_void,
    ) -> i32;
}

unsafe extern "C" {
    pub(crate) fn apxinf_ultrafast_destroy(execution: *mut c_void) -> i32;
}
