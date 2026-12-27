// SPDX-License-Identifier: Apache-2.0
use std::ffi::c_void;

device_work_abi! {
    pub(crate) fn apxinf_ultrafast_prepare(
        id: u32,
        image: *const u8,
        size: usize,
        stream: *mut c_void,
        execution: *mut *mut c_void,
    ) -> i32;
    pub(crate) fn apxinf_ultrafast_launch(
        execution: *mut c_void,
        args: *const *mut c_void,
        count: usize,
        scratch: *mut c_void,
        bytes: usize,
        stream: *mut c_void,
    ) -> i32;
}

unsafe extern "C" {
    pub(crate) fn apxinf_ultrafast_destroy(execution: *mut c_void) -> i32;
}
