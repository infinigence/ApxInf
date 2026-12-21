use super::types::{CudaStream, Runtime};
use std::ffi::c_void;

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct Spec {
    pub version: u32,
    pub reserved: u32,
    pub input: [i64; 4],
    pub history_frames: i64,
    pub kernel: [i64; 3],
    pub stride: [i64; 3],
    pub padding_before: [i64; 3],
    pub padding_after: [i64; 3],
    pub output: [i64; 3],
    pub row_start: i64,
    pub rows: i64,
}

#[repr(C)]
pub(crate) struct Bindings {
    pub input: *const c_void,
    pub history: *const c_void,
    pub output: *mut c_void,
    pub stream: CudaStream,
}

unsafe extern "C" {
    pub(crate) fn apxinf_unfold3d_destroy(execution: *mut c_void);
}

device_work_abi! {
    pub(crate) fn apxinf_rgb_patch2x2(
        runtime: Runtime,
        input: *const c_void,
        output: *mut c_void,
        frames: i64,
        height: i64,
        width: i64,
        stream: CudaStream,
    ) -> i32;
    pub(crate) fn apxinf_unfold3d_prepare(
        runtime: Runtime,
        spec: *const Spec,
        bindings: *const Bindings,
        execution: *mut *mut c_void,
    ) -> i32;
    pub(crate) fn apxinf_unfold3d_enqueue(execution: *mut c_void) -> i32;
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct ConvSpec {
    pub geometry: Spec,
    pub output_channels: i64,
}
#[repr(C)]
pub(crate) struct ConvBindings {
    pub volume: Bindings,
    pub weight: *const c_void,
}
#[repr(C)]
pub(crate) struct ConvPolicy {
    pub workspace_limit: u64,
    pub version: u32,
    pub online_tune: u32,
    pub allow_fallback: u32,
    pub reserved: u32,
    pub cache_dir: *const std::ffi::c_char,
}
unsafe extern "C" {
    pub(crate) fn apxinf_conv3d_destroy(execution: *mut c_void);
    pub(crate) fn apxinf_conv3d_summary(execution: *mut c_void) -> *const std::ffi::c_char;
}

device_work_abi! {
    pub(crate) fn apxinf_conv3d_prepare(
        runtime: Runtime,
        spec: *const ConvSpec,
        policy: *const ConvPolicy,
        bindings: *const ConvBindings,
        execution: *mut *mut c_void,
    ) -> i32;
    pub(crate) fn apxinf_conv3d_enqueue(execution: *mut c_void) -> i32;
}

unsafe extern "C" {
    pub(crate) fn apxinf_patch_conv3d_available(runtime: Runtime) -> u32;
}

device_work_abi! {
    pub(crate) fn apxinf_patch_conv3d_prepare(
        runtime: Runtime,
        shape: *const i32,
        output_channels: i32,
        bindings: *const ConvBindings,
        workspace_bytes: *mut u64,
        execution: *mut *mut c_void,
    ) -> i32;
    pub(crate) fn apxinf_patch_conv3d_bind(
        execution: *mut c_void,
        workspace: *mut c_void,
        workspace_bytes: u64,
    ) -> i32;
}
