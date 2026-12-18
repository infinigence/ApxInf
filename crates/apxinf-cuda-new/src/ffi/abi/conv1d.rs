use std::ffi::c_void;

pub(crate) use super::types::CudaStream;
use super::types::Runtime;

// Channel-last `Conv1d`/`ConvTranspose1d` through the provider execution path.
pub(crate) const SPEC_VERSION: u32 = 2;

pub(crate) const SEMANTIC_CONV1D: u32 = 0;
pub(crate) const SEMANTIC_CONV_TRANSPOSE1D: u32 = 1;

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct Spec {
    pub version: u32,
    pub semantic: u32,
    pub dtype: u32,
    pub has_bias: u32,
    pub direct_channel_last: u32,
    pub input_alignment: u32,
    pub weight_alignment: u32,
    pub bias_alignment: u32,
    pub output_alignment: u32,
    pub batch: i64,
    pub in_length: i64,
    pub in_channels: i64,
    pub out_channels: i64,
    pub kernel: i64,
    pub stride: i64,
    pub padding: i64,
    pub dilation: i64,
    pub groups: i64,
    pub output_padding: i64,
    pub out_length: i64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct Bindings {
    pub input: *const c_void,
    pub weight: *const c_void,
    pub bias: *const c_void,
    pub output: *mut c_void,
    pub stream: CudaStream,
}

pub(crate) type Execution = *mut c_void;

unsafe extern "C" {
    pub(crate) fn apxinf_conv1d_scratch_bytes(execution: Execution) -> u64;
    pub(crate) fn apxinf_conv1d_bind_scratch(
        execution: Execution,
        scratch: *mut c_void,
        capacity: u64,
    ) -> i32;
    pub(crate) fn apxinf_conv1d_destroy(execution: Execution);
    pub(crate) fn apxinf_conv1d_summary(execution: Execution) -> *const std::ffi::c_char;
}

device_work_abi! {
    pub(crate) fn apxinf_conv1d_prepare(
        runtime: Runtime,
        spec: *const Spec,
        bindings: *const Bindings,
        workspace_limit: u64,
        ordered_accumulation: u32,
        execution: *mut Execution,
    ) -> i32;
    pub(crate) fn apxinf_conv1d_enqueue(execution: Execution) -> i32;

    pub(crate) fn apxinf_conv1d_launch(
        runtime: Runtime,
        spec: *const Spec,
        bindings: *const Bindings,
    ) -> i32;
}

/// Mirrors `apxinf::conv1d::Geometry` (`native/kernels/custom/conv1d_f32.cuh`): twelve `i32` fields and the `f32` output scale, in this order.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Geometry {
    pub batch: i32,
    pub in_channels: i32,
    pub out_channels: i32,
    pub in_len: i32,
    pub out_len: i32,
    pub kernel: i32,
    pub stride: i32,
    pub dilation: i32,
    pub pad_left: i32,
    pub crop_left: i32,
    pub groups: i32,
    pub replicate: i32,
    pub scale: f32,
}

// Fixed FP32 channel-first waveform-decoder operators (`ops::conv1d::vocoder`).
unsafe extern "C" {
    pub(crate) fn apxinf_conv1d_f32(
        x: *const f32,
        w: *const f32,
        bias: *const f32,
        out: *mut f32,
        geometry: *const Geometry,
        stream: crate::ffi::raw::cuda_runtime::cudaStream_t,
    ) -> crate::ffi::raw::cuda_runtime::cudaError_t;
    pub(crate) fn apxinf_conv_transpose1d_f32(
        x: *const f32,
        w: *const f32,
        bias: *const f32,
        out: *mut f32,
        geometry: *const Geometry,
        stream: crate::ffi::raw::cuda_runtime::cudaStream_t,
    ) -> crate::ffi::raw::cuda_runtime::cudaError_t;
    pub(crate) fn apxinf_snake_beta_f32(
        x: *const f32,
        alpha: *const f32,
        beta: *const f32,
        out: *mut f32,
        channels: i32,
        len: i32,
        total: i64,
        stream: crate::ffi::raw::cuda_runtime::cudaStream_t,
    ) -> crate::ffi::raw::cuda_runtime::cudaError_t;
}
