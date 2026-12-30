use std::ffi::c_void;

pub(crate) use super::types::CudaStream;

device_work_abi! {
    pub(crate) fn apxinf_sampling_argmax(
        logits: *const c_void,
        index: *mut c_void,
        count: i64,
        stream: CudaStream,
    ) -> i32;
}

mod fixed_launchers {
    use std::ffi::c_void;

    use crate::ffi::raw::cuda_runtime::{cudaError_t, cudaStream_t};

    device_work_abi! {
        pub(crate) fn apxinf_sampling_suppress_logits_bf16(
            logits: *mut c_void,
            ids: *const u32,
            count: i32,
            stream: cudaStream_t,
        ) -> cudaError_t;

        pub(crate) fn apxinf_sampling_greedy_audio_bf16(
            logits: *const c_void,
            seen: *mut c_void,
            state: *mut c_void,
            token: *mut c_void,
            audio_vocab: i32,
            eos: i32,
            min_frames_for_eos: i32,
            repetition: f32,
            stream: cudaStream_t,
        ) -> cudaError_t;

        pub(crate) fn apxinf_sampling_publish_audio_frame(
            frame: *const c_void,
            state: *const c_void,
            codes: *mut c_void,
            decode: *mut c_void,
            predicate: *mut c_void,
            width: i32,
            budget: i32,
            prefill_rows: i32,
            stream: cudaStream_t,
        ) -> cudaError_t;

        pub(crate) fn apxinf_sampling_exponential_race(
            logits: *const c_void,
            seen: *const c_void,
            output: *mut c_void,
            vocab: i64,
            seed: u64,
            step: u64,
            top_k: u32,
            temperature: f32,
            repetition: f32,
            dtype: u32,
            stream: cudaStream_t,
        ) -> cudaError_t;
    }
}
pub(crate) use fixed_launchers::*;

unsafe extern "C" {
    pub(crate) fn apxinf_sampling_argmax_f16(
        logits: *const c_void,
        index: *mut c_void,
        count: i64,
        remap: *const c_void,
        stream: CudaStream,
    ) -> i32;
}

unsafe extern "C" {
    pub(crate) fn apxinf_sampling_argmax_f16_workspace_bytes(device: i32, bytes: *mut u64) -> i32;
    pub(crate) fn apxinf_sampling_argmax_f16_with_workspace(
        logits: *const c_void,
        index: *mut c_void,
        count: i64,
        remap: *const c_void,
        workspace: *mut c_void,
        bytes: u64,
        stream: CudaStream,
    ) -> i32;
}
