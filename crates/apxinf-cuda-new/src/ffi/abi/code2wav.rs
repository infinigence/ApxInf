use std::ffi::c_void;

pub(crate) use super::types::CudaStream;

unsafe extern "C" {
    pub(crate) fn apxinf_code2wav_snake_beta(
        input: *const c_void,
        alpha_exp: *const c_void,
        beta_exp: *const c_void,
        output: *mut c_void,
        rows: i64,
        channels: i64,
        stream: CudaStream,
    ) -> i32;
    pub(crate) fn apxinf_code2wav_snake_beta_bias(
        input: *const c_void,
        bias: *const c_void,
        alpha_exp: *const c_void,
        beta_exp: *const c_void,
        output: *mut c_void,
        rows: i64,
        channels: i64,
        stream: CudaStream,
    ) -> i32;
    pub(crate) fn apxinf_code2wav_add_bias_residual(
        residual: *const c_void,
        current: *const c_void,
        bias: *const c_void,
        output: *mut c_void,
        rows: i64,
        cols: i64,
        stream: CudaStream,
    ) -> i32;
    pub(crate) fn apxinf_code2wav_clamp(
        input: *const c_void,
        output: *mut c_void,
        count: i64,
        low: f32,
        high: f32,
        stream: CudaStream,
    ) -> i32;
    pub(crate) fn apxinf_code2wav_channel_scale(
        input: *const c_void,
        gamma: *const c_void,
        output: *mut c_void,
        rows: i64,
        channels: i64,
        stream: CudaStream,
    ) -> i32;
    pub(crate) fn apxinf_code2wav_rms_norm_hf(
        input: *const c_void,
        weight: *const c_void,
        output: *mut c_void,
        rows: i64,
        cols: i64,
        eps: f32,
        stream: CudaStream,
    ) -> i32;
    pub(crate) fn apxinf_code2wav_window_attention(
        query: *const c_void,
        key: *const c_void,
        value: *const c_void,
        output: *mut c_void,
        tokens: i64,
        heads: i64,
        head_dim: i64,
        window: i64,
        scale: f32,
        stream: CudaStream,
    ) -> i32;
}
