use std::ffi::c_void;

use super::types::CudaStream;

unsafe extern "C" {
    pub(crate) fn apxinf_swiglu_nvfp4_decode_f16(
        gate: *const c_void,
        up: *const c_void,
        packed: *mut c_void,
        scales: *mut c_void,
        width: i64,
        scale_bytes: usize,
        input_scale: f32,
        stream: CudaStream,
    ) -> i32;

    pub(crate) fn apxinf_new_rms_norm_bf16(
        input: *const c_void,
        weight: *const c_void,
        output: *mut c_void,
        rows: i64,
        width: i64,
        epsilon: f32,
        stream: CudaStream,
    ) -> i32;
    pub(crate) fn apxinf_new_add_rms_norm_bf16(
        addend: *const c_void,
        residual: *mut c_void,
        weight: *const c_void,
        normalized: *mut c_void,
        epsilon: f32,
        stream: CudaStream,
    ) -> i32;

    pub(crate) fn apxinf_swiglu_bf16(
        fused_gate_up: *const c_void,
        output: *mut c_void,
        rows: i64,
        width: i64,
        stream: CudaStream,
    ) -> i32;
    pub(crate) fn apxinf_swiglu_split_bf16(
        gate: *const c_void,
        up: *const c_void,
        output: *mut c_void,
        rows: i64,
        width: i64,
        stream: CudaStream,
    ) -> i32;
    pub(crate) fn apxinf_swiglu_bf16_round_product(
        fused_gate_up: *const c_void,
        output: *mut c_void,
        rows: i64,
        width: i64,
        stream: CudaStream,
    ) -> i32;
    pub(crate) fn apxinf_quantize_fp8_per_tensor(
        input: *const c_void,
        output: *mut c_void,
        count: i64,
        input_scale: f32,
        stream: CudaStream,
    ) -> i32;
    pub(crate) fn apxinf_fp8_gemv(
        weight: *const c_void,
        activation: *const c_void,
        output: *mut c_void,
        n: i64,
        k: i64,
        alpha: f32,
        stream: CudaStream,
    ) -> i32;

    pub(crate) fn apxinf_fp8_gemv_rows_bf16(
        weight: *const c_void,
        activation: *const c_void,
        output: *mut c_void,
        rows: i64,
        n: i64,
        k: i64,
        alpha: f32,
        stream: CudaStream,
    ) -> i32;
    pub(crate) fn apxinf_bf16_gemv(
        activation: *const c_void,
        weight: *const c_void,
        output: *mut c_void,
        n: i64,
        k: i64,
        stream: CudaStream,
    ) -> i32;
    pub(crate) fn apxinf_nvfp4_gemv(
        weight: *const c_void,
        weight_scales: *const c_void,
        activation: *const c_void,
        activation_scales: *const c_void,
        output: *mut c_void,
        n: i64,
        k: i64,
        alpha: f32,
        stream: CudaStream,
    ) -> i32;
    pub(crate) fn apxinf_nvfp4_a16_blackwell_gemv(
        activation: *const c_void,
        qweights: *const c_void,
        block_scales: *const c_void,
        global_scale: *const c_void,
        output: *mut c_void,
        n: i64,
        k: i64,
        rows: i64,
        stream: CudaStream,
    ) -> i32;
    pub(crate) fn apxinf_new_add_bf16(
        addend: *const c_void,
        accumulator: *mut c_void,
        count: i64,
        stream: CudaStream,
    ) -> i32;
}

unsafe extern "C" {
    pub(crate) fn apxinf_new_rms_norm_bf16_storage_f16(
        input: *const c_void,
        weight: *const c_void,
        output: *mut c_void,
        rows: i64,
        width: i64,
        epsilon: f32,
        stream: CudaStream,
    ) -> i32;
    pub(crate) fn apxinf_new_add_rms_norm_bf16_storage_f16(
        addend: *const c_void,
        residual: *mut c_void,
        weight: *const c_void,
        normalized: *mut c_void,
        epsilon: f32,
        stream: CudaStream,
    ) -> i32;
    pub(crate) fn apxinf_new_add_rms_norm_rows_storage_f16(
        addend: *const c_void,
        residual: *mut c_void,
        weight: *const c_void,
        normalized: *mut c_void,
        rows: i64,
        epsilon: f32,
        stream: CudaStream,
    ) -> i32;
    pub(crate) fn apxinf_swiglu_bf16_storage_f16(
        fused_gate_up: *const c_void,
        output: *mut c_void,
        rows: i64,
        width: i64,
        stream: CudaStream,
    ) -> i32;
    pub(crate) fn apxinf_swiglu_split_bf16_storage_f16(
        gate: *const c_void,
        up: *const c_void,
        output: *mut c_void,
        rows: i64,
        width: i64,
        stream: CudaStream,
    ) -> i32;
    pub(crate) fn apxinf_swiglu_bf16_round_product_storage_f16(
        fused_gate_up: *const c_void,
        output: *mut c_void,
        rows: i64,
        width: i64,
        stream: CudaStream,
    ) -> i32;
    pub(crate) fn apxinf_new_add_bf16_storage_f16(
        addend: *const c_void,
        accumulator: *mut c_void,
        count: i64,
        stream: CudaStream,
    ) -> i32;
    pub(crate) fn apxinf_quantize_fp8_per_tensor_storage_f16(
        input: *const c_void,
        output: *mut c_void,
        count: i64,
        input_scale: f32,
        stream: CudaStream,
    ) -> i32;
    pub(crate) fn apxinf_bf16_gemv_storage_f16(
        activation: *const c_void,
        weight: *const c_void,
        output: *mut c_void,
        n: i64,
        k: i64,
        stream: CudaStream,
    ) -> i32;
    pub(crate) fn apxinf_rms_norm_static_fp8_f16(input:*const c_void,weight:*const c_void,output:*mut c_void,fp8:*mut c_void,eps:f32,input_scale:f32,stream:CudaStream)->i32;
    pub(crate) fn apxinf_fp8_gemv_storage_f16(
        weight: *const c_void,
        activation: *const c_void,
        output: *mut c_void,
        n: i64,
        k: i64,
        alpha: f32,
        stream: CudaStream,
    ) -> i32;
    pub(crate) fn apxinf_fp8_gemv_triple_rows_f16(
        weight0: *const c_void,
        weight1: *const c_void,
        weight2: *const c_void,
        activation: *const c_void,
        output0: *mut c_void,
        output1: *mut c_void,
        output2: *mut c_void,
        alpha0: f32,
        alpha1: f32,
        alpha2: f32,
        stream: CudaStream,
    ) -> i32;
    pub(crate) fn apxinf_fp8_gemv_pair_rows_f16(
        weight0: *const c_void,
        weight1: *const c_void,
        activation: *const c_void,
        output0: *mut c_void,
        output1: *mut c_void,
        alpha0: f32,
        alpha1: f32,
        stream: CudaStream,
    ) -> i32;
    pub(crate) fn apxinf_fp8_gemv_rows_f16(
        weight: *const c_void,
        activation: *const c_void,
        output: *mut c_void,
        m: i64,
        n: i64,
        k: i64,
        alpha: f32,
        stream: CudaStream,
    ) -> i32;
    pub(crate) fn apxinf_nvfp4_gemv_storage_f16(
        weight: *const c_void,
        weight_scales: *const c_void,
        activation: *const c_void,
        activation_scales: *const c_void,
        output: *mut c_void,
        n: i64,
        k: i64,
        alpha: f32,
        stream: CudaStream,
    ) -> i32;
    pub(crate) fn apxinf_nvfp4_a16_blackwell_gemv_storage_f16(
        activation: *const c_void,
        qweights: *const c_void,
        block_scales: *const c_void,
        global_scale: *const c_void,
        output: *mut c_void,
        n: i64,
        k: i64,
        rows: i64,
        stream: CudaStream,
    ) -> i32;
}
