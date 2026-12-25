use std::ffi::{c_char, c_void};

pub(crate) use super::types::Policy;
use super::types::{CudaStream, Runtime};

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct Spec {
    pub version: u32,
    pub semantic: u32,
    pub a_dtype: u32,
    pub b_dtype: u32,
    pub accumulation_dtype: u32,
    pub output_dtype: u32,
    pub quantization: u32,
    pub b_layout: u32,
    pub numerics: u32,
    pub b_is_immutable: u32,
    pub a_alignment: u32,
    pub b_alignment: u32,
    pub bias_alignment: u32,
    pub residual_alignment: u32,
    pub a_scales_alignment: u32,
    pub b_scales_alignment: u32,
    pub output_alignment: u32,
    pub a_block_scales_alignment: u32,
    pub b_block_scales_alignment: u32,
    /// Elements per block scale along K; zero when the contract has none.
    pub sf_vec_size: u32,
    pub m: i64,
    pub n: i64,
    pub k: i64,
    /// Structural predicates only: the scale values live in [`Bindings`].
    pub alpha_is_unit: u32,
    pub output_scale_is_unit: u32,
}
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct Bindings {
    pub a: *const c_void,
    pub b: *const c_void,
    pub b_version: u64,
    pub b_is_immutable: u32,
    pub bias: *const c_void,
    pub residual: *const c_void,
    pub a_scales: *const f32,
    /// Channel scales, or device F32 [1] global scale for weight-only B.
    pub b_scales: *const f32,
    pub a_block_scales: *const c_void,
    pub b_block_scales: *const c_void,
    pub output: *mut c_void,
    pub stream: CudaStream,
    pub alpha: f32,
    pub output_scale: f32,
}

pub(crate) const WEIGHT_LAYOUT_INVALID: u32 = 5;

pub(crate) type Execution = *mut c_void;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Choice {
    pub provider_id: u32,
    pub implementation_id: u32,
    pub implementation_version: u32,
    pub configuration: i32,
    pub weight_layout: u32,
    pub resource_limit: u64,
}

unsafe extern "C" {
    pub(crate) fn apxinf_gemm_candidate_layouts(
        runtime: Runtime,
        spec: *const Spec,
        policy: *const Policy,
        layouts: *mut u32,
    ) -> i32;
    pub(crate) fn apxinf_gemm_get_choice(execution: Execution, choice: *mut Choice) -> i32;
    pub(crate) fn apxinf_gemm_scratch_bytes(execution: Execution) -> u64;
    pub(crate) fn apxinf_gemm_bind_scratch(
        execution: Execution,
        buffer: *mut c_void,
        bytes: u64,
    ) -> i32;
    pub(crate) fn apxinf_gemm_destroy(execution: Execution);
    pub(crate) fn apxinf_gemm_nvfp4_scale_buffer_bytes(rows: i64, k: i64, sf_vec_size: u32) -> u64;
    #[cfg(test)]
    pub(crate) fn apxinf_gemm_summary(execution: Execution) -> *const c_char;
    #[cfg(test)]
    pub(crate) fn apxinf_gemm_execution_weight_prepack_count(execution: Execution) -> u64;
    #[cfg(test)]
    pub(crate) fn apxinf_gemm_test_seed_recipe(
        spec: *const Spec,
        policy: *const Policy,
        device: i32,
        provider_id: u32,
        implementation_id: u32,
        implementation_version: u32,
        configuration: i32,
    ) -> i32;
}

device_work_abi! {
    pub(crate) fn apxinf_gemm_bf16_gemv(
        weight: *const c_void,
        activation: *const c_void,
        output: *mut c_void,
        n: i64,
        k: i64,
        alpha: f32,
        stream: CudaStream,
    ) -> i32;
    pub(crate) fn apxinf_gemm_bf16_gemv2(
        weight: *const c_void,
        activation: *const c_void,
        output: *mut c_void,
        n: i64,
        k: i64,
        alpha: f32,
        stream: CudaStream,
    ) -> i32;
    pub(crate) fn apxinf_gemm_fp8_gemv(
        weight: *const c_void,
        activation: *const c_void,
        output: *mut c_void,
        n: i64,
        k: i64,
        alpha: f32,
        stream: CudaStream,
    ) -> i32;
    pub(crate) fn apxinf_gemm_fp8_gemv_residual(
        weight: *const c_void,
        activation: *const c_void,
        output: *mut c_void,
        residual: *const c_void,
        n: i64,
        k: i64,
        alpha: f32,
        stream: CudaStream,
    ) -> i32;
    pub(crate) fn apxinf_gemm_fp8_gemv_multi(
        weights: *const *const c_void,
        activation: *const c_void,
        outputs: *const *mut c_void,
        ns: *const i64,
        alphas: *const f32,
        segments: i64,
        k: i64,
        stream: CudaStream,
    ) -> i32;
    pub(crate) fn apxinf_gemm_nvfp4_unpack_activation(
        packed: *const c_void,
        scales: *const c_void,
        act_i8: *mut c_void,
        act_scales: *mut c_void,
        k: i64,
        stream: CudaStream,
    ) -> i32;
    pub(crate) fn apxinf_gemm_nvfp4_gemv_i8(
        weight: *const c_void,
        weight_scales: *const c_void,
        act_i8: *const c_void,
        act_scales: *const c_void,
        output: *mut c_void,
        residual: *const c_void,
        n: i64,
        k: i64,
        alpha: f32,
        stream: CudaStream,
    ) -> i32;
    pub(crate) fn apxinf_gemm_i8_gemv(
        weight: *const c_void,
        weight_scale: *const c_void,
        activation: *const c_void,
        output: *mut c_void,
        n: i64,
        k: i64,
        alpha: f32,
        stream: CudaStream,
    ) -> i32;
    pub(crate) fn apxinf_gemm_nvfp4_gemv(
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
    pub(crate) fn apxinf_gemm_prepare(
        runtime: Runtime,
        spec: *const Spec,
        policy: *const Policy,
        bindings: *const Bindings,
        execution: *mut Execution,
        weight_layout: *mut u32,
    ) -> i32;
    pub(crate) fn apxinf_gemm_enqueue(execution: Execution) -> i32;
    pub(crate) fn apxinf_gemm_prepare_choice(
        runtime: Runtime,
        spec: *const Spec,
        policy: *const Policy,
        bindings: *const Bindings,
        choice: *const Choice,
        output: *mut Execution,
    ) -> i32;
    pub(crate) fn apxinf_gemm_relayout_weight(
        source: *const c_void,
        destination: *mut c_void,
        k: i64,
        n: i64,
        dtype: u32,
        source_layout: u32,
        target_layout: u32,
        stream: CudaStream,
    ) -> i32;
    pub(crate) fn apxinf_gemm_nvfp4_pack_block_scales(
        source_row_major: *const c_void,
        destination: *mut c_void,
        rows: i64,
        k: i64,
        sf_vec_size: u32,
        stream: CudaStream,
    ) -> i32;
    pub(crate) fn apxinf_gemm_nvfp4_quantize_rms_norm(
        source_bf16: *const c_void,
        norm_weight: *const c_void,
        destination_packed: *mut c_void,
        destination_scales: *mut c_void,
        rows: i64,
        k: i64,
        sf_vec_size: u32,
        epsilon: f32,
        input_scale: f32,
        row_major_scales: i32,
        stream: CudaStream,
    ) -> i32;
    pub(crate) fn apxinf_gemm_nvfp4_quantize_rms_norm_add(
        addend_bf16: *const c_void,
        residual_bf16: *mut c_void,
        norm_weight: *const c_void,
        destination_packed: *mut c_void,
        destination_scales: *mut c_void,
        rows: i64,
        k: i64,
        sf_vec_size: u32,
        epsilon: f32,
        input_scale: f32,
        row_major_scales: i32,
        stream: CudaStream,
    ) -> i32;
    pub(crate) fn apxinf_gemm_nvfp4_quantize_swiglu(
        source_bf16: *const c_void,
        destination_packed: *mut c_void,
        destination_scales: *mut c_void,
        rows: i64,
        k: i64,
        sf_vec_size: u32,
        input_scale: f32,
        row_major_scales: i32,
        stream: CudaStream,
    ) -> i32;
    pub(crate) fn apxinf_gemm_nvfp4_fused_swiglu_gemm(
        activation: *const c_void,
        activation_scales: *const c_void,
        weight: *const c_void,
        weight_scales: *const c_void,
        destination_packed: *mut c_void,
        destination_scales: *mut c_void,
        rows: i64,
        n: i64,
        k: i64,
        total_k: i64,
        block_offset: i64,
        alpha: f32,
        down_input_scale: f32,
        stream: CudaStream,
    ) -> i32;
    pub(crate) fn apxinf_gemm_nvfp4_swiglu(
        activation: *const c_void,
        weight: *const c_void,
        activation_scales: *const c_void,
        weight_scales: *const c_void,
        output: *mut c_void,
        output_scales: *mut c_void,
        alpha: *const c_void,
        input_global_scale: *const c_void,
        down_inverse_global_scale: *const c_void,
        rows: i64,
        n: i64,
        k: i64,
        stream: CudaStream,
    ) -> i32;
    pub(crate) fn apxinf_gemm_nvfp4_quantize_activation(
        source_bf16: *const c_void,
        destination_packed: *mut c_void,
        destination_scales: *mut c_void,
        rows: i64,
        k: i64,
        sf_vec_size: u32,
        input_scale: f32,
        row_major_scales: i32,
        stream: CudaStream,
    ) -> i32;
    #[cfg(test)]
    pub(crate) fn apxinf_gemm_test_validate_candidates(
        runtime: Runtime,
        spec: *const Spec,
        policy: *const Policy,
        bindings: *const Bindings,
        expected_output: *const f32,
        expected_output_len: u64,
    ) -> i32;
}
