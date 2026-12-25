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

#[cfg(apxinf_segmented_attention_sm110)]
pub(crate) mod specialized {
    use crate::ffi::raw::cuda_runtime as raw;
    use std::ffi::c_void;


    device_work_abi! {
        pub(crate) fn apxinf_packed_qkv_sm110(
            input: *const c_void,
            weight: *const c_void,
            bias: *const c_void,
            q: *mut c_void,
            k: *mut c_void,
            v: *mut c_void,
            stream: raw::cudaStream_t,
        ) -> raw::cudaError_t;
        pub(crate) fn apxinf_fa2_bf16_short_self_rms_rope(
            q: *const c_void,
            k: *const c_void,
            v: *const c_void,
            cos: *const c_void,
            sin: *const c_void,
            output: *mut c_void,
            lse: *mut c_void,
            scale: f32,
            eps: f32,
            stream: raw::cudaStream_t,
        ) -> raw::cudaError_t;
        pub(crate) fn apxinf_gated_rms_modulated_sm110(
            branch: *const c_void,
            residual: *const c_void,
            gate_style: *const c_void,
            scale: *const c_void,
            shift: *const c_void,
            hidden: *mut c_void,
            modulated: *mut c_void,
            eps: f32,
            stream: raw::cudaStream_t,
        ) -> raw::cudaError_t;
        pub(crate) fn apxinf_packed_swiglu_fill_sm110(
            lut: *mut c_void,
            stream: raw::cudaStream_t,
        ) -> raw::cudaError_t;
        pub(crate) fn apxinf_packed_swiglu_m10_k768_n3072_sm110(
            input: *const c_void,
            gate_up: *const c_void,
            down: *const c_void,
            lut: *const c_void,
            gate_bias: *const c_void,
            up_bias: *const c_void,
            down_bias: *const c_void,
            product: *mut c_void,
            partial: *mut c_void,
            residual: *const c_void,
            gate_style: *const c_void,
            scale: *const c_void,
            shift: *const c_void,
            hidden: *mut c_void,
            modulated: *mut c_void,
            eps: f32,
            stream: raw::cudaStream_t,
        ) -> raw::cudaError_t;
        pub(crate) fn apxinf_planar_swiglu_prepare_lut(table: *mut u16, stream: raw::cudaStream_t) -> i32;
        pub(crate) fn apxinf_planar_swiglu_residual_rms(
            a: *const c_void,
            b: *const c_void,
            weight: *const c_void,
            residual: *mut c_void,
            normalized: *mut c_void,
            rows: i32,
            eps: f32,
            stream: raw::cudaStream_t,
        ) -> i32;
        pub(crate) fn apxinf_planar_swiglu_pair(
            input: *const c_void,
            weight: *const c_void,
            planar: *mut c_void,
            rows: i32,
            stream: raw::cudaStream_t,
            table: *const u16,
        ) -> i32;
        pub(crate) fn apxinf_planar_swiglu_down_prepare(
            rows: i32,
            planar: *const c_void,
            weight: *const c_void,
            output: *mut c_void,
            stream: raw::cudaStream_t,
            plan: *mut *mut c_void,
        ) -> i32;
        pub(crate) fn apxinf_planar_swiglu_down_enqueue(plan: *mut c_void, stream: raw::cudaStream_t) -> i32;
        pub(crate) fn apxinf_planar_swiglu_unpack(
            pair: *const u16,
            down: *const u16,
            gate: *mut u16,
            up: *mut u16,
            dense_down: *mut u16,
            stream: raw::cudaStream_t,
        ) -> raw::cudaError_t;
        pub(crate) fn apxinf_rounded_bias_gelu_prepare_table(table: *mut u16, stream: raw::cudaStream_t) -> i32;
        pub(crate) fn apxinf_rounded_bias_gelu_prepare(
            input: *const c_void,
            weight: *const c_void,
            bias: *const c_void,
            output: *mut c_void,
            table: *const u16,
            stream: raw::cudaStream_t,
            plan: *mut *mut c_void,
        ) -> i32;
        pub(crate) fn apxinf_rounded_bias_gelu_enqueue(plan: *mut c_void, stream: raw::cudaStream_t) -> i32;
    }

    unsafe extern "C" {
        pub(crate) fn apxinf_planar_swiglu_down_destroy(plan: *mut c_void);
        pub(crate) fn apxinf_rounded_bias_gelu_destroy(plan: *mut c_void);
    }
}
