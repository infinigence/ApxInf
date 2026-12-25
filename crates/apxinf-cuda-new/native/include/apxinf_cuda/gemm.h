#pragma once

#include "gemm_types.h"

#ifdef __cplusplus
extern "C" {
#endif

apxinf_status_t apxinf_gemm_bf16_gemv(
    const void* weight, const void* activation, void* output, int64_t n,
    int64_t k, float alpha, apxinf_cuda_stream_t stream);
apxinf_status_t apxinf_gemm_bf16_gemv2(
    const void* weight, const void* activation, void* output, int64_t n,
    int64_t k, float alpha, apxinf_cuda_stream_t stream);
apxinf_status_t apxinf_gemm_fp8_gemv(
    const void* weight, const void* activation, void* output, int64_t n,
    int64_t k, float alpha, apxinf_cuda_stream_t stream);
apxinf_status_t apxinf_gemm_i8_gemv(
    const void* weight, const void* weight_scale, const void* activation,
    void* output, int64_t n, int64_t k, float alpha,
    apxinf_cuda_stream_t stream);
apxinf_status_t apxinf_gemm_nvfp4_gemv(
    const void* weight, const void* weight_scales, const void* activation,
    const void* activation_scales, void* output, int64_t n, int64_t k,
    float alpha, apxinf_cuda_stream_t stream);

typedef struct apxinf_gemm_execution* apxinf_gemm_execution_t;

/* Prepare, enqueue and destroy an execution on the same host thread. Keep
   execution resources alive until pending work and dependent graph replay
   finish; graphs using shared scratch must replay on the bound stream.

   weight_layout is model-owned state for an initially unprepared B (layout 0).
   Prepare selects a kernel, packs through a local temporary, and writes back
   before returning an execution. On writeback failure it becomes INVALID.
   Canonical callers use layout 4 and may pass nullptr; their B is never changed. */
apxinf_status_t apxinf_gemm_prepare(
    apxinf_runtime_t runtime, const apxinf_gemm_spec_t* spec,
    const apxinf_gemm_policy_t* policy,
    const apxinf_gemm_bindings_t* bindings,
    apxinf_gemm_execution_t* execution, uint32_t* weight_layout);
apxinf_status_t apxinf_gemm_enqueue(apxinf_gemm_execution_t execution);
/* CPU-only selection metadata; owns no execution or GPU storage. Preserve the
   resource limit because a heuristic configuration is interpreted under it. */
typedef struct apxinf_gemm_choice {
  uint32_t provider_id;
  uint32_t implementation_id;
  uint32_t implementation_version;
  int32_t configuration;
  uint32_t weight_layout;
  uint64_t resource_limit;
} apxinf_gemm_choice_t;
apxinf_status_t apxinf_gemm_get_choice(
    apxinf_gemm_execution_t execution, apxinf_gemm_choice_t* choice);
/* Bind the exact selected choice to new IO/storage. Validate the current Spec,
   layout and Policy; do not tune or repack, or retain another execution. */
apxinf_status_t apxinf_gemm_prepare_choice(
    apxinf_runtime_t runtime, const apxinf_gemm_spec_t* spec,
    const apxinf_gemm_policy_t* policy, const apxinf_gemm_bindings_t* bindings,
    const apxinf_gemm_choice_t* choice, apxinf_gemm_execution_t* output);
/* Initial physical layouts of applicable candidates, as bits (1u << layout).
   A capability query only: no tuning, allocation or weight modification. */
apxinf_status_t apxinf_gemm_candidate_layouts(
    apxinf_runtime_t runtime, const apxinf_gemm_spec_t* spec,
    const apxinf_gemm_policy_t* policy, uint32_t* layouts);
/* Prepare-local bit-preserving permutation; source and destination must not
   overlap. Layouts 1..4 describe NK, interleave-256, adjacent, canonical. */
apxinf_status_t apxinf_gemm_relayout_weight(
    const void* source, void* destination, int64_t k, int64_t n,
    uint32_t dtype, uint32_t source_layout, uint32_t target_layout,
    apxinf_cuda_stream_t stream);
// Final prepare only: bind before enqueue/capture. Caller retains the buffer
// for execution/graph lifetime and serializes users of the same scratch block.
uint64_t apxinf_gemm_scratch_bytes(apxinf_gemm_execution_t execution);
apxinf_status_t apxinf_gemm_bind_scratch(apxinf_gemm_execution_t execution, void* buffer, uint64_t bytes);
void apxinf_gemm_destroy(apxinf_gemm_execution_t execution);
const char* apxinf_gemm_summary(apxinf_gemm_execution_t execution);

/* Bytes one operand's NVFP4 block-scale buffer occupies in the layout the
   kernel reads. `rows` is M for an activation and N for a weight. Returns 0
   when the block size is unsupported. */
uint64_t apxinf_gemm_nvfp4_scale_buffer_bytes(int64_t rows, int64_t k,
                                              uint32_t sf_vec_size);

/* Rewrite row-major [rows, k/sf_vec_size] E4M3 block scales -- the layout a
   checkpoint stores -- into the layout the kernel reads. The result does not
   depend on the tuned tactic, so it is computed once at load time and stays
   valid if the autotuner later picks a different configuration. */
apxinf_status_t apxinf_gemm_nvfp4_pack_block_scales(
    const void* source_row_major, void* destination, int64_t rows, int64_t k,
    uint32_t sf_vec_size, apxinf_cuda_stream_t stream);

/* Quantize a BF16 activation into the packed-FP4 operand and block scales the
   NVFP4 GEMM consumes. `input_scale` is the checkpoint's per-tensor activation
   scale; block scales are stored relative to it, and the GEMM recovers
   absolute magnitudes by folding it into alpha. */
apxinf_status_t apxinf_gemm_nvfp4_quantize_activation(
    const void* source_bf16, void* destination_packed,
    void* destination_scales, int64_t rows, int64_t k, uint32_t sf_vec_size,
    float input_scale, int32_t row_major_scales,
    apxinf_cuda_stream_t stream);

/* RMSNorm fused with NVFP4 quantization: avoids writing and re-reading the
   normalized BF16 tensor. */
apxinf_status_t apxinf_gemm_nvfp4_quantize_rms_norm(
    const void* source_bf16, const void* norm_weight,
    void* destination_packed, void* destination_scales, int64_t rows,
    int64_t k, uint32_t sf_vec_size, float epsilon, float input_scale,
    int32_t row_major_scales, apxinf_cuda_stream_t stream);

/* Residual add fused with RMSNorm and NVFP4 quantization: `residual +=
   addend` in BF16, then normalize and quantize the updated residual. */
apxinf_status_t apxinf_gemm_nvfp4_quantize_rms_norm_add(
    const void* addend_bf16, void* residual_bf16, const void* norm_weight,
    void* destination_packed, void* destination_scales, int64_t rows,
    int64_t k, uint32_t sf_vec_size, float epsilon, float input_scale,
    int32_t row_major_scales, apxinf_cuda_stream_t stream);

/* SwiGLU over a fused [rows, 2*k] gate/up projection, fused with NVFP4
   quantization. */
apxinf_status_t apxinf_gemm_nvfp4_quantize_swiglu(
    const void* source_bf16, void* destination_packed,
    void* destination_scales, int64_t rows, int64_t k, uint32_t sf_vec_size,
    float input_scale, int32_t row_major_scales,
    apxinf_cuda_stream_t stream);

/* NVFP4 GEMM + SwiGLU + NVFP4 requantization. Block-scale tensors use the
   GEMM atom layout. This fixed ABI is separate from ordinary GEMM because the
   output has its own scale tensor and three runtime calibration scalars. */
apxinf_status_t apxinf_gemm_nvfp4_swiglu(
    const void* activation, const void* weight,
    const void* activation_scales, const void* weight_scales,
    void* output, void* output_scales, const void* alpha,
    const void* input_global_scale, const void* down_inverse_global_scale,
    int64_t rows, int64_t n, int64_t k, apxinf_cuda_stream_t stream);

/* Fused NVFP4 gate_up GEMM + SwiGLU + NVFP4 quantization. The weight rows are
   interleaved per gate/up pair (row 2*p gate, row 2*p+1 up). Writes the
   packed E2M1 activation and GemmAtom-layout block scales directly. */
apxinf_status_t apxinf_gemm_nvfp4_fused_swiglu_gemm(
    const void* activation, const void* activation_scales, const void* weight,
    const void* weight_scales, void* destination_packed,
    void* destination_scales, int64_t rows, int64_t n, int64_t k,
    int64_t total_k, int64_t block_offset, float alpha,
    float down_input_scale, apxinf_cuda_stream_t stream);

uint64_t apxinf_gemm_execution_weight_prepack_count(
    apxinf_gemm_execution_t execution);
apxinf_status_t apxinf_gemm_test_validate_candidates(
    apxinf_runtime_t runtime, const apxinf_gemm_spec_t* spec,
    const apxinf_gemm_policy_t* policy,
    const apxinf_gemm_bindings_t* bindings, const float* expected_output,
    uint64_t expected_output_len);

#ifdef __cplusplus
}
#endif
