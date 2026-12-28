#pragma once

#include <stddef.h>

#include "types.h"
#include "status.h"

#ifdef __cplusplus
extern "C" {
#endif
/* Elementwise and reduction operators used by transformer MLP blocks.
   Each has a single implementation and no tuned selection, so they are plain
   entry points rather than registry-backed operators. */

/* One FP16 row, width multiple of 16 and <=512, GemmAtom block scales.
   All pointers must be 16-byte aligned. Both FP16 rounding stages and complete
   atom padding are produced on the supplied stream. */
apxinf_status_t apxinf_swiglu_nvfp4_decode_f16(
    const void* gate, const void* up, void* packed, void* scales,
    int64_t width, size_t scale_bytes, float input_scale,
    apxinf_cuda_stream_t stream);

apxinf_status_t apxinf_new_rms_norm_bf16(const void* input, const void* weight,
                                     void* output, int64_t rows, int64_t width,
                                     float epsilon,
                                     apxinf_cuda_stream_t stream);

/* SwiGLU over a fused [rows, 2*width] gate/up projection, gate first. */
// Matrices are BF16 [4096, 2048] and checkpoint weight deltas are BF16 [2048].
// Both outputs must be disjoint from each other and the two read-only inputs.
apxinf_status_t apxinf_new_add_rms_norm_bf16(
    const void* addend, void* residual, const void* weight, void* normalized,
    float epsilon, apxinf_cuda_stream_t stream);

apxinf_status_t apxinf_swiglu_bf16(const void* fused_gate_up, void* output,
                                   int64_t rows, int64_t width,
                                   apxinf_cuda_stream_t stream);

/* SwiGLU over separate contiguous [rows, width] gate and up matrices. */
apxinf_status_t apxinf_swiglu_split_bf16(
    const void* gate, const void* up, void* output, int64_t rows,
    int64_t width, apxinf_cuda_stream_t stream);

/* SwiGLU with only the final product rounded to BF16 (Qwen3.5 MTP order). */
apxinf_status_t apxinf_swiglu_bf16_round_product(
    const void* fused_gate_up, void* output, int64_t rows, int64_t width,
    apxinf_cuda_stream_t stream);

apxinf_status_t apxinf_new_add_bf16(const void* addend, void* accumulator,
                                int64_t count, apxinf_cuda_stream_t stream);

/* BF16 -> E4M3 against a single per-tensor scale, for the FP8 projections a
   ModelOpt checkpoint stores with scalar scales. */
apxinf_status_t apxinf_quantize_fp8_per_tensor(const void* input, void* output,
                                               int64_t count,
                                               float input_scale,
                                               apxinf_cuda_stream_t stream);

/* Single-token BF16 projection with canonical [K, N] weights. */
apxinf_status_t apxinf_bf16_gemv(const void* activation, const void* weight,
                                 void* output, int64_t n, int64_t k,
                                 apxinf_cuda_stream_t stream);

/* Single-token FP8 projection over a [N, K] weight -- the checkpoint's own
   orientation, so no transpose is needed. */
apxinf_status_t apxinf_fp8_gemv(const void* weight, const void* activation,
                                void* output, int64_t n, int64_t k,
                                float alpha, apxinf_cuda_stream_t stream);

apxinf_status_t apxinf_fp8_gemv_rows_bf16(const void* weight, const void* activation,
                                void* output, int64_t rows, int64_t n, int64_t k,
                                float alpha, apxinf_cuda_stream_t stream);

/* Single-token NVFP4 projection. Scales are plain row-major [rows, K/16] --
   the checkpoint's own layout, no atom relayout needed. */
apxinf_status_t apxinf_nvfp4_gemv(const void* weight, const void* weight_scales,
                                  const void* activation,
                                  const void* activation_scales, void* output,
                                  int64_t n, int64_t k, float alpha,
                                  apxinf_cuda_stream_t stream);

/* BF16 x weight-only NVFP4 GEMV using Edge-LLM's BLACKWELL_N128_K64_V1
   physical layout. */
apxinf_status_t apxinf_nvfp4_a16_blackwell_gemv(
    const void* activation, const void* qweights, const void* block_scales,
    const void* global_scale, void* output, int64_t n, int64_t k, int64_t rows,
    apxinf_cuda_stream_t stream);

/* Fixed IEEE-half storage variants; recurrence remains FP32. */
apxinf_status_t apxinf_new_rms_norm_bf16_storage_f16(const void* input, const void* weight,
                                     void* output, int64_t rows, int64_t width,
                                     float epsilon,
                                     apxinf_cuda_stream_t stream);

apxinf_status_t apxinf_new_add_rms_norm_bf16_storage_f16(
    const void* addend, void* residual, const void* weight, void* normalized,
    float epsilon, apxinf_cuda_stream_t stream);

/* FP16 residual writeback plus RMSNorm; width=2048, rows=1..4. */
apxinf_status_t apxinf_new_add_rms_norm_rows_storage_f16(
    const void* addend, void* residual, const void* weight, void* normalized,
    int64_t rows, float epsilon, apxinf_cuda_stream_t stream);

apxinf_status_t apxinf_swiglu_bf16_storage_f16(const void* fused_gate_up, void* output,
                                   int64_t rows, int64_t width,
                                   apxinf_cuda_stream_t stream);

apxinf_status_t apxinf_swiglu_split_bf16_storage_f16(
    const void* gate, const void* up, void* output, int64_t rows,
    int64_t width, apxinf_cuda_stream_t stream);

apxinf_status_t apxinf_swiglu_bf16_round_product_storage_f16(
    const void* fused_gate_up, void* output, int64_t rows, int64_t width,
    apxinf_cuda_stream_t stream);

apxinf_status_t apxinf_new_add_bf16_storage_f16(const void* addend, void* accumulator,
                                int64_t count, apxinf_cuda_stream_t stream);

apxinf_status_t apxinf_quantize_fp8_per_tensor_storage_f16(const void* input, void* output,
                                               int64_t count,
                                               float input_scale,
                                               apxinf_cuda_stream_t stream);

apxinf_status_t apxinf_bf16_gemv_storage_f16(const void* activation, const void* weight,
                                 void* output, int64_t n, int64_t k,
                                 apxinf_cuda_stream_t stream);

apxinf_status_t apxinf_fp8_gemv_storage_f16(const void* weight, const void* activation,
                                void* output, int64_t n, int64_t k,
                                float alpha, apxinf_cuda_stream_t stream);

/* Fixed FP16 triple: M=4,K=2048,N=8192/512/512; shared FP8 activation. */
apxinf_status_t apxinf_fp8_gemv_triple_rows_f16(
    const void* weight0, const void* weight1, const void* weight2,
    const void* activation, void* output0, void* output1, void* output2,
    float alpha0, float alpha1, float alpha2, apxinf_cuda_stream_t stream);

/* Fixed FP16 pair: M=4,K=2048,N0=8192,N1=4096; FP8 inputs, independent alphas. */
apxinf_status_t apxinf_fp8_gemv_pair_rows_f16(
    const void* weight0, const void* weight1, const void* activation,
    void* output0, void* output1, float alpha0, float alpha1,
    apxinf_cuda_stream_t stream);

/* 2..4 FP16 output rows, scalar-equivalent FP8 dot order with shared W loads. */
apxinf_status_t apxinf_fp8_gemv_rows_f16(const void*,const void*,void*,
    int64_t m,int64_t n,int64_t k,float alpha,apxinf_cuda_stream_t stream);

apxinf_status_t apxinf_nvfp4_gemv_storage_f16(const void* weight, const void* weight_scales,
                                  const void* activation,
                                  const void* activation_scales, void* output,
                                  int64_t n, int64_t k, float alpha,
                                  apxinf_cuda_stream_t stream);

apxinf_status_t apxinf_nvfp4_a16_blackwell_gemv_storage_f16(
    const void* activation, const void* qweights, const void* block_scales,
    const void* global_scale, void* output, int64_t n, int64_t k, int64_t rows,
    apxinf_cuda_stream_t stream);

#ifdef __cplusplus
}
#endif
