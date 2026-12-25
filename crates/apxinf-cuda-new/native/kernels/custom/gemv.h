// Copyright 2026 ApxInf contributors.
#pragma once

#include <cuda_runtime_api.h>

namespace apxinf::cuda_new::gemm {

int bf16_gemv(const void* weight, const void* activation, void* output, int n,
              int k, float alpha, cudaStream_t stream);
int bf16_gemv2(const void* weight, const void* activation, void* output, int n,
               int k, float alpha, cudaStream_t stream);
int fp8_gemv(const void* weight, const void* activation, void* output, int n,
             int k, float alpha, cudaStream_t stream);
// Same GEMV with `output[r] = bf16(residual[r] + bf16(alpha * dot))`, matching
// an FP8 projection followed by `residual_add`. `residual` may alias `output`.
int fp8_gemv_residual(const void* weight, const void* activation, void* output,
                      const void* residual, int n, int k, float alpha,
                      cudaStream_t stream);
// Up to four projections sharing one activation in a single launch.
int fp8_gemv_multi(const void* const* weights, const void* activation,
                   void* const* outputs, const int* ns, const float* alphas,
                   int segments, int k, cudaStream_t stream);
int i8_gemv(const void* weight, const void* weight_scale,
            const void* activation, void* output, int n, int k, float alpha,
            cudaStream_t stream);
int nvfp4_gemv(const void* weight, const void* weight_scales,
               const void* activation, const void* activation_scales,
               void* output, int n, int k, float alpha, cudaStream_t stream);

// Unpack an NVFP4 activation [K] into int8 (2x E2M1 value) and f32 block scales.
int nvfp4_unpack_activation(const void* packed, const void* scales,
                            void* act_i8, void* act_scales, int k,
                            cudaStream_t stream);
// NVFP4 GEMV over a pre-unpacked int8 activation; optional BF16 residual add.
int nvfp4_gemv_i8(const void* weight, const void* weight_scales,
                  const void* act_i8, const void* act_scales, void* output,
                  const void* residual, int n, int k, float alpha,
                  cudaStream_t stream);

// Checkpoint-order NK packed E2M1 weights; BF16 activation/output, F32 final multiplier.
int nvfp4_a16_gemv(const void* activation, const void* qweights,
                  const void* block_scales, const void* global_scale,
                  void* output, int n, int k, int rows, float alpha, float output_scale, int configuration, cudaStream_t stream);

}  // namespace apxinf::cuda_new::gemm
