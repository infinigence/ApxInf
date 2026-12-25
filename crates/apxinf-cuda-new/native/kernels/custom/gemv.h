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
int i8_gemv(const void* weight, const void* weight_scale,
            const void* activation, void* output, int n, int k, float alpha,
            cudaStream_t stream);
int nvfp4_gemv(const void* weight, const void* weight_scales,
               const void* activation, const void* activation_scales,
               void* output, int n, int k, float alpha, cudaStream_t stream);

// Checkpoint-order NK packed E2M1 weights; BF16 activation/output, F32 final multiplier.
int nvfp4_a16_gemv(const void* activation, const void* qweights,
                  const void* block_scales, const void* global_scale,
                  void* output, int n, int k, int rows, float alpha, float output_scale, int configuration, cudaStream_t stream);

}  // namespace apxinf::cuda_new::gemm

namespace apxinf::cuda_new::gemm_f16 {
int nvfp4_a16_gemv(const void* activation, const void* qweights,
                  const void* block_scales, const void* global_scale,
                  void* output, int n, int k, int rows, float alpha, float output_scale, int configuration, cudaStream_t stream);
}
