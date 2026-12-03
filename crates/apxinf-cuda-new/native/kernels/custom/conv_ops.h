// Copyright 2026 ApxInf contributors.
#pragma once

#include <cuda_runtime_api.h>

#include <cstdint>

namespace apxinf::cuda_new::conv {

// `int` return: 0 success, -1 rejected arguments, -2 CUDA launch failure.
int im2col_bf16(const void* input, void* columns, int64_t channels,
                int64_t height, int64_t width, int64_t kernel_h,
                int64_t kernel_w, int64_t stride_h, int64_t stride_w,
                int64_t pad_h, int64_t pad_w, int64_t out_h, int64_t out_w,
                cudaStream_t stream);

int depthwise_conv2d_bf16(const void* input, const void* weight,
                          const void* bias, void* output, int64_t channels,
                          int64_t height, int64_t width, int64_t kernel_h,
                          int64_t kernel_w, cudaStream_t stream);

}  // namespace apxinf::cuda_new::conv
