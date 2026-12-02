// Copyright 2026 ApxInf contributors.

#include "conv_ops.h"

#include "conv.cuh"

#include <cstdint>

namespace apxinf::cuda_new::conv {
namespace {

constexpr int kThreads = 256;

// 1-D launch width for `count` elements, or -1 when the grid would overflow.
int block_count(int64_t count) {
  if (count <= 0) return -1;
  const int64_t blocks = (count + kThreads - 1) / kThreads;
  if (blocks > INT32_MAX) return -1;
  return static_cast<int>(blocks);
}

bool fits_int(int64_t value) { return value > 0 && value <= INT32_MAX; }

bool fits_int_non_negative(int64_t value) {
  return value >= 0 && value <= INT32_MAX;
}

}  // namespace

int im2col_bf16(const void* input, void* columns, int64_t channels,
                int64_t height, int64_t width, int64_t kernel_h,
                int64_t kernel_w, int64_t stride_h, int64_t stride_w,
                int64_t pad_h, int64_t pad_w, int64_t out_h, int64_t out_w,
                cudaStream_t stream) {
  if (input == nullptr || columns == nullptr || !fits_int(channels) ||
      !fits_int(height) || !fits_int(width) || !fits_int(kernel_h) ||
      !fits_int(kernel_w) || !fits_int(stride_h) || !fits_int(stride_w) ||
      !fits_int_non_negative(pad_h) || !fits_int_non_negative(pad_w) ||
      !fits_int(out_h) || !fits_int(out_w)) {
    return -1;
  }
  const int64_t taps = kernel_h * kernel_w;
  if (channels > INT32_MAX / taps) return -1;
  const int64_t columns_channels = channels * taps;
  if (columns_channels > INT32_MAX) return -1;
  const int64_t rows = out_h * out_w;
  if (rows > INT32_MAX / columns_channels) return -1;
  const int blocks = block_count(rows * columns_channels);
  if (blocks < 0) return -1;
  kernels::im2col_bf16_kernel<<<blocks, kThreads, 0, stream>>>(
      static_cast<const __nv_bfloat16*>(input),
      static_cast<__nv_bfloat16*>(columns), static_cast<int>(channels),
      static_cast<int>(height), static_cast<int>(width),
      static_cast<int>(kernel_h), static_cast<int>(kernel_w),
      static_cast<int>(stride_h), static_cast<int>(stride_w),
      static_cast<int>(pad_h), static_cast<int>(pad_w), static_cast<int>(out_h),
      static_cast<int>(out_w));
  return cudaGetLastError() == cudaSuccess ? 0 : -2;
}

int depthwise_conv2d_bf16(const void* input, const void* weight,
                          const void* bias, void* output, int64_t channels,
                          int64_t height, int64_t width, int64_t kernel_h,
                          int64_t kernel_w, cudaStream_t stream) {
  if (input == nullptr || weight == nullptr || output == nullptr ||
      !fits_int(channels) || !fits_int(height) || !fits_int(width) ||
      !fits_int(kernel_h) || !fits_int(kernel_w)) {
    return -1;
  }
  const int64_t count = static_cast<int64_t>(height) * width * channels;
  const int blocks = block_count(count);
  if (blocks < 0) return -1;
  kernels::depthwise_conv2d_bf16_kernel<<<blocks, kThreads, 0, stream>>>(
      static_cast<const __nv_bfloat16*>(input),
      static_cast<const __nv_bfloat16*>(weight),
      static_cast<const __nv_bfloat16*>(bias),
      static_cast<__nv_bfloat16*>(output), static_cast<int>(channels),
      static_cast<int>(height), static_cast<int>(width),
      static_cast<int>(kernel_h), static_cast<int>(kernel_w));
  return cudaGetLastError() == cudaSuccess ? 0 : -2;
}

}  // namespace apxinf::cuda_new::conv
