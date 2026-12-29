#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <cstdint>

namespace apxinf::attention::kernels {

// Keep the input to softmax rounded to BF16, independently of the QK rounding.
// The warp and block trees follow PyTorch CUDA softmax at 08187d9e.
inline __device__ float rounded_scale(__nv_bfloat16 value, float scale) {
  return __bfloat162float(__float2bfloat16(__bfloat162float(value) * scale));
}

__global__ void scaled_softmax_warp_bf16(
    const __nv_bfloat16* input, __nv_bfloat16* output, int cols, int padded, float scale) {
  input += int64_t(blockIdx.x) * cols;
  output += int64_t(blockIdx.x) * cols;
  float values[64];
  float maximum = -CUDART_INF_F;
  const int lane = threadIdx.x;
  for (int col = lane, j = 0; col < padded; col += 32, ++j) {
    const float x = col < cols ? rounded_scale(input[col], scale) : -CUDART_INF_F;
    values[j] = x;
    maximum = fmaxf(maximum, x);
  }
  for (int step = 16; step; step /= 2) {
    maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffffu, maximum, step));
  }
  float sum = 0.f;
  for (int col = lane, j = 0; col < padded; col += 32, ++j) {
    values[j] = expf(values[j] - maximum);
    sum += values[j];
  }
  for (int step = 16; step; step /= 2) {
    sum += __shfl_xor_sync(0xffffffffu, sum, step);
  }
  for (int col = lane, j = 0; col < cols; col += 32, ++j) {
    output[col] = __float2bfloat16(values[j] / sum);
  }
}

template <bool Maximum>
inline __device__ float softmax_block_reduce(float x, float* scratch) {
  const int lane = threadIdx.x % 32;
  const int warp = threadIdx.x / 32;
  for (int step = 16; step; step /= 2) {
    const float y = __shfl_down_sync(0xffffffffu, x, step);
    x = Maximum ? fmaxf(x, y) : x + y;
  }
  __syncthreads();
  if (!lane) scratch[warp] = x;
  __syncthreads();
  if (!warp) {
    x = scratch[lane];
    for (int step = 16; step; step /= 2) {
      const float y = __shfl_down_sync(0xffffffffu, x, step);
      x = Maximum ? fmaxf(x, y) : x + y;
    }
  }
  if (!threadIdx.x) scratch[0] = x;
  __syncthreads();
  return scratch[0];
}

__global__ void scaled_softmax_block_bf16(
    const __nv_bfloat16* input, __nv_bfloat16* output, int cols, float scale) {
  __shared__ float scratch[32];
  input += int64_t(blockIdx.x) * cols;
  output += int64_t(blockIdx.x) * cols;
  float maximum = -CUDART_INF_F;
  for (int64_t col = threadIdx.x; col < cols; col += blockDim.x) {
    maximum = fmaxf(maximum, rounded_scale(input[col], scale));
  }
  maximum = softmax_block_reduce<true>(maximum, scratch);
  float sum = 0.f;
  for (int64_t col = threadIdx.x; col < cols; col += blockDim.x) {
    sum += expf(rounded_scale(input[col], scale) - maximum);
  }
  sum = softmax_block_reduce<false>(sum, scratch);
  for (int64_t col = threadIdx.x; col < cols; col += blockDim.x) {
    output[col] = __float2bfloat16(expf(rounded_scale(input[col], scale) - maximum) / sum);
  }
}

__global__ void transpose_attention_heads_bf16(
    const __nv_bfloat16* input, __nv_bfloat16* output, int rows, int heads, int dim) {
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  const int width = heads * dim;
  if (index < rows * width) {
    const int head = (index % width) / dim;
    output[index] = input[(head * rows + index / width) * dim + index % dim];
  }
}

}  // namespace apxinf::attention::kernels
