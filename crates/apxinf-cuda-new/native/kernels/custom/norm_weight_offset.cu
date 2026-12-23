// Copyright 2026 ApxInf contributors.

#include "norm_weight_offset.h"

#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include <cstdint>

namespace apxinf::cuda_new::norm {
namespace {
constexpr int kWarpSize = 32;

__device__ __forceinline__ float warp_sum(float value) {
  for (int offset = kWarpSize / 2; offset > 0; offset >>= 1) {
    value += __shfl_down_sync(0xFFFFFFFFu, value, offset);
  }
  return value;
}

// One block per row. The reduction is in f32 regardless of the BF16 storage:
// summing 5120 squares in BF16 loses the small terms entirely.
__global__ void rms_norm_kernel(const __nv_bfloat16* __restrict__ input,
                                const __nv_bfloat16* __restrict__ weight,
                                __nv_bfloat16* __restrict__ output, int rows,
                                int width, float epsilon) {
  extern __shared__ float partials[];
  const int row = blockIdx.x;
  if (row >= rows) return;
  const long long base = (long long)row * width;

  float sum = 0.0f;
  for (int index = threadIdx.x; index < width; index += blockDim.x) {
    const float value = __bfloat162float(input[base + index]);
    sum += value * value;
  }
  sum = warp_sum(sum);
  const int lane = threadIdx.x % kWarpSize;
  const int warp = threadIdx.x / kWarpSize;
  if (lane == 0) partials[warp] = sum;
  __syncthreads();

  if (threadIdx.x < kWarpSize) {
    const int warps = (blockDim.x + kWarpSize - 1) / kWarpSize;
    float total = threadIdx.x < warps ? partials[threadIdx.x] : 0.0f;
    total = warp_sum(total);
    if (threadIdx.x == 0) partials[0] = total;
  }
  __syncthreads();

  const float scale = rsqrtf(partials[0] / static_cast<float>(width) + epsilon);
  for (int index = threadIdx.x; index < width; index += blockDim.x) {
    const float value = __bfloat162float(input[base + index]) * scale *
                        (1.0f + __bfloat162float(weight[index]));
    output[base + index] = __float2bfloat16(value);
  }
}

// Residual add + (1 + weight) RMSNorm + per-tensor E4M3 quantization in one
// launch. The arithmetic and the reduction tree match rms_norm_kernel plus the
// scalar add/quantize kernels bit for bit: 1024-thread warp partials, warp-0
// reduction, BF16-rounded normalized value before scaling.
__global__ void rms_norm_add_quantize_kernel(
    const __nv_bfloat16* __restrict__ input,
    const __nv_bfloat16* __restrict__ residual,
    const __nv_bfloat16* __restrict__ weight,
    __nv_bfloat16* __restrict__ hidden_out,
    __nv_bfloat16* __restrict__ normalized_out,
    uint8_t* __restrict__ quantized_out, int rows, int width, float epsilon,
    float inverse_scale) {
  extern __shared__ float partials[];
  const int row = blockIdx.x;
  if (row >= rows) return;
  const long long base = (long long)row * width;
  float sum = 0.0f;
  for (int index = threadIdx.x; index < width; index += blockDim.x) {
    __nv_bfloat16 combined = input[base + index];
    if (residual != nullptr) {
      combined = __float2bfloat16(__bfloat162float(combined) +
                                  __bfloat162float(residual[base + index]));
    }
    const float value = __bfloat162float(combined);
    sum += value * value;
  }
  for (int offset = 16; offset > 0; offset >>= 1) {
    sum += __shfl_down_sync(0xFFFFFFFFu, sum, offset);
  }
  const int lane = threadIdx.x % 32;
  const int warp = threadIdx.x / 32;
  if (lane == 0) partials[warp] = sum;
  __syncthreads();
  if (threadIdx.x < 32) {
    const int warps = (blockDim.x + 31) / 32;
    float total = threadIdx.x < warps ? partials[threadIdx.x] : 0.0f;
    for (int offset = 16; offset > 0; offset >>= 1) {
      total += __shfl_down_sync(0xFFFFFFFFu, total, offset);
    }
    if (threadIdx.x == 0) partials[0] = total;
  }
  __syncthreads();
  const float scale = rsqrtf(partials[0] / static_cast<float>(width) + epsilon);
  for (int index = threadIdx.x; index < width; index += blockDim.x) {
    __nv_bfloat16 combined = input[base + index];
    if (residual != nullptr) {
      combined = __float2bfloat16(__bfloat162float(combined) +
                                  __bfloat162float(residual[base + index]));
    }
    hidden_out[base + index] = combined;
    const float normalized_value =
        __bfloat162float(combined) * scale *
        (1.0f + __bfloat162float(weight[index]));
    const __nv_bfloat16 rounded = __float2bfloat16(normalized_value);
    normalized_out[base + index] = rounded;
    quantized_out[base + index] = __nv_cvt_float_to_fp8(
        __bfloat162float(rounded) * inverse_scale, __NV_SATFINITE, __NV_E4M3);
  }
}

}  // namespace

int rms_norm_weight_offset(const void* input, const void* weight, void* output,
                  int rows, int width, float epsilon, cudaStream_t stream) {
  if (rows <= 0 || width <= 0) return -1;
  const int threads = width >= 1024 ? 1024 : ((width + 31) / 32) * 32;
  const int warps = (threads + kWarpSize - 1) / kWarpSize;
  rms_norm_kernel<<<rows, threads, warps * sizeof(float), stream>>>(
      static_cast<const __nv_bfloat16*>(input),
      static_cast<const __nv_bfloat16*>(weight),
      static_cast<__nv_bfloat16*>(output), rows, width, epsilon);
  return cudaGetLastError() == cudaSuccess ? 0 : -2;
}

int rms_norm_add_quantize(const void* input, const void* residual,
                          const void* weight, void* hidden_out,
                          void* normalized_out, void* quantized_out, int rows,
                          int width, float epsilon, float input_scale,
                          cudaStream_t stream) {
  if (rows <= 0 || width <= 0 || !(input_scale > 0.0f)) return -1;
  const int threads = width >= 1024 ? 1024 : ((width + 31) / 32) * 32;
  const int warps = (threads + 31) / 32;
  rms_norm_add_quantize_kernel<<<rows, threads, warps * sizeof(float), stream>>>(
      static_cast<const __nv_bfloat16*>(input),
      static_cast<const __nv_bfloat16*>(residual),
      static_cast<const __nv_bfloat16*>(weight),
      static_cast<__nv_bfloat16*>(hidden_out),
      static_cast<__nv_bfloat16*>(normalized_out),
      static_cast<uint8_t*>(quantized_out), rows, width, epsilon,
      1.0f / input_scale);
  return cudaGetLastError() == cudaSuccess ? 0 : -2;
}

}  // namespace apxinf::cuda_new::norm
