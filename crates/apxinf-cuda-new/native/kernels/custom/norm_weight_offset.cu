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
// Qwen updates the residual stream in place (input == hidden_out) in
// both kernels. These two pointers must be allowed to alias.
__global__ void rms_norm_add_quantize_kernel(
    const __nv_bfloat16* input,
    const __nv_bfloat16* __restrict__ residual,
    const __nv_bfloat16* __restrict__ weight,
    __nv_bfloat16* hidden_out,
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
    if (normalized_out != nullptr) normalized_out[base + index] = rounded;
    quantized_out[base + index] = __nv_cvt_float_to_fp8(
        __bfloat162float(rounded) * inverse_scale, __NV_SATFINITE, __NV_E4M3);
  }
}

// RMSNorm and per-tensor E4M3 quantization in one kernel for width 5120, with
// an optional residual add. The reduction tree and per-element expression are
// rms_norm_kernel's unchanged; 256 threads emulate the 1024 thread slots
// (T = tid + k*256, each owning elements T + i*1024, i = 0..4). Every one of
// the four warp sums runs in its own warp and writes the same partials[w]
// slot the original warp w wrote, and the final 32-way warp_sum is unchanged,
// so the reduction is bit-identical while four blocks can reside per SM.
// Global IO is 16-byte vectorized; the source row and the norm weight are
// staged in shared memory, and the BF16 normalized value is written only when
// requested before it is converted with the native E4M3 pair instruction.
template <bool kAdd>
__global__ void rms_norm_quant_fp8_fixed_kernel(
    const __nv_bfloat16* input,
    const __nv_bfloat16* __restrict__ residual,
    const __nv_bfloat16* __restrict__ weight,
    __nv_bfloat16* hidden_out,
    __nv_bfloat16* __restrict__ normalized, uint2* __restrict__ fp8_output,
    int rows, int width, float epsilon, float inverse_scale) {
  extern __shared__ char smem[];
  __nv_bfloat16* staged = reinterpret_cast<__nv_bfloat16*>(smem);
  __nv_bfloat16* wshare = reinterpret_cast<__nv_bfloat16*>(
      smem + (size_t)width * sizeof(__nv_bfloat16));
  float* partials = reinterpret_cast<float*>(
      smem + 2 * (size_t)width * sizeof(__nv_bfloat16));
  const int row = blockIdx.x;
  if (row >= rows) return;
  const long long base = (long long)row * width;
  const int tid = threadIdx.x;
  const int kBlockThreads = 256;
  const int kSlots = 4;
  const int vectors = width / 8;
  {
    uint4* staged_vec = reinterpret_cast<uint4*>(staged);
    uint4* hidden_vec = reinterpret_cast<uint4*>(hidden_out + base);
    const uint4* input_vec = reinterpret_cast<const uint4*>(input + base);
    const uint4* residual_vec =
        kAdd ? reinterpret_cast<const uint4*>(residual + base) : nullptr;
    const uint4* weight_vec = reinterpret_cast<const uint4*>(weight);
    uint4* wshare_vec = reinterpret_cast<uint4*>(wshare);
    const bool write_hidden = kAdd || hidden_out != input;
    for (int vector = tid; vector < vectors; vector += kBlockThreads) {
      uint4 loaded = input_vec[vector];
      if constexpr (kAdd) {
        const uint4 addend = residual_vec[vector];
        const __nv_bfloat16* le = reinterpret_cast<const __nv_bfloat16*>(&loaded);
        const __nv_bfloat16* ae = reinterpret_cast<const __nv_bfloat16*>(&addend);
        __nv_bfloat16* out = reinterpret_cast<__nv_bfloat16*>(&loaded);
#pragma unroll
        for (int i = 0; i < 8; ++i) out[i] = __hadd(le[i], ae[i]);
        hidden_vec[vector] = loaded;
      } else if (write_hidden) {
        hidden_vec[vector] = loaded;
      }
      staged_vec[vector] = loaded;
      wshare_vec[vector] = weight_vec[vector];
    }
  }
  __syncthreads();
  float values[kSlots][5];
#pragma unroll
  for (int k = 0; k < kSlots; ++k) {
    const int slot_thread = tid + k * kBlockThreads;
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < 5; ++i) {
      const int index = slot_thread + i * 1024;
      values[k][i] = __bfloat162float(staged[index]);
      sum += values[k][i] * values[k][i];
    }
    sum = warp_sum(sum);
    const int lane = tid % kWarpSize;
    const int warp = tid / kWarpSize;
    if (lane == 0) partials[warp + k * (kBlockThreads / kWarpSize)] = sum;
  }
  __syncthreads();
  if (tid < kWarpSize) {
    float total = partials[tid];
    total = warp_sum(total);
    if (tid == 0) partials[0] = total;
  }
  __syncthreads();
  const float scale = rsqrtf(partials[0] / static_cast<float>(width) + epsilon);
#pragma unroll
  for (int k = 0; k < kSlots; ++k) {
    const int slot_thread = tid + k * kBlockThreads;
#pragma unroll
    for (int i = 0; i < 5; ++i) {
      const int index = slot_thread + i * 1024;
      staged[index] = __float2bfloat16(
          values[k][i] * scale * (1.0f + __bfloat162float(wshare[index])));
    }
  }
  __syncthreads();
  const uint4* staged_vec = reinterpret_cast<const uint4*>(staged);
  uint4* normalized_vec =
      normalized != nullptr ? reinterpret_cast<uint4*>(normalized + base) : nullptr;
  for (int vector = tid; vector < vectors; vector += kBlockThreads) {
    const uint4 packed_input = staged_vec[vector];
    if (normalized_vec != nullptr) normalized_vec[vector] = packed_input;
    const auto* elements = reinterpret_cast<const __nv_bfloat16*>(&packed_input);
    uint2 packed_output;
    auto* pairs = reinterpret_cast<uint16_t*>(&packed_output);
#pragma unroll
    for (int offset = 0; offset < 4; ++offset) {
      pairs[offset] = __nv_cvt_float2_to_fp8x2(
          make_float2(__bfloat162float(elements[2 * offset]) * inverse_scale,
                      __bfloat162float(elements[2 * offset + 1]) * inverse_scale),
          __NV_SATFINITE, __NV_E4M3);
    }
    fp8_output[(long long)row * vectors + vector] = packed_output;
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
  if (width == 5120 &&
      reinterpret_cast<uintptr_t>(input) % 16 == 0 &&
      reinterpret_cast<uintptr_t>(weight) % 16 == 0 &&
      reinterpret_cast<uintptr_t>(hidden_out) % 16 == 0 &&
      (residual == nullptr ||
       reinterpret_cast<uintptr_t>(residual) % 16 == 0) &&
      (normalized_out == nullptr ||
       reinterpret_cast<uintptr_t>(normalized_out) % 16 == 0) &&
      reinterpret_cast<uintptr_t>(quantized_out) % 8 == 0) {
    const size_t shared_bytes =
        2 * (size_t)width * sizeof(__nv_bfloat16) + 32 * sizeof(float);
    if (residual != nullptr) {
      rms_norm_quant_fp8_fixed_kernel<true><<<rows, 256, shared_bytes, stream>>>(
          static_cast<const __nv_bfloat16*>(input),
          static_cast<const __nv_bfloat16*>(residual),
          static_cast<const __nv_bfloat16*>(weight),
          static_cast<__nv_bfloat16*>(hidden_out),
          static_cast<__nv_bfloat16*>(normalized_out),
          static_cast<uint2*>(quantized_out), rows, width, epsilon,
          1.0f / input_scale);
    } else {
      rms_norm_quant_fp8_fixed_kernel<false><<<rows, 256, shared_bytes, stream>>>(
          static_cast<const __nv_bfloat16*>(input), nullptr,
          static_cast<const __nv_bfloat16*>(weight),
          static_cast<__nv_bfloat16*>(hidden_out),
          static_cast<__nv_bfloat16*>(normalized_out),
          static_cast<uint2*>(quantized_out), rows, width, epsilon,
          1.0f / input_scale);
    }
    return cudaGetLastError() == cudaSuccess ? 0 : -2;
  }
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
