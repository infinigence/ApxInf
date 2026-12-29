// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cuda_bf16.h>

namespace uf {
struct alignas(8) Quad {
  __nv_bfloat16 x[4];
};

// Each combine joins equal-size Welford groups. Match the four-wide BF16
// reduction tree of the affine LayerNorm in the original merger and VL head.
__device__ __forceinline__ float2 combine(float2 a, float2 b, float factor) {
  float d = a.x - b.x;
  return make_float2((a.x + b.x) * 0.5f, a.y + b.y + d * d * factor);
}

template <int D>
__global__ void affine_norm(const Quad* x, const Quad* scale, const Quad* bias, Quad* y) {
  constexpr int groups = D / 512;
  int lane = threadIdx.x % 32;
  int row = blockIdx.x * (D / 4);
  float2 stats{0, 0};
  Quad data[groups];
#pragma unroll
  for (int i = 0; i < groups; ++i) {
    data[i] = x[row + i * 128 + threadIdx.x];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float z = float(data[i].x[j]), diff = z - stats.x;
      stats.x += diff * (1.f / (i * 4 + j + 1));
      stats.y += diff * (z - stats.x);
    }
  }
#pragma unroll
  for (int i = 16; i; i /= 2) {
    float2 right = {__shfl_down_sync(0xffffffff, stats.x, i),
                    __shfl_down_sync(0xffffffff, stats.y, i)};
    stats = combine(stats, right, float(groups * 32) / i);
  }
  __shared__ float2 sums[4];
  if (lane == 0) sums[threadIdx.x / 32] = stats;
  __syncthreads();
  if (lane < 2) stats = combine(sums[lane], sums[lane + 2], groups * 64.f);
#pragma unroll
  for (int i = 1; i; i /= 2) {
    float2 right = {__shfl_down_sync(0xffffffff, stats.x, i),
                    __shfl_down_sync(0xffffffff, stats.y, i)};
    stats = combine(stats, right, float(D / 4) / i);
  }
  float mean = __shfl_sync(0xffffffff, stats.x, 0);
  float inv = rsqrtf(__shfl_sync(0xffffffff, stats.y, 0) / D + (D == 4096 ? 1.e-6f : 1.e-5f));
#pragma unroll
  for (int i = 0; i < groups; ++i) {
    int p = i * 128 + threadIdx.x;
    Quad w = scale[p], b = bias[p];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float centered = float(data[i].x[j]) - mean;
      data[i].x[j] = __float2bfloat16(centered * inv * float(w.x[j]) + float(b.x[j]));
    }
    y[row + p] = data[i];
  }
}
}  // namespace uf
