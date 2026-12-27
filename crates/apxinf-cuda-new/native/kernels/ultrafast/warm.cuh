// SPDX-License-Identifier: Apache-2.0
// Adapted from UltraFast Embodied. See VENDOR.md for changes.
// Fixed-width Welford for the 1024-channel vision stream. A thread handles
// two groups of four channels; every combine below joins equally sized groups.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
namespace uf::warm {
using bf = __nv_bfloat16;
struct alignas(8) V4 {
  bf v[4];
};
__device__ __forceinline__ float2 pairwise(float2 a, float2 b, float k) {
  float dx = a.x - b.x;
  return make_float2((a.x + b.x) * 0.5f, (a.y + b.y) + (dx * dx) * k);
}
template <int Target>
__device__ void warm(const char *W, int count, int mode, int stride) {
  int t = threadIdx.x;
  if (t < count) {
    int j = blockIdx.x * count + t;
    if constexpr (Target == 1) j = (j % stride) * 16 + (j / stride);
    if constexpr (Target == 2) j = (j % stride) * 16 + (j / stride);
    if constexpr (Target == 3) j = (j % 512) * 16 + (j / 512) + (mode & 1) * 8192;
    asm volatile("prefetch.global.L2 [%0];" ::"l"(W + j * 128));
  }
}
template <bool Add, int Target, int Pos>
__global__ void ln(const V4 *x, const V4 *skip, const V4 *scale, const V4 *bias, V4 *sum, V4 *out,
                   const char *W, int count, int stride) {
  int t = threadIdx.x, p = blockIdx.x * 256 + t;
  if constexpr (Pos == 0) warm<Target>(W, count, 0, stride);
  V4 v[2], g[2], b[2];
  float2 stat = {0.f, 0.f};
#pragma unroll
  for (int a = 0; a < 2; a++) {
    int off = p + a * 128;
    v[a] = x[off];
    g[a] = scale[t + a * 128];
    b[a] = bias[t + a * 128];
    if constexpr (Add) {
      V4 r = skip[off];
#pragma unroll
      for (int j = 0; j < 4; j++) v[a].v[j] += r.v[j];
      sum[off] = v[a];
    }
#pragma unroll
    for (int j = 0; j < 4; j++) {
      float z = float(v[a].v[j]);
      float d = z - stat.x;
      stat.x = fmaf(d, 1.f / float(a * 4 + j + 1), stat.x);
      stat.y = fmaf(d, z - stat.x, stat.y);
    }
  }
  if constexpr (Pos == 1) warm<Target>(W, count, 0, stride);
#pragma unroll
  for (int k = 16; k; k >>= 1) {
    auto q = make_float2(__shfl_down_sync(0xffffffff, stat.x, k),
                         __shfl_down_sync(0xffffffff, stat.y, k));
    stat = pairwise(stat, q, 64.f / k);
  }
  __shared__ float2 rows[4];
  if ((t & 31) == 0) rows[t / 32] = stat;
  __syncthreads();
  // Each warp reduces the same four aggregates; avoid inter-warp barriers.
  if ((t & 31) < 2) stat = pairwise(rows[t & 1], rows[2 + (t & 1)], 128.f);
#pragma unroll
  for (int k = 1; k; k >>= 1) {
    auto q = make_float2(__shfl_down_sync(0xffffffff, stat.x, k),
                         __shfl_down_sync(0xffffffff, stat.y, k));
    stat = pairwise(stat, q, 256.f / k);
  }
  if constexpr (Pos == 2) warm<Target>(W, count, 0, stride);
  float mu = __shfl_sync(0xffffffff, stat.x, 0);
  float inv = rsqrtf(__shfl_sync(0xffffffff, stat.y, 0) * (1.f / 1024) + 1.e-6f);
#pragma unroll
  for (int a = 0; a < 2; a++) {
#pragma unroll
    for (int j = 0; j < 4; j++)
      v[a].v[j] = bf(fmaf(float(g[a].v[j]), (float(v[a].v[j]) - mu) * inv, float(b[a].v[j])));
    out[p + 128 * a] = v[a];
  }
}

inline void run(cudaStream_t st, const V4 *x, const V4 *skip, const V4 *w, const V4 *b, V4 *sum,
                V4 *out, const char *W) {
  ln<true, 0, 2><<<512, 128, 0, st>>>(x, skip, w, b, sum, out, W, 12, 3072);
}

#undef MODE
#undef PF
}  // namespace uf::warm
