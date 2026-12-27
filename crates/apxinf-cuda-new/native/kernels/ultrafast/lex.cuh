// SPDX-License-Identifier: Apache-2.0
// Adapted from UltraFast Embodied. See VENDOR.md for changes.
// 64-channel orthogonal rotation and per-row INT8 requantization.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
namespace uf::lex {
using bf = __nv_bfloat16;
struct alignas(16) Word {
  bf v[8];
};
struct alignas(8) Bytes {
  signed char v[8];
};
template <bool MAX, int WARPS>
__device__ float reduce(float v, float* tmp) {
#pragma unroll
  for (int i = 16; i; i /= 2) {
    float a = __shfl_xor_sync(0xffffffff, v, i);
    v = MAX ? fmaxf(v, a) : v + a;
  }
  int lane = threadIdx.x % 32;
  if (!lane) tmp[threadIdx.x / 32] = v;
  __syncthreads();
  v = lane < WARPS ? tmp[lane] : 0.f;
#pragma unroll
  for (int i = (WARPS > 16 ? 16 : 4); i; i /= 2) {
    float a = __shfl_xor_sync(0xffffffff, v, i);
    v = MAX ? fmaxf(v, a) : v + a;
  }
  return __shfl_sync(0xffffffff, v, 0);
}
__device__ __forceinline__ float2 layernorm(float2 x) {
  __shared__ float2 sums[8];
#pragma unroll
  for (int j = 16; j; j >>= 1) {
    float b = __shfl_down_sync(0xffffffff, x.x, j);
    float q = __shfl_down_sync(0xffffffff, x.y, j);
    float d = x.x - b;
    x.x = (x.x + b) * .5f;
    x.y = fmaf(d * d, 128.f / j, x.y + q);
  }
  int l = threadIdx.x % 32;
  if (l == 0) sums[threadIdx.x / 32] = x;
  __syncthreads();
  if (l < 4) x = sums[l];
#pragma unroll
  for (int j = 2; j; j >>= 1) {
    float b = __shfl_down_sync(0xffffffff, x.x, j);
    float q = __shfl_down_sync(0xffffffff, x.y, j);
    float d = x.x - b;
    x.x = (x.x + b) * .5f;
    x.y = fmaf(d * d, 512.f / j, x.y + q);
  }
  return make_float2(__shfl_sync(0xffffffff, x.x, 0),
                     rsqrtf(__shfl_sync(0xffffffff, x.y, 0) * (1.f / 2048.f) + 1.e-5f));
}
struct alignas(8) V4 {
  bf v[4];
};
template <int Type>
__global__ void rotate_rows(const Word* __restrict__ x, const Word* __restrict__ weight,
                            const float4* __restrict__ inv, Bytes* __restrict__ out,
                            float* __restrict__ scale, const Word* bias, const bf* lut,
                            const char* W, int P) {
  constexpr int T = Type == 3 ? 1024 : (Type == 2 ? 768 : 256);
  int t = threadIdx.x, m = blockIdx.x;
  Word in = x[m * T * (Type == 2 ? 2 : 1) + t];
  Word ext;
  if constexpr (Type == 0) ext = weight[t];
  if constexpr (Type == 2) ext = x[(2 * m + 1) * T + t];
  float4 a = inv[2 * t], b = inv[2 * t + 1];
  if (t < P) asm volatile("prefetch.global.L2 [%0];" ::"l"(W + (m * P + t) * 128));
  float mult[] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
  float z[8];
  __shared__ float tmp[2][32];
  if constexpr (Type == 4) {
    Word wg = weight[t], wb = bias[t];
    float2 stat = {0.f, 0.f};
    if (t < 128) {
#pragma unroll
      for (int k = 0; k < 4; k++) {
        V4 val = ((const V4*)x)[m * 512 + t + k * 128];
#pragma unroll
        for (int j = 0; j < 4; j++) {
          float u = float(val.v[j]);
          float d = u - stat.x;
          stat.x = fmaf(d, 1.f / float(4 * k + j + 1), stat.x);
          stat.y = fmaf(d, u - stat.x, stat.y);
        }
      }
    }
    float2 pair = layernorm(stat);
#pragma unroll
    for (int j = 0; j < 8; j++) {
      float x = (float(in.v[j]) - pair.x) * pair.y;
      in.v[j] = bf(fmaf(x, float(wg.v[j]), float(wb.v[j])));
    }
  }
  if constexpr (Type == 3) {
#pragma unroll
    for (int j = 0; j < 8; j++) in.v[j] = lut[__bfloat16_as_ushort(in.v[j])];
  }
  if constexpr (Type == 0) {
    float ss = 0;
#pragma unroll
    for (int i = 0; i < 8; i++) {
      float v = float(in.v[i]);
      ss = fmaf(v, v, ss);
    }
    float r = rsqrtf(reduce<false, T / 32>(ss, tmp[0]) * (1.f / 2048) + 1.e-6f);
#pragma unroll
    for (int i = 0; i < 8; i++) in.v[i] = bf(float(in.v[i]) * r) * ext.v[i];
  }
  if constexpr (Type == 2) {
#pragma unroll
    for (int i = 0; i < 8; i++) {
      float v = float(in.v[i]);
      in.v[i] = bf(v / (1.f + __expf(-v))) * ext.v[i];
    }
  }
#pragma unroll
  for (int i = 0; i < 8; i++) z[i] = float(bf(mult[i] * float(in.v[i])));
#pragma unroll
  for (int h = 1; h < 8; h *= 2) {
#pragma unroll
    for (int i = 0; i < 8; i++)
      if (!(i & h)) {
        float a = z[i], b = z[i + h];
        z[i] = a + b;
        z[i + h] = a - b;
      }
  }
#pragma unroll
  for (int h = 1; h < 8; h *= 2) {
#pragma unroll
    for (int i = 0; i < 8; i++) {
      float q = __shfl_xor_sync(0xffffffff, z[i], h);
      z[i] = q + ((t & h) ? -z[i] : z[i]);
    }
  }
  float mx = 0;
#pragma unroll
  for (int i = 0; i < 8; i++) {
    z[i] = float(bf(z[i]));
    mx = fmaxf(mx, fabsf(z[i]));
  }
  mx = fmaxf(reduce<true, T / 32>(mx, tmp[1]), 1.e-12f);
  float s = 127.f / mx;
  if (t == 0) scale[m] = mx * (1.f / (8 * 127));
  Bytes q;
#pragma unroll
  for (int i = 0; i < 8; i++) q.v[i] = __float2int_rn(z[i] * s);
  out[m * T + t] = q;
}

inline void layers(cudaStream_t s, const Word* x, const Word* v, const float4* inv, Bytes* y,
                   float* scale, int L, int type, const Word* b, const bf* lut, const char* w,
                   int p) {
#define MODE(M, T) \
  if (type == M) rotate_rows<M><<<L, T, 0, s>>>(x, v, inv, y, scale, b, lut, w, p);
  MODE(4, 256)
  MODE(1, 256)
  MODE(3, 1024)
}

#undef MODE
#undef PF
}  // namespace uf::lex
