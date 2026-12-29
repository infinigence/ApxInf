// SPDX-License-Identifier: Apache-2.0
// Adapted from UltraFast Embodied. See VENDOR.md for changes.
// 256-channel orthogonal rotation and per-row INT8 requantization.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
namespace uf::ipref {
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
__device__ __forceinline__ void hint(const char* w, int offset, int p) {
  int t = threadIdx.x;
  if (t < p) asm volatile("prefetch.global.L2 [%0];" ::"l"(w + size_t(offset + t) * 128));
}
template <int Type, int LEN, int Policy>
__global__ void rotate_rows(const Word* __restrict__ x, const Word* __restrict__ weight,
                            const float4* __restrict__ inv, Bytes* __restrict__ out,
                            float* __restrict__ scale, const char* w, int p, int M) {
  constexpr int T = Type == 3 ? 1024 : (Type == 2 ? 768 : 256);
  int t = threadIdx.x, m = blockIdx.x;
  if constexpr (Policy == 2) {
    if (m >= M) {
      hint(w, (m - M) * 128, 128);
      return;
    }
  }
  Word in = x[m * T * (Type == 2 ? 2 : 1) + t];
  Word ext;
  if constexpr (Type == 0) ext = weight[t];
  if constexpr (Type == 2) ext = x[(2 * m + 1) * T + t];
  float4 a = inv[2 * t], b = inv[2 * t + 1];
  if constexpr (Policy == 0) hint(w, m * p, p);
  float mult[] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
  float z[8];
  __shared__ float tmp[2][32];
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
  for (int i = 0; i < 8; i++) z[i] = mult[i] * float(in.v[i]);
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
  for (int h = 1; h < LEN / 8; h *= 2) {
#pragma unroll
    for (int i = 0; i < 8; i++) {
      float q = __shfl_xor_sync(0xffffffff, z[i], h);
      z[i] = q + ((t & h) ? -z[i] : z[i]);
    }
  }
  if constexpr (Policy == 1) hint(w, m * p, p);
  float mx = 0;
#pragma unroll
  for (int i = 0; i < 8; i++) {
    mx = fmaxf(mx, fabsf(z[i]));
  }
  mx = fmaxf(reduce<true, T / 32>(mx, tmp[1]), 1.e-12f);
  float s = 127.f / mx;
  if (t == 0) scale[m] = mx * (1.f / ((LEN == 256 ? 16.f : 8.f) * 127));
  Bytes q;
#pragma unroll
  for (int i = 0; i < 8; i++) q.v[i] = __float2int_rn(z[i] * s);
  out[m * T + t] = q;
}

inline void smpref(cudaStream_t s, const Word* x, const Word* v, const float4* inv, Bytes* y,
                   float* scale, int L, int type, const char* w, int p, int policy) {
#define MODE(M, T, H)           \
  if (type == M && policy == H) \
    rotate_rows<M, 256, H><<<L + (H == 2 ? p : 0), T, 0, s>>>(x, v, inv, y, scale, w, p, L);
#define PF(M, T) MODE(M, T, 0) MODE(M, T, 1) MODE(M, T, 2)
  PF(0, 256)
  PF(1, 256)
  PF(2, 768)
}

#undef MODE
#undef PF
}  // namespace uf::ipref
