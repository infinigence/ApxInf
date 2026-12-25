#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <stdint.h>

#include "flash_attn/flash.h"

namespace apxinf::cuda_new::cutlass_ops::detail {

__device__ __forceinline__ unsigned load_bf16_pair(const uint16_t* ptr) {
  unsigned word;
  asm("ld.global.u32 %0,[%1];" : "=r"(word) : "l"(ptr));
  return word;
}

__device__ __forceinline__ void short_kv_mma(
    float (&acc)[4], unsigned a0, unsigned a1, unsigned a2, unsigned a3,
    unsigned b0, unsigned b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
      : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// One warp per (batch, head). The launcher binds one query, four keys, 16
// independent heads and a head width of 72. Use the same padded K=96 MMA
// sequence, lane reduction order and BF16 rounding points as the FA2 path.
__global__ void short_kv_bf16(__grid_constant__ const FLASH_NAMESPACE::Flash_fwd_params p) {
  constexpr int kHeadDim = 72;
  const int lane = threadIdx.x % 32;
  const int quad = lane / 4;
  const int sub = lane % 4;
  const int head = blockIdx.z * 4 + threadIdx.x / 32;
  const int batch = blockIdx.y;
  const auto* q = static_cast<const uint16_t*>(p.q_ptr) +
                  batch * p.q_batch_stride + head * p.q_head_stride;
  const auto* k = static_cast<const uint16_t*>(p.k_ptr) +
                  batch * p.k_batch_stride + head * p.k_head_stride;
  const auto* v = static_cast<const uint16_t*>(p.v_ptr) +
                  batch * p.v_batch_stride + head * p.v_head_stride;
  auto* out = static_cast<uint16_t*>(p.o_ptr) +
              batch * p.o_batch_stride + head * p.o_head_stride;

  // Replicate the query across M; the first four N columns hold the keys.
  float scores[4] = {};
#pragma unroll
  for (int base = 0; base < 96; base += 16) {
    const int d = base + 2 * sub;
    unsigned q0 = 0, q1 = 0, k0 = 0, k1 = 0;
    if (d < kHeadDim) {
      q0 = load_bf16_pair(q + d);
      if (quad < 4) k0 = load_bf16_pair(k + quad * p.k_row_stride + d);
    }
    if (d + 8 < kHeadDim) {
      q1 = load_bf16_pair(q + d + 8);
      if (quad < 4) k1 = load_bf16_pair(k + quad * p.k_row_stride + d + 8);
    }
    short_kv_mma(scores, q0, q0, q1, q1, k0, k1);
  }

  float x = sub < 2 ? scores[0] : -CUDART_INF_F;
  float y = sub < 2 ? scores[1] : -CUDART_INF_F;
  float max_score = fmaxf(x, y);
  max_score = fmaxf(max_score, __shfl_xor_sync(0xffffffff, max_score, 2));
  max_score = fmaxf(max_score, __shfl_xor_sync(0xffffffff, max_score, 1));
  const float scaled_max = max_score * p.scale_softmax_log2;
  x = exp2f(x * p.scale_softmax_log2 - scaled_max);
  y = exp2f(y * p.scale_softmax_log2 - scaled_max);
  float sum = x + y;
  sum += __shfl_xor_sync(0xffffffff, sum, 2);
  sum += __shfl_xor_sync(0xffffffff, sum, 1);
  const bool invalid = sum == 0.0f || isnan(sum);
  const float inv = invalid ? 1.0f : 1.0f / sum;
  if (lane == 0) {
    static_cast<float*>(p.softmax_lse_ptr)[batch * p.h + head] =
        invalid ? CUDART_INF_F : max_score * p.scale_softmax + __logf(sum);
  }
  unsigned probability;
  asm("cvt.rn.bf16x2.f32 %0,%2,%1;" : "=r"(probability) : "f"(x), "f"(y));

#pragma unroll
  for (int n = 0; n < kHeadDim; n += 8) {
    unsigned values = 0;
    if (sub < 2) {
      const int d = n + quad;
      values = unsigned(v[(2 * sub) * p.v_row_stride + d]) |
               (unsigned(v[(2 * sub + 1) * p.v_row_stride + d]) << 16);
    }
    float acc[4] = {};
    short_kv_mma(acc, probability, probability, 0, 0, values, 0);
    if (quad == 0) {
      const float a = acc[0] * inv;
      const float b = acc[1] * inv;
      unsigned word;
      asm("cvt.rn.bf16x2.f32 %0,%2,%1;" : "=r"(word) : "f"(a), "f"(b));
      asm volatile("st.global.u32 [%0],%1;" :: "l"(out + n + 2 * sub),
                   "r"(word) : "memory");
    }
  }
}

}  // namespace apxinf::cuda_new::cutlass_ops::detail
