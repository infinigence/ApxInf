// Whisper decode cross-attention over a cached encoder K/V.
//
// One query row per head. The KV axis is split across eight CTAs per head;
// each CTA keeps an online-softmax partial over its slice and writes
// (m, l, acc) to scratch, and a second launch folds the eight partials in a
// fixed order. No atomics, so a launch is a pure function of its inputs.

#include <apxinf_cuda/whisper_frontend.h>
#include <apxinf_cuda/whisper_shape.h>

#include "../../framework/runtime_internal.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace {

constexpr int kHeads = APXINF_WHISPER_HEADS;
constexpr int kHeadDim = APXINF_WHISPER_HEAD_DIM;
constexpr int kSplits = APXINF_WHISPER_CROSS_SPLITS;
static_assert(kHeads * kHeadDim == APXINF_WHISPER_D_MODEL,
              "cross-attn geometry must match d_model");
static_assert(kSplits > 0 && kHeads * kHeadDim * kSplits * 4 <= 64 * 1024,
              "cross-attn partial scratch must fit in shared memory");
constexpr int kThreads = 128;
constexpr int kWarps = kThreads / 32;

template <bool Reorder>
__device__ __forceinline__ const __half2* kv_pair(const __half* base,
                                                  int row, int head, int lane,
                                                  int kv_tokens) {
  const int64_t row_index =
      Reorder ? (static_cast<int64_t>(head) * kv_tokens + row) * (kHeadDim / 2)
              : (static_cast<int64_t>(row) * kHeads + head) * (kHeadDim / 2);
  return reinterpret_cast<const __half2*>(base) + row_index + lane;
}

__device__ __forceinline__ float warp_sum(float value) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    value += __shfl_xor_sync(0xffffffffu, value, offset);
  }
  return value;
}

template <bool Reorder>
__global__ __launch_bounds__(kThreads) void cross_attn_decode_kernel(
    const __half* __restrict__ q, const __half* __restrict__ k,
    const __half* __restrict__ v, float* __restrict__ acc_partial,
    float* __restrict__ ml_partial, int kv_tokens) {
  const int split = blockIdx.x;
  const int head = blockIdx.y;
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;

  if (threadIdx.x < kHeadDim) {
    acc_partial[(split * kHeads + head) * kHeadDim + threadIdx.x] = 0.0f;
  }
  if (threadIdx.x == 0) {
    float* slot = ml_partial + (split * kHeads + head) * 2;
    slot[0] = -INFINITY;
    slot[1] = 0.0f;
  }

  const int chunk = (kv_tokens + kSplits - 1) / kSplits;
  const int start = split * chunk;
  const int end = start + chunk < kv_tokens ? start + chunk : kv_tokens;

  // The query pair stays in registers for the whole slice.
  const float2 qf = __half22float2(__ldg(
      reinterpret_cast<const __half2*>(q) + head * (kHeadDim / 2) + lane));

  float m = -INFINITY;
  float l = 0.0f;
  float2 acc = make_float2(0.0f, 0.0f);

  // Two-row rolling register prefetch: the next row's K/V loads are issued
  // before the current row's softmax update consumes them.
  __half2 k_cur = __float2half2_rn(0.0f);
  __half2 v_cur = __float2half2_rn(0.0f);
  __half2 k_next = __float2half2_rn(0.0f);
  __half2 v_next = __float2half2_rn(0.0f);
  int row = start + warp;
  if (row < end) {
    k_cur = __ldg(kv_pair<Reorder>(k, row, head, lane, kv_tokens));
    v_cur = __ldg(kv_pair<Reorder>(v, row, head, lane, kv_tokens));
  }
  for (; row < end; row += kWarps) {
    const int next = row + kWarps;
    if (next < end) {
      k_next = __ldg(kv_pair<Reorder>(k, next, head, lane, kv_tokens));
      v_next = __ldg(kv_pair<Reorder>(v, next, head, lane, kv_tokens));
    }
    const float2 kf = __half22float2(k_cur);
    const float score = warp_sum(qf.x * kf.x + qf.y * kf.y);
    const float m_new = fmaxf(m, score);
    const float correction = __expf(m - m_new);
    const float weight = __expf(score - m_new);
    l = l * correction + weight;
    const float2 vf = __half22float2(v_cur);
    acc.x = acc.x * correction + weight * vf.x;
    acc.y = acc.y * correction + weight * vf.y;
    m = m_new;
    k_cur = k_next;
    v_cur = v_next;
  }

  __shared__ float warp_m[kWarps];
  __shared__ float warp_l[kWarps];
  __shared__ float warp_acc[kWarps][kHeadDim];
  warp_m[warp] = m;
  warp_l[warp] = l;
  warp_acc[warp][2 * lane] = acc.x;
  warp_acc[warp][2 * lane + 1] = acc.y;
  __syncthreads();

  if (warp != 0) return;
  float merged_m = warp_m[0];
#pragma unroll
  for (int w = 1; w < kWarps; ++w) {
    merged_m = fmaxf(merged_m, warp_m[w]);
  }
  float merged_l = 0.0f;
  float merged_a0 = 0.0f;
  float merged_a1 = 0.0f;
  if (merged_m != -INFINITY) {
#pragma unroll
    for (int w = 0; w < kWarps; ++w) {
      const float weight = __expf(warp_m[w] - merged_m);
      merged_l += warp_l[w] * weight;
      merged_a0 += warp_acc[w][2 * lane] * weight;
      merged_a1 += warp_acc[w][2 * lane + 1] * weight;
    }
  }
  float* slot = acc_partial + (split * kHeads + head) * kHeadDim + 2 * lane;
  slot[0] = merged_a0;
  slot[1] = merged_a1;
  if (lane == 0) {
    float* ml = ml_partial + (split * kHeads + head) * 2;
    ml[0] = merged_m;
    ml[1] = merged_l;
  }
}

__global__ void cross_attn_reduce_kernel(const float* __restrict__ acc_partial,
                                         const float* __restrict__ ml_partial,
                                         __half* __restrict__ out,
                                         int heads) {
  const int head = blockIdx.x;
  const int dim = threadIdx.x;
  float merged_m = -INFINITY;
  for (int split = 0; split < kSplits; ++split) {
    merged_m = fmaxf(merged_m,
                     ml_partial[(split * heads + head) * 2]);
  }
  float denominator = 0.0f;
  float numerator = 0.0f;
  if (merged_m != -INFINITY) {
    for (int split = 0; split < kSplits; ++split) {
      const float weight =
          __expf(ml_partial[(split * heads + head) * 2] - merged_m);
      denominator += ml_partial[(split * heads + head) * 2 + 1] * weight;
      numerator +=
          acc_partial[(split * heads + head) * kHeadDim + dim] * weight;
    }
  }
  const float value =
      denominator > 0.0f ? numerator / denominator : 0.0f;
  out[head * kHeadDim + dim] = __float2half_rn(value);
}

__global__ void cross_attn_reorder_kernel(const uint4* __restrict__ src,
                                          uint4* __restrict__ dst,
                                          int64_t kv_tokens, int64_t octs) {
  const int64_t octs_per_row = kHeadDim / 8;
  const int64_t per_head = kv_tokens * octs_per_row;
  const int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < octs; i += stride) {
    const int64_t head = i / per_head;
    const int64_t within = i % per_head;
    const int64_t row = within / octs_per_row;
    const int64_t oct = within % octs_per_row;
    dst[i] = __ldg(src + (row * kHeads + head) * octs_per_row + oct);
  }
}

bool aligned16(const void* pointer) {
  return reinterpret_cast<uintptr_t>(pointer) % 16 == 0;
}

template <bool Reorder>
void launch_decode(cudaStream_t stream, const __half* q, const __half* k,
                   const __half* v, __half* out, float* acc_partial,
                   float* ml_partial, int kv_tokens) {
  cross_attn_decode_kernel<Reorder><<<dim3(kSplits, kHeads), kThreads, 0,
                                      stream>>>(
      q, k, v, acc_partial, ml_partial, kv_tokens);
  cross_attn_reduce_kernel<<<kHeads, kHeadDim, 0, stream>>>(
      acc_partial, ml_partial, out, kHeads);
}

}  // namespace

extern "C" apxinf_status_t apxinf_whisper_cross_attn_decode_launch(
    apxinf_runtime_t runtime, int64_t kv_tokens, int64_t heads, int64_t head_dim,
    const apxinf_whisper_cross_attn_bindings_t* bindings) {
  return apxinf::framework::abi_boundary([&] {
    if (runtime == nullptr || bindings == nullptr) {
      throw apxinf::framework::Failure(APXINF_STATUS_INVALID_ARGUMENT,
                                       "null Whisper cross-attn argument");
    }
    if (heads != kHeads || head_dim != kHeadDim) {
      throw apxinf::framework::Failure(APXINF_STATUS_INVALID_ARGUMENT,
                                       "unsupported Whisper cross-attn shape");
    }
    if (kv_tokens <= 0 || kv_tokens > APXINF_WHISPER_ENC_FRAMES) {
      throw apxinf::framework::Failure(APXINF_STATUS_INVALID_ARGUMENT,
                                       "invalid Whisper cross-attn kv length");
    }
    if (bindings->layout != 0 && bindings->layout != 1) {
      throw apxinf::framework::Failure(APXINF_STATUS_INVALID_ARGUMENT,
                                       "invalid Whisper cross-attn layout");
    }
    if (bindings->q == nullptr || bindings->k == nullptr ||
        bindings->v == nullptr || bindings->out == nullptr ||
        bindings->acc_partial == nullptr || bindings->ml_partial == nullptr) {
      throw apxinf::framework::Failure(APXINF_STATUS_INVALID_ARGUMENT,
                                       "null Whisper cross-attn buffer");
    }
    if (!aligned16(bindings->q) || !aligned16(bindings->k) ||
        !aligned16(bindings->v) || !aligned16(bindings->out) ||
        !aligned16(bindings->acc_partial) || !aligned16(bindings->ml_partial)) {
      throw apxinf::framework::Failure(APXINF_STATUS_INVALID_ARGUMENT,
                                       "misaligned Whisper cross-attn buffer");
    }
    apxinf::framework::check_cuda(cudaSetDevice(runtime->device));
    const auto stream = static_cast<cudaStream_t>(bindings->stream);
    const auto* q = static_cast<const __half*>(bindings->q);
    const auto* k = static_cast<const __half*>(bindings->k);
    const auto* v = static_cast<const __half*>(bindings->v);
    auto* out = static_cast<__half*>(bindings->out);
    auto* acc = static_cast<float*>(bindings->acc_partial);
    auto* ml = static_cast<float*>(bindings->ml_partial);
    if (bindings->layout == 0) {
      launch_decode<false>(stream, q, k, v, out, acc, ml,
                           static_cast<int>(kv_tokens));
    } else {
      launch_decode<true>(stream, q, k, v, out, acc, ml,
                          static_cast<int>(kv_tokens));
    }
    apxinf::framework::check_cuda(cudaGetLastError());
  });
}

extern "C" apxinf_status_t apxinf_whisper_cross_attn_reorder_launch(
    apxinf_runtime_t runtime, int64_t kv_tokens, int64_t heads,
    int64_t head_dim,
    const apxinf_whisper_cross_attn_reorder_bindings_t* bindings) {
  return apxinf::framework::abi_boundary([&] {
    if (runtime == nullptr || bindings == nullptr) {
      throw apxinf::framework::Failure(APXINF_STATUS_INVALID_ARGUMENT,
                                       "null Whisper cross-attn reorder argument");
    }
    if (heads != kHeads || head_dim != kHeadDim) {
      throw apxinf::framework::Failure(APXINF_STATUS_INVALID_ARGUMENT,
                                       "unsupported Whisper cross-attn reorder shape");
    }
    if (kv_tokens <= 0 || kv_tokens > APXINF_WHISPER_ENC_FRAMES) {
      throw apxinf::framework::Failure(APXINF_STATUS_INVALID_ARGUMENT,
                                       "invalid Whisper cross-attn reorder length");
    }
    if (bindings->src == nullptr || bindings->dst == nullptr) {
      throw apxinf::framework::Failure(APXINF_STATUS_INVALID_ARGUMENT,
                                       "null Whisper cross-attn reorder buffer");
    }
    if (!aligned16(bindings->src) || !aligned16(bindings->dst)) {
      throw apxinf::framework::Failure(APXINF_STATUS_INVALID_ARGUMENT,
                                       "misaligned Whisper cross-attn reorder buffer");
    }
    apxinf::framework::check_cuda(cudaSetDevice(runtime->device));
    const auto stream = static_cast<cudaStream_t>(bindings->stream);
    const int64_t octs = kv_tokens * kHeads * (kHeadDim / 8);
    const int blocks =
        static_cast<int>((octs + 255) / 256 < 4096 ? (octs + 255) / 256 : 4096);
    cross_attn_reorder_kernel<<<blocks, 256, 0, stream>>>(
        static_cast<const uint4*>(bindings->src),
        static_cast<uint4*>(bindings->dst), kv_tokens, octs);
    apxinf::framework::check_cuda(cudaGetLastError());
  });
}
