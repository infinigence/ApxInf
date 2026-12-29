// Copyright 2026 ApxInf contributors.
// Shared GQA MR attention: register-prefetched 32-key tiles, FP32 split
// softmax, two-component PV, and optional rounded sigmoid epilogue.
#pragma once
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <mma.h>
#include <type_traits>
#include <math_constants.h>
#include "../../include/apxinf_cuda/qwen35_attention_types.h"
#include "../custom/storage_precision.cuh"
namespace apxinf::cuda_new::qwen35_mr {
constexpr int kQHeads=16,kKvHeads=2,kHeadDim=256,kQueriesPerKvHead=8,kThreads=256,kWarps=8;
__device__ float mr_block_sum(float value, float* partial) {
  for (int offset = 16; offset > 0; offset >>= 1) {
    value += __shfl_down_sync(0xffffffffU, value, offset);
  }
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  if (lane == 0) partial[warp] = value;
  __syncthreads();
  if (threadIdx.x == 0) {
    float total = 0.0F;
#pragma unroll
    for (int index = 0; index < kWarps; ++index) total += partial[index];
    partial[0] = total;
  }
  __syncthreads();
  return partial[0];
}

__device__ __forceinline__ void e4m3x4_to_bf16(unsigned int w, uint2& out) {
  // E4M3 bit pattern placed in BF16 fields equals value * 2^-120 (subnormals included).
  const __nv_bfloat162 k = __halves2bfloat162(__ushort_as_bfloat16(0x7b80), __ushort_as_bfloat16(0x7b80));
  unsigned int lo = __byte_perm(w, 0, 0x1404), hi = __byte_perm(w, 0, 0x3424);
  lo = (lo & 0x80008000U) | ((lo & 0x7f007f00U) >> 4);
  hi = (hi & 0x80008000U) | ((hi & 0x7f007f00U) >> 4);
  __nv_bfloat162 a = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&lo), k);
  __nv_bfloat162 b = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&hi), k);
  out.x = *reinterpret_cast<unsigned int*>(&a);
  out.y = *reinterpret_cast<unsigned int*>(&b);
}
constexpr int kMrTile = 32, kMrLd = 264, kMrPld = 40;
template <int kSplit, int kRows, bool kUnitDraft = false, bool kScalarOrder = false> constexpr size_t mr_smem() {
  constexpr int MP = (kRows * 8 + 15) / 16 * 16;
  constexpr size_t qk = kScalarOrder ? 8192 * (MP / 16) : 8192;
  constexpr size_t parts = 2 * MP * kMrPld * 2 > qk ? 2 * MP * kMrPld * 2 : qk;
  return size_t(MP) * kMrLd * 2 + size_t(kMrTile) * kMrLd * 2 + size_t(MP) * (kSplit + 4) * 4 + parts + (kUnitDraft ? 0 : 2 * kSplit * 4) + MP * 4;
}
__device__ __forceinline__ void mr_load(const __nv_fp8_e4m3* base, int first, int count, int kv, uint4* r) {
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    const int c = threadIdx.x + j * 256, t = c >> 4, d = (c & 15) * 16;
    r[j] = t < count ? *reinterpret_cast<const uint4*>(base + (static_cast<int64_t>(first + t) * kKvHeads + kv) * kHeadDim + d)
                     : make_uint4(0, 0, 0, 0);
  }
}
__device__ __forceinline__ void mr_store(__nv_bfloat16* kvs, const uint4* r) {
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    const int c = threadIdx.x + j * 256, t = c >> 4, d = (c & 15) * 16;
    uint2 o[4];
    e4m3x4_to_bf16(r[j].x, o[0]); e4m3x4_to_bf16(r[j].y, o[1]);
    e4m3x4_to_bf16(r[j].z, o[2]); e4m3x4_to_bf16(r[j].w, o[3]);
    uint4* dst = reinterpret_cast<uint4*>(kvs + t * kMrLd + d);
    dst[0] = make_uint4(o[0].x, o[0].y, o[1].x, o[1].y);
    dst[1] = make_uint4(o[2].x, o[2].y, o[3].x, o[3].y);
  }
}
struct Bf16Fp8IO {
  using Scalar = __nv_bfloat16; using Cache = __nv_fp8_e4m3;
  static constexpr int kRegisters = 2;
  static constexpr bool kUnitCache = false, kStableRows = false;
  __device__ static void load(const Cache* p,int first,int n,int kv,uint4* r) { mr_load(p,first,n,kv,r); }
  __device__ static void store(Scalar* p,const uint4* r) { mr_store(p,r); }
};
struct F16IO {
  using Scalar = __half; using Cache = __half;
  static constexpr int kRegisters = 4;
  static constexpr bool kUnitCache = true, kStableRows = true;
  __device__ static void load(const Cache* p,int first,int n,int kv,uint4* r) {
#pragma unroll
    for(int j=0;j<4;++j) {
      int c=threadIdx.x+j*256,t=c>>5,d=(c&31)*8;
      r[j]=t<n ? *reinterpret_cast<const uint4*>(p+(int64_t(first+t)*kKvHeads+kv)*kHeadDim+d) : make_uint4(0,0,0,0);
    }
  }
  __device__ static void store(Scalar* p,const uint4* r) {
#pragma unroll
    for(int j=0;j<4;++j) { int c=threadIdx.x+j*256,t=c>>5,d=(c&31)*8; *reinterpret_cast<uint4*>(p+t*kMrLd+d)=r[j]; }
  }
};
// The decode CTA reads each KV vector once. Give these streaming loads
// lower L2 priority than the split outputs consumed by the reduction.
struct StreamingF16IO : F16IO {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  __device__ static void load(const Cache* p,int first,int n,int kv,uint4* r) {
#pragma unroll
    for(int j=0;j<4;++j) {
      int c=threadIdx.x+j*256,t=c>>5,d=(c&31)*8;
      uint4 v = {};
      if (t < n) {
        const auto* addr = p + (int64_t(first+t)*kKvHeads+kv)*kHeadDim+d;
        unsigned long long policy;
        asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(policy));
        asm("ld.global.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
            : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(addr), "l"(policy));
      }
      r[j] = v;
    }
  }
#endif
};
template <int kSplit, int kRows, bool kUnitDraft = false, class IO = Bf16Fp8IO, bool kScalarOrder = false>
__global__ __launch_bounds__(256) void dynamic_mr_kernel(
    const typename IO::Scalar* __restrict__ query, const typename IO::Cache* __restrict__ key_cache,
    const typename IO::Cache* __restrict__ value_cache, const float* __restrict__ key_scales,
    const float* __restrict__ value_scales, float* __restrict__ partial_max,
    float* __restrict__ partial_sum, float* __restrict__ partial_output,
    int valid_tokens, int max_splits, const int32_t* decode_meta = nullptr) {
  namespace wmma = nvcuda::wmma;
  using Scalar = typename IO::Scalar;
  using Precision = apxinf::cuda_new::StoragePrecision<Scalar>;
  constexpr int M = kRows * 8, MP = (M + 15) / 16 * 16, MT = MP / 16, NT = kScalarOrder ? 2 : MT * 2, NP = IO::kStableRows ? 2 : 8 / NT;
  constexpr int SLD = kSplit + 4;
  extern __shared__ __align__(128) unsigned char sm[];
  auto* q = reinterpret_cast<Scalar*>(sm);
  auto* kvs = q + MP * kMrLd;
  auto* sc = reinterpret_cast<float*>(kvs + kMrTile * kMrLd);
  auto* pr = reinterpret_cast<Scalar*>(sc + MP * SLD);
  auto* red = reinterpret_cast<float*>(pr);
  constexpr int kQkBytes = kScalarOrder ? 8192 * MT : 8192;
  constexpr int kPartBytes = 2 * MP * kMrPld * 2 > kQkBytes ? 2 * MP * kMrPld * 2 : kQkBytes;
  auto* ks = reinterpret_cast<float*>(reinterpret_cast<unsigned char*>(pr) + kPartBytes);
  auto* vs = ks + kSplit;
  auto* wsc = kUnitDraft ? ks : vs + kSplit;
  if constexpr (IO::kStableRows) {
    if (decode_meta) {
      const int valid = max(1, min(valid_tokens, decode_meta[0]));
      const int start = max(0, min(valid - 1, decode_meta[1]));
      valid_tokens = min(valid, start + kRows);
    }
  }
  // Two adjacent CTAs read the two contiguous KV heads of the same split.
  constexpr bool interleave = std::is_same_v<IO, F16IO> && kRows == 1;
  using Reader = std::conditional_t<interleave, StreamingF16IO, IO>;
  const int linear = blockIdx.y * gridDim.x + blockIdx.x;
  const int split = interleave ? linear / kKvHeads : blockIdx.x;
  const int kv = interleave ? linear % kKvHeads : blockIdx.y;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int begin = split * kSplit;
  const int count = min(kSplit, valid_tokens - begin);
  if (count <= 0) return;
  const int tiles = (count + kMrTile - 1) / kMrTile;
  uint4 reg[IO::kRegisters];
  Reader::load(key_cache, begin, min(kMrTile, count), kv, reg);
  if (interleave && (reinterpret_cast<uintptr_t>(query) & 15u) == 0) {
    const int row = tid >> 5, col = (tid & 31) * 8;
    *reinterpret_cast<uint4*>(q + row * kMrLd + col) =
        *reinterpret_cast<const uint4*>(query + (kv * 8 + row) * kHeadDim + col);
    *reinterpret_cast<uint4*>(q + (row + 8) * kMrLd + col) = {};
  } else {
    for (int i = tid; i < MP * kHeadDim; i += 256) {
      const int m = i >> 8, d = i & 255, r = m >> 3, h = m & 7;
      q[m * kMrLd + d] = m < M ? query[(r * kQHeads + kv * kQueriesPerKvHead + h) * kHeadDim + d] : Precision::round(0.0F);
    }
  }
  if constexpr (!kUnitDraft) {
    for (int i = tid; i < kSplit; i += 256) {
      const int64_t row = static_cast<int64_t>(begin + i) * kKvHeads + kv;
      ks[i] = i < count ? key_scales[row] : 0.0F;
      vs[i] = i < count ? value_scales[row] : 0.0F;
    }
  }
  // Expose the full split to the scheduler while keeping the tail masked.
  constexpr int kTileUnroll = interleave ? kSplit / kMrTile : 1;
#pragma unroll kTileUnroll
  for (int tile = 0; tile < tiles; ++tile) {
    const int t0 = tile * kMrTile;
    IO::store(kvs, reg);
    if (tile + 1 < tiles) Reader::load(key_cache, begin + t0 + kMrTile, min(kMrTile, count - t0 - kMrTile), kv, reg);
    else Reader::load(value_cache, begin, min(kMrTile, count), kv, reg);
    __syncthreads();
    if constexpr (kScalarOrder) {
      // Keep scalar's four K partitions for every independent query tile.
      const int nt = warp % 2, kp = warp / 2;
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        wmma::fragment<wmma::matrix_a, 16, 16, 16, Scalar, wmma::row_major> a;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, Scalar, wmma::col_major> b;
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> c;
        wmma::fill_fragment(c, 0.0F);
#pragma unroll
        for (int d = kp * 64; d < (kp + 1) * 64; d += 16) {
          wmma::load_matrix_sync(a, q + mt * 16 * kMrLd + d, kMrLd);
          wmma::load_matrix_sync(b, kvs + nt * 16 * kMrLd + d, kMrLd);
          wmma::mma_sync(c, a, b, c);
        }
        wmma::store_matrix_sync(red + (mt * 8 + warp) * 256, c, 16, wmma::mem_row_major);
      }
    } else if (warp < NT * NP) {
      const int ot = warp % NT, kp = warp / NT, mt = ot >> 1, nt = ot & 1;
      wmma::fragment<wmma::matrix_a, 16, 16, 16, Scalar, wmma::row_major> a;
      wmma::fragment<wmma::matrix_b, 16, 16, 16, Scalar, wmma::col_major> b;
      wmma::fragment<wmma::accumulator, 16, 16, 16, float> c;
      wmma::fill_fragment(c, 0.0F);
#pragma unroll
      for (int d = kp * (kHeadDim / NP); d < (kp + 1) * (kHeadDim / NP); d += 16) {
        wmma::load_matrix_sync(a, q + mt * 16 * kMrLd + d, kMrLd);
        wmma::load_matrix_sync(b, kvs + nt * 16 * kMrLd + d, kMrLd);
        wmma::mma_sync(c, a, b, c);
      }
      wmma::store_matrix_sync(red + warp * 256, c, 16, wmma::mem_row_major);
    }
    __syncthreads();
    for (int e = tid; e < MP * kMrTile; e += 256) {
      const int m = e >> 5, tok = e & 31, ot = (m >> 4) * 2 + (tok >> 4), idx = (m & 15) * 16 + (tok & 15);
      float s = 0.0F;
#pragma unroll
      for (int kp = 0; kp < NP; ++kp) {
        if constexpr (kScalarOrder) {
          s += red[((m >> 4) * 8 + kp * 2 + (tok >> 4)) * 256 + idx];
        } else {
          s += red[(kp * NT + ot) * 256 + idx];
        }
      }
      sc[m * SLD + t0 + tok] = (kUnitDraft ? s : s * ks[t0 + tok]) * 0.0625F;
    }
  }
  __syncthreads();
  for (int m = warp; m < M; m += 8) {
    const int r = m >> 3, h = m & 7;
    const int lim = min(valid_tokens - kRows + 1 + r - begin, kSplit);
    float mx = -CUDART_INF_F;
    for (int j = lane; j < lim; j += 32) mx = fmaxf(mx, sc[m * SLD + j]);
#pragma unroll
    for (int delta = 16; delta > 0; delta >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffU, mx, delta));
    float sum = 0.0F, wm = 0.0F;
    for (int j = lane; j < tiles * kMrTile; j += 32) {
      const float p = j < lim ? __expf(sc[m * SLD + j] - mx) : 0.0F;
      const float w = kUnitDraft ? p : p * vs[j];
      sum += p;
      wm = fmaxf(wm, w);
      sc[m * SLD + j] = w;
    }
#pragma unroll
    for (int delta = 16; delta > 0; delta >>= 1) {
      sum += __shfl_xor_sync(0xffffffffU, sum, delta);
      wm = fmaxf(wm, __shfl_xor_sync(0xffffffffU, wm, delta));
    }
    // Tensor cores flush BF16 subnormals: keep PV weights in [0,1] per row and
    // restore the magnitude in FP32 when the split result is written.
    wm = wm > 0.0F ? wm : 1.0F;
    const float inv = 1.0F / wm;
    const bool use_inv = isfinite(inv);
    for (int j = lane; j < tiles * kMrTile; j += 32) {
      const float w = sc[m * SLD + j];
      sc[m * SLD + j] = use_inv ? w * inv : w / wm;
    }
    if (lane == 0) {
      const int64_t pi = static_cast<int64_t>(r * kQHeads + kv * kQueriesPerKvHead + h) * max_splits + split;
      partial_max[pi] = mx;
      partial_sum[pi] = sum;
      wsc[m] = wm;
    }
  }
  wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[MT][2];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) { wmma::fill_fragment(acc[mt][0], 0.0F); wmma::fill_fragment(acc[mt][1], 0.0F); }
#pragma unroll kTileUnroll
  for (int tile = 0; tile < tiles; ++tile) {
    const int t0 = tile * kMrTile;
    __syncthreads();
    IO::store(kvs, reg);
    if (tile + 1 < tiles) Reader::load(value_cache, begin + t0 + kMrTile, min(kMrTile, count - t0 - kMrTile), kv, reg);
    for (int e = tid; e < MP * kMrTile; e += 256) {
      const int m = e >> 5, t = e & 31;
      const float w = m < M ? sc[m * SLD + t0 + t] : 0.0F;
      const Scalar hi = Precision::round(w);
      const float r1 = w - Precision::load(hi);
      const Scalar mid = Precision::round(r1);
      pr[m * kMrPld + t] = hi;
      pr[MP * kMrPld + m * kMrPld + t] = mid;
    }
    __syncthreads();
    wmma::fragment<wmma::matrix_a, 16, 16, 16, Scalar, wmma::row_major> a;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, Scalar, wmma::row_major> b;
#pragma unroll
    for (int ts = 0; ts < kMrTile; ts += 16) {
#pragma unroll
      for (int n = 0; n < 2; ++n) {
        wmma::load_matrix_sync(b, kvs + ts * kMrLd + warp * 32 + n * 16, kMrLd);
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
          for (int part = 0; part < 2; ++part) {
            wmma::load_matrix_sync(a, pr + part * MP * kMrPld + mt * 16 * kMrPld + ts, kMrPld);
            wmma::mma_sync(acc[mt][n], a, b, acc[mt][n]);
          }
        }
      }
    }
  }
  __syncthreads();
  auto* out = reinterpret_cast<float*>(kvs);
#pragma unroll
  for (int mt = 0; mt < MT; ++mt)
#pragma unroll
    for (int n = 0; n < 2; ++n)
      wmma::store_matrix_sync(out + mt * 16 * kHeadDim + warp * 32 + n * 16, acc[mt][n], kHeadDim, wmma::mem_row_major);
  __syncthreads();
  for (int e = tid; e < M * kHeadDim; e += 256) {
    const int m = e >> 8, d = e & 255, r = m >> 3, h = m & 7;
    const int64_t pi = static_cast<int64_t>(r * kQHeads + kv * kQueriesPerKvHead + h) * max_splits + split;
    float* dst = partial_output + pi * kHeadDim + d;
    float value = out[e] * wsc[m];
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    if constexpr (interleave) {
      // Split scratch is consumed immediately, and reused by the next layer.
      unsigned long long policy;
      asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(policy));
      asm volatile("st.global.L2::cache_hint.f32 [%0], %1, %2;"
          :: "l"(dst), "f"(value), "l"(policy) : "memory");
    } else
#endif
    *dst = value;
  }
}

template <bool kUnitDraft = false, class Scalar = __nv_bfloat16>
__global__ void dynamic_decode_reduce_kernel(
    const float* __restrict__ partial_max,
    const float* __restrict__ partial_sum,
    const float* __restrict__ partial_output,
    const Scalar* __restrict__ gate,
    Scalar* __restrict__ output, int num_splits, int max_splits,
    const int32_t* decode_meta = nullptr, int split_tokens = 128, int capacity = 0) {
  using Precision = apxinf::cuda_new::StoragePrecision<Scalar>;
  if (decode_meta) {
    const int valid = max(1, min(capacity, decode_meta[0]));
    const int start = max(0, min(valid - 1, decode_meta[1]));
    num_splits = (min(valid, start + int(gridDim.x) / kQHeads) + split_tokens - 1) / split_tokens;
  }
  const int query_head = blockIdx.x;
  const int dim = threadIdx.x;
  if (dim >= kHeadDim) return;
  __shared__ float partial[kWarps];
  __shared__ float weights[kThreads];
  const int64_t base = static_cast<int64_t>(query_head) * max_splits;
  if constexpr (std::is_same_v<Scalar, __half> && !kUnitDraft) {
    // A single chunk needs no inter-chunk synchronization. Replicate the
    // eight-term final reductions to avoid serializing the CTA on lane 0.
    if (num_splits <= kThreads) {
      __shared__ float warp_sums[kWarps];
      const float score = dim < num_splits ? partial_max[base + dim] : -CUDART_INF_F;
      const float mass = dim < num_splits ? partial_sum[base + dim] : 0.0F;
      float mx = score;
#pragma unroll
      for (int delta = 16; delta; delta >>= 1)
        mx = fmaxf(mx, __shfl_down_sync(0xffffffffU, mx, delta));
      if ((dim & 31) == 0) partial[dim >> 5] = mx;
      __syncthreads();
      mx = -CUDART_INF_F;
#pragma unroll
      for (int i = 0; i < kWarps; ++i) mx = fmaxf(mx, partial[i]);
      const float weight = dim < num_splits ? __expf(score - mx) : 0.0F;
      weights[dim] = weight;
      float subtotal = mass * weight;
#pragma unroll
      for (int delta = 16; delta; delta >>= 1)
        subtotal += __shfl_down_sync(0xffffffffU, subtotal, delta);
      if ((dim & 31) == 0) warp_sums[dim >> 5] = subtotal;
      __syncthreads();
      float denominator = 0.0F;
#pragma unroll
      for (int i = 0; i < kWarps; ++i) denominator += warp_sums[i];
      float value = 0.0F;
#pragma unroll 16
      for (int split = 0; split < num_splits; ++split)
        value += partial_output[(base + split) * kHeadDim + dim] * weights[split];
      const int index = query_head * kHeadDim + dim;
      const Scalar attention = Precision::round(value / denominator);
      output[index] = gate == nullptr ? attention : Precision::round(
          Precision::load(attention) / (1.0F + __expf(-Precision::load(gate[index]))));
      return;
    }
  }
  float maximum = -CUDART_INF_F;
  for (int split = dim; split < num_splits; split += kThreads) {
    maximum = fmaxf(maximum, partial_max[base + split]);
  }
  // Unlike absmax reduction, attention scores can all be negative.
  for (int delta = 16; delta > 0; delta >>= 1) {
    maximum = fmaxf(maximum, __shfl_down_sync(0xffffffffU, maximum, delta));
  }
  if ((dim & 31) == 0) partial[dim >> 5] = maximum;
  __syncthreads();
  if (dim == 0) {
    float m = -CUDART_INF_F;
#pragma unroll
    for (int i = 0; i < kWarps; ++i) m = fmaxf(m, partial[i]);
    partial[0] = m;
  }
  __syncthreads();
  const float global_max = partial[0];
  __syncthreads();
  float sum = 0.0F;
  float value = 0.0F;
  // Compute each split weight once for all 256 output dimensions. Chunking
  // keeps shared memory bounded even for contexts with >256 splits.
  for (int first = 0; first < num_splits; first += kThreads) {
    const int count = min(kThreads, num_splits - first);
    if (dim < count) {
      const int64_t index = base + first + dim;
      const float weight = __expf(partial_max[index] - global_max);
      weights[dim] = weight;
      sum += partial_sum[index] * weight;
    }
    __syncthreads();
    // Issue independent partial loads ahead of the ordered FP32 accumulation.
    constexpr int kUnroll = std::is_same_v<Scalar, __half> ? 16 : 0;
#pragma unroll kUnroll
    for (int split = 0; split < count; ++split) {
      value += partial_output[(base + first + split) * kHeadDim + dim] * weights[split];
    }
    __syncthreads();
  }
  const float denominator = mr_block_sum(sum, partial);
  const int index = query_head * kHeadDim + dim;
  if constexpr (kUnitDraft) {
    // Static FP8 attention applies the gate before its single BF16 rounding.
    const float sigmoid = 1.0F / (1.0F + __expf(-Precision::load(gate[index])));
    output[index] = Precision::round((value / denominator) * sigmoid);
  } else {
    // Preserve the decomposed path's BF16 attention rounding before the gate.
    const Scalar attention = Precision::round(value / denominator);
    output[index] = gate == nullptr ? attention : Precision::round(
        Precision::load(attention) / (1.0F + __expf(-Precision::load(gate[index]))));
  }
}


}
