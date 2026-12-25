// Copyright 2026 ApxInf contributors.

#include "gemv.h"

#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace apxinf::cuda_new::gemm {
namespace {
// One warp per output row, four rows per block, 16-byte loads.
//
// The shape of this kernel is set by what the first attempt got wrong. One
// block per row with scalar loads gave each thread ~20 bytes of work over
// 10240 blocks, and launch plus per-element conversion overhead buried the
// memory traffic it was trying to optimize. Here each thread issues 16-byte
// vector loads and carries ~160 bytes, and the block count drops 4x.
//
// The activation is read from global rather than staged in shared: staging
// makes every block re-read the same K bytes, which at N=10240 is 52 MB of
// redundant traffic -- as much as the weights.
//
// Paired conversion (fp8x2 -> half2): one cvt per two elements. Round-00
// ncu had the scalar-convert version at 58% SM; pairing dropped it to 24.5%
// (141.7 vs 153 us). fp8->half is exact and the f32 accumulation order is
// unchanged, so the sum is bit-identical to the scalar version. A second
// accumulator chain (ILP) was tried on top and rejected: 89.38 vs 89.79
// ms/tok end to end -- the kernel is latency-bound on loads, not FMA -- and
// the reordered sum moved generated tokens, breaking the bit-identity gate
// (round-02).
//
// Software prefetch instead: issue the next iteration's two loads before
// converting the current one, so the load latency overlaps the 32 FMAs.
// The values and their accumulation order are untouched -- only the issue
// distance moves -- so this stays bit-identical.
// Decode uses output == residual for the in-place attention/GDN add.
template <bool kResidual>
__global__ void fp8_gemv_kernel(const uint4* __restrict__ weight,
                                const uint4* __restrict__ activation,
                                __nv_bfloat16* output,
                                const __nv_bfloat16* residual,
                                int n, int k_vectors, float alpha) {
  // Eight warps per block, two output rows per warp: the shared activation is
  // loaded and converted once for both rows, and the weight stream is marked
  // evict-first so it does not displace the activation from cache.
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int row0 = (blockIdx.x * (blockDim.x >> 5) + warp) * 2;
  if (row0 >= n) return;
  const int row1 = row0 + 1;
  const bool has1 = row1 < n;

  const uint4* weight0 = weight + (long long)row0 * k_vectors;
  const uint4* weight1 = weight + (long long)row1 * k_vectors;
  float sum0 = 0.0f;
  float sum1 = 0.0f;
  int index = lane;
  uint4 w0 = index < k_vectors ? __ldcs(weight0 + index) : uint4{0, 0, 0, 0};
  uint4 w1 = (has1 && index < k_vectors) ? __ldcs(weight1 + index)
                                         : uint4{0, 0, 0, 0};
  while (index < k_vectors) {
    const int next = index + 32;
    uint4 w0_next{0, 0, 0, 0};
    uint4 w1_next{0, 0, 0, 0};
    if (next < k_vectors) {
      w0_next = __ldcs(weight0 + next);
      if (has1) w1_next = __ldcs(weight1 + next);
    }
    const uint4 a = activation[index];
    const __nv_fp8x2_storage_t* wp0 =
        reinterpret_cast<const __nv_fp8x2_storage_t*>(&w0);
    const __nv_fp8x2_storage_t* wp1 =
        reinterpret_cast<const __nv_fp8x2_storage_t*>(&w1);
    const __nv_fp8x2_storage_t* ap =
        reinterpret_cast<const __nv_fp8x2_storage_t*>(&a);
#pragma unroll
    for (int pair = 0; pair < 8; ++pair) {
      const __half2 ah =
          __half2(__nv_cvt_fp8x2_to_halfraw2(ap[pair], __NV_E4M3));
      const float a_low = __low2float(ah);
      const float a_high = __high2float(ah);
      const __half2 wh0 =
          __half2(__nv_cvt_fp8x2_to_halfraw2(wp0[pair], __NV_E4M3));
      sum0 += __low2float(wh0) * a_low;
      sum0 += __high2float(wh0) * a_high;
      if (has1) {
        const __half2 wh1 =
            __half2(__nv_cvt_fp8x2_to_halfraw2(wp1[pair], __NV_E4M3));
        sum1 += __low2float(wh1) * a_low;
        sum1 += __high2float(wh1) * a_high;
      }
    }
    w0 = w0_next;
    w1 = w1_next;
    index = next;
  }
  for (int offset = 16; offset > 0; offset >>= 1) {
    sum0 += __shfl_down_sync(0xFFFFFFFFu, sum0, offset);
    if (has1) sum1 += __shfl_down_sync(0xFFFFFFFFu, sum1, offset);
  }
  if (lane == 0) {
    const __nv_bfloat16 p0 = __float2bfloat16(alpha * sum0);
    if (kResidual) {
      output[row0] = __float2bfloat16(__bfloat162float(p0) +
                                      __bfloat162float(residual[row0]));
    } else {
      output[row0] = p0;
    }
    if (has1) {
      const __nv_bfloat16 p1 = __float2bfloat16(alpha * sum1);
      if (kResidual) {
        output[row1] = __float2bfloat16(__bfloat162float(p1) +
                                        __bfloat162float(residual[row1]));
      } else {
        output[row1] = p1;
      }
    }
  }
}

__global__ void fp8_gemv_shared_kernel(const uint4* __restrict__ weight,
                                      const uint4* __restrict__ activation,
                                      __nv_bfloat16* __restrict__ output, int rows,
                                      int vectors, float alpha) {
  extern __shared__ float activation_shared[];
  for (int index = threadIdx.x; index < vectors; index += blockDim.x) {
    const uint4 packed = activation[index];
    const auto* codes = reinterpret_cast<const __nv_fp8_storage_t*>(&packed);
#pragma unroll
    for (int element = 0; element < 16; ++element)
      activation_shared[(index / 32) * 512 + element * 32 + index % 32] =
          __half2float(__nv_cvt_fp8_to_halfraw(codes[element], __NV_E4M3));
  }
  __syncthreads();
  const int lane = threadIdx.x % 32;
  const int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
  if (row >= rows) return;
  float sum = 0.0f;
  for (int index = lane; index < vectors; index += 32) {
    const uint4 packed = weight[(long long)row * vectors + index];
    const auto* codes = reinterpret_cast<const __nv_fp8_storage_t*>(&packed);
#pragma unroll
    for (int element = 0; element < 16; ++element)
      sum += __half2float(__nv_cvt_fp8_to_halfraw(codes[element], __NV_E4M3)) *
             activation_shared[(index / 32) * 512 + element * 32 + lane];
  }
  for (int offset = 16; offset > 0; offset >>= 1)
    sum += __shfl_down_sync(0xFFFFFFFFu, sum, offset);
  if (lane == 0) output[row] = __float2bfloat16(alpha * sum);
}

// E2M1 magnitudes indexed by the low three bits; bit 3 is the sign.
__constant__ float kE2M1Table[16] = {
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};

__device__ __forceinline__ float from_e4m3(uint8_t code) {
  return __half2float(__nv_cvt_fp8_to_halfraw(code, __NV_E4M3));
}

__device__ __forceinline__ int unpack_e2m1_int8(unsigned selector) {
  const unsigned magnitudes = __byte_perm(0x03020100, 0x0c080604, selector & 0x7777);
  const unsigned signs = __byte_perm(0x0000ff00, 0, (selector >> 3) & 0x1111);
  return static_cast<int>(__vsub4(magnitudes ^ signs, signs));
}

// One warp per output row, four rows per block, 16-byte loads.
//
// Each uint4 carries 32 FP4 values, which is exactly two scale blocks, so the
// scale lookup is two loads per vector rather than one per element.
//
// FP4 decodes by bit placement, not by table or cvt. sm_110 has no FP4
// hardware convert: __nv_cvt_fp4x2_to_halfraw2 compiles to a LOP3 sea that
// left this kernel at 96% SM / 6% memory, 994 us for the down projection
// (round-01 ncu, 01-gemv-hwcvt.ncu-rep). A __constant__ table per nibble is
// as bad through a different pipe: 32 divergent constant-cache reads per
// warp (round-01, 01-gemv-slow.ncu-rep, 4.7 ms).
//
// The placement trick: an E2M1 nibble scattered into a binary16 as
// [sign<<15 | exp<<10..9 | man<<9] reads as the FP4 value scaled by 2^-14,
// for normals and subnormals both. One shift-mask pair per element plus one
// exact power-of-two multiply recovers the value; all of it dual-issues as
// plain ALU.
__global__ void nvfp4_gemv_kernel(const uint4* __restrict__ weight,
                                  const uint8_t* __restrict__ weight_scales,
                                  const uint4* __restrict__ activation,
                                  const uint8_t* __restrict__ activation_scales,
                                  __nv_bfloat16* __restrict__ output, int n,
                                  int k_vectors, float alpha) {
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int row = blockIdx.x * (blockDim.x >> 5) + warp;
  if (row >= n) return;

  const uint4* weight_row = weight + (long long)row * k_vectors;
  const uint8_t* weight_scale_row =
      weight_scales + (long long)row * k_vectors * 2;

  // Both nibbles of one packed byte, placed into a half2. Exact.
  const auto pair_to_half2 = [](uint32_t byte) -> __half2 {
    const uint32_t bits = ((byte & 0x07u) << 9) | ((byte & 0x08u) << 12) |
                          ((byte & 0x70u) << 21) | ((byte & 0x80u) << 24);
    return *reinterpret_cast<const __half2*>(&bits);
  };
  constexpr float kRescale = 16384.0f;  // 2^14, exact

  float sum = 0.0f;
  for (int index = lane; index < k_vectors; index += 32) {
    const uint4 w = weight_row[index];
    const uint4 a = activation[index];
    const uint8_t* wb = reinterpret_cast<const uint8_t*>(&w);
    const uint8_t* ab = reinterpret_cast<const uint8_t*>(&a);

#pragma unroll
    for (int block = 0; block < 2; ++block) {
      float accumulator = 0.0f;
#pragma unroll
      for (int byte = 0; byte < 8; ++byte) {
        const int offset = block * 8 + byte;
        const __half2 wh = pair_to_half2(wb[offset]);
        const __half2 ah = pair_to_half2(ab[offset]);
        // One 2^28 rescale per product pair keeps the f32 accumulation
        // order of the reference kernel: (w*2^-14)*(a*2^-14)*2^28 == w*a
        // exactly, because every intermediate is a power-of-two scaling
        // of an exactly-representable value.
        accumulator = fmaf(__low2float(wh) * __low2float(ah),
                           kRescale * kRescale, accumulator);
        accumulator = fmaf(__high2float(wh) * __high2float(ah),
                           kRescale * kRescale, accumulator);
      }
      const int scale_index = index * 2 + block;
      sum += accumulator * from_e4m3(weight_scale_row[scale_index]) *
             from_e4m3(activation_scales[scale_index]);
    }
  }
  for (int offset = 16; offset > 0; offset >>= 1) {
    sum += __shfl_down_sync(0xFFFFFFFFu, sum, offset);
  }
  if (lane == 0) output[row] = __float2bfloat16(alpha * sum);
}

__global__ void nvfp4_dp4a_gemv_kernel(
    const uint4* __restrict__ weight, const uint8_t* __restrict__ weight_scales,
    const uint4* __restrict__ activation, const uint8_t* __restrict__ activation_scales,
    __nv_bfloat16* __restrict__ output, int n, int k_vectors, float alpha) {
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int row = blockIdx.x * (blockDim.x >> 5) + warp;
  if (row >= n) return;
  const uint4* weight_row = weight + (long long)row * k_vectors;
  const uint8_t* weight_scale_row = weight_scales + (long long)row * k_vectors * 2;
  float sum = 0.0f;
  for (int index = lane; index < k_vectors; index += 32) {
    const uint4 w = weight_row[index];
    const uint4 a = activation[index];
    const auto* weight_words = reinterpret_cast<const uint16_t*>(&w);
    const auto* activation_words = reinterpret_cast<const uint16_t*>(&a);
#pragma unroll
    for (int block = 0; block < 2; ++block) {
      int accumulator = 0;
#pragma unroll
      for (int word = 0; word < 4; ++word) {
        accumulator = __dp4a(
            unpack_e2m1_int8(weight_words[block * 4 + word]),
            unpack_e2m1_int8(activation_words[block * 4 + word]), accumulator);
      }
      const int scale_index = index * 2 + block;
      sum += static_cast<float>(accumulator) * 0.25f *
             from_e4m3(weight_scale_row[scale_index]) *
             from_e4m3(activation_scales[scale_index]);
    }
  }
  for (int offset = 16; offset > 0; offset >>= 1) {
    sum += __shfl_down_sync(0xFFFFFFFFu, sum, offset);
  }
  if (lane == 0) output[row] = __float2bfloat16(alpha * sum);
}

// Up to four FP8 projections sharing one activation in a single launch. Each
// segment's row arithmetic is identical to fp8_gemv_kernel<false>; blocks are
// partitioned across segments so every output row keeps its own warp.
__global__ void fp8_gemv_multi_kernel(
    const uint4* __restrict__ w0, const uint4* __restrict__ w1,
    const uint4* __restrict__ w2, const uint4* __restrict__ w3,
    const uint4* __restrict__ activation, __nv_bfloat16* __restrict__ o0,
    __nv_bfloat16* __restrict__ o1, __nv_bfloat16* __restrict__ o2,
    __nv_bfloat16* __restrict__ o3, int n0, int n1, int n2, int n3, float a0,
    float a1, float a2, float a3, int k_vectors) {
  constexpr int kRowsPerBlock = 16;
  const int blocks0 = (n0 + kRowsPerBlock - 1) / kRowsPerBlock;
  const int blocks1 = (n1 + kRowsPerBlock - 1) / kRowsPerBlock;
  const int blocks2 = (n2 + kRowsPerBlock - 1) / kRowsPerBlock;
  int b = blockIdx.x;
  const uint4* weight = nullptr;
  __nv_bfloat16* output = nullptr;
  int n = 0;
  float alpha = 0.0f;
  if (b < blocks0) {
    weight = w0; output = o0; n = n0; alpha = a0;
  } else if ((b -= blocks0) < blocks1) {
    weight = w1; output = o1; n = n1; alpha = a1;
  } else if ((b -= blocks1) < blocks2) {
    weight = w2; output = o2; n = n2; alpha = a2;
  } else {
    b -= blocks2;
    weight = w3; output = o3; n = n3; alpha = a3;
  }
  if (weight == nullptr) return;
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int row0 = (b * (blockDim.x >> 5) + warp) * 2;
  if (row0 >= n) return;
  const int row1 = row0 + 1;
  const bool has1 = row1 < n;

  const uint4* weight0 = weight + (long long)row0 * k_vectors;
  const uint4* weight1 = weight + (long long)row1 * k_vectors;
  float sum0 = 0.0f;
  float sum1 = 0.0f;
  int index = lane;
  uint4 w0v = index < k_vectors ? __ldcs(weight0 + index) : uint4{0, 0, 0, 0};
  uint4 w1v = (has1 && index < k_vectors) ? __ldcs(weight1 + index)
                                          : uint4{0, 0, 0, 0};
  while (index < k_vectors) {
    const int next = index + 32;
    uint4 w0_next{0, 0, 0, 0};
    uint4 w1_next{0, 0, 0, 0};
    if (next < k_vectors) {
      w0_next = __ldcs(weight0 + next);
      if (has1) w1_next = __ldcs(weight1 + next);
    }
    const uint4 a = activation[index];
    const __nv_fp8x2_storage_t* wp0 =
        reinterpret_cast<const __nv_fp8x2_storage_t*>(&w0v);
    const __nv_fp8x2_storage_t* wp1 =
        reinterpret_cast<const __nv_fp8x2_storage_t*>(&w1v);
    const __nv_fp8x2_storage_t* ap =
        reinterpret_cast<const __nv_fp8x2_storage_t*>(&a);
#pragma unroll
    for (int pair = 0; pair < 8; ++pair) {
      const __half2 ah =
          __half2(__nv_cvt_fp8x2_to_halfraw2(ap[pair], __NV_E4M3));
      const float a_low = __low2float(ah);
      const float a_high = __high2float(ah);
      const __half2 wh0 =
          __half2(__nv_cvt_fp8x2_to_halfraw2(wp0[pair], __NV_E4M3));
      sum0 += __low2float(wh0) * a_low;
      sum0 += __high2float(wh0) * a_high;
      if (has1) {
        const __half2 wh1 =
            __half2(__nv_cvt_fp8x2_to_halfraw2(wp1[pair], __NV_E4M3));
        sum1 += __low2float(wh1) * a_low;
        sum1 += __high2float(wh1) * a_high;
      }
    }
    w0v = w0_next;
    w1v = w1_next;
    index = next;
  }
  for (int offset = 16; offset > 0; offset >>= 1) {
    sum0 += __shfl_down_sync(0xFFFFFFFFu, sum0, offset);
    if (has1) sum1 += __shfl_down_sync(0xFFFFFFFFu, sum1, offset);
  }
  if (lane == 0) {
    output[row0] = __float2bfloat16(alpha * sum0);
    if (has1) output[row1] = __float2bfloat16(alpha * sum1);
  }
}

// ---- Decode-optimized NVFP4 GEMV over a pre-unpacked int8 activation ----
//
// The activation vector is tiny (K bytes) and shared by every output row, so
// it is unpacked once per projection into int8 values (2 * E2M1 value, exact)
// plus f32 block scales. The row loop then only unpacks weight nibbles and
// issues four-wide __dp4a against those int8 activations.
__global__ void nvfp4_unpack_activation_kernel(const uint16_t* __restrict__ packed,
                                               const uint8_t* __restrict__ scales,
                                               int32_t* __restrict__ act_i8,
                                               float* __restrict__ act_scales,
                                               int words, int blocks) {
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= words) return;
  act_i8[index] = unpack_e2m1_int8(packed[index]);
  if (index < blocks)
    act_scales[index] = from_e4m3(scales[index]);
}

template <bool kResidual>
__global__ void nvfp4_gemv_i8_kernel(const uint4* __restrict__ weight,
                                     const uint8_t* __restrict__ weight_scales,
                                     const int32_t* __restrict__ act_i8,
                                     const float* __restrict__ act_scales,
                                     __nv_bfloat16* output,
                                     const __nv_bfloat16* residual,
                                     int n, int k_vectors, float alpha) {
  // Eight warps per block, each warp streams four output rows so the shared
  // activation reads are amortized four ways. __ldcs marks the weight stream
  // evict-first so it does not push the activation out of cache.
  constexpr int kRowsPerWarp = 4;
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int base_row = (blockIdx.x * (blockDim.x >> 5) + warp) * kRowsPerWarp;

  float total[kRowsPerWarp];
#pragma unroll
  for (int r = 0; r < kRowsPerWarp; ++r) total[r] = 0.0f;

  for (int index = lane; index < k_vectors; index += 32) {
    const float2 act_scale = *reinterpret_cast<const float2*>(act_scales + 2 * index);
    const int32_t* act = act_i8 + (long long)index * 8;
    uint4 w[kRowsPerWarp];
    uint16_t sc[kRowsPerWarp];
#pragma unroll
    for (int r = 0; r < kRowsPerWarp; ++r) {
      const int row = base_row + r;
      if (row < n) {
        w[r] = __ldcs(weight + (long long)row * k_vectors + index);
        sc[r] = *reinterpret_cast<const uint16_t*>(
            weight_scales + (long long)row * (k_vectors * 2) + 2 * index);
      } else {
        w[r] = uint4{0, 0, 0, 0};
        sc[r] = 0;
      }
    }
#pragma unroll
    for (int r = 0; r < kRowsPerWarp; ++r) {
      const uint16_t words[8] = {
          (uint16_t)(w[r].x & 0xffff), (uint16_t)(w[r].x >> 16),
          (uint16_t)(w[r].y & 0xffff), (uint16_t)(w[r].y >> 16),
          (uint16_t)(w[r].z & 0xffff), (uint16_t)(w[r].z >> 16),
          (uint16_t)(w[r].w & 0xffff), (uint16_t)(w[r].w >> 16)};
      int acc0 = 0;
      int acc1 = 0;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        acc0 = __dp4a(unpack_e2m1_int8(words[j]), act[j], acc0);
        acc1 = __dp4a(unpack_e2m1_int8(words[4 + j]), act[4 + j], acc1);
      }
      total[r] += static_cast<float>(acc0) * 0.25f * from_e4m3(sc[r] & 0xff) * act_scale.x;
      total[r] += static_cast<float>(acc1) * 0.25f * from_e4m3(sc[r] >> 8) * act_scale.y;
    }
  }
#pragma unroll
  for (int r = 0; r < kRowsPerWarp; ++r) {
    float value = total[r];
    for (int offset = 16; offset > 0; offset >>= 1)
      value += __shfl_down_sync(0xFFFFFFFFu, value, offset);
    if (lane == 0 && base_row + r < n) {
      __nv_bfloat16 out = __float2bfloat16(alpha * value);
      if constexpr (kResidual) {
        out = __float2bfloat16(__bfloat162float(out) +
                               __bfloat162float(residual[base_row + r]));
      }
      output[base_row + r] = out;
    }
  }
}

}  // namespace

int nvfp4_gemv(const void* weight, const void* weight_scales,
               const void* activation, const void* activation_scales,
               void* output, int n, int k, float alpha, cudaStream_t stream) {
  if (n <= 0 || k <= 0) return -1;
  // 16-byte loads cover 32 FP4 values, which is two whole scale blocks.
  if (k % 32 != 0) return -2;
  constexpr int kRowsPerBlock = 4;
  const int threads = kRowsPerBlock * 32;
  const int blocks = (n + kRowsPerBlock - 1) / kRowsPerBlock;
  const char* dp4a_flag = std::getenv("APXINF_QWEN38_NVFP4_DP4A");
  if (dp4a_flag != nullptr && std::strcmp(dp4a_flag, "1") == 0 &&
      reinterpret_cast<uintptr_t>(weight) % 16 == 0 &&
      reinterpret_cast<uintptr_t>(activation) % 16 == 0) {
    nvfp4_dp4a_gemv_kernel<<<blocks, threads, 0, stream>>>(
        static_cast<const uint4*>(weight),
        static_cast<const uint8_t*>(weight_scales),
        static_cast<const uint4*>(activation),
        static_cast<const uint8_t*>(activation_scales),
        static_cast<__nv_bfloat16*>(output), n, k / 32, alpha);
    return cudaGetLastError() == cudaSuccess ? 0 : -3;
  }
  nvfp4_gemv_kernel<<<blocks, threads, 0, stream>>>(
      static_cast<const uint4*>(weight),
      static_cast<const uint8_t*>(weight_scales),
      static_cast<const uint4*>(activation),
      static_cast<const uint8_t*>(activation_scales),
      static_cast<__nv_bfloat16*>(output), n, k / 32, alpha);
  return cudaGetLastError() == cudaSuccess ? 0 : -3;
}

// BF16 single-token projection, weight stored [K, N] as the checkpoint load
// leaves it, so no repack or second weight copy is needed.
//
// A block owns 32*V output columns; each of the W warps accumulates the same
// columns over its own K slice, and the slices are summed in shared memory in
// warp order, which makes the result independent of scheduling. Lane L reads
// V contiguous elements of one row, so a warp touches 32*V*2 bytes per row --
// 512 B at V=8, one 128 B line at V=2 -- and every access is a single vector
// load: uint4 at V=8, uint2 at V=4, one packed bf16x2 at V=2.
//
// V and W are picked at launch by N, because the arithmetic in the kernel is
// not the limit: threads = N*W/V, and a narrow projection at V=8 leaves under
// a thousand threads on the device. Widening W instead of narrowing V does not
// help -- it shortens each warp's K slice without adding columns.
template <int V>
struct GemvVec;
template <>
struct GemvVec<8> { using type = uint4; };
template <>
struct GemvVec<4> { using type = uint2; };
template <>
struct GemvVec<2> { using type = unsigned int; };

template <int V, int W, int U>
__global__ void bf16_gemv_kn_kernel(const __nv_bfloat16* __restrict__ weight,
                                    const __nv_bfloat16* __restrict__ activation,
                                    __nv_bfloat16* __restrict__ output, int n, int k,
                                    float alpha) {
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int base = blockIdx.x * (32 * V) + lane * V;
  const int chunk = k / W;
  const int k0 = warp * chunk;
  const int steps = chunk / U;
  float acc[U][V];
#pragma unroll
  for (int u = 0; u < U; ++u)
#pragma unroll
    for (int i = 0; i < V; ++i) acc[u][i] = 0.f;
  const __nv_bfloat16* row =
      weight + static_cast<long long>(k0) * n + base;
  for (int kk = 0; kk < steps; ++kk) {
#pragma unroll
    for (int u = 0; u < U; ++u) {
      const float av = __bfloat162float(activation[k0 + kk * U + u]);
      const __nv_bfloat16* src = row + static_cast<long long>(u) * n;
      if constexpr (V == 1) {
        acc[u][0] = fmaf(__bfloat162float(*src), av, acc[u][0]);
      } else {
        using vec = typename GemvVec<V>::type;
        vec raw = *reinterpret_cast<const vec*>(src);
        const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
        for (int i = 0; i < V / 2; ++i) {
          acc[u][2 * i] = fmaf(__bfloat162float(p[i].x), av, acc[u][2 * i]);
          acc[u][2 * i + 1] = fmaf(__bfloat162float(p[i].y), av, acc[u][2 * i + 1]);
        }
      }
    }
    row += static_cast<long long>(U) * n;
  }
#pragma unroll
  for (int u = 1; u < U; ++u)
#pragma unroll
    for (int i = 0; i < V; ++i) acc[0][i] += acc[u][i];
  __shared__ float sm[W][32 * V];
#pragma unroll
  for (int i = 0; i < V; ++i) sm[warp][lane * V + i] = acc[0][i];
  __syncthreads();
  const int t = threadIdx.x;
  if (t < 32 * V) {
    float s = sm[0][t];
#pragma unroll
    for (int i = 1; i < W; ++i) s += sm[i][t];
    output[blockIdx.x * (32 * V) + t] = __float2bfloat16_rn(alpha * s);
  }
}

template <int V, int W, int U>
inline int bf16_gemv_launch(const void* weight, const void* activation,
                            void* output, int n, int k, float alpha,
                            cudaStream_t stream) {
  const int blocks = n / (32 * V);
  if ((k / W) % U != 0) return -2;
  bf16_gemv_kn_kernel<V, W, U><<<blocks, W * 32, 0, stream>>>(
      static_cast<const __nv_bfloat16*>(weight),
      static_cast<const __nv_bfloat16*>(activation),
      static_cast<__nv_bfloat16*>(output), n, k, alpha);
  return cudaGetLastError() == cudaSuccess ? 0 : -3;
}

int fp8_gemv(const void* weight, const void* activation, void* output, int n,
             int k, float alpha, cudaStream_t stream) {
  if (n <= 0 || k <= 0) return -1;
  // 16-byte loads need K to be a multiple of 16. Every projection in this
  // model satisfies that; reject rather than silently scalarize.
  if (k % 16 != 0) return -2;
  // FP8 decode projections are memory-bound and launch thousands of small
  // output-row blocks. Eight independent warps per block cuts the grid in
  // half while preserving the one-warp-per-row reduction.
  constexpr int kRowsPerBlock = 16;  // 8 warps x 2 rows
  const int threads = 256;
  const int blocks = (n + kRowsPerBlock - 1) / kRowsPerBlock;
  const char* shared = std::getenv("APXINF_FP8_GEMV_SHARED");
  if (shared != nullptr && std::strcmp(shared, "1") == 0 &&
      k % 512 == 0 && k <= 8192 && n <= 6144) {
    fp8_gemv_shared_kernel<<<blocks, threads, k * sizeof(float), stream>>>(
        static_cast<const uint4*>(weight), static_cast<const uint4*>(activation),
        static_cast<__nv_bfloat16*>(output), n, k / 16, alpha);
    return cudaGetLastError() == cudaSuccess ? 0 : -3;
  }
  fp8_gemv_kernel<false><<<blocks, threads, 0, stream>>>(
      static_cast<const uint4*>(weight), static_cast<const uint4*>(activation),
      static_cast<__nv_bfloat16*>(output), nullptr, n, k / 16, alpha);
  return cudaGetLastError() == cudaSuccess ? 0 : -3;
}

int fp8_gemv_residual(const void* weight, const void* activation, void* output,
                      const void* residual, int n, int k, float alpha,
                      cudaStream_t stream) {
  if (n <= 0 || k <= 0) return -1;
  if (k % 16 != 0) return -2;
  if (residual == nullptr) return -4;
  constexpr int kRowsPerBlock = 16;
  const int threads = 256;
  const int blocks = (n + kRowsPerBlock - 1) / kRowsPerBlock;
  fp8_gemv_kernel<true><<<blocks, threads, 0, stream>>>(
      static_cast<const uint4*>(weight), static_cast<const uint4*>(activation),
      static_cast<__nv_bfloat16*>(output),
      static_cast<const __nv_bfloat16*>(residual), n, k / 16, alpha);
  return cudaGetLastError() == cudaSuccess ? 0 : -3;
}

int fp8_gemv_multi(const void* const* weights, const void* activation,
                   void* const* outputs, const int* ns, const float* alphas,
                   int segments, int k, cudaStream_t stream) {
  if (segments <= 0 || segments > 4 || k <= 0 || k % 16 != 0) return -1;
  constexpr int kRowsPerBlock = 16;
  int blocks = 0;
  for (int s = 0; s < segments; ++s) {
    if (weights[s] == nullptr || outputs[s] == nullptr || ns[s] <= 0) return -1;
    blocks += (ns[s] + kRowsPerBlock - 1) / kRowsPerBlock;
  }
  const void* w[4] = {nullptr, nullptr, nullptr, nullptr};
  void* o[4] = {nullptr, nullptr, nullptr, nullptr};
  int n[4] = {0, 0, 0, 0};
  float a[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  for (int s = 0; s < segments; ++s) {
    w[s] = weights[s];
    o[s] = outputs[s];
    n[s] = ns[s];
    a[s] = alphas[s];
  }
  fp8_gemv_multi_kernel<<<blocks, 256, 0, stream>>>(
      static_cast<const uint4*>(w[0]), static_cast<const uint4*>(w[1]),
      static_cast<const uint4*>(w[2]), static_cast<const uint4*>(w[3]),
      static_cast<const uint4*>(activation),
      static_cast<__nv_bfloat16*>(o[0]), static_cast<__nv_bfloat16*>(o[1]),
      static_cast<__nv_bfloat16*>(o[2]), static_cast<__nv_bfloat16*>(o[3]),
      n[0], n[1], n[2], n[3], a[0], a[1], a[2], a[3], k / 16);
  return cudaGetLastError() == cudaSuccess ? 0 : -3;
}

int nvfp4_unpack_activation(const void* packed, const void* scales,
                           void* act_i8, void* act_scales, int k,
                           cudaStream_t stream) {
  if (k <= 0 || k % 32 != 0) return -1;
  const int words = k / 4;
  const int blocks = k / 16;
  const int threads = 256;
  const int grid = (words + threads - 1) / threads;
  nvfp4_unpack_activation_kernel<<<grid, threads, 0, stream>>>(
      static_cast<const uint16_t*>(packed), static_cast<const uint8_t*>(scales),
      static_cast<int32_t*>(act_i8), static_cast<float*>(act_scales),
      words, blocks);
  return cudaGetLastError() == cudaSuccess ? 0 : -3;
}

int nvfp4_gemv_i8(const void* weight, const void* weight_scales,
                  const void* act_i8, const void* act_scales, void* output,
                  const void* residual, int n, int k, float alpha,
                  cudaStream_t stream) {
  if (n <= 0 || k <= 0 || k % 32 != 0) return -1;
  constexpr int kRowsPerBlock = 32;  // 8 warps x 4 rows
  const int threads = 256;
  const int grid = (n + kRowsPerBlock - 1) / kRowsPerBlock;
  const int k_vectors = k / 32;
  if (residual != nullptr) {
    nvfp4_gemv_i8_kernel<true><<<grid, threads, 0, stream>>>(
        static_cast<const uint4*>(weight), static_cast<const uint8_t*>(weight_scales),
        static_cast<const int32_t*>(act_i8), static_cast<const float*>(act_scales),
        static_cast<__nv_bfloat16*>(output),
        static_cast<const __nv_bfloat16*>(residual), n, k_vectors, alpha);
  } else {
    nvfp4_gemv_i8_kernel<false><<<grid, threads, 0, stream>>>(
        static_cast<const uint4*>(weight), static_cast<const uint8_t*>(weight_scales),
        static_cast<const int32_t*>(act_i8), static_cast<const float*>(act_scales),
        static_cast<__nv_bfloat16*>(output), nullptr, n, k_vectors, alpha);
  }
  return cudaGetLastError() == cudaSuccess ? 0 : -3;
}

// Weight-only int8 GEMV, same [K, N] layout and the same tile as the BF16
// kernel above. The weight is the BF16 matrix quantized per input channel
// (one scale per k), so the scale folds into the activation and the K
// reduction stays FP32; nothing changes for the caller beyond the operand
// width. Halving the weight bytes is the whole point of this path: these
// projections are bandwidth-bound, and every byte not read is time saved.
//
// V is in bytes here (uint4 loads 16 int8 columns), so the lane count per
// block is 32*V whether the operand is BF16 or int8.
template <int V>
struct GemvI8Vec;
template <>
struct GemvI8Vec<16> { using type = uint4; };
template <>
struct GemvI8Vec<8> { using type = uint2; };
template <>
struct GemvI8Vec<4> { using type = unsigned int; };
template <>
struct GemvI8Vec<2> { using type = unsigned short; };

template <int V, int W, int U>
__global__ void i8_gemv_kernel(const int8_t* __restrict__ weight,
                               const float* __restrict__ weight_scale,
                               const __nv_bfloat16* __restrict__ activation,
                               __nv_bfloat16* __restrict__ output, int n, int k,
                               float alpha) {
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int base = blockIdx.x * (32 * V) + lane * V;
  const int chunk = k / W;
  const int k0 = warp * chunk;
  const int steps = chunk / U;
  float acc[U][V];
#pragma unroll
  for (int u = 0; u < U; ++u)
#pragma unroll
    for (int i = 0; i < V; ++i) acc[u][i] = 0.f;
  const int8_t* row = weight + static_cast<long long>(k0) * n + base;
  for (int kk = 0; kk < steps; ++kk) {
#pragma unroll
    for (int u = 0; u < U; ++u) {
      const int k1 = k0 + kk * U + u;
      const float av = __bfloat162float(activation[k1]) * weight_scale[k1];
      const int8_t* src = row + static_cast<long long>(u) * n;
      if constexpr (V == 1) {
        acc[u][0] = fmaf(static_cast<float>(*src), av, acc[u][0]);
      } else {
        using vec = typename GemvI8Vec<V>::type;
        vec raw = *reinterpret_cast<const vec*>(src);
        const int8_t* p = reinterpret_cast<const int8_t*>(&raw);
#pragma unroll
        for (int i = 0; i < V; ++i)
          acc[u][i] = fmaf(static_cast<float>(p[i]), av, acc[u][i]);
      }
    }
    row += static_cast<long long>(U) * n;
  }
#pragma unroll
  for (int u = 1; u < U; ++u)
#pragma unroll
    for (int i = 0; i < V; ++i) acc[0][i] += acc[u][i];
  __shared__ float sm[W][32 * V];
#pragma unroll
  for (int i = 0; i < V; ++i) sm[warp][lane * V + i] = acc[0][i];
  __syncthreads();
  const int t = threadIdx.x;
  if (t < 32 * V) {
    float s = sm[0][t];
#pragma unroll
    for (int i = 1; i < W; ++i) s += sm[i][t];
    output[blockIdx.x * (32 * V) + t] = __float2bfloat16_rn(alpha * s);
  }
}

template <int V, int W, int U>
inline int i8_gemv_launch(const void* weight, const void* weight_scale,
                          const void* activation, void* output, int n, int k,
                          float alpha, cudaStream_t stream) {
  const int blocks = n / (32 * V);
  if ((k / W) % U != 0) return -2;
  i8_gemv_kernel<V, W, U><<<blocks, W * 32, 0, stream>>>(
      static_cast<const int8_t*>(weight), static_cast<const float*>(weight_scale),
      static_cast<const __nv_bfloat16*>(activation),
      static_cast<__nv_bfloat16*>(output), n, k, alpha);
  return cudaGetLastError() == cudaSuccess ? 0 : -3;
}

template <int V, int W>
inline int i8_gemv_u(const void* w, const void* s, const void* a, void* o, int n,
                     int k, float alpha, cudaStream_t st, int unroll) {
  switch (unroll) {
    case 1: return i8_gemv_launch<V, W, 1>(w, s, a, o, n, k, alpha, st);
    case 2: return i8_gemv_launch<V, W, 2>(w, s, a, o, n, k, alpha, st);
    case 4: return i8_gemv_launch<V, W, 4>(w, s, a, o, n, k, alpha, st);
    default: return i8_gemv_launch<V, W, 8>(w, s, a, o, n, k, alpha, st);
  }
}

template <int V>
inline int i8_gemv_w(const void* w, const void* s, const void* a, void* o, int n,
                     int k, float alpha, cudaStream_t st, int warps,
                     int unroll) {
  switch (warps) {
    case 4: return i8_gemv_u<V, 4>(w, s, a, o, n, k, alpha, st, unroll);
    case 8: return i8_gemv_u<V, 8>(w, s, a, o, n, k, alpha, st, unroll);
    case 16: return i8_gemv_u<V, 16>(w, s, a, o, n, k, alpha, st, unroll);
    default: return i8_gemv_u<V, 32>(w, s, a, o, n, k, alpha, st, unroll);
  }
}

// V=16 needs a narrower block: the cross-warp slab is W*32*V floats, which at
// W=32 would be 64 KiB and overflow the static shared budget.
template <>
inline int i8_gemv_w<16>(const void* w, const void* s, const void* a, void* o,
                         int n, int k, float alpha, cudaStream_t st, int warps,
                         int unroll) {
  switch (warps) {
    case 4: return i8_gemv_u<16, 4>(w, s, a, o, n, k, alpha, st, unroll);
    case 8: return i8_gemv_u<16, 8>(w, s, a, o, n, k, alpha, st, unroll);
    default: return i8_gemv_u<16, 16>(w, s, a, o, n, k, alpha, st, unroll);
  }
}

inline int i8_gemv_tier(const void* w, const void* s, const void* a, void* o,
                        int n, int k, float alpha, cudaStream_t st, int v,
                        int warps, int unroll) {
  switch (v) {
    case 16: return i8_gemv_w<16>(w, s, a, o, n, k, alpha, st, warps, unroll);
    case 8: return i8_gemv_w<8>(w, s, a, o, n, k, alpha, st, warps, unroll);
    case 4: return i8_gemv_w<4>(w, s, a, o, n, k, alpha, st, warps, unroll);
    case 2: return i8_gemv_w<2>(w, s, a, o, n, k, alpha, st, warps, unroll);
    default: return i8_gemv_w<1>(w, s, a, o, n, k, alpha, st, warps, unroll);
  }
}

inline int i8_gemv_env(const char* name, int fallback) {
  const char* raw = std::getenv(name);
  return raw != nullptr ? std::atoi(raw) : fallback;
}

int i8_gemv(const void* weight, const void* weight_scale, const void* activation,
            void* output, int n, int k, float alpha, cudaStream_t stream) {
  if (n <= 0 || k <= 0) return -1;
  if ((reinterpret_cast<uintptr_t>(weight) % 16) != 0 ||
      (reinterpret_cast<uintptr_t>(weight_scale) % 4) != 0 ||
      (reinterpret_cast<uintptr_t>(activation) % 8) != 0 ||
      (reinterpret_cast<uintptr_t>(output) % 2) != 0)
    return -4;
  if (k % 32 != 0) return -2;
  // Widest lane vector that still leaves at least one block per SM. A block
  // covers 32*V columns, so V is capped by the grid the projection can fill.
  // 16 is the 128-bit load and only the widest projection pays for the coarser
  // grid it forces, so it needs one block per SM on the 20-SM part, not 16.
  int v = 0;
  const int v16_min = i8_gemv_env("APXINF_I8GEMV_V16MIN", 20);
  if (n % 512 == 0 && n / 512 >= v16_min) v = 16;
  if (v == 0) {
    for (int cand : {8, 4, 2}) {
      if (n % (32 * cand) == 0 && n / (32 * cand) >= 16) { v = cand; break; }
    }
  }
  if (v == 0) {
    for (int cand : {8, 4, 2}) {
      if (n % (32 * cand) == 0) { v = cand; break; }
    }
  }
  if (v == 0) {
    if (n % 32 != 0) return -2;
    v = 1;
  }
  // One k step in flight per iteration. Unrolling the k loop into interleaved
  // chains was measured at 9% (sm_87) to 20% (sm_110) slower end to end even
  // with V capped to fit the accumulators, so the default stays serial. The
  // knob is kept for experiments. Wide-N projections keep half as many warps
  // so two blocks fit per SM.
  int warps = i8_gemv_env("APXINF_I8GEMV_W", n >= 6144 ? 16 : 32);
  int unroll = i8_gemv_env("APXINF_I8GEMV_U", 1);
  v = i8_gemv_env("APXINF_I8GEMV_V", v);
  if (unroll > 0 && v > 16 / unroll) v = 16 / unroll;
  if (v < 1) v = 1;
  if (v > 16) v = 16;
  if (n % (32 * v) != 0) return -2;
  if ((k / warps) % unroll != 0) unroll = 1;
  return i8_gemv_tier(weight, weight_scale, activation, output, n, k, alpha,
                      stream, v, warps, unroll);
}

template <int V, int W>
inline int bf16_gemv_u(const void* w, const void* a, void* o, int n, int k,
                       float alpha, cudaStream_t s, int unroll) {
  switch (unroll) {
    case 1: return bf16_gemv_launch<V, W, 1>(w, a, o, n, k, alpha, s);
    case 2: return bf16_gemv_launch<V, W, 2>(w, a, o, n, k, alpha, s);
    case 4: return bf16_gemv_launch<V, W, 4>(w, a, o, n, k, alpha, s);
    default: return bf16_gemv_launch<V, W, 8>(w, a, o, n, k, alpha, s);
  }
}

template <int V>
inline int bf16_gemv_w(const void* w, const void* a, void* o, int n, int k,
                       float alpha, cudaStream_t s, int warps, int unroll) {
  switch (warps) {
    case 4: return bf16_gemv_u<V, 4>(w, a, o, n, k, alpha, s, unroll);
    case 8: return bf16_gemv_u<V, 8>(w, a, o, n, k, alpha, s, unroll);
    case 16: return bf16_gemv_u<V, 16>(w, a, o, n, k, alpha, s, unroll);
    default: return bf16_gemv_u<V, 32>(w, a, o, n, k, alpha, s, unroll);
  }
}

inline int bf16_gemv_tier(const void* w, const void* a, void* o, int n, int k,
                          float alpha, cudaStream_t s, int v, int warps,
                          int unroll) {
  switch (v) {
    case 8: return bf16_gemv_w<8>(w, a, o, n, k, alpha, s, warps, unroll);
    case 4: return bf16_gemv_w<4>(w, a, o, n, k, alpha, s, warps, unroll);
    case 2: return bf16_gemv_w<2>(w, a, o, n, k, alpha, s, warps, unroll);
    default: return bf16_gemv_w<1>(w, a, o, n, k, alpha, s, warps, unroll);
  }
}

inline int bf16_gemv_env(const char* name, int fallback) {
  const char* raw = std::getenv(name);
  return raw != nullptr ? std::atoi(raw) : fallback;
}

int bf16_gemv(const void* weight, const void* activation, void* output, int n,
              int k, float alpha, cudaStream_t stream) {
  if (n <= 0 || k <= 0) return -1;
  if ((reinterpret_cast<uintptr_t>(weight) % 16) != 0 ||
      (reinterpret_cast<uintptr_t>(activation) % 8) != 0 ||
      (reinterpret_cast<uintptr_t>(output) % 2) != 0)
    return -4;
  if (k % 32 != 0) return -2;
  if (n % 64 != 0) return -2;
  int v = 2;
  int warps = 32;
  int unroll = 4;
  if (n >= 4096) {
    v = bf16_gemv_env("APXINF_GEMV_V8", 8);
    warps = bf16_gemv_env("APXINF_GEMV_W8", 32);
    unroll = bf16_gemv_env("APXINF_GEMV_U8", 4);
  } else if (n >= 2048) {
    v = bf16_gemv_env("APXINF_GEMV_V4", 4);
    warps = bf16_gemv_env("APXINF_GEMV_W4", 32);
    unroll = bf16_gemv_env("APXINF_GEMV_U4", 4);
  } else {
    v = bf16_gemv_env("APXINF_GEMV_V2", 2);
    warps = bf16_gemv_env("APXINF_GEMV_W2", 32);
    unroll = bf16_gemv_env("APXINF_GEMV_U2", 4);
  }
  if (n % (32 * v) != 0) return -2;
  if ((k / warps) % unroll != 0) unroll = 1;
  return bf16_gemv_tier(weight, activation, output, n, k, alpha, stream, v, warps, unroll);
}


// Two-row form of the projection above: the weight vector is read once and
// applied to both activation rows, so a two-row pass reads the matrix once
// instead of twice.  The code predictor's prefix runs two rows through every
// layer and otherwise pays a provider GEMM whose tile cannot use the shape.
template <int V, int W, int U>
__global__ void bf16_gemv_kn_rows2_kernel(
    const __nv_bfloat16* __restrict__ weight,
    const __nv_bfloat16* __restrict__ activation,
    __nv_bfloat16* __restrict__ output, int n, int k, float alpha) {
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int base = blockIdx.x * (32 * V) + lane * V;
  const int chunk = k / W;
  const int k0 = warp * chunk;
  const int steps = chunk / U;
  float acc0[U][V];
  float acc1[U][V];
#pragma unroll
  for (int u = 0; u < U; ++u)
#pragma unroll
    for (int i = 0; i < V; ++i) {
      acc0[u][i] = 0.f;
      acc1[u][i] = 0.f;
    }
  const __nv_bfloat16* row = weight + static_cast<long long>(k0) * n + base;
  const __nv_bfloat16* act0 = activation + k0;
  const __nv_bfloat16* act1 = activation + k + k0;
  for (int kk = 0; kk < steps; ++kk) {
#pragma unroll
    for (int u = 0; u < U; ++u) {
      const float a0 = __bfloat162float(act0[kk * U + u]);
      const float a1 = __bfloat162float(act1[kk * U + u]);
      const __nv_bfloat16* src = row + static_cast<long long>(u) * n;
      if constexpr (V == 1) {
        const float wv = __bfloat162float(*src);
        acc0[u][0] = fmaf(wv, a0, acc0[u][0]);
        acc1[u][0] = fmaf(wv, a1, acc1[u][0]);
      } else {
        using vec = typename GemvVec<V>::type;
        vec raw = *reinterpret_cast<const vec*>(src);
        const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
        for (int i = 0; i < V / 2; ++i) {
          const float lo = __bfloat162float(p[i].x);
          const float hi = __bfloat162float(p[i].y);
          acc0[u][2 * i] = fmaf(lo, a0, acc0[u][2 * i]);
          acc0[u][2 * i + 1] = fmaf(hi, a0, acc0[u][2 * i + 1]);
          acc1[u][2 * i] = fmaf(lo, a1, acc1[u][2 * i]);
          acc1[u][2 * i + 1] = fmaf(hi, a1, acc1[u][2 * i + 1]);
        }
      }
    }
    row += static_cast<long long>(U) * n;
  }
#pragma unroll
  for (int u = 1; u < U; ++u)
#pragma unroll
    for (int i = 0; i < V; ++i) {
      acc0[0][i] += acc0[u][i];
      acc1[0][i] += acc1[u][i];
    }
  __shared__ float sm[W][32 * V];
#pragma unroll
  for (int i = 0; i < V; ++i) sm[warp][lane * V + i] = acc0[0][i];
  __syncthreads();
  const int t = threadIdx.x;
  if (t < 32 * V) {
    float s = sm[0][t];
#pragma unroll
    for (int i = 1; i < W; ++i) s += sm[i][t];
    output[blockIdx.x * (32 * V) + t] = __float2bfloat16_rn(alpha * s);
  }
  __syncthreads();
#pragma unroll
  for (int i = 0; i < V; ++i) sm[warp][lane * V + i] = acc1[0][i];
  __syncthreads();
  if (t < 32 * V) {
    float s = sm[0][t];
#pragma unroll
    for (int i = 1; i < W; ++i) s += sm[i][t];
    output[n + blockIdx.x * (32 * V) + t] = __float2bfloat16_rn(alpha * s);
  }
}

template <int V, int W, int U>
inline int bf16_gemv2_launch(const void* weight, const void* activation,
                             void* output, int n, int k, float alpha,
                             cudaStream_t stream) {
  const int blocks = n / (32 * V);
  if ((k / W) % U != 0) return -2;
  bf16_gemv_kn_rows2_kernel<V, W, U><<<blocks, W * 32, 0, stream>>>(
      static_cast<const __nv_bfloat16*>(weight),
      static_cast<const __nv_bfloat16*>(activation),
      static_cast<__nv_bfloat16*>(output), n, k, alpha);
  return cudaGetLastError() == cudaSuccess ? 0 : -3;
}

template <int V>
inline int bf16_gemv2_v(const void* w, const void* a, void* o, int n, int k,
                        float alpha, cudaStream_t s) {
  return bf16_gemv2_launch<V, 32, 2>(w, a, o, n, k, alpha, s);
}

int bf16_gemv2(const void* weight, const void* activation, void* output, int n,
               int k, float alpha, cudaStream_t stream) {
  if (n <= 0 || k <= 0) return -1;
  if ((reinterpret_cast<uintptr_t>(weight) % 16) != 0 ||
      (reinterpret_cast<uintptr_t>(activation) % 2) != 0 ||
      (reinterpret_cast<uintptr_t>(output) % 2) != 0)
    return -4;
  if (k % 32 != 0) return -2;
  if (n % 64 != 0) return -2;
  int v = 2;
  if (n >= 4096) {
    v = bf16_gemv_env("APXINF_GEMV2_V8", 8);
  } else if (n >= 2048) {
    v = bf16_gemv_env("APXINF_GEMV2_V4", 4);
  } else {
    v = bf16_gemv_env("APXINF_GEMV2_V2", 2);
  }
  if (n % (32 * v) != 0) return -2;
  switch (v) {
    case 8: return bf16_gemv2_v<8>(weight, activation, output, n, k, alpha, stream);
    case 4: return bf16_gemv2_v<4>(weight, activation, output, n, k, alpha, stream);
    case 2: return bf16_gemv2_v<2>(weight, activation, output, n, k, alpha, stream);
    default: return bf16_gemv2_v<1>(weight, activation, output, n, k, alpha, stream);
  }
}

}  // namespace apxinf::cuda_new::gemm
