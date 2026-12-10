/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Adapted through ApxInf Final 96c62086 from TensorRT-Edge-LLM's
 * nvfp4A16BlackwellGemv JIT source. This
 * translation unit consumes checkpoint-order NK packed weights. FP4/E4M3
 * decoding and pairwise FP32 accumulation are retained; activation stays BF16.
 */

#include "gemv.h"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

namespace apxinf::cuda_new::gemm {
namespace {

constexpr int kWarpSize = 32;

struct __align__(16) Uint4 {
  unsigned int x;
  unsigned int y;
  unsigned int z;
  unsigned int w;
};

__device__ __forceinline__ Uint4 load_global_128_no_allocate(
    const void* pointer) {
  Uint4 value{};
  asm volatile("ld.global.L1::no_allocate.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(value.x), "=r"(value.y), "=r"(value.z), "=r"(value.w)
               : "l"(pointer));
  return value;
}

__device__ __forceinline__ Uint4 load_global_128_retain(const void* pointer) {
  Uint4 value{};
  asm volatile("ld.global.L1::evict_last.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(value.x), "=r"(value.y), "=r"(value.z), "=r"(value.w)
               : "l"(pointer));
  return value;
}

__device__ __forceinline__ float2 fp4_pair_to_float2(
    unsigned int packed_byte) {
  // Each E2M1 nibble placed in binary16 represents its exact value * 2^-14.
  // This also preserves signed zero and subnormals, without a CUDA FP4 header.
  const unsigned bits = ((packed_byte & 0x07U) << 9) |
      ((packed_byte & 0x08U) << 12) | ((packed_byte & 0x70U) << 21) |
      ((packed_byte & 0x80U) << 24);
  const float2 pair = __half22float2(*reinterpret_cast<const __half2*>(&bits));
  return make_float2(pair.x * 16384.0F, pair.y * 16384.0F);
}

__device__ __forceinline__ float2 fp8_pair_to_float2(
    unsigned short packed_bytes) {
  const __half2_raw raw = __nv_cvt_fp8x2_to_halfraw2(
      static_cast<__nv_fp8x2_storage_t>(packed_bytes), __NV_E4M3);
  return __half22float2(static_cast<half2>(raw));
}

template <int kRows, int kWarps, int kLanes, bool kUnitScalars, int kStaticKBlocks = 0>
__global__ __launch_bounds__(kWarpSize * kWarps,
                             (kRows <= 4 ? 24 / kWarps : 1))
void nvfp4_a16_blackwell_gemv_bf16(
    const __nv_bfloat16* __restrict__ activation,
    const unsigned char* __restrict__ qweights,
    const unsigned char* __restrict__ block_scales,
    const float* __restrict__ global_scale,
    __nv_bfloat16* __restrict__ output, int runtime_k_blocks, float alpha, float output_scale) {
  constexpr int kThreadsPerBlock = kWarpSize * kWarps;
  constexpr int kNTile = kThreadsPerBlock / kLanes;
  constexpr int kKTile = kLanes * 32;
  constexpr int kRowsPerWarp = kWarpSize / kLanes;
  constexpr int kPackedBytesPerRowTile = kKTile / 2;
  constexpr int kScalesPerRowTile = kKTile / 16;
  constexpr int kPackedBytesPerThread = 16;
  constexpr int kSmemRowStride =
      kLanes == 2 ? kKTile + 4 : kLanes * 34;
  __shared__ __align__(16) float shared_activation[kRows * kSmemRowStride];

  const int lane = static_cast<int>(threadIdx.x) & (kWarpSize - 1);
  const int warp = static_cast<int>(threadIdx.x) / kWarpSize;
  const int row_in_tile = warp * kRowsPerWarp + lane / kLanes;
  const int k_lane = lane & (kLanes - 1);
  const int n_block = static_cast<int>(blockIdx.x);
  const int output_column = n_block * kNTile + row_in_tile;
  const int k_blocks = kStaticKBlocks == 0 ? runtime_k_blocks : kStaticKBlocks;
  const int k = k_blocks * kKTile;
  const int n = static_cast<int>(gridDim.x) * kNTile;
  float accumulators[kRows]{};

#pragma unroll 1
  for (int k_block = 0; k_block < k_blocks; ++k_block) {
    constexpr int kElementsPerVector =
        static_cast<int>(sizeof(Uint4) / sizeof(__nv_bfloat16));
    constexpr int kVectorsPerTile =
        kRows * kKTile / kElementsPerVector;
    for (int vector = static_cast<int>(threadIdx.x); vector < kVectorsPerTile;
         vector += kThreadsPerBlock) {
      const int activation_row = vector / (kKTile / kElementsPerVector);
      const int vector_in_row = vector % (kKTile / kElementsPerVector);
      const __nv_bfloat16* source =
          activation + static_cast<long long>(k_block) * kKTile +
          static_cast<long long>(activation_row) * k +
          vector_in_row * kElementsPerVector;
      const Uint4 packed_activation = load_global_128_retain(source);
      const __nv_bfloat16* packed_elements =
          reinterpret_cast<const __nv_bfloat16*>(&packed_activation);
      const int logical_k = vector_in_row * kElementsPerVector;
      // Keep each float2 aligned while separating the 32-value groups across
      // shared-memory banks. The two-lane path retains its original padding.
      const int staged_k = kLanes == 2
          ? logical_k + (logical_k >= kKTile / 2 ? 4 : 0)
          : logical_k + (logical_k / 32) * 2;
      float2* staged_pairs = reinterpret_cast<float2*>(
          shared_activation + activation_row * kSmemRowStride + staged_k);
#pragma unroll
      for (int pair = 0; pair < kElementsPerVector / 2; ++pair) {
        staged_pairs[pair] = __bfloat1622float2(
            *reinterpret_cast<const __nv_bfloat162*>(packed_elements + pair * 2));
      }
    }
    __syncthreads();

    const long long row_tile_index =
        static_cast<long long>(output_column) * k_blocks + k_block;
    const unsigned char* packed_pointer =
        qweights + row_tile_index * kPackedBytesPerRowTile +
        k_lane * kPackedBytesPerThread;
    const Uint4 packed_weights = load_global_128_no_allocate(packed_pointer);
    const unsigned short packed_scales =
        *reinterpret_cast<const unsigned short*>(
            block_scales + row_tile_index * kScalesPerRowTile + k_lane * 2);
    const float2 scales = fp8_pair_to_float2(packed_scales);
    const unsigned int words[4]{packed_weights.x, packed_weights.y,
                                packed_weights.z, packed_weights.w};

#pragma unroll
    for (int word = 0; word < 4; ++word) {
#pragma unroll
      for (int byte = 0; byte < 4; ++byte) {
        const int pair = word * 4 + byte;
        const unsigned int packed_byte =
            (words[word] >> (byte * 8)) & 0xFFU;
        const float2 decoded = fp4_pair_to_float2(packed_byte);
        const float scale = pair < 8 ? scales.x : scales.y;
        // Dequantize before the activation product: an unscaled FP4 product
        // can overflow even when the scaled weight and final dot are finite.
        const float2 weights = make_float2(decoded.x * scale, decoded.y * scale);
        const int k_in_tile = (kLanes == 2 ? k_lane * 36 : k_lane * 34) + pair * 2;
#pragma unroll
        for (int activation_row = 0; activation_row < kRows;
             ++activation_row) {
          const float2 values = *reinterpret_cast<const float2*>(
              shared_activation + activation_row * kSmemRowStride +
              k_in_tile);
          const float dot = fmaf(values.x, weights.x, values.y * weights.y);
          accumulators[activation_row] += dot;
        }
      }
    }
    __syncthreads();
  }

#pragma unroll
  for (int activation_row = 0; activation_row < kRows; ++activation_row) {
#pragma unroll
    for (int offset = 1; offset < kLanes; offset *= 2) {
      accumulators[activation_row] += __shfl_xor_sync(
          0xFFFFFFFFU, accumulators[activation_row], offset, kWarpSize);
    }
    if (k_lane == 0) {
      float value = accumulators[activation_row] * global_scale[0];
      if constexpr (!kUnitScalars) value = (value * alpha) / output_scale;
      output[static_cast<long long>(activation_row) * n + output_column] =
          __float2bfloat16_rn(value);
    }
  }
}

// Geometry stays private to GEMM. Wider K cooperation coalesces canonical
// scales for one/two rows; smaller CTAs improve residency for more rows.
// Every launch reads the current packed weights and device scales directly.
template <int kRows, int kWarps, int kLanes, bool kUnitScalars, int kStaticKBlocks = 0>
void launch(const __nv_bfloat16* a, const unsigned char* w,
            const unsigned char* s, const float* g, __nv_bfloat16* o,
            int n, int k, float alpha, float output_scale, cudaStream_t stream) {
  constexpr int kThreads = kWarpSize * kWarps;
  constexpr int kNTile = kThreads / kLanes;
  nvfp4_a16_blackwell_gemv_bf16<kRows, kWarps, kLanes, kUnitScalars, kStaticKBlocks>
      <<<n / kNTile, kThreads, 0, stream>>>(
          a, w, s, g, o, k / (kLanes * 32), alpha, output_scale);
}

template <int kRows, bool kUnitScalars>
void dispatch(const __nv_bfloat16* a, const unsigned char* w,
              const unsigned char* s, const float* g, __nv_bfloat16* o,
              int n, int k, float alpha, float output_scale,
              int configuration, cudaStream_t stream) {
  if constexpr (kRows <= 2) {
    if (configuration == 1) {
      constexpr int kLanes = kRows == 1 ? 8 : 4;
      launch<kRows, 8, kLanes, kUnitScalars>(a, w, s, g, o, n, k, alpha, output_scale, stream);
      return;
    }
    if (configuration == 2) {
      launch<kRows, 8, 16, kUnitScalars>(a, w, s, g, o, n, k, alpha, output_scale, stream);
      return;
    }
    if (configuration == 3) {
      launch<kRows, 8, 8, kUnitScalars, 8>(a, w, s, g, o, n, k, alpha, output_scale, stream);
      return;
    }
    if constexpr (kRows == 1) {
      if (k % 128 == 0) {
        launch<kRows, 8, 4, kUnitScalars>(a, w, s, g, o, n, k, alpha, output_scale, stream);
        return;
      }
    }
    if (k % 256 == 0) {
      launch<kRows, 8, 8, kUnitScalars>(a, w, s, g, o, n, k, alpha, output_scale, stream);
      return;
    }
  }
  constexpr int kWarps = kRows == 16 ? 4 : 2;
  launch<kRows, kWarps, 2, kUnitScalars>(a, w, s, g, o, n, k, alpha, output_scale, stream);
}
}  // namespace

int nvfp4_a16_gemv(const void* activation, const void* qweights,
                  const void* block_scales, const void* global_scale,
                  void* output, int n, int k, int rows, float alpha,
                  float output_scale, int configuration, cudaStream_t stream) {
  const auto* a = static_cast<const __nv_bfloat16*>(activation);
  const auto* w = static_cast<const unsigned char*>(qweights);
  const auto* s = static_cast<const unsigned char*>(block_scales);
  const auto* g = static_cast<const float*>(global_scale);
  auto* o = static_cast<__nv_bfloat16*>(output);
#define APXINF_A16_ROWS(M) \
  case M: \
    if (alpha == 1.0F && output_scale == 1.0F) \
      dispatch<M, true>(a, w, s, g, o, n, k, alpha, output_scale, configuration, stream); \
    else \
      dispatch<M, false>(a, w, s, g, o, n, k, alpha, output_scale, configuration, stream); \
    break
  switch (rows) {
    APXINF_A16_ROWS(1);
    APXINF_A16_ROWS(2);
    APXINF_A16_ROWS(3);
    APXINF_A16_ROWS(4);
    APXINF_A16_ROWS(8);
    APXINF_A16_ROWS(16);
    default: return -1;
  }
#undef APXINF_A16_ROWS
  return cudaGetLastError() == cudaSuccess ? 0 : -2;
}
}  // namespace apxinf::cuda_new::gemm
