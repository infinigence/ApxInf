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
constexpr int kWarpsPerBlock = 8;
constexpr int kThreadsPerBlock = kWarpSize * kWarpsPerBlock;
constexpr int kNTile = 128;
constexpr int kKTile = 64;
constexpr int kRowsPerWarp = 16;
constexpr int kPackedBytesPerRowTile = kKTile / 2;
constexpr int kScalesPerRowTile = kKTile / 16;
constexpr int kPackedBytesPerThread = kPackedBytesPerRowTile / 2;
constexpr int kSmemHalfStride = kKTile / 2 + 4;
constexpr int kSmemRowStride = kKTile + 4;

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

template <int kRows, int kStaticKBlocks>
__global__ __launch_bounds__(kThreadsPerBlock, 1)
void nvfp4_a16_blackwell_gemv_bf16(
    const __nv_bfloat16* __restrict__ activation,
    const unsigned char* __restrict__ qweights,
    const unsigned char* __restrict__ block_scales,
    const float* __restrict__ global_scale,
    __nv_bfloat16* __restrict__ output, int runtime_k_blocks, float alpha, float output_scale) {
  __shared__ __align__(16) float shared_activation[kRows * kSmemRowStride];

  const int lane = static_cast<int>(threadIdx.x) & (kWarpSize - 1);
  const int warp = static_cast<int>(threadIdx.x) / kWarpSize;
  const int row_in_tile = warp * kRowsPerWarp + lane / 2;
  const int k_half = lane & 1;
  const int n_block = static_cast<int>(blockIdx.x);
  const int output_column = n_block * kNTile + row_in_tile;
  const int k_blocks =
      kStaticKBlocks == 0 ? runtime_k_blocks : kStaticKBlocks;
  const int k = k_blocks * kKTile;
  const int n = static_cast<int>(gridDim.x) * kNTile;
  float accumulators[kRows]{};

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
      const int staged_k = logical_k + (logical_k >= kKTile / 2 ? 4 : 0);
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
        k_half * kPackedBytesPerThread;
    const Uint4 packed_weights = load_global_128_no_allocate(packed_pointer);
    const unsigned short packed_scales =
        *reinterpret_cast<const unsigned short*>(
            block_scales + row_tile_index * kScalesPerRowTile + k_half * 2);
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
        const float2 weights = fp4_pair_to_float2(packed_byte);
        const float scale = pair < 8 ? scales.x : scales.y;
        const int k_in_tile = k_half * kSmemHalfStride + pair * 2;
#pragma unroll
        for (int activation_row = 0; activation_row < kRows;
             ++activation_row) {
          const float2 values = *reinterpret_cast<const float2*>(
              shared_activation + activation_row * kSmemRowStride +
              k_in_tile);
          const float dot = fmaf(values.x, weights.x, values.y * weights.y);
          accumulators[activation_row] =
              fmaf(dot, scale, accumulators[activation_row]);
        }
      }
    }
    __syncthreads();
  }

#pragma unroll
  for (int activation_row = 0; activation_row < kRows; ++activation_row) {
    accumulators[activation_row] += __shfl_xor_sync(
        0xFFFFFFFFU, accumulators[activation_row], 1, kWarpSize);
    if (k_half == 0) {
      output[static_cast<long long>(activation_row) * n + output_column] =
          __float2bfloat16_rn(((accumulators[activation_row] * global_scale[0]) * alpha) / output_scale);
    }
  }
}

}  // namespace

int nvfp4_a16_gemv(const void* activation, const void* qweights,
                  const void* block_scales, const void* global_scale,
                  void* output, int n, int k, int rows, float alpha, float output_scale, cudaStream_t stream) {
  const auto* a = static_cast<const __nv_bfloat16*>(activation);
  const auto* w = static_cast<const unsigned char*>(qweights);
  const auto* s = static_cast<const unsigned char*>(block_scales);
  const auto* g = static_cast<const float*>(global_scale);
  auto* o = static_cast<__nv_bfloat16*>(output);
#define APXINF_A16_ROWS(M) \
  case M: nvfp4_a16_blackwell_gemv_bf16<M, 0> \
      <<<n / kNTile, kThreadsPerBlock, 0, stream>>>(a, w, s, g, o, k / kKTile, alpha, output_scale); break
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
