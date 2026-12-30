/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Adapted from TensorRT-Edge-LLM's NVFP4 CuTeDSL MoE runner and FP4 support
 * kernels.  The ApxInf adapter removes TensorRT tensor/plugin dependencies,
 * keeps the raw-pointer CUDA ABI, and emits BF16 output.
 */

#include "../../include/apxinf_cuda/moe.h"
#include "../../framework/runtime_internal.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include "../custom/storage_precision.cuh"
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <mutex>
#include <string>

#include "ordered_route_reduce.cuh"
#include "parallel_layout.cuh"

#if APXINF_MOE_FP16 && defined(APXINF_NATIVE_FP4_PACKING)
extern "C" void apxinf_moe_prepare_short_f16_sm110a(
    int tokens, int grid, const __half* input, const int* ids,
    const float* scales, uint32_t* packed, uint8_t* sf, int padded,
    int* permutation, int* groups, int* limits, int* num_tiles, cudaStream_t stream);
extern "C" void apxinf_moe_quantize_f16_sm110a(
 int tokens,int hidden,int grid,const __half* input,const int32_t* ids,
 const float* scales,uint32_t* packed,uint8_t* sf,cudaStream_t stream,bool compact);
#endif

#if defined(APXINF_NATIVE_FP4_PACKING) && CUDART_VERSION >= 13020
extern "C" size_t apxinf_moe_fp16_private_scatter_workspace(int groups);
#endif
#if APXINF_MOE_FP16 && defined(APXINF_NATIVE_FP4_PACKING) && CUDART_VERSION >= 13020
extern "C" int apxinf_moe_decode_fc2_sm110a(
    const void*, const void*, const void*, const void*, void*, const float*, const float*,
    const int*, const int*, const int*, const float*, cudaStream_t);
extern "C" int apxinf_moe_long_fc2_sm110a(
    const int*, int, const void*, const void*, const void*, const void*, void*,
    const float*, const float*, const int*, const int*, const int*, const int*,
    const float*, int, int, cudaStream_t);
extern "C" int apxinf_moe_short_fc2_sm110a(
    const void*, const void*, const void*, const void*, void*, const float*, const float*,
    const int*, const int*, const int*, const int*, const float*, int, int, cudaStream_t);
extern "C" int apxinf_moe_fp16_private_scatter_launch(const void*,const void*,const void*,const void*,void*,void*,size_t,
 int,int,int,const float*,const float*,const int*,const int*,const int*,const float*,const int*,int,int,int,int,cudaStream_t);
#endif

using Storage=APXINF_MOE_STORAGE;
using Precision=apxinf::cuda_new::StoragePrecision<Storage>;
using StoragePair=typename Precision::Pair;
using apxinf::framework::Failure;

#define CUTE_DSL_CUDA_ERROR_CHECK(error)                                      \
  do {                                                                         \
    cudaError_t status_ = (error);                                              \
    if (status_ != cudaSuccess) {                                               \
      throw Failure(APXINF_STATUS_CUDA_ERROR, cudaGetErrorString(status_));     \
    }                                                                          \
  } while (0)
#include "generated/nvfp4_moe_sm110_fc1_swiglu_n128.h"
#if APXINF_MOE_FP16
#include "generated/apxinf_f16_sm101_fc2.h"
#else
#include "generated/nvfp4_moe_sm110_fc2_n128_bf16.h"
#endif
#if CUDART_VERSION >= 13020 && !APXINF_MOE_FP16
#include "generated/nvfp4_moe_sm110_fc2_n128_store_bf16.h"
#endif
#undef CUTE_DSL_CUDA_ERROR_CHECK

namespace {

constexpr int kSfVecSize = 16;
constexpr int kRowTile = 128;
constexpr int kThreads = 512;
constexpr int kMaxDecodeExperts = 512;
constexpr int kMaxResidentThreadsPerSm = 2048;
constexpr float kSfScaleEpsilon = 1.0e-20f;
constexpr size_t kAlignment = 256;

bool supports_decode_setup_prefix(const apxinf_moe_edge_nvfp4_spec_t& spec) {
  return spec.dtype == APXINF_MOE_DTYPE && spec.experts == 256 &&
         spec.top_k == 8 && spec.hidden == 2048 && spec.intermediate == 512 &&
         (spec.tokens == 1 || spec.tokens == 4);
}

bool uses_parallel_layout(int tokens) {
  // Stable integer ranks preserve the serial layout at every prefill size.
  // Small batches retain the combined layout and quantization kernel.
  return tokens >= 5;
}

size_t checked_size_add(size_t a, size_t b) {
  if (b > std::numeric_limits<size_t>::max() - a) {
    throw Failure(APXINF_STATUS_INVALID_ARGUMENT, "Edge NVFP4 MoE workspace size addition overflow");
  }
  return a + b;
}

size_t checked_size_mul(size_t a, size_t b) {
  if (a != 0 && b > std::numeric_limits<size_t>::max() / a) {
    throw Failure(APXINF_STATUS_INVALID_ARGUMENT, "Edge NVFP4 MoE workspace size multiplication overflow");
  }
  return a * b;
}

struct WorkspaceLayout {
  size_t input_fp4{};
  size_t input_sf{};
  size_t tile_group{};
  size_t tile_limit{};
  size_t permuted_to_expanded{};
  size_t num_tiles{};
  size_t fc1_fp4{};
  size_t fc1_sf{};
  size_t route_block_counts{};
  size_t route_ranks{};
  size_t route_offsets{};
  size_t private_scatter{};
  size_t gather{};
  size_t expanded_bf16{};  // Private [tokens, top_k, hidden] for ordered reduction.
  size_t total{};
  int32_t permuted_m{};
  int32_t tile_entries{};
  int32_t padded_inter_sf{};
};

size_t align_up(size_t value, size_t alignment) {
  return ((value + alignment - 1) / alignment) * alignment;
}

int64_t pad_up(int64_t value, int64_t alignment) {
  return ((value + alignment - 1) / alignment) * alignment;
}

WorkspaceLayout workspace_layout(const apxinf_moe_edge_nvfp4_spec_t& spec,
                                 bool expanded = false) {
  WorkspaceLayout layout{};
  const int64_t routes = static_cast<int64_t>(spec.tokens) * spec.top_k;
  layout.permuted_m = static_cast<int32_t>(
      pad_up(routes + static_cast<int64_t>(spec.experts) * (kRowTile - 1),
             kRowTile));
  layout.tile_entries = std::max(1, layout.permuted_m / kRowTile);
  layout.padded_inter_sf =
      static_cast<int32_t>(pad_up(spec.intermediate / kSfVecSize, 4));
  size_t cursor = 0;
  auto place = [&](size_t& offset, size_t bytes) {
    offset = cursor;
    (void)checked_size_add(checked_size_add(cursor, bytes), kAlignment - 1);
    cursor = align_up(cursor + bytes, kAlignment);
  };
  place(layout.input_fp4, static_cast<size_t>(routes) * spec.hidden / 2);
  place(layout.input_sf,
        static_cast<size_t>(routes) * spec.hidden / kSfVecSize);
  place(layout.tile_group,
        static_cast<size_t>(layout.tile_entries) * sizeof(int32_t));
  place(layout.tile_limit,
        static_cast<size_t>(layout.tile_entries) * sizeof(int32_t));
  place(layout.permuted_to_expanded,
        static_cast<size_t>(layout.permuted_m) * sizeof(int32_t));
  place(layout.num_tiles, sizeof(int32_t));
  place(layout.fc1_fp4,
        static_cast<size_t>(layout.permuted_m) * spec.intermediate / 2);
  place(layout.fc1_sf,
        static_cast<size_t>(layout.permuted_m) * layout.padded_inter_sf);
  if (uses_parallel_layout(spec.tokens)) {
    const int blocks = apxinf::experimental::parallel_moe_layout::blocks_for(
        static_cast<int>(routes));
    place(layout.route_block_counts, static_cast<size_t>(blocks) * spec.experts * sizeof(int32_t));
    place(layout.route_ranks, static_cast<size_t>(routes) * sizeof(int32_t));
    place(layout.route_offsets, static_cast<size_t>(spec.experts) * sizeof(int32_t));
  }
  if (expanded) {
    // FC2 writes the caller's route tensor. Only the optional FC1 gather
    // map needs a separate slot, with an index for each padded row.
    if (spec.tokens >= 64) {
      place(layout.gather, checked_size_mul(layout.permuted_m, sizeof(int32_t)));
    }
  } else {
    const size_t elements = checked_size_mul(static_cast<size_t>(routes), spec.hidden);
    place(layout.expanded_bf16, checked_size_mul(elements, sizeof(uint16_t)));
  }
#if defined(APXINF_NATIVE_FP4_PACKING) && CUDART_VERSION >= 13020
  // The public workspace-size query is shared by BF16 and FP16 callers.
  if(spec.tokens>4)place(layout.private_scatter,apxinf_moe_fp16_private_scatter_workspace(layout.tile_entries));
#endif
  layout.total = checked_size_add(cursor, kAlignment);
  return layout;
}

void validate_spec(const apxinf_moe_edge_nvfp4_spec_t* spec) {
  if (spec == nullptr || spec->version != APXINF_MOE_EDGE_NVFP4_SPEC_VERSION) {
    throw Failure(APXINF_STATUS_INVALID_ARGUMENT,
                  "invalid Edge NVFP4 MoE spec version");
  }
  if (spec->dtype != APXINF_MOE_DTYPE || spec->tokens == 0 ||
      spec->experts != 256 || spec->top_k != 8 ||
      spec->hidden == 0 || spec->hidden % 128 != 0 ||
      spec->intermediate == 0 || spec->intermediate % 64 != 0) {
    throw Failure(
        APXINF_STATUS_UNSUPPORTED,
        "Edge NVFP4 MoE requires BF16, 256 experts, top-8, hidden multiple "
        "of 128, and intermediate multiple of 64");
  }
  const uint64_t routes = static_cast<uint64_t>(spec->tokens) * spec->top_k;
  const uint64_t padded =
      pad_up(routes + static_cast<uint64_t>(spec->experts) * (kRowTile - 1),
             kRowTile);
  if (routes > INT32_MAX || padded > INT32_MAX) {
    throw Failure(APXINF_STATUS_INVALID_ARGUMENT,
                  "Edge NVFP4 MoE route geometry exceeds int32");
  }
}

template <typename T>
T* at(void* base, size_t offset) {
  return reinterpret_cast<T*>(static_cast<std::byte*>(base) + offset);
}

__global__ void build_layout_kernel(
    const int32_t* __restrict__ selected_experts,
    int32_t* __restrict__ permuted_idx,
    int32_t* __restrict__ tile_group_idx,
    int32_t* __restrict__ tile_mn_limit,
    int32_t* __restrict__ num_tiles, int32_t routes, int32_t experts,
    int32_t max_padded) {
  extern __shared__ int32_t shared[];
  int32_t* counts = shared;
  int32_t* offsets = shared + experts;
  int32_t* scatter = shared + 2 * experts;
  const int tid = threadIdx.x;
  for (int e = tid; e < experts; e += blockDim.x) counts[e] = 0;
  __syncthreads();
  for (int row = tid; row < routes; row += blockDim.x) {
    const int expert = selected_experts[row];
    if (expert >= 0 && expert < experts) atomicAdd_block(&counts[expert], 1);
  }
  __syncthreads();
  if (tid == 0) {
    int running_offset = 0;
    int running_tiles = 0;
    for (int expert = 0; expert < experts; ++expert) {
      const int count = counts[expert];
      const int padded = count > 0 ? ((count + kRowTile - 1) / kRowTile) * kRowTile : 0;
      const int expert_tiles = padded / kRowTile;
      offsets[expert] = running_offset;
      for (int tile = 0; tile < expert_tiles; ++tile) {
        tile_group_idx[running_tiles + tile] = expert;
        tile_mn_limit[running_tiles + tile] =
            running_offset + min((tile + 1) * kRowTile, count);
      }
      running_offset += padded;
      running_tiles += expert_tiles;
    }
    num_tiles[0] = running_tiles;
  }
  __syncthreads();
  for (int row = tid; row < max_padded; row += blockDim.x) permuted_idx[row] = -1;
  for (int e = tid; e < experts; e += blockDim.x) scatter[e] = 0;
  // All padded entries must be initialized before any live route is written.
  // Without this barrier a slower initialization lane can overwrite a route
  // inserted by another lane, leaving the generated MoE kernel with a missing
  // or invalid permutation entry.
  __syncthreads();
  // Preserve route order inside each expert. Besides making prefill bitwise
  // reproducible, this avoids run-to-run accumulation-order drift in FC2 that
  // can eventually change greedy decoding after many tokens.
  if (tid == 0) {
    for (int row = 0; row < routes; ++row) {
      const int expert = selected_experts[row];
      if (expert >= 0 && expert < experts) {
        const int position = scatter[expert]++;
        permuted_idx[offsets[expert] + position] = row;
      }
    }
  }
}

struct Bf16Vector {
  StoragePair values[4];
};

__device__ __forceinline__ float reciprocal_approx(float value) {
  float result;
  asm volatile("rcp.approx.ftz.f32 %0, %1;" : "=f"(result) : "f"(value));
  return result;
}

__device__ __forceinline__ uint8_t quantize_e2m1(float value) {
  const bool negative = signbit(value);
  const float magnitude = fminf(fabsf(value), 6.0f);
  uint8_t code;
  // E2M1 finite magnitudes are {0, .5, 1, 1.5, 2, 3, 4, 6}.
  // Inclusive boundaries implement round-to-nearest-even at midpoints.
  if (magnitude <= 0.25f) {
    code = 0;
  } else if (magnitude < 0.75f) {
    code = 1;
  } else if (magnitude <= 1.25f) {
    code = 2;
  } else if (magnitude < 1.75f) {
    code = 3;
  } else if (magnitude <= 2.5f) {
    code = 4;
  } else if (magnitude < 3.5f) {
    code = 5;
  } else if (magnitude <= 5.0f) {
    code = 6;
  } else {
    code = 7;
  }
  return code | (negative ? 0x8 : 0);
}

__device__ __forceinline__ uint32_t pack_e2m1(float2 (&values)[4]) {
  uint32_t packed = 0;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const uint8_t byte = quantize_e2m1(values[i].x) |
                         (quantize_e2m1(values[i].y) << 4);
    packed |= static_cast<uint32_t>(byte) << (8 * i);
  }
  return packed;
}

template <int kCopies = 1>
__device__ void quantize_row(const Storage* input, int columns,
                             float global_scale, uint32_t* output_fp4,
                             uint8_t* output_sf) {
  const int sf_columns = columns / kSfVecSize;
  const int sf_threads = sf_columns * 2;
  const float inverse_global = 1.0f / fmaxf(global_scale, kSfScaleEpsilon);
  for (int column = threadIdx.x; column < sf_threads; column += blockDim.x) {
    const Bf16Vector vector =
        *reinterpret_cast<const Bf16Vector*>(input + static_cast<int64_t>(column) * 8);
    StoragePair local = __habs2(vector.values[0]);
#pragma unroll
    for (int i = 1; i < 4; ++i) local = __hmax2(local, __habs2(vector.values[i]));
    local = __hmax2(local, __shfl_xor_sync(0xffffffff, local, 1));
    const float maximum = Precision::load(__hmax(local.x, local.y));
    const float sf_value = inverse_global * (maximum * reciprocal_approx(6.0f));
    const __nv_fp8_e4m3 sf(sf_value);
    const float sf_back = static_cast<float>(sf);
    const float scale = maximum != 0.0f ? reciprocal_approx(sf_back * global_scale) : 0.0f;
    float2 values[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      values[i] = Precision::pair(vector.values[i]);
      values[i].x *= scale;
      values[i].y *= scale;
    }
    const uint32_t packed = pack_e2m1(values);
#pragma unroll
    for (int copy = 0; copy < kCopies; ++copy) {
      output_fp4[static_cast<int64_t>(copy) * columns / 8 + column] = packed;
      if ((column & 1) == 0)
        output_sf[static_cast<int64_t>(copy) * sf_columns + column / 2] = sf.__x;
    }
  }
}

#if APXINF_MOE_FP16
#include "route_setup_f16.cuh"
#endif
__global__ __launch_bounds__(512, 4) void quantize_routed_kernel(
    int tokens, int top_k, int hidden, const Storage* input,
    const int32_t* expert_ids, const float* expert_scales,
    uint32_t* output_fp4, uint8_t* output_sf) {
  const int routes = tokens * top_k;
  for (int row = blockIdx.x; row < routes; row += gridDim.x) {
    const int token = row / top_k;
    const int expert = expert_ids[row];
    quantize_row(input + static_cast<int64_t>(token) * hidden, hidden,
                 expert_scales[expert],
                 output_fp4 + static_cast<int64_t>(row) * hidden / 8,
                 output_sf + static_cast<int64_t>(row) * hidden / kSfVecSize);
  }
}

// Only the 2048-wide top-8 prefill profile uses this token-major traversal.
// Every warp independently compares the same eight actual scale bit patterns;
// no host promise, block barrier, temporary buffer or additional launch is needed.
__global__ __launch_bounds__(512, 4) void quantize_routed_token_kernel(
    int tokens, int hidden, const Storage* input,
    const int32_t* expert_ids, const float* expert_scales,
    uint32_t* output_fp4, uint8_t* output_sf) {
  constexpr int kTopK = 8;
  const int lane = threadIdx.x & 31;
  for (int token = blockIdx.x; token < tokens; token += gridDim.x) {
    const int64_t first_row = static_cast<int64_t>(token) * kTopK;
    const float scale = expert_scales[expert_ids[first_row + (lane & (kTopK - 1))]];
    const uint32_t first_bits = __shfl_sync(0xffffffff, __float_as_uint(scale), 0);
    const bool equal = __all_sync(0xffffffff, __float_as_uint(scale) == first_bits);
    if (equal) {
      quantize_row<kTopK>(
          input + static_cast<int64_t>(token) * hidden, hidden,
          __uint_as_float(first_bits), output_fp4 + first_row * hidden / 8,
          output_sf + first_row * hidden / kSfVecSize);
    } else {
#pragma unroll
      for (int route = 0; route < kTopK; ++route) {
        const int64_t row = first_row + route;
        quantize_row(input + static_cast<int64_t>(token) * hidden, hidden,
                     expert_scales[expert_ids[row]],
                     output_fp4 + row * hidden / 8,
                     output_sf + row * hidden / kSfVecSize);
      }
    }
  }
}

#if CUDART_VERSION >= 13020 && !APXINF_MOE_FP16
// Store-only prefill guard: invalid route slots have no GEMM writer. Clear just
// their BF16 C row before any scale access; no valid route receives a clear.
__device__ __forceinline__ void quantize_or_zero_store_route(
    int token, int64_t row, int hidden, const Storage* input,
    const int32_t* expert_ids, const float* expert_scales,
    uint32_t* output_fp4, uint8_t* output_sf, uint16_t* expanded_output) {
  const int expert = expert_ids[row];
  if (expert < 0 || expert >= 256) {
    for (int column = threadIdx.x; column < hidden; column += blockDim.x)
      expanded_output[row * hidden + column] = uint16_t(0);
    return;
  }
  quantize_row(input + static_cast<int64_t>(token) * hidden, hidden,
               expert_scales[expert], output_fp4 + row * hidden / 8,
               output_sf + row * hidden / kSfVecSize);
}
__global__ __launch_bounds__(512, 4) void quantize_routed_store_kernel(
    int tokens, int top_k, int hidden, const Storage* input,
    const int32_t* expert_ids, const float* expert_scales,
    uint32_t* output_fp4, uint8_t* output_sf, uint16_t* expanded_output) {
  for (int row = blockIdx.x; row < tokens * top_k; row += gridDim.x)
    quantize_or_zero_store_route(row / top_k, row, hidden, input, expert_ids,
                                expert_scales, output_fp4, output_sf, expanded_output);
}
__global__ __launch_bounds__(512, 4) void quantize_routed_token_store_kernel(
    int tokens, int hidden, const Storage* input,
    const int32_t* expert_ids, const float* expert_scales,
    uint32_t* output_fp4, uint8_t* output_sf, uint16_t* expanded_output) {
  constexpr int kTopK = 8;
  const int lane = threadIdx.x & 31;
  for (int token = blockIdx.x; token < tokens; token += gridDim.x) {
    const int64_t first_row = static_cast<int64_t>(token) * kTopK;
    const int expert = expert_ids[first_row + (lane & (kTopK - 1))];
    const bool all_valid = __all_sync(0xffffffff, expert >= 0 && expert < 256);
    if (all_valid) {
      const float scale = expert_scales[expert];
      const uint32_t first_bits = __shfl_sync(0xffffffff, __float_as_uint(scale), 0);
      const bool equal = __all_sync(0xffffffff, __float_as_uint(scale) == first_bits);
      if (equal) {
        quantize_row<kTopK>(input + static_cast<int64_t>(token) * hidden, hidden,
                           __uint_as_float(first_bits), output_fp4 + first_row * hidden / 8,
                           output_sf + first_row * hidden / kSfVecSize);
        continue;
      }
    }
#pragma unroll
    for (int route = 0; route < kTopK; ++route)
      quantize_or_zero_store_route(token, first_row + route, hidden, input,
                                  expert_ids, expert_scales, output_fp4, output_sf,
                                  expanded_output);
  }
}
#endif

__global__ __launch_bounds__(512, 4) void small_batch_setup_kernel(
    int tokens, int top_k, int hidden, int experts, const Storage* input,
    const int32_t* expert_ids, const float* expert_scales,
    int32_t* permuted_idx, int32_t* tile_group, int32_t* tile_limit,
    int32_t* num_tiles, uint32_t* output_fp4, uint8_t* output_sf) {
  __shared__ int32_t counts[kMaxDecodeExperts];
  __shared__ int32_t offsets[kMaxDecodeExperts];
  __shared__ int32_t scatter[kMaxDecodeExperts];
  const int tid = threadIdx.x;
  const int routes = tokens * top_k;
  if (blockIdx.x == 0) {
    for (int e = tid; e < experts; e += blockDim.x) counts[e] = scatter[e] = 0;
    __syncthreads();
    for (int row = tid; row < routes; row += blockDim.x)
      atomicAdd_block(&counts[expert_ids[row]], 1);
    __syncthreads();
    if (tid == 0) {
      int row = 0;
      int tile = 0;
      for (int e = 0; e < experts; ++e) {
        offsets[e] = row;
        if (counts[e] > 0) {
          tile_group[tile] = e;
          tile_limit[tile] = row + counts[e];
          row += kRowTile;
          ++tile;
        }
      }
      num_tiles[0] = tile;
    }
    __syncthreads();
    for (int row = tid; row < routes; row += blockDim.x) {
      const int expert = expert_ids[row];
      permuted_idx[offsets[expert] + atomicAdd_block(&scatter[expert], 1)] = row;
    }
    return;
  }
  const int quant_blocks = gridDim.x - 1;
  for (int row = blockIdx.x - 1; row < routes; row += quant_blocks) {
    const int token = row / top_k;
    quantize_row(input + static_cast<int64_t>(token) * hidden, hidden,
                 expert_scales[expert_ids[row]],
                 output_fp4 + static_cast<int64_t>(row) * hidden / 8,
                 output_sf + static_cast<int64_t>(row) * hidden / kSfVecSize);
  }
}

// Integer metadata only; quantize_row and the original kernel stay unchanged.
__global__ __launch_bounds__(512, 4) void small_batch_setup_prefix_kernel(
    int tokens, int top_k, int hidden, int experts, const Storage* input,
    const int32_t* expert_ids, const float* expert_scales,
    int32_t* permuted_idx, int32_t* tile_group, int32_t* tile_limit,
    int32_t* num_tiles, uint32_t* output_fp4, uint8_t* output_sf) {
  __shared__ int32_t counts[kMaxDecodeExperts];
  __shared__ int32_t offsets[kMaxDecodeExperts];
  __shared__ int32_t scatter[kMaxDecodeExperts];
  __shared__ int32_t warp_prefix[16];
  const int tid = threadIdx.x;
  const int routes = tokens * top_k;
  if (blockIdx.x == 0) {
    for (int e = tid; e < experts; e += blockDim.x) counts[e] = scatter[e] = 0;
    __syncthreads();
    for (int row = tid; row < routes; row += blockDim.x)
      atomicAdd_block(&counts[expert_ids[row]], 1);
    __syncthreads();
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const bool active = tid < experts && counts[tid] > 0;
    const unsigned mask = __ballot_sync(0xffffffffu, active);
    if (lane == 0) warp_prefix[warp] = __popc(mask);
    __syncthreads();
    if (warp == 0) {
      const int value = lane < 16 ? warp_prefix[lane] : 0;
      int sum = value;
#pragma unroll
      for (int delta = 1; delta < 16; delta <<= 1) {
        const int previous = __shfl_up_sync(0xffffffffu, sum, delta);
        if (lane >= delta) sum += previous;
      }
      if (lane < 16) warp_prefix[lane] = sum - value;
      if (lane == 15) num_tiles[0] = sum;
    }
    __syncthreads();
    if (tid < experts) {
      const unsigned lower = (1u << lane) - 1u;
      const int rank = warp_prefix[warp] + __popc(mask & lower);
      offsets[tid] = rank * kRowTile;
      if (active) {
        tile_group[rank] = tid;
        tile_limit[rank] = rank * kRowTile + counts[tid];
      }
    }
    __syncthreads();
    for (int row = tid; row < routes; row += blockDim.x) {
      const int expert = expert_ids[row];
      permuted_idx[offsets[expert] + atomicAdd_block(&scatter[expert], 1)] = row;
    }
    return;
  }
  const int quant_blocks = gridDim.x - 1;
  for (int row = blockIdx.x - 1; row < routes; row += quant_blocks) {
    const int token = row / top_k;
    quantize_row(input + static_cast<int64_t>(token) * hidden, hidden,
                 expert_scales[expert_ids[row]],
                 output_fp4 + static_cast<int64_t>(row) * hidden / 8,
                 output_sf + static_cast<int64_t>(row) * hidden / kSfVecSize);
  }
}

std::once_flag modules_once;
nvfp4_moe_sm110_fc1_swiglu_n128_Kernel_Module_t fc1_module{};
nvfp4_moe_sm110_fc2_n128_bf16_Kernel_Module_t fc2_module{};

void ensure_modules() {
  std::call_once(modules_once, [] {
    nvfp4_moe_sm110_fc1_swiglu_n128_Kernel_Module_Load(&fc1_module);
    nvfp4_moe_sm110_fc2_n128_bf16_Kernel_Module_Load(&fc2_module);
  });
}

#if CUDART_VERSION >= 13020 && !APXINF_MOE_FP16
// This fixed AOT is single-CTA-cluster, complete-K, and has one writer per
// private expanded route/channel. Decode M1/M4 retains the original provider.
bool uses_direct_store(const apxinf_moe_edge_nvfp4_spec_t& spec) {
  return spec.dtype == APXINF_MOE_DTYPE && spec.tokens > 4 &&
         spec.hidden == 2048 && spec.intermediate == 512 &&
         spec.experts == 256 && spec.top_k == 8;
}
std::once_flag store_module_once;
nvfp4_moe_sm110_fc2_n128_store_bf16_Kernel_Module_t store_module{};
void ensure_store_module() {
  std::call_once(store_module_once, [] {
    nvfp4_moe_sm110_fc2_n128_store_bf16_Kernel_Module_Load(&store_module);
  });
}

#endif
void launch(apxinf_runtime_t runtime, const apxinf_moe_edge_nvfp4_spec_t& spec,
            const apxinf_moe_edge_nvfp4_bindings_t& bindings, bool expanded = false, bool concurrent = false, const Storage* router_logits = nullptr, bool renormalize = true) {
  if (runtime == nullptr) {
    throw Failure(APXINF_STATUS_INVALID_ARGUMENT, "null Edge NVFP4 MoE runtime");
  }
  if (runtime->device < 0) {
    throw Failure(APXINF_STATUS_INVALID_ARGUMENT, "invalid CUDA device");
  }
  apxinf::framework::check_cuda(cudaSetDevice(runtime->device));
  cudaDeviceProp properties{};
  apxinf::framework::check_cuda(cudaGetDeviceProperties(&properties, runtime->device));
  const int sm = properties.major * 10 + properties.minor;
  if (sm != 101 && sm != 110) {
    throw Failure(APXINF_STATUS_UNSUPPORTED,
                  "Edge NVFP4 MoE requires Thor SM101/SM110, got SM" +
                      std::to_string(sm));
  }
  if (bindings.input == nullptr || bindings.expert_ids == nullptr ||
      bindings.expert_weights == nullptr || bindings.fc1_weight == nullptr ||
      bindings.fc1_scales == nullptr || bindings.fc1_alpha == nullptr ||
      bindings.input_global_scale == nullptr || bindings.fc2_weight == nullptr ||
      bindings.fc2_scales == nullptr || bindings.fc2_alpha == nullptr ||
      bindings.down_input_scale == nullptr || bindings.workspace == nullptr ||
      bindings.output == nullptr) {
    throw Failure(APXINF_STATUS_INVALID_ARGUMENT,
                  "missing Edge NVFP4 MoE binding");
  }
  const WorkspaceLayout layout = workspace_layout(spec, expanded);
  if (bindings.workspace_bytes < layout.total) {
    throw Failure(APXINF_STATUS_INVALID_ARGUMENT,
                  "Edge NVFP4 MoE workspace is too small");
  }
#if CUDART_VERSION >= 13020 && !APXINF_MOE_FP16
  const bool direct_store = sm == 110 && uses_direct_store(spec);
#else
  constexpr bool direct_store = false;
#endif
  bool private_scatter = false;
#if APXINF_MOE_FP16 && defined(APXINF_NATIVE_FP4_PACKING) && CUDART_VERSION >= 13020
  // Use a coalesced private epilogue once expanded output no longer fits L2.
  private_scatter = expanded && !concurrent && sm==110 && spec.tokens>4 &&
      spec.hidden==2048 && spec.intermediate==512 && spec.experts==256 && spec.top_k==8 &&
      properties.l2CacheSize>0 && static_cast<size_t>(spec.tokens)*spec.top_k*spec.hidden*sizeof(uint16_t)>static_cast<size_t>(properties.l2CacheSize);
#endif
  ensure_modules();
#if CUDART_VERSION >= 13020 && !APXINF_MOE_FP16
  if (direct_store) ensure_store_module();
#endif

  auto* input_fp4 = at<uint32_t>(bindings.workspace, layout.input_fp4);
  auto* input_sf = at<uint8_t>(bindings.workspace, layout.input_sf);
  auto* tile_group = at<int32_t>(bindings.workspace, layout.tile_group);
  auto* tile_limit = at<int32_t>(bindings.workspace, layout.tile_limit);
  auto* permutation = at<int32_t>(bindings.workspace, layout.permuted_to_expanded);
  auto* gather = private_scatter && spec.tokens >= 64
                     ? at<int32_t>(bindings.workspace, layout.gather)
                     : nullptr;
  auto* num_tiles = at<int32_t>(bindings.workspace, layout.num_tiles);
  auto* fc1_fp4 = at<void>(bindings.workspace, layout.fc1_fp4);
  auto* fc1_sf = at<void>(bindings.workspace, layout.fc1_sf);
  const int routes = static_cast<int>(spec.tokens * spec.top_k);
  const auto stream = reinterpret_cast<cudaStream_t>(bindings.stream);
  void* fc2_output = expanded ? bindings.output : at<void>(bindings.workspace, layout.expanded_bf16);
  const size_t live_elements = checked_size_mul(spec.tokens, spec.hidden);
  const size_t expanded_elements = checked_size_mul(static_cast<size_t>(routes), spec.hidden);
  if (expanded_elements > static_cast<size_t>(std::numeric_limits<int64_t>::max())) {
    throw Failure(APXINF_STATUS_INVALID_ARGUMENT, "Edge NVFP4 MoE expanded clear count exceeds int64");
  }
  const size_t blocks = (live_elements - 1) /
                        apxinf::experimental::ordered_route_reduce::kThreads + 1;
  if (blocks > std::numeric_limits<unsigned>::max() ||
      properties.maxGridSize[0] <= 0 || blocks > static_cast<size_t>(properties.maxGridSize[0])) {
    throw Failure(APXINF_STATUS_INVALID_ARGUMENT, "Edge NVFP4 MoE ordered reduction grid is too large");
  }

#if APXINF_MOE_FP16
  if (router_logits) {
    if (spec.tokens != 1 || !supports_decode_setup_prefix(spec)) throw Failure(APXINF_STATUS_INVALID_ARGUMENT, "invalid fused router geometry");
    fused_route_producer::fused_route_setup_kernel<<<1,288,0,stream>>>(router_logits,const_cast<int32_t*>(bindings.expert_ids),const_cast<float*>(bindings.expert_weights),1,256,8,renormalize,
        static_cast<const Storage*>(bindings.input),bindings.input_global_scale,permutation,tile_group,tile_limit,num_tiles,input_fp4,input_sf);
  } else
#endif
  if (spec.tokens <= 4) {
    const int quant_blocks = std::min<int>(routes, properties.multiProcessorCount * 4);
    if (supports_decode_setup_prefix(spec)) {
      small_batch_setup_prefix_kernel<<<quant_blocks + 1, kThreads, 0, stream>>>(
          spec.tokens, spec.top_k, spec.hidden, spec.experts,
          static_cast<const Storage*>(bindings.input), bindings.expert_ids,
          bindings.input_global_scale, permutation, tile_group, tile_limit,
          num_tiles, input_fp4, input_sf);
    } else {
      small_batch_setup_kernel<<<quant_blocks + 1, kThreads, 0, stream>>>(
          spec.tokens, spec.top_k, spec.hidden, spec.experts,
          static_cast<const Storage*>(bindings.input), bindings.expert_ids,
          bindings.input_global_scale, permutation, tile_group, tile_limit,
          num_tiles, input_fp4, input_sf);
    }
#if APXINF_MOE_FP16 && defined(APXINF_NATIVE_FP4_PACKING)
  } else if (expanded && !concurrent && !gather && sm == 110 &&
             spec.hidden == 2048 && spec.tokens >= 64 && spec.tokens <= 384 &&
             reinterpret_cast<uintptr_t>(permutation) % alignof(int4) == 0) {
    // A single CTA can rank up to 12 routes per thread. The other CTAs
    // independently pack the token-major input using the same grid cap.
    const int grid = properties.multiProcessorCount * (kMaxResidentThreadsPerSm / 256);
    apxinf_moe_prepare_short_f16_sm110a(
        spec.tokens, grid, static_cast<const __half*>(bindings.input),
        bindings.expert_ids, bindings.input_global_scale, input_fp4, input_sf,
        layout.permuted_m, permutation, tile_group, tile_limit, num_tiles, stream);
#endif
  } else {
    if (uses_parallel_layout(spec.tokens)) {
      apxinf::experimental::parallel_moe_layout::launch(
          bindings.expert_ids, routes, layout.permuted_m,
          at<int32_t>(bindings.workspace, layout.route_block_counts),
          at<int32_t>(bindings.workspace, layout.route_ranks),
          at<int32_t>(bindings.workspace, layout.route_offsets),
          permutation, tile_group, tile_limit, num_tiles, stream,
          gather, bindings.input_global_scale);
    } else {
      build_layout_kernel<<<1, 256, 3 * spec.experts * sizeof(int32_t), stream>>>(
          bindings.expert_ids, permutation, tile_group, tile_limit, num_tiles,
          routes, spec.experts, layout.permuted_m);
    }
    const int column_threads = spec.hidden / 8;
    const int blocks_per_sm = std::max(1, kMaxResidentThreadsPerSm /
                                             std::min(column_threads, kThreads));
    const int grid = std::min(routes, properties.multiProcessorCount * blocks_per_sm);
#if APXINF_MOE_FP16 && defined(APXINF_NATIVE_FP4_PACKING)
    if (spec.hidden == 2048 && spec.top_k == 8 && spec.tokens > 4 &&
        properties.major == 11 && properties.minor == 0) {
      apxinf_moe_quantize_f16_sm110a(spec.tokens,spec.hidden,grid,
          static_cast<const __half*>(bindings.input),bindings.expert_ids,
          bindings.input_global_scale,input_fp4,input_sf,stream,gather != nullptr);
    } else
#endif
    if (spec.hidden == 2048 && spec.top_k == 8 && spec.tokens >= static_cast<uint32_t>(grid)) {
      const int token_grid = std::min(static_cast<int>(spec.tokens), grid);
#if CUDART_VERSION >= 13020 && !APXINF_MOE_FP16
      if (direct_store) {
        quantize_routed_token_store_kernel<<<token_grid, 256, 0, stream>>>(
            spec.tokens, spec.hidden,
            static_cast<const Storage*>(bindings.input), bindings.expert_ids,
            bindings.input_global_scale, input_fp4, input_sf,
            static_cast<uint16_t*>(fc2_output));
      } else
#endif
      {
        quantize_routed_token_kernel<<<token_grid, 256, 0, stream>>>(
            spec.tokens, spec.hidden,
            static_cast<const Storage*>(bindings.input), bindings.expert_ids,
            bindings.input_global_scale, input_fp4, input_sf);
      }
    } else {
#if CUDART_VERSION >= 13020 && !APXINF_MOE_FP16
      if (direct_store) {
        quantize_routed_store_kernel<<<grid, std::min(column_threads, kThreads), 0, stream>>>(
            spec.tokens, spec.top_k, spec.hidden,
            static_cast<const Storage*>(bindings.input), bindings.expert_ids,
            bindings.input_global_scale, input_fp4, input_sf,
            static_cast<uint16_t*>(fc2_output));
      } else
#endif
      {
        quantize_routed_kernel<<<grid, std::min(column_threads, kThreads), 0, stream>>>(
            spec.tokens, spec.top_k, spec.hidden,
            static_cast<const Storage*>(bindings.input), bindings.expert_ids,
            bindings.input_global_scale, input_fp4, input_sf);
      }
    }
  }
  apxinf::framework::check_cuda(cudaGetLastError());

  const int64_t m = layout.permuted_m;
  const int64_t n1 = 2 * static_cast<int64_t>(spec.intermediate);
  const int32_t pdl = 0;
  int active_clusters = properties.multiProcessorCount;
#if CUDART_VERSION >= 13020 && APXINF_MOE_FP16
  // The caller already captures an independent shared-expert peer. Reserve
  // six SMs for that peer without changing the AOT arithmetic or work items.
  if (concurrent && sm == 110 && properties.multiProcessorCount == 20 &&
      supports_decode_setup_prefix(spec) && spec.tokens == 1) {
    active_clusters = 14;
  }
#endif
  // The short layout assigns every route a distinct expanded row. Its
  // complete-K FC2 writes the rounded contribution directly to that row.
  bool short_store = false;
  bool decode_reduce = false;
#if APXINF_MOE_FP16 && defined(APXINF_NATIVE_FP4_PACKING) && CUDART_VERSION >= 13020
  const auto aligned = [](const void* p) { return reinterpret_cast<uintptr_t>(p) % 16 == 0; };
  // Only the fused router guarantees eight distinct expert tiles with a
  // single live row each. Other callers can supply duplicate expert IDs.
  decode_reduce = router_logits && concurrent && !expanded && sm == 110 &&
                  properties.multiProcessorCount == 20 && spec.tokens == 1 &&
                  supports_decode_setup_prefix(spec) && properties.sharedMemPerBlockOptin >= 193 * 1024 &&
                  aligned(fc1_fp4) && aligned(fc1_sf) && aligned(bindings.fc2_weight) &&
                  aligned(bindings.fc2_scales) && aligned(bindings.output);
  short_store = expanded && !concurrent && !private_scatter && sm == 110 &&
                spec.hidden == 2048 && spec.intermediate == 512 &&
                spec.tokens >= 64 && spec.tokens <= 384 &&
                properties.sharedMemPerBlockOptin >= 217 * 1024 &&
                aligned(permutation) && aligned(fc1_fp4) && aligned(fc1_sf) &&
                aligned(bindings.fc2_weight) && aligned(bindings.fc2_scales) && aligned(fc2_output);
#endif
  int result = cute_dsl_nvfp4_moe_sm110_fc1_swiglu_n128_wrapper(
      &fc1_module, input_fp4, const_cast<void*>(bindings.fc1_weight), input_sf,
      const_cast<void*>(bindings.fc1_scales), fc1_fp4, fc1_sf, fc2_output,
      static_cast<int64_t>(expanded_elements),
      (direct_store || private_scatter || short_store || decode_reduce) ? 0 : 1,
      const_cast<float*>(bindings.fc1_alpha),
      const_cast<float*>(bindings.input_global_scale),
      const_cast<float*>(bindings.down_input_scale), tile_group, tile_limit,
      gather ? gather : permutation, num_tiles, routes, m, n1, spec.hidden, spec.experts,
      active_clusters, pdl, stream);
  if (result != 0) {
    throw Failure(APXINF_STATUS_PROVIDER_ERROR,
                  "Edge NVFP4 MoE FC1 returned " + std::to_string(result));
  }
  apxinf::framework::check_cuda(cudaGetLastError());

#if APXINF_MOE_FP16 && defined(APXINF_NATIVE_FP4_PACKING) && CUDART_VERSION >= 13020
  if (decode_reduce) {
    result = apxinf_moe_decode_fc2_sm110a(
        fc1_fp4, fc1_sf, bindings.fc2_weight, bindings.fc2_scales, bindings.output,
        bindings.fc2_alpha, bindings.down_input_scale, tile_group, permutation,
        bindings.expert_ids, bindings.expert_weights, stream);
    if (result != 0) {
      throw Failure(APXINF_STATUS_PROVIDER_ERROR, "decode FP16 FC2 returned " + std::to_string(result));
    }
    apxinf::framework::check_cuda(cudaGetLastError());
    return;
  }
  if (short_store) {
    result = apxinf_moe_short_fc2_sm110a(
        fc1_fp4, bindings.fc2_weight, fc1_sf, bindings.fc2_scales, fc2_output,
        bindings.fc2_alpha, bindings.down_input_scale, tile_group, tile_limit,
        permutation, num_tiles, bindings.expert_weights, layout.permuted_m,
        properties.multiProcessorCount, stream);
    if (result != 0) {
      throw Failure(APXINF_STATUS_PROVIDER_ERROR, "short FP16 FC2 returned " + std::to_string(result));
    }
    apxinf::framework::check_cuda(cudaGetLastError());
    return;
  }
  if (private_scatter && properties.sharedMemPerBlockOptin >= 217 * 1024 &&
      aligned(permutation) && aligned(fc1_fp4) && aligned(fc1_sf) &&
      aligned(bindings.fc2_weight) && aligned(bindings.fc2_scales) && aligned(fc2_output)) {
    result = apxinf_moe_long_fc2_sm110a(
        bindings.expert_ids, routes, fc1_fp4, bindings.fc2_weight, fc1_sf, bindings.fc2_scales,
        fc2_output, bindings.fc2_alpha, bindings.down_input_scale, tile_group, tile_limit,
        permutation, num_tiles, bindings.expert_weights, layout.permuted_m,
        properties.multiProcessorCount, stream);
    if (result != 0) {
      throw Failure(APXINF_STATUS_PROVIDER_ERROR, "long FP16 FC2 returned " + std::to_string(result));
    }
    apxinf::framework::check_cuda(cudaGetLastError());
    return;
  }
  if (private_scatter) {
    result=apxinf_moe_fp16_private_scatter_launch(fc1_fp4,fc1_sf,bindings.fc2_weight,bindings.fc2_scales,
      fc2_output,at<void>(bindings.workspace,layout.private_scatter),bindings.workspace_bytes-layout.private_scatter,
      layout.tile_entries,spec.hidden,spec.intermediate,bindings.fc2_alpha,bindings.down_input_scale,
      tile_group,num_tiles,permutation,bindings.expert_weights,bindings.expert_ids,routes,spec.experts,
      runtime->device,properties.multiProcessorCount,stream);
    if(result!=0)throw Failure(APXINF_STATUS_PROVIDER_ERROR,"private FP16 FC2 returned "+std::to_string(result));
    apxinf::framework::check_cuda(cudaGetLastError());
    return;
  }
#endif
#if CUDART_VERSION >= 13020 && !APXINF_MOE_FP16
  if (direct_store) {
    result = cute_dsl_nvfp4_moe_sm110_fc2_n128_store_bf16_wrapper(
        &store_module, fc1_fp4, const_cast<void*>(bindings.fc2_weight), fc1_sf,
        const_cast<void*>(bindings.fc2_scales), fc2_output,
        const_cast<float*>(bindings.fc2_alpha),
        const_cast<float*>(bindings.down_input_scale), tile_group, tile_limit,
        permutation, num_tiles, const_cast<float*>(bindings.expert_weights), m,
        spec.hidden, spec.intermediate, spec.experts, routes, 1,
        active_clusters, pdl, stream);
  } else
#endif
  {
    result = cute_dsl_nvfp4_moe_sm110_fc2_n128_bf16_wrapper(
        &fc2_module, fc1_fp4, const_cast<void*>(bindings.fc2_weight), fc1_sf,
        const_cast<void*>(bindings.fc2_scales), fc2_output,
        const_cast<float*>(bindings.fc2_alpha),
        const_cast<float*>(bindings.down_input_scale), tile_group, tile_limit,
        permutation, num_tiles, const_cast<float*>(bindings.expert_weights), m,
        spec.hidden, spec.intermediate, spec.experts, routes, 1,
        active_clusters, pdl, stream);
  }
  if (result != 0) {
    throw Failure(APXINF_STATUS_PROVIDER_ERROR,
                  "Edge NVFP4 MoE FC2 returned " + std::to_string(result));
  }
  apxinf::framework::check_cuda(cudaGetLastError());
  if (expanded) return;
  // FC2 already applied the original route weights. Sum the eight rounded
  // BF16 route contributions once, in fixed FP32 slot order, then RNE BF16.
  apxinf::experimental::ordered_route_reduce::ordered_route_reduce_kernel<Storage><<<
      static_cast<unsigned>(blocks), apxinf::experimental::ordered_route_reduce::kThreads, 0, stream>>>(
      static_cast<const uint16_t*>(fc2_output), static_cast<uint16_t*>(bindings.output),
      nullptr, live_elements, spec.hidden);
  apxinf::framework::check_cuda(cudaGetLastError());
}

}  // namespace

extern "C" apxinf_status_t apxinf_moe_edge_nvfp4_workspace_size(
    const apxinf_moe_edge_nvfp4_spec_t* spec, size_t* workspace_bytes) {
  return apxinf::framework::abi_boundary([&] {
    validate_spec(spec);
    if (workspace_bytes == nullptr) {
      throw Failure(APXINF_STATUS_INVALID_ARGUMENT,
                    "null Edge NVFP4 MoE workspace-size output");
    }
    *workspace_bytes = workspace_layout(*spec).total;
  });
}

extern "C" apxinf_status_t apxinf_moe_edge_nvfp4(
    apxinf_runtime_t runtime, const apxinf_moe_edge_nvfp4_spec_t* spec,
    const apxinf_moe_edge_nvfp4_bindings_t* bindings) {
  return apxinf::framework::abi_boundary([&] {
    validate_spec(spec);
    if (bindings == nullptr) {
      throw Failure(APXINF_STATUS_INVALID_ARGUMENT,
                    "null Edge NVFP4 MoE bindings");
    }
    launch(runtime, *spec, *bindings);
  });
}

#if APXINF_MOE_FP16
// Explicit expanded-output API; original token-major entrypoints are unchanged.
extern "C" apxinf_status_t apxinf_moe_edge_nvfp4_expanded_workspace_size_storage_f16(
    const apxinf_moe_edge_nvfp4_spec_t* spec, size_t* workspace_bytes) {
  return apxinf::framework::abi_boundary([&] {
    validate_spec(spec);
    if (workspace_bytes == nullptr || spec->hidden != 2048 || spec->top_k != 8) {
      throw Failure(APXINF_STATUS_INVALID_ARGUMENT, "invalid expanded FP16 MoE workspace query");
    }
    *workspace_bytes = workspace_layout(*spec, true).total;
  });
}

extern "C" apxinf_status_t apxinf_moe_edge_nvfp4_expanded_storage_f16(
    apxinf_runtime_t runtime, const apxinf_moe_edge_nvfp4_spec_t* spec,
    const apxinf_moe_edge_nvfp4_bindings_t* bindings) {
  return apxinf::framework::abi_boundary([&] {
    validate_spec(spec);
    if (bindings == nullptr || spec->dtype != APXINF_DTYPE_F16 ||
        spec->hidden != 2048 || spec->top_k != 8) {
      throw Failure(APXINF_STATUS_INVALID_ARGUMENT, "invalid expanded FP16 MoE bindings");
    }
    launch(runtime, *spec, *bindings, true);
  });
}
#endif

#if APXINF_MOE_FP16
extern "C" apxinf_status_t apxinf_moe_edge_nvfp4_concurrent(
    apxinf_runtime_t runtime, const apxinf_moe_edge_nvfp4_spec_t* spec,
    const apxinf_moe_edge_nvfp4_bindings_t* bindings) {
  return apxinf::framework::abi_boundary([&] {
    validate_spec(spec);
    if (bindings == nullptr) {
      throw Failure(APXINF_STATUS_INVALID_ARGUMENT,
                    "null Edge NVFP4 MoE bindings");
    }
    launch(runtime, *spec, *bindings, false, true);
  });
}
#endif

#if APXINF_MOE_FP16
extern "C" apxinf_status_t apxinf_moe_edge_nvfp4_routed_storage_f16(apxinf_runtime_t runtime,const apxinf_moe_edge_nvfp4_spec_t* spec,const apxinf_moe_edge_nvfp4_bindings_t* bindings,const void* logits,int renormalize){
 return apxinf::framework::abi_boundary([&]{
  validate_spec(spec);
  if(!bindings||!logits||spec->tokens!=1||!supports_decode_setup_prefix(*spec))throw Failure(APXINF_STATUS_INVALID_ARGUMENT,"invalid fused router bindings");
  launch(runtime,*spec,*bindings,false,true,static_cast<const Storage*>(logits),renormalize!=0);
 });
}
#endif
