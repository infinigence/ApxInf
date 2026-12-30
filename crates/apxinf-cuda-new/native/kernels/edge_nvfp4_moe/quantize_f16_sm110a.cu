// Exact E2M1 packing on SM110a; FP16 prefill activation quantization only.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include "../custom/storage_precision.cuh"
#include <cstdint>
#include <cmath>
using Storage=__half;
using StoragePair=__half2;
using Precision=apxinf::cuda_new::StoragePrecision<Storage>;
namespace {
constexpr int kSfVecSize=16;
constexpr float kSfScaleEpsilon=1.0e-20f;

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
    unsigned short native;
    asm("{ .reg .b8 packed; cvt.rn.satfinite.e2m1x2.f32 packed, %2, %1; mov.b16 %0, {packed, 0}; }"
        : "=h"(native) : "f"(values[i].x), "f"(values[i].y));
    uint8_t byte = static_cast<uint8_t>(native);
    const uint8_t signs = ((__float_as_uint(values[i].x) >> 28) & 8) |
                           ((__float_as_uint(values[i].y) >> 24) & 128);
    byte = (byte & 0x77) | signs;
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
template<bool Compact>
__device__ __forceinline__ void pack_tokens(
    int tokens, int hidden, const Storage* input,
    const int32_t* expert_ids, const float* expert_scales,
    uint32_t* output_fp4, uint8_t* output_sf, int start, int step) {
  constexpr int kTopK = 8;
  const int lane = threadIdx.x & 31;
  for (int token = start; token < tokens; token += step) {
    const int64_t first_row = static_cast<int64_t>(token) * kTopK;
    const float scale = expert_scales[expert_ids[first_row + (lane & (kTopK - 1))]];
    if constexpr (Compact) {
      // All warps see the same eight scales. Pack each distinct row once,
      // keeping the common first row contiguous across tokens.
      unsigned leaders = __ballot_sync(0xffffffff,
          lane == __ffs(__match_any_sync(0xffffffff, __float_as_uint(scale))) - 1);
      while (leaders) {
        const int slot = __ffs(leaders) - 1;
        const int64_t row = static_cast<int64_t>(slot) * tokens + token;
        quantize_row(input + static_cast<int64_t>(token) * hidden, hidden,
                     __shfl_sync(0xffffffff, scale, slot),
                     output_fp4 + row * hidden / 8,
                     output_sf + row * hidden / kSfVecSize);
        leaders &= leaders - 1;
      }
      continue;
    }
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

template<bool Compact>
__global__ __launch_bounds__(512, 4) void quantize_routed_token_kernel(
    int tokens, int hidden, const Storage* input,
    const int32_t* expert_ids, const float* expert_scales,
    uint32_t* output_fp4, uint8_t* output_sf) {
  pack_tokens<Compact>(tokens, hidden, input, expert_ids, expert_scales,
                       output_fp4, output_sf, blockIdx.x, gridDim.x);
}

// Each warp owns a contiguous range of routes. Within a warp use match
// masks to preserve slot order even when many tokens select one expert.
template<int Items>
__device__ __forceinline__ void short_layout(
    const int* ids, int routes, int padded, int* permutation,
    int* groups, int* limits, int* num_tiles) {
  __shared__ int counts[8][256];
  __shared__ int totals[8];
  const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
  const int base = warp * (32 * Items) + lane;
  for (int i = tid; i < padded / 4; i += 256)
    reinterpret_cast<int4*>(permutation)[i] = make_int4(-1, -1, -1, -1);
#pragma unroll
  for (int w = 0; w < 8; ++w) counts[w][tid] = 0;
  __syncthreads();
  int experts[Items], ranks[Items];
#pragma unroll
  for (int j = 0; j < Items; ++j) {
    const int row = base + 32 * j;
    const int id = row < routes ? ids[row] : -1;
    experts[j] = id;
    const unsigned peers = __match_any_sync(0xffffffff, id);
    const unsigned lower = peers & ((1u << lane) - 1);
    const int prior = id >= 0 ? counts[warp][id] : 0;
    ranks[j] = prior + __popc(lower);
    __syncwarp();
    if (id >= 0 && !lower) counts[warp][id] = prior + __popc(peers);
    __syncwarp();
  }
  __syncthreads();
  int count = 0;
#pragma unroll
  for (int w = 0; w < 8; ++w) {
    const int n = counts[w][tid];
    counts[w][tid] = count;
    count += n;
  }
  const int tiles = (count + 127) / 128;
  int sum = tiles;
#pragma unroll
  for (int d = 1; d < 32; d *= 2) {
    int x = __shfl_up_sync(0xffffffff, sum, d);
    if (lane >= d) sum += x;
  }
  if (lane == 31) totals[warp] = sum;
  __syncthreads();
  int first = sum - tiles;
#pragma unroll
  for (int w = 0; w < 8; ++w)
    if (warp > w) first += totals[w];
  if (tid == 255) *num_tiles = first + tiles;
  for (int t = 0; t < tiles; ++t) {
    groups[first + t] = tid;
    limits[first + t] = first * 128 + min(count, (t + 1) * 128);
  }
#pragma unroll
  for (int w = 0; w < 8; ++w) counts[w][tid] += first * 128;
  __syncthreads();
#pragma unroll
  for (int j = 0; j < Items; ++j)
    if (experts[j] >= 0)
      permutation[counts[warp][experts[j]] + ranks[j]] = base + 32 * j;
}

template<int Items>
__global__ void prepare_short_routes(
    int tokens, const Storage* input, const int* ids, const float* scales,
    uint32_t* packed, uint8_t* sf, int padded, int* permutation,
    int* groups, int* limits, int* num_tiles) {
  if (blockIdx.x == 0) {
    short_layout<Items>(ids, tokens * 8, padded, permutation, groups, limits, num_tiles);
    return;
  }
  pack_tokens<false>(tokens, 2048, input, ids, scales, packed, sf,
                     blockIdx.x - 1, gridDim.x - 1);
}


}
extern "C" void apxinf_moe_quantize_f16_sm110a(
 int tokens,int hidden,int grid,const __half* input,const int32_t* ids,
 const float* scales,uint32_t* packed,uint8_t* sf,cudaStream_t stream,bool compact) {
 if(tokens>=64) {
  const int token_grid = tokens < grid ? tokens : grid;
  if (compact)
   quantize_routed_token_kernel<true><<<token_grid,256,0,stream>>>(tokens,hidden,input,ids,scales,packed,sf);
  else
   quantize_routed_token_kernel<false><<<token_grid,256,0,stream>>>(tokens,hidden,input,ids,scales,packed,sf);
 } else {
  quantize_routed_kernel<<<grid,256,0,stream>>>(tokens,8,hidden,input,ids,scales,packed,sf);
 }
}

extern "C" void apxinf_moe_prepare_short_f16_sm110a(
    int tokens, int grid, const __half* input, const int* ids,
    const float* scales, uint32_t* packed, uint8_t* sf, int padded,
    int* permutation, int* groups, int* limits, int* num_tiles, cudaStream_t stream) {
  const int blocks = min(tokens, grid) + 1;
  auto kernel = tokens <= 128 ? prepare_short_routes<4> : prepare_short_routes<12>;
  kernel<<<blocks, 256, 0, stream>>>(tokens, input, ids, scales, packed, sf,
                                    padded, permutation, groups, limits, num_tiles);
}

#if CUDART_VERSION >= 13020
#include "decode_fc2_sm110a.cuh"
#include "short_fc2_sm110a.cuh"
#include "fp16_private_scatter_sm110a.cuh"
#endif
