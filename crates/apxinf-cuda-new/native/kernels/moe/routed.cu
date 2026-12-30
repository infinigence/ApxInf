// Adapted from ApxInf Final 96c62086b4c12fa5ba6a477dbc7d9afab59e1fcf; W4A16 baseline only.
#include "../../include/apxinf_cuda/moe.h"
#include "../../framework/runtime_internal.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cfloat>
#include <cmath>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <type_traits>
#include "../edge_nvfp4_moe/ordered_route_reduce.cuh"
#if CUDART_VERSION >= 12080
#include "../custom/swiglu_nvfp4_decode.cuh"
#endif
#include "../../include/apxinf_cuda/mlp.h"

namespace apxinf::cuda_new::moe_launch {
namespace {

using apxinf::framework::Failure;

constexpr int kThreads = 256;
constexpr int kMaxBlocks = 4096;
constexpr int kMaxExperts = 256;
constexpr int kMaxTopK = 8;
constexpr int kNvfp4RowMajorScales = 1;
constexpr int kWarpSize = 32;
constexpr int kWarpsPerBlock = kThreads / kWarpSize;
constexpr size_t kMaxCachedActivationBytes = 32 * 1024;
static_assert(kThreads % kWarpSize == 0,
              "routed NVFP4 tile must contain whole warps");

template <class T>
__device__ float as_float(T value);

template <>
__device__ float as_float<float>(float value) {
  return value;
}

template <>
__device__ float as_float<__half>(__half value) {
  return __half2float(value);
}

template <>
__device__ float as_float<__nv_bfloat16>(__nv_bfloat16 value) {
  return __bfloat162float(value);
}

template <class T>
__device__ T from_float(float value);

template <>
__device__ float from_float<float>(float value) {
  return value;
}

template <>
__device__ __half from_float<__half>(float value) {
  return __float2half_rn(value);
}

template <>
__device__ __nv_bfloat16 from_float<__nv_bfloat16>(float value) {
  return __float2bfloat16_rn(value);
}

// Encode the routing order once per lane. Padding sorts below every valid
// expert, even NaN. Equal values (including signed zeros) prefer smaller IDs.
__device__ uint64_t route_key(float value, int id, int experts) {
  if (id >= experts) return 0;
  const uint32_t bits = __float_as_uint(value == 0.0f ? 0.0f : value);
  const uint32_t rank = isnan(value) ? 0u :
      ((bits >> 31) ? ~bits : (bits ^ 0x80000000u));
  return (static_cast<uint64_t>(rank) << 32) | ~static_cast<uint32_t>(id);
}

template <class T>
__global__ void route_topk_kernel(const T* __restrict__ logits,
                                  int32_t* __restrict__ expert_ids,
                                  float* __restrict__ expert_weights,
                                  int tokens, int experts, int top_k,
                                  bool renormalize) {
  const int token = blockIdx.x;
  if (token >= tokens) return;

  const T* row = logits + static_cast<int64_t>(token) * experts;
  __shared__ float probabilities[kMaxExperts];
  __shared__ uint64_t exchange[kThreads];
  __shared__ float maxima[kWarpsPerBlock];
  __shared__ float maximum;
  __shared__ float denominator;

  const int expert = threadIdx.x;
  const float value = expert < experts ? as_float(row[expert]) : -FLT_MAX;
  uint64_t key = route_key(value, expert, experts);
  float peak = fmaxf(value, -FLT_MAX);
  for (int delta = 16; delta; delta >>= 1) {
    peak = fmaxf(peak, __shfl_down_sync(0xffffffffu, peak, delta));
  }
  if (expert % kWarpSize == 0) maxima[expert / kWarpSize] = peak;
  __syncthreads();
  if (expert == 0) {
    float max_value = maxima[0];
    for (int i = 1; i < kWarpsPerBlock; ++i) max_value = fmaxf(max_value, maxima[i]);
    maximum = max_value;
  }
  __syncthreads();

  // Compute independent exponentials in parallel, but retain the original
  // expert-order sum for numerically stable serving output.
  if (expert < experts) {
    probabilities[expert] = expf(value - maximum);
  }
  __syncthreads();

  if (expert == 0) {
    float sum = 0.0f;
    for (int candidate = 0; candidate < experts; ++candidate) {
      sum += probabilities[candidate];
    }
    denominator = sum;
  }
  __syncthreads();

  // Bitonic network. Only cross-warp exchanges need block barriers.
  #pragma unroll
  for (int width = 2; width <= kThreads; width <<= 1) {
    #pragma unroll
    for (int stride = width >> 1; stride > 0; stride >>= 1) {
      uint64_t peer;
      if (stride >= kWarpSize) {
        exchange[expert] = key;
        __syncthreads();
        peer = exchange[expert ^ stride];
        __syncthreads();
      } else {
        peer = __shfl_xor_sync(0xffffffffu, key, stride);
      }
      const bool take_max = ((expert & width) == 0) == ((expert & stride) == 0);
      if (take_max ? peer > key : peer < key) key = peer;
    }
  }
  if (expert < top_k) exchange[expert] = key;
  __syncthreads();
  if (expert != 0) return;

  int indices[kMaxTopK];
  float selected_sum = 0.0f;
  float weights[kMaxTopK];
  for (int slot = 0; slot < top_k; ++slot) {
    indices[slot] = static_cast<int>(~static_cast<uint32_t>(exchange[slot]));
    weights[slot] = probabilities[indices[slot]] / denominator;
    selected_sum += weights[slot];
  }
  const int64_t output = static_cast<int64_t>(token) * top_k;
  for (int slot = 0; slot < top_k; ++slot) {
    expert_ids[output + slot] = indices[slot];
    expert_weights[output + slot] =
        renormalize ? weights[slot] / selected_sum : weights[slot];
  }
}

__global__ void route_top8_warp_kernel(const __half* __restrict__ logits,int* __restrict__ ids,float* __restrict__ weights,int tokens,bool renormalize){
 int token=blockIdx.x*(blockDim.x/32)+threadIdx.x/32,lane=threadIdx.x%32;if(token>=tokens)return;
 __shared__ float probabilities[8][256];
 int warp=threadIdx.x/32;float values[8],maximum=-FLT_MAX;uint32_t keys[8];
 #pragma unroll
 for(int piece=0;piece<8;piece++){
  int expert=piece*32+lane;float value=__half2float(logits[token*256+expert]);values[piece]=value;unsigned bits=__half_as_ushort(logits[token*256+expert]);
  if(value==0.f)bits=0;
  unsigned rank=isnan(value)?0u:((bits&0x8000u)?((~bits)&0xffffu):(bits^0x8000u));
  keys[piece]=(rank<<9)|(256-expert);
  float peak=fmaxf(value,-FLT_MAX);
  #pragma unroll
  for(int off=16;off>0;off>>=1)peak=fmaxf(peak,__shfl_down_sync(0xffffffffu,peak,off));
  peak=__shfl_sync(0xffffffffu,peak,0);maximum=piece==0?peak:fmaxf(maximum,peak);
 }
 #pragma unroll
 for(int piece=0;piece<8;piece++)probabilities[warp][piece*32+lane]=expf(values[piece]-maximum);
 __syncwarp();float denominator=0.f;if(lane==0){for(int i=0;i<256;i++)denominator+=probabilities[warp][i];}denominator=__shfl_sync(0xffffffffu,denominator,0);
 float selected[8],sum=0.f;int indices[8];
 #pragma unroll
 for(int slot=0;slot<8;slot++){
  uint32_t local=0;
  #pragma unroll
  for(int piece=0;piece<8;piece++)local=keys[piece]>local?keys[piece]:local;
  uint32_t best=__reduce_max_sync(0xffffffffu,local);int index=256-int(best&511u);
  #pragma unroll
  for(int piece=0;piece<8;piece++)if(keys[piece]==best)keys[piece]=0;
  if(lane==0){indices[slot]=index;selected[slot]=probabilities[warp][index]/denominator;sum+=selected[slot];}
 }
 if(lane==0){for(int slot=0;slot<8;slot++){ids[token*8+slot]=indices[slot];weights[token*8+slot]=renormalize?selected[slot]/sum:selected[slot];}}
}

__global__ void build_assignments_kernel(
    const int32_t* __restrict__ expert_ids,
    const float* __restrict__ expert_weights,
    int32_t* __restrict__ assignment_expert_ids,
    int32_t* __restrict__ assignment_token_ids,
    int32_t* __restrict__ assignment_slots,
    int32_t* __restrict__ token_assignment_indices,
    float* __restrict__ assignment_weights,
    int32_t* __restrict__ expert_offsets, int tokens, int experts, int top_k) {
  if (blockIdx.x != 0 || threadIdx.x != 0) return;
  int cursor = 0;
  for (int expert = 0; expert < experts; ++expert) {
    expert_offsets[expert] = cursor;
    for (int token = 0; token < tokens; ++token) {
      const int token_offset = token * top_k;
      for (int slot = 0; slot < top_k; ++slot) {
        const int route = token_offset + slot;
        if (expert_ids[route] != expert) continue;
        assignment_expert_ids[cursor] = expert;
        assignment_token_ids[cursor] = token;
        assignment_slots[cursor] = slot;
        token_assignment_indices[token_offset + slot] = cursor;
        assignment_weights[cursor] = expert_weights[route];
        ++cursor;
      }
    }
  }
  expert_offsets[experts] = cursor;
}

__device__ __forceinline__ float decode_e2m1(uint8_t code) {
  float magnitude = 0.0f;
  switch (code & 0x7U) {
    case 1:
      magnitude = 0.5f;
      break;
    case 2:
      magnitude = 1.0f;
      break;
    case 3:
      magnitude = 1.5f;
      break;
    case 4:
      magnitude = 2.0f;
      break;
    case 5:
      magnitude = 3.0f;
      break;
    case 6:
      magnitude = 4.0f;
      break;
    case 7:
      magnitude = 6.0f;
      break;
  }
  return (code & 0x8U) != 0 ? -magnitude : magnitude;
}

__device__ __forceinline__ float decode_e4m3_nonnegative(uint8_t code) {
  code &= 0x7fU;
  if (code == 0x7fU) return __int_as_float(0x7fffffff);
  const int exponent = (code >> 3) & 0x0f;
  const float fraction = static_cast<float>(code & 0x07U);
  if (exponent == 0) return fraction * 0.001953125f;
  return (1.0f + fraction * 0.125f) *
         exp2f(static_cast<float>(exponent - 7));
}

// Accumulate the two E2M1 values stored in one byte.  Adjacent warp lanes read
// adjacent packed bytes, unlike the scalar-output candidate where adjacent
// threads walked distinct output rows and generated strided global loads.
__device__ __forceinline__ float nvfp4_pair_dot(
    const uint8_t* __restrict__ packed,
    const uint8_t* __restrict__ scales, const float* __restrict__ alpha,
    int expert, int output, int pair, int outputs, int inputs, int block_size,
    float activation_low, float activation_high) {
  const int64_t row = static_cast<int64_t>(expert) * outputs + output;
  const uint8_t codes = packed[row * (inputs / 2) + pair];
  const uint8_t scale_code =
      scales[row * (inputs / block_size) + (pair * 2) / block_size];
  const float scale = decode_e4m3_nonnegative(scale_code) * alpha[expert];
  return activation_low * (decode_e2m1(codes & 0x0fU) * scale) +
         activation_high * (decode_e2m1(codes >> 4) * scale);
}

__device__ __forceinline__ float warp_sum(float value) {
#pragma unroll
  for (int offset = kWarpSize / 2; offset > 0; offset /= 2) {
    value += __shfl_down_sync(0xffffffffU, value, offset);
  }
  return value;
}

__device__ __forceinline__ float stable_sigmoid(float value) {
  if (value >= 0.0f) return 1.0f / (1.0f + expf(-value));
  const float exponential = expf(value);
  return exponential / (1.0f + exponential);
}

// One warp owns one output element and reduces K across its 32 lanes.  A block
// therefore computes an eight-output tile.  This keeps the checkpoint's native
// [expert, output, packed-K] layout and avoids materializing dequantized weights.
__global__ void nvfp4_swiglu_warp_kernel(
    const __nv_bfloat16* __restrict__ input,
    const int32_t* __restrict__ assignment_expert_ids,
    const int32_t* __restrict__ assignment_token_ids,
    const uint8_t* __restrict__ gate_weight,
    const uint8_t* __restrict__ gate_scales,
    const float* __restrict__ gate_alpha,
    const uint8_t* __restrict__ up_weight,
    const uint8_t* __restrict__ up_scales,
    const float* __restrict__ up_alpha,
    __nv_bfloat16* __restrict__ intermediate_output, int rows, int tokens,
    int experts, int hidden, int intermediate, int block_size, bool routed,
    bool cache_activation) {
  extern __shared__ __nv_bfloat16 shared_activation[];
  const int warp = threadIdx.x / kWarpSize;
  const int lane = threadIdx.x % kWarpSize;
  const int output_tiles =
      (intermediate + kWarpsPerBlock - 1) / kWarpsPerBlock;
  const int64_t tile_count = static_cast<int64_t>(rows) * output_tiles;
  for (int64_t tile = blockIdx.x; tile < tile_count; tile += gridDim.x) {
    const int row = static_cast<int>(tile / output_tiles);
    const int output =
        static_cast<int>(tile % output_tiles) * kWarpsPerBlock + warp;
    const int expert = routed ? assignment_expert_ids[row] : 0;
    const int token = routed ? assignment_token_ids[row] : row;
    const bool valid_route = expert >= 0 && expert < experts && token >= 0 &&
                             token < tokens;
    if (cache_activation) {
      for (int64_t feature = threadIdx.x; feature < hidden; feature += blockDim.x) {
        shared_activation[feature] =
            valid_route
                ? input[static_cast<int64_t>(token) * hidden + feature]
                : __float2bfloat16(0.0f);
      }
      __syncthreads();
    }
    if (output < intermediate) {
      if (!valid_route) {
        if (lane == 0) {
          intermediate_output[static_cast<int64_t>(row) * intermediate +
                              output] = __float2bfloat16(0.0f);
        }
      } else {
        float gate = 0.0f;
        float up = 0.0f;
        const int pairs = hidden / 2;
        const __nv_bfloat16* activation =
            cache_activation
                ? shared_activation
                : input + static_cast<int64_t>(token) * hidden;
        for (int pair = lane; pair < pairs; pair += kWarpSize) {
          const int feature = pair * 2;
          const float activation_low = __bfloat162float(activation[feature]);
          const float activation_high =
              __bfloat162float(activation[feature + 1]);
          gate += nvfp4_pair_dot(
              gate_weight, gate_scales, gate_alpha, expert, output, pair,
              intermediate, hidden, block_size, activation_low,
              activation_high);
          up += nvfp4_pair_dot(
              up_weight, up_scales, up_alpha, expert, output, pair,
              intermediate, hidden, block_size, activation_low,
              activation_high);
        }
        gate = warp_sum(gate);
        up = warp_sum(up);
        if (lane == 0) {
          gate = __bfloat162float(__float2bfloat16(gate));
          up = __bfloat162float(__float2bfloat16(up));
          intermediate_output[static_cast<int64_t>(row) * intermediate +
                              output] =
              __float2bfloat16((gate * stable_sigmoid(gate)) * up);
        }
      }
    }
    if (cache_activation) __syncthreads();
  }
}

__global__ void nvfp4_down_warp_kernel(
    const __nv_bfloat16* __restrict__ intermediate_input,
    const int32_t* __restrict__ assignment_expert_ids,
    const uint8_t* __restrict__ down_weight,
    const uint8_t* __restrict__ down_scales,
    const float* __restrict__ down_alpha,
    __nv_bfloat16* __restrict__ output, int rows, int experts, int hidden,
    int intermediate, int block_size, bool routed, bool cache_activation) {
  extern __shared__ __nv_bfloat16 shared_activation[];
  const int warp = threadIdx.x / kWarpSize;
  const int lane = threadIdx.x % kWarpSize;
  const int output_tiles =
      (hidden + kWarpsPerBlock - 1) / kWarpsPerBlock;
  const int64_t tile_count = static_cast<int64_t>(rows) * output_tiles;
  for (int64_t tile = blockIdx.x; tile < tile_count; tile += gridDim.x) {
    const int row = static_cast<int>(tile / output_tiles);
    const int output_feature =
        static_cast<int>(tile % output_tiles) * kWarpsPerBlock + warp;
    const int expert = routed ? assignment_expert_ids[row] : 0;
    if (cache_activation) {
      for (int64_t feature = threadIdx.x; feature < intermediate;
           feature += blockDim.x) {
        shared_activation[feature] =
            intermediate_input[static_cast<int64_t>(row) * intermediate +
                               feature];
      }
      __syncthreads();
    }
    if (output_feature < hidden) {
      if (expert < 0 || expert >= experts) {
        if (lane == 0) {
          output[static_cast<int64_t>(row) * hidden + output_feature] =
              __float2bfloat16(0.0f);
        }
      } else {
        float result = 0.0f;
        const int pairs = intermediate / 2;
        const __nv_bfloat16* activation =
            cache_activation
                ? shared_activation
                : intermediate_input +
                      static_cast<int64_t>(row) * intermediate;
        for (int pair = lane; pair < pairs; pair += kWarpSize) {
          const int feature = pair * 2;
          result += nvfp4_pair_dot(
              down_weight, down_scales, down_alpha, expert, output_feature,
              pair, hidden, intermediate, block_size,
              __bfloat162float(activation[feature]),
              __bfloat162float(activation[feature + 1]));
        }
        result = warp_sum(result);
        if (lane == 0) {
          output[static_cast<int64_t>(row) * hidden + output_feature] =
              __float2bfloat16(result);
        }
      }
    }
    if (cache_activation) __syncthreads();
  }
}

template <class T>
__global__ void combine_kernel(
    const T* __restrict__ assignment_output,
    const float* __restrict__ assignment_weights,
    const int32_t* __restrict__ token_assignment_indices,
    const T* __restrict__ shared_output,
    const T* __restrict__ shared_gate_logits, T* __restrict__ output,
    int tokens, int top_k, int hidden) {
  const int token = static_cast<int>(blockIdx.x);
  if (token >= tokens) return;

  // The inverse map points from the token-major route slots back into the
  // expert-major output. Sorting those row indices reproduces the legacy
  // expert-major accumulation order exactly while reducing each output from
  // a scan over every route in the batch to just this token's top-k routes.
  __shared__ int route_rows[kMaxTopK];
  if (threadIdx.x < top_k) {
    route_rows[threadIdx.x] =
        token_assignment_indices[token * top_k + threadIdx.x];
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    for (int index = 1; index < top_k; ++index) {
      const int value = route_rows[index];
      int cursor = index;
      while (cursor > 0 && route_rows[cursor - 1] > value) {
        route_rows[cursor] = route_rows[cursor - 1];
        --cursor;
      }
      route_rows[cursor] = value;
    }
  }
  __syncthreads();

  for (int64_t dimension = threadIdx.x; dimension < hidden;
       dimension += blockDim.x) {
    float result = 0.0f;
    for (int slot = 0; slot < top_k; ++slot) {
      const int route = route_rows[slot];
      if (route < 0 || route >= tokens * top_k) {
        result = nanf("");
        continue;
      }
      result += assignment_weights[route] *
                as_float(assignment_output[static_cast<int64_t>(route) *
                                           hidden + dimension]);
    }
    const float gate_logit = as_float(shared_gate_logits[token]);
    const float gate = gate_logit >= 0.0f
                           ? 1.0f / (1.0f + expf(-gate_logit))
                           : expf(gate_logit) / (1.0f + expf(gate_logit));
    result += gate * as_float(
                         shared_output[static_cast<int64_t>(token) * hidden +
                                       dimension]);
    output[static_cast<int64_t>(token) * hidden + dimension] =
        from_float<T>(result);
  }
}

template <class T>
__global__ void add_shared_kernel(
    const T* __restrict__ routed_output,
    const T* __restrict__ shared_output,
    const T* __restrict__ shared_gate_logits, T* __restrict__ output,
    int tokens, int hidden) {
  const int token = static_cast<int>(blockIdx.x);
  if (token >= tokens) return;
  const float gate_logit = as_float(shared_gate_logits[token]);
  const float gate = gate_logit >= 0.0f
                         ? 1.0f / (1.0f + expf(-gate_logit))
                         : expf(gate_logit) / (1.0f + expf(gate_logit));
  for (int64_t dimension = threadIdx.x; dimension < hidden;
       dimension += blockDim.x) {
    const int64_t offset = static_cast<int64_t>(token) * hidden + dimension;
    output[offset] = from_float<T>(as_float(routed_output[offset]) +
                                   gate * as_float(shared_output[offset]));
  }
}

__global__ void add_shared_residual_vector_kernel(const __half* __restrict__ routed,
const __half* __restrict__ shared,const __half* __restrict__ gates,__half* __restrict__ output){
 const int token=blockIdx.x;const int idx=token*256+threadIdx.x;
 const float logit=__half2float(gates[token]);
 const float gate=logit>=0.0f?1.0f/(1.0f+expf(-logit)):expf(logit)/(1.0f+expf(logit));
 uint4 r=reinterpret_cast<const uint4*>(routed)[idx];
 uint4 sh=reinterpret_cast<const uint4*>(shared)[idx];
 uint4 out=reinterpret_cast<uint4*>(output)[idx];
 const __half*rp=reinterpret_cast<const __half*>(&r);const __half*sp=reinterpret_cast<const __half*>(&sh);__half*op=reinterpret_cast<__half*>(&out);
 #pragma unroll
 for(int i=0;i<8;i++){
 const __half rounded=__float2half_rn(__half2float(rp[i])+gate*__half2float(sp[i]));
 op[i]=__float2half_rn(__half2float(op[i])+__half2float(rounded));
 }
 reinterpret_cast<uint4*>(output)[idx]=out;
}

template <class T>
__global__ void add_shared_residual_kernel(
    const T* __restrict__ routed_output,
    const T* __restrict__ shared_output,
    const T* __restrict__ shared_gate_logits, T* __restrict__ output,
    int tokens, int hidden) {
  const int token = static_cast<int>(blockIdx.x);
  if (token >= tokens) return;
  const float gate_logit = as_float(shared_gate_logits[token]);
  const float gate = gate_logit >= 0.0f
                         ? 1.0f / (1.0f + expf(-gate_logit))
                         : expf(gate_logit) / (1.0f + expf(gate_logit));
  for (int64_t dimension = threadIdx.x; dimension < hidden;
       dimension += blockDim.x) {
    const int64_t offset = static_cast<int64_t>(token) * hidden + dimension;
    const T rounded = from_float<T>(as_float(routed_output[offset]) +
                                   gate * as_float(shared_output[offset]));
    output[offset] = from_float<T>(as_float(output[offset]) + as_float(rounded));
  }
}

void validate_route_spec(const apxinf_moe_route_spec_t& spec) {
  if (spec.version != APXINF_MOE_ROUTE_SPEC_VERSION ||
      (spec.logits_dtype != APXINF_DTYPE_F32 &&
       spec.logits_dtype != APXINF_DTYPE_F16 &&
       spec.logits_dtype != APXINF_DTYPE_BF16) ||
      spec.tokens == 0 || spec.tokens > INT32_MAX || spec.experts == 0 ||
      spec.experts > kMaxExperts || spec.top_k == 0 ||
      spec.top_k > kMaxTopK || spec.top_k > spec.experts ||
      static_cast<uint64_t>(spec.tokens) * spec.top_k > INT32_MAX ||
      spec.renormalize > 1) {
    throw Failure(APXINF_STATUS_INVALID_ARGUMENT, "invalid routed-MoE route Spec");
  }
}

void validate_combine_spec(const apxinf_moe_combine_spec_t& spec) {
  if (spec.version != APXINF_MOE_COMBINE_SPEC_VERSION ||
      (spec.dtype != APXINF_DTYPE_F32 && spec.dtype != APXINF_DTYPE_F16 &&
       spec.dtype != APXINF_DTYPE_BF16) ||
      spec.tokens == 0 || spec.tokens > INT32_MAX || spec.routes == 0 ||
      spec.routes > INT32_MAX || spec.top_k == 0 || spec.top_k > kMaxTopK ||
      static_cast<uint64_t>(spec.tokens) * spec.top_k != spec.routes ||
      spec.hidden == 0 || spec.hidden > INT32_MAX) {
    throw Failure(APXINF_STATUS_INVALID_ARGUMENT,
                  "invalid routed-MoE combine Spec");
  }
}

void validate_nvfp4_experts_spec(
    const apxinf_moe_nvfp4_experts_spec_t& spec) {
  if (spec.version != APXINF_MOE_NVFP4_EXPERTS_SPEC_VERSION ||
      spec.dtype != APXINF_DTYPE_BF16 || spec.tokens == 0 ||
      spec.tokens > INT32_MAX || spec.routes == 0 || spec.routes > INT32_MAX ||
      spec.experts == 0 || spec.experts > kMaxExperts || spec.hidden == 0 ||
      spec.hidden > INT32_MAX || spec.intermediate == 0 ||
      spec.intermediate > INT32_MAX || spec.block_size != 16 ||
      spec.hidden % 16 != 0 || spec.intermediate % 16 != 0 ||
      spec.scale_layout != kNvfp4RowMajorScales) {
    throw Failure(APXINF_STATUS_INVALID_ARGUMENT,
                  "invalid routed-MoE NVFP4 experts Spec");
  }
}

int blocks_for(int64_t count) {
  const int64_t blocks = (count + kThreads - 1) / kThreads;
  if (blocks < 1) return 1;
  return static_cast<int>(blocks < kMaxBlocks ? blocks : kMaxBlocks);
}

int blocks_for_output_tiles(int rows, int outputs) {
  const int64_t tiles_per_row =
      (static_cast<int64_t>(outputs) + kWarpsPerBlock - 1) /
      kWarpsPerBlock;
  const int64_t blocks = static_cast<int64_t>(rows) * tiles_per_row;
  if (blocks < 1) return 1;
  return static_cast<int>(blocks < kMaxBlocks ? blocks : kMaxBlocks);
}

template <class T>
cudaError_t launch_route_topk(const apxinf_moe_route_spec_t& spec,
                              const apxinf_moe_route_bindings_t& bindings) {
  auto stream = static_cast<cudaStream_t>(bindings.stream);
  // A warp selects the same ordered top-eight keys without sorting the
  // remaining experts. Retain the original expert-order softmax sum.
  if constexpr (std::is_same_v<T, __half>) {
    if (spec.tokens > 4 && spec.experts == 256 && spec.top_k == 8) {
      route_top8_warp_kernel<<<static_cast<int>((spec.tokens + 3) / 4), 128, 0, stream>>>(
          static_cast<const __half*>(bindings.logits), bindings.expert_ids,
          bindings.expert_weights, static_cast<int>(spec.tokens),
          spec.renormalize != 0);
      return cudaGetLastError();
    }
  }
  route_topk_kernel<T><<<static_cast<int>(spec.tokens), kThreads, 0, stream>>>(
      static_cast<const T*>(bindings.logits), bindings.expert_ids,
      bindings.expert_weights, static_cast<int>(spec.tokens),
      static_cast<int>(spec.experts), static_cast<int>(spec.top_k),
      spec.renormalize != 0);
  return cudaGetLastError();
}

template <class T>
cudaError_t launch_route(const apxinf_moe_route_spec_t& spec,
                         const apxinf_moe_route_bindings_t& bindings) {
  auto stream = static_cast<cudaStream_t>(bindings.stream);
  cudaError_t status = launch_route_topk<T>(spec, bindings);
  if (status != cudaSuccess) return status;
  build_assignments_kernel<<<1, 1, 0, stream>>>(
      bindings.expert_ids, bindings.expert_weights,
      bindings.assignment_expert_ids, bindings.assignment_token_ids,
      bindings.assignment_slots, bindings.token_assignment_indices,
      bindings.assignment_weights,
      bindings.expert_offsets, static_cast<int>(spec.tokens),
      static_cast<int>(spec.experts), static_cast<int>(spec.top_k));
  return cudaGetLastError();
}

template <class T>
cudaError_t launch_combine(const apxinf_moe_combine_spec_t& spec,
                           const apxinf_moe_combine_bindings_t& bindings) {
  combine_kernel<T><<<static_cast<int>(spec.tokens), kThreads, 0,
                      static_cast<cudaStream_t>(bindings.stream)>>>(
      static_cast<const T*>(bindings.assignment_output),
      bindings.assignment_weights, bindings.token_assignment_indices,
      static_cast<const T*>(bindings.shared_output),
      static_cast<const T*>(bindings.shared_gate_logits),
      static_cast<T*>(bindings.output), static_cast<int>(spec.tokens),
      static_cast<int>(spec.top_k), static_cast<int>(spec.hidden));
  return cudaGetLastError();
}

template <class T>
cudaError_t launch_add_shared(
    const apxinf_moe_combine_spec_t& spec,
    const apxinf_moe_add_shared_bindings_t& bindings) {
  add_shared_kernel<T><<<static_cast<int>(spec.tokens), kThreads, 0,
                         static_cast<cudaStream_t>(bindings.stream)>>>(
      static_cast<const T*>(bindings.routed_output),
      static_cast<const T*>(bindings.shared_output),
      static_cast<const T*>(bindings.shared_gate_logits),
      static_cast<T*>(bindings.output), static_cast<int>(spec.tokens),
      static_cast<int>(spec.hidden));
  return cudaGetLastError();
}

template <class T>
cudaError_t launch_add_shared_residual(
    const apxinf_moe_combine_spec_t& spec,
    const apxinf_moe_add_shared_bindings_t& bindings) {
  if constexpr (std::is_same<T, __half>::value) {
    const uintptr_t pointers = reinterpret_cast<uintptr_t>(bindings.routed_output) |
        reinterpret_cast<uintptr_t>(bindings.shared_output) |
        reinterpret_cast<uintptr_t>(bindings.output);
    if (spec.hidden == 2048 && (pointers & 15u) == 0) {
      add_shared_residual_vector_kernel<<<static_cast<int>(spec.tokens), 256, 0,
          static_cast<cudaStream_t>(bindings.stream)>>>(
          static_cast<const __half*>(bindings.routed_output),
          static_cast<const __half*>(bindings.shared_output),
          static_cast<const __half*>(bindings.shared_gate_logits),
          static_cast<__half*>(bindings.output));
      return cudaGetLastError();
    }
  }
  add_shared_residual_kernel<T><<<static_cast<int>(spec.tokens), kThreads, 0,
                         static_cast<cudaStream_t>(bindings.stream)>>>(
      static_cast<const T*>(bindings.routed_output),
      static_cast<const T*>(bindings.shared_output),
      static_cast<const T*>(bindings.shared_gate_logits),
      static_cast<T*>(bindings.output), static_cast<int>(spec.tokens),
      static_cast<int>(spec.hidden));
  return cudaGetLastError();
}

cudaError_t launch_nvfp4_experts(
    const apxinf_moe_nvfp4_experts_spec_t& spec,
    const apxinf_moe_nvfp4_experts_bindings_t& bindings) {
  auto stream = static_cast<cudaStream_t>(bindings.stream);
  const int tokens = static_cast<int>(spec.tokens);
  const int routes = static_cast<int>(spec.routes);
  const int experts = static_cast<int>(spec.experts);
  const int hidden = static_cast<int>(spec.hidden);
  const int intermediate = static_cast<int>(spec.intermediate);
  const int block_size = static_cast<int>(spec.block_size);
  const size_t hidden_bytes =
      static_cast<size_t>(hidden) * sizeof(__nv_bfloat16);
  const size_t intermediate_bytes =
      static_cast<size_t>(intermediate) * sizeof(__nv_bfloat16);
  const bool cache_hidden = hidden_bytes <= kMaxCachedActivationBytes;
  const bool cache_intermediate =
      intermediate_bytes <= kMaxCachedActivationBytes;

  nvfp4_swiglu_warp_kernel<<<blocks_for_output_tiles(routes, intermediate),
                               kThreads, cache_hidden ? hidden_bytes : 0,
                               stream>>>(
      static_cast<const __nv_bfloat16*>(bindings.input),
      bindings.assignment_expert_ids, bindings.assignment_token_ids,
      static_cast<const uint8_t*>(bindings.expert_gate_weight),
      static_cast<const uint8_t*>(bindings.expert_gate_scales),
      bindings.expert_gate_alpha,
      static_cast<const uint8_t*>(bindings.expert_up_weight),
      static_cast<const uint8_t*>(bindings.expert_up_scales),
      bindings.expert_up_alpha,
      static_cast<__nv_bfloat16*>(bindings.route_intermediate), routes, tokens,
      experts, hidden, intermediate, block_size, true, cache_hidden);
  cudaError_t status = cudaGetLastError();
  if (status != cudaSuccess) return status;

  nvfp4_down_warp_kernel<<<blocks_for_output_tiles(routes, hidden), kThreads,
                            cache_intermediate ? intermediate_bytes : 0,
                            stream>>>(
      static_cast<const __nv_bfloat16*>(bindings.route_intermediate),
      bindings.assignment_expert_ids,
      static_cast<const uint8_t*>(bindings.expert_down_weight),
      static_cast<const uint8_t*>(bindings.expert_down_scales),
      bindings.expert_down_alpha,
      static_cast<__nv_bfloat16*>(bindings.assignment_output), routes, experts,
      hidden, intermediate, block_size, true, cache_intermediate);
  status = cudaGetLastError();
  if (status != cudaSuccess) return status;

  nvfp4_swiglu_warp_kernel<<<blocks_for_output_tiles(tokens, intermediate),
                               kThreads, cache_hidden ? hidden_bytes : 0,
                               stream>>>(
      static_cast<const __nv_bfloat16*>(bindings.input), nullptr, nullptr,
      static_cast<const uint8_t*>(bindings.shared_gate_weight),
      static_cast<const uint8_t*>(bindings.shared_gate_scales),
      bindings.shared_gate_alpha,
      static_cast<const uint8_t*>(bindings.shared_up_weight),
      static_cast<const uint8_t*>(bindings.shared_up_scales),
      bindings.shared_up_alpha,
      static_cast<__nv_bfloat16*>(bindings.shared_intermediate), tokens, tokens,
      1, hidden, intermediate, block_size, false, cache_hidden);
  status = cudaGetLastError();
  if (status != cudaSuccess) return status;

  nvfp4_down_warp_kernel<<<blocks_for_output_tiles(tokens, hidden), kThreads,
                            cache_intermediate ? intermediate_bytes : 0,
                            stream>>>(
      static_cast<const __nv_bfloat16*>(bindings.shared_intermediate), nullptr,
      static_cast<const uint8_t*>(bindings.shared_down_weight),
      static_cast<const uint8_t*>(bindings.shared_down_scales),
      bindings.shared_down_alpha,
      static_cast<__nv_bfloat16*>(bindings.shared_output), tokens, 1, hidden,
      intermediate, block_size, false, cache_intermediate);
  return cudaGetLastError();
}

}  // namespace

apxinf_status_t moe_route_topk(
    apxinf_runtime_t runtime, const apxinf_moe_route_spec_t* spec,
    const apxinf_moe_route_bindings_t* bindings) {
  return apxinf::framework::abi_boundary([&] {
    if (runtime == nullptr || spec == nullptr || bindings == nullptr) {
      throw Failure(APXINF_STATUS_INVALID_ARGUMENT,
                    "null routed-MoE route argument");
    }
    validate_route_spec(*spec);
    if (bindings->logits == nullptr || bindings->expert_ids == nullptr ||
        bindings->expert_weights == nullptr ||
        bindings->assignment_expert_ids == nullptr ||
        bindings->assignment_token_ids == nullptr ||
        bindings->assignment_slots == nullptr ||
        bindings->token_assignment_indices == nullptr ||
        bindings->assignment_weights == nullptr ||
        bindings->expert_offsets == nullptr) {
      throw Failure(APXINF_STATUS_INVALID_ARGUMENT,
                    "missing routed-MoE route binding");
    }
    apxinf::framework::check_cuda(cudaSetDevice(runtime->device));
    cudaError_t status = cudaErrorInvalidValue;
    if (spec->logits_dtype == APXINF_DTYPE_F32) {
      status = launch_route<float>(*spec, *bindings);
    } else if (spec->logits_dtype == APXINF_DTYPE_BF16) {
      status = launch_route<__nv_bfloat16>(*spec, *bindings);
    } else {
      status = launch_route<__half>(*spec, *bindings);
    }
    apxinf::framework::check_cuda(status);
  });
}

apxinf_status_t moe_route_topk_only(
    apxinf_runtime_t runtime, const apxinf_moe_route_spec_t* spec,
    const apxinf_moe_route_bindings_t* bindings) {
  return apxinf::framework::abi_boundary([&] {
    if (runtime == nullptr || spec == nullptr || bindings == nullptr) {
      throw Failure(APXINF_STATUS_INVALID_ARGUMENT,
                    "null routed-MoE top-k-only argument");
    }
    validate_route_spec(*spec);
    if (bindings->logits == nullptr || bindings->expert_ids == nullptr ||
        bindings->expert_weights == nullptr) {
      throw Failure(APXINF_STATUS_INVALID_ARGUMENT,
                    "missing routed-MoE top-k-only binding");
    }
    apxinf::framework::check_cuda(cudaSetDevice(runtime->device));
    cudaError_t status = cudaErrorInvalidValue;
    if (spec->logits_dtype == APXINF_DTYPE_F32) {
      status = launch_route_topk<float>(*spec, *bindings);
    } else if (spec->logits_dtype == APXINF_DTYPE_BF16) {
      status = launch_route_topk<__nv_bfloat16>(*spec, *bindings);
    } else {
      status = launch_route_topk<__half>(*spec, *bindings);
    }
    apxinf::framework::check_cuda(status);
  });
}

apxinf_status_t moe_combine(
    apxinf_runtime_t runtime, const apxinf_moe_combine_spec_t* spec,
    const apxinf_moe_combine_bindings_t* bindings) {
  return apxinf::framework::abi_boundary([&] {
    if (runtime == nullptr || spec == nullptr || bindings == nullptr) {
      throw Failure(APXINF_STATUS_INVALID_ARGUMENT,
                    "null routed-MoE combine argument");
    }
    validate_combine_spec(*spec);
    if (bindings->assignment_output == nullptr ||
        bindings->assignment_token_ids == nullptr ||
        bindings->assignment_weights == nullptr ||
        bindings->token_assignment_indices == nullptr ||
        bindings->shared_output == nullptr ||
        bindings->shared_gate_logits == nullptr || bindings->output == nullptr) {
      throw Failure(APXINF_STATUS_INVALID_ARGUMENT,
                    "missing routed-MoE combine binding");
    }
    apxinf::framework::check_cuda(cudaSetDevice(runtime->device));
    cudaError_t status = cudaErrorInvalidValue;
    if (spec->dtype == APXINF_DTYPE_F32) {
      status = launch_combine<float>(*spec, *bindings);
    } else if (spec->dtype == APXINF_DTYPE_BF16) {
      status = launch_combine<__nv_bfloat16>(*spec, *bindings);
    } else {
      status = launch_combine<__half>(*spec, *bindings);
    }
    apxinf::framework::check_cuda(status);
  });
}

apxinf_status_t moe_add_shared(
    apxinf_runtime_t runtime, const apxinf_moe_combine_spec_t* spec,
    const apxinf_moe_add_shared_bindings_t* bindings) {
  return apxinf::framework::abi_boundary([&] {
    if (runtime == nullptr || spec == nullptr || bindings == nullptr) {
      throw Failure(APXINF_STATUS_INVALID_ARGUMENT,
                    "null routed-MoE add-shared argument");
    }
    validate_combine_spec(*spec);
    if (bindings->routed_output == nullptr ||
        bindings->shared_output == nullptr ||
        bindings->shared_gate_logits == nullptr || bindings->output == nullptr) {
      throw Failure(APXINF_STATUS_INVALID_ARGUMENT,
                    "missing routed-MoE add-shared binding");
    }
    apxinf::framework::check_cuda(cudaSetDevice(runtime->device));
    cudaError_t status = cudaErrorInvalidValue;
    if (spec->dtype == APXINF_DTYPE_F32) {
      status = launch_add_shared<float>(*spec, *bindings);
    } else if (spec->dtype == APXINF_DTYPE_BF16) {
      status = launch_add_shared<__nv_bfloat16>(*spec, *bindings);
    } else {
      status = launch_add_shared<__half>(*spec, *bindings);
    }
    apxinf::framework::check_cuda(status);
  });
}

__global__ void finish_norm(const __half2* __restrict__ expanded,
    const __half2* __restrict__ shared,const __half* __restrict__ gates,
    __half2* __restrict__ hidden,const __half2* __restrict__ weight,
    __half2* __restrict__ normalized,float eps) {
  __shared__ float partial[33];
  int tid=threadIdx.x,token=blockIdx.x;
  float logit=__half2float(gates[token]);
  float gate=logit>=0.f?1.f/(1.f+expf(-logit)):expf(logit)/(1.f+expf(logit));
  __half2 residual[2];
  #pragma unroll
  for(int j=0;j<2;j++){
    int col=tid+j*512, idx=token*1024+col;
    float a=0,b=0;
    #pragma unroll
    for(int s=0;s<8;s++){
      float2 x=__half22float2(expanded[(token*8+s)*1024+col]);
      a=__fadd_rn(a,x.x);b=__fadd_rn(b,x.y);
    }
    float2 sh=__half22float2(shared[idx]),old=__half22float2(hidden[idx]);
    float2 route=__half22float2(__floats2half2_rn(a,b));
    float2 combined=__half22float2(__floats2half2_rn(route.x+gate*sh.x,route.y+gate*sh.y));
    residual[j]=__floats2half2_rn(old.x+combined.x,old.y+combined.y);
    hidden[idx]=residual[j];
  }
  // Pair channels separated by 1024, then reproduce the original
  // 32-lane FP32 tree. Each thread holds two adjacent virtual lanes.
  float2 l=__half22float2(residual[0]),h=__half22float2(residual[1]);
  float a=__fmaf_rn(h.x,h.x,__fmul_rn(l.x,l.x));
  float b=__fmaf_rn(h.y,h.y,__fmul_rn(l.y,l.y));
  #pragma unroll
  for(int i=8;i>0;i>>=1){
    a=__fadd_rn(a,__shfl_down_sync(~0u,a,i,16));
    b=__fadd_rn(b,__shfl_down_sync(~0u,b,i,16));
  }
  if(!(tid&15))partial[tid>>4]=__fadd_rn(a,b);
  __syncthreads();
  if(tid<32){
    float total=partial[tid];
    #pragma unroll
    for(int offset=16;offset>0;offset>>=1)
      total=__fadd_rn(total,__shfl_down_sync(0xffffffffu,total,offset));
    if(!tid)partial[32]=rsqrtf(__fadd_rn(__fmul_rn(total,1.f/2048),eps));
  }
  __syncthreads();
  #pragma unroll
  for(int j=0;j<2;j++){
    int col=tid+j*512;
    float2 r=__half22float2(residual[j]),w=__half22float2(weight[col]);
    __half2 s=__floats2half2_rn(r.x*partial[32],r.y*partial[32]);
    __half2 g=__floats2half2_rn(1.f+w.x,1.f+w.y);
    normalized[token*1024+col]=__hmul2_rn(s,g);
  }
}

extern "C" apxinf_status_t apxinf_moe_finish_norm_f16(
    apxinf_runtime_t runtime, const apxinf_moe_combine_spec_t* spec,
    const apxinf_moe_add_shared_bindings_t* b, const void* weight,
    void* normalized, float epsilon) {
  return apxinf::framework::abi_boundary([&] {
    if (!runtime || !spec || !b || !weight || !normalized)
      throw Failure(APXINF_STATUS_INVALID_ARGUMENT, "null MoE RMSNorm binding");
    validate_combine_spec(*spec);
    if (spec->dtype != APXINF_DTYPE_F16 || spec->hidden != 2048 ||
        spec->top_k != 8 || spec->tokens > INT_MAX / 8192 ||
        !b->routed_output || !b->shared_output || !b->shared_gate_logits || !b->output)
      throw Failure(APXINF_STATUS_INVALID_ARGUMENT, "invalid MoE RMSNorm binding");
    apxinf::framework::check_cuda(cudaSetDevice(runtime->device));
    finish_norm<<<spec->tokens, 512, 0, reinterpret_cast<cudaStream_t>(b->stream)>>>(
        static_cast<const __half2*>(b->routed_output),
        static_cast<const __half2*>(b->shared_output),
        static_cast<const __half*>(b->shared_gate_logits),
        static_cast<__half2*>(b->output), static_cast<const __half2*>(weight),
        static_cast<__half2*>(normalized), epsilon);
    apxinf::framework::check_cuda(cudaGetLastError());
  });
}

__global__ void reduce_shared_residual(const unsigned short* __restrict__ expanded,
 const __half* __restrict__ shared,const __half* __restrict__ gates,__half* __restrict__ output,int tokens){
 const size_t idx=size_t(blockIdx.x)*blockDim.x+threadIdx.x;if(idx>=size_t(tokens)*2048)return;
 const size_t token=idx/2048,col=idx%2048;
 const float sum=apxinf::experimental::ordered_route_reduce::ordered_eight_sum<__half>(expanded+token*8*2048+col,2048);
 const __half routed=__float2half_rn(sum);
 const float logit=__half2float(gates[token]);
 const float gate=logit>=0.f?1.f/(1.f+expf(-logit)):expf(logit)/(1.f+expf(logit));
 const __half rounded=__float2half_rn(__half2float(routed)+gate*__half2float(shared[idx]));
 output[idx]=__float2half_rn(__half2float(output[idx])+__half2float(rounded));
}
template<int Cols>
__global__ void reduce_shared_residual_vec(const unsigned short* __restrict__ expanded,
 const __half* __restrict__ shared,const __half* __restrict__ gates,__half* __restrict__ output,int tokens){
 const size_t idx=(size_t(blockIdx.x)*blockDim.x+threadIdx.x)*Cols;if(idx>=size_t(tokens)*2048)return;
 const size_t token=idx/2048,col=idx%2048;
 using Vec=typename std::conditional<Cols==2,unsigned int,uint2>::type;
 float accum[Cols]={};
 #pragma unroll
 for(int slot=0;slot<8;slot++){
 Vec packed=*reinterpret_cast<const Vec*>(expanded+token*8*2048+col+slot*2048);
 const __half* p=reinterpret_cast<const __half*>(&packed);
 #pragma unroll
 for(int c=0;c<Cols;c++){
 float value=__half2float(p[c]),next;
 asm volatile("add.rn.f32 %0, %1, %2;":"=f"(next):"f"(accum[c]),"f"(value));
 accum[c]=next;
 }
 }
 const float logit=__half2float(gates[token]);
 const float gate=logit>=0.f?1.f/(1.f+expf(-logit)):expf(logit)/(1.f+expf(logit));
 Vec sharedv=*reinterpret_cast<const Vec*>(shared+idx);
 Vec outv=*reinterpret_cast<Vec*>(output+idx);
 const __half* sh=reinterpret_cast<const __half*>(&sharedv);__half* op=reinterpret_cast<__half*>(&outv);
 #pragma unroll
 for(int c=0;c<Cols;c++){
 const __half routed=__float2half_rn(accum[c]);
 const __half rounded=__float2half_rn(__half2float(routed)+gate*__half2float(sh[c]));
 op[c]=__float2half_rn(__half2float(op[c])+__half2float(rounded));
 }
 *reinterpret_cast<Vec*>(output+idx)=outv;
}
apxinf_status_t moe_add_shared_residual(
    apxinf_runtime_t runtime, const apxinf_moe_combine_spec_t* spec,
    const apxinf_moe_add_shared_bindings_t* bindings) {
  return apxinf::framework::abi_boundary([&] {
    if (runtime == nullptr || spec == nullptr || bindings == nullptr) {
      throw Failure(APXINF_STATUS_INVALID_ARGUMENT,
                    "null routed-MoE add-shared argument");
    }
    validate_combine_spec(*spec);
    if (bindings->routed_output == nullptr ||
        bindings->shared_output == nullptr ||
        bindings->shared_gate_logits == nullptr || bindings->output == nullptr) {
      throw Failure(APXINF_STATUS_INVALID_ARGUMENT,
                    "missing routed-MoE add-shared binding");
    }
    apxinf::framework::check_cuda(cudaSetDevice(runtime->device));
    cudaError_t status = cudaErrorInvalidValue;
    if (spec->dtype == APXINF_DTYPE_F32) {
      status = launch_add_shared_residual<float>(*spec, *bindings);
    } else if (spec->dtype == APXINF_DTYPE_BF16) {
      status = launch_add_shared_residual<__nv_bfloat16>(*spec, *bindings);
    } else {
      status = launch_add_shared_residual<__half>(*spec, *bindings);
    }
    apxinf::framework::check_cuda(status);
  });
}

apxinf_status_t moe_nvfp4_experts(
    apxinf_runtime_t runtime, const apxinf_moe_nvfp4_experts_spec_t* spec,
    const apxinf_moe_nvfp4_experts_bindings_t* bindings) {
  return apxinf::framework::abi_boundary([&] {
    if (runtime == nullptr || spec == nullptr || bindings == nullptr) {
      throw Failure(APXINF_STATUS_INVALID_ARGUMENT,
                    "null routed-MoE NVFP4 experts argument");
    }
    validate_nvfp4_experts_spec(*spec);
    if (bindings->input == nullptr ||
        bindings->assignment_expert_ids == nullptr ||
        bindings->assignment_token_ids == nullptr ||
        bindings->expert_gate_weight == nullptr ||
        bindings->expert_gate_scales == nullptr ||
        bindings->expert_gate_alpha == nullptr ||
        bindings->expert_up_weight == nullptr ||
        bindings->expert_up_scales == nullptr ||
        bindings->expert_up_alpha == nullptr ||
        bindings->expert_down_weight == nullptr ||
        bindings->expert_down_scales == nullptr ||
        bindings->expert_down_alpha == nullptr ||
        bindings->shared_gate_weight == nullptr ||
        bindings->shared_gate_scales == nullptr ||
        bindings->shared_gate_alpha == nullptr ||
        bindings->shared_up_weight == nullptr ||
        bindings->shared_up_scales == nullptr ||
        bindings->shared_up_alpha == nullptr ||
        bindings->shared_down_weight == nullptr ||
        bindings->shared_down_scales == nullptr ||
        bindings->shared_down_alpha == nullptr ||
        bindings->route_intermediate == nullptr ||
        bindings->shared_intermediate == nullptr ||
        bindings->assignment_output == nullptr ||
        bindings->shared_output == nullptr) {
      throw Failure(APXINF_STATUS_INVALID_ARGUMENT,
                    "missing routed-MoE NVFP4 experts binding");
    }
    apxinf::framework::check_cuda(cudaSetDevice(runtime->device));
    apxinf::framework::check_cuda(launch_nvfp4_experts(*spec, *bindings));
  });
}

apxinf_status_t moe_reduce_shared_residual(
    apxinf_runtime_t runtime, const apxinf_moe_combine_spec_t* spec,
    const apxinf_moe_add_shared_bindings_t* bindings) {
  return apxinf::framework::abi_boundary([&] {
    if (!runtime || !spec || !bindings) throw Failure(APXINF_STATUS_INVALID_ARGUMENT, "null route tail argument");
    validate_combine_spec(*spec);
    if (spec->dtype != APXINF_DTYPE_F16 || spec->top_k != 8 || spec->hidden != 2048 ||
        !bindings->routed_output || !bindings->shared_output || !bindings->shared_gate_logits || !bindings->output)
      throw Failure(APXINF_STATUS_INVALID_ARGUMENT, "invalid route tail binding");
    apxinf::framework::check_cuda(cudaSetDevice(runtime->device));
    const auto stream = reinterpret_cast<cudaStream_t>(bindings->stream);
    const auto* expanded = static_cast<const unsigned short*>(bindings->routed_output);
    const auto* shared = static_cast<const __half*>(bindings->shared_output);
    const auto* gates = static_cast<const __half*>(bindings->shared_gate_logits);
    auto* output = static_cast<__half*>(bindings->output);
    if (spec->tokens < 4096 &&
        ((reinterpret_cast<uintptr_t>(expanded) | reinterpret_cast<uintptr_t>(shared) | reinterpret_cast<uintptr_t>(output)) & 7U) == 0) {
      reduce_shared_residual_vec<4><<<(static_cast<size_t>(spec->tokens)*2048+1023)/1024, 256, 0, stream>>>(expanded,shared,gates,output,spec->tokens);
    } else {
      reduce_shared_residual<<<(static_cast<size_t>(spec->tokens)*2048+255)/256, 256, 0, stream>>>(expanded,shared,gates,output,spec->tokens);
    }
    apxinf::framework::check_cuda(cudaGetLastError());
  });
}

} // namespace apxinf::cuda_new::moe_launch

// Direct MLP producer: no GEMM tactic or recipe is selected here.
extern "C" apxinf_status_t apxinf_swiglu_nvfp4_decode_f16(
    const void* gate, const void* up, void* packed, void* scales,
    int64_t width, size_t scale_bytes, float input_scale,
    apxinf_cuda_stream_t stream) {
  return apxinf::framework::abi_boundary([&] {
#if CUDART_VERSION >= 12080
    const auto aligned = [](const void* p) {
      return p && reinterpret_cast<uintptr_t>(p) % 16 == 0;
    };
    const size_t required = static_cast<size_t>((width + 63) / 64) * 512;
    if (width <= 0 || width > 512 || width % 16 != 0 ||
        scale_bytes < required || !aligned(gate) || !aligned(up) ||
        !aligned(packed) || !aligned(scales) ||
        !(input_scale > 0.0f) || !std::isfinite(input_scale)) {
      throw apxinf::framework::Failure(APXINF_STATUS_INVALID_ARGUMENT,
                                       "invalid single-row SwiGLU NVFP4 binding");
    }
    apxinf::cuda_new::shared_quant::swiglu_nvfp4_decode_kernel<<<1, 256, 0,
        static_cast<cudaStream_t>(stream)>>>(
        static_cast<const __half*>(gate), static_cast<const __half*>(up),
        static_cast<uint8_t*>(packed), static_cast<uint8_t*>(scales),
        static_cast<int>(width), required, input_scale);
    apxinf::framework::check_cuda(cudaGetLastError());
#else
    throw apxinf::framework::Failure(
        APXINF_STATUS_UNSUPPORTED, "NVFP4 SwiGLU decode requires CUDA 12.8 or newer");
#endif
  });
}
