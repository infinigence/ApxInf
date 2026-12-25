#pragma once

#include <cstdint>

#include "norm.cuh"

namespace apxinf::norm::kernels {

// One block per selected row and projection. K rounds between its full-row
// and per-head norms. V only goes through the full-row norm.
__global__ void indexed_context_rms(const __nv_bfloat16* key,
                                    const __nv_bfloat16* value,
                                    const int32_t* rows,
                                    __nv_bfloat16* key_out,
                                    __nv_bfloat16* value_out,
                                    int tokens, float eps, float head_eps) {
  constexpr int kChannels = 768;
  constexpr int kHeadDim = 96;
  constexpr int kThreads = 256;
  __shared__ float partial[kThreads / 32];
  __shared__ __nv_bfloat16 rounded[kChannels];

  const bool is_key = blockIdx.y == 0;
  const int row = blockIdx.x;
  const int thread = threadIdx.x;
  const int source = rows[row];
  auto* output = (is_key ? key_out : value_out) + int64_t(row) * kChannels;
  if (source < 0 || source >= tokens) {
    for (int col = thread; col < kChannels; col += kThreads) {
      output[col] = from_float<__nv_bfloat16>(0.0f);
    }
    return;
  }
  const auto* input = (is_key ? key : value) + int64_t(source) * kChannels;

  float data[3];
  float square_sum = 0.0f;
#pragma unroll
  for (int strip = 0; strip < 3; ++strip) {
    data[strip] = to_float(input[thread + strip * kThreads]);
    square_sum = __fmaf_rn(data[strip], data[strip], square_sum);
  }
  const float inverse = rsqrtf(block_sum_parallel_unsafe(square_sum, partial) / kChannels + eps);
  auto* normalized = is_key ? rounded : output;
#pragma unroll
  for (int strip = 0; strip < 3; ++strip) {
    normalized[thread + strip * kThreads] = from_float<__nv_bfloat16>(data[strip] * inverse);
  }
  if (!is_key) return;
  __syncthreads();

  const int lane = thread & 31;
  const int col = (thread >> 5) * kHeadDim + lane;
  float parts[3];
#pragma unroll
  for (int strip = 0; strip < 3; ++strip) {
    data[strip] = to_float(rounded[col + strip * 32]);
    parts[strip] = warp_sum(__fmul_rn(data[strip], data[strip]));
  }
  const float head_sum = __shfl_sync(0xffffffff, __fadd_rn(__fadd_rn(parts[0], parts[2]), parts[1]), 0);
  const float head_inverse = rsqrtf(head_sum / kHeadDim + head_eps);
#pragma unroll
  for (int strip = 0; strip < 3; ++strip) {
    output[col + strip * 32] = from_float<__nv_bfloat16>(data[strip] * head_inverse);
  }
}

}  // namespace apxinf::norm::kernels
