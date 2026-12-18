// Copyright 2026 ApxInf contributors.

#include "sampling_argmax.h"

#include <cuda_bf16.h>

namespace apxinf::cuda_new::sampling {
namespace {
__global__ void argmax_kernel(const __nv_bfloat16* __restrict__ logits,
                              int32_t* __restrict__ index, int count) {
  __shared__ float best_value[32];
  __shared__ int best_index[32];

  float local_value = -INFINITY;
  int local_index = 0;
  for (int i = threadIdx.x; i < count; i += blockDim.x) {
    const float value = __bfloat162float(logits[i]);
    if (value > local_value) {
      local_value = value;
      local_index = i;
    }
  }
  for (int offset = 16; offset > 0; offset >>= 1) {
    const float other_value =
        __shfl_down_sync(0xFFFFFFFFu, local_value, offset);
    const int other_index = __shfl_down_sync(0xFFFFFFFFu, local_index, offset);
    if (other_value > local_value) {
      local_value = other_value;
      local_index = other_index;
    }
  }
  const int warp = threadIdx.x >> 5;
  if ((threadIdx.x & 31) == 0) {
    best_value[warp] = local_value;
    best_index[warp] = local_index;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    const int warps = (blockDim.x + 31) / 32;
    float value = best_value[0];
    int chosen = best_index[0];
    for (int i = 1; i < warps; ++i) {
      if (best_value[i] > value) {
        value = best_value[i];
        chosen = best_index[i];
      }
    }
    *index = chosen;
  }
}

}  // namespace

int argmax_bf16(const void* logits, int32_t* index, int count,
                cudaStream_t stream) {
  if (count <= 0) return -1;
  argmax_kernel<<<1, 1024, 0, stream>>>(
      static_cast<const __nv_bfloat16*>(logits), index, count);
  return cudaGetLastError() == cudaSuccess ? 0 : -2;
}

}  // namespace apxinf::cuda_new::sampling

namespace {
__global__ void greedy_audio_kernel(const __nv_bfloat16* logits, uint8_t* seen,
                                    int32_t* state, int32_t* token,
                                    int audio_vocab, int eos, int min_frames_for_eos,
                                    float repetition) {
  __shared__ float values[256];
  __shared__ int indices[256];
  const int lane = threadIdx.x;
  if (state[1]) {
    if (lane == 0) *token = 0;
    return;
  }
  const bool allow_eos = state[0] >= min_frames_for_eos;
  float best = -INFINITY;
  int chosen = INT32_MAX;
  for (int i = lane; i < audio_vocab + static_cast<int>(allow_eos); i += blockDim.x) {
    const int id = i == audio_vocab ? eos : i;
    float value = __bfloat162float(logits[id]);
    if (i < audio_vocab && seen[id]) {
      value = __bfloat162float(__float2bfloat16(value < 0.0f ? value * repetition : value / repetition));
    }
    if (value > best || (value == best && id < chosen)) {
      best = value;
      chosen = id;
    }
  }
  values[lane] = best;
  indices[lane] = chosen;
  __syncthreads();
  for (int offset = blockDim.x / 2; offset > 0; offset /= 2) {
    if (lane < offset) {
      const float value = values[lane + offset];
      const int id = indices[lane + offset];
      if (value > values[lane] || (value == values[lane] && id < indices[lane])) {
        values[lane] = value;
        indices[lane] = id;
      }
    }
    __syncthreads();
  }
  if (lane == 0) {
    const int id = indices[0];
    if (!isfinite(values[0])) {
      state[1] = 2;
      *token = 0;
    } else if (id == eos) {
      state[1] = 1;
      *token = 0;
    } else {
      seen[id] = 1;
      ++state[0];
      *token = id;
    }
  }
}

__global__ void publish_audio_frame(const int32_t* frame, const int32_t* state,
                                    int32_t* codes, int32_t* decode, int32_t* predicate,
                                    int width, int budget, int prefill_rows) {
  const int valid = state[0];
  const bool accepted = state[1] == 0 && valid > 0 && valid <= budget;
  const bool more = accepted && valid < budget;
  if (accepted) {
    const auto offset = static_cast<int64_t>(valid - 1) * width;
    for (int64_t j = threadIdx.x; j < width; j += blockDim.x) codes[offset + j] = frame[j];
  }
  if (threadIdx.x == 0) {
    if (more) {
      decode[0] = prefill_rows + valid;
      decode[1] = decode[0] - 1;
    }
    *predicate = more;
  }
}
}  // namespace

extern "C" cudaError_t apxinf_sampling_publish_audio_frame(
    const void* frame, const void* state, void* codes, void* decode, void* predicate,
    int width, int budget, int prefill_rows, cudaStream_t stream) {
  publish_audio_frame<<<1, 128, 0, stream>>>(
      static_cast<const int32_t*>(frame), static_cast<const int32_t*>(state),
      static_cast<int32_t*>(codes), static_cast<int32_t*>(decode),
      static_cast<int32_t*>(predicate), width, budget, prefill_rows);
  return cudaGetLastError();
}

extern "C" cudaError_t apxinf_sampling_greedy_audio_bf16(
    const void* logits, void* seen, void* state, void* token,
    int audio_vocab, int eos, int min_frames_for_eos, float repetition, cudaStream_t stream) {
  greedy_audio_kernel<<<1, 256, 0, stream>>>(
      static_cast<const __nv_bfloat16*>(logits), static_cast<uint8_t*>(seen),
      static_cast<int32_t*>(state), static_cast<int32_t*>(token),
      audio_vocab, eos, min_frames_for_eos, repetition);
  return cudaGetLastError();
}
