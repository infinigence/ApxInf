#pragma once

// Log-mel frontend nonlinear stages.
//
// The DFT projections and the mel filterbank run through the shared GEMM
// operator; the adapter launches cover the reflect-padded framing pass,
// power (re^2 + im^2) and the log-mel transform (clamp 1e-10, log10, floor
// global_max - 8, (x+4)/4, cast f16) with the global max reduced on device.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

namespace apxinf::whisper_frontend::kernels {

constexpr int kThreads = 256;

template <bool Magnitude = false>
__global__ void power_kernel(const float* re, const float* im, float* out,
                             int64_t count) {
  // Grid-stride: the launch grid is capped at 4096 blocks, so a flat
  // one-index-per-thread kernel would silently leave the tail of counts
  // above 4096 * kThreads elements unwritten.
  int64_t index = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x;
  const int64_t stride = gridDim.x * static_cast<int64_t>(blockDim.x);
  while (index < count) {
    const float r = re[index];
    const float i = im[index];
    const float power = r * r + i * i;
    out[index] = Magnitude ? sqrtf(power + 1e-9f) : power;
    index += stride;
  }
}

__global__ void block_max_kernel(const float* spec, float* block_max,
                                 int64_t count) {
  // The reference floors log10(spec) at max(log10(spec)) - 8, so the
  // reduction runs in log space: reduce log10(clamp(spec, 1e-10)).
  __shared__ float shared[kThreads];
  const int64_t tid = threadIdx.x;
  int64_t index = blockIdx.x * static_cast<int64_t>(blockDim.x) + tid;
  float value = -3.402823466e38f;
  while (index < count) {
    value = fmaxf(value, log10f(fmaxf(spec[index], 1e-10f)));
    index += gridDim.x * static_cast<int64_t>(blockDim.x);
  }
  shared[tid] = value;
  __syncthreads();
  for (int stride = kThreads / 2; stride > 0; stride >>= 1) {
    if (tid < stride) {
      shared[tid] = fmaxf(shared[tid], shared[tid + stride]);
    }
    __syncthreads();
  }
  if (tid == 0) {
    block_max[blockIdx.x] = shared[0];
  }
}

__global__ void log_mel_kernel(const float* spec, float* global_max_out,
                               const float* block_max, int blocks,
                               __half* out_f16, int64_t count) {
  // Every block folds the small per-block maxima array redundantly, so the
  // transform needs no inter-block ordering beyond block_max_kernel's
  // completion (guaranteed by stream ordering).
  float global_max = -3.402823466e38f;
  for (int b = 0; b < blocks; ++b) {
    global_max = fmaxf(global_max, block_max[b]);
  }
  if (blockIdx.x == 0 && threadIdx.x == 0) {
    *global_max_out = global_max;
  }
  const float floor_value = global_max - 8.0f;
  const int64_t tid = threadIdx.x;
  int64_t index = blockIdx.x * static_cast<int64_t>(blockDim.x) + tid;
  while (index < count) {
    float value = spec[index];
    value = fmaxf(value, 1e-10f);
    value = log10f(value);
    value = fmaxf(value, floor_value);
    value = (value + 4.0f) / 4.0f;
    out_f16[index] = __float2half(value);
    index += gridDim.x * static_cast<int64_t>(blockDim.x);
  }
}

__global__ void log_clamp_kernel(const float* input, float* out, int64_t count,
                                 float floor_value) {
  const int64_t stride = gridDim.x * static_cast<int64_t>(blockDim.x);
  for (int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x;
       i < count; i += stride) {
    const float value = input[i];
    out[i] = logf(value < floor_value ? floor_value : value);
  }
}

__global__ void tanh_bf16_kernel(const __nv_bfloat16* input, __nv_bfloat16* out,
                                 int64_t count) {
  const int64_t stride = gridDim.x * static_cast<int64_t>(blockDim.x);
  for (int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x;
       i < count; i += stride) {
    out[i] = __float2bfloat16(tanhf(__bfloat162float(input[i])));
  }
}

__global__ void temporal_statistics_bf16_kernel(
    const __nv_bfloat16* input, const __nv_bfloat16* logits,
    __nv_bfloat16* out, int64_t rows, int64_t cols) {
  const int64_t col = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x;
  if (col >= cols) return;
  float maximum = -INFINITY;
  float denominator = static_cast<float>(rows);
  if (logits) {
    for (int64_t t = 0; t < rows; ++t) {
      maximum = fmaxf(maximum, __bfloat162float(logits[t * cols + col]));
    }
    denominator = 0.0f;
    for (int64_t t = 0; t < rows; ++t) {
      denominator += expf(__bfloat162float(logits[t * cols + col]) - maximum);
    }
  }
  const auto round = [](float x) { return __bfloat162float(__float2bfloat16(x)); };
  const float uniform = round(1.0f / round(static_cast<float>(rows)));
  float mean = 0.0f;
  for (int64_t t = 0; t < rows; ++t) {
    const int64_t index = t * cols + col;
    const float w = logits ? round(expf(__bfloat162float(logits[index]) - maximum) / denominator)
                           : uniform;
    mean += round(w * __bfloat162float(input[index]));
  }
  mean = round(mean);
  float variance = 0.0f;
  for (int64_t t = 0; t < rows; ++t) {
    const int64_t index = t * cols + col;
    const float w = logits ? round(expf(__bfloat162float(logits[index]) - maximum) / denominator)
                           : uniform;
    const float delta = round(__bfloat162float(input[index]) - mean);
    variance += round(w * round(delta * delta));
  }
  out[col] = __float2bfloat16(mean);
  out[cols + col] = __float2bfloat16(sqrtf(fmaxf(round(variance), round(1e-12f))));
}

__device__ int64_t reflect_index(int64_t index, int64_t length) {
  // torch F.pad(..., mode="reflect") index mapping for a pad of < length.
  if (index < 0) index = -index;
  if (index >= length) {
    const int64_t over = index - (length - 1);
    index = length - 1 - over;
    if (index < 0) index = -index;  // deep reflection cannot occur with pad < length
  }
  return index;
}

__global__ void frames_kernel(const float* waveform, const float* hann,
                              float* frames, int64_t n_samples, int64_t n_fft,
                              int64_t hop, int64_t pad, int64_t frames_count) {
  const int64_t f = blockIdx.x;
  if (f >= frames_count) return;
  const int64_t base = f * hop - pad;
  float* row = frames + f * n_fft;
  for (int64_t j = threadIdx.x; j < n_fft; j += blockDim.x) {
    int64_t index = base + j;
    index = reflect_index(index, n_samples);
    row[j] = waveform[index] * hann[j];
  }
}

}  // namespace apxinf::whisper_frontend::kernels
