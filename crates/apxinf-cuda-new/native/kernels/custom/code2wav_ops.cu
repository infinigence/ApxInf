#include <algorithm>
// Copyright 2026 ApxInf contributors.
#include "code2wav_ops.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace apxinf::cuda_new::code2wav {
namespace {

constexpr int kThreads = 256;
constexpr int kRowsPerBlock = 8;

__device__ __forceinline__ float round_bf16(float value) {
  return __bfloat162float(__float2bfloat16(value));
}

__global__ void snake_beta_kernel(const __nv_bfloat16* __restrict__ input,
                                  const __nv_bfloat16* __restrict__ alpha_exp,
                                  const __nv_bfloat16* __restrict__ beta_exp,
                                  __nv_bfloat16* __restrict__ output, int rows,
                                  int channels) {
  const int channel = blockIdx.x * blockDim.x + threadIdx.x;
  if (channel >= channels) return;
  const float alpha = __bfloat162float(alpha_exp[channel]);
  const float beta = __bfloat162float(beta_exp[channel]);
  const float inv_beta =
      round_bf16(1.0f / round_bf16(beta + 1e-9f));
  const long long stride = static_cast<long long>(gridDim.y) * kRowsPerBlock;
  for (long long row_begin = blockIdx.y * kRowsPerBlock; row_begin < rows;
       row_begin += stride) {
    const long long row_end = min(static_cast<long long>(rows), row_begin + kRowsPerBlock);
    for (long long row = row_begin; row < row_end; ++row) {
      const long long index = static_cast<long long>(row) * channels + channel;
      const float x = __bfloat162float(input[index]);
      const float sine = round_bf16(sinf(round_bf16(x * alpha)));
      const float squared = round_bf16(sine * sine);
      output[index] = __float2bfloat16(x + round_bf16(inv_beta * squared));
    }
  }
}

constexpr int kSnakeVec = 8;

struct alignas(16) SnakeBf16x8 {
  __nv_bfloat162 pairs[4];
};

// Eight channels of one row per thread: one 16-byte load and store per operand
// instead of a thread per channel with most lanes idle. The per-element float
// sequence and every intermediate rounding are the same as snake_beta_kernel.
__global__ void snake_beta_vec_kernel(const __nv_bfloat16* __restrict__ input,
                                      const __nv_bfloat16* __restrict__ alpha_exp,
                                      const __nv_bfloat16* __restrict__ beta_exp,
                                      __nv_bfloat16* __restrict__ output,
                                      long long count, long long channels) {
  const long long base =
      (blockIdx.x * (long long)blockDim.x + threadIdx.x) * kSnakeVec;
  if (base >= count) return;
  const long long channel = base % channels;
  const SnakeBf16x8 alpha_vec =
      *reinterpret_cast<const SnakeBf16x8*>(alpha_exp + channel);
  const SnakeBf16x8 beta_vec =
      *reinterpret_cast<const SnakeBf16x8*>(beta_exp + channel);
  const SnakeBf16x8 in_vec = *reinterpret_cast<const SnakeBf16x8*>(input + base);
  SnakeBf16x8 out_vec;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 x = __bfloat1622float2(in_vec.pairs[i]);
    const float2 a = __bfloat1622float2(alpha_vec.pairs[i]);
    const float2 b = __bfloat1622float2(beta_vec.pairs[i]);
    const float inv_beta_lo = round_bf16(1.0f / round_bf16(b.x + 1e-9f));
    const float inv_beta_hi = round_bf16(1.0f / round_bf16(b.y + 1e-9f));
    const float sine_lo = round_bf16(sinf(round_bf16(x.x * a.x)));
    const float sine_hi = round_bf16(sinf(round_bf16(x.y * a.y)));
    const float lo =
        x.x + round_bf16(inv_beta_lo * round_bf16(sine_lo * sine_lo));
    const float hi =
        x.y + round_bf16(inv_beta_hi * round_bf16(sine_hi * sine_hi));
    out_vec.pairs[i] = __floats2bfloat162_rn(lo, hi);
  }
  *reinterpret_cast<SnakeBf16x8*>(output + base) = out_vec;
}

// Same activation with the convolution bias folded in: the first rounding is
// `round_bf16(x + bias[c])`, exactly what a separate in-place bias add writes,
// so the result matches the two-kernel sequence bit for bit.
__global__ void snake_beta_bias_vec_kernel(const __nv_bfloat16* __restrict__ input,
                                           const __nv_bfloat16* __restrict__ bias,
                                           const __nv_bfloat16* __restrict__ alpha_exp,
                                           const __nv_bfloat16* __restrict__ beta_exp,
                                           __nv_bfloat16* __restrict__ output,
                                           long long count, long long channels) {
  const long long base =
      (blockIdx.x * (long long)blockDim.x + threadIdx.x) * kSnakeVec;
  if (base >= count) return;
  const long long channel = base % channels;
  const SnakeBf16x8 alpha_vec =
      *reinterpret_cast<const SnakeBf16x8*>(alpha_exp + channel);
  const SnakeBf16x8 beta_vec =
      *reinterpret_cast<const SnakeBf16x8*>(beta_exp + channel);
  const SnakeBf16x8 in_vec = *reinterpret_cast<const SnakeBf16x8*>(input + base);
  const SnakeBf16x8 bias_vec = *reinterpret_cast<const SnakeBf16x8*>(bias + channel);
  SnakeBf16x8 out_vec;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 raw = __bfloat1622float2(in_vec.pairs[i]);
    const float2 shift = __bfloat1622float2(bias_vec.pairs[i]);
    const float2 a = __bfloat1622float2(alpha_vec.pairs[i]);
    const float2 b = __bfloat1622float2(beta_vec.pairs[i]);
    const float inv_beta_lo = round_bf16(1.0f / round_bf16(b.x + 1e-9f));
    const float inv_beta_hi = round_bf16(1.0f / round_bf16(b.y + 1e-9f));
    const float lo = round_bf16(raw.x + shift.x);
    const float hi = round_bf16(raw.y + shift.y);
    const float sine_lo = round_bf16(sinf(round_bf16(lo * a.x)));
    const float sine_hi = round_bf16(sinf(round_bf16(hi * a.y)));
    out_vec.pairs[i] = __floats2bfloat162_rn(
        lo + round_bf16(inv_beta_lo * round_bf16(sine_lo * sine_lo)),
        hi + round_bf16(inv_beta_hi * round_bf16(sine_hi * sine_hi)));
  }
  *reinterpret_cast<SnakeBf16x8*>(output + base) = out_vec;
}

__global__ void snake_beta_bias_kernel(const __nv_bfloat16* __restrict__ input,
                                       const __nv_bfloat16* __restrict__ bias,
                                       const __nv_bfloat16* __restrict__ alpha_exp,
                                       const __nv_bfloat16* __restrict__ beta_exp,
                                       __nv_bfloat16* __restrict__ output, int rows,
                                       int channels) {
  const int channel = blockIdx.x * blockDim.x + threadIdx.x;
  if (channel >= channels) return;
  const float alpha = __bfloat162float(alpha_exp[channel]);
  const float beta = __bfloat162float(beta_exp[channel]);
  const float inv_beta = round_bf16(1.0f / round_bf16(beta + 1e-9f));
  const float shift = __bfloat162float(bias[channel]);
  const long long stride = static_cast<long long>(gridDim.y) * kRowsPerBlock;
  for (long long row_begin = blockIdx.y * kRowsPerBlock; row_begin < rows;
       row_begin += stride) {
    const long long row_end = min(static_cast<long long>(rows), row_begin + kRowsPerBlock);
    for (long long row = row_begin; row < row_end; ++row) {
      const long long index = static_cast<long long>(row) * channels + channel;
      const float x = round_bf16(__bfloat162float(input[index]) + shift);
      const float sine = round_bf16(sinf(round_bf16(x * alpha)));
      const float squared = round_bf16(sine * sine);
      output[index] = __float2bfloat16(x + round_bf16(inv_beta * squared));
    }
  }
}

// out = round_bf16(round_bf16(residual + bias[c]) + current): the bias add the
// convolution used to perform in place, fused into the residual sum.
__global__ void add_bias_residual_vec_kernel(const __nv_bfloat16* __restrict__ residual,
                                             const __nv_bfloat16* __restrict__ current,
                                             const __nv_bfloat16* __restrict__ bias,
                                             __nv_bfloat16* __restrict__ output,
                                             long long count, long long cols) {
  const long long base =
      (blockIdx.x * (long long)blockDim.x + threadIdx.x) * kSnakeVec;
  if (base >= count) return;
  if (base + kSnakeVec > count) {
    for (long long index = base; index < count; ++index) {
      const float shifted = round_bf16(__bfloat162float(residual[index]) +
                                       __bfloat162float(bias[index % cols]));
      output[index] =
          __float2bfloat16(shifted + __bfloat162float(current[index]));
    }
    return;
  }
  const long long column = base % cols;
  const SnakeBf16x8 residual_vec = *reinterpret_cast<const SnakeBf16x8*>(residual + base);
  const SnakeBf16x8 current_vec = *reinterpret_cast<const SnakeBf16x8*>(current + base);
  const SnakeBf16x8 bias_vec = *reinterpret_cast<const SnakeBf16x8*>(bias + column);
  SnakeBf16x8 out_vec;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 a = __bfloat1622float2(residual_vec.pairs[i]);
    const float2 b = __bfloat1622float2(current_vec.pairs[i]);
    const float2 c = __bfloat1622float2(bias_vec.pairs[i]);
    out_vec.pairs[i] = __floats2bfloat162_rn(round_bf16(a.x + c.x) + b.x,
                                             round_bf16(a.y + c.y) + b.y);
  }
  *reinterpret_cast<SnakeBf16x8*>(output + base) = out_vec;
}

__global__ void add_bias_residual_kernel(const __nv_bfloat16* __restrict__ residual,
                                         const __nv_bfloat16* __restrict__ current,
                                         const __nv_bfloat16* __restrict__ bias,
                                         __nv_bfloat16* __restrict__ output,
                                         long long count, long long cols) {
  const long long index =
      blockIdx.x * (long long)blockDim.x + threadIdx.x;
  if (index >= count) return;
  const float shifted = round_bf16(__bfloat162float(residual[index]) +
                                   __bfloat162float(bias[index % cols]));
  output[index] = __float2bfloat16(shifted + __bfloat162float(current[index]));
}

__global__ void clamp_kernel(const __nv_bfloat16* __restrict__ input,
                             __nv_bfloat16* __restrict__ output, long long count,
                             float low, float high) {
  long long index = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  const long long stride = static_cast<long long>(gridDim.x) * blockDim.x;
  for (; index < count; index += stride) {
    float value = __bfloat162float(input[index]);
    value = value < low ? low : value;
    value = value > high ? high : value;
    output[index] = __float2bfloat16(value);
  }
}

__global__ void channel_scale_kernel(const __nv_bfloat16* __restrict__ input,
                                     const __nv_bfloat16* __restrict__ gamma,
                                     __nv_bfloat16* __restrict__ output, int rows,
                                     int channels) {
  const int channel = blockIdx.x * blockDim.x + threadIdx.x;
  if (channel >= channels) return;
  const float scale = __bfloat162float(gamma[channel]);
  const long long stride = static_cast<long long>(gridDim.y) * kRowsPerBlock;
  for (long long row_begin = blockIdx.y * kRowsPerBlock; row_begin < rows;
       row_begin += stride) {
    const long long row_end = min(static_cast<long long>(rows), row_begin + kRowsPerBlock);
    for (long long row = row_begin; row < row_end; ++row) {
      const long long index = static_cast<long long>(row) * channels + channel;
      output[index] =
          __float2bfloat16(__bfloat162float(input[index]) * scale);
    }
  }
}

__global__ void window_attention_kernel(
    const __nv_bfloat16* __restrict__ query, const __nv_bfloat16* __restrict__ key,
    const __nv_bfloat16* __restrict__ value, __nv_bfloat16* __restrict__ output,
    int heads, int window, float scale) {
  const int lane = threadIdx.x;
  const int block = blockIdx.x;
  const int token = block / heads;
  const int head = block - token * heads;
  const long long own = (static_cast<long long>(token) * heads + head) * 64;
  const float query_low = __bfloat162float(query[own + lane]);
  const float query_high = __bfloat162float(query[own + lane + 32]);
  int first = token - window + 1;
  if (first < 0) first = 0;
  float maximum = -INFINITY;
  for (int other = first; other <= token; ++other) {
    const long long base = (static_cast<long long>(other) * heads + head) * 64;
    float partial = query_low * __bfloat162float(key[base + lane]) +
                    query_high * __bfloat162float(key[base + lane + 32]);
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
      partial += __shfl_down_sync(0xffffffffu, partial, offset);
    const float score = __shfl_sync(0xffffffffu, partial, 0) * scale;
    maximum = fmaxf(maximum, score);
  }
  float denominator = 0.0f;
  float accumulator_low = 0.0f;
  float accumulator_high = 0.0f;
  for (int other = first; other <= token; ++other) {
    const long long base = (static_cast<long long>(other) * heads + head) * 64;
    float partial = query_low * __bfloat162float(key[base + lane]) +
                    query_high * __bfloat162float(key[base + lane + 32]);
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
      partial += __shfl_down_sync(0xffffffffu, partial, offset);
    const float score = __shfl_sync(0xffffffffu, partial, 0) * scale;
    const float probability = expf(score - maximum);
    denominator += probability;
    accumulator_low += probability * __bfloat162float(value[base + lane]);
    accumulator_high += probability * __bfloat162float(value[base + lane + 32]);
  }
  const float inverse = 1.0f / denominator;
  output[own + lane] = __float2bfloat16(accumulator_low * inverse);
  output[own + lane + 32] = __float2bfloat16(accumulator_high * inverse);
}

__device__ float norm_block_sum(float value, float* scratch) {
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1)
    value += __shfl_down_sync(0xffffffffu, value, offset);
  if (lane == 0) scratch[warp] = value;
  __syncthreads();
  const int warps = static_cast<int>((blockDim.x + 31) >> 5);
  if (threadIdx.x == 0) {
    float total = 0.0f;
    for (int index = 0; index < warps; ++index) total += scratch[index];
    scratch[0] = total;
  }
  __syncthreads();
  return scratch[0];
}

__global__ void rms_norm_hf_kernel(const __nv_bfloat16* __restrict__ input,
                                   const __nv_bfloat16* __restrict__ weight,
                                   __nv_bfloat16* __restrict__ output, int cols,
                                   float eps) {
  __shared__ float scratch[32];
  const __nv_bfloat16* source = input + static_cast<long long>(blockIdx.x) * cols;
  __nv_bfloat16* destination = output + static_cast<long long>(blockIdx.x) * cols;
  float square_sum = 0.0f;
  for (int column = threadIdx.x; column < cols; column += blockDim.x) {
    const float value = __bfloat162float(source[column]);
    square_sum += value * value;
  }
  const float total = norm_block_sum(square_sum, scratch);
  const float inverse = rsqrtf(total / static_cast<float>(cols) + eps);
  for (int column = threadIdx.x; column < cols; column += blockDim.x) {
    const float value = __bfloat162float(source[column]);
    const float rounded = round_bf16(value * inverse);
    destination[column] =
        __float2bfloat16(round_bf16(rounded * __bfloat162float(weight[column])));
  }
}

int status_of(cudaError_t error) { return error == cudaSuccess ? 0 : 1; }

}  // namespace

int snake_beta(const void* input, const void* alpha_exp, const void* beta_exp,
               void* output, int64_t rows, int64_t channels,
               cudaStream_t stream) {
  const long long count = static_cast<long long>(rows) * channels;
  const bool aligned = ((reinterpret_cast<uintptr_t>(input) |
                         reinterpret_cast<uintptr_t>(alpha_exp) |
                         reinterpret_cast<uintptr_t>(beta_exp) |
                         reinterpret_cast<uintptr_t>(output)) & 15) == 0;
  if (channels % kSnakeVec == 0 && aligned &&
      (count + kSnakeVec - 1) / kSnakeVec <= 2147483647LL) {
    const long long blocks =
        ((count + kSnakeVec - 1) / kSnakeVec + kThreads - 1) / kThreads;
    snake_beta_vec_kernel<<<static_cast<unsigned>(blocks), kThreads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(input),
        static_cast<const __nv_bfloat16*>(alpha_exp),
        static_cast<const __nv_bfloat16*>(beta_exp),
        static_cast<__nv_bfloat16*>(output), count, channels);
    return status_of(cudaGetLastError());
  }
  dim3 grid(static_cast<unsigned>((channels + kThreads - 1) / kThreads),
            static_cast<unsigned>(std::min<int64_t>(65535, (rows + kRowsPerBlock - 1) / kRowsPerBlock)));
  snake_beta_kernel<<<grid, kThreads, 0, stream>>>(
      static_cast<const __nv_bfloat16*>(input),
      static_cast<const __nv_bfloat16*>(alpha_exp),
      static_cast<const __nv_bfloat16*>(beta_exp),
      static_cast<__nv_bfloat16*>(output), static_cast<int>(rows),
      static_cast<int>(channels));
  return status_of(cudaGetLastError());
}

int snake_beta_bias(const void* input, const void* bias,
                    const void* alpha_exp, const void* beta_exp, void* output,
                    int64_t rows, int64_t channels, cudaStream_t stream) {
  const long long count = static_cast<long long>(rows) * channels;
  const bool aligned = ((reinterpret_cast<uintptr_t>(input) |
                         reinterpret_cast<uintptr_t>(bias) |
                         reinterpret_cast<uintptr_t>(alpha_exp) |
                         reinterpret_cast<uintptr_t>(beta_exp) |
                         reinterpret_cast<uintptr_t>(output)) & 15) == 0;
  if (channels % kSnakeVec == 0 && aligned &&
      (count + kSnakeVec - 1) / kSnakeVec <= 2147483647LL) {
    const long long blocks =
        ((count + kSnakeVec - 1) / kSnakeVec + kThreads - 1) / kThreads;
    snake_beta_bias_vec_kernel<<<static_cast<unsigned>(blocks), kThreads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(input),
        static_cast<const __nv_bfloat16*>(bias),
        static_cast<const __nv_bfloat16*>(alpha_exp),
        static_cast<const __nv_bfloat16*>(beta_exp),
        static_cast<__nv_bfloat16*>(output), count, channels);
    return status_of(cudaGetLastError());
  }
  dim3 grid(static_cast<unsigned>((channels + kThreads - 1) / kThreads),
            static_cast<unsigned>(std::min<int64_t>(65535, (rows + kRowsPerBlock - 1) / kRowsPerBlock)));
  snake_beta_bias_kernel<<<grid, kThreads, 0, stream>>>(
      static_cast<const __nv_bfloat16*>(input),
      static_cast<const __nv_bfloat16*>(bias),
      static_cast<const __nv_bfloat16*>(alpha_exp),
      static_cast<const __nv_bfloat16*>(beta_exp),
      static_cast<__nv_bfloat16*>(output), static_cast<int>(rows),
      static_cast<int>(channels));
  return status_of(cudaGetLastError());
}

int add_bias_residual(const void* residual, const void* current, const void* bias,
                      void* output, int64_t rows, int64_t cols,
                      cudaStream_t stream) {
  const long long count = static_cast<long long>(rows) * cols;
  const bool aligned = ((reinterpret_cast<uintptr_t>(residual) |
                         reinterpret_cast<uintptr_t>(current) |
                         reinterpret_cast<uintptr_t>(bias) |
                         reinterpret_cast<uintptr_t>(output)) & 15) == 0;
  if (cols % kSnakeVec == 0 && aligned &&
      (count + kSnakeVec - 1) / kSnakeVec <= 2147483647LL) {
    const long long blocks =
        ((count + kSnakeVec - 1) / kSnakeVec + kThreads - 1) / kThreads;
    add_bias_residual_vec_kernel<<<static_cast<unsigned>(blocks), kThreads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(residual),
        static_cast<const __nv_bfloat16*>(current),
        static_cast<const __nv_bfloat16*>(bias),
        static_cast<__nv_bfloat16*>(output), count, cols);
    return status_of(cudaGetLastError());
  }
  const long long blocks = (count + kThreads - 1) / kThreads;
  add_bias_residual_kernel<<<static_cast<unsigned>(blocks), kThreads, 0, stream>>>(
      static_cast<const __nv_bfloat16*>(residual),
      static_cast<const __nv_bfloat16*>(current),
      static_cast<const __nv_bfloat16*>(bias),
      static_cast<__nv_bfloat16*>(output), count, cols);
  return status_of(cudaGetLastError());
}

int clamp_bf16(const void* input, void* output, int64_t count, float low,
               float high, cudaStream_t stream) {
  const long long blocks = (static_cast<long long>(count) + kThreads - 1) / kThreads;
  const unsigned grid = static_cast<unsigned>(blocks < 8192 ? blocks : 8192);
  clamp_kernel<<<grid, kThreads, 0, stream>>>(
      static_cast<const __nv_bfloat16*>(input),
      static_cast<__nv_bfloat16*>(output), count, low, high);
  return status_of(cudaGetLastError());
}

int channel_scale(const void* input, const void* gamma, void* output,
                  int64_t rows, int64_t channels, cudaStream_t stream) {
  dim3 grid(static_cast<unsigned>((channels + kThreads - 1) / kThreads),
            static_cast<unsigned>(std::min<int64_t>(65535, (rows + kRowsPerBlock - 1) / kRowsPerBlock)));
  channel_scale_kernel<<<grid, kThreads, 0, stream>>>(
      static_cast<const __nv_bfloat16*>(input),
      static_cast<const __nv_bfloat16*>(gamma),
      static_cast<__nv_bfloat16*>(output), static_cast<int>(rows),
      static_cast<int>(channels));
  return status_of(cudaGetLastError());
}

int rms_norm_hf(const void* input, const void* weight, void* output,
                int64_t rows, int64_t cols, float eps, cudaStream_t stream) {
  if (cols <= 0 || cols > INT32_MAX) return 1;
  rms_norm_hf_kernel<<<static_cast<unsigned>(rows), kThreads, 0, stream>>>(
      static_cast<const __nv_bfloat16*>(input),
      static_cast<const __nv_bfloat16*>(weight),
      static_cast<__nv_bfloat16*>(output), static_cast<int>(cols), eps);
  return status_of(cudaGetLastError());
}

int window_attention(const void* query, const void* key, const void* value,
                     void* output, int tokens, int heads, int head_dim,
                     int window, float scale, cudaStream_t stream) {
  if (head_dim != 64 || window <= 0) return 1;
  window_attention_kernel<<<static_cast<unsigned>(tokens * heads), 32, 0, stream>>>(
      static_cast<const __nv_bfloat16*>(query),
      static_cast<const __nv_bfloat16*>(key),
      static_cast<const __nv_bfloat16*>(value),
      static_cast<__nv_bfloat16*>(output), heads, window, scale);
  return status_of(cudaGetLastError());
}

}  // namespace apxinf::cuda_new::code2wav
