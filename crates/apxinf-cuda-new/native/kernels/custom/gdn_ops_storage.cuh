#include "storage_precision.cuh"
// Copyright 2026 ApxInf contributors.
//
// Gated DeltaNet recurrent step, the linear-attention half of Qwen3.5.
//
// IMPORTANT: the update rule below is implemented from the architecture's
// documented form. It has NOT been checked against a reference engine running
// this checkpoint, so it validates as "this kernel computes the stated
// recurrence" and not yet as "this recurrence is the model's". Layer-wise
// comparison against a reference is still required before any accuracy claim.
//
// Per value head h, with k-head kh = h / (num_v_heads / num_k_heads):
//
//   S <- S * exp(g)                  decay, g <= 0
//   m  = S @ k                       [v_dim], what the state already predicts
//   d  = (v - m) * beta              the delta rule's correction
//   S <- S + outer(d, k)             rank-1 update
//   o  = S @ q
//
// State is [v_heads, v_dim, k_dim] in f32, which the checkpoint's
// `mamba_ssm_dtype: float32` asks for.

#include "gdn_ops.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace apxinf::cuda_new::APXINF_STORAGE_NAMESPACE {
using Storage = APXINF_STORAGE_TYPE;
using Precision = StoragePrecision<Storage>;
using StoragePair = typename Precision::Pair;
using ConvStorage = APXINF_CONV_STORAGE_TYPE;
#if APXINF_STORAGE_FP16
using LogStorage = float;
#else
using LogStorage = Storage;
#endif
__device__ float log_float(float value) { return value; }
__device__ float log_float(__nv_bfloat16 value) { return __bfloat162float(value); }
__device__ float conv_float(float value) { return value; }
__device__ float conv_float(__half value) { return __half2float(value); }
namespace {

// One warp per state row, four rows per block, float4 loads.
//
// The recurrence has a dependency that looks like it forces two passes over
// each row: the delta needs `predicted = S @ k`, which needs the whole row,
// and only then can the row be updated. Reading the row twice costs 2x the
// state traffic, and at 151 MiB of state per token across 48 layers that is
// the dominant cost of this kernel.
//
// A warp can hold one row in registers instead: 32 lanes x float4 = 128
// elements. Decay and the S@k reduction happen on the registers, the warp
// reduces to `predicted`, the delta is applied to the same registers, and the
// row is written back once. One read, one write.
__global__ void recurrent_step_kernel(
    float* __restrict__ state, const Storage* __restrict__ q,
    const Storage* __restrict__ k, const Storage* __restrict__ v,
    const float* __restrict__ decay, const float* __restrict__ beta,
    Storage* __restrict__ output, int v_heads, int k_heads, int v_dim,
    int k_dim) {
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int global_row = blockIdx.x * (blockDim.x >> 5) + warp;
  const int total_rows = v_heads * v_dim;
  if (global_row >= total_rows) return;

  const int head = global_row / v_dim;
  const int v_index = global_row % v_dim;
  const int k_head = head / (v_heads / k_heads);

  // Each lane owns four consecutive elements of the row.
  const int chunk = lane * 4;
  if (chunk >= k_dim) return;

  float4* row = reinterpret_cast<float4*>(
      state + (long long)global_row * k_dim);
  float4 s = row[lane];

  const float head_decay = expf(decay[head]);
  const Storage* k_row = k + (long long)k_head * k_dim + chunk;
  const Storage* q_row = q + (long long)k_head * k_dim + chunk;

  const float k0 = Precision::load(k_row[0]);
  const float k1 = Precision::load(k_row[1]);
  const float k2 = Precision::load(k_row[2]);
  const float k3 = Precision::load(k_row[3]);

  s.x *= head_decay;
  s.y *= head_decay;
  s.z *= head_decay;
  s.w *= head_decay;

  float predicted = s.x * k0 + s.y * k1 + s.z * k2 + s.w * k3;
  for (int offset = 16; offset > 0; offset >>= 1) {
    predicted += __shfl_down_sync(0xFFFFFFFFu, predicted, offset);
  }
  predicted = __shfl_sync(0xFFFFFFFFu, predicted, 0);

  const float delta =
      (Precision::load(v[head * v_dim + v_index]) - predicted) * beta[head];

  s.x += delta * k0;
  s.y += delta * k1;
  s.z += delta * k2;
  s.w += delta * k3;
  row[lane] = s;

  float out = s.x * Precision::load(q_row[0]) +
              s.y * Precision::load(q_row[1]) +
              s.z * Precision::load(q_row[2]) +
              s.w * Precision::load(q_row[3]);
  for (int offset = 16; offset > 0; offset >>= 1) {
    out += __shfl_down_sync(0xFFFFFFFFu, out, offset);
  }
  if (lane == 0) {
    // The reference scales the query by 1/sqrt(k_dim) before the recurrence
    // (torch_recurrent_gated_delta_rule: `query = query / query.shape[-1]**0.5`,
    // applied after the optional q/k L2 norm and unconditionally). q enters
    // only here, in the readout, so scaling the reduction is the same thing
    // and costs one multiply per row instead of one per element.
    //
    // This is not cosmetic even though a uniform factor would normally wash
    // out in the gated RMSNorm that follows. At this model's magnitudes
    // mean(core^2) is ~7e-10, far below `epsilon` = 1e-6, so that norm is
    // epsilon-dominated and very nearly linear -- it passes an input scale
    // error through instead of cancelling it.
    output[head * v_dim + v_index] =
        Precision::round(out * rsqrtf(static_cast<float>(k_dim)));
  }
}

// Verification advances a short, fixed token sequence. Keeping the complete
// 128-float state row resident across that sequence removes three redundant
// state reads while still materializing every rollback checkpoint.
template <bool PrefixOnly = false, bool SeparateSource = false, bool SaveCheckpoints = true>
__global__ void recurrent_verify_kernel(
    float* __restrict__ state, const float* __restrict__ initial_state,
    const Storage* __restrict__ q,
    const Storage* __restrict__ k, const Storage* __restrict__ v,
    const float* __restrict__ decay, const float* __restrict__ beta,
    Storage* __restrict__ output, float* __restrict__ checkpoints,
    int tokens, int v_heads, int k_heads, int v_dim, int k_dim,
    int q_row_stride, int k_row_stride, int v_row_stride) {
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int global_row = blockIdx.x * (blockDim.x >> 5) + warp;
  const int total_rows = v_heads * v_dim;
  if (global_row >= total_rows) return;

  const int head = global_row / v_dim;
  const int v_index = global_row % v_dim;
  const int k_head = head / (v_heads / k_heads);
  const int chunk = lane * 4;
  if (chunk >= k_dim) return;

  float4* row = reinterpret_cast<float4*>(
      state + (long long)global_row * k_dim);
  float4 s;
  if constexpr (SeparateSource) {
    s = reinterpret_cast<const float4*>(
        initial_state + (long long)global_row * k_dim)[lane];
  } else {
    s = row[lane];
  }
  const float q_scale = rsqrtf(static_cast<float>(k_dim));

  for (int token = 0; token < tokens; ++token) {
    const long long q_base =
        (long long)token * q_row_stride + (long long)k_head * k_dim + chunk;
    const long long k_base =
        (long long)token * k_row_stride + (long long)k_head * k_dim + chunk;
    const long long v_input_base =
        (long long)token * v_row_stride + (long long)head * v_dim + v_index;
    const long long v_output_base =
        ((long long)token * v_heads + head) * v_dim + v_index;
    const Storage* k_row = k + k_base;
    const Storage* q_row = q + q_base;
    const float k0 = Precision::load(k_row[0]);
    const float k1 = Precision::load(k_row[1]);
    const float k2 = Precision::load(k_row[2]);
    const float k3 = Precision::load(k_row[3]);
    const float head_decay = expf(decay[(long long)token * v_heads + head]);
    s.x *= head_decay;
    s.y *= head_decay;
    s.z *= head_decay;
    s.w *= head_decay;

    float predicted = s.x * k0 + s.y * k1 + s.z * k2 + s.w * k3;
    for (int offset = 16; offset > 0; offset >>= 1)
      predicted += __shfl_down_sync(0xFFFFFFFFu, predicted, offset);
    predicted = __shfl_sync(0xFFFFFFFFu, predicted, 0);
    const float delta =
        (Precision::load(v[v_input_base]) - predicted) *
        beta[(long long)token * v_heads + head];
    s.x += delta * k0;
    s.y += delta * k1;
    s.z += delta * k2;
    s.w += delta * k3;

    if (SaveCheckpoints && (!PrefixOnly || token + 1 < tokens)) {
      float4* checkpoint = reinterpret_cast<float4*>(
          checkpoints + (((long long)token * total_rows + global_row) * k_dim));
      checkpoint[lane] = s;
    }

    float out = s.x * Precision::load(q_row[0]) +
                s.y * Precision::load(q_row[1]) +
                s.z * Precision::load(q_row[2]) +
                s.w * Precision::load(q_row[3]);
    for (int offset = 16; offset > 0; offset >>= 1)
      out += __shfl_down_sync(0xFFFFFFFFu, out, offset);
    if (lane == 0)
      output[v_output_base] = Precision::round(out * q_scale);
  }
  row[lane] = s;
}

// Gated RMSNorm over each value head, then the z gate.
//
// Qwen3.5 uses `output_gate_type: swish`, so the gate is silu(z) rather than
// the sigmoid some GDN variants use -- reusing a sigmoid-gated path would be
// silently wrong.
__global__ void gated_norm_kernel(const Storage* __restrict__ input,
                                  const Storage* __restrict__ gate,
                                  const Storage* __restrict__ weight,
                                  Storage* __restrict__ output,
                                  int heads, int head_dim, float epsilon) {
  const int head = blockIdx.x;
  if (head >= heads) return;
  const long long base = (long long)head * head_dim;

  float sum = 0.0f;
  for (int index = threadIdx.x; index < head_dim; index += blockDim.x) {
    const float value = Precision::load(input[base + index]);
    sum += value * value;
  }
  for (int offset = 16; offset > 0; offset >>= 1) {
    sum += __shfl_down_sync(0xFFFFFFFFu, sum, offset);
  }
  __shared__ float total;
  if (threadIdx.x == 0) total = sum;
  __syncthreads();

  const float scale = rsqrtf(total / static_cast<float>(head_dim) + epsilon);
  for (int index = threadIdx.x; index < head_dim; index += blockDim.x) {
    const float norm_rounded = Precision::load(
        Precision::round(Precision::load(input[base + index]) * scale));
    const float normalized = norm_rounded * Precision::load(weight[index]);
    const float z = Precision::load(gate[base + index]);
    output[base + index] = Precision::round(normalized * z / (1.0f + __expf(-z)));
  }
}

// Causal depthwise conv1d over the recurrent window, advancing the ring of
// past inputs. Decode sees one token at a time, so the window is state.
__global__ void causal_conv_step_kernel(
    ConvStorage* __restrict__ window, const Storage* __restrict__ input,
    const Storage* __restrict__ weight, Storage* __restrict__ output,
    int channels, int kernel_width) {
  const int channel = blockIdx.x * blockDim.x + threadIdx.x;
  if (channel >= channels) return;

  ConvStorage* slot = window + (long long)channel * kernel_width;
  // Shift the window by one and append the new sample. kernel_width is 4 here,
  // so an explicit shift beats any ring-buffer indexing.
  for (int index = 0; index < kernel_width - 1; ++index) {
    slot[index] = slot[index + 1];
  }
  slot[kernel_width - 1] = Precision::load(input[channel]);

  float accumulator = 0.0f;
  for (int index = 0; index < kernel_width; ++index) {
    accumulator +=
        conv_float(slot[index]) * Precision::load(weight[channel * kernel_width + index]);
  }
  // The conv is followed by SiLU in this architecture.
  output[channel] =
      Precision::round(accumulator / (1.0f + __expf(-accumulator)));
}

template<bool SaveCheckpoints = true>
__global__ void causal_conv_verify_kernel(
    ConvStorage* __restrict__ window, const Storage* __restrict__ input,
    const Storage* __restrict__ weight,
    Storage* __restrict__ output, ConvStorage* __restrict__ checkpoints,
    int tokens, int channels, int kernel_width) {
  const int channel = blockIdx.x * blockDim.x + threadIdx.x;
  if (channel >= channels) return;
  constexpr int kMaxWidth = 8;
  float history[kMaxWidth];
  float weights[kMaxWidth];
  ConvStorage* slot = window + (long long)channel * kernel_width;
  for (int index = 0; index < kernel_width; ++index) {
    history[index] = slot[index];
    weights[index] =
        Precision::load(weight[(long long)channel * kernel_width + index]);
  }
  for (int token = 0; token < tokens; ++token) {
    for (int index = 0; index < kernel_width - 1; ++index)
      history[index] = history[index + 1];
    history[kernel_width - 1] =
        Precision::load(input[(long long)token * channels + channel]);
    float accumulator = 0.0f;
    for (int index = 0; index < kernel_width; ++index)
      accumulator += history[index] * weights[index];
    output[(long long)token * channels + channel] =
        Precision::round(accumulator / (1.0f + __expf(-accumulator)));
    if constexpr (SaveCheckpoints) {
    ConvStorage* checkpoint = checkpoints +
        ((long long)token * channels + channel) * kernel_width;
    for (int index = 0; index < kernel_width; ++index)
      checkpoint[index] = history[index];
    }
  }
  for (int index = 0; index < kernel_width; ++index)
    slot[index] = history[index];
}

// L2-normalize each head of q and k, which the delta rule requires for
// stability.
__global__ void l2_normalize_heads_kernel(Storage* __restrict__ data,
                                          int heads, int head_dim,
                                          float epsilon) {
  const int head = blockIdx.x;
  if (head >= heads) return;
  const long long base = (long long)head * head_dim;

  float sum = 0.0f;
  for (int index = threadIdx.x; index < head_dim; index += blockDim.x) {
    const float value = Precision::load(data[base + index]);
    sum += value * value;
  }
  for (int offset = 16; offset > 0; offset >>= 1) {
    sum += __shfl_down_sync(0xFFFFFFFFu, sum, offset);
  }
  __shared__ float total;
  if (threadIdx.x == 0) total = sum;
  __syncthreads();

  const float scale = rsqrtf(total + epsilon);
  for (int index = threadIdx.x; index < head_dim; index += blockDim.x) {
    data[base + index] =
        Precision::round(Precision::load(data[base + index]) * scale);
  }
}

__global__ void l2_normalize_heads_seq_kernel(
    Storage* __restrict__ data, int tokens, int heads, int head_dim,
    int row_stride, float epsilon) {
  const int row = blockIdx.x;
  if (row >= tokens * heads) return;
  const int token = row / heads;
  const int head = row % heads;
  const long long base =
      (long long)token * row_stride + (long long)head * head_dim;
  float sum = 0.0f;
  for (int index = threadIdx.x; index < head_dim; index += blockDim.x) {
    const float value = Precision::load(data[base + index]);
    sum += value * value;
  }
  for (int offset = 16; offset > 0; offset >>= 1)
    sum += __shfl_down_sync(0xFFFFFFFFu, sum, offset);
  const float scale = rsqrtf(__shfl_sync(0xFFFFFFFFu, sum, 0) + epsilon);
  for (int index = threadIdx.x; index < head_dim; index += blockDim.x)
    data[base + index] =
        Precision::round(Precision::load(data[base + index]) * scale);
}

// g = -exp(A_log) * softplus(a + dt_bias), the log decay; beta = sigmoid(b).
__global__ void decay_and_beta_kernel(const Storage* __restrict__ a,
                                      const Storage* __restrict__ b,
                                      const LogStorage* __restrict__ a_log,
                                      const Storage* __restrict__ dt_bias,
                                      float* __restrict__ decay,
                                      float* __restrict__ beta, int heads) {
  const int head = blockIdx.x * blockDim.x + threadIdx.x;
  if (head >= heads) return;
  const float shifted =
      Precision::load(a[head]) + Precision::load(dt_bias[head]);
  // softplus, guarded so large inputs do not overflow the exponential.
  const float softplus =
      shifted > 20.0f ? shifted : log1pf(__expf(shifted));
  decay[head] = -__expf(log_float(a_log[head])) * softplus;
  const float raw = Precision::load(b[head]);
  beta[head] = 1.0f / (1.0f + __expf(-raw));
}


// Batched causal depthwise conv1d over a whole prompt, then SiLU.
//
// Structurally this follows Dao-AILab/causal-conv1d's forward kernel, but its
// parallelization does NOT transfer, because the layouts are transposed.
// That reference stores x as [batch, channel, seqlen] -- one channel's
// timesteps are contiguous -- so it vectorizes along time and passes the
// kernel_width-1 boundary values between threads through shared memory.
//
// Here x is [tokens, channels]: time-major. One channel's timesteps are
// strided by `channels`, so vectorizing along time would scatter. Assigning
// one thread per channel instead makes adjacent threads read adjacent
// channels -- fully coalesced -- and, because each thread owns its channel for
// the whole sequence, the cross-thread history exchange disappears entirely.
// The window lives in registers and never reaches shared memory.
//
// What is taken from the reference is the arithmetic: the causal window
// indexing, the zero left boundary, and folding SiLU into the same pass.
__global__ void causal_conv_forward_kernel(
    const Storage* __restrict__ input,
    const Storage* __restrict__ weight,
    Storage* __restrict__ output, ConvStorage* __restrict__ window,
    int tokens, int channels, int kernel_width, int tokens_per_tile) {
  const int channel = blockIdx.x * blockDim.x + threadIdx.x;
  if (channel >= channels) return;
  const int token_begin = blockIdx.y * tokens_per_tile;
  const int token_end = min(tokens, token_begin + tokens_per_tile);

  // kernel_width is 4 for this checkpoint; a fixed-size register window beats
  // indexing through memory. history[kernel_width-1] is the newest sample.
  constexpr int kMaxWidth = 8;
  float history[kMaxWidth];
#pragma unroll
  for (int index = 0; index < kMaxWidth; ++index) history[index] = 0.0f;
  for (int index = 0; index < kernel_width; ++index) {
    const int source_token = token_begin - kernel_width + index;
    if (source_token >= 0) {
      history[index] = Precision::load(
          input[(long long)source_token * channels + channel]);
    }
  }

  float weights[kMaxWidth];
  for (int index = 0; index < kernel_width; ++index) {
    weights[index] =
        Precision::load(weight[(long long)channel * kernel_width + index]);
  }

  // Prefill starts from a zero window: token 0 sees only itself, which is what
  // a left-padded causal conv means. The single-token path carries its window
  // across calls instead, and this kernel reseeds it at the end.
  for (int token = token_begin; token < token_end; ++token) {
    const float sample =
        Precision::load(input[(long long)token * channels + channel]);
    for (int index = 0; index < kernel_width - 1; ++index) {
      history[index] = history[index + 1];
    }
    history[kernel_width - 1] = sample;

    float accumulator = 0.0f;
    for (int index = 0; index < kernel_width; ++index) {
      accumulator += history[index] * weights[index];
    }
    output[(long long)token * channels + channel] =
        Precision::round(accumulator / (1.0f + __expf(-accumulator)));
  }

  // Hand the tail to the single-token path. Without this, the first decode
  // step after a prompt convolves against an empty window and is wrong --
  // silently, because the shapes still line up.
  if (window != nullptr && token_end == tokens) {
    ConvStorage* slot = window + (long long)channel * kernel_width;
    for (int index = 0; index < kernel_width; ++index) {
      slot[index] = history[index];
    }
  }
}

template<int KernelWidth>
__global__ void causal_conv_forward_pair_kernel(
    const Storage* __restrict__ input,
    const Storage* __restrict__ weight,
    Storage* __restrict__ output, ConvStorage* __restrict__ window,
    int tokens, int channels, int kernel_width, int tokens_per_tile) {
  if constexpr (KernelWidth != 0) kernel_width = KernelWidth;
  const int pair = blockIdx.x * blockDim.x + threadIdx.x;
  const int channel0 = pair * 2;
  if (channel0 >= channels) return;
  const int channel1 = channel0 + 1;
  const int token_begin = blockIdx.y * tokens_per_tile;
  const int token_end = min(tokens, token_begin + tokens_per_tile);

  constexpr int kMaxWidth = 8;
  float history0[kMaxWidth] = {};
  float history1[kMaxWidth] = {};
  float weights0[kMaxWidth];
  float weights1[kMaxWidth];
  for (int index = 0; index < kernel_width; ++index) {
    const int source_token = token_begin - kernel_width + index;
    if (source_token >= 0) {
      history0[index] = Precision::load(input[(long long)source_token * channels + channel0]);
      if (channel1 < channels) history1[index] = Precision::load(input[(long long)source_token * channels + channel1]);
    }
    weights0[index] = Precision::load(weight[(long long)channel0 * kernel_width + index]);
    if (channel1 < channels) weights1[index] = Precision::load(weight[(long long)channel1 * kernel_width + index]);
  }

  for (int token = token_begin; token < token_end; ++token) {
    const long long base = (long long)token * channels;
    const float sample0 = Precision::load(input[base + channel0]);
    const float sample1 = channel1 < channels ? Precision::load(input[base + channel1]) : 0.0f;
    for (int index = 0; index < kernel_width - 1; ++index) {
      history0[index] = history0[index + 1];
      history1[index] = history1[index + 1];
    }
    history0[kernel_width - 1] = sample0;
    history1[kernel_width - 1] = sample1;
    float accumulator0 = 0.0f;
    float accumulator1 = 0.0f;
    for (int index = 0; index < kernel_width; ++index) {
      accumulator0 += history0[index] * weights0[index];
      accumulator1 += history1[index] * weights1[index];
    }
    output[base + channel0] = Precision::round(accumulator0 / (1.0f + __expf(-accumulator0)));
    if (channel1 < channels) output[base + channel1] = Precision::round(accumulator1 / (1.0f + __expf(-accumulator1)));
  }

  if (window != nullptr && token_end == tokens) {
    ConvStorage* slot0 = window + (long long)channel0 * kernel_width;
    ConvStorage* slot1 = window + (long long)channel1 * kernel_width;
    for (int index = 0; index < kernel_width; ++index) {
      slot0[index] = history0[index];
      if (channel1 < channels) slot1[index] = history1[index];
    }
  }
}

// Sequence-axis decay and beta: the single-token kernel with a token axis.
// Same arithmetic, one element per (token, head).
__global__ void decay_and_beta_seq_kernel(
    const Storage* __restrict__ a, const Storage* __restrict__ b,
    const LogStorage* __restrict__ a_log,
    const Storage* __restrict__ dt_bias, float* __restrict__ decay,
    float* __restrict__ beta, int tokens, int heads) {
  const long long index = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  const long long total = (long long)tokens * heads;
  if (index >= total) return;
  // a_log and dt_bias are per-head parameters, shared across tokens.
  const int head = (int)(index % heads);

  const float shifted =
      Precision::load(a[index]) + Precision::load(dt_bias[head]);
  const float softplus = shifted > 20.0f ? shifted : log1pf(__expf(shifted));
  decay[index] = -__expf(log_float(a_log[head])) * softplus;
  const float raw = Precision::load(b[index]);
  beta[index] = 1.0f / (1.0f + __expf(-raw));
}

// Sequence-axis gated norm: one block per (token, head).
template<typename Input>
__device__ __forceinline__ float norm_input(const Input* input, long long index) {
  return Precision::load(input[index]);
}

template<>
__device__ __forceinline__ float norm_input<__half>(const __half* input, long long index) {
  return Precision::load(Precision::round(__half2float(input[index])));
}

template<typename Input>
__global__ void gated_norm_seq_kernel(const Input* __restrict__ input,
                                      const Storage* __restrict__ gate,
                                      const Storage* __restrict__ weight,
                                      Storage* __restrict__ output,
                                      int tokens, int heads, int head_dim,
                                      float epsilon) {
  const int lane = threadIdx.x & 31;
  const long long row = (long long)blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
  if (row >= (long long)tokens * heads) return;
  const long long base = row * head_dim;

  float sum = 0.0f;
  for (int index = lane; index < head_dim; index += 32) {
    const float value = norm_input(input, base + index);
    sum += value * value;
  }
  for (int offset = 16; offset > 0; offset >>= 1) {
    sum += __shfl_down_sync(0xFFFFFFFFu, sum, offset);
  }
  const float total = __shfl_sync(0xFFFFFFFFu, sum, 0);

  const float scale = rsqrtf(total / static_cast<float>(head_dim) + epsilon);
  for (int index = lane; index < head_dim; index += 32) {
    const float norm_rounded =
        Precision::load(Precision::round(norm_input(input, base + index) * scale));
    const float normalized = norm_rounded * Precision::load(weight[index]);
    const float z = Precision::load(gate[base + index]);
    output[base + index] =
        Precision::round(normalized * z / (1.0f + __expf(-z)));
  }
}

// Fused fixed-head-dimension path used by Qwen3.8. It preserves the BF16
// output boundary, then quantizes that rounded value for the following GEMV.
template <typename Input, bool StoreRounded = true>
__global__ void gated_norm_quantize_kernel(
    const Input* __restrict__ input,
    const Storage* __restrict__ gate,
    const Storage* __restrict__ weight,
    Storage* __restrict__ output, uint8_t* __restrict__ quantized,
    int rows, float epsilon, float inverse_scale) {
  const int lane = threadIdx.x & 31;
  const int row = blockIdx.x * 4 + threadIdx.x / 32;
  if (row >= rows) return;
  const long long base = static_cast<long long>(row) * 128;
  float values[4];
  float total = 0.0f;
#pragma unroll
  for (int slot = 0; slot < 4; ++slot) {
    const int column = lane + slot * 32;
    values[slot] = norm_input(input, base + column);
    total += values[slot] * values[slot];
  }
  for (int offset = 16; offset > 0; offset >>= 1)
    total += __shfl_down_sync(0xffffffff, total, offset);
  total = __shfl_sync(0xffffffff, total, 0);
  const float scale = rsqrtf(total / 128.0f + epsilon);
#pragma unroll
  for (int slot = 0; slot < 4; ++slot) {
    const int column = lane + slot * 32;
    const float norm_rounded =
        Precision::load(Precision::round(values[slot] * scale));
    const float normalized = norm_rounded * Precision::load(weight[column]);
    const float z = Precision::load(gate[base + column]);
    const Storage rounded =
        Precision::round(normalized * z / (1.0f + __expf(-z)));
    if constexpr (StoreRounded) output[base + column] = rounded;
    quantized[base + column] = __nv_cvt_float_to_fp8(
        Precision::load(rounded) * inverse_scale, __NV_SATFINITE, __NV_E4M3);
  }
}
__global__ void widen_f16_to_bf16_kernel(const __half* __restrict__ input,
                                         Storage* __restrict__ output,
                                         long long count) {
  const long long index = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= count) return;
  output[index] = Precision::round(__half2float(input[index]));
}

// Prepare a chunk of the GDN projection for the FlashInfer prefill kernel.
//
// That kernel wants what ours does not: q, k and v split into separate
// contiguous FP16 tensors, q and k L2-normalized by the caller (it refuses to
// do it itself), q left unscaled (the scale is a kernel argument), and the
// decay as a linear-space alpha rather than our natural log.
//
// All of that is one pass over the conv output. As separate steps it would
// reread the same bytes four times, and at 2048 tokens the projection is 40 MB
// -- enough for the conversion to cost as much as the kernel it feeds.
//
//   fused   [tokens, row_width] bf16, q | k | v laid out along each row
//   q_out   [tokens, k_heads, dim] fp16, L2-normalized
//   k_out   [tokens, k_heads, dim] fp16, L2-normalized
//   v_out   [tokens, v_heads, dim] fp16
//   g_in    [tokens, v_heads] f32, natural-log decay
//   alpha   [tokens, v_heads] f32, exp(g)
//
// One block per token; the block walks the heads, using all its threads for
// each L2 reduction.
// 1024 threads is the CUDA maximum, so 32 warps bounds the partials.
constexpr int kMaxWarpsPerBlock = 32;

__global__ void gdn_prepare_prefill_kernel(
    const Storage* __restrict__ fused, __half* __restrict__ q_out,
    __half* __restrict__ k_out, __half* __restrict__ v_out,
    const float* __restrict__ g_in, float* __restrict__ alpha, int tokens,
    int row_width, int k_heads, int v_heads, int dim, float epsilon) {
  const int token = blockIdx.x;
  if (token >= tokens) return;
  const int tid = threadIdx.x;
  const long long row = (long long)token * row_width;

  // A block reduction, not a warp one. The block is `dim` = 128 threads, so
  // four warps cover a head and a bare __shfl_down_sync would reduce only the
  // first 32 elements -- an L2 norm over a quarter of the vector, which stays
  // finite and plausible-looking while being entirely wrong. (The older
  // l2_normalize_heads_kernel launches 32 threads, so a warp reduction is
  // enough there; this one cannot copy it.)
  __shared__ float partials[kMaxWarpsPerBlock];
  __shared__ float reduced;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int warps = (blockDim.x + 31) / 32;

  // q and k: normalize each head, then narrow.
  for (int pass = 0; pass < 2; ++pass) {
    const int offset = pass * k_heads * dim;
    __half* destination = pass == 0 ? q_out : k_out;
    for (int head = 0; head < k_heads; ++head) {
      const Storage* source = fused + row + offset + (long long)head * dim;
      float sum = 0.0f;
      for (int index = tid; index < dim; index += blockDim.x) {
        const float value = Precision::load(source[index]);
        sum += value * value;
      }
      for (int shift = 16; shift > 0; shift >>= 1) {
        sum += __shfl_down_sync(0xFFFFFFFFu, sum, shift);
      }
      if (lane == 0) partials[warp] = sum;
      __syncthreads();
      if (tid == 0) {
        float total = 0.0f;
        for (int index = 0; index < warps; ++index) total += partials[index];
        reduced = total;
      }
      __syncthreads();
      const float inverse = rsqrtf(reduced + epsilon);
      __half* out = destination + ((long long)token * k_heads + head) * dim;
      for (int index = tid; index < dim; index += blockDim.x) {
        out[index] = __float2half(Precision::load(source[index]) * inverse);
      }
      __syncthreads();
    }
  }

  // v: narrowed as-is. No normalization, no scaling.
  const int v_offset = 2 * k_heads * dim;
  const long long v_span = (long long)v_heads * dim;
  for (long long index = tid; index < v_span; index += blockDim.x) {
    v_out[(long long)token * v_span + index] =
        __float2half(Precision::load(fused[row + v_offset + index]));
  }

  // The kernel takes linear-space decay; ours is a natural log.
  for (int head = tid; head < v_heads; head += blockDim.x) {
    alpha[(long long)token * v_heads + head] =
        __expf(g_in[(long long)token * v_heads + head]);
  }
}

__global__ void gdn_prepare_prefill_preserved_warp_kernel(
    const Storage* __restrict__ fused, __half* __restrict__ q_out,
    __half* __restrict__ k_out, __half* __restrict__ v_out,
    const float* __restrict__ g_in, float* __restrict__ alpha, int tokens,
    int row_width, int k_heads, int v_heads, int dim, float epsilon) {
  const int token = blockIdx.x;
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const long long row = (long long)token * row_width;
  for (int head_block = warp; head_block < 2 * k_heads; head_block += 8) {
    const auto* source = fused + row + (long long)head_block * 128;
    float values[4];
    float sums[4];
#pragma unroll
    for (int part = 0; part < 4; ++part) {
      values[part] = Precision::load(source[part * 32 + lane]);
      sums[part] = 0.0f;
      sums[part] += values[part] * values[part];
    }
#pragma unroll
    for (int shift = 16; shift > 0; shift >>= 1) {
#pragma unroll
      for (int part = 0; part < 4; ++part)
        sums[part] += __shfl_down_sync(0xffffffffu, sums[part], shift);
    }
    float total = 0.0f;
#pragma unroll
    for (int part = 0; part < 4; ++part) total += sums[part];
    total = __shfl_sync(0xffffffffu, total, 0);
    const float inverse = rsqrtf(total + epsilon);
    auto* destination = head_block < k_heads ? q_out : k_out;
    const long long offset = ((long long)token * k_heads + head_block % k_heads) * 128;
#pragma unroll
    for (int part = 0; part < 4; ++part)
      destination[offset + part * 32 + lane] = __float2half(values[part] * inverse);
  }
  const long long span = (long long)v_heads * 128;
  for (long long index = threadIdx.x; index < span; index += blockDim.x)
    v_out[(long long)token * span + index] =
        __float2half(Precision::load(fused[row + 2 * k_heads * 128 + index]));
  for (int head = threadIdx.x; head < v_heads; head += blockDim.x)
    alpha[(long long)token * v_heads + head] = __expf(g_in[(long long)token * v_heads + head]);
}

template<int HeadsPerBlock>
__global__ void fused_conv_prepare_kernel(
    const Storage* input, const Storage* weights,
    const ConvStorage* initial_window,
    __half* query, __half* key, __half* value, const float* decay,
    float* alpha, int tokens, int key_heads, int value_heads, float epsilon) {
  const int token = blockIdx.x;
  const int lane = threadIdx.x % 32;
  const int warp = threadIdx.x / 32;
  const int heads = 2 * key_heads + value_heads;
  const int channels = heads * 128;
  const int first_head = blockIdx.y * HeadsPerBlock;
  for (int head = first_head + warp; head < min(heads, first_head + HeadsPerBlock); head += 8) {
    float values[4];
    float sums[4];
#pragma unroll
    for (int part = 0; part < 4; ++part) {
      const int channel = head * 128 + part * 32 + lane;
      float accumulator = 0.0f;
#pragma unroll
      for (int tap = 0; tap < 4; ++tap) {
        const int source_token = token - 3 + tap;
        const float sample = source_token < 0
            ? conv_float(initial_window[(long long)channel * 4 + source_token + 4])
            : Precision::load(input[(long long)source_token * channels + channel]);
        accumulator += sample * Precision::load(weights[channel * 4 + tap]);
      }
      values[part] = Precision::load(Precision::round(accumulator / (1.0f + __expf(-accumulator))));
      sums[part] = 0.0f;
      sums[part] += values[part] * values[part];
    }
    if (head < 2 * key_heads) {
#pragma unroll
      for (int shift = 16; shift > 0; shift >>= 1) {
#pragma unroll
        for (int part = 0; part < 4; ++part)
          sums[part] += __shfl_down_sync(0xffffffffu, sums[part], shift);
      }
      float total = 0.0f;
#pragma unroll
      for (int part = 0; part < 4; ++part) total += sums[part];
      total = __shfl_sync(0xffffffffu, total, 0);
      const float inverse = rsqrtf(total + epsilon);
      __half* destination = head < key_heads ? query : key;
      const long long offset = ((long long)token * key_heads + head % key_heads) * 128;
#pragma unroll
      for (int part = 0; part < 4; ++part)
        destination[offset + part * 32 + lane] = __float2half(values[part] * inverse);
    } else {
      const int value_head = head - 2 * key_heads;
      const long long offset = ((long long)token * value_heads + value_head) * 128;
#pragma unroll
      for (int part = 0; part < 4; ++part)
        value[offset + part * 32 + lane] = __float2half(values[part]);
      if (lane == 0) alpha[(long long)token * value_heads + value_head] = __expf(decay[(long long)token * value_heads + value_head]);
    }
  }
}


template<int HeadsPerBlock>
__global__ void fused_conv_prepare_temporal4_kernel(
    const Storage* input, const Storage* weights,
    const ConvStorage* initial_window,
    __half* query, __half* key, __half* value, const float* decay,
    float* alpha, int tokens, int key_heads, int value_heads, float epsilon) {
  const int first_token = blockIdx.x * 4;
  const int lane = threadIdx.x % 32;
  const int warp = threadIdx.x / 32;
  const int heads = 2 * key_heads + value_heads;
  const int channels = heads * 128;
  const int first_head = blockIdx.y * HeadsPerBlock;
  for (int head = first_head + warp; head < min(heads, first_head + HeadsPerBlock); head += 8) {
    // Keep the original four-tap arithmetic and reuse only its source values.
    float history[3][4];
    float coefficients[4][4];
#pragma unroll
    for (int part = 0; part < 4; ++part) {
      const int channel = head * 128 + part * 32 + lane;
#pragma unroll
      for (int tap = 0; tap < 4; ++tap)
        coefficients[tap][part] = Precision::load(weights[channel * 4 + tap]);
#pragma unroll
      for (int prior = 0; prior < 3; ++prior) {
        const int source_token = first_token - 3 + prior;
        history[prior][part] = source_token < 0
            ? conv_float(initial_window[(long long)channel * 4 + source_token + 4])
            : Precision::load(input[(long long)source_token * channels + channel]);
      }
    }
#pragma unroll 1
    for (int step = 0; step < 4; ++step) {
      const int token = first_token + step;
      float current[4];
      float values[4];
      float sums[4];
#pragma unroll
      for (int part = 0; part < 4; ++part) {
        const int channel = head * 128 + part * 32 + lane;
        current[part] = Precision::load(input[(long long)token * channels + channel]);
        float accumulator = 0.0f;
#pragma unroll
        for (int tap = 0; tap < 4; ++tap) {
          const float sample = tap < 3 ? history[tap][part] : current[part];
          accumulator += sample * coefficients[tap][part];
        }
        values[part] = Precision::load(Precision::round(accumulator / (1.0f + __expf(-accumulator))));
        sums[part] = 0.0f;
        sums[part] += values[part] * values[part];
      }
      if (head < 2 * key_heads) {
#pragma unroll
        for (int shift = 16; shift > 0; shift >>= 1) {
#pragma unroll
          for (int part = 0; part < 4; ++part)
            sums[part] += __shfl_down_sync(0xffffffffu, sums[part], shift);
        }
        float total = 0.0f;
#pragma unroll
      for (int part = 0; part < 4; ++part) total += sums[part];
      total = __shfl_sync(0xffffffffu, total, 0);
      const float inverse = rsqrtf(total + epsilon);
      __half* destination = head < key_heads ? query : key;
      const long long offset = ((long long)token * key_heads + head % key_heads) * 128;
#pragma unroll
      for (int part = 0; part < 4; ++part)
        destination[offset + part * 32 + lane] = __float2half(values[part] * inverse);
    } else {
      const int value_head = head - 2 * key_heads;
      const long long offset = ((long long)token * value_heads + value_head) * 128;
#pragma unroll
      for (int part = 0; part < 4; ++part)
        value[offset + part * 32 + lane] = __float2half(values[part]);
      if (lane == 0) alpha[(long long)token * value_heads + value_head] = __expf(decay[(long long)token * value_heads + value_head]);
    }
#pragma unroll
      for (int part = 0; part < 4; ++part) {
        history[0][part] = history[1][part];
        history[1][part] = history[2][part];
        history[2][part] = current[part];
      }
    }
  }
}

#if APXINF_STORAGE_FP16
// Keep one future input row batch in registers on the qualified Thor device.
// The fixed op still owns no workspace, stream or persistent device storage.
bool fp16_conv_read_ahead_enabled() {
  static const bool enabled = [] {
    const char* value = std::getenv("APXINF_FP16_GDN_CONV_READ_AHEAD");
    return value == nullptr || std::strcmp(value, "0") != 0;
  }();
  if (!enabled) return false;
  int device = -1;
  if (cudaGetDevice(&device) != cudaSuccess) return false;
  struct DeviceSupport { int device = -1; bool supported = false; };
  static thread_local DeviceSupport cached;
  if (cached.device != device) {
    cudaDeviceProp properties{};
    if (cudaGetDeviceProperties(&properties, device) != cudaSuccess) return false;
    cached = {device, ((properties.major == 10 && properties.minor == 1 &&
                        properties.multiProcessorCount == 14) ||
                        (properties.major == 11 && properties.minor == 0 &&
                         properties.multiProcessorCount == 20))};
  }
  return cached.supported;
}

bool fp16_conv_vector_taps_enabled() {
  int device = -1;
  if (cudaGetDevice(&device) != cudaSuccess) return false;
  struct Support { int device = -1; bool supported = false; };
  static thread_local Support cached;
  if (cached.device != device) {
    cudaDeviceProp properties{};
    if (cudaGetDeviceProperties(&properties, device) != cudaSuccess) return false;
    cached = {device, properties.major == 11 && properties.minor == 0 &&
                      properties.multiProcessorCount == 20};
  }
  return cached.supported;
}

template<int HeadsPerBlock, bool VectorWeights = false>
__global__ void fused_conv_prepare_temporal4_read_ahead_kernel(
    const Storage* input, const Storage* weights,
    const ConvStorage* initial_window,
    __half* query, __half* key, __half* value, const float* decay,
    float* alpha, int tokens, int key_heads, int value_heads, float epsilon) {
  const int first_token = blockIdx.x * 4;
  const int lane = threadIdx.x % 32;
  const int warp = threadIdx.x / 32;
  const int heads = 2 * key_heads + value_heads;
  const int channels = heads * 128;
  const int first_head = blockIdx.y * HeadsPerBlock;
  for (int head = first_head + warp; head < min(heads, first_head + HeadsPerBlock); head += 8) {
    // Keep the original four-tap arithmetic and reuse only its source values.
    float history[3][4];
    float coefficients[4][4];
#pragma unroll
    for (int part = 0; part < 4; ++part) {
      const int channel = head * 128 + part * 32 + lane;
      if constexpr (VectorWeights) {
        const uint2 packed = *reinterpret_cast<const uint2*>(weights + channel * 4);
        const __half* taps = reinterpret_cast<const __half*>(&packed);
#pragma unroll
        for (int tap = 0; tap < 4; ++tap)
          coefficients[tap][part] = Precision::load(taps[tap]);
      } else {
#pragma unroll
        for (int tap = 0; tap < 4; ++tap)
          coefficients[tap][part] = Precision::load(weights[channel * 4 + tap]);
      }
#pragma unroll
      for (int prior = 0; prior < 3; ++prior) {
        const int source_token = first_token - 3 + prior;
        history[prior][part] = source_token < 0
            ? conv_float(initial_window[(long long)channel * 4 + source_token + 4])
            : Precision::load(input[(long long)source_token * channels + channel]);
      }
    }
    float current[4];
#pragma unroll
    for (int part = 0; part < 4; ++part) current[part] = Precision::load(input[(long long)first_token * channels + head * 128 + part * 32 + lane]);
#pragma unroll 1
    for (int step = 0; step < 4; ++step) {
      const int token = first_token + step;
      float next[4];
#pragma unroll
      for (int part = 0; part < 4; ++part) {
        if (step < 3) {
          const Storage* address = input + (long long)(token + 1) * channels +
                                   head * 128 + part * 32 + lane;
          unsigned short bits;
          // Issue the real future load before the current step's arithmetic.
          asm volatile("ld.global.u16 %0, [%1];"
                       : "=h"(bits) : "l"(address) : "memory");
          next[part] = __half2float(__ushort_as_half(bits));
        } else {
          next[part] = 0.0f;
        }
      }
      float values[4];
      float sums[4];
#pragma unroll
      for (int part = 0; part < 4; ++part) {
        float accumulator = 0.0f;
#pragma unroll
        for (int tap = 0; tap < 4; ++tap) {
          const float sample = tap < 3 ? history[tap][part] : current[part];
          accumulator += sample * coefficients[tap][part];
        }
        values[part] = Precision::load(Precision::round(accumulator / (1.0f + __expf(-accumulator))));
        sums[part] = 0.0f;
        sums[part] += values[part] * values[part];
      }
      if (head < 2 * key_heads) {
#pragma unroll
        for (int shift = 16; shift > 0; shift >>= 1) {
#pragma unroll
          for (int part = 0; part < 4; ++part)
            sums[part] += __shfl_down_sync(0xffffffffu, sums[part], shift);
        }
        float total = 0.0f;
#pragma unroll
      for (int part = 0; part < 4; ++part) total += sums[part];
      total = __shfl_sync(0xffffffffu, total, 0);
      const float inverse = rsqrtf(total + epsilon);
      __half* destination = head < key_heads ? query : key;
      const long long offset = ((long long)token * key_heads + head % key_heads) * 128;
#pragma unroll
      for (int part = 0; part < 4; ++part)
        destination[offset + part * 32 + lane] = __float2half(values[part] * inverse);
    } else {
      const int value_head = head - 2 * key_heads;
      const long long offset = ((long long)token * value_heads + value_head) * 128;
#pragma unroll
      for (int part = 0; part < 4; ++part)
        value[offset + part * 32 + lane] = __float2half(values[part]);
      if (lane == 0) alpha[(long long)token * value_heads + value_head] = __expf(decay[(long long)token * value_heads + value_head]);
    }
#pragma unroll
      for (int part = 0; part < 4; ++part) {
        history[0][part] = history[1][part];
        history[1][part] = history[2][part];
        history[2][part] = current[part];
        current[part] = next[part];
      }
    }
  }
}

// Qualified vector-tap path: constrain registers to improve resident warp count.
template<int HeadsPerBlock, int Warps>
__global__ __launch_bounds__(32 * Warps, 8) void fused_conv_prepare_temporal4_occupancy_kernel(
    const Storage* input, const Storage* weights,
    const ConvStorage* initial_window,
    __half* query, __half* key, __half* value, const float* decay,
    float* alpha, int tokens, int key_heads, int value_heads, float epsilon) {
  const int first_token = blockIdx.x * 4;
  const int lane = threadIdx.x % 32;
  const int warp = threadIdx.x / 32;
  const int heads = 2 * key_heads + value_heads;
  const int channels = heads * 128;
  const int first_head = blockIdx.y * HeadsPerBlock;
  for (int head = first_head + warp; head < min(heads, first_head + HeadsPerBlock); head += Warps) {
    // Keep the original four-tap arithmetic and reuse only its source values.
    float history[3][4];
    float coefficients[4][4];
#pragma unroll
    for (int part = 0; part < 4; ++part) {
      const int channel = head * 128 + part * 32 + lane;
      if constexpr (true) {
        const uint2 packed = *reinterpret_cast<const uint2*>(weights + channel * 4);
        const __half* taps = reinterpret_cast<const __half*>(&packed);
#pragma unroll
        for (int tap = 0; tap < 4; ++tap)
          coefficients[tap][part] = Precision::load(taps[tap]);
      } else {
#pragma unroll
        for (int tap = 0; tap < 4; ++tap)
          coefficients[tap][part] = Precision::load(weights[channel * 4 + tap]);
      }
#pragma unroll
      for (int prior = 0; prior < 3; ++prior) {
        const int source_token = first_token - 3 + prior;
        history[prior][part] = source_token < 0
            ? conv_float(initial_window[(long long)channel * 4 + source_token + 4])
            : Precision::load(input[(long long)source_token * channels + channel]);
      }
    }
    float current[4];
#pragma unroll
    for (int part = 0; part < 4; ++part) current[part] = Precision::load(input[(long long)first_token * channels + head * 128 + part * 32 + lane]);
#pragma unroll 1
    for (int step = 0; step < 4; ++step) {
      const int token = first_token + step;
      float next[4];
#pragma unroll
      for (int part = 0; part < 4; ++part) {
        if (step < 3) {
          const Storage* address = input + (long long)(token + 1) * channels +
                                   head * 128 + part * 32 + lane;
          unsigned short bits;
          // Issue the real future load before the current step's arithmetic.
          asm volatile("ld.global.u16 %0, [%1];"
                       : "=h"(bits) : "l"(address) : "memory");
          next[part] = __half2float(__ushort_as_half(bits));
        } else {
          next[part] = 0.0f;
        }
      }
      float values[4];
      float sums[4];
#pragma unroll
      for (int part = 0; part < 4; ++part) {
        float accumulator = 0.0f;
#pragma unroll
        for (int tap = 0; tap < 4; ++tap) {
          const float sample = tap < 3 ? history[tap][part] : current[part];
          accumulator += sample * coefficients[tap][part];
        }
        values[part] = Precision::load(Precision::round(accumulator / (1.0f + __expf(-accumulator))));
        sums[part] = 0.0f;
        sums[part] += values[part] * values[part];
      }
      if (head < 2 * key_heads) {
#pragma unroll
        for (int shift = 16; shift > 0; shift >>= 1) {
#pragma unroll
          for (int part = 0; part < 4; ++part)
            sums[part] += __shfl_down_sync(0xffffffffu, sums[part], shift);
        }
        float total = 0.0f;
#pragma unroll
      for (int part = 0; part < 4; ++part) total += sums[part];
      total = __shfl_sync(0xffffffffu, total, 0);
      const float inverse = rsqrtf(total + epsilon);
      __half* destination = head < key_heads ? query : key;
      const long long offset = ((long long)token * key_heads + head % key_heads) * 128;
#pragma unroll
      for (int part = 0; part < 4; ++part)
        destination[offset + part * 32 + lane] = __float2half(values[part] * inverse);
    } else {
      const int value_head = head - 2 * key_heads;
      const long long offset = ((long long)token * value_heads + value_head) * 128;
#pragma unroll
      for (int part = 0; part < 4; ++part)
        value[offset + part * 32 + lane] = __float2half(values[part]);
      if (lane == 0) alpha[(long long)token * value_heads + value_head] = __expf(decay[(long long)token * value_heads + value_head]);
    }
#pragma unroll
      for (int part = 0; part < 4; ++part) {
        history[0][part] = history[1][part];
        history[1][part] = history[2][part];
        history[2][part] = current[part];
        current[part] = next[part];
      }
    }
  }
}

// One warp owns a head over four tokens. All warps of a CTA have
// the same Q/K vs V role. No head loop or inter-warp synchronization.
__global__ void conv_head_tile(
    const Storage* __restrict__ input, const Storage* __restrict__ weights,
    const ConvStorage* __restrict__ window, __half* __restrict__ q,
    __half* __restrict__ k, __half* __restrict__ v,
    const float* __restrict__ decay, float* __restrict__ alpha,
    float epsilon) {
  const int head = blockIdx.x * 4 + threadIdx.x / 32;
  const int lane = threadIdx.x & 31;
  const int t = blockIdx.y * 4;
  float y[4][4];
#pragma unroll
  for (int p = 0; p < 4; ++p) {
    int c = head * 128 + 32 * p + lane;
    uint2 taps = *reinterpret_cast<const uint2*>(weights + 4 * c);
    float w[4], x[7];
#pragma unroll
    for (int j = 0; j < 4; ++j)
      w[j] = Precision::load(reinterpret_cast<const __half*>(&taps)[j]);
#pragma unroll
    for (int j = 0; j < 7; ++j) {
      int r = t + j - 3;
      x[j] = r < 0 ? conv_float(window[4 * c + r + 4])
                   : Precision::load(input[r * 8192 + c]);
    }
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      float a = 0.f;
#pragma unroll
      for (int j = 0; j < 4; ++j) a += x[s+j] * w[j];
      y[s][p] = Precision::load(Precision::round(a / (1.f + __expf(-a))));
    }
  }
#pragma unroll
  for (int s = 0; s < 4; ++s) {
    if (head < 32) {
      float total = 0.f;
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        float sum = 0.f;
        sum += y[s][p] * y[s][p];
#pragma unroll
        for (int d = 16; d; d >>= 1)
          sum += __shfl_down_sync(0xffffffffu, sum, d);
        total += sum;
      }
      float inv = rsqrtf(__shfl_sync(0xffffffffu, total, 0) + epsilon);
      __half* dst = head < 16 ? q : k;
#pragma unroll
      for (int p = 0; p < 4; ++p)
        dst[((t+s)*16 + head%16)*128 + 32*p + lane] = __float2half(y[s][p]*inv);
    } else {
#pragma unroll
      for (int p = 0; p < 4; ++p)
        v[((t+s)*32 + head-32)*128 + 32*p + lane] = __float2half(y[s][p]);
      // One warp covers all 32 scalar decay values, contiguous in memory.
      if (head == 32) alpha[(t+s)*32 + lane] = __expf(decay[(t+s)*32 + lane]);
    }
  }
}

#endif

// Restrict temporal reuse to disjoint storage; preserve the original dispatch
// for callers whose buffers overlap, without adding aliasing assumptions.
bool conv_temporal_storage_disjoint(const void* input, const void* weight,
                                   const void* window, const void* query,
                                   const void* key, const void* value,
                                   const void* decay, const void* alpha, int tokens) {
  const void* pointers[] = {input, weight, window, query, key, value, decay, alpha};
  const uintptr_t rows = static_cast<uintptr_t>(tokens);
  const uintptr_t lengths[] = {
      rows * 8192 * 2, 8192ULL * 4 * 2, 8192ULL * 4 * sizeof(ConvStorage),
      rows * 16 * 128 * 2, rows * 16 * 128 * 2,
      rows * 32 * 128 * 2, rows * 32 * 4, rows * 32 * 4};
  for (int i = 0; i < 8; ++i) {
    const uintptr_t begin = reinterpret_cast<uintptr_t>(pointers[i]);
    if (begin == 0 || begin > UINTPTR_MAX - lengths[i]) return false;
    for (int j = 0; j < i; ++j) {
      const uintptr_t other = reinterpret_cast<uintptr_t>(pointers[j]);
      if (begin < other + lengths[j] && other < begin + lengths[i]) return false;
    }
  }
  return true;
}

__global__ void conv_final_window_kernel(const Storage* input, ConvStorage* window, int tokens, int channels) {
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= channels * 4) return;
  const int token = tokens - 4 + index % 4;
  window[index] = token < 0 ? 0.0f : Precision::load(input[(long long)token * channels + index / 4]);
}

__global__ void gdn_prepare_prefill_parallel_kernel(
    const Storage* __restrict__ fused, __half* __restrict__ q_out,
    __half* __restrict__ k_out, __half* __restrict__ v_out,
    const float* __restrict__ g_in, float* __restrict__ alpha, int tokens,
    int row_width, int k_heads, int v_heads, int dim, float epsilon) {
  const int token = blockIdx.x;
  if (token >= tokens) return;
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const long long row = (long long)token * row_width;
  if (warp < 2 * k_heads) {
    const int pass = warp / k_heads;
    const int head = warp % k_heads;
    const int offset = pass * k_heads * dim;
    const Storage* source = fused + row + offset + (long long)head * dim;
    float sum = 0.0f;
    for (int index = lane; index < dim; index += 32) {
      const float value = Precision::load(source[index]);
      sum += value * value;
    }
    for (int shift = 16; shift > 0; shift >>= 1) {
      sum += __shfl_down_sync(0xFFFFFFFFu, sum, shift);
    }
    const float inverse = rsqrtf(sum + epsilon);
    __half* destination = pass == 0 ? q_out : k_out;
    __half* output = destination + ((long long)token * k_heads + head) * dim;
    for (int index = lane; index < dim; index += 32) {
      output[index] = __float2half(Precision::load(source[index]) * inverse);
    }
  }
  const long long v_span = (long long)v_heads * dim;
  for (long long index = threadIdx.x; index < v_span; index += blockDim.x) {
    v_out[(long long)token * v_span + index] =
        __float2half(Precision::load(fused[row + 2 * k_heads * dim + index]));
  }
  for (int head = threadIdx.x; head < v_heads; head += blockDim.x) {
    alpha[(long long)token * v_heads + head] =
        __expf(g_in[(long long)token * v_heads + head]);
  }
}

__global__ void gdn_prepare_prefill_warp_kernel(
    const Storage* __restrict__ fused, __half* __restrict__ q_out,
    __half* __restrict__ k_out, __half* __restrict__ v_out,
    const float* __restrict__ g_in, float* __restrict__ alpha, int tokens,
    int row_width, int k_heads, int v_heads, int dim, float epsilon) {
  const int token = blockIdx.x;
  if (token >= tokens) return;
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int warps = blockDim.x >> 5;
  const long long row = (long long)token * row_width;

  for (int logical_head = warp; logical_head < 2 * k_heads;
       logical_head += warps) {
    const int pass = logical_head / k_heads;
    const int head = logical_head - pass * k_heads;
    const int offset = pass * k_heads * dim;
    const Storage* source =
        fused + row + offset + (long long)head * dim;
    float sum = 0.0f;
    for (int index = lane; index < dim; index += 32) {
      const float value = Precision::load(source[index]);
      sum += value * value;
    }
    for (int shift = 16; shift > 0; shift >>= 1) {
      sum += __shfl_down_sync(0xFFFFFFFFu, sum, shift);
    }
    const float inverse = rsqrtf(sum + epsilon);
    __half* destination = pass == 0 ? q_out : k_out;
    __half* output = destination + ((long long)token * k_heads + head) * dim;
    for (int index = lane; index < dim; index += 32) {
      output[index] = __float2half(Precision::load(source[index]) * inverse);
    }
  }

  const long long v_span = (long long)v_heads * dim;
  for (long long index = threadIdx.x; index < v_span; index += blockDim.x) {
    v_out[(long long)token * v_span + index] =
        __float2half(Precision::load(fused[row + 2 * k_heads * dim + index]));
  }
  for (int head = threadIdx.x; head < v_heads; head += blockDim.x) {
    alpha[(long long)token * v_heads + head] =
        __expf(g_in[(long long)token * v_heads + head]);
  }
}

}  // namespace

int gdn_widen_f16_to_bf16(const void* input, void* output, long long count,
                          cudaStream_t stream) {
  if (count <= 0) return -1;
  const int threads = 256;
  const long long blocks = (count + threads - 1) / threads;
  widen_f16_to_bf16_kernel<<<(int)blocks, threads, 0, stream>>>(
      static_cast<const __half*>(input),
      static_cast<Storage*>(output), count);
  return cudaGetLastError() == cudaSuccess ? 0 : -2;
}

int gdn_conv_prepare(const void* input, const void* weight,
                               void* window, void* q_out, void* k_out,
                               void* v_out, const void* decay, void* alpha,
                               int tokens, int k_heads, int v_heads,
                               float epsilon, cudaStream_t stream) {
  const long long channel_count = (2LL * k_heads + v_heads) * 128;
  if (tokens <= 0 || k_heads <= 0 || v_heads <= 0 || channel_count > 536870911)
    return -1;
  const int channels = static_cast<int>(channel_count);
  const int head_groups = (2 * k_heads + v_heads + 79) / 80;
  const bool temporal4 = tokens >= 1024 && tokens % 4 == 0 &&
      (APXINF_STORAGE_FP16 || tokens == 4096) && k_heads == 16 && v_heads == 32 &&
      conv_temporal_storage_disjoint(input, weight, window, q_out, k_out, v_out,
                                     decay, alpha, tokens);
#if APXINF_STORAGE_FP16
  // Short grids need more independent warps. Keep temporal4 for long sequences.
  if (tokens >= 64 && tokens < 1024 && tokens % 4 == 0 && k_heads == 16 && v_heads == 32 &&
      (reinterpret_cast<uintptr_t>(weight) & 7u) == 0 &&
      conv_temporal_storage_disjoint(input, weight, window, q_out,
          k_out, v_out, decay, alpha, tokens) &&
      fp16_conv_read_ahead_enabled() && fp16_conv_vector_taps_enabled()) {
    conv_head_tile<<<dim3(16, tokens / 4), 128, 0, stream>>>(
        static_cast<const Storage*>(input), static_cast<const Storage*>(weight),
        static_cast<const ConvStorage*>(window), static_cast<__half*>(q_out),
        static_cast<__half*>(k_out), static_cast<__half*>(v_out),
        static_cast<const float*>(decay), static_cast<float*>(alpha), epsilon);
  } else
#endif
  if (temporal4) {
#if APXINF_STORAGE_FP16
  if (fp16_conv_read_ahead_enabled()) {
    if ((reinterpret_cast<uintptr_t>(weight) & 7u) == 0 && fp16_conv_vector_taps_enabled()) {
    fused_conv_prepare_temporal4_occupancy_kernel<80, 4><<<dim3(tokens / 4, head_groups), 128, 0, stream>>>(
        static_cast<const Storage*>(input),
        static_cast<const Storage*>(weight), static_cast<const ConvStorage*>(window),
        static_cast<__half*>(q_out), static_cast<__half*>(k_out), static_cast<__half*>(v_out),
        static_cast<const float*>(decay), static_cast<float*>(alpha),
        tokens, k_heads, v_heads, epsilon);
    } else {
    fused_conv_prepare_temporal4_read_ahead_kernel<80><<<dim3(tokens / 4, head_groups), 256, 0, stream>>>(
        static_cast<const Storage*>(input),
        static_cast<const Storage*>(weight), static_cast<const ConvStorage*>(window),
        static_cast<__half*>(q_out), static_cast<__half*>(k_out), static_cast<__half*>(v_out),
        static_cast<const float*>(decay), static_cast<float*>(alpha),
        tokens, k_heads, v_heads, epsilon);
    }
  } else
#endif
  {
  fused_conv_prepare_temporal4_kernel<80><<<dim3(tokens / 4, head_groups), 256, 0, stream>>>(
      static_cast<const Storage*>(input),
      static_cast<const Storage*>(weight), static_cast<const ConvStorage*>(window),
      static_cast<__half*>(q_out), static_cast<__half*>(k_out), static_cast<__half*>(v_out),
      static_cast<const float*>(decay), static_cast<float*>(alpha),
      tokens, k_heads, v_heads, epsilon);
  }
  } else {
  fused_conv_prepare_kernel<80><<<dim3(tokens, head_groups), 256, 0, stream>>>(
      static_cast<const Storage*>(input),
      static_cast<const Storage*>(weight), static_cast<const ConvStorage*>(window),
      static_cast<__half*>(q_out), static_cast<__half*>(k_out), static_cast<__half*>(v_out),
      static_cast<const float*>(decay), static_cast<float*>(alpha),
      tokens, k_heads, v_heads, epsilon);
  }
  const auto result = cudaGetLastError();
  if (result != cudaSuccess) return static_cast<int>(result);
  conv_final_window_kernel<<<(channels * 4 + 255LL) / 256, 256, 0, stream>>>(
      static_cast<const Storage*>(input), static_cast<ConvStorage*>(window),
      tokens, channels);
  return static_cast<int>(cudaGetLastError());
}

int gdn_prepare_prefill(const void* fused, void* q_out, void* k_out,
                           void* v_out, const void* g, void* alpha, int tokens,
                           int row_width, int k_heads, int v_heads, int dim,
                           float epsilon, cudaStream_t stream) {
  if (tokens <= 0 || row_width <= 0 || k_heads <= 0 || v_heads <= 0 ||
      dim <= 0) {
    return -1;
  }
  if (2 * k_heads * dim + v_heads * dim > row_width) return -2;
  const char* parallel = std::getenv("APXINF_GDN_PREPARE_PARALLEL");
  if (parallel != nullptr && std::strcmp(parallel, "5") == 0 && dim == 128) {
    gdn_prepare_prefill_preserved_warp_kernel<<<tokens, 256, 0, stream>>>(
        static_cast<const Storage*>(fused), static_cast<__half*>(q_out),
        static_cast<__half*>(k_out), static_cast<__half*>(v_out),
        static_cast<const float*>(g), static_cast<float*>(alpha), tokens,
        row_width, k_heads, v_heads, dim, epsilon);
    return cudaGetLastError() == cudaSuccess ? 0 : -3;
  }
  if (parallel != nullptr && std::strcmp(parallel, "2") == 0 &&
      dim == 128 && k_heads <= 16 && v_heads <= 48) {
    gdn_prepare_prefill_warp_kernel<<<tokens, 256, 0, stream>>>(
        static_cast<const Storage*>(fused), static_cast<__half*>(q_out),
        static_cast<__half*>(k_out), static_cast<__half*>(v_out),
        static_cast<const float*>(g), static_cast<float*>(alpha), tokens,
        row_width, k_heads, v_heads, dim, epsilon);
    return cudaGetLastError() == cudaSuccess ? 0 : -3;
  }
  if (parallel != nullptr && std::strcmp(parallel, "1") == 0 && dim == 128 &&
      k_heads <= 16 && v_heads <= 48) {
    gdn_prepare_prefill_parallel_kernel<<<tokens, 1024, 0, stream>>>(
        static_cast<const Storage*>(fused), static_cast<__half*>(q_out),
        static_cast<__half*>(k_out), static_cast<__half*>(v_out),
        static_cast<const float*>(g), static_cast<float*>(alpha), tokens,
        row_width, k_heads, v_heads, dim, epsilon);
    return cudaGetLastError() == cudaSuccess ? 0 : -3;
  }
  const int threads = dim >= 128 ? 128 : dim;
  gdn_prepare_prefill_kernel<<<tokens, threads, 0, stream>>>(
      static_cast<const Storage*>(fused), static_cast<__half*>(q_out),
      static_cast<__half*>(k_out), static_cast<__half*>(v_out),
      static_cast<const float*>(g), static_cast<float*>(alpha), tokens,
      row_width, k_heads, v_heads, dim, epsilon);
  return cudaGetLastError() == cudaSuccess ? 0 : -3;
}


int gdn_causal_conv_forward(const void* input, const void* weight,
                            void* output, void* window, int tokens,
                            int channels, int kernel_width,
                            cudaStream_t stream) {
  if (tokens <= 0 || channels <= 0 || kernel_width <= 0) return -1;
  // The register window is fixed at 8; a wider kernel would silently truncate.
  if (kernel_width > 8) return -4;
  const int threads = 256;
  const char* tile_env = std::getenv("APXINF_GDN_PREFILL_TILE");
  int tokens_per_tile = tokens;
  if (tile_env != nullptr && tile_env[0] != '\0') {
    const int requested_tile = std::atoi(tile_env);
    if (requested_tile > 0) tokens_per_tile = requested_tile;
  } else {
    const char* tiled = std::getenv("APXINF_GDN_PREFILL_TILED");
    if (tiled != nullptr && tiled[0] == '1') tokens_per_tile = 64;
  }
  const bool pair_path = channels % 2 == 0 && std::getenv("APXINF_GDN_CONV_PAIR") != nullptr &&
                         std::atoi(std::getenv("APXINF_GDN_CONV_PAIR")) == 1;
  const int logical_channels = pair_path ? (channels + 1) / 2 : channels;
  const int blocks = (logical_channels + threads - 1) / threads;
  const dim3 grid(blocks, (tokens + tokens_per_tile - 1) / tokens_per_tile);
  if (pair_path && kernel_width == 4) {
    causal_conv_forward_pair_kernel<4><<<grid, threads, 0, stream>>>(
        static_cast<const Storage*>(input),
        static_cast<const Storage*>(weight),
        static_cast<Storage*>(output), static_cast<ConvStorage*>(window), tokens,
        channels, kernel_width, tokens_per_tile);
  } else if (pair_path) {
    causal_conv_forward_pair_kernel<0><<<grid, threads, 0, stream>>>(
        static_cast<const Storage*>(input),
        static_cast<const Storage*>(weight),
        static_cast<Storage*>(output), static_cast<ConvStorage*>(window), tokens,
        channels, kernel_width, tokens_per_tile);
  } else {
    causal_conv_forward_kernel<<<grid, threads, 0, stream>>>(
      static_cast<const Storage*>(input),
      static_cast<const Storage*>(weight),
      static_cast<Storage*>(output), static_cast<ConvStorage*>(window), tokens,
      channels, kernel_width, tokens_per_tile);
  }
  return cudaGetLastError() == cudaSuccess ? 0 : -2;
}

int gdn_decay_and_beta_seq(const void* a, const void* b, const void* a_log,
                           const void* dt_bias, void* decay, void* beta,
                           int tokens, int heads, cudaStream_t stream) {
  if (tokens <= 0 || heads <= 0) return -1;
  const int threads = 128;
  const long long total = (long long)tokens * heads;
  const long long blocks = (total + threads - 1) / threads;
  decay_and_beta_seq_kernel<<<(int)blocks, threads, 0, stream>>>(
      static_cast<const Storage*>(a),
      static_cast<const Storage*>(b),
      static_cast<const LogStorage*>(a_log),
      static_cast<const Storage*>(dt_bias), static_cast<float*>(decay),
      static_cast<float*>(beta), tokens, heads);
  return cudaGetLastError() == cudaSuccess ? 0 : -2;
}

int gdn_gated_norm_seq(const void* input, const void* gate, const void* weight,
                       void* output, int tokens, int heads, int head_dim,
                       float epsilon, cudaStream_t stream) {
  if (tokens <= 0 || heads <= 0 || head_dim <= 0) return -1;
  const char* grouped = std::getenv("APXINF_GDN_PREFILL_TILED");
  const int warps = grouped != nullptr && grouped[0] == '1' ? 4 : 1;
  const int threads = warps * 32;
  const long long blocks = ((long long)tokens * heads + warps - 1) / warps;
  gated_norm_seq_kernel<<<(int)blocks, threads, 0, stream>>>(
      static_cast<const Storage*>(input),
      static_cast<const Storage*>(gate),
      static_cast<const Storage*>(weight),
      static_cast<Storage*>(output), tokens, heads, head_dim, epsilon);
  return cudaGetLastError() == cudaSuccess ? 0 : -2;
}

int gdn_gated_norm_quantize(const void* input, const void* gate,
                            const void* weight, void* output, void* quantized,
                            int rows, bool fp16_input, float epsilon, float input_scale,
                            cudaStream_t stream) {
  if (rows <= 0 || !(epsilon > 0.0f) || !(input_scale > 0.0f)) return -1;
  const int blocks = (rows + 3) / 4;
  if (fp16_input) {
    gated_norm_quantize_kernel<<<blocks, 128, 0, stream>>>(
        static_cast<const __half*>(input),
        static_cast<const Storage*>(gate),
        static_cast<const Storage*>(weight),
        static_cast<Storage*>(output),
        static_cast<uint8_t*>(quantized), rows, epsilon, 1.0f / input_scale);
  } else {
    gated_norm_quantize_kernel<<<blocks, 128, 0, stream>>>(
        static_cast<const Storage*>(input),
        static_cast<const Storage*>(gate),
        static_cast<const Storage*>(weight),
        static_cast<Storage*>(output),
        static_cast<uint8_t*>(quantized), rows, epsilon, 1.0f / input_scale);
  }
  return cudaGetLastError() == cudaSuccess ? 0 : -2;
}


int gdn_gated_norm_seq_f16(const void* input, const void* gate, const void* weight,
                          void* output, int tokens, int heads, int head_dim,
                          float epsilon, cudaStream_t stream) {
  if (tokens <= 0 || heads <= 0 || head_dim <= 0) return -1;
  // Reuse the existing four-warp path for the long Qwen3.5 FP16-input
  // profile. Each warp retains its original row, lanes and reduction order.
  // Other FP16 profiles keep their legacy policy; the convolution selector
  // sharing this environment name and the BF16 entry point are unchanged.
  const bool fixed_long_profile = tokens >= 4096 && heads == 32 && head_dim == 128;
  const char* grouped = fixed_long_profile
      ? nullptr : std::getenv("APXINF_GDN_PREFILL_TILED");
  const int warps = fixed_long_profile || (grouped != nullptr && grouped[0] == '1') ? 4 : 1;
  const int threads = warps * 32;
  const long long blocks = ((long long)tokens * heads + warps - 1) / warps;
  gated_norm_seq_kernel<<<(int)blocks, threads, 0, stream>>>(
      static_cast<const __half*>(input),
      static_cast<const Storage*>(gate),
      static_cast<const Storage*>(weight),
      static_cast<Storage*>(output), tokens, heads, head_dim, epsilon);
  return cudaGetLastError() == cudaSuccess ? 0 : -2;
}

int gdn_recurrent_step(void* state, const void* q, const void* k,
                       const void* v, const void* decay, const void* beta,
                       void* output, int v_heads, int k_heads, int v_dim,
                       int k_dim, cudaStream_t stream) {
  if (v_heads <= 0 || k_heads <= 0 || v_dim <= 0 || k_dim <= 0) return -1;
  if (v_heads % k_heads != 0) return -2;
  // One warp holds a row as 32 lanes x float4, so k_dim must be exactly 128.
  // Rejecting is better than silently taking a slower general path.
  if (k_dim != 128) return -4;
  // Eight independent rows per block halves the grid launch count for the
  // 48x128 state update. The kernel has no inter-row synchronization, so the
  // larger block only trades a little register residency for less scheduler
  // overhead and better SM occupancy on Thor's 20-SM device.
  constexpr int kRowsPerBlock = 8;
  const int threads = kRowsPerBlock * 32;
  const int blocks = (v_heads * v_dim + kRowsPerBlock - 1) / kRowsPerBlock;
  recurrent_step_kernel<<<blocks, threads, 0, stream>>>(
      static_cast<float*>(state), static_cast<const Storage*>(q),
      static_cast<const Storage*>(k),
      static_cast<const Storage*>(v), static_cast<const float*>(decay),
      static_cast<const float*>(beta), static_cast<Storage*>(output),
      v_heads, k_heads, v_dim, k_dim);
  return cudaGetLastError() == cudaSuccess ? 0 : -3;
}

int gdn_recurrent_verify(void* state, const void* q, const void* k,
                         const void* v, const void* decay, const void* beta,
                         void* output, void* checkpoints, int tokens,
                         int v_heads, int k_heads, int v_dim, int k_dim,
                         int q_row_stride, int k_row_stride,
                         int v_row_stride, cudaStream_t stream) {
  if (tokens <= 0 || v_heads <= 0 || k_heads <= 0 || v_dim <= 0 ||
      k_dim <= 0 || v_heads % k_heads != 0) return -1;
  if (k_dim != 128) return -4;
  constexpr int kRowsPerBlock = 8;
  const int threads = kRowsPerBlock * 32;
  const int blocks =
      (v_heads * v_dim + kRowsPerBlock - 1) / kRowsPerBlock;
  recurrent_verify_kernel<><<<blocks, threads, 0, stream>>>(
      static_cast<float*>(state), nullptr, static_cast<const Storage*>(q),
      static_cast<const Storage*>(k),
      static_cast<const Storage*>(v), static_cast<const float*>(decay),
      static_cast<const float*>(beta), static_cast<Storage*>(output),
      static_cast<float*>(checkpoints), tokens, v_heads, k_heads, v_dim,
      k_dim, q_row_stride, k_row_stride, v_row_stride);
  return cudaGetLastError() == cudaSuccess ? 0 : -3;
}

#if APXINF_STORAGE_FP16
int gdn_recurrent_scan(void* state, const void* q, const void* k,
                         const void* v, const void* decay, const void* beta,
                         void* output, int tokens,
                         int v_heads, int k_heads, int v_dim, int k_dim,
                         int q_row_stride, int k_row_stride,
                         int v_row_stride, cudaStream_t stream) {
  if (tokens <= 0 || tokens > 63 || v_heads <= 0 || k_heads <= 0 || v_dim <= 0 ||
      k_dim <= 0 || v_heads % k_heads != 0) return -1;
  if (k_dim != 128) return -4;
  constexpr int kRowsPerBlock = 8;
  const int threads = kRowsPerBlock * 32;
  const int blocks =
      (v_heads * v_dim + kRowsPerBlock - 1) / kRowsPerBlock;
  recurrent_verify_kernel<false, false, false><<<blocks, threads, 0, stream>>>(
      static_cast<float*>(state), nullptr, static_cast<const Storage*>(q),
      static_cast<const Storage*>(k),
      static_cast<const Storage*>(v), static_cast<const float*>(decay),
      static_cast<const float*>(beta), static_cast<Storage*>(output),
      nullptr, tokens, v_heads, k_heads, v_dim,
      k_dim, q_row_stride, k_row_stride, v_row_stride);
  return cudaGetLastError() == cudaSuccess ? 0 : -3;
}

#endif

int gdn_recurrent_verify_from_source(void* state, const void* source, const void* q, const void* k,
                         const void* v, const void* decay, const void* beta,
                         void* output, void* checkpoints, int tokens,
                         int v_heads, int k_heads, int v_dim, int k_dim,
                         int q_row_stride, int k_row_stride,
                         int v_row_stride, cudaStream_t stream) {
  if (tokens <= 0 || v_heads <= 0 || k_heads <= 0 || v_dim <= 0 ||
      k_dim <= 0 || v_heads % k_heads != 0) return -1;
  if (k_dim != 128) return -4;
  if (tokens > 8 || v_heads > INT32_MAX / v_dim ||
      k_heads > INT32_MAX / k_dim || q_row_stride < k_heads * k_dim ||
      k_row_stride < k_heads * k_dim || v_row_stride < v_heads * v_dim ||
      (source == nullptr || source == state)) return -1;
  constexpr int kRowsPerBlock = 8;
  const int threads = kRowsPerBlock * 32;
  const int blocks =
      (v_heads * v_dim + kRowsPerBlock - 1) / kRowsPerBlock;
      recurrent_verify_kernel<true, true><<<blocks, threads, 0, stream>>>(
      static_cast<float*>(state), static_cast<const float*>(source), static_cast<const Storage*>(q),
      static_cast<const Storage*>(k),
      static_cast<const Storage*>(v), static_cast<const float*>(decay),
      static_cast<const float*>(beta), static_cast<Storage*>(output),
      static_cast<float*>(checkpoints), tokens, v_heads, k_heads, v_dim,
      k_dim, q_row_stride, k_row_stride, v_row_stride);
  return cudaGetLastError() == cudaSuccess ? 0 : -3;
}

int gdn_gated_norm(const void* input, const void* gate, const void* weight,
                   void* output, int heads, int head_dim, float epsilon,
                   cudaStream_t stream) {
  if (heads <= 0 || head_dim <= 0) return -1;
  const int threads = head_dim >= 32 ? 32 : head_dim;
  gated_norm_kernel<<<heads, threads, 0, stream>>>(
      static_cast<const Storage*>(input),
      static_cast<const Storage*>(gate),
      static_cast<const Storage*>(weight),
      static_cast<Storage*>(output), heads, head_dim, epsilon);
  return cudaGetLastError() == cudaSuccess ? 0 : -2;
}

int gdn_causal_conv_step(void* window, const void* input, const void* weight,
                         void* output, int channels, int kernel_width,
                         cudaStream_t stream) {
  if (channels <= 0 || kernel_width <= 0) return -1;
  const int threads = 256;
  const int blocks = (channels + threads - 1) / threads;
  causal_conv_step_kernel<<<blocks, threads, 0, stream>>>(
      static_cast<ConvStorage*>(window), static_cast<const Storage*>(input),
      static_cast<const Storage*>(weight),
      static_cast<Storage*>(output), channels, kernel_width);
  return cudaGetLastError() == cudaSuccess ? 0 : -2;
}

int gdn_causal_conv_verify(void* window, const void* input,
                           const void* weight, void* output,
                           void* checkpoints, int tokens, int channels,
                           int kernel_width, cudaStream_t stream) {
  if (tokens <= 0 || channels <= 0 || kernel_width <= 0 ||
      kernel_width > 8) return -1;
  const int threads = 256;
  const int blocks = (channels + threads - 1) / threads;
  causal_conv_verify_kernel<><<<blocks, threads, 0, stream>>>(
      static_cast<ConvStorage*>(window), static_cast<const Storage*>(input),
      static_cast<const Storage*>(weight),
      static_cast<Storage*>(output), static_cast<ConvStorage*>(checkpoints),
      tokens, channels, kernel_width);
  return cudaGetLastError() == cudaSuccess ? 0 : -2;
}

#if APXINF_STORAGE_FP16
int gdn_causal_conv_scan(void* window, const void* input,
                           const void* weight, void* output,
                           int tokens, int channels,
                           int kernel_width, cudaStream_t stream) {
  if (tokens <= 0 || tokens > 63 || channels <= 0 || kernel_width <= 0 ||
      kernel_width > 8) return -1;
  const int threads = 256;
  const int blocks = (channels + threads - 1) / threads;
  causal_conv_verify_kernel<false><<<blocks, threads, 0, stream>>>(
      static_cast<ConvStorage*>(window), static_cast<const Storage*>(input),
      static_cast<const Storage*>(weight),
      static_cast<Storage*>(output), nullptr,
      tokens, channels, kernel_width);
  return cudaGetLastError() == cudaSuccess ? 0 : -2;
}

#endif

int gdn_l2_normalize_heads(void* data, int heads, int head_dim, float epsilon,
                           cudaStream_t stream) {
  if (heads <= 0 || head_dim <= 0) return -1;
  const int threads = head_dim >= 32 ? 32 : head_dim;
  l2_normalize_heads_kernel<<<heads, threads, 0, stream>>>(
      static_cast<Storage*>(data), heads, head_dim, epsilon);
  return cudaGetLastError() == cudaSuccess ? 0 : -2;
}

int gdn_l2_normalize_heads_seq(void* data, int tokens, int heads,
                               int head_dim, int row_stride, float epsilon,
                               cudaStream_t stream) {
  if (tokens <= 0 || heads <= 0 || head_dim <= 0) return -1;
  const int threads = head_dim >= 32 ? 32 : head_dim;
  l2_normalize_heads_seq_kernel<<<tokens * heads, threads, 0, stream>>>(
      static_cast<Storage*>(data), tokens, heads, head_dim, row_stride,
      epsilon);
  return cudaGetLastError() == cudaSuccess ? 0 : -2;
}

int gdn_decay_and_beta(const void* a, const void* b, const void* a_log,
                       const void* dt_bias, void* decay, void* beta, int heads,
                       cudaStream_t stream) {
  if (heads <= 0) return -1;
  const int threads = 128;
  const int blocks = (heads + threads - 1) / threads;
  decay_and_beta_kernel<<<blocks, threads, 0, stream>>>(
      static_cast<const Storage*>(a),
      static_cast<const Storage*>(b),
      static_cast<const LogStorage*>(a_log),
      static_cast<const Storage*>(dt_bias), static_cast<float*>(decay),
      static_cast<float*>(beta), heads);
  return cudaGetLastError() == cudaSuccess ? 0 : -2;
}


// ---------------------------------------------------------------------------
// Gated DeltaNet chunked scan (parallel prefill).
//
// A faithful port of torch_chunk_gated_delta_rule (the forward-substitution
// export path) from modeling_qwen3_5.py. One block per value head; the chunk
// loop is sequential inside the block, but the intra-chunk work is a handful of
// 64x64 / 64x128 matmuls over the whole chunk at once, so a prefill of N tokens
// runs in N/chunk_size sequential steps instead of N.
//
// Conventions matched to the reference and to gdn_recurrent_step:
//   - q and k are L2-normalized per head in fp32 (use_qk_l2norm_in_kernel), then
//     q is scaled by k_dim**-0.5. Both are done here, in fp32.
//   - g is the log decay (<=0); beta the delta-rule gate. Both per (token, head).
//   - The recurrent state is carried in the PORT layout [v_heads, v_dim, k_dim]
//     (== reference [v_heads, k_dim, v_dim] with the last two axes transposed),
//     so prefill leaves exactly the state the single-token path expects.
//   - value head h reads key head h / (v_heads / k_heads).
//
// chunk_size is fixed at 64 and k_dim == v_dim == 128 for this checkpoint.
// ---------------------------------------------------------------------------

namespace {

constexpr int kChunk = 64;   // chunk_size the caller uses
constexpr int kDim = 128;    // k_dim == v_dim for this model

// ---------------------------------------------------------------------------
// Shared-memory scratch for one chunk of one head.
//
// Only operands that one thread reads at a column other than its own have to
// live here. Buffer lifetimes over one chunk iteration (phases as labelled in
// the body below):
//
//   phase                       q    k    pw      T      M    v/nv/kcd chain
//   A load                      W    W    -       -      -    W (private)
//   B l2norm                    RW   RW   -       -      -    -
//   C cum scan                  -    -    -       -      -    -
//   D pairwise decay            -    -    W(dec)  -      -    -
//   E ut_system + intra_attn    R    R    R(dec)  W(at)  W    -
//   F forward substitution      -    -    W(inv)  -      R    -       <- M dies
//   G w = beta*(v - e^cum*kS)   -    R    -       -      -    RW
//   H v_new = T_inv @ w         -    -    R(inv)  -      -    RW      <- pw dies
//   I out = q@S + intra@v_new   R    -    -       R(at)  -    R       <- q,T die
//   J state fold                R    R    -       -      -    R       <- k dies
//
// The chain that was `v` -> `nv`/`kcd` -> `v_new` (96 KiB of the old 209 KiB)
// is only ever touched at the owning thread's v-dim column, so it becomes a
// per-thread array. What makes that work is re-associating the v_new formula:
//
//   v_new = T @ (beta*v) - (T @ (beta*e^cum*k)) @ S      (needs kcd across k)
//         = T @ ( beta * (v - e^cum * (k @ S)) )         (all at column d)
//
// which is the same operation count, just contracted over k before the
// triangular solve instead of after it, and costs nothing in precision.
// The remaining five buffers overlap almost everywhere, so aliasing them buys
// little: only `M` dies early and nothing later needs 16 KiB. Getting below
// the 5-buffer floor therefore needs either a narrower dtype or a shorter
// chunk, which is what the template parameters below select.
//
//   CHUNK=64 float/float  112.75 KiB    CHUNK=32 float/float   44.375 KiB
//   CHUNK=64 bf16 /float   80.75 KiB    CHUNK=32 bf16 /float   28.375 KiB
//   CHUNK=64 bf16 /bf16    56.75 KiB    CHUNK=32 bf16 /bf16    22.375 KiB
//
// against 228 KiB per SM. Blocks per SM is min(smem, register) limited; the
// register side is what MINBLK (a __launch_bounds__ minimum) pins down.
// ---------------------------------------------------------------------------

__device__ __forceinline__ float ldv(float x) { return x; }
__device__ __forceinline__ float ldv(Storage x) {
  return Precision::load(x);
}
__device__ __forceinline__ void stv(float& d, float v) { d = v; }
__device__ __forceinline__ void stv(Storage& d, float v) {
  d = Precision::round(v);
}

// QKT is the dtype of the q/k operand planes, MT of the three CHUNK x CHUNK
// matrices (pairwise decay / UT inverse, intra-chunk attention, ut_system).
template <int CHUNK, typename QKT, typename MT>
struct ChunkSharedT {
  QKT q[CHUNK][kDim];    // l2-normed q, scaled by k_dim**-0.5
  QKT k[CHUNK][kDim];    // l2-normed k
  MT pw[CHUNK][CHUNK];   // pairwise_decay, then the UT-transform inverse
  MT at[CHUNK][CHUNK];   // intra_chunk_attn
  MT ut[CHUNK][CHUNK];   // ut_system
  float cum[CHUNK];      // cumulative decay within the chunk
  float g[CHUNK];        // per-token log decay for this head
  float beta[CHUNK];     // per-token beta for this head
};

// gdn chunked scan. Grid = v_heads blocks, block = kDim (128) threads.
//
//   q_in, k_in : [seq_padded, k_heads, kDim]  bf16   (post-conv, pre-l2norm)
//   v_in       : [seq_padded, v_heads, kDim]  bf16
//   g_in, b_in : [seq_padded, v_heads]        f32    (log decay, beta)
//   out        : [seq_padded, v_heads, kDim]  bf16   (core_attn_out)
//   state      : [v_heads, kDim(v_dim), kDim(k_dim)] f32  port layout, in/out
//
// The block loads a whole chunk, builds the UT transform by forward
// substitution, then folds the chunk into the recurrent state. State rows are
// held in global memory (port layout state[v][k]) and read/written per chunk.
template <int CHUNK, typename QKT, typename MT, int MINBLK>
__global__ __launch_bounds__(kDim, MINBLK) void chunk_scan_kernel_t(
    const Storage* __restrict__ q_in,
    const Storage* __restrict__ k_in,
    const Storage* __restrict__ v_in, const float* __restrict__ g_in,
    const float* __restrict__ b_in, Storage* __restrict__ out,
    int q_row_stride, int k_row_stride, int v_row_stride,
    float* __restrict__ state, int seq_padded, int v_heads, int k_heads,
    int num_chunks) {
  extern __shared__ char smem_raw[];
  auto& s = *reinterpret_cast<ChunkSharedT<CHUNK, QKT, MT>*>(smem_raw);

  const int head = blockIdx.x;
  if (head >= v_heads) return;
  const int tid = threadIdx.x;
  const int k_head = head / (v_heads / k_heads);

  float* head_state = state + (long long)head * kDim * kDim;

  // Thread `tid` owns v-dim column d == tid throughout.
  const int d = tid;
  float vcol[CHUNK];     // v, then the delta w, then v_new -- all at column d
  float sref_col[kDim];  // sref_col[k] = S_ref[k][d] = state_port[d][k]

  for (int c = 0; c < num_chunks; ++c) {
    const int base = c * CHUNK;  // first token of this chunk

    // --- A: load q, k, v for the chunk --------------------------------------
    // Each thread owns column `tid` (a dimension index) across all rows.
    for (int t = 0; t < CHUNK; ++t) {
      const int tok = base + t;
      const Storage* qp =
          q_in + (long long)tok * q_row_stride + (long long)k_head * kDim;
      const Storage* kp =
          k_in + (long long)tok * k_row_stride + (long long)k_head * kDim;
      const Storage* vp =
          v_in + (long long)tok * v_row_stride + (long long)head * kDim;
      stv(s.q[t][tid], Precision::load(qp[tid]));
      stv(s.k[t][tid], Precision::load(kp[tid]));
      vcol[t] = Precision::load(vp[tid]);
    }
    // g and beta for this head over the chunk (CHUNK <= kDim so tid covers it).
    if (tid < CHUNK) {
      s.g[tid] = g_in[(long long)(base + tid) * v_heads + head];
      s.beta[tid] = b_in[(long long)(base + tid) * v_heads + head];
    }
    __syncthreads();

    // --- B: L2-normalize q and k over the dimension, scale q by kDim**-0.5 --
    // Thread `tid` normalizes row `tid` (CHUNK <= blockDim.x).
    const float q_scaling = rsqrtf((float)kDim);
    if (tid < CHUNK) {
      float qn = 0.0f, kn = 0.0f;
      for (int dd = 0; dd < kDim; ++dd) {
        const float qv = ldv(s.q[tid][dd]);
        const float kv = ldv(s.k[tid][dd]);
        qn += qv * qv;
        kn += kv * kv;
      }
      const float qinv = rsqrtf(qn + 1e-6f);
      const float kinv = rsqrtf(kn + 1e-6f);
      for (int dd = 0; dd < kDim; ++dd) {
        stv(s.q[tid][dd], ldv(s.q[tid][dd]) * qinv * q_scaling);
        stv(s.k[tid][dd], ldv(s.k[tid][dd]) * kinv);
      }
    }
    __syncthreads();

    // --- C: cumulative decay ------------------------------------------------
    // cum[t] = sum_{j<=t} g[j] (inclusive). Single thread does the scan.
    if (tid == 0) {
      float acc = 0.0f;
      for (int t = 0; t < CHUNK; ++t) {
        acc += s.g[t];
        s.cum[t] = acc;
      }
    }
    __syncthreads();

    // --- D: pairwise decay --------------------------------------------------
    // pairwise_decay[i][j] = exp(cum[i] - cum[j]) for i >= j, else 0.
    // Thread `tid` (a column j) fills column j for all rows i, when tid<CHUNK.
    if (tid < CHUNK) {
      const int j = tid;
      for (int i = 0; i < CHUNK; ++i) {
        stv(s.pw[i][j], i >= j ? __expf(s.cum[i] - s.cum[j]) : 0.0f);
      }
    }
    __syncthreads();

    // --- E: ut_system and intra_chunk_attn ----------------------------------
    // v_beta and k_beta are applied on the fly. k_beta[t] = beta[t]*k[t].
    // ut_system[i][j] = (k_beta[i] . k[j]) * pw[i][j]
    // intra[i][j]     = (q[i]     . k[j]) * pw[i][j]
    // This is the heaviest block in the scan. Mapping one thread per column
    // would leave kDim - CHUNK threads idle, so the row range is split too:
    // thread t takes column t % CHUNK and the row slice selected by t / CHUNK.
    // Row slices are disjoint, so no reduction is needed.
    {
      constexpr int kRowGroups = kDim / CHUNK;
      constexpr int kRowsPer = CHUNK / kRowGroups;
      const int j = tid % CHUNK;
      const int i_begin = (tid / CHUNK) * kRowsPer;
      const int i_end = i_begin + kRowsPer;
      for (int i = i_begin; i < i_end; ++i) {
        float utv = 0.0f, atv = 0.0f;
        const float bi = s.beta[i];
        for (int dd = 0; dd < kDim; ++dd) {
          const float kjd = ldv(s.k[j][dd]);
          utv += (bi * ldv(s.k[i][dd])) * kjd;
          atv += ldv(s.q[i][dd]) * kjd;
        }
        const float pwij = ldv(s.pw[i][j]);
        stv(s.ut[i][j], utv * pwij);  // ut_system
        stv(s.at[i][j], atv * pwij);  // intra_chunk_attn, live until phase I
      }
    }
    __syncthreads();

    // --- F: forward substitution, parallel over columns ---------------------
    // This inverts the unit lower triangular (I - L) where
    // L = -tril(ut_system, -1). Done by one thread it is a triple loop --
    // CHUNK^3/6 serial iterations while the other threads wait on the barrier,
    // which measured as the dominant cost of the whole scan.
    //
    // Column j of the inverse depends only on column j, so the columns are
    // independent and one thread can own each. The row loop stays sequential
    // because row i needs rows below it. The key to avoiding the read/write
    // race that forces the serial version is not to materialize L at all:
    // L[i][p] is just -ut[i][p], so the recurrence reads ut (untouched) and
    // writes s.pw (the result), and no thread reads what another is writing.
    const int col = tid;
    if (col < CHUNK) {
      for (int i = 0; i < CHUNK; ++i) stv(s.pw[i][col], 0.0f);
    }
    __syncthreads();

    for (int i = 1; i < CHUNK; ++i) {
      if (col < i) {
        // T[i][col] = L[i][col] + sum_{p in (col, i)} L[i][p] * T[p][col]
        float acc = -ldv(s.ut[i][col]);
        for (int p = col + 1; p < i; ++p) {
          acc += (-ldv(s.ut[i][p])) * ldv(s.pw[p][col]);
        }
        stv(s.pw[i][col], acc);
      }
      __syncthreads();
    }

    if (col < CHUNK) stv(s.pw[col][col], ldv(s.pw[col][col]) + 1.0f);
    __syncthreads();
    // s.pw now holds T (the inverse). s.at holds intra_chunk_attn. s.ut free.

    // --- Scan fold into the recurrent state ---------------------------------
    // Reference (per chunk i):
    //   q_scaled = q * exp(cum)                        [applied per token]
    //   k_scaled = k * exp(cum[-1] - cum)
    //   chunk_decay = exp(cum[-1])
    //   v_new  = new_values - k_cumdecay @ S_ref       (S_ref[k][v])
    //   inter  = q_scaled @ S_ref
    //   out    = inter + intra_chunk_attn @ v_new
    //   S_ref  = S_ref * chunk_decay + k_scaled^T @ v_new
    //
    // We hold S in the PORT layout state[v][k] = S_ref[k][v]. Thread `tid` owns
    // v-column d = tid of the state (so it holds S_ref[*][d], i.e. state[d][*]).
    // Every thread reads the full k-vector of q / k from shared.
    const float cum_last = s.cum[CHUNK - 1];
    const float chunk_decay = __expf(cum_last);

    // Load this thread's column of S_ref: sref_col[k] = S_ref[k][d]
    //   = state_port[d][k] = head_state[d*kDim + k]
    for (int kk = 0; kk < kDim; ++kk) {
      sref_col[kk] = head_state[(long long)d * kDim + kk];
    }

    // --- G: w[p] = beta[p] * (v[p][d] - exp(cum[p]) * (k[p] . S_ref[*][d])) -
    // This is the contraction that used to be deferred to `k_cumdecay @ S_ref`
    // after the triangular solve; pulling it in front of the solve keeps it at
    // column d and removes the CHUNK x kDim k_cumdecay and new_values buffers.
    for (int p = 0; p < CHUNK; ++p) {
      float ks = 0.0f;
      for (int kk = 0; kk < kDim; ++kk) {
        ks += ldv(s.k[p][kk]) * sref_col[kk];
      }
      vcol[p] = s.beta[p] * (vcol[p] - __expf(s.cum[p]) * ks);
    }

    // --- H: v_new = T_inv @ w, in place -------------------------------------
    // T_inv is lower-triangular, so row i reads rows 0..i only. Walking i
    // downwards means every row it reads is still the pre-multiply value, so
    // the product needs no second buffer.
    for (int i = CHUNK - 1; i >= 0; --i) {
      float acc = 0.0f;
      for (int p = 0; p <= i; ++p) {
        acc += ldv(s.pw[i][p]) * vcol[p];
      }
      vcol[i] = acc;
    }
    // vcol now holds v_new[*][d].

    // --- I: out[i][d] = inter[i][d] + sum_{j<=i} intra[i][j] * v_new[j][d] --
    //   inter[i][d] = sum_k (q[i][k] * exp(cum[i])) * S_ref[k][d]
    for (int i = 0; i < CHUNK; ++i) {
      const float ecum_i = __expf(s.cum[i]);
      float inter = 0.0f;
      for (int kk = 0; kk < kDim; ++kk) {
        inter += (ldv(s.q[i][kk]) * ecum_i) * sref_col[kk];
      }
      float intra = 0.0f;
      for (int j = 0; j <= i; ++j) {  // intra is lower-triangular (masked)
        intra += ldv(s.at[i][j]) * vcol[j];
      }
      const int tok = base + i;
      Storage* op = out + ((long long)tok * v_heads + head) * kDim;
      op[d] = Precision::round(inter + intra);
    }

    // --- J: S_ref[k][d] = S_ref[k][d]*chunk_decay + sum_i k_scaled[i][k]*v_new
    //   k_scaled[i][k] = k[i][k] * exp(cum_last - cum[i])
    for (int kk = 0; kk < kDim; ++kk) {
      float upd = 0.0f;
      for (int i = 0; i < CHUNK; ++i) {
        const float kscaled = ldv(s.k[i][kk]) * __expf(cum_last - s.cum[i]);
        upd += kscaled * vcol[i];
      }
      // store back in port layout state[d][k]
      head_state[(long long)d * kDim + kk] = sref_col[kk] * chunk_decay + upd;
    }
    // Phases G..J only touch this thread's own column, but the next iteration
    // overwrites s.q / s.k, so the block still has to meet here.
    __syncthreads();
  }
}

template <int CHUNK, typename QKT, typename MT, int MINBLK>
int launch_chunk_scan(const Storage* q, const Storage* k,
                      const Storage* v, const float* g, const float* b,
                      Storage* out, float* state, int seq_padded,
                      int v_heads, int k_heads, int q_row_stride,
                      int k_row_stride, int v_row_stride, cudaStream_t stream) {
  if (seq_padded % CHUNK != 0) return -3;
  const int num_chunks = seq_padded / CHUNK;
  const size_t shared = sizeof(ChunkSharedT<CHUNK, QKT, MT>);
  auto kernel = chunk_scan_kernel_t<CHUNK, QKT, MT, MINBLK>;
  kernel<<<v_heads, kDim, shared, stream>>>(q, k, v, g, b, out, q_row_stride,
                                            k_row_stride, v_row_stride, state,
                                            seq_padded, v_heads, k_heads,
                                            num_chunks);
  return cudaGetLastError() == cudaSuccess ? 0 : -4;
}

// --- Reference shape, kept so the 209 KiB original can be timed against the
// --- new shapes inside one binary instead of across two builds. -----------
struct ChunkShared {
  float q[kChunk][kDim];    // l2-normed q, scaled by k_dim**-0.5
  float k[kChunk][kDim];    // l2-normed k
  float v[kChunk][kDim];    // raw v (value)
  float nv[kChunk][kDim];   // new_values / v_new
  float kcd[kChunk][kDim];  // k_cumdecay
  float pw[kChunk][kChunk]; // pairwise_decay (lower-tri incl diag), else 0
  float T[kChunk][kChunk];  // forward-substitution inverse (unit lower-tri)
  float M[kChunk][kChunk];  // ut_system, then intra_chunk_attn
  float cum[kChunk];        // cumulative decay within the chunk
  float g[kChunk];          // per-token log decay for this head
  float beta[kChunk];       // per-token beta for this head
};

// gdn chunked scan. Grid = v_heads blocks, block = kDim (128) threads.
//
//   q_in, k_in : [seq_padded, k_heads, kDim]  bf16   (post-conv, pre-l2norm)
//   v_in       : [seq_padded, v_heads, kDim]  bf16
//   g_in, b_in : [seq_padded, v_heads]        f32    (log decay, beta)
//   out        : [seq_padded, v_heads, kDim]  bf16   (core_attn_out)
//   state      : [v_heads, kDim(v_dim), kDim(k_dim)] f32  port layout, in/out
//
// The block loads a whole chunk, builds the UT transform by forward
// substitution, then folds the chunk into the recurrent state. State rows are
// held in global memory (port layout state[v][k]) and read/written per chunk.
__global__ void chunk_scan_kernel_v0(
    const Storage* __restrict__ q_in,
    const Storage* __restrict__ k_in,
    const Storage* __restrict__ v_in, const float* __restrict__ g_in,
    const float* __restrict__ b_in, Storage* __restrict__ out,
    int q_row_stride, int k_row_stride, int v_row_stride,
    float* __restrict__ state, int seq_padded, int v_heads, int k_heads,
    int num_chunks) {
  extern __shared__ char smem_raw[];
  ChunkShared& s = *reinterpret_cast<ChunkShared*>(smem_raw);

  const int head = blockIdx.x;
  if (head >= v_heads) return;
  const int k_head = head / (v_heads / k_heads);
  const int tid = threadIdx.x;  // 0..kDim-1

  // Recurrent state for this head, port layout state[v][k] laid out as
  // state[head * v_dim * k_dim + v * k_dim + k]. Reference state is S_ref[k][v]
  // = state_port[v][k]; we compute against S_ref and store back transposed.
  float* head_state = state + (long long)head * kDim * kDim;

  for (int c = 0; c < num_chunks; ++c) {
    const int base = c * kChunk;  // first token of this chunk

    // --- Load q, k, v for the chunk; L2-normalize q,k in fp32; scale q. ------
    // Each thread owns column `tid` (a dimension index) across all 64 rows.
    // L2 norm is over the dimension, so it needs a per-row reduction; do it the
    // straightforward way with a per-row loop and a warp/block reduction using
    // shared partials. To keep it simple and correct, every thread loads its
    // column, then rows are normalized cooperatively.
    for (int t = 0; t < kChunk; ++t) {
      const int tok = base + t;
      const Storage* qp =
          q_in + (long long)tok * q_row_stride + (long long)k_head * kDim;
      const Storage* kp =
          k_in + (long long)tok * k_row_stride + (long long)k_head * kDim;
      const Storage* vp =
          v_in + (long long)tok * v_row_stride + (long long)head * kDim;
      s.q[t][tid] = Precision::load(qp[tid]);
      s.k[t][tid] = Precision::load(kp[tid]);
      s.v[t][tid] = Precision::load(vp[tid]);
    }
    // g and beta for this head over the chunk (kChunk == kDim so tid covers it).
    if (tid < kChunk) {
      s.g[tid] = g_in[(long long)(base + tid) * v_heads + head];
      s.beta[tid] = b_in[(long long)(base + tid) * v_heads + head];
    }
    __syncthreads();

    // L2-normalize q and k over the dimension (in fp32), scale q by kDim**-0.5.
    // Thread `tid` normalizes row `tid` (kChunk <= blockDim.x).
    const float q_scaling = rsqrtf((float)kDim);
    if (tid < kChunk) {
      float qn = 0.0f, kn = 0.0f;
      for (int d = 0; d < kDim; ++d) {
        qn += s.q[tid][d] * s.q[tid][d];
        kn += s.k[tid][d] * s.k[tid][d];
      }
      const float qinv = rsqrtf(qn + 1e-6f);
      const float kinv = rsqrtf(kn + 1e-6f);
      for (int d = 0; d < kDim; ++d) {
        s.q[tid][d] = s.q[tid][d] * qinv * q_scaling;
        s.k[tid][d] = s.k[tid][d] * kinv;
      }
    }
    __syncthreads();

    // --- Cumulative decay and pairwise decay --------------------------------
    // cum[t] = sum_{j<=t} g[j] (inclusive). Single thread does the scan (64).
    if (tid == 0) {
      float acc = 0.0f;
      for (int t = 0; t < kChunk; ++t) {
        acc += s.g[t];
        s.cum[t] = acc;
      }
    }
    __syncthreads();

    // pairwise_decay[i][j] = exp(cum[i] - cum[j]) for i >= j, else 0.
    // Thread `tid` (a column j) fills column j for all rows i, when tid<kChunk.
    if (tid < kChunk) {
      const int j = tid;
      for (int i = 0; i < kChunk; ++i) {
        s.pw[i][j] = (i >= j) ? __expf(s.cum[i] - s.cum[j]) : 0.0f;
      }
    }
    __syncthreads();

    // --- ut_system and intra_chunk_attn -------------------------------------
    // v_beta and k_beta are applied on the fly. k_beta[t] = beta[t]*k[t].
    // ut_system[i][j] = (k_beta[i] . k[j]) * pw[i][j]
    // intra[i][j]     = (q[i]     . k[j]) * pw[i][j]
    // Both are 64x64, and this is the heaviest block in the scan: 64 rows x
    // 128 depth per column. Mapping one thread per column would leave half the
    // block idle, since there are 64 columns and kDim = 128 threads. Splitting
    // the row range as well keeps every thread busy -- thread t takes column
    // t % 64 and the half of the rows selected by t / 64. Rows are disjoint
    // between the two halves, so no reduction is needed.
    {
      const int j = tid % kChunk;
      const int row_half = tid / kChunk;          // 0 or 1
      const int i_begin = row_half * (kChunk / 2);
      const int i_end = i_begin + (kChunk / 2);
      for (int i = i_begin; i < i_end; ++i) {
        float ut = 0.0f, at = 0.0f;
        const float bi = s.beta[i];
        for (int d = 0; d < kDim; ++d) {
          const float kjd = s.k[j][d];
          ut += (bi * s.k[i][d]) * kjd;
          at += s.q[i][d] * kjd;
        }
        s.M[i][j] = ut * s.pw[i][j];  // ut_system
        // stash intra_chunk_attn in T temporarily (reused before T is needed)
        s.T[i][j] = at * s.pw[i][j];  // intra_chunk_attn
      }
    }
    __syncthreads();

    // Forward substitution to build the unit-lower-triangular inverse.
    //   ut = -ut_system.tril(-1)                (strictly lower)
    //   for i in 1..n: row_i[:i] += sum_p row_i[p]*sub[p][:i]
    //   ut += I
    // This is inherently sequential over rows i, and each row's update reads the
    // already-updated rows above it, so a single thread walks it (64x64x64,
    // small). Then copy into s.T's own storage? s.T currently holds intra_attn,
    // which we still need. Put the inverse in a fresh region: reuse s.pw (no
    // longer needed after ut/intra) as the inverse buffer.
    // Forward substitution, parallel over columns.
    //
    // This inverts the unit lower triangular (I - L) where
    // L = -tril(ut_system, -1). Done by one thread it is a triple loop --
    // about 64^3/6 = 44k serial iterations while the other 127 threads wait on
    // the barrier, which measured as the dominant cost of the whole scan.
    //
    // Column j of the inverse depends only on column j, so the columns are
    // independent and one thread can own each. The row loop stays sequential
    // because row i needs rows below it. The key to avoiding the read/write
    // race that forces the serial version is not to materialize L at all:
    // L[i][p] is just -M[i][p], so the recurrence reads M (untouched) and
    // writes s.pw (the result), and no thread reads what another is writing.
    const int col = tid;
    if (col < kChunk) {
      for (int i = 0; i < kChunk; ++i) s.pw[i][col] = 0.0f;
    }
    __syncthreads();

    for (int i = 1; i < kChunk; ++i) {
      if (col < i) {
        // T[i][col] = L[i][col] + sum_{p in (col, i)} L[i][p] * T[p][col]
        float acc = -s.M[i][col];
        for (int p = col + 1; p < i; ++p) {
          acc += (-s.M[i][p]) * s.pw[p][col];
        }
        s.pw[i][col] = acc;
      }
      __syncthreads();
    }

    if (col < kChunk) s.pw[col][col] += 1.0f;
    __syncthreads();
    // s.pw now holds T (the inverse). s.T holds intra_chunk_attn. s.M free.

    // new_values = T @ v_beta ;  k_cumdecay = T @ decayed_k_beta
    //   v_beta[t]        = beta[t] * v[t]
    //   decayed_k_beta[t]= beta[t] * k[t] * exp(cum[t])
    // Thread `tid` owns dimension column d = tid; compute all 64 rows i.
    {
      const int d = tid;  // 0..kDim-1
      for (int i = 0; i < kChunk; ++i) {
        float nvv = 0.0f, kc = 0.0f;
        for (int p = 0; p <= i; ++p) {  // T is lower-triangular
          const float t = s.pw[i][p];
          const float vbeta = s.beta[p] * s.v[p][d];
          const float dkb = s.beta[p] * s.k[p][d] * __expf(s.cum[p]);
          nvv += t * vbeta;
          kc += t * dkb;
        }
        s.nv[i][d] = nvv;
        s.kcd[i][d] = kc;
      }
    }
    __syncthreads();

    // --- Scan fold into the recurrent state ---------------------------------
    // Reference (per chunk i):
    //   q_scaled = q * exp(cum)                        [applied per token]
    //   k_scaled = k * exp(cum[-1] - cum)
    //   chunk_decay = exp(cum[-1])
    //   v_new  = new_values - k_cumdecay @ S_ref       (S_ref[k][v])
    //   inter  = q_scaled @ S_ref
    //   out    = inter + intra_chunk_attn @ v_new
    //   S_ref  = S_ref * chunk_decay + k_scaled^T @ v_new
    //
    // We hold S in the PORT layout state[v][k] = S_ref[k][v]. Thread `tid` owns
    // v-column d = tid of the state (so it holds S_ref[*][d], i.e. state[d][*]).
    // Every thread reads the full k-vector of q_scaled / k_cumdecay from shared.
    const float cum_last = s.cum[kChunk - 1];
    const float chunk_decay = __expf(cum_last);
    const int d = tid;  // this thread owns v-dim index d

    // Load this thread's column of S_ref: sref_col[k] = S_ref[k][d]
    //   = state_port[d][k] = head_state[d*kDim + k]
    float sref_col[kDim];
    for (int kk = 0; kk < kDim; ++kk) {
      sref_col[kk] = head_state[(long long)d * kDim + kk];
    }

    // v_new[i][d] = new_values[i][d] - sum_k k_cumdecay[i][k] * S_ref[k][d]
    for (int i = 0; i < kChunk; ++i) {
      float acc = 0.0f;
      for (int kk = 0; kk < kDim; ++kk) {
        acc += s.kcd[i][kk] * sref_col[kk];
      }
      s.nv[i][d] = s.nv[i][d] - acc;  // s.nv now holds v_new
    }
    __syncthreads();

    // inter[i][d] = sum_k q_scaled[i][k] * S_ref[k][d]
    //   q_scaled[i][k] = q[i][k] * exp(cum[i])
    // out[i][d] = inter[i][d] + sum_j intra[i][j] * v_new[j][d]
    for (int i = 0; i < kChunk; ++i) {
      const float ecum_i = __expf(s.cum[i]);
      float inter = 0.0f;
      for (int kk = 0; kk < kDim; ++kk) {
        inter += (s.q[i][kk] * ecum_i) * sref_col[kk];
      }
      float intra = 0.0f;
      for (int j = 0; j <= i; ++j) {  // intra is lower-triangular (masked)
        intra += s.T[i][j] * s.nv[j][d];
      }
      const int tok = base + i;
      Storage* op = out + ((long long)tok * v_heads + head) * kDim;
      op[d] = Precision::round(inter + intra);
    }
    __syncthreads();

    // S_ref[k][d] = S_ref[k][d] * chunk_decay + sum_i k_scaled[i][k]*v_new[i][d]
    //   k_scaled[i][k] = k[i][k] * exp(cum_last - cum[i])
    for (int kk = 0; kk < kDim; ++kk) {
      float upd = 0.0f;
      for (int i = 0; i < kChunk; ++i) {
        const float kscaled = s.k[i][kk] * __expf(cum_last - s.cum[i]);
        upd += kscaled * s.nv[i][d];
      }
      const float newval = sref_col[kk] * chunk_decay + upd;
      // store back in port layout state[d][k]
      head_state[(long long)d * kDim + kk] = newval;
    }
    __syncthreads();
  }
}


int launch_chunk_scan_v0(const Storage* q, const Storage* k,
                         const Storage* v, const float* g, const float* b,
                         Storage* out, float* state, int seq_padded,
                         int v_heads, int k_heads, int q_row_stride,
                         int k_row_stride, int v_row_stride,
                         cudaStream_t stream) {
  const int num_chunks = seq_padded / kChunk;
  const size_t shared = sizeof(ChunkShared);
  chunk_scan_kernel_v0<<<v_heads, kDim, shared, stream>>>(
      q, k, v, g, b, out, q_row_stride, k_row_stride, v_row_stride, state,
      seq_padded, v_heads, k_heads, num_chunks);
  return cudaGetLastError() == cudaSuccess ? 0 : -4;
}

using bf16 = Storage;

// Which shared-memory shape to run. Kept switchable while the trade between
// occupancy and the precision of the demoted planes is being measured.
int smem_variant() {
  const char* e = getenv("APXINF_GDN_SMEM_VARIANT");
  return e ? atoi(e) : 8;
}

template <int CHUNK, typename QKT, typename MT, int MINBLK>
int prepare_chunk_scan_variant() {
  const size_t shared = sizeof(ChunkSharedT<CHUNK, QKT, MT>);
  if (shared <= 48u * 1024u) return 0;
  return static_cast<int>(cudaFuncSetAttribute(
      chunk_scan_kernel_t<CHUNK, QKT, MT, MINBLK>,
      cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(shared)));
}

}  // namespace

int gdn_chunk_scan_prepare(int device) {
  const cudaError_t selected = cudaSetDevice(device);
  if (selected != cudaSuccess) return static_cast<int>(selected);
#define APXINF_GDN_PREPARE(CHUNK_, QKT_, MT_, MINBLK_) \
  prepare_chunk_scan_variant<CHUNK_, QKT_, MT_, MINBLK_>()
  switch (smem_variant()) {
    case 0:
      return static_cast<int>(cudaFuncSetAttribute(
          chunk_scan_kernel_v0, cudaFuncAttributeMaxDynamicSharedMemorySize,
          static_cast<int>(sizeof(ChunkShared))));
    case 1: return APXINF_GDN_PREPARE(64, float, float, 2);
    case 2: return APXINF_GDN_PREPARE(32, float, float, 4);
    case 3: return APXINF_GDN_PREPARE(64, bf16, float, 2);
    case 4: return APXINF_GDN_PREPARE(64, bf16, bf16, 3);
    case 5: return APXINF_GDN_PREPARE(32, bf16, float, 6);
    case 6: return APXINF_GDN_PREPARE(32, float, float, 2);
    case 7: return APXINF_GDN_PREPARE(16, float, float, 6);
    case 8: return APXINF_GDN_PREPARE(32, float, float, 3);
    case 9: return APXINF_GDN_PREPARE(32, float, bf16, 3);
    case 10: return APXINF_GDN_PREPARE(16, float, float, 2);
    case 11: return APXINF_GDN_PREPARE(16, float, float, 3);
    case 12: return APXINF_GDN_PREPARE(16, float, float, 4);
    case 13: return APXINF_GDN_PREPARE(32, float, float, 5);
    default: return APXINF_GDN_PREPARE(32, float, float, 3);
  }
#undef APXINF_GDN_PREPARE
}

// Test oracle only -- do not call from production.
//
// This is the correctness reference the FlashInfer Cake prefill is checked
// against, not a shippable kernel. It is one monolithic, largely serial launch
// whose duration grows with the sequence (48 ms for a single layer at 2,048
// tokens, against 0.427 ms for the Cake path), and the model runs 30 GDN
// layers. Production prefill goes through apxinf_gdn_prefill.
//
// Note also that `chunk_size` and `num_chunks` are validated but do not steer
// the kernel: smem_variant() (default 8, CHUNK=32) picks the templated
// launcher, which recomputes the chunk count from seq_padded itself.
int gdn_chunk_scan(const void* q, const void* k, const void* v, const void* g,
                   const void* beta, void* out, void* state, int seq_padded,
                   int v_heads, int k_heads, int chunk_size, int k_dim,
                   int num_chunks, int q_row_stride, int k_row_stride,
                   int v_row_stride, cudaStream_t stream) {
  if (v_heads <= 0 || k_heads <= 0 || v_heads % k_heads != 0) return -1;
  if (chunk_size != kChunk || k_dim != kDim) return -2;
  if (num_chunks <= 0 || seq_padded != num_chunks * chunk_size) return -3;

  const auto* qp = static_cast<const Storage*>(q);
  const auto* kp = static_cast<const Storage*>(k);
  const auto* vp = static_cast<const Storage*>(v);
  const auto* gp = static_cast<const float*>(g);
  const auto* bp = static_cast<const float*>(beta);
  auto* op = static_cast<Storage*>(out);
  auto* sp = static_cast<float*>(state);

#define APXINF_GDN_LAUNCH(CHUNK_, QKT_, MT_, MINBLK_)                        \
  launch_chunk_scan<CHUNK_, QKT_, MT_, MINBLK_>(                             \
      qp, kp, vp, gp, bp, op, sp, seq_padded, v_heads, k_heads, q_row_stride, \
      k_row_stride, v_row_stride, stream)

  static const int variant = smem_variant();
  switch (variant) {
    case 0:
      return launch_chunk_scan_v0(qp, kp, vp, gp, bp, op, sp, seq_padded,
                                  v_heads, k_heads, q_row_stride, k_row_stride,
                                  v_row_stride, stream);             // 208.75 KiB
    case 1:  return APXINF_GDN_LAUNCH(64, float, float, 2);  // 112.75 KiB
    case 2:  return APXINF_GDN_LAUNCH(32, float, float, 4);  //  44.38 KiB
    case 3:  return APXINF_GDN_LAUNCH(64, bf16,  float, 2);  //  80.75 KiB
    case 4:  return APXINF_GDN_LAUNCH(64, bf16,  bf16,  3);  //  56.75 KiB
    case 5:  return APXINF_GDN_LAUNCH(32, bf16,  float, 6);  //  28.38 KiB
    case 6:  return APXINF_GDN_LAUNCH(32, float, float, 2);  //  44.38 KiB
    case 7:  return APXINF_GDN_LAUNCH(16, float, float, 6);  //  19.19 KiB
    case 8:  return APXINF_GDN_LAUNCH(32, float, float, 3);  //  44.38 KiB
    case 9:  return APXINF_GDN_LAUNCH(32, float, bf16,  3);  //  38.38 KiB
    case 10: return APXINF_GDN_LAUNCH(16, float, float, 2);  //  19.19 KiB
    case 11: return APXINF_GDN_LAUNCH(16, float, float, 3);  //  19.19 KiB
    case 12: return APXINF_GDN_LAUNCH(16, float, float, 4);  //  19.19 KiB
    case 13: return APXINF_GDN_LAUNCH(32, float, float, 5);  //  44.38 KiB
    default: return APXINF_GDN_LAUNCH(32, float, float, 3);
  }
#undef APXINF_GDN_LAUNCH
}

}  // namespace apxinf::cuda_new::gdn_ops
