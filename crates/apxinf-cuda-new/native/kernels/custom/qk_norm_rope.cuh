#pragma once

#include <cuda_bf16.h>

#include <cstdint>

namespace apxinf::qk_norm_rope::kernels {

/* Local copies of the three norm-kernel helpers this file needs. norm.cuh
 * defines whole __global__ kernels and must stay single-TU, so it cannot be
 * included from a second adapter. */
__device__ __forceinline__ float to_float(__nv_bfloat16 value) {
  return __bfloat162float(value);
}

__device__ __forceinline__ __nv_bfloat16 from_float(float value) {
  return __float2bfloat16(value);
}

__device__ __forceinline__ float warp_sum(float value) {
  for (int offset = 16; offset > 0; offset >>= 1)
    value += __shfl_down_sync(0xffffffff, value, offset);
  return value;
}

// One block per row; `scratch` must hold blockDim.x / 32 floats. The final
// barrier publishes scratch[0], but does not protect the reads that follow it.
// Callers must consume the result and synchronize all block threads before
// reading scratch[0].
__device__ __forceinline__ float block_sum_parallel_unsafe(float value,
                                                           float* scratch) {
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int warps = blockDim.x >> 5;
  value = warp_sum(value);
  if (lane == 0) scratch[warp] = value;
  __syncthreads();
  if (warp == 0) {
    value = lane < warps ? scratch[lane] : 0.0f;
    value = warp_sum(value);
    if (lane == 0) scratch[0] = value;
  }
  __syncthreads();
  return scratch[0];
}

/* Fused per-head RMSNorm + partial rope, one launch per side (q / k).
 *
 * Bit-identical to norm::kernels::rms_norm<bf16> (plain weight, 256-thread
 * block_sum_parallel_unsafe reduction) followed by partial rope on the norm
 * output: the same reduction tree, the same plain-weight multiplier, and the
 * rope stage re-reads the bf16-rounded norm result through memory after a
 * barrier (the volatile qualifier keeps the compiler from forwarding the
 * pre-barrier registers; the binding gate is the bitwise diff itself --
 * dropping the round-trip would be more accurate and would show as a non-zero
 * diff).
 *
 * Only the first `rotary_dim` elements rotate, in the rotate-half pairing
 * (x[i], x[i + rotary_dim / 2]). Grid is dim3(tokens, heads), so the decode
 * (tokens == 1) and prefill (tokens > 1) callers share one code path. */
__global__ void qk_norm_rope_kernel(
    const __nv_bfloat16* __restrict__ input,
    const __nv_bfloat16* __restrict__ weight,
    const int32_t* __restrict__ positions,
    /* No __restrict__ on output: the rope stage reads it again (round_trip)
     * after the norm stage writes it -- the same object through two paths. */
    __nv_bfloat16* output, int tokens, int heads, int head_dim, int rotary_dim,
    float theta, float eps) {
  __shared__ float scratch[32];
  const int token = blockIdx.x;
  const int head = blockIdx.y;
  if (token >= tokens || head >= heads) return;
  const int half = rotary_dim / 2;
  const long long base = ((long long)token * heads + head) * head_dim;
  const float position = static_cast<float>(positions[token]);

  float square_sum = 0.0f;
  for (int col = threadIdx.x; col < head_dim; col += blockDim.x) {
    const float value = to_float(input[base + col]);
    square_sum += value * value;
  }
  const float inverse_rms =
      rsqrtf(block_sum_parallel_unsafe(square_sum, scratch) / head_dim + eps);
  for (int col = threadIdx.x; col < head_dim; col += blockDim.x) {
    const int64_t index = base + col;
    output[index] = from_float(
        to_float(input[index]) * inverse_rms * to_float(weight[col]));
  }

  __syncthreads();
  __nv_bfloat16 volatile* round_trip = output;
  for (int index = threadIdx.x; index < half; index += blockDim.x) {
    const float inverse_frequency =
        __powf(theta, -2.0f * static_cast<float>(index) /
                          static_cast<float>(rotary_dim));
    const float angle = position * inverse_frequency;
    float sine;
    float cosine;
    __sincosf(angle, &sine, &cosine);

    const float low = __bfloat162float(round_trip[base + index]);
    const float high = __bfloat162float(round_trip[base + half + index]);
    output[base + index] = __float2bfloat16(low * cosine - high * sine);
    output[base + half + index] = __float2bfloat16(high * cosine + low * sine);
  }
}

/* Fused per-head RMSNorm + partial rope for q and k in one launch. Grid is
 * dim3(tokens, q_heads + k_heads): blockIdx.y below `q_heads` selects the q
 * side, the rest select k with `local_head = blockIdx.y - q_heads`. Each side
 * runs the per-side body above on its own input, weight and output, with
 * `base` computed from that side's own head count. The k output is exactly
 * the pointer the caller passed -- a pre-offset cache row slice, if any --
 * and the kernel adds no cache offset of its own. */
__global__ void qk_norm_rope_pair_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ q_weight,
    const __nv_bfloat16* __restrict__ k_weight,
    const int32_t* __restrict__ positions,
    /* No __restrict__ on either output: the rope stage reads it again
     * (round_trip) after the norm stage writes it. */
    __nv_bfloat16* q_output, __nv_bfloat16* k_output, int tokens, int q_heads,
    int k_heads, int head_dim, int rotary_dim, float theta, float eps) {
  __shared__ float scratch[32];
  const int token = blockIdx.x;
  const int head = blockIdx.y;
  const bool query = head < q_heads;
  const int local_head = query ? head : head - q_heads;
  const int heads = query ? q_heads : k_heads;
  if (token >= tokens || local_head >= heads) return;
  const __nv_bfloat16* input = query ? q : k;
  const __nv_bfloat16* weight = query ? q_weight : k_weight;
  __nv_bfloat16* output = query ? q_output : k_output;
  const int half = rotary_dim / 2;
  const long long base = ((long long)token * heads + local_head) * head_dim;
  const float position = static_cast<float>(positions[token]);

  float square_sum = 0.0f;
  for (int col = threadIdx.x; col < head_dim; col += blockDim.x) {
    const float value = to_float(input[base + col]);
    square_sum += value * value;
  }
  const float inverse_rms =
      rsqrtf(block_sum_parallel_unsafe(square_sum, scratch) / head_dim + eps);
  for (int col = threadIdx.x; col < head_dim; col += blockDim.x) {
    const int64_t index = base + col;
    output[index] = from_float(
        to_float(input[index]) * inverse_rms * to_float(weight[col]));
  }

  __syncthreads();
  __nv_bfloat16 volatile* round_trip = output;
  for (int index = threadIdx.x; index < half; index += blockDim.x) {
    const float inverse_frequency =
        __powf(theta, -2.0f * static_cast<float>(index) /
                          static_cast<float>(rotary_dim));
    const float angle = position * inverse_frequency;
    float sine;
    float cosine;
    __sincosf(angle, &sine, &cosine);

    const float low = __bfloat162float(round_trip[base + index]);
    const float high = __bfloat162float(round_trip[base + half + index]);
    output[base + index] = __float2bfloat16(low * cosine - high * sine);
    output[base + half + index] = __float2bfloat16(high * cosine + low * sine);
  }
}

/* Fused decode query stage for zero-centered (1 + weight) per-head RMSNorm:
 * split the fused [tokens, heads, 2 * head_dim] projection into query and
 * gate, normalize the query half with (1 + weight), then apply partial rope
 * in place on the query half. head_dim must be 256 (one thread per column).
 * Matches split_query_and_gate + weight-offset head norm + partial rope bit
 * for bit: 256-thread warp partials, thread-0 sequential total. */
__global__ void split_q_norm_rope_offset_kernel(
    const __nv_bfloat16* __restrict__ fused,
    const __nv_bfloat16* __restrict__ weight,
    const int32_t* __restrict__ positions, __nv_bfloat16* __restrict__ query,
    __nv_bfloat16* __restrict__ gate, int tokens, int heads, int head_dim,
    int rotary_dim, float theta, float epsilon) {
  const int head = blockIdx.x;
  const int token = blockIdx.y;
  if (token >= tokens || head >= heads) return;
  const long long fused_base =
      ((long long)token * heads + head) * 2 * head_dim;
  const long long out_base = ((long long)token * heads + head) * head_dim;
  __shared__ float partial[8];
  __shared__ __nv_bfloat16 normed[256];

  const int col = threadIdx.x;
  gate[out_base + col] = fused[fused_base + head_dim + col];
  const float x = __bfloat162float(fused[fused_base + col]);
  float sum = x * x;
  for (int offset = 16; offset > 0; offset >>= 1) {
    sum += __shfl_down_sync(0xFFFFFFFFu, sum, offset);
  }
  const int warp = threadIdx.x >> 5;
  if ((threadIdx.x & 31) == 0) partial[warp] = sum;
  __syncthreads();
  if (threadIdx.x == 0) {
    const int warps = (blockDim.x + 31) / 32;
    float total = 0.0f;
    for (int index = 0; index < warps; ++index) total += partial[index];
    partial[0] = total;
  }
  __syncthreads();
  const float scale = rsqrtf(partial[0] / static_cast<float>(head_dim) + epsilon);
  const __nv_bfloat16 normed_bf =
      __float2bfloat16(x * scale * (1.0f + __bfloat162float(weight[col])));
  normed[col] = normed_bf;
  __syncthreads();

  const int half = rotary_dim / 2;
  if (col < rotary_dim) {
    const float position = static_cast<float>(positions[token]);
    const int pair_index = col < half ? col : col - half;
    const float inverse_frequency =
        __powf(theta, -2.0f * static_cast<float>(pair_index) /
                          static_cast<float>(rotary_dim));
    const float angle = position * inverse_frequency;
    float sine;
    float cosine;
    __sincosf(angle, &sine, &cosine);
    const float low = __bfloat162float(normed[pair_index]);
    const float high = __bfloat162float(normed[pair_index + half]);
    if (col < half) {
      query[out_base + col] = __float2bfloat16(low * cosine - high * sine);
    } else {
      query[out_base + col] = __float2bfloat16(high * cosine + low * sine);
    }
  } else {
    query[out_base + col] = normed_bf;
  }
}

/* Fused decode key stage: zero-centered (1 + weight) per-head RMSNorm plus
 * partial rope in place over `[rows, head_dim]` (head_dim 256). */
__global__ void k_norm_rope_offset_kernel(
    __nv_bfloat16* __restrict__ data,
    const __nv_bfloat16* __restrict__ weight,
    const int32_t* __restrict__ positions, int rows, int head_dim,
    int rotary_dim, float theta, float epsilon) {
  const int row = blockIdx.x;
  if (row >= rows) return;
  const long long base = (long long)row * head_dim;
  __shared__ float partial[8];
  __shared__ __nv_bfloat16 normed[256];

  const int col = threadIdx.x;
  const float x = __bfloat162float(data[base + col]);
  float sum = x * x;
  for (int offset = 16; offset > 0; offset >>= 1) {
    sum += __shfl_down_sync(0xFFFFFFFFu, sum, offset);
  }
  const int warp = threadIdx.x >> 5;
  if ((threadIdx.x & 31) == 0) partial[warp] = sum;
  __syncthreads();
  if (threadIdx.x == 0) {
    const int warps = (blockDim.x + 31) / 32;
    float total = 0.0f;
    for (int index = 0; index < warps; ++index) total += partial[index];
    partial[0] = total;
  }
  __syncthreads();
  const float scale = rsqrtf(partial[0] / static_cast<float>(head_dim) + epsilon);
  const __nv_bfloat16 normed_bf =
      __float2bfloat16(x * scale * (1.0f + __bfloat162float(weight[col])));
  normed[col] = normed_bf;
  __syncthreads();

  const int half = rotary_dim / 2;
  if (col < rotary_dim) {
    const float position = static_cast<float>(positions[0]);
    const int pair_index = col < half ? col : col - half;
    const float inverse_frequency =
        __powf(theta, -2.0f * static_cast<float>(pair_index) /
                          static_cast<float>(rotary_dim));
    const float angle = position * inverse_frequency;
    float sine;
    float cosine;
    __sincosf(angle, &sine, &cosine);
    const float low = __bfloat162float(normed[pair_index]);
    const float high = __bfloat162float(normed[pair_index + half]);
    if (col < half) {
      data[base + col] = __float2bfloat16(low * cosine - high * sine);
    } else {
      data[base + col] = __float2bfloat16(high * cosine + low * sine);
    }
  } else {
    data[base + col] = normed_bf;
  }
}

/* Prefill query stage for zero-centered (1 + weight) per-head RMSNorm:
 * split the query half out of the fused [tokens, heads, 2 * head_dim]
 * projection, normalize it, and apply partial rope, in one kernel. The gate
 * half is left in the fused row for the fused gate quantizer. One warp owns a
 * whole (token, head) query row: lane l owns columns l, l+32, ...; the lane
 * mapping keeps the reduction tree, BF16 roundings and rope expressions
 * identical to split_query_and_gate + weight-offset head norm + partial rope.
 * Positions are read at `positions[token * position_stride]` so the caller
 * can pass either a dense [tokens] or a [tokens, sections] tensor. */
__global__ void split_norm_rope_query_nogate_warp_kernel(
    const __nv_bfloat16* __restrict__ fused,
    __nv_bfloat16* __restrict__ query,
    const __nv_bfloat16* __restrict__ weight,
    const int32_t* __restrict__ positions, int position_stride, int tokens,
    int heads, int head_dim, int rotary_dim, float theta, float epsilon) {
  const int token = blockIdx.x;
  if (token >= tokens) return;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int warps = blockDim.x >> 5;
  const int half = rotary_dim / 2;
  float wgt[8];
#pragma unroll
  for (int w = 0; w < 8; ++w)
    wgt[w] = __bfloat162float(weight[w * 32 + lane]);
  const float inverse_frequency =
      __powf(theta, -2.0f * static_cast<float>(lane) /
                        static_cast<float>(rotary_dim));
  const float angle =
      static_cast<float>(positions[token * position_stride]) * inverse_frequency;
  float sine;
  float cosine;
  __sincosf(angle, &sine, &cosine);
  for (int head = warp; head < heads; head += warps) {
    const __nv_bfloat16* in =
        fused + ((long long)token * heads + head) * (2 * head_dim);
    float values[8];
#pragma unroll
    for (int w = 0; w < 8; ++w)
      values[w] = __bfloat162float(in[w * 32 + lane]);
    float partial[8];
#pragma unroll
    for (int w = 0; w < 8; ++w) {
      float sum = values[w] * values[w];
      for (int offset = 16; offset > 0; offset >>= 1)
        sum += __shfl_down_sync(0xFFFFFFFFu, sum, offset);
      partial[w] = __shfl_sync(0xFFFFFFFFu, sum, 0);
    }
    float total = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) total += partial[w];
    const float scale =
        rsqrtf(total / static_cast<float>(head_dim) + epsilon);
    __nv_bfloat16 normed[8];
#pragma unroll
    for (int w = 0; w < 8; ++w)
      normed[w] =
          __float2bfloat16(values[w] * scale * (1.0f + wgt[w]));
    __nv_bfloat16* out =
        query + ((long long)token * heads + head) * head_dim;
    const float low = __bfloat162float(normed[0]);
    const float high = __bfloat162float(normed[1]);
    out[lane] = __float2bfloat16(low * cosine - high * sine);
    out[lane + half] = __float2bfloat16(high * cosine + low * sine);
#pragma unroll
    for (int w = 2; w < 8; ++w)
      out[w * 32 + lane] = normed[w];
  }
}

/* Prefill key stage: per-head zero-centered (1 + weight) RMSNorm plus partial
 * rope for the whole key cache in place. One block of 256 threads per token,
 * heads processed sequentially; head_dim must be 256 (one thread per column)
 * and rotary_dim 64. Replicates head_rms_norm_kernel's reduction tree and
 * rounding, then partial rope's sin/cos table and pair arithmetic on the
 * BF16-rounded normalized values. Positions are read at
 * `positions[token * position_stride]`. */
__global__ void fused_key_norm_rope_kernel(
    __nv_bfloat16* __restrict__ data,
    const __nv_bfloat16* __restrict__ weight,
    const int32_t* __restrict__ positions, int position_stride, int tokens,
    int heads, int head_dim, int rotary_dim, float theta, float epsilon) {
  __shared__ float partial[8];
  __shared__ float s_norm[256];
  __shared__ float s_cos[32];
  __shared__ float s_sin[32];
  const int token = blockIdx.x;
  if (token >= tokens) return;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int half = rotary_dim / 2;
  if (tid < half) {
    const float inverse_frequency =
        __powf(theta, -2.0f * static_cast<float>(tid) /
                          static_cast<float>(rotary_dim));
    const float angle =
        static_cast<float>(positions[token * position_stride]) *
        inverse_frequency;
    float sine;
    float cosine;
    __sincosf(angle, &sine, &cosine);
    s_cos[tid] = cosine;
    s_sin[tid] = sine;
  }
  const float wgt = __bfloat162float(weight[tid]);
  for (int head = 0; head < heads; ++head) {
    const long long base = ((long long)token * heads + head) * head_dim;
    const float cached = __bfloat162float(data[base + tid]);
    float sum = cached * cached;
    for (int offset = 16; offset > 0; offset >>= 1) {
      sum += __shfl_down_sync(0xFFFFFFFFu, sum, offset);
    }
    if ((tid & 31) == 0) partial[warp] = sum;
    __syncthreads();
    if (tid == 0) {
      float total = 0.0f;
      for (int index = 0; index < 8; ++index) total += partial[index];
      partial[0] = total;
    }
    __syncthreads();
    const float scale = rsqrtf(partial[0] / 256.0f + epsilon);
    const __nv_bfloat16 normed =
        __float2bfloat16(cached * scale * (1.0f + wgt));
    s_norm[tid] = __bfloat162float(normed);
    __syncthreads();
    if (tid < half) {
      const float low = s_norm[tid];
      const float high = s_norm[tid + half];
      const float cosine = s_cos[tid];
      const float sine = s_sin[tid];
      const float sin_high = __fmul_rn(sine, high);
      const float cos_high = __fmul_rn(cosine, high);
      data[base + tid] =
          __float2bfloat16(__fmaf_rn(cosine, low, -sin_high));
      data[base + tid + half] =
          __float2bfloat16(__fmaf_rn(sine, low, cos_high));
    } else if (tid >= rotary_dim) {
      data[base + tid] = normed;
    }
    __syncthreads();
  }
}

/* Scatter one `row_elems`-wide BF16 row of `src` into the row-major `cache`
 * [capacity, row_elems] at the row index read from position[0].
 *
 * The row index is a device-side value (the same persistent positions tensor
 * the rope kernel reads), so a captured graph stays valid as the decode
 * position advances without recapture. One block, grid-stride over the row;
 * out-of-range rows are dropped rather than corrupting neighbouring rows. */
__global__ void cache_append_row_kernel(
    const __nv_bfloat16* __restrict__ src, __nv_bfloat16* __restrict__ cache,
    const int32_t* __restrict__ position, int row_elems, long long capacity) {
  const int row = position[0];
  if (row < 0 || static_cast<long long>(row) >= capacity) return;
  const long long base = static_cast<long long>(row) * row_elems;
  for (int index = threadIdx.x; index < row_elems; index += blockDim.x) {
    cache[base + index] = src[index];
  }
}

}  // namespace apxinf::qk_norm_rope::kernels
