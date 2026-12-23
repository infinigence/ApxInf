#pragma once

#include <climits>
#include <type_traits>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math_constants.h>

namespace apxinf::attention::kernels {

template <class T>
__device__ float to_float(T value);

template <>
__device__ inline float to_float(__half value) {
  return __half2float(value);
}

template <>
__device__ inline float to_float(__nv_bfloat16 value) {
  return __bfloat162float(value);
}

template <class T>
__device__ T from_float(float value);

template <>
__device__ inline __half from_float(float value) {
  return __float2half(value);
}

template <>
__device__ inline __nv_bfloat16 from_float(float value) {
  return __float2bfloat16(value);
}

// Both attention_scores_softmax and attention_values derive the row length
// from this helper, so `decode_meta` is read by two separate graph nodes and
// correctness needs both reads to agree. The values read is strictly later in
// stream order and can only observe a length >= the softmax read; the softmax
// kernel zeroed the tail weights, so a longer values loop is benign. This
// holds only under the KvCacheDecodeMeta::update contract (synchronize before
// updating) plus a monotonically non-decreasing valid length — a decrease
// published mid-replay would truncate the value accumulation.
__device__ inline int runtime_valid_keys(int key_tokens, bool causal,
                                         int query_start, int query_token,
                                         const uint32_t* decode_meta) {
  uint32_t available = static_cast<uint32_t>(key_tokens);
  uint32_t start = static_cast<uint32_t>(query_start);
  if (decode_meta != nullptr) {
    available = min(available, decode_meta[0]);
    start = decode_meta[1];
  }
  if (!causal) return static_cast<int>(available);
  const uint64_t causal_end = static_cast<uint64_t>(start) + query_token + 1;
  return static_cast<int>(min(static_cast<uint64_t>(available), causal_end));
}

// Correctness fallback. One thread owns one softmax row, keeping the
// implementation shape-general while optimized providers handle throughput.
template <class T>
__global__ void attention_scores_softmax(
    const T* query, const T* key, float* probabilities, int query_tokens,
    int key_tokens, int key_stride, int query_heads, int kv_heads,
    int head_dim, int batch_size, bool causal, int query_start,
    const uint32_t* decode_meta, float scale) {
  const int64_t row = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t rows =
      static_cast<int64_t>(batch_size) * query_tokens * query_heads;
  if (row >= rows) return;

  const int q_head = row % query_heads;
  const int query_token = (row / query_heads) % query_tokens;
  const int batch = row / (static_cast<int64_t>(query_heads) * query_tokens);
  const int kv_head = q_head / (query_heads / kv_heads);
  const int valid_keys = runtime_valid_keys(
      key_tokens, causal, query_start, query_token, decode_meta);
  const T* q = query +
      ((static_cast<int64_t>(batch) * query_tokens + query_token) * query_heads +
       q_head) * head_dim;
  float* scores = probabilities + row * key_tokens;

  float maximum = -CUDART_INF_F;
  for (int key_token = 0; key_token < valid_keys; ++key_token) {
    const T* k = key +
        ((static_cast<int64_t>(batch) * key_stride + key_token) * kv_heads +
         kv_head) * head_dim;
    float dot = 0.0F;
    for (int dimension = 0; dimension < head_dim; ++dimension) {
      dot += to_float(q[dimension]) * to_float(k[dimension]);
    }
    scores[key_token] = dot * scale;
    maximum = fmaxf(maximum, scores[key_token]);
  }
  float sum = 0.0F;
  for (int key_token = 0; key_token < valid_keys; ++key_token) {
    const float value = expf(scores[key_token] - maximum);
    scores[key_token] = value;
    sum += value;
  }
  for (int key_token = 0; key_token < valid_keys; ++key_token) {
    scores[key_token] /= sum;
  }
  for (int key_token = valid_keys; key_token < key_tokens; ++key_token) {
    scores[key_token] = 0.0F;
  }
}

// Parallel key tiles preserve each dot product and softmax summation order.
// Only the noncausal single-head BF16 d384 launcher below uses this path.
__global__ void attention_scores_tiled_384(
    const __nv_bfloat16* query, const __nv_bfloat16* key, float* scores,
    int query_tokens, int key_tokens, int head_dim, int batch, float scale) {
  __shared__ __nv_bfloat16 tile[128][33];
  __shared__ float query_tile[32];
  const int tiles = (key_tokens - 1) / 128 + 1;
  const int row = blockIdx.x / tiles;
  const int base = (blockIdx.x % tiles) * 128;
  const int batch_index = row / query_tokens;
  const int key_token = base + threadIdx.x;
  float dot = 0.0f;
  for (int dimension = 0; dimension < head_dim; dimension += 32) {
    if (threadIdx.x < 32) {
      query_tile[threadIdx.x] = __bfloat162float(
          query[int64_t(row) * head_dim + dimension + threadIdx.x]);
    }
    for (int index = threadIdx.x; index < 128 * 32; index += 128) {
      const int r = index / 32, c = index % 32;
      tile[r][c] = base + r < key_tokens
          ? key[(int64_t(batch_index) * key_tokens + base + r) * head_dim + dimension + c]
          : __float2bfloat16(0.0f);
    }
    __syncthreads();
    for (int c = 0; c < 32; ++c) {
      dot += query_tile[c] * __bfloat162float(tile[threadIdx.x][c]);
    }
    __syncthreads();
  }
  if (key_token < key_tokens) {
    scores[int64_t(row) * key_tokens + key_token] = dot * scale;
  }
}

// The dynamic FP16 draft cache has only a single query. Assigning one thread
// to an entire head serializes millions of scalar operations at long contexts.
// Tile independent keys, transpose coalesced loads through shared memory, and
// retain each dot product's original dimension order. Runtime metadata remains
// a device input, including the causal query position inside a longer cache.
__global__ void attention_scores_dynamic_f16_256(
    const __half* query, const __half* key, float* scores,
    int key_tokens, int query_heads, int kv_heads,
    bool causal, int query_start, const uint32_t* decode_meta, float scale) {
  __shared__ __half tile[128][33];
  __shared__ float query_tile[32];
  const int head = blockIdx.y;
  const int kv_head = head / (query_heads / kv_heads);
  const int begin = blockIdx.x * 128;
  const int token = begin + threadIdx.x;
  const int valid = runtime_valid_keys(
      key_tokens, causal, query_start, 0, decode_meta);
  float dot = 0.0f;
  for (int dimension = 0; dimension < 256; dimension += 32) {
    if (threadIdx.x < 32) {
      query_tile[threadIdx.x] = __half2float(
          query[int64_t(head) * 256 + dimension + threadIdx.x]);
    }
    for (int index = threadIdx.x; index < 128 * 32; index += 128) {
      const int row = index / 32, column = index % 32;
      tile[row][column] = begin + row < valid
          ? key[(int64_t(begin + row) * kv_heads + kv_head) * 256 +
                dimension + column]
          : __float2half(0.0f);
    }
    __syncthreads();
    for (int column = 0; column < 32; ++column) {
      dot += query_tile[column] * __half2float(tile[threadIdx.x][column]);
    }
    __syncthreads();
  }
  if (token < key_tokens) {
    scores[int64_t(head) * key_tokens + token] =
        token < valid ? dot * scale : -CUDART_INF_F;
  }
}

// Keep the reference's serial max/exp/sum order after parallel score generation.
__global__ void attention_softmax_serial(float* probabilities, int rows, int keys) {
  const int64_t row = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (row >= rows) return;
  float* scores = probabilities + int64_t(row) * keys;
  float maximum = -CUDART_INF_F;
  for (int key = 0; key < keys; ++key) maximum = fmaxf(maximum, scores[key]);
  float sum = 0.0f;
  for (int key = 0; key < keys; ++key) {
    const float value = expf(scores[key] - maximum);
    scores[key] = value;
    sum += value;
  }
  for (int key = 0; key < keys; ++key) scores[key] /= sum;
}

template <class T>
__global__ void attention_values(const float* probabilities, const T* value,
                                 T* output, int query_tokens, int key_tokens,
                                 int key_stride, int query_heads, int kv_heads,
                                 int head_dim, int batch_size, bool causal,
                                 int query_start,
                                 const uint32_t* decode_meta) {
  const int64_t index =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t elements = static_cast<int64_t>(batch_size) * query_tokens *
                           query_heads * head_dim;
  if (index >= elements) return;

  const int dimension = index % head_dim;
  const int q_head = (index / head_dim) % query_heads;
  const int query_token =
      (index / (static_cast<int64_t>(head_dim) * query_heads)) % query_tokens;
  const int batch = index /
      (static_cast<int64_t>(head_dim) * query_heads * query_tokens);
  const int kv_head = q_head / (query_heads / kv_heads);
  const int valid_keys = runtime_valid_keys(
      key_tokens, causal, query_start, query_token, decode_meta);
  const int64_t row =
      (static_cast<int64_t>(batch) * query_tokens + query_token) * query_heads +
      q_head;
  const float* weights = probabilities + row * key_tokens;
  float result = 0.0F;
  for (int key_token = 0; key_token < valid_keys; ++key_token) {
    const T* v = value +
        ((static_cast<int64_t>(batch) * key_stride + key_token) * kv_heads +
         kv_head) * head_dim;
    result += weights[key_token] * to_float(v[dimension]);
  }
  output[index] = from_float<T>(result);
}

// Single-token decode (batch == 1, query_tokens == 1) with one block per head,
// for 32-channel heads only. The block is eight warps; the head's key range and
// its 32 channels are split so that every warp is busy in the value pass.
//
//   * Dot products: one thread per key token, q held in registers, K read as int4
//     (16 B per instruction instead of 2 B). Dimensions still accumulate in
//     increasing order, so the logits match the generic path bit for bit.
//   * Softmax: warp-level max and sum, then one cross-warp read of the eight
//     warp maxima and eight warp sums. The key sum is therefore a tree rather
//     than the reference's sequential scan.
//   * Value pass: warp w owns channels [8*(w&3), +8) and the keys congruent to
//     (w>>2)*32 + lane modulo 64, four 16 B loads in flight. Partials are reduced
//     by warp shuffle and combined in shared memory, so all 256 threads
//     contribute instead of the 32 the generic path leaves active.
//
// Accuracy contract. Changing a reduction order changes fp32 rounding, so this
// path is not bit-identical to attention_scores_softmax + attention_values, and
// it is not meant to be. It is checked against a float64 oracle: on decode shapes
// (key_tokens 720, 16 heads x 32 channels, valid 24/96/186/372) the fp16 output
// matches the float64 reference rounded to fp16 exactly (0 ULP), with the same
// max |delta| as the sequential implementation. Re-run the fp64 comparison when
// editing this, not only the end-to-end audio. `ops::tests::hd32_decode` is the
// crate-level gate for this path: reference comparisons over the dispatch
// window (key lengths, GQA ratios, F16/BF16, graph replay), plus the misaligned
// and over-limit guards. Because the rounding differs,
// `launch_attention` dispatches here only for Flexible numerics and 32-channel
// heads; every other shape keeps the reference path.
//
// The three __syncthreads are near the floor for this shape: 16 blocks on 20 SMs
// gives too little parallelism to hide latency, so the block's serial chain, not
// bandwidth, sets the wall time (measured: pure cooperative copy of the same
// bytes costs 4.1-5.8 us, this kernel 4.2-8.2 us, the old path 6.3-24.9 us).
template<class T>
__global__ void single_token_attention_hd32(
    const T* query, const T* key, const T* value, T* output,
    int key_tokens, int key_stride, int query_heads, int kv_heads,
    bool causal, int query_start, const uint32_t* meta, float scale) {
  constexpr int head_dim = 32;
  extern __shared__ float scores[];
  const int head=blockIdx.x;
  const int kv_head=head/(query_heads/kv_heads);
  const int valid=runtime_valid_keys(key_tokens,causal,query_start,0,meta);
  const T* q=query+int64_t(head)*head_dim;

  __shared__ float partial[2][32];
  __shared__ float warp_maxima[8];
  __shared__ float warp_sums[8];
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;

  float qf[32];
  {
    const int4* q4 = reinterpret_cast<const int4*>(q);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      int4 raw = q4[i];
      const T* h = reinterpret_cast<const T*>(&raw);
      #pragma unroll
      for (int j = 0; j < 8; ++j) qf[i * 8 + j] = to_float(h[j]);
    }
  }
  float maximum = -CUDART_INF_F;
  for (int token = threadIdx.x; token < valid; token += 256) {
    const int4* k4 = reinterpret_cast<const int4*>(
        key + (int64_t(token) * kv_heads + kv_head) * 32);
    float dot = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      int4 raw = k4[i];
      const T* h = reinterpret_cast<const T*>(&raw);
      #pragma unroll
      for (int j = 0; j < 8; ++j) dot += qf[i * 8 + j] * to_float(h[j]);
    }
    scores[token] = dot * scale;
    maximum = fmaxf(maximum, scores[token]);
  }
  for (int offset = 16; offset > 0; offset /= 2)
    maximum = fmaxf(maximum, __shfl_down_sync(0xffffffff, maximum, offset));
  if (lane == 0) warp_maxima[warp] = maximum;
  __syncthreads();
  maximum = warp_maxima[0];
  for (int w = 1; w < 8; ++w) maximum = fmaxf(maximum, warp_maxima[w]);
  float sum = 0.0f;
  for (int token = threadIdx.x; token < valid; token += 256) {
    const float weight = expf(scores[token] - maximum);
    scores[token] = weight;
    sum += weight;
  }
  for (int offset = 16; offset > 0; offset /= 2)
    sum += __shfl_down_sync(0xffffffff, sum, offset);
  if (lane == 0) warp_sums[warp] = sum;
  __syncthreads();
  sum = warp_sums[0];
  for (int w = 1; w < 8; ++w) sum += warp_sums[w];
  const float inverse = 1.0f / sum;

  // warp w covers channels 8*(w&3)..+8 for keys at phase (w>>2)*32 + lane,
  // stepping by 64.
  const int channel = (warp & 3) * 8;
  const int phase = warp >> 2;
  const int64_t stride = int64_t(kv_heads) * 32;
  const T* v = value + (int64_t(kv_head) * 32 + channel);
  float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  int token = phase * 32 + lane;
  for (; token + 192 < valid; token += 256) {
    const int4 a = *reinterpret_cast<const int4*>(v + int64_t(token + 0) * stride);
    const int4 b = *reinterpret_cast<const int4*>(v + int64_t(token + 64) * stride);
    const int4 c = *reinterpret_cast<const int4*>(v + int64_t(token + 128) * stride);
    const int4 d = *reinterpret_cast<const int4*>(v + int64_t(token + 192) * stride);
    const T* hh[4] = {reinterpret_cast<const T*>(&a), reinterpret_cast<const T*>(&b),
                      reinterpret_cast<const T*>(&c), reinterpret_cast<const T*>(&d)};
    const float ww[4] = {scores[token + 0] * inverse, scores[token + 64] * inverse,
                         scores[token + 128] * inverse, scores[token + 192] * inverse};
    #pragma unroll
    for (int r = 0; r < 4; ++r)
      #pragma unroll
      for (int i = 0; i < 8; ++i) acc[i] += ww[r] * to_float(hh[r][i]);
  }
  for (; token < valid; token += 64) {
    const int4 a = *reinterpret_cast<const int4*>(v + int64_t(token) * stride);
    const T* h = reinterpret_cast<const T*>(&a);
    const float weight = scores[token] * inverse;
    #pragma unroll
    for (int i = 0; i < 8; ++i) acc[i] += weight * to_float(h[i]);
  }
  #pragma unroll
  for (int i = 0; i < 8; ++i)
    for (int offset = 16; offset > 0; offset /= 2)
      acc[i] += __shfl_down_sync(0xffffffff, acc[i], offset);
  if (lane == 0)
    for (int i = 0; i < 8; ++i) partial[phase][channel + i] = acc[i];
  __syncthreads();
  if (threadIdx.x < 32)
    output[int64_t(head) * 32 + threadIdx.x] =
        from_float<T>(partial[0][threadIdx.x] + partial[1][threadIdx.x]);
}

// Single-token decode (batch 1, query_tokens 1) for 128-channel heads. One
// block per query head, eight warps: warp w owns one contiguous slice of the
// valid keys and each lane owns four consecutive channels, so a
// warp reads one 256 B key row as 32 aligned 8 B loads and reduces the dot
// product with a shuffle tree. Softmax is a block-wide max/sum over the score
// copy in shared memory; the value pass accumulates four channels per lane and
// combines the eight warp partials in shared memory.
//
// Accuracy contract. The dot product, the softmax sums and the value pass
// reduce as trees rather than the reference's sequential scan, so FP32
// rounding differs; the path therefore serves only Flexible numerics, and the
// operator reference tests plus the audio-level token gate decide it.
template <class T>
__device__ inline float decode_dot4(const int2& raw, const float* values) {
  const T* head = reinterpret_cast<const T*>(&raw);
  return values[0] * to_float(head[0]) + values[1] * to_float(head[1]) +
         values[2] * to_float(head[2]) + values[3] * to_float(head[3]);
}

template <class T>
__global__ void single_token_attention_hd128(
    const T* query, const T* key, const T* value, T* output, int key_tokens,
    int query_heads, int kv_heads, bool causal, int query_start,
    const uint32_t* meta, float scale) {
  constexpr int head_dim = 128;
  constexpr int warps = 8;
  __shared__ float scores[1024];
  __shared__ float partial[warps][head_dim];
  __shared__ float scratch[warps];

  const int head = blockIdx.x;
  const int kv_head = head / (query_heads / kv_heads);
  const int valid = runtime_valid_keys(key_tokens, causal, query_start, 0, meta);
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int channel = lane * 4;
  const int64_t row_stride = static_cast<int64_t>(kv_heads) * head_dim;

  float query_values[4];
  {
    const int2 raw = *reinterpret_cast<const int2*>(
        query + static_cast<int64_t>(head) * head_dim + channel);
    const T* head_values = reinterpret_cast<const T*>(&raw);
    #pragma unroll
    for (int i = 0; i < 4; ++i) query_values[i] = to_float(head_values[i]);
  }

  const int chunk = (valid + warps - 1) / warps;
  const int begin = warp * chunk;
  const int end = min(valid, begin + chunk);
  const T* key_base = key + static_cast<int64_t>(kv_head) * head_dim + channel;
  int token = begin;
  for (; token + 3 < end; token += 4) {
    const int2 r0 = *reinterpret_cast<const int2*>(
        key_base + static_cast<int64_t>(token + 0) * row_stride);
    const int2 r1 = *reinterpret_cast<const int2*>(
        key_base + static_cast<int64_t>(token + 1) * row_stride);
    const int2 r2 = *reinterpret_cast<const int2*>(
        key_base + static_cast<int64_t>(token + 2) * row_stride);
    const int2 r3 = *reinterpret_cast<const int2*>(
        key_base + static_cast<int64_t>(token + 3) * row_stride);
    float d0 = decode_dot4<T>(r0, query_values);
    float d1 = decode_dot4<T>(r1, query_values);
    float d2 = decode_dot4<T>(r2, query_values);
    float d3 = decode_dot4<T>(r3, query_values);
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      d0 += __shfl_down_sync(0xffffffffu, d0, offset);
      d1 += __shfl_down_sync(0xffffffffu, d1, offset);
      d2 += __shfl_down_sync(0xffffffffu, d2, offset);
      d3 += __shfl_down_sync(0xffffffffu, d3, offset);
    }
    if (lane == 0) {
      scores[token + 0] = d0 * scale;
      scores[token + 1] = d1 * scale;
      scores[token + 2] = d2 * scale;
      scores[token + 3] = d3 * scale;
    }
  }
  for (; token < end; ++token) {
    const int2 raw = *reinterpret_cast<const int2*>(
        key_base + static_cast<int64_t>(token) * row_stride);
    float dot = decode_dot4<T>(raw, query_values);
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
      dot += __shfl_down_sync(0xffffffffu, dot, offset);
    if (lane == 0) scores[token] = dot * scale;
  }
  __syncthreads();

  float local_max = -CUDART_INF_F;
  for (int index = threadIdx.x; index < valid; index += blockDim.x)
    local_max = fmaxf(local_max, scores[index]);
  #pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1)
    local_max =
        fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, offset));
  if (lane == 0) scratch[warp] = local_max;
  __syncthreads();
  float maximum = scratch[0];
  #pragma unroll
  for (int w = 1; w < warps; ++w) maximum = fmaxf(maximum, scratch[w]);
  __syncthreads();

  float local_sum = 0.0F;
  for (int index = threadIdx.x; index < valid; index += blockDim.x) {
    const float weight = expf(scores[index] - maximum);
    scores[index] = weight;
    local_sum += weight;
  }
  #pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1)
    local_sum += __shfl_xor_sync(0xffffffffu, local_sum, offset);
  if (lane == 0) scratch[warp] = local_sum;
  __syncthreads();
  float total = 0.0F;
  #pragma unroll
  for (int w = 0; w < warps; ++w) total += scratch[w];
  const float inverse = 1.0F / total;

  float accumulated[4] = {0.0F, 0.0F, 0.0F, 0.0F};
  const T* value_base =
      value + static_cast<int64_t>(kv_head) * head_dim + channel;
  token = begin;
  for (; token + 3 < end; token += 4) {
    const int2 r0 = *reinterpret_cast<const int2*>(
        value_base + static_cast<int64_t>(token + 0) * row_stride);
    const int2 r1 = *reinterpret_cast<const int2*>(
        value_base + static_cast<int64_t>(token + 1) * row_stride);
    const int2 r2 = *reinterpret_cast<const int2*>(
        value_base + static_cast<int64_t>(token + 2) * row_stride);
    const int2 r3 = *reinterpret_cast<const int2*>(
        value_base + static_cast<int64_t>(token + 3) * row_stride);
    const float w0 = scores[token + 0] * inverse;
    const float w1 = scores[token + 1] * inverse;
    const float w2 = scores[token + 2] * inverse;
    const float w3 = scores[token + 3] * inverse;
    const T* h0 = reinterpret_cast<const T*>(&r0);
    const T* h1 = reinterpret_cast<const T*>(&r1);
    const T* h2 = reinterpret_cast<const T*>(&r2);
    const T* h3 = reinterpret_cast<const T*>(&r3);
    #pragma unroll
    for (int i = 0; i < 4; ++i)
      accumulated[i] += w0 * to_float(h0[i]) + w1 * to_float(h1[i]) +
                        w2 * to_float(h2[i]) + w3 * to_float(h3[i]);
  }
  for (; token < end; ++token) {
    const int2 raw = *reinterpret_cast<const int2*>(
        value_base + static_cast<int64_t>(token) * row_stride);
    const T* head_values = reinterpret_cast<const T*>(&raw);
    const float weight = scores[token] * inverse;
    #pragma unroll
    for (int i = 0; i < 4; ++i)
      accumulated[i] += weight * to_float(head_values[i]);
  }
  #pragma unroll
  for (int i = 0; i < 4; ++i) partial[warp][channel + i] = accumulated[i];
  __syncthreads();
  for (int index = threadIdx.x; index < head_dim; index += blockDim.x) {
    float result = partial[0][index];
    #pragma unroll
    for (int w = 1; w < warps; ++w) result += partial[w][index];
    output[static_cast<int64_t>(head) * head_dim + index] =
        from_float<T>(result);
  }
}

template <class T>
cudaError_t launch_attention(const void* query, const void* key,
                             const void* value, void* output,
                             float* probabilities, int batch,
                             int query_tokens, int key_tokens, int key_stride,
                             int query_heads, int kv_heads, int head_dim,
                             bool causal, int query_start,
                             const uint32_t* decode_meta,
                             bool fast_single_token, float scale,
                             cudaStream_t stream) {
  // The single-token kernel sums the softmax weights as a tree, so it changes
  // FP32 rounding relative to the reference scan. Callers set
  // `fast_single_token` only for Flexible numerics; Stable keeps this path off.
  // It reads q/k/v rows as 16-byte vectors, so a view that is not 16-byte
  // aligned keeps the reference path.
  const bool vector_aligned =
      ((reinterpret_cast<uintptr_t>(query) | reinterpret_cast<uintptr_t>(key) |
        reinterpret_cast<uintptr_t>(value)) & 15u) == 0;
  if (fast_single_token && vector_aligned && batch == 1 && query_tokens == 1 &&
      decode_meta != nullptr && head_dim == 32 && key_tokens <= 4096) {
    single_token_attention_hd32<T><<<query_heads,256,key_tokens*sizeof(float),stream>>>(
        static_cast<const T*>(query),static_cast<const T*>(key),static_cast<const T*>(value),
        static_cast<T*>(output),key_tokens,key_stride,query_heads,kv_heads,
        causal,query_start,decode_meta,scale);
    return cudaGetLastError();
  }
  if (fast_single_token && vector_aligned && batch == 1 && query_tokens == 1 &&
      decode_meta != nullptr && head_dim == 128 && query_heads % kv_heads == 0 &&
      key_tokens <= 1024) {
    single_token_attention_hd128<T><<<query_heads,256,0,stream>>>(
        static_cast<const T*>(query),static_cast<const T*>(key),static_cast<const T*>(value),
        static_cast<T*>(output),key_tokens,query_heads,kv_heads,
        causal,query_start,decode_meta,scale);
    return cudaGetLastError();
  }
  constexpr int threads = 128;
  const int64_t rows =
      static_cast<int64_t>(batch) * query_tokens * query_heads;
  const int key_tiles = (key_tokens - 1) / 128 + 1;
  if (std::is_same<T, __nv_bfloat16>::value && head_dim == 384 &&
      query_heads == 1 && kv_heads == 1 && !causal && decode_meta == nullptr &&
      key_stride == key_tokens && query_tokens >= 128 && key_tokens >= 128 &&
      rows <= INT32_MAX / key_tiles) {
    attention_scores_tiled_384<<<static_cast<unsigned>(rows * key_tiles),
                                 128, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(query),
        static_cast<const __nv_bfloat16*>(key), probabilities,
        query_tokens, key_tokens, head_dim, batch, scale);
    const auto score_status = cudaGetLastError();
    if (score_status != cudaSuccess) return score_status;
    attention_softmax_serial<<<static_cast<unsigned>((rows + threads - 1) / threads),
                               threads, 0, stream>>>(
        probabilities, static_cast<int>(rows), key_tokens);
  } else if (std::is_same<T, __half>::value && batch == 1 &&
             query_tokens == 1 && head_dim == 256 &&
             query_heads == 16 && kv_heads == 2 && causal &&
             decode_meta != nullptr && key_tokens >= 128) {
    attention_scores_dynamic_f16_256<<<dim3(key_tiles, query_heads),
                                       threads, 0, stream>>>(
        static_cast<const __half*>(query), static_cast<const __half*>(key),
        probabilities, key_tokens, query_heads, kv_heads,
        causal, query_start, decode_meta, scale);
    const auto score_status = cudaGetLastError();
    if (score_status != cudaSuccess) return score_status;
    attention_softmax_serial<<<static_cast<unsigned>((rows + threads - 1) / threads),
                               threads, 0, stream>>>(
        probabilities, static_cast<int>(rows), key_tokens);
  } else {
  attention_scores_softmax<T><<<
      static_cast<unsigned>((rows + threads - 1) / threads), threads, 0,
      stream>>>(static_cast<const T*>(query), static_cast<const T*>(key),
                probabilities, query_tokens, key_tokens, key_stride,
                query_heads, kv_heads, head_dim, batch, causal, query_start,
                decode_meta, scale);
  }
  auto status = cudaGetLastError();
  if (status != cudaSuccess) return status;
  const int64_t elements = rows * head_dim;
  attention_values<T><<<
      static_cast<unsigned>((elements + threads - 1) / threads), threads, 0,
      stream>>>(probabilities, static_cast<const T*>(value),
                static_cast<T*>(output), query_tokens, key_tokens, key_stride,
                query_heads, kv_heads, head_dim, batch, causal, query_start,
                decode_meta);
  return cudaGetLastError();
}

// One CUDA block computes one (segment, query, head) output row. This is the
// shape-general L0 fallback for the segmented L3 semantic; offsets remain a
// device input and all segments are processed by one launch.
template <class T, bool StagedBf16 = false>
__global__ void segmented_attention_kernel(
    const T* query, const T* key, const T* value, const uint32_t* offsets,
    T* output, int total_tokens, int segments, int max_segment_tokens,
    int heads, int head_dim, float scale) {
  extern __shared__ float scores[];
  const int segment = blockIdx.z;
  const int local_query = blockIdx.x;
  const int head = blockIdx.y;
  if (segment >= segments) return;
  const int begin = static_cast<int>(offsets[segment]);
  const int end = static_cast<int>(offsets[segment + 1]);
  if (begin < 0 || end < begin || end > total_tokens ||
      end - begin > max_segment_tokens)
    return;
  const int tokens = end - begin;
  if (local_query >= tokens) return;
  const int global_query = begin + local_query;
  const T* q = query +
      (static_cast<int64_t>(global_query) * heads + head) * head_dim;

  for (int key_token = threadIdx.x; key_token < tokens;
       key_token += blockDim.x) {
    const T* k = key +
        (static_cast<int64_t>(begin + key_token) * heads + head) * head_dim;
    float dot = 0.0F;
    for (int dimension = 0; dimension < head_dim; ++dimension) {
      dot += to_float(q[dimension]) * to_float(k[dimension]);
    }
    if constexpr (StagedBf16) {
      dot = to_float(from_float<T>(dot));
      scores[key_token] = to_float(from_float<T>(dot * scale));
    } else {
      scores[key_token] = dot * scale;
    }
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    float maximum = -CUDART_INF_F;
    for (int key_token = 0; key_token < tokens; ++key_token)
      maximum = fmaxf(maximum, scores[key_token]);
    float sum = 0.0F;
    for (int key_token = 0; key_token < tokens; ++key_token) {
      scores[key_token] = expf(scores[key_token] - maximum);
      sum += scores[key_token];
    }
    for (int key_token = 0; key_token < tokens; ++key_token) {
      const float probability = scores[key_token] / sum;
      scores[key_token] = StagedBf16 ? to_float(from_float<T>(probability)) : probability;
    }
  }
  __syncthreads();
  for (int dimension = threadIdx.x; dimension < head_dim;
       dimension += blockDim.x) {
    float result = 0.0F;
    for (int key_token = 0; key_token < tokens; ++key_token) {
      const T* v = value +
          (static_cast<int64_t>(begin + key_token) * heads + head) * head_dim;
      result += scores[key_token] * to_float(v[dimension]);
    }
    output[(static_cast<int64_t>(global_query) * heads + head) * head_dim +
           dimension] = from_float<T>(result);
  }
}

template <class T, bool StagedBf16 = false>
cudaError_t launch_segmented_attention(
    const void* query, const void* key, const void* value,
    const void* offsets, void* output, int segments, int max_segment_tokens,
    int total_tokens, int heads, int head_dim, float scale,
    cudaStream_t stream) {
  constexpr int threads = 128;
  segmented_attention_kernel<T, StagedBf16><<<
      dim3(max_segment_tokens, heads, segments), threads,
      static_cast<size_t>(max_segment_tokens) * sizeof(float), stream>>>(
      static_cast<const T*>(query), static_cast<const T*>(key),
      static_cast<const T*>(value), static_cast<const uint32_t*>(offsets),
      static_cast<T*>(output), total_tokens, segments, max_segment_tokens,
      heads, head_dim, scale);
  return cudaGetLastError();
}

}  // namespace apxinf::attention::kernels
