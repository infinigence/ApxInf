#pragma once

// Whisper decode-step micro-fusion kernels: embedding gather (+ clamp-add
// + LayerNorm), QKV split (+ scale / KV row append), GEMV, and the fused
// argmax + decode-advance step. Host launches live in
// ../adapters/whisper_frontend.cu.

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <climits>
#include <cmath>
#include <cstdint>
#include <apxinf_cuda/whisper_shape.h>

namespace apxinf::whisper_stages::kernels {

constexpr int kThreads = 256;

struct alignas(8) F16x4 {
  __half2 low;
  __half2 high;
};


__device__ __forceinline__ F16x4 scale_half4(F16x4 value, float scale) {
  const float2 low = __half22float2(value.low);
  const float2 high = __half22float2(value.high);
  return F16x4{__floats2half2_rn(low.x * scale, low.y * scale),
               __floats2half2_rn(high.x * scale, high.y * scale)};
}


/* F16 embedding gather without the Gemma sqrt(width) scaling: Whisper's
 * scale_embedding is false, so the decoder embedding is a plain row copy.
 * Out-of-range ids produce zeros rather than reading past the table. */
__global__ void gather_f16_kernel(const __half* table, const int* ids,
                                  __half* out, int64_t tokens, int64_t hidden,
                                  int64_t vocab) {
  const int64_t count = tokens * hidden;
  const int64_t stride =
      static_cast<int64_t>(gridDim.x) * static_cast<int64_t>(blockDim.x);
  for (int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x +
                       threadIdx.x;
       index < count; index += stride) {
    const int64_t token = index / hidden;
    const int64_t col = index % hidden;
    const int id = ids[token];
    out[index] = (id >= 0 && id < vocab)
                     ? table[static_cast<int64_t>(id) * hidden + col]
                     : __float2half(0.0f);
  }
}

/* Index of the largest F16 logit; ties keep the first occurrence, matching
 * torch.argmax. Single block, grid-stride over the vocabulary. */
__global__ void argmax_f16_kernel(const __half* logits, int* index,
                                  int64_t count) {
  __shared__ float best_value[32];
  __shared__ int best_index[32];
  float local_value = -INFINITY;
  int local_index = INT_MAX;
  for (int64_t i = threadIdx.x; i < count; i += blockDim.x) {
    const float value = __half2float(logits[i]);
    const int candidate = static_cast<int>(i);
    if (value > local_value ||
        (value == local_value && candidate < local_index)) {
      local_value = value;
      local_index = candidate;
    }
  }
  for (int offset = 16; offset > 0; offset >>= 1) {
    const float other_value = __shfl_down_sync(0xFFFFFFFFu, local_value, offset);
    const int other_index = __shfl_down_sync(0xFFFFFFFFu, local_index, offset);
    if (other_value > local_value ||
        (other_value == local_value && other_index < local_index)) {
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
    const int warps = (static_cast<int>(blockDim.x) + 31) / 32;
    float value = best_value[0];
    int chosen = best_index[0];
    for (int i = 1; i < warps; ++i) {
      if (best_value[i] > value ||
          (best_value[i] == value && best_index[i] < chosen)) {
        value = best_value[i];
        chosen = best_index[i];
      }
    }
    *index = chosen;
  }
}

__global__ void qkv_split_kernel(const __half* qkv, __half* q, __half* k,
                                __half* v, int64_t tokens, int64_t embed) {
  const int64_t total = tokens * embed;
  const int64_t stride =
      static_cast<int64_t>(blockDim.x) * gridDim.x;
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < total; i += stride) {
    const int64_t t = i / embed;
    const int64_t c = i % embed;
    const int64_t base = t * 3 * embed + c;
    q[i] = qkv[base];
    k[i] = qkv[base + embed];
    v[i] = qkv[base + 2 * embed];
  }
}

__global__ void add_clamp_kernel(const __half* a, const __half* b,
                                __half* out, int64_t count) {
  constexpr float kClamp = 65504.0f - 1000.0f;
  const int64_t stride =
      static_cast<int64_t>(blockDim.x) * gridDim.x;
  for (int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x +
                       threadIdx.x;
       index < count; index += stride) {
    const float value = __half2float(a[index]) + __half2float(b[index]);
    out[index] = __float2half(fminf(fmaxf(value, -kClamp), kClamp));
  }
}

__global__ void scale_kernel(__half* x, float scale, int64_t count) {
  const int64_t stride =
      static_cast<int64_t>(blockDim.x) * gridDim.x;
  for (int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x +
                       threadIdx.x;
       index < count; index += stride) {
    x[index] = __float2half(__half2float(x[index]) * scale);
  }
}


constexpr float kAddClamp = 65504.0f - 1000.0f;

// Same tree reduction as the generic layer-norm kernel: a warp sum over 32
// lanes, then warp 0 sums the per-warp partials. Keeping the shape identical
// is what makes the fused operator reproduce the two-launch sequence bit for
// bit.
__device__ __forceinline__ float whisper_block_sum(float value, float* scratch) {
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int warps = blockDim.x >> 5;
  for (int offset = 16; offset > 0; offset >>= 1)
    value += __shfl_down_sync(0xffffffff, value, offset);
  if (lane == 0) scratch[warp] = value;
  __syncthreads();
  if (warp == 0) {
    value = lane < warps ? scratch[lane] : 0.0f;
    for (int offset = 16; offset > 0; offset >>= 1)
      value += __shfl_down_sync(0xffffffff, value, offset);
    if (lane == 0) scratch[0] = value;
  }
  __syncthreads();
  return scratch[0];
}

__global__ void qkv_split_scale_kernel(const __half* qkv, __half* q, __half* k,
                                       __half* v, int64_t tokens, int64_t embed,
                                       float q_scale) {
  const int64_t total = tokens * embed;
  const int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < total; i += stride) {
    const int64_t t = i / embed;
    const int64_t c = i % embed;
    const int64_t base = t * 3 * embed + c;
    q[i] = __float2half(__half2float(qkv[base]) * q_scale);
    k[i] = qkv[base + embed];
    v[i] = qkv[base + 2 * embed];
  }
}

__global__ void qkv_split_kernel_v4(const __half* qkv, __half* q, __half* k,
                                    __half* v, int64_t tokens, int64_t embed) {
  const int quads_per_row = static_cast<int>(embed / 4);
  const int64_t quads = tokens * quads_per_row;
  const int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;
  const F16x4* src = reinterpret_cast<const F16x4*>(qkv);
  F16x4* dst_q = reinterpret_cast<F16x4*>(q);
  F16x4* dst_k = reinterpret_cast<F16x4*>(k);
  F16x4* dst_v = reinterpret_cast<F16x4*>(v);
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < quads; i += stride) {
    const int64_t t = i / quads_per_row;
    const int c = static_cast<int>(i % quads_per_row);
    const int64_t base = t * 3 * quads_per_row + c;
    dst_q[i] = src[base];
    dst_k[i] = src[base + quads_per_row];
    dst_v[i] = src[base + 2 * quads_per_row];
  }
}

__global__ void qkv_split_scale_kernel_v4(const __half* qkv, __half* q,
                                          __half* k, __half* v, int64_t tokens,
                                          int64_t embed, float q_scale) {
  const int quads_per_row = static_cast<int>(embed / 4);
  const int64_t quads = tokens * quads_per_row;
  const int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;
  const F16x4* src = reinterpret_cast<const F16x4*>(qkv);
  F16x4* dst_q = reinterpret_cast<F16x4*>(q);
  F16x4* dst_k = reinterpret_cast<F16x4*>(k);
  F16x4* dst_v = reinterpret_cast<F16x4*>(v);
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < quads; i += stride) {
    const int64_t t = i / quads_per_row;
    const int c = static_cast<int>(i % quads_per_row);
    const int64_t base = t * 3 * quads_per_row + c;
    dst_q[i] = scale_half4(src[base], q_scale);
    dst_k[i] = src[base + quads_per_row];
    dst_v[i] = src[base + 2 * quads_per_row];
  }
}

__global__ void qkv_split_scale_append_kernel(
    const __half* qkv, __half* q, __half* k, __half* v, const int32_t* position,
    __half* cache_k, __half* cache_v, int64_t tokens, int64_t embed,
    float q_scale, int64_t row_elems, long long capacity) {
  const long long row = position[0];
  const int64_t total = tokens * embed;
  const int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < total; i += stride) {
    const int64_t t = i / embed;
    const int64_t c = i % embed;
    const int64_t base = t * 3 * embed + c;
    const __half qv = __float2half(__half2float(qkv[base]) * q_scale);
    const __half kv = qkv[base + embed];
    const __half vv = qkv[base + 2 * embed];
    q[i] = qv;
    k[i] = kv;
    v[i] = vv;
    if (row >= 0 && tokens <= capacity && row <= capacity - tokens) {
      const long long dst = row * row_elems + t * embed + c;
      cache_k[dst] = kv;
      cache_v[dst] = vv;
    }
  }
}

__global__ void qkv_split_scale_append_kernel_v4(
    const __half* qkv, __half* q, __half* k, __half* v, const int32_t* position,
    __half* cache_k, __half* cache_v, int64_t tokens, int64_t embed,
    float q_scale, int64_t row_quads, long long capacity) {
  const long long row = position[0];
  const int quads_per_row = static_cast<int>(embed / 4);
  const int64_t quads = tokens * quads_per_row;
  const int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;
  const F16x4* src = reinterpret_cast<const F16x4*>(qkv);
  F16x4* dst_q = reinterpret_cast<F16x4*>(q);
  F16x4* dst_k = reinterpret_cast<F16x4*>(k);
  F16x4* dst_v = reinterpret_cast<F16x4*>(v);
  F16x4* cache_qk = reinterpret_cast<F16x4*>(cache_k);
  F16x4* cache_qv = reinterpret_cast<F16x4*>(cache_v);
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < quads; i += stride) {
    const int64_t t = i / quads_per_row;
    const int c = static_cast<int>(i % quads_per_row);
    const int64_t base = t * 3 * quads_per_row + c;
    const F16x4 qv = scale_half4(src[base], q_scale);
    const F16x4 kv = src[base + quads_per_row];
    const F16x4 vv = src[base + 2 * quads_per_row];
    dst_q[i] = qv;
    dst_k[i] = kv;
    dst_v[i] = vv;
    if (row >= 0 && tokens <= capacity && row <= capacity - tokens) {
      const long long dst = row * row_quads + t * quads_per_row + c;
      cache_qk[dst] = kv;
      cache_qv[dst] = vv;
    }
  }
}

__global__ void add_clamp_kernel_v4(const __half* a, const __half* b,
                                    __half* out, int64_t quads) {
  const int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;
  const F16x4* src_a = reinterpret_cast<const F16x4*>(a);
  const F16x4* src_b = reinterpret_cast<const F16x4*>(b);
  F16x4* dst = reinterpret_cast<F16x4*>(out);
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < quads; i += stride) {
    const F16x4 x = src_a[i];
    const F16x4 y = src_b[i];
    const float2 low = __half22float2(x.low);
    const float2 high = __half22float2(x.high);
    const float2 low_b = __half22float2(y.low);
    const float2 high_b = __half22float2(y.high);
    dst[i] = F16x4{
        __floats2half2_rn(fminf(fmaxf(low.x + low_b.x, -kAddClamp), kAddClamp),
                          fminf(fmaxf(low.y + low_b.y, -kAddClamp), kAddClamp)),
        __floats2half2_rn(
            fminf(fmaxf(high.x + high_b.x, -kAddClamp), kAddClamp),
            fminf(fmaxf(high.y + high_b.y, -kAddClamp), kAddClamp))};
  }
}

__global__ void scale_kernel_v4(__half* x, float scale, int64_t quads) {
  const int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;
  F16x4* data = reinterpret_cast<F16x4*>(x);
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < quads; i += stride) {
    data[i] = scale_half4(data[i], scale);
  }
}

// hidden = clamp(a + b); normalized = LayerNorm(hidden). The clamped sum is
// staged in shared memory so the two reduction passes and the output pass all
// read the same rounded F16 values the two-launch sequence would have read
// back from `hidden`.
__global__ void add_layer_norm_kernel(const __half* a, const __half* b,
                                      const __half* weight, const __half* bias,
                                      __half* hidden, __half* normalized,
                                      int64_t rows, int64_t cols, float eps) {
  extern __shared__ __half row_values[];
  __shared__ float scratch[32];
  const int64_t row = blockIdx.x;
  if (row >= rows) return;
  const int64_t base = row * cols;
  float sum = 0.0f;
  for (int64_t col = threadIdx.x; col < cols; col += blockDim.x) {
    const float value =
        __half2float(a[base + col]) + __half2float(b[base + col]);
    const __half rounded =
        __float2half(fminf(fmaxf(value, -kAddClamp), kAddClamp));
    row_values[col] = rounded;
    hidden[base + col] = rounded;
    sum += __half2float(rounded);
  }
  const float mean = whisper_block_sum(sum, scratch) / cols;
  float variance_sum = 0.0f;
  for (int64_t col = threadIdx.x; col < cols; col += blockDim.x) {
    const float centered = __half2float(row_values[col]) - mean;
    variance_sum += centered * centered;
  }
  __syncthreads();
  const float inverse_std =
      rsqrtf(whisper_block_sum(variance_sum, scratch) / cols + eps);
  for (int64_t col = threadIdx.x; col < cols; col += blockDim.x) {
    normalized[base + col] = __float2half(
        (__half2float(row_values[col]) - mean) * inverse_std *
            __half2float(weight[col]) +
        __half2float(bias[col]));
  }
}

// Vector forms of the two layer-norm passes: one 16-byte window (eight F16
// values) per thread per pass. Every element goes through the same float
// expression and F16 round-trip as the scalar kernel; only the order in which
// a thread's partial sums enter the block reduction changes.
__device__ __forceinline__ uint4 pack_half8(const __half2 halves[4]) {
  uint4 packed;
  __half2* out = reinterpret_cast<__half2*>(&packed);
#pragma unroll
  for (int j = 0; j < 4; ++j) out[j] = halves[j];
  return packed;
}

__device__ __forceinline__ void unpack_half8(uint4 packed, __half2 halves[4]) {
  const __half2* in = reinterpret_cast<const __half2*>(&packed);
#pragma unroll
  for (int j = 0; j < 4; ++j) halves[j] = in[j];
}

__global__ void add_layer_norm_kernel_v8(const __half* a, const __half* b,
                                         const __half* weight,
                                         const __half* bias, __half* hidden,
                                         __half* normalized, int64_t rows,
                                         int64_t cols, float eps) {
  extern __shared__ uint4 row_values_storage[];
  __half* row_values = reinterpret_cast<__half*>(row_values_storage);
  __shared__ float scratch[32];
  const int64_t row = blockIdx.x;
  if (row >= rows) return;
  const int64_t base = row * cols;
  const int vecs = static_cast<int>(cols >> 3);
  float sum = 0.0f;
  for (int v = threadIdx.x; v < vecs; v += blockDim.x) {
    const int64_t offset = base + static_cast<int64_t>(v) * 8;
    __half2 ha[4];
    __half2 hb[4];
    unpack_half8(*reinterpret_cast<const uint4*>(a + offset), ha);
    unpack_half8(*reinterpret_cast<const uint4*>(b + offset), hb);
    __half2 rounded[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 fa = __half22float2(ha[j]);
      const float2 fb = __half22float2(hb[j]);
      rounded[j] = __floats2half2_rn(
          fminf(fmaxf(fa.x + fb.x, -kAddClamp), kAddClamp),
          fminf(fmaxf(fa.y + fb.y, -kAddClamp), kAddClamp));
      const float2 r = __half22float2(rounded[j]);
      sum += r.x;
      sum += r.y;
    }
    const uint4 packed = pack_half8(rounded);
    *reinterpret_cast<uint4*>(row_values + static_cast<int64_t>(v) * 8) =
        packed;
    *reinterpret_cast<uint4*>(hidden + offset) = packed;
  }
  const float mean = whisper_block_sum(sum, scratch) / cols;
  float variance_sum = 0.0f;
  for (int v = threadIdx.x; v < vecs; v += blockDim.x) {
    __half2 h[4];
    unpack_half8(
        *reinterpret_cast<const uint4*>(row_values + static_cast<int64_t>(v) * 8),
        h);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 f = __half22float2(h[j]);
      const float cx = f.x - mean;
      const float cy = f.y - mean;
      variance_sum += cx * cx;
      variance_sum += cy * cy;
    }
  }
  __syncthreads();
  const float inverse_std =
      rsqrtf(whisper_block_sum(variance_sum, scratch) / cols + eps);
  for (int v = threadIdx.x; v < vecs; v += blockDim.x) {
    const int64_t offset = base + static_cast<int64_t>(v) * 8;
    const int64_t param = static_cast<int64_t>(v) * 8;
    __half2 h[4];
    __half2 w[4];
    __half2 c[4];
    unpack_half8(*reinterpret_cast<const uint4*>(row_values + param), h);
    unpack_half8(*reinterpret_cast<const uint4*>(weight + param), w);
    unpack_half8(*reinterpret_cast<const uint4*>(bias + param), c);
    __half2 out[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 f = __half22float2(h[j]);
      const float2 fw = __half22float2(w[j]);
      const float2 fc = __half22float2(c[j]);
      out[j] = __floats2half2_rn(
          (f.x - mean) * inverse_std * fw.x + fc.x,
          (f.y - mean) * inverse_std * fw.y + fc.y);
    }
    *reinterpret_cast<uint4*>(normalized + offset) = pack_half8(out);
  }
}

constexpr int kGemvUnroll = 8;

// out[j] = sum_k w[k * n + j] * x[k] for one row of an F16 [kdim, n]
// row-major weight. Two output columns per thread through __half2, eight
// strides in flight per thread, F32 accumulation.
__global__ void gemv_kn_kernel(const __half* __restrict__ w,
                               const __half* __restrict__ x,
                               const __half* __restrict__ bias,
                               __half* __restrict__ out, int kdim, int n) {
  extern __shared__ __half shared_x[];
  for (int k = threadIdx.x; k < kdim; k += blockDim.x) shared_x[k] = x[k];
  __syncthreads();
  const int pair = blockIdx.x * blockDim.x + threadIdx.x;
  if (pair >= (n >> 1)) return;
  const int col = pair * 2;
  float2 acc = make_float2(0.0f, 0.0f);
  int k = 0;
  for (; k + kGemvUnroll <= kdim; k += kGemvUnroll) {
    __half2 values[kGemvUnroll];
#pragma unroll
    for (int i = 0; i < kGemvUnroll; ++i)
      values[i] = *reinterpret_cast<const __half2*>(
          w + static_cast<int64_t>(k + i) * n + col);
#pragma unroll
    for (int i = 0; i < kGemvUnroll; ++i) {
      const float2 f = __half22float2(values[i]);
      const float xv = __half2float(shared_x[k + i]);
      acc.x += f.x * xv;
      acc.y += f.y * xv;
    }
  }
  for (; k < kdim; ++k) {
    const float2 f = __half22float2(*reinterpret_cast<const __half2*>(
        w + static_cast<int64_t>(k) * n + col));
    const float xv = __half2float(shared_x[k]);
    acc.x += f.x * xv;
    acc.y += f.y * xv;
  }
  out[col] = __float2half(
      acc.x + (bias == nullptr ? 0.0f : __half2float(bias[col])));
  out[col + 1] = __float2half(
      acc.y + (bias == nullptr ? 0.0f : __half2float(bias[col + 1])));
}

// Same reduction, eight output columns per thread: four __half2 loads per
// stride step. The widen is what reaches the DRAM read wall; each column
// still accumulates k ascending in F32 over the same products, so this
// kernel and the shipped one agree bit for bit. The last window is clamped
// back to n - kGemvCols so every load stays inside the row; the clamped
// thread recomputes the columns the previous window already covered with the
// same k order, and both store identical values. One loop only: a second
// loop for the partial window is what used to spill this kernel to local
// memory.
constexpr int kGemvCols = 8;

__global__ void gemv_kn_wide_kernel(const __half* __restrict__ w,
                                    const __half* __restrict__ x,
                                    const __half* __restrict__ bias,
                                    __half* __restrict__ out, int kdim,
                                    int n) {
  extern __shared__ __half shared_x[];
  for (int k = threadIdx.x; k < kdim; k += blockDim.x) shared_x[k] = x[k];
  __syncthreads();
  const int oct = blockIdx.x * blockDim.x + threadIdx.x;
  const int raw = oct * kGemvCols;
  if (raw >= n) return;
  const int last = n - kGemvCols;
  const int col = raw < last ? raw : last;
  const int write_start = col < raw ? raw : col;
  float acc[kGemvCols];
#pragma unroll
  for (int j = 0; j < kGemvCols; ++j) acc[j] = 0.0f;
  int k = 0;
  for (; k + kGemvUnroll <= kdim; k += kGemvUnroll) {
    __half2 values[kGemvUnroll][kGemvCols / 2];
#pragma unroll
    for (int i = 0; i < kGemvUnroll; ++i)
#pragma unroll
      for (int j = 0; j < kGemvCols / 2; ++j)
        values[i][j] = *reinterpret_cast<const __half2*>(
            w + static_cast<int64_t>(k + i) * n + col + 2 * j);
#pragma unroll
    for (int i = 0; i < kGemvUnroll; ++i) {
      const float xv = __half2float(shared_x[k + i]);
#pragma unroll
      for (int j = 0; j < kGemvCols / 2; ++j) {
        const float2 f = __half22float2(values[i][j]);
        acc[2 * j] += f.x * xv;
        acc[2 * j + 1] += f.y * xv;
      }
    }
  }
  for (; k < kdim; ++k) {
    const float xv = __half2float(shared_x[k]);
#pragma unroll
    for (int j = 0; j < kGemvCols / 2; ++j) {
      const float2 f = __half22float2(*reinterpret_cast<const __half2*>(
          w + static_cast<int64_t>(k) * n + col + 2 * j));
      acc[2 * j] += f.x * xv;
      acc[2 * j + 1] += f.y * xv;
    }
  }
#pragma unroll
  for (int j = 0; j < kGemvCols; ++j) {
    const int out_col = col + j;
    if (out_col < write_start || out_col >= n) continue;
    out[out_col] = __float2half(
        acc[j] + (bias == nullptr ? 0.0f : __half2float(bias[out_col])));
  }
}

constexpr int kWarpCount = kThreads / 32;
constexpr int kGemvColsPerBlock = kGemvCols * kWarpCount;
constexpr int kGemvStaticSmemBytes =
    kWarpCount * kGemvColsPerBlock * static_cast<int>(sizeof(float));
constexpr int kGemvMaxK =
    (48 * 1024 - kGemvStaticSmemBytes) / static_cast<int>(sizeof(__half));
constexpr int kGemvSplitUnroll = 8;
constexpr int64_t kGemvSplitMaxN = 8192;

// M = 1 projection for the narrow decode shapes: one block owns eight
// eight-column windows and its warps split the k axis, so a 1280-column
// projection already runs twenty blocks instead of one. Each lane owns one
// __half2 of its window; the per-lane k order is ascending and the cross-warp
// sum is a fixed eight-term tree, so the result repeats bit for bit.
// Bias (optional) is added once per column after the reduction.
__global__ void gemv_kn_split_kernel(const __half* __restrict__ w,
                                     const __half* __restrict__ x,
                                     const __half* __restrict__ bias,
                                     __half* __restrict__ out, int kdim,
                                     int n) {
  extern __shared__ __half shared_x[];
  __shared__ float partial[kWarpCount * kGemvColsPerBlock];
  for (int k = threadIdx.x; k < kdim; k += blockDim.x) shared_x[k] = x[k];
  __syncthreads();
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int oct = lane >> 2;
  const int pair = lane & 3;
  const int raw = (blockIdx.x * kWarpCount + oct) * kGemvCols;
  const int last = n - kGemvCols;
  const int col = raw < last ? raw : last;
  float even = 0.0f;
  float odd = 0.0f;
  int k = warp;
  for (; k + (kGemvSplitUnroll - 1) * kWarpCount < kdim;
       k += kGemvSplitUnroll * kWarpCount) {
    __half2 values[kGemvSplitUnroll];
#pragma unroll
    for (int i = 0; i < kGemvSplitUnroll; ++i)
      values[i] = *reinterpret_cast<const __half2*>(
          w + static_cast<int64_t>(k + i * kWarpCount) * n + col + 2 * pair);
#pragma unroll
    for (int i = 0; i < kGemvSplitUnroll; ++i) {
      const float2 f = __half22float2(values[i]);
      const float xv = __half2float(shared_x[k + i * kWarpCount]);
      even += f.x * xv;
      odd += f.y * xv;
    }
  }
  for (; k < kdim; k += kWarpCount) {
    const float2 f = __half22float2(*reinterpret_cast<const __half2*>(
        w + static_cast<int64_t>(k) * n + col + 2 * pair));
    const float xv = __half2float(shared_x[k]);
    even += f.x * xv;
    odd += f.y * xv;
  }
  partial[warp * kGemvColsPerBlock + oct * kGemvCols + 2 * pair] = even;
  partial[warp * kGemvColsPerBlock + oct * kGemvCols + 2 * pair + 1] = odd;
  __syncthreads();
  if (threadIdx.x < kGemvColsPerBlock) {
    const int c = threadIdx.x;
    const int base = (blockIdx.x * kWarpCount + c / kGemvCols) * kGemvCols;
    if (base >= n) return;
    const int out_col = base < last ? base : last;
    const int index = out_col + c % kGemvCols;
    if (out_col < base && index < base) return;
    if (index >= n) return;
    float sum = partial[c];
#pragma unroll
    for (int wi = 1; wi < kWarpCount; ++wi)
      sum += partial[wi * kGemvColsPerBlock + c];
    out[index] =
        __float2half(sum + (bias == nullptr ? 0.0f : __half2float(bias[index])));
  }
}

/* the two decode embedding gathers and their clamp-add in one launch.
 * Element-wise identical to gather_f16_kernel(table), gather_f16_kernel(
 * positions) and add_clamp_kernel(_v4): an out-of-range row index still
 * contributes zeros and every element goes through the same float expression
 * and F16 round-trip. */
__global__ void embed_add_kernel_v4(const __half* table, const int* ids,
                                    const __half* positions,
                                    const int32_t* pos_ids, __half* out,
                                    int64_t quads, int64_t quads_per_row,
                                    int64_t vocab, int64_t position_rows) {
  const int64_t stride =
      static_cast<int64_t>(gridDim.x) * static_cast<int64_t>(blockDim.x);
  const F16x4* table4 = reinterpret_cast<const F16x4*>(table);
  const F16x4* pos4 = reinterpret_cast<const F16x4*>(positions);
  F16x4* dst = reinterpret_cast<F16x4*>(out);
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < quads; i += stride) {
    const int64_t row = i / quads_per_row;
    const int64_t col = i % quads_per_row;
    const int id = ids[row];
    const int32_t pos = pos_ids[row];
    F16x4 x{__float2half2_rn(0.0f), __float2half2_rn(0.0f)};
    F16x4 y{__float2half2_rn(0.0f), __float2half2_rn(0.0f)};
    if (id >= 0 && id < vocab) {
      x = table4[static_cast<int64_t>(id) * quads_per_row + col];
    }
    if (pos >= 0 && pos < position_rows) {
      y = pos4[static_cast<int64_t>(pos) * quads_per_row + col];
    }
    const float2 low = __half22float2(x.low);
    const float2 high = __half22float2(x.high);
    const float2 low_b = __half22float2(y.low);
    const float2 high_b = __half22float2(y.high);
    dst[i] = F16x4{
        __floats2half2_rn(fminf(fmaxf(low.x + low_b.x, -kAddClamp), kAddClamp),
                          fminf(fmaxf(low.y + low_b.y, -kAddClamp), kAddClamp)),
        __floats2half2_rn(
            fminf(fmaxf(high.x + high_b.x, -kAddClamp), kAddClamp),
            fminf(fmaxf(high.y + high_b.y, -kAddClamp), kAddClamp))};
  }
}

/* embedding gather + clamp-add + the first layer's LayerNorm in one
 * launch. The normalization repeats the generic layer-norm kernel used by
 * ops::layer_norm (scalar stride mapping, one block of 256 threads, the same
 * three passes and whisper_block_sum reduction), so the output is the same
 * F16 row the two-launch sequence produces: hidden[col] = f16(clamp(a + b))
 * with a = table[ids[0], col] and b = positions[pos_ids[0], col] (an
 * out-of-range row reads as zeros), then LayerNorm(hidden). */
__global__ void embed_add_layer_norm_kernel(
    const __half* table, const int* ids, const __half* positions,
    const int32_t* pos_ids, const __half* weight, const __half* bias,
    __half* hidden, __half* normalized, int64_t cols, int64_t vocab,
    int64_t position_rows, float eps) {
  extern __shared__ __half row_values[];
  __shared__ float scratch[32];
  const int id = ids[0];
  const int32_t pos = pos_ids[0];
  const bool id_ok = id >= 0 && id < vocab;
  const bool pos_ok = pos >= 0 && pos < position_rows;
  const int64_t table_base = id_ok ? static_cast<int64_t>(id) * cols : 0;
  const int64_t pos_base = pos_ok ? static_cast<int64_t>(pos) * cols : 0;
  float sum = 0.0f;
  for (int col = threadIdx.x; col < cols; col += blockDim.x) {
    const float a = id_ok ? __half2float(table[table_base + col]) : 0.0f;
    const float b = pos_ok ? __half2float(positions[pos_base + col]) : 0.0f;
    const __half h = __float2half(fminf(fmaxf(a + b, -kAddClamp), kAddClamp));
    row_values[col] = h;
    hidden[col] = h;
    sum += __half2float(h);
  }
  const float mean = whisper_block_sum(sum, scratch) / cols;
  float variance_sum = 0.0f;
  for (int col = threadIdx.x; col < cols; col += blockDim.x) {
    const float centered = __half2float(row_values[col]) - mean;
    variance_sum += centered * centered;
  }
  __syncthreads();
  const float inverse_std =
      rsqrtf(whisper_block_sum(variance_sum, scratch) / cols + eps);
  for (int col = threadIdx.x; col < cols; col += blockDim.x) {
    normalized[col] = __float2half(
        (__half2float(row_values[col]) - mean) * inverse_std *
            __half2float(weight[col]) +
        __half2float(bias[col]));
  }
}

/* bias-add, greedy argmax and the decode advance step in one launch.
 * The masked value, scan order, tie rule and block reduction repeat
 * add_clamp_kernel(_v4) + argmax_f16_kernel; lane 0 writes the token, then
 * runs decode_advance_kernel's body unchanged. */
constexpr int kMaxDecodedTokens = APXINF_WHISPER_MAX_TARGET_POSITIONS;

/* Same layout as decode_advance.cu's control block, from one definition. */
using DecodeCtrlWords = apxinf_whisper_decode_ctrl_t;

__global__ void argmax_advance_kernel(const __half* logits,
                                      const __half* bias, int* index,
                                      int64_t count,
                                      cudaGraphConditionalHandle handle,
                                      int32_t* __restrict__ pos_ids,
                                      int32_t* const* __restrict__ ordered,
                                      int32_t layers,
                                      DecodeCtrlWords* __restrict__ ctrl,
                                      int32_t eos) {
  __shared__ float best_value[32];
  __shared__ int best_index[32];
  float local_value = -INFINITY;
  int local_index = INT_MAX;
  for (int64_t i = threadIdx.x; i < count; i += blockDim.x) {
    const float value = __half2float(__float2half(
        fminf(fmaxf(__half2float(logits[i]) + __half2float(bias[i]),
                    -kAddClamp),
              kAddClamp)));
    const int candidate = static_cast<int>(i);
    if (value > local_value ||
        (value == local_value && candidate < local_index)) {
      local_value = value;
      local_index = candidate;
    }
  }
  for (int offset = 16; offset > 0; offset >>= 1) {
    const float other_value = __shfl_down_sync(0xFFFFFFFFu, local_value, offset);
    const int other_index = __shfl_down_sync(0xFFFFFFFFu, local_index, offset);
    if (other_value > local_value ||
        (other_value == local_value && other_index < local_index)) {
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
  if (threadIdx.x != 0) return;
  const int warps = (static_cast<int>(blockDim.x) + 31) / 32;
  float value = best_value[0];
  int chosen = best_index[0];
  for (int i = 1; i < warps; ++i) {
    if (best_value[i] > value ||
        (best_value[i] == value && best_index[i] < chosen)) {
      value = best_value[i];
      chosen = best_index[i];
    }
  }
  *index = chosen;
  if (ctrl->stop || ctrl->limit <= 0 || ctrl->count < 0) {
    if (handle != 0) {
      __threadfence_system();
      cudaGraphSetConditional(handle, 0u);
    }
    return;
  }
  const int32_t token = chosen;
  int32_t run_count = ctrl->count;
  if (run_count >= 0 && run_count < kMaxDecodedTokens) ctrl->tokens[run_count] = token;
  run_count += 1;
  ctrl->count = run_count;
  const int32_t position = ctrl->start_position + run_count - 1;
  pos_ids[0] = position + 1;
  const int32_t valid = position + 2;
  for (int32_t layer = 0; layer < layers; ++layer) {
    int32_t* words = ordered[layer];
    words[0] = valid;
    words[1] = position + 1;
  }
  const bool stop = token == eos || run_count >= ctrl->limit;
  ctrl->stop = stop ? 1 : 0;
  __threadfence_system();
  if (handle != 0) cudaGraphSetConditional(handle, stop ? 0u : 1u);
}

}  // namespace apxinf::whisper_stages::kernels
