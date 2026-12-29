// PI0.5 on Iluvatar CoreX. Use cuinfer FMHA directly for supported dense shapes.
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#ifdef APXINF_ILUVATAR_CUINFER
#include <ixinfer.h>
#endif
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

namespace {
using bf16 = __nv_bfloat16;
constexpr int kDTypeBF16 = 1;
constexpr int kInvalidArgument = 200000;
constexpr int kInfer = 300000;
constexpr int kElementwiseBlock = 256;
constexpr int kReduceBlock = 256;
constexpr int kAttentionBlock = 128;

__device__ __forceinline__ float bf16_to_f32(bf16 x) { return __bfloat162float(x); }
__device__ __forceinline__ bf16 f32_to_bf16(float x) { return __float2bfloat16_rn(x); }
__device__ __forceinline__ float ld(const bf16* p, int64_t i) { return bf16_to_f32(p[i]); }

__device__ __forceinline__ int64_t global_index() {
  return static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
}

__device__ __forceinline__ int64_t grid_stride() {
  return static_cast<int64_t>(gridDim.x) * blockDim.x;
}

// Sum `value` over the block. `scratch` holds blockDim.x floats; blockDim.x is
// a power of two. Every thread gets the total. The trailing barrier makes the
// scratch buffer safe to reuse by the next call.
__device__ __forceinline__ float block_sum(float value, float* scratch) {
  scratch[threadIdx.x] = value;
  __syncthreads();
  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) scratch[threadIdx.x] += scratch[threadIdx.x + stride];
    __syncthreads();
  }
  const float total = scratch[0];
  __syncthreads();
  return total;
}

unsigned elementwise_grid(int64_t count) {
  const int64_t blocks = 1 + (count - 1) / kElementwiseBlock;
  return static_cast<unsigned>(blocks < 65535 ? blocks : 65535);
}

inline int last_launch_status() { return static_cast<int>(cudaGetLastError()); }

inline cudaStream_t as_stream(void* stream) { return static_cast<cudaStream_t>(stream); }
const bf16* in(const void* p) { return static_cast<const bf16*>(p); }
bf16* out(void* p) { return static_cast<bf16*>(p); }

bool valid_rows(int64_t rows, int64_t cols) {
  return rows > 0 && rows <= INT32_MAX && cols > 0 && cols <= INT32_MAX;
}

#ifdef APXINF_ILUVATAR_CUINFER
bool cuinfer_attention_enabled() {
  static const bool enabled = []() {
    const char* env = getenv("APXINF_ILUVATAR_ATTENTION");
    return env == nullptr || strcmp(env, "apxinf") != 0;
  }();
  return enabled;
}

struct ScopedInferDesc {
  cuinferTensorDescriptor_t desc = nullptr;
  ~ScopedInferDesc() {
    if (desc != nullptr) cuinferDestroyTensorDescriptor(desc);
  }
  cuinferStatus_t create() { return cuinferCreateTensorDescriptor(&desc); }
};
#endif

// PI0.5 uses LayerNorm in vision, RMSNorm in the prefix and adaptive
// RMSNorm in the action expert. Residuals are rounded to BF16 before
// normalization. For adaptive RMSNorm, "weight" contains [scale, shift].
enum Norm { Layer, Rms, Adaptive };
__global__ void norm_kernel(Norm kind, const bf16* x, const bf16* weight, const bf16* norm_bias,
                            bf16* y, int cols, float eps, const bf16* residual, const bf16* bias,
                            const bf16* gate_style, bf16* hidden) {
  __shared__ float scratch[kReduceBlock];
  const int64_t base = static_cast<int64_t>(blockIdx.x) * cols;
  float sum = 0.0f;
  for (int64_t c = threadIdx.x; c < cols; c += blockDim.x) {
    float v = ld(x, base + c);
    if (residual) {
      if (gate_style) v *= ld(gate_style, 2LL * cols + c);
      v += ld(residual, base + c);
      if (bias) v += ld(bias, c);
      const bf16 rounded = f32_to_bf16(v);
      hidden[base + c] = rounded;
      v = bf16_to_f32(rounded);
    }
    sum += kind == Layer ? v : v * v;
  }
  const bf16* values = residual ? hidden : x;
  float mean = 0.0f;
  if (kind == Layer) {
    mean = block_sum(sum, scratch) / cols;
    sum = 0.0f;
    for (int64_t c = threadIdx.x; c < cols; c += blockDim.x) {
      const float centered = ld(values, base + c) - mean;
      sum += centered * centered;
    }
  }
  const float inv = rsqrtf(block_sum(sum, scratch) / cols + eps);
  for (int64_t c = threadIdx.x; c < cols; c += blockDim.x) {
    float v = (ld(values, base + c) - mean) * inv;
    if (kind == Adaptive) {
      v = v * (1.0f + ld(weight, c)) + ld(weight, cols + c);
    } else {
      v *= ld(weight, c);
      if (norm_bias) v += ld(norm_bias, c);
    }
    y[base + c] = f32_to_bf16(v);
  }
}

// hidden = projection + residual (+ bias), rounded once. Elementwise.
__global__ void bias_residual_kernel(const bf16* projection, const bf16* bias, const bf16* residual,
                                     bf16* hidden, int64_t count, int cols) {
  for (int64_t i = global_index(); i < count; i += grid_stride()) {
    float v = ld(projection, i) + ld(residual, i);
    if (bias != nullptr) v += ld(bias, i % cols);
    hidden[i] = f32_to_bf16(v);
  }
}

constexpr int kActivationNone = 0;
constexpr int kActivationGeluTanh = 1;
constexpr int kActivationSilu = 2;

__device__ __forceinline__ float gelu_tanh(float v) {
  constexpr float kAlpha = 0.7978845608028654f;  // sqrt(2 / pi)
  return 0.5f * v * (1.0f + tanhf(kAlpha * (v + 0.044715f * v * v * v)));
}

__device__ __forceinline__ float activate(float v, int activation) {
  if (activation == kActivationGeluTanh) return gelu_tanh(v);
  if (activation == kActivationSilu) return v / (1.0f + expf(-v));
  return v;
}

// y = activation(x + bias), the bias per column and optional.
__global__ void bias_activation_kernel(const bf16* x, const bf16* bias, bf16* y, int64_t count,
                                       int cols, int activation) {
  for (int64_t i = global_index(); i < count; i += grid_stride()) {
    float v = ld(x, i);
    if (bias != nullptr) v += ld(bias, i % cols);
    y[i] = f32_to_bf16(activate(v, activation));
  }
}

// gate_up is [rows, 2 * inner], gate half first: y = gelu_tanh(gate) * up.
__global__ void geglu_kernel(const bf16* gate_up, bf16* y, int64_t rows, int inner) {
  const int64_t count = rows * inner;
  for (int64_t i = global_index(); i < count; i += grid_stride()) {
    const int64_t row = i / inner;
    const int64_t col = i % inner;
    const bf16* r = gate_up + row * 2 * inner;
    y[i] = f32_to_bf16(gelu_tanh(ld(r, col)) * ld(r, inner + col));
  }
}

// One explicit-Euler flow step: y = state + dt * velocity.
__global__ void euler_update_kernel(const bf16* state, const bf16* velocity, bf16* y, int64_t count,
                                    float dt) {
  for (int64_t i = global_index(); i < count; i += grid_stride()) {
    y[i] = f32_to_bf16(ld(state, i) + dt * ld(velocity, i));
  }
}

// Out-of-range IDs produce zeros and never index past the embedding table.
__global__ void embedding_kernel(const bf16* table, const uint32_t* ids, bf16* y, int tokens,
                                 int width, uint32_t vocab, int scale_by_sqrt_width) {
  const int64_t count = static_cast<int64_t>(tokens) * width;
  const float normalizer = scale_by_sqrt_width ? sqrtf(static_cast<float>(width)) : 1.0f;
  for (int64_t i = global_index(); i < count; i += grid_stride()) {
    const int64_t token = i / width;
    const int64_t col = i % width;
    const uint32_t id = ids[token];
    y[i] = id < vocab ? f32_to_bf16(ld(table, static_cast<int64_t>(id) * width + col) * normalizer)
                      : f32_to_bf16(0.0f);
  }
}

// Vision patch-embedding epilogue: y = projection + position (+ bias), with
// `position` [tokens_per_view, cols] repeating across views.
__global__ void position_kernel(const bf16* projection, const bf16* bias, const bf16* position,
                                bf16* y, int64_t count, int cols, int tokens_per_view) {
  for (int64_t i = global_index(); i < count; i += grid_stride()) {
    const int64_t col = i % cols;
    const int64_t token = (i / cols) % tokens_per_view;
    float v = ld(projection, i) + ld(position, token * cols + col);
    if (bias != nullptr) v += ld(bias, col);
    y[i] = f32_to_bf16(v);
  }
}

// RGB u8 images to flattened patches [views * patches_per_view, 3 * p * p],
// channel-major inside a patch, mapping [0, 255] to [-1, 1].
__global__ void rgb_to_patches_kernel(const uint8_t* images, bf16* patches, int views,
                                      int image_size, int patch_size, int nhwc) {
  const int per_side = image_size / patch_size;
  const int per_view = per_side * per_side;
  const int area = patch_size * patch_size;
  const int width = 3 * area;
  const int64_t count = static_cast<int64_t>(views) * per_view * width;
  for (int64_t o = global_index(); o < count; o += grid_stride()) {
    const int element = static_cast<int>(o % width);
    const int patch = static_cast<int>(o / width);
    const int view = patch / per_view;
    const int in_view = patch - view * per_view;
    const int py = in_view / per_side;
    const int px = in_view - py * per_side;
    const int channel = element / area;
    const int pixel = element - channel * area;
    const int y = py * patch_size + pixel / patch_size;
    const int x = px * patch_size + pixel % patch_size;
    const int64_t source =
        nhwc ? ((static_cast<int64_t>(view) * image_size + y) * image_size + x) * 3 + channel
             : ((static_cast<int64_t>(view) * 3 + channel) * image_size + y) * image_size + x;
    patches[o] = f32_to_bf16((static_cast<float>(images[source]) / 255.0f) * 2.0f - 1.0f);
  }
}

// Split a packed [tokens, (q_heads + 2 kv_heads) * head_dim] projection, add
// the optional bias, rotate Q and K (half-split pairs, frequency
// theta^(-pair / half_dim), position = position_offset + token) and copy V.
// K and V land at row `kv_row_offset + token` of [rows, kv_heads, head_dim]
// buffers, so the same kernel fills a fresh prefix cache or appends to one.
__global__ void split_qkv_rope_kernel(const bf16* qkv, const bf16* bias, bf16* q, bf16* k, bf16* v,
                                      int q_heads, int kv_heads, int head_dim, float theta,
                                      int position_offset, int kv_row_offset) {
  const int token = blockIdx.x;
  const int head = blockIdx.y;
  const int half_dim = head_dim / 2;
  const int64_t q_width = static_cast<int64_t>(q_heads) * head_dim;
  const int64_t kv_width = static_cast<int64_t>(kv_heads) * head_dim;
  const int64_t row = static_cast<int64_t>(token) * (q_width + 2 * kv_width);
  const int position = position_offset + token;
  int64_t column;
  bf16* destination;
  bool rotate = true;
  if (head < q_heads) {
    column = static_cast<int64_t>(head) * head_dim;
    destination = q + (static_cast<int64_t>(token) * q_heads + head) * head_dim;
  } else if (head < q_heads + kv_heads) {
    const int h = head - q_heads;
    column = q_width + static_cast<int64_t>(h) * head_dim;
    destination = k + (static_cast<int64_t>(kv_row_offset + token) * kv_heads + h) * head_dim;
  } else {
    const int h = head - q_heads - kv_heads;
    column = q_width + kv_width + static_cast<int64_t>(h) * head_dim;
    destination = v + (static_cast<int64_t>(kv_row_offset + token) * kv_heads + h) * head_dim;
    rotate = false;
  }
  for (int pair = threadIdx.x; pair < half_dim; pair += blockDim.x) {
    float first = ld(qkv, row + column + pair);
    float second = ld(qkv, row + column + half_dim + pair);
    if (bias != nullptr) {
      first += ld(bias, column + pair);
      second += ld(bias, column + half_dim + pair);
    }
    if (rotate) {
      const float frequency = powf(theta, -static_cast<float>(pair) / half_dim);
      float sine, cosine;
      sincosf(position * frequency, &sine, &cosine);
      destination[pair] = f32_to_bf16(first * cosine - second * sine);
      destination[half_dim + pair] = f32_to_bf16(second * cosine + first * sine);
    } else {
      destination[pair] = f32_to_bf16(first);
      destination[half_dim + pair] = f32_to_bf16(second);
    }
  }
}

// Split a packed [tokens, 3 * width] projection with an optional bias and no
// rotation: the vision tower's MHA layout, where Q, K and V share one width.
__global__ void split_qkv_bias_kernel(const bf16* qkv, const bf16* bias, bf16* q, bf16* k, bf16* v,
                                      int width) {
  const int64_t token = blockIdx.x;
  const int64_t fused = 3LL * width;
  for (int64_t col = threadIdx.x; col < fused; col += blockDim.x) {
    float value = ld(qkv, token * fused + col);
    if (bias != nullptr) value += ld(bias, col);
    const int64_t base = token * width;
    if (col < width) {
      q[base + col] = f32_to_bf16(value);
    } else if (col < 2LL * width) {
      k[base + col - width] = f32_to_bf16(value);
    } else {
      v[base + col - 2LL * width] = f32_to_bf16(value);
    }
  }
}

// Portable fallback attention kernel for small test shapes, causal masks or
// shapes exceeding the cuinfer FMHA fast path.
__global__ void attention_kernel(const bf16* q, const bf16* k, const bf16* v, bf16* out,
                                 int q_tokens, int q_heads, int kv_heads, int head_dim,
                                 int kv_tokens, int64_t kv_batch_stride, int64_t kv_token_stride,
                                 int64_t q_token_stride, float scale, int query_start) {
  extern __shared__ float smem[];
  float* q_s = smem;
  float* acc = q_s + head_dim;
  float* p_s = acc + head_dim;
  float* red = p_s + blockDim.x;

  const int i = blockIdx.x;
  const int h = blockIdx.y;
  const int b = blockIdx.z;
  const int tid = threadIdx.x;
  const int tile = blockDim.x;
  const int64_t kv_base = static_cast<int64_t>(b) * kv_batch_stride +
                          static_cast<int64_t>(h / (q_heads / kv_heads)) * head_dim;
  const int64_t q_row = (static_cast<int64_t>(b) * q_tokens + i) * q_token_stride +
                        static_cast<int64_t>(h) * head_dim;
  const int64_t out_base = ((static_cast<int64_t>(b) * q_tokens + i) * q_heads + h) * head_dim;
  const int limit =
      query_start >= 0 && query_start < kv_tokens - i ? query_start + i + 1 : kv_tokens;

  for (int d = tid; d < head_dim; d += tile) {
    q_s[d] = bf16_to_f32(q[q_row + d]);
    acc[d] = 0.0f;
  }
  __syncthreads();

  float running_max = -INFINITY;
  float running_sum = 0.0f;
  for (int64_t t0 = 0; t0 < limit; t0 += tile) {
    const int64_t j = t0 + tid;
    float score = -INFINITY;
    if (j < limit) {
      const bf16* key = k + kv_base + j * kv_token_stride;
      float dot = 0.0f;
      for (int d = 0; d < head_dim; ++d) dot += q_s[d] * bf16_to_f32(key[d]);
      score = dot * scale;
    }

    red[tid] = score;
    __syncthreads();
    for (int stride = tile / 2; stride > 0; stride >>= 1) {
      if (tid < stride) red[tid] = fmaxf(red[tid], red[tid + stride]);
      __syncthreads();
    }
    const float tile_max = fmaxf(running_max, red[0]);
    __syncthreads();

    const float p = j < limit ? expf(score - tile_max) : 0.0f;
    p_s[tid] = p;
    const float correction = expf(running_max - tile_max);
    running_sum = running_sum * correction + block_sum(p, red);

    const int in_tile = static_cast<int>(limit - t0 < tile ? limit - t0 : tile);
    for (int d = tid; d < head_dim; d += tile) {
      float a = acc[d] * correction;
      for (int t = 0; t < in_tile; ++t) {
        a += p_s[t] * bf16_to_f32(v[kv_base + (t0 + t) * kv_token_stride + d]);
      }
      acc[d] = a;
    }
    running_max = tile_max;
    __syncthreads();
  }

  const float inverse_sum = 1.0f / running_sum;
  for (int d = tid; d < head_dim; d += tile) {
    out[out_base + d] = f32_to_bf16(acc[d] * inverse_sum);
  }
}

}  // namespace

extern "C" int apxinf_iluvatar_rms_norm(int dtype, const void* x, const void* weight, void* y,
                                        int64_t rows, int64_t cols, float eps, void* stream) {
  if (dtype != kDTypeBF16 || !valid_rows(rows, cols)) return kInvalidArgument;
  norm_kernel<<<static_cast<unsigned>(rows), kReduceBlock, 0, as_stream(stream)>>>(
      Rms, in(x), in(weight), nullptr, out(y), static_cast<int>(cols), eps, nullptr, nullptr,
      nullptr, nullptr);
  return last_launch_status();
}

extern "C" int apxinf_iluvatar_native_layer_norm(const void* x, const void* weight,
                                                 const void* bias, void* y, int64_t rows, int cols,
                                                 float eps, void* stream) {
  if (!valid_rows(rows, cols)) return kInvalidArgument;
  norm_kernel<<<static_cast<unsigned>(rows), kReduceBlock, 0, as_stream(stream)>>>(
      Layer, in(x), in(weight), in(bias), out(y), cols, eps, nullptr, nullptr, nullptr, nullptr);
  return last_launch_status();
}

extern "C" int apxinf_iluvatar_native_ada_rms_norm(const void* x, const void* style, void* y,
                                                   int64_t rows, int cols, float eps,
                                                   void* stream) {
  if (!valid_rows(rows, cols)) return kInvalidArgument;
  norm_kernel<<<static_cast<unsigned>(rows), kReduceBlock, 0, as_stream(stream)>>>(
      Adaptive, in(x), in(style), nullptr, out(y), cols, eps, nullptr, nullptr, nullptr, nullptr);
  return last_launch_status();
}

extern "C" int apxinf_iluvatar_native_bias_residual(const void* projection, const void* bias,
                                                    const void* residual, void* hidden,
                                                    int64_t rows, int cols, void* stream) {
  if (!valid_rows(rows, cols)) return kInvalidArgument;
  const int64_t count = rows * cols;
  bias_residual_kernel<<<elementwise_grid(count), kElementwiseBlock, 0, as_stream(stream)>>>(
      in(projection), in(bias), in(residual), out(hidden), count, cols);
  return last_launch_status();
}

extern "C" int apxinf_iluvatar_native_bias_residual_rms_norm(const void* projection,
                                                             const void* bias, const void* residual,
                                                             const void* weight, void* hidden,
                                                             void* normalized, int64_t rows,
                                                             int cols, float eps, void* stream) {
  if (!valid_rows(rows, cols)) return kInvalidArgument;
  norm_kernel<<<static_cast<unsigned>(rows), kReduceBlock, 0, as_stream(stream)>>>(
      Rms, in(projection), in(weight), nullptr, out(normalized), cols, eps, in(residual), in(bias),
      nullptr, out(hidden));
  return last_launch_status();
}

extern "C" int apxinf_iluvatar_native_bias_residual_layer_norm(
    const void* projection, const void* bias, const void* residual, const void* norm_weight,
    const void* norm_bias, void* hidden, void* normalized, int64_t rows, int cols, float eps,
    void* stream) {
  if (!valid_rows(rows, cols)) return kInvalidArgument;
  norm_kernel<<<static_cast<unsigned>(rows), kReduceBlock, 0, as_stream(stream)>>>(
      Layer, in(projection), in(norm_weight), in(norm_bias), out(normalized), cols, eps,
      in(residual), in(bias), nullptr, out(hidden));
  return last_launch_status();
}

extern "C" int apxinf_iluvatar_native_ada_gate_residual_rms_norm(
    const void* projection, const void* residual, const void* gate_style, const void* norm_style,
    void* hidden, void* normalized, int64_t rows, int cols, float eps, void* stream) {
  if (!valid_rows(rows, cols)) return kInvalidArgument;
  norm_kernel<<<static_cast<unsigned>(rows), kReduceBlock, 0, as_stream(stream)>>>(
      Adaptive, in(projection), in(norm_style), nullptr, out(normalized), cols, eps, in(residual),
      nullptr, in(gate_style), out(hidden));
  return last_launch_status();
}

extern "C" int apxinf_iluvatar_native_bias_activation(const void* x, const void* bias, void* y,
                                                      int64_t rows, int cols, int activation,
                                                      void* stream) {
  if (!valid_rows(rows, cols) || activation < kActivationNone || activation > kActivationSilu) {
    return kInvalidArgument;
  }
  const int64_t count = rows * cols;
  bias_activation_kernel<<<elementwise_grid(count), kElementwiseBlock, 0, as_stream(stream)>>>(
      in(x), in(bias), out(y), count, cols, activation);
  return last_launch_status();
}

extern "C" int apxinf_iluvatar_native_geglu(const void* gate_up, void* y, int64_t rows, int inner,
                                            void* stream) {
  if (!valid_rows(rows, inner)) return kInvalidArgument;
  geglu_kernel<<<elementwise_grid(rows * inner), kElementwiseBlock, 0, as_stream(stream)>>>(
      in(gate_up), out(y), rows, inner);
  return last_launch_status();
}

extern "C" int apxinf_iluvatar_native_euler_update(const void* state, const void* velocity, void* y,
                                                   int64_t count, float dt, void* stream) {
  if (count <= 0) return kInvalidArgument;
  euler_update_kernel<<<elementwise_grid(count), kElementwiseBlock, 0, as_stream(stream)>>>(
      in(state), in(velocity), out(y), count, dt);
  return last_launch_status();
}

extern "C" int apxinf_iluvatar_native_embedding(const void* table, const void* ids, void* y,
                                                int tokens, int width, uint32_t vocab,
                                                int scale_by_sqrt_width, void* stream) {
  if (tokens <= 0 || width <= 0 || vocab == 0) return kInvalidArgument;
  const int64_t count = static_cast<int64_t>(tokens) * width;
  embedding_kernel<<<elementwise_grid(count), kElementwiseBlock, 0, as_stream(stream)>>>(
      in(table), static_cast<const uint32_t*>(ids), out(y), tokens, width, vocab,
      scale_by_sqrt_width);
  return last_launch_status();
}

extern "C" int apxinf_iluvatar_native_add_position(const void* projection, const void* bias,
                                                   const void* position, void* y, int64_t rows,
                                                   int cols, int tokens_per_view, void* stream) {
  if (!valid_rows(rows, cols) || tokens_per_view <= 0 || rows % tokens_per_view != 0) {
    return kInvalidArgument;
  }
  const int64_t count = rows * cols;
  position_kernel<<<elementwise_grid(count), kElementwiseBlock, 0, as_stream(stream)>>>(
      in(projection), in(bias), in(position), out(y), count, cols, tokens_per_view);
  return last_launch_status();
}

extern "C" int apxinf_iluvatar_native_rgb_to_patches(const void* images, void* patches, int views,
                                                     int image_size, int patch_size, int nhwc,
                                                     void* stream) {
  if (views <= 0 || patch_size <= 0 || image_size <= 0 || image_size % patch_size != 0 ||
      static_cast<int64_t>(image_size) * image_size > INT32_MAX ||
      static_cast<int64_t>(patch_size) * patch_size > INT32_MAX / 3 ||
      static_cast<int64_t>(views) * (image_size / patch_size) * (image_size / patch_size) >
          INT32_MAX) {
    return kInvalidArgument;
  }
  const int64_t count = static_cast<int64_t>(views) * image_size * image_size * 3;
  rgb_to_patches_kernel<<<elementwise_grid(count), kElementwiseBlock, 0, as_stream(stream)>>>(
      static_cast<const uint8_t*>(images), out(patches), views, image_size, patch_size, nhwc);
  return last_launch_status();
}

extern "C" int apxinf_iluvatar_native_split_qkv_rope(const void* qkv, const void* bias, void* q,
                                                     void* k, void* v, int tokens, int q_heads,
                                                     int kv_heads, int head_dim, float theta,
                                                     int position_offset, int kv_row_offset,
                                                     void* stream) {
  if (tokens <= 0 || q_heads <= 0 || kv_heads <= 0 || head_dim <= 0 || head_dim % 2 != 0 ||
      position_offset < 0 || kv_row_offset < 0 || q_heads + 2LL * kv_heads > 65535 ||
      position_offset > INT32_MAX - tokens || kv_row_offset > INT32_MAX - tokens) {
    return kInvalidArgument;
  }
  split_qkv_rope_kernel<<<dim3(tokens, q_heads + 2 * kv_heads), kAttentionBlock, 0,
                          as_stream(stream)>>>(in(qkv), in(bias), out(q), out(k), out(v), q_heads,
                                               kv_heads, head_dim, theta, position_offset,
                                               kv_row_offset);
  return last_launch_status();
}

extern "C" int apxinf_iluvatar_native_split_qkv_bias(const void* qkv, const void* bias, void* q,
                                                     void* k, void* v, int tokens, int width,
                                                     void* stream) {
  if (tokens <= 0 || width <= 0) return kInvalidArgument;
  split_qkv_bias_kernel<<<tokens, kElementwiseBlock, 0, as_stream(stream)>>>(
      in(qkv), in(bias), out(q), out(k), out(v), width);
  return last_launch_status();
}

extern "C" int apxinf_iluvatar_native_attention(const void* q, const void* k, const void* v,
                                                void* out, void* lse, void* infer_handle,
                                                int batch, int q_tokens, int q_heads, int kv_heads,
                                                int head_dim, int kv_tokens,
                                                int64_t kv_batch_stride, int64_t kv_token_stride,
                                                int64_t q_token_stride, float scale,
                                                int query_start, void* stream) {
  if (batch <= 0 || q_tokens <= 0 || q_heads <= 0 || kv_heads <= 0 || q_heads % kv_heads != 0 ||
      head_dim <= 0 || kv_tokens <= 0 ||
      kv_token_stride < static_cast<int64_t>(kv_heads) * head_dim ||
      q_token_stride < static_cast<int64_t>(q_heads) * head_dim ||
      kv_batch_stride / kv_token_stride < kv_tokens || batch > 65535 || q_heads > 65535 ||
      query_start < -1 || query_start >= kv_tokens) {
    return kInvalidArgument;
  }
#ifdef APXINF_ILUVATAR_CUINFER
  const bool dense = (batch == 1 || kv_batch_stride == kv_tokens * kv_token_stride) &&
                     kv_token_stride == 1LL * kv_heads * head_dim &&
                     q_token_stride == 1LL * q_heads * head_dim;
  const bool vision = head_dim == 72 && q_heads == 16 && kv_heads == 16;
  const bool mqa = head_dim == 256 && q_heads == 8 && kv_heads == 1;
  if (cuinfer_attention_enabled() && infer_handle && lse && dense && query_start == -1 &&
      (vision || mqa)) {
    ScopedInferDesc qd, kd, vd, od, ld, md, ad;
    cuinferStatus_t st = qd.create();
    if (st == CUINFER_STATUS_SUCCESS) st = kd.create();
    if (st == CUINFER_STATUS_SUCCESS) st = vd.create();
    if (st == CUINFER_STATUS_SUCCESS) st = od.create();
    if (st == CUINFER_STATUS_SUCCESS) st = ld.create();
    if (st == CUINFER_STATUS_SUCCESS) st = md.create();
    if (st == CUINFER_STATUS_SUCCESS) st = ad.create();
    const int q_shape[4] = {batch, q_tokens, q_heads, head_dim};
    const int k_shape[4] = {batch, kv_tokens, kv_heads, head_dim};
    const int lse_shape[3] = {batch, q_heads, q_tokens};
    const int mask_shape[4] = {1, 1, 1, 1};
    const int alibi_shape[1] = {1};
    const size_t q_stride[4] = {static_cast<size_t>(q_tokens) * static_cast<size_t>(q_token_stride),
                                static_cast<size_t>(q_token_stride),
                                static_cast<size_t>(head_dim), 1};
    const size_t k_stride[4] = {static_cast<size_t>(kv_batch_stride),
                                static_cast<size_t>(kv_token_stride),
                                static_cast<size_t>(head_dim), 1};
    const size_t lse_stride[3] = {static_cast<size_t>(q_heads) * static_cast<size_t>(q_tokens),
                                  static_cast<size_t>(q_tokens), 1};
    const size_t mask_stride[4] = {1, 1, 1, 1};
    const size_t alibi_stride[1] = {1};
    if (st == CUINFER_STATUS_SUCCESS) {
      st = cuinferSetTensorNdDescriptorWithLargeStride(qd.desc, CUINFER_DATA_BFLOAT16, 4, q_shape,
                                                       q_stride);
    }
    if (st == CUINFER_STATUS_SUCCESS) {
      st = cuinferSetTensorNdDescriptorWithLargeStride(kd.desc, CUINFER_DATA_BFLOAT16, 4, k_shape,
                                                       k_stride);
    }
    if (st == CUINFER_STATUS_SUCCESS) {
      st = cuinferSetTensorNdDescriptorWithLargeStride(vd.desc, CUINFER_DATA_BFLOAT16, 4, k_shape,
                                                       k_stride);
    }
    if (st == CUINFER_STATUS_SUCCESS) {
      st = cuinferSetTensorNdDescriptorWithLargeStride(od.desc, CUINFER_DATA_BFLOAT16, 4, q_shape,
                                                       q_stride);
    }
    if (st == CUINFER_STATUS_SUCCESS) {
      st = cuinferSetTensorNdDescriptorWithLargeStride(ld.desc, CUINFER_DATA_FLOAT, 3, lse_shape,
                                                       lse_stride);
    }
    if (st == CUINFER_STATUS_SUCCESS) {
      st = cuinferSetTensorNdDescriptorWithLargeStride(md.desc, CUINFER_DATA_BOOL, 4, mask_shape,
                                                       mask_stride);
    }
    if (st == CUINFER_STATUS_SUCCESS) {
      st = cuinferSetTensorNdDescriptorWithLargeStride(ad.desc, CUINFER_DATA_FLOAT, 1, alibi_shape,
                                                       alibi_stride);
    }
    if (st == CUINFER_STATUS_SUCCESS) {
      st = cuinferFmhaFwdFp16UnpadEQLenFuncV2(static_cast<cuinferHandle_t>(infer_handle), qd.desc,
                                              q, kd.desc, k, vd.desc, v, ad.desc, nullptr, md.desc,
                                              nullptr, CUINFER_FATTN_ALIBI_MODE_NONE, -1, -1, scale,
                                              0.0f, false, od.desc, out, ld.desc, lse);
    }
    return st == CUINFER_STATUS_SUCCESS ? last_launch_status() : kInfer + static_cast<int>(st);
  }
#else
  (void)infer_handle;
#endif
  const size_t shared =
      (2 * static_cast<size_t>(head_dim) + 2 * static_cast<size_t>(kAttentionBlock)) *
      sizeof(float);
  attention_kernel<<<dim3(q_tokens, q_heads, batch), kAttentionBlock, shared, as_stream(stream)>>>(
      static_cast<const bf16*>(q), static_cast<const bf16*>(k), static_cast<const bf16*>(v),
      static_cast<bf16*>(out), q_tokens, q_heads, kv_heads, head_dim, kv_tokens, kv_batch_stride,
      kv_token_stride, q_token_stride, scale, query_start);
  return last_launch_status();
}
