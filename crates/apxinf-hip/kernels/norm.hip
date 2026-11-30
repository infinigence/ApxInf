// Normalization operators for `apxinf_hip::native`: BF16 storage, F32 math.
//
// Each kernel is a port of the cuda-new kernel of the same name
// (`apxinf-cuda-new/native/kernels/custom/norm.cuh`), including where it
// rounds. The fused residual kernels round the residual sum to BF16, store it
// as `hidden`, and normalize the stored value rather than the F32 sum — the
// observable behaviour of two separate BF16 kernels, and what pi05 was
// validated against on CUDA.
//
// One block of kReduceBlock threads per row. Only the reduction order differs
// from CUDA (a shared-memory tree instead of warp shuffles), so results agree
// to within the rounding of an F32 sum, not bit for bit.

#include "common.h"

namespace {

using namespace apxinf_hip;
using bf16 = uint16_t;

__device__ __forceinline__ float ld(const bf16* p, int64_t i) { return bf16_to_f32(p[i]); }

__global__ void layer_norm_kernel(const bf16* x, const bf16* weight, const bf16* bias, bf16* y,
                                  int cols, float eps) {
  __shared__ float scratch[kReduceBlock];
  const int64_t base = static_cast<int64_t>(blockIdx.x) * cols;
  float sum = 0.0f;
  for (int c = threadIdx.x; c < cols; c += blockDim.x) sum += ld(x, base + c);
  const float mean = block_sum(sum, scratch) / cols;
  float centered_sum = 0.0f;
  for (int c = threadIdx.x; c < cols; c += blockDim.x) {
    const float centered = ld(x, base + c) - mean;
    centered_sum += centered * centered;
  }
  const float inverse_std = rsqrtf(block_sum(centered_sum, scratch) / cols + eps);
  for (int c = threadIdx.x; c < cols; c += blockDim.x) {
    y[base + c] =
        f32_to_bf16((ld(x, base + c) - mean) * inverse_std * ld(weight, c) + ld(bias, c));
  }
}

// GR00T's DiT conditioning: LayerNorm statistics with the per-call
// `[scale; shift]` modulation `ada_rms_norm` uses, i.e.
// `(x - mean) * rsqrt(var + eps) * (1 + scale) + shift`. The `1 +` offset and
// the single rounding at the store are cuda-new's
// (`native/kernels/norm/fixed_bf16.cuh: adaptive_layer_norm_bf16_kernel`).
__global__ void ada_layer_norm_kernel(const bf16* x, const bf16* style, bf16* y, int cols,
                                      float eps) {
  __shared__ float scratch[kReduceBlock];
  const int64_t base = static_cast<int64_t>(blockIdx.x) * cols;
  float sum = 0.0f;
  for (int c = threadIdx.x; c < cols; c += blockDim.x) sum += ld(x, base + c);
  const float mean = block_sum(sum, scratch) / cols;
  float centered_sum = 0.0f;
  for (int c = threadIdx.x; c < cols; c += blockDim.x) {
    const float centered = ld(x, base + c) - mean;
    centered_sum += centered * centered;
  }
  const float inverse_std = rsqrtf(block_sum(centered_sum, scratch) / cols + eps);
  for (int c = threadIdx.x; c < cols; c += blockDim.x) {
    const float normalized = (ld(x, base + c) - mean) * inverse_std;
    y[base + c] = f32_to_bf16(normalized * (1.0f + ld(style, c)) + ld(style, cols + c));
  }
}

// `style` is [2 * cols]: scale in [0, cols), shift in [cols, 2 * cols).
__global__ void ada_rms_norm_kernel(const bf16* x, const bf16* style, bf16* y, int cols,
                                    float eps) {
  __shared__ float scratch[kReduceBlock];
  const int64_t base = static_cast<int64_t>(blockIdx.x) * cols;
  float square_sum = 0.0f;
  for (int c = threadIdx.x; c < cols; c += blockDim.x) {
    const float v = ld(x, base + c);
    square_sum += v * v;
  }
  const float inverse_rms = rsqrtf(block_sum(square_sum, scratch) / cols + eps);
  for (int c = threadIdx.x; c < cols; c += blockDim.x) {
    const float normalized = ld(x, base + c) * inverse_rms;
    y[base + c] = f32_to_bf16(normalized * (1.0f + ld(style, c)) + ld(style, cols + c));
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

// Vectorized bias_residual: uint4, eight elements per thread over a flat
// index. The bias lookup's per-element int64 `i % cols` is hoisted to one
// modulo at entry plus an incremental wrap -- element i is 8*v, and with
// cols % 8 == 0, i % cols is 8*(v % (cols/8)) -- following
// bias_activation_vec_kernel. The per-element F32 math and its order are
// unchanged, so the output is bit-identical to the scalar kernel. Gated on
// count % 8 == 0, cols % 8 == 0 and 16-byte alignment; the scalar kernel
// stays as the fallback.
template <bool HAS_BIAS>
__global__ void bias_residual_vec_kernel(const bf16* projection, const bf16* bias,
                                         const bf16* residual, bf16* hidden, int64_t vcount,
                                         int cols8) {
  const int64_t step = grid_stride();
  const int64_t v0 = global_index();
  const uint4* pv = reinterpret_cast<const uint4*>(projection);
  const uint4* rv = reinterpret_cast<const uint4*>(residual);
  const uint4* bv = reinterpret_cast<const uint4*>(bias);
  uint4* hv = reinterpret_cast<uint4*>(hidden);
  int64_t c8 = HAS_BIAS ? (v0 % cols8) : 0;
  const int64_t step8 = HAS_BIAS ? (step % cols8) : 0;
  for (int64_t v = v0; v < vcount; v += step) {
    const uint4 pq = pv[v];
    const uint4 rq = rv[v];
    uint4 bq = uint4{0u, 0u, 0u, 0u};
    if constexpr (HAS_BIAS) bq = bv[c8];
    const uint32_t pw[4] = {pq.x, pq.y, pq.z, pq.w};
    const uint32_t rw[4] = {rq.x, rq.y, rq.z, rq.w};
    const uint32_t bw[4] = {bq.x, bq.y, bq.z, bq.w};
    uint32_t r[4] = {0u, 0u, 0u, 0u};
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int sh = (j & 1) * 16;
      float v = bf16_to_f32(static_cast<uint16_t>(pw[j >> 1] >> sh));
      v += bf16_to_f32(static_cast<uint16_t>(rw[j >> 1] >> sh));
      if constexpr (HAS_BIAS) v += bf16_to_f32(static_cast<uint16_t>(bw[j >> 1] >> sh));
      r[j >> 1] |= static_cast<uint32_t>(f32_to_bf16(v)) << sh;
    }
    hv[v] = uint4{r[0], r[1], r[2], r[3]};
    if constexpr (HAS_BIAS) {
      c8 += step8;
      if (c8 >= cols8) c8 -= cols8;
    }
  }
}

// hidden = round(projection + residual (+ bias)); normalized = rms(hidden) * weight.
__global__ void bias_residual_rms_norm_kernel(const bf16* projection, const bf16* bias,
                                              const bf16* residual, const bf16* weight,
                                              bf16* hidden, bf16* normalized, int cols,
                                              float eps) {
  __shared__ float scratch[kReduceBlock];
  const int64_t base = static_cast<int64_t>(blockIdx.x) * cols;
  float square_sum = 0.0f;
  for (int c = threadIdx.x; c < cols; c += blockDim.x) {
    float v = ld(projection, base + c) + ld(residual, base + c);
    if (bias != nullptr) v += ld(bias, c);
    const bf16 rounded = f32_to_bf16(v);
    hidden[base + c] = rounded;
    const float stored = bf16_to_f32(rounded);
    square_sum += stored * stored;
  }
  const float inverse_rms = rsqrtf(block_sum(square_sum, scratch) / cols + eps);
  for (int c = threadIdx.x; c < cols; c += blockDim.x) {
    normalized[base + c] = f32_to_bf16(ld(hidden, base + c) * inverse_rms * ld(weight, c));
  }
}

// hidden = round(projection + residual (+ bias)); normalized = layer_norm(hidden).
__global__ void bias_residual_layer_norm_kernel(const bf16* projection, const bf16* bias,
                                                const bf16* residual, const bf16* norm_weight,
                                                const bf16* norm_bias, bf16* hidden,
                                                bf16* normalized, int cols, float eps) {
  __shared__ float scratch[kReduceBlock];
  const int64_t base = static_cast<int64_t>(blockIdx.x) * cols;
  float sum = 0.0f;
  for (int c = threadIdx.x; c < cols; c += blockDim.x) {
    float v = ld(projection, base + c) + ld(residual, base + c);
    if (bias != nullptr) v += ld(bias, c);
    const bf16 rounded = f32_to_bf16(v);
    hidden[base + c] = rounded;
    sum += bf16_to_f32(rounded);
  }
  const float mean = block_sum(sum, scratch) / cols;
  float centered_sum = 0.0f;
  for (int c = threadIdx.x; c < cols; c += blockDim.x) {
    const float centered = ld(hidden, base + c) - mean;
    centered_sum += centered * centered;
  }
  const float inverse_std = rsqrtf(block_sum(centered_sum, scratch) / cols + eps);
  for (int c = threadIdx.x; c < cols; c += blockDim.x) {
    normalized[base + c] = f32_to_bf16((ld(hidden, base + c) - mean) * inverse_std *
                                           ld(norm_weight, c) +
                                       ld(norm_bias, c));
  }
}

// hidden = round(residual + projection * gate), the gate being the third
// segment of this layer's [3 * cols] `gate_style`; normalized is the adaptive
// RMS norm of hidden under the next layer's [2 * cols] `norm_style`.
// hidden = round(projection + residual (+ bias)); normalized is the adaptive
// LayerNorm of hidden under `style`.
//
// The pair this replaces spans a DiT block boundary: a block ends by writing
// `hidden`, and the next begins by normalizing it under its own modulation.
// Fusing them removes a launch and a round trip of `hidden` through memory --
// at 41 rows of 1536 the launch is the larger half, since 126 KB is half a
// microsecond of traffic against about 1.8 us of dispatch.
//
// `hidden` is still written, and written *before* it is read back for the
// statistics, because the separate path rounds it to BF16 there and the
// normalization consumes the rounded value. Computing the mean from the
// unrounded sum would be more accurate and would not match.
__global__ void bias_residual_ada_layer_norm_kernel(const bf16* projection, const bf16* bias,
                                                    const bf16* residual, const bf16* style,
                                                    bf16* hidden, bf16* normalized, int cols,
                                                    float eps) {
  __shared__ float scratch[kReduceBlock];
  const int64_t base = static_cast<int64_t>(blockIdx.x) * cols;
  float sum = 0.0f;
  for (int c = threadIdx.x; c < cols; c += blockDim.x) {
    float v = ld(projection, base + c) + ld(residual, base + c);
    if (bias != nullptr) v += ld(bias, c);
    const bf16 rounded = f32_to_bf16(v);
    hidden[base + c] = rounded;
    sum += bf16_to_f32(rounded);
  }
  const float mean = block_sum(sum, scratch) / cols;
  float centered_sum = 0.0f;
  for (int c = threadIdx.x; c < cols; c += blockDim.x) {
    const float centered = ld(hidden, base + c) - mean;
    centered_sum += centered * centered;
  }
  const float inverse_std = rsqrtf(block_sum(centered_sum, scratch) / cols + eps);
  for (int c = threadIdx.x; c < cols; c += blockDim.x) {
    const float v = (ld(hidden, base + c) - mean) * inverse_std;
    normalized[base + c] =
        f32_to_bf16(v * (1.0f + ld(style, c)) + ld(style, cols + c));
  }
}

__global__ void ada_gate_residual_rms_norm_kernel(const bf16* projection, const bf16* residual,
                                                  const bf16* gate_style, const bf16* norm_style,
                                                  bf16* hidden, bf16* normalized, int cols,
                                                  float eps) {
  __shared__ float scratch[kReduceBlock];
  const int64_t base = static_cast<int64_t>(blockIdx.x) * cols;
  float square_sum = 0.0f;
  for (int c = threadIdx.x; c < cols; c += blockDim.x) {
    const bf16 rounded =
        f32_to_bf16(ld(residual, base + c) + ld(projection, base + c) * ld(gate_style, 2 * cols + c));
    hidden[base + c] = rounded;
    const float stored = bf16_to_f32(rounded);
    square_sum += stored * stored;
  }
  const float inverse_rms = rsqrtf(block_sum(square_sum, scratch) / cols + eps);
  for (int c = threadIdx.x; c < cols; c += blockDim.x) {
    const float v = ld(hidden, base + c) * inverse_rms;
    normalized[base + c] =
        f32_to_bf16(v * (1.0f + ld(norm_style, c)) + ld(norm_style, cols + c));
  }
}

// ---------------------------------------------------------------------------
// Vectorized paths (2026-11-12). The scalar kernels above are instruction-
// bound on RDNA3: 2-byte loads and two or three passes over each row (probe
// `devlocal/gr00t-hip-port/perf/norm_register_probe.cpp`: 1.4-2.9x per kernel
// from this change). These variants load uint4 (8 bf16) with a contiguous
// 8-element-per-thread mapping, cache the row in registers, and scan it once.
// The block_sum tree is unchanged, but each partial now covers 8 contiguous
// elements instead of a strided set, so the F32 sums round slightly
// differently (measured 1-56 elements per million at 1 BF16 ulp). Gated on
// `cols % 8 == 0`, `cols <= 8192` (4 slices x 2048) and 16-byte alignment;
// everything else takes the scalar kernel above.
// ---------------------------------------------------------------------------

union V8 {
  uint4 raw;
  bf16 e[8];
};

__device__ __forceinline__ uint4 ld8(const bf16* p) { return *reinterpret_cast<const uint4*>(p); }
__device__ __forceinline__ void st8(bf16* p, uint4 v) { *reinterpret_cast<uint4*>(p) = v; }

// ceil(cols / 2048) when the vectorized path applies (cols a multiple of 8,
// at most 8192), else 0 -- the caller takes the scalar kernel.
int vec_slices(int cols) {
  if (cols % 8 != 0 || cols <= 0 || cols > 8192) return 0;
  return (cols + 2047) / 2048;
}

bool aligned16(std::initializer_list<const void*> ps) {
  for (const void* p : ps)
    if (p != nullptr && (reinterpret_cast<uintptr_t>(p) & 15u) != 0) return false;
  return true;
}

// `PAD` writes `y` with a row stride of `cols + 8` instead of `cols`, and each
// row carries one extra V8 after the normalized columns: 1.0 then seven zeros.
// That is the ones-row pad the qkv projection's K dimension consumes when its
// bias is folded into the weight (see `fuse_qkv_padded` in apxinf-model's
// hip_molmoact2 weights): the GEMM's last k-slice multiplies the pad row of
// the weight -- the bias -- by 1.0, so the product leaves the GEMM already
// biased and the separate bias pass over the [rows, qkv_width] output is gone.

// Specialized single-pass 320-thread (10-warp) kernel for cols == 2560 (text hidden_size).
// Eliminates the 75%-idle second slice of S=2/256-thread and uses warp-shuffle + 10-float LDS.
__global__ void __launch_bounds__(320) bias_residual_rms_norm_vec_320(
    const bf16* projection, const bf16* bias, const bf16* residual,
    const bf16* weight, bf16* hidden, bf16* normalized, int cols, float eps) {
  __shared__ float warp_sum[10];
  float cache[8];
  const int64_t base = static_cast<int64_t>(blockIdx.x) * cols;
  const int v0 = threadIdx.x * 8;
  V8 p, r, b, h;
  p.raw = ld8(projection + base + v0);
  r.raw = ld8(residual + base + v0);
  if (bias != nullptr) b.raw = ld8(bias + v0);
  float square_sum = 0.0f;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    float v = bf16_to_f32(p.e[j]) + bf16_to_f32(r.e[j]);
    if (bias != nullptr) v += bf16_to_f32(b.e[j]);
    h.e[j] = f32_to_bf16(v);
    const float c = bf16_to_f32(h.e[j]);
    cache[j] = c;
    square_sum += c * c;
  }
  st8(hidden + base + v0, h.raw);
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    square_sum += __shfl_xor_sync(0xffffffffffffffffull, square_sum, off);
  }
  if ((threadIdx.x & 31) == 0) warp_sum[threadIdx.x >> 5] = square_sum;
  __syncthreads();
  if (threadIdx.x < 32) {
    float tot = (threadIdx.x < 10) ? warp_sum[threadIdx.x] : 0.0f;
#pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
      tot += __shfl_xor_sync(0xffffffffffffffffull, tot, off);
    }
    if (threadIdx.x == 0) warp_sum[0] = rsqrtf(tot / cols + eps);
  }
  __syncthreads();
  const float inverse_rms = warp_sum[0];
  V8 w, o;
  w.raw = ld8(weight + v0);
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    o.e[j] = f32_to_bf16(cache[j] * inverse_rms * bf16_to_f32(w.e[j]));
  }
  st8(normalized + base + v0, o.raw);
}

template <int S, bool PAD = false>
__global__ void layer_norm_vec(const bf16* x, const bf16* weight, const bf16* bias, bf16* y,
                               int cols, float eps) {
  __shared__ float scratch[kReduceBlock];
  const int64_t base = static_cast<int64_t>(blockIdx.x) * cols;
  const int64_t ybase = static_cast<int64_t>(blockIdx.x) * (PAD ? cols + 8 : cols);
  float cache[S][8];
  float sum = 0.0f;
#pragma unroll
  for (int s = 0; s < S; ++s) {
    const int v0 = threadIdx.x * 8 + s * 2048;
    if (v0 < cols) {
      V8 raw;
      raw.raw = ld8(x + base + v0);
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const float v = bf16_to_f32(raw.e[j]);
        cache[s][j] = v;
        sum += v;
      }
    } else {
#pragma unroll
      for (int j = 0; j < 8; ++j) cache[s][j] = 0.0f;
    }
  }
  const float mean = block_sum(sum, scratch) / cols;
  float centered_sum = 0.0f;
#pragma unroll
  for (int s = 0; s < S; ++s) {
    if (threadIdx.x * 8 + s * 2048 < cols) {
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const float centered = cache[s][j] - mean;
        centered_sum += centered * centered;
      }
    }
  }
  const float inverse_std = rsqrtf(block_sum(centered_sum, scratch) / cols + eps);
#pragma unroll
  for (int s = 0; s < S; ++s) {
    const int v0 = threadIdx.x * 8 + s * 2048;
    if (v0 < cols) {
      V8 w, b, o;
      w.raw = ld8(weight + v0);
      if (bias != nullptr) b.raw = ld8(bias + v0);
#pragma unroll
      for (int j = 0; j < 8; ++j)
        o.e[j] = f32_to_bf16((cache[s][j] - mean) * inverse_std * bf16_to_f32(w.e[j]) +
                             (bias != nullptr ? bf16_to_f32(b.e[j]) : 0.0f));
      st8(y + ybase + v0, o.raw);
    }
  }
  if (PAD && threadIdx.x == 0) {
    // 0x3F80 is bf16 1.0; the other seven lanes stay zero.
    V8 pad;
    pad.raw = make_uint4(0x00003F80u, 0u, 0u, 0u);
    st8(y + ybase + cols, pad.raw);
  }
}

template <int S>
__global__ void ada_layer_norm_vec(const bf16* x, const bf16* style, bf16* y, int cols,
                                   float eps) {
  __shared__ float scratch[kReduceBlock];
  const int64_t base = static_cast<int64_t>(blockIdx.x) * cols;
  float cache[S][8];
  float sum = 0.0f;
#pragma unroll
  for (int s = 0; s < S; ++s) {
    const int v0 = threadIdx.x * 8 + s * 2048;
    if (v0 < cols) {
      V8 raw;
      raw.raw = ld8(x + base + v0);
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const float v = bf16_to_f32(raw.e[j]);
        cache[s][j] = v;
        sum += v;
      }
    } else {
#pragma unroll
      for (int j = 0; j < 8; ++j) cache[s][j] = 0.0f;
    }
  }
  const float mean = block_sum(sum, scratch) / cols;
  float centered_sum = 0.0f;
#pragma unroll
  for (int s = 0; s < S; ++s) {
    if (threadIdx.x * 8 + s * 2048 < cols) {
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const float centered = cache[s][j] - mean;
        centered_sum += centered * centered;
      }
    }
  }
  const float inverse_std = rsqrtf(block_sum(centered_sum, scratch) / cols + eps);
#pragma unroll
  for (int s = 0; s < S; ++s) {
    const int v0 = threadIdx.x * 8 + s * 2048;
    if (v0 < cols) {
      V8 sc, sh, o;
      sc.raw = ld8(style + v0);
      sh.raw = ld8(style + cols + v0);
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const float normalized = (cache[s][j] - mean) * inverse_std;
        o.e[j] = f32_to_bf16(normalized * (1.0f + bf16_to_f32(sc.e[j])) + bf16_to_f32(sh.e[j]));
      }
      st8(y + base + v0, o.raw);
    }
  }
}

template <int S>
__global__ void ada_rms_norm_vec(const bf16* x, const bf16* style, bf16* y, int cols,
                                 float eps) {
  __shared__ float scratch[kReduceBlock];
  const int64_t base = static_cast<int64_t>(blockIdx.x) * cols;
  float cache[S][8];
  float square_sum = 0.0f;
#pragma unroll
  for (int s = 0; s < S; ++s) {
    const int v0 = threadIdx.x * 8 + s * 2048;
    if (v0 < cols) {
      V8 raw;
      raw.raw = ld8(x + base + v0);
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const float v = bf16_to_f32(raw.e[j]);
        cache[s][j] = v;
        square_sum += v * v;
      }
    } else {
#pragma unroll
      for (int j = 0; j < 8; ++j) cache[s][j] = 0.0f;
    }
  }
  const float inverse_rms = rsqrtf(block_sum(square_sum, scratch) / cols + eps);
#pragma unroll
  for (int s = 0; s < S; ++s) {
    const int v0 = threadIdx.x * 8 + s * 2048;
    if (v0 < cols) {
      V8 sc, sh, o;
      sc.raw = ld8(style + v0);
      sh.raw = ld8(style + cols + v0);
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const float normalized = cache[s][j] * inverse_rms;
        o.e[j] = f32_to_bf16(normalized * (1.0f + bf16_to_f32(sc.e[j])) + bf16_to_f32(sh.e[j]));
      }
      st8(y + base + v0, o.raw);
    }
  }
}

// Shared pass 1 of the fused residual family: hidden = round(projection +
// residual (+ bias)), stored to `hidden` and cached (as the rounded value the
// norm consumes) in `cache`.
template <int S>
__device__ __forceinline__ void fused_store_hidden(const bf16* projection, const bf16* bias,
                                                   const bf16* residual, bf16* hidden,
                                                   int cols, float (&cache)[S][8]) {
  const int64_t base = static_cast<int64_t>(blockIdx.x) * cols;
#pragma unroll
  for (int s = 0; s < S; ++s) {
    const int v0 = threadIdx.x * 8 + s * 2048;
    if (v0 < cols) {
      V8 p, r, b, h;
      p.raw = ld8(projection + base + v0);
      r.raw = ld8(residual + base + v0);
      if (bias != nullptr) b.raw = ld8(bias + v0);
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        float v = bf16_to_f32(p.e[j]) + bf16_to_f32(r.e[j]);
        if (bias != nullptr) v += bf16_to_f32(b.e[j]);
        h.e[j] = f32_to_bf16(v);
        cache[s][j] = bf16_to_f32(h.e[j]);
      }
      st8(hidden + base + v0, h.raw);
    }
  }
}

template <int S>
__global__ void bias_residual_rms_norm_vec(const bf16* projection, const bf16* bias,
                                           const bf16* residual, const bf16* weight,
                                           bf16* hidden, bf16* normalized, int cols, float eps) {
  __shared__ float scratch[kReduceBlock];
  float cache[S][8];
  fused_store_hidden<S>(projection, bias, residual, hidden, cols, cache);
  float square_sum = 0.0f;
#pragma unroll
  for (int s = 0; s < S; ++s) {
    if (threadIdx.x * 8 + s * 2048 < cols) {
#pragma unroll
      for (int j = 0; j < 8; ++j) square_sum += cache[s][j] * cache[s][j];
    }
  }
  const float inverse_rms = rsqrtf(block_sum(square_sum, scratch) / cols + eps);
  const int64_t base = static_cast<int64_t>(blockIdx.x) * cols;
#pragma unroll
  for (int s = 0; s < S; ++s) {
    const int v0 = threadIdx.x * 8 + s * 2048;
    if (v0 < cols) {
      V8 w, o;
      w.raw = ld8(weight + v0);
#pragma unroll
      for (int j = 0; j < 8; ++j)
        o.e[j] = f32_to_bf16(cache[s][j] * inverse_rms * bf16_to_f32(w.e[j]));
      st8(normalized + base + v0, o.raw);
    }
  }
}

// Same `PAD` contract as `layer_norm_vec` above, on the `normalized` output:
// row stride `cols + 8` plus the ones-row V8, so the next block's qkv GEMM
// reads its A operand biased-bias-free straight from this kernel's output.
template <int S, bool PAD = false>
__global__ void bias_residual_layer_norm_vec(const bf16* projection, const bf16* bias,
                                             const bf16* residual, const bf16* norm_weight,
                                             const bf16* norm_bias, bf16* hidden, bf16* normalized,
                                             int cols, float eps) {
  __shared__ float scratch[kReduceBlock];
  float cache[S][8];
  fused_store_hidden<S>(projection, bias, residual, hidden, cols, cache);
  float sum = 0.0f;
#pragma unroll
  for (int s = 0; s < S; ++s) {
    if (threadIdx.x * 8 + s * 2048 < cols) {
#pragma unroll
      for (int j = 0; j < 8; ++j) sum += cache[s][j];
    }
  }
  const float mean = block_sum(sum, scratch) / cols;
  float centered_sum = 0.0f;
#pragma unroll
  for (int s = 0; s < S; ++s) {
    if (threadIdx.x * 8 + s * 2048 < cols) {
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const float centered = cache[s][j] - mean;
        centered_sum += centered * centered;
      }
    }
  }
  const float inverse_std = rsqrtf(block_sum(centered_sum, scratch) / cols + eps);
  const int64_t base = static_cast<int64_t>(blockIdx.x) * (PAD ? cols + 8 : cols);
#pragma unroll
  for (int s = 0; s < S; ++s) {
    const int v0 = threadIdx.x * 8 + s * 2048;
    if (v0 < cols) {
      V8 w, b, o;
      w.raw = ld8(norm_weight + v0);
      b.raw = ld8(norm_bias + v0);
#pragma unroll
      for (int j = 0; j < 8; ++j)
        o.e[j] = f32_to_bf16((cache[s][j] - mean) * inverse_std * bf16_to_f32(w.e[j]) +
                             bf16_to_f32(b.e[j]));
      st8(normalized + base + v0, o.raw);
    }
  }
  if (PAD && threadIdx.x == 0) {
    // 0x3F80 is bf16 1.0; the other seven lanes stay zero.
    V8 pad;
    pad.raw = make_uint4(0x00003F80u, 0u, 0u, 0u);
    st8(normalized + base + cols, pad.raw);
  }
}

template <int S, bool PAD = false>
__global__ void add_position_layer_norm_vec(const bf16* projection, const bf16* position,
                                            const bf16* norm_weight, const bf16* norm_bias,
                                            bf16* positioned, bf16* normalized, int cols,
                                            int tokens_per_view, float eps) {
  __shared__ float scratch[kReduceBlock];
  float cache[S][8];
  const int64_t row_base = static_cast<int64_t>(blockIdx.x) * cols;
  const int64_t pos_base = static_cast<int64_t>(blockIdx.x % tokens_per_view) * cols;
  float sum = 0.0f;
#pragma unroll
  for (int s = 0; s < S; ++s) {
    const int v0 = threadIdx.x * 8 + s * 2048;
    if (v0 < cols) {
      V8 p, pos, h;
      p.raw = ld8(projection + row_base + v0);
      pos.raw = ld8(position + pos_base + v0);
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const bf16 rounded = f32_to_bf16(bf16_to_f32(p.e[j]) + bf16_to_f32(pos.e[j]));
        h.e[j] = rounded;
        const float stored = bf16_to_f32(rounded);
        cache[s][j] = stored;
        sum += stored;
      }
      st8(positioned + row_base + v0, h.raw);
    } else {
#pragma unroll
      for (int j = 0; j < 8; ++j) cache[s][j] = 0.0f;
    }
  }
  const float mean = block_sum(sum, scratch) / cols;
  float centered_sum = 0.0f;
#pragma unroll
  for (int s = 0; s < S; ++s) {
    if (threadIdx.x * 8 + s * 2048 < cols) {
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const float centered = cache[s][j] - mean;
        centered_sum += centered * centered;
      }
    }
  }
  const float inverse_std = rsqrtf(block_sum(centered_sum, scratch) / cols + eps);
  const int64_t out_base = static_cast<int64_t>(blockIdx.x) * (PAD ? cols + 8 : cols);
#pragma unroll
  for (int s = 0; s < S; ++s) {
    const int v0 = threadIdx.x * 8 + s * 2048;
    if (v0 < cols) {
      V8 w, b, o;
      w.raw = ld8(norm_weight + v0);
      b.raw = ld8(norm_bias + v0);
#pragma unroll
      for (int j = 0; j < 8; ++j)
        o.e[j] = f32_to_bf16((cache[s][j] - mean) * inverse_std * bf16_to_f32(w.e[j]) +
                             bf16_to_f32(b.e[j]));
      st8(normalized + out_base + v0, o.raw);
    }
  }
  if (PAD && threadIdx.x == 0) {
    V8 pad;
    pad.raw = make_uint4(0x00003F80u, 0u, 0u, 0u);
    st8(normalized + out_base + cols, pad.raw);
  }
}

template <int S>
__global__ void bias_residual_ada_layer_norm_vec(const bf16* projection, const bf16* bias,
                                                 const bf16* residual, const bf16* style,
                                                 bf16* hidden, bf16* normalized, int cols,
                                                 float eps) {
  __shared__ float scratch[kReduceBlock];
  float cache[S][8];
  fused_store_hidden<S>(projection, bias, residual, hidden, cols, cache);
  float sum = 0.0f;
#pragma unroll
  for (int s = 0; s < S; ++s) {
    if (threadIdx.x * 8 + s * 2048 < cols) {
#pragma unroll
      for (int j = 0; j < 8; ++j) sum += cache[s][j];
    }
  }
  const float mean = block_sum(sum, scratch) / cols;
  float centered_sum = 0.0f;
#pragma unroll
  for (int s = 0; s < S; ++s) {
    if (threadIdx.x * 8 + s * 2048 < cols) {
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const float centered = cache[s][j] - mean;
        centered_sum += centered * centered;
      }
    }
  }
  const float inverse_std = rsqrtf(block_sum(centered_sum, scratch) / cols + eps);
  const int64_t base = static_cast<int64_t>(blockIdx.x) * cols;
#pragma unroll
  for (int s = 0; s < S; ++s) {
    const int v0 = threadIdx.x * 8 + s * 2048;
    if (v0 < cols) {
      V8 sc, sh, o;
      sc.raw = ld8(style + v0);
      sh.raw = ld8(style + cols + v0);
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const float v = (cache[s][j] - mean) * inverse_std;
        o.e[j] = f32_to_bf16(v * (1.0f + bf16_to_f32(sc.e[j])) + bf16_to_f32(sh.e[j]));
      }
      st8(normalized + base + v0, o.raw);
    }
  }
}

template <int S>
__global__ void ada_gate_residual_rms_norm_vec(const bf16* projection, const bf16* residual,
                                               const bf16* gate_style, const bf16* norm_style,
                                               bf16* hidden, bf16* normalized, int cols,
                                               float eps) {
  __shared__ float scratch[kReduceBlock];
  const int64_t base = static_cast<int64_t>(blockIdx.x) * cols;
  float cache[S][8];
  float square_sum = 0.0f;
#pragma unroll
  for (int s = 0; s < S; ++s) {
    const int v0 = threadIdx.x * 8 + s * 2048;
    if (v0 < cols) {
      V8 p, r, g, h;
      p.raw = ld8(projection + base + v0);
      r.raw = ld8(residual + base + v0);
      g.raw = ld8(gate_style + 2 * cols + v0);
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const bf16 rounded = f32_to_bf16(
            bf16_to_f32(r.e[j]) + bf16_to_f32(p.e[j]) * bf16_to_f32(g.e[j]));
        h.e[j] = rounded;
        const float stored = bf16_to_f32(rounded);
        cache[s][j] = stored;
        square_sum += stored * stored;
      }
      st8(hidden + base + v0, h.raw);
    }
  }
  const float inverse_rms = rsqrtf(block_sum(square_sum, scratch) / cols + eps);
#pragma unroll
  for (int s = 0; s < S; ++s) {
    const int v0 = threadIdx.x * 8 + s * 2048;
    if (v0 < cols) {
      V8 sc, sh, o;
      sc.raw = ld8(norm_style + v0);
      sh.raw = ld8(norm_style + cols + v0);
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const float v = cache[s][j] * inverse_rms;
        o.e[j] = f32_to_bf16(v * (1.0f + bf16_to_f32(sc.e[j])) + bf16_to_f32(sh.e[j]));
      }
      st8(normalized + base + v0, o.raw);
    }
  }
}


__global__ void ada_gate_residual_rms_norm_768(
    const bf16* __restrict__ projection, const bf16* __restrict__ residual,
    const bf16* __restrict__ gate_style, const bf16* __restrict__ norm_style,
    bf16* __restrict__ hidden, bf16* __restrict__ normalized, int cols, float eps) {
  __shared__ float wsum[12];
  const int64_t base = static_cast<int64_t>(blockIdx.x) * cols;
  const int v0 = threadIdx.x * 2;
  const uint pr = *reinterpret_cast<const uint*>(projection + base + v0);
  const uint rr = *reinterpret_cast<const uint*>(residual + base + v0);
  const uint gr = *reinterpret_cast<const uint*>(gate_style + 2 * cols + v0);

  const float p0 = bf16_to_f32(static_cast<bf16>(pr & 0xffffu));
  const float p1 = bf16_to_f32(static_cast<bf16>(pr >> 16));
  const float r0 = bf16_to_f32(static_cast<bf16>(rr & 0xffffu));
  const float r1 = bf16_to_f32(static_cast<bf16>(rr >> 16));
  const float g0 = bf16_to_f32(static_cast<bf16>(gr & 0xffffu));
  const float g1 = bf16_to_f32(static_cast<bf16>(gr >> 16));

  const bf16 h0 = f32_to_bf16(r0 + p0 * g0);
  const bf16 h1 = f32_to_bf16(r1 + p1 * g1);
  *reinterpret_cast<uint*>(hidden + base + v0) =
      static_cast<uint>(h0) | (static_cast<uint>(h1) << 16);

  const float c0 = bf16_to_f32(h0);
  const float c1 = bf16_to_f32(h1);
  float sq = c0 * c0 + c1 * c1;
  const int lane = threadIdx.x & 31;
#pragma unroll
  for (int off = 16; off >= 1; off >>= 1) {
    sq += __uint_as_float(
        __builtin_amdgcn_ds_bpermute((lane ^ off) << 2, __float_as_uint(sq)));
  }
  if (lane == 0) wsum[threadIdx.x >> 5] = sq;
  __syncthreads();

  float total = 0.0f;
#pragma unroll
  for (int w = 0; w < 12; ++w) total += wsum[w];
  const float inv = rsqrtf(total / static_cast<float>(cols) + eps);

  const uint scr = *reinterpret_cast<const uint*>(norm_style + v0);
  const uint shr = *reinterpret_cast<const uint*>(norm_style + cols + v0);
  const float sc0 = bf16_to_f32(static_cast<bf16>(scr & 0xffffu));
  const float sc1 = bf16_to_f32(static_cast<bf16>(scr >> 16));
  const float sh0 = bf16_to_f32(static_cast<bf16>(shr & 0xffffu));
  const float sh1 = bf16_to_f32(static_cast<bf16>(shr >> 16));

  const bf16 o0 = f32_to_bf16((c0 * inv) * (1.0f + sc0) + sh0);
  const bf16 o1 = f32_to_bf16((c1 * inv) * (1.0f + sc1) + sh1);
  *reinterpret_cast<uint*>(normalized + base + v0) =
      static_cast<uint>(o0) | (static_cast<uint>(o1) << 16);
}

// ── Full-width RMSNorm, then per-head RMSNorm of the rounded result ──────

// The action expert's context-key norm pair in one pass: a full-width RMSNorm
// (`context_norm`), its result rounded to BF16 exactly as the separate kernel
// would store it, then a per-head RMSNorm over those rounded values (the
// cross-attention key norm). One read of x and one write of y replace the
// pair's two of each, and one launch replaces two (2026-11-26: the context
// stage's per-layer key pair of `rms_norm` calls collapses).
//
// The acceptance contract is bit-identity with the two-kernel sequence, both
// of which take the `rms_norm_vec<1>` path at these widths:
// - the full-width sum uses its partitioning (thread t owns cols 8t..8t+7,
//   j-order accumulation) and `block_sum`'s 256-wide halving tree;
// - each head's sum reproduces the *separate* per-head call's tree exactly:
//   that call's partials sit at tree lanes 0..HT-1 with zeros beyond
//   (HT = head_dim/8 threads hold its data), so the halving tree folds them
//   in a fixed order the segment tree below replays stride-for-stride —
//   strides that only add zeros are exact no-ops for non-negative sums and
//   may run or be skipped (e.g. HT=12 folds s_i = (p_i + p_{i+8}) + p_{i+4},
//   total = (s_0 + s_2) + (s_1 + s_3)). Heads occupy 32-lane segments of one
//   shared pass: head h's partials at lanes 32h..32h+HT-1, its total at
//   lane 32h after the tree.
//
// Contract: head_dim % 8 == 0, head_dim <= 256 (HT <= 32, the segment width),
// cols % head_dim == 0, at most 8 heads (256/32 lanes), cols <= 2048 (one
// vec slice). The action expert is 768/96 -> 8 heads.
__global__ void rms_norm_per_head_kernel(const bf16* x, const bf16* weight,
                                         const bf16* head_weight, bf16* y, int cols,
                                         int head_dim, float eps) {
  __shared__ float ss_lane[kReduceBlock];  // per-thread head square sums
  __shared__ float scratch[kReduceBlock];  // block_sum workspace, then segments
  const int64_t base = static_cast<int64_t>(blockIdx.x) * cols;
  const int tid = threadIdx.x;
  const int v0 = tid * 8;  // single slice
  const bool active = v0 < cols;

  // Phase A: full-width RMS, `rms_norm_vec<1>`'s partitioning and tree.
  float v[8];
  float wv[8];
  float square_sum = 0.0f;
  if (active) {
    V8 raw, w8;
    raw.raw = ld8(x + base + v0);
    w8.raw = ld8(weight + v0);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      v[j] = bf16_to_f32(raw.e[j]);
      wv[j] = bf16_to_f32(w8.e[j]);
      square_sum += v[j] * v[j];
    }
  } else {
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      v[j] = 0.0f;
      wv[j] = 0.0f;
    }
  }
  const float inverse_rms =
      rsqrtf(block_sum(square_sum, scratch) / static_cast<float>(cols) + eps);

  // The intermediate the second kernel would read: rounded to BF16 once,
  // held as the exact F32 value of that BF16 (the store/load round trip).
  float normed[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    normed[j] = bf16_to_f32(f32_to_bf16(v[j] * inverse_rms * wv[j]));
  }

  // Per-thread head square sums, j-order like the per-head call's threads.
  float head_sum = 0.0f;
#pragma unroll
  for (int j = 0; j < 8; ++j) head_sum += normed[j] * normed[j];
  ss_lane[tid] = head_sum;
  __syncthreads();

  // Phase B: one tree pass, head h in lanes [32h, 32h + head_threads).
  const int head_threads = head_dim / 8;
  const int seg = tid / 32;
  const int lane = tid % 32;
  scratch[tid] = (lane < head_threads) ? ss_lane[seg * head_threads + lane] : 0.0f;
  __syncthreads();
  for (int stride = 16; stride > 0; stride >>= 1) {
    if (lane < stride) scratch[seg * 32 + lane] += scratch[seg * 32 + lane + stride];
    __syncthreads();
  }
  const int my_head = active ? v0 / head_dim : -1;
  if (my_head >= 0) {
    const float inverse_head =
        rsqrtf(scratch[32 * my_head] / static_cast<float>(head_dim) + eps);
    V8 hw, o;
    hw.raw = ld8(head_weight + (v0 - my_head * head_dim));
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      o.e[j] = f32_to_bf16(normed[j] * inverse_head * bf16_to_f32(hw.e[j]));
    }
    st8(y + base + v0, o.raw);
  }
}

const bf16* in(const void* p) { return static_cast<const bf16*>(p); }
bf16* out(void* p) { return static_cast<bf16*>(p); }

bool valid_rows(int64_t rows, int cols) { return rows > 0 && cols > 0 && rows <= INT32_MAX; }

}  // namespace

extern "C" int apxinf_hip_native_layer_norm(const void* x, const void* weight, const void* bias,
                                            void* y, int64_t rows, int cols, float eps,
                                            void* stream) {
  if (!valid_rows(rows, cols)) return kInvalidArgument;
  if (vec_slices(cols) > 0 && aligned16({x, weight, bias, y})) {
    switch (vec_slices(cols)) {
      case 1:
        layer_norm_vec<1><<<(unsigned)rows, kReduceBlock, 0, as_stream(stream)>>>(in(x), in(weight), in(bias), out(y), cols, eps);
        return last_launch_status();
      case 2:
        layer_norm_vec<2><<<(unsigned)rows, kReduceBlock, 0, as_stream(stream)>>>(in(x), in(weight), in(bias), out(y), cols, eps);
        return last_launch_status();
      case 3:
        layer_norm_vec<3><<<(unsigned)rows, kReduceBlock, 0, as_stream(stream)>>>(in(x), in(weight), in(bias), out(y), cols, eps);
        return last_launch_status();
      case 4:
        layer_norm_vec<4><<<(unsigned)rows, kReduceBlock, 0, as_stream(stream)>>>(in(x), in(weight), in(bias), out(y), cols, eps);
        return last_launch_status();
      default: break;
    }
  }
  layer_norm_kernel<<<static_cast<unsigned>(rows), kReduceBlock, 0, as_stream(stream)>>>(
      in(x), in(weight), in(bias), out(y), cols, eps);
  return last_launch_status();
}

// The qkv-fold variant of the entry above: `y` is [rows, cols + 8] -- the
// normalized columns at stride `cols + 8`, then the ones-row pad V8. Vec path
// only: a layout the vectorized kernel cannot serve is an argument error,
// never a silent fallback to the unpadded kernel (that would hand the qkv
// GEMM a wrong row stride).
extern "C" int apxinf_hip_native_layer_norm_qkv(const void* x, const void* weight,
                                                 const void* bias, void* y, int64_t rows,
                                                 int cols, float eps, void* stream) {
  if (!valid_rows(rows, cols)) return kInvalidArgument;
  if (vec_slices(cols) > 0 && aligned16({x, weight, bias, y})) {
    switch (vec_slices(cols)) {
      case 1:
        layer_norm_vec<1, true><<<(unsigned)rows, kReduceBlock, 0, as_stream(stream)>>>(in(x), in(weight), in(bias), out(y), cols, eps);
        return last_launch_status();
      case 2:
        layer_norm_vec<2, true><<<(unsigned)rows, kReduceBlock, 0, as_stream(stream)>>>(in(x), in(weight), in(bias), out(y), cols, eps);
        return last_launch_status();
      case 3:
        layer_norm_vec<3, true><<<(unsigned)rows, kReduceBlock, 0, as_stream(stream)>>>(in(x), in(weight), in(bias), out(y), cols, eps);
        return last_launch_status();
      case 4:
        layer_norm_vec<4, true><<<(unsigned)rows, kReduceBlock, 0, as_stream(stream)>>>(in(x), in(weight), in(bias), out(y), cols, eps);
        return last_launch_status();
      default: break;
    }
  }
  return kInvalidArgument;
}

extern "C" int apxinf_hip_native_ada_layer_norm(const void* x, const void* style, void* y,
                                               int64_t rows, int cols, float eps, void* stream) {
  if (rows <= 0 || cols <= 0) return kInvalidArgument;
  if (vec_slices(cols) > 0 && aligned16({x, style, y})) {
    switch (vec_slices(cols)) {
      case 1:
        ada_layer_norm_vec<1><<<(unsigned)rows, kReduceBlock, 0, as_stream(stream)>>>(in(x), in(style), out(y), cols, eps);
        return last_launch_status();
      case 2:
        ada_layer_norm_vec<2><<<(unsigned)rows, kReduceBlock, 0, as_stream(stream)>>>(in(x), in(style), out(y), cols, eps);
        return last_launch_status();
      case 3:
        ada_layer_norm_vec<3><<<(unsigned)rows, kReduceBlock, 0, as_stream(stream)>>>(in(x), in(style), out(y), cols, eps);
        return last_launch_status();
      case 4:
        ada_layer_norm_vec<4><<<(unsigned)rows, kReduceBlock, 0, as_stream(stream)>>>(in(x), in(style), out(y), cols, eps);
        return last_launch_status();
      default: break;
    }
  }
  ada_layer_norm_kernel<<<static_cast<unsigned>(rows), kReduceBlock, 0, as_stream(stream)>>>(
      in(x), in(style), out(y), cols, eps);
  return last_launch_status();
}

// `style_offset` selects the `[scale; shift]` pair to use inside a wider style
// row: MolmoAct2's per-step modulation is one `[9 * width]` projection output
// whose sublayers each read their own pair, so the offset keeps that a single
// record instead of six copies.
extern "C" int apxinf_hip_native_ada_rms_norm(const void* x, const void* style, void* y,
                                              int64_t rows, int cols, int style_offset, float eps,
                                              void* stream) {
  if (!valid_rows(rows, cols) || style_offset < 0) return kInvalidArgument;
  style = static_cast<const bf16*>(style) + style_offset;
  if (vec_slices(cols) > 0 && aligned16({x, style, y})) {
    switch (vec_slices(cols)) {
      case 1:
        ada_rms_norm_vec<1><<<(unsigned)rows, kReduceBlock, 0, as_stream(stream)>>>(in(x), in(style), out(y), cols, eps);
        return last_launch_status();
      case 2:
        ada_rms_norm_vec<2><<<(unsigned)rows, kReduceBlock, 0, as_stream(stream)>>>(in(x), in(style), out(y), cols, eps);
        return last_launch_status();
      case 3:
        ada_rms_norm_vec<3><<<(unsigned)rows, kReduceBlock, 0, as_stream(stream)>>>(in(x), in(style), out(y), cols, eps);
        return last_launch_status();
      case 4:
        ada_rms_norm_vec<4><<<(unsigned)rows, kReduceBlock, 0, as_stream(stream)>>>(in(x), in(style), out(y), cols, eps);
        return last_launch_status();
      default: break;
    }
  }
  ada_rms_norm_kernel<<<static_cast<unsigned>(rows), kReduceBlock, 0, as_stream(stream)>>>(
      in(x), in(style), out(y), cols, eps);
  return last_launch_status();
}

extern "C" int apxinf_hip_native_bias_residual(const void* projection, const void* bias,
                                               const void* residual, void* hidden, int64_t rows,
                                               int cols, void* stream) {
  if (!valid_rows(rows, cols)) return kInvalidArgument;
  const int64_t count = rows * cols;
  if (cols % 8 == 0 && count % 8 == 0 && aligned16({projection, bias, residual, hidden})) {
    if (bias != nullptr) {
      bias_residual_vec_kernel<true><<<grid_for(count / 8, kElementwiseBlock), kElementwiseBlock,
                                      0, as_stream(stream)>>>(in(projection), in(bias),
                                                              in(residual), out(hidden), count / 8,
                                                              cols / 8);
    } else {
      bias_residual_vec_kernel<false><<<grid_for(count / 8, kElementwiseBlock), kElementwiseBlock,
                                       0, as_stream(stream)>>>(in(projection), in(bias),
                                                               in(residual), out(hidden), count / 8,
                                                               cols / 8);
    }
    return last_launch_status();
  }
  bias_residual_kernel<<<grid_for(count, kElementwiseBlock), kElementwiseBlock, 0,
                         as_stream(stream)>>>(in(projection), in(bias), in(residual), out(hidden),
                                              count, cols);
  return last_launch_status();
}

extern "C" int apxinf_hip_native_bias_residual_rms_norm(const void* projection, const void* bias,
                                                        const void* residual, const void* weight,
                                                        void* hidden, void* normalized,
                                                        int64_t rows, int cols, float eps,
                                                        void* stream) {
  if (!valid_rows(rows, cols)) return kInvalidArgument;
  if (cols == 2560 && aligned16({projection, bias, residual, weight, hidden, normalized})) {
    bias_residual_rms_norm_vec_320<<<(unsigned)rows, 320, 0, as_stream(stream)>>>(
        in(projection), in(bias), in(residual), in(weight), out(hidden), out(normalized), cols, eps);
    return last_launch_status();
  }
  if (vec_slices(cols) > 0 && aligned16({projection, bias, residual, weight, hidden, normalized})) {
    switch (vec_slices(cols)) {
      case 1:
        bias_residual_rms_norm_vec<1><<<(unsigned)rows, kReduceBlock, 0, as_stream(stream)>>>(in(projection), in(bias), in(residual), in(weight), out(hidden), out(normalized), cols, eps);
        return last_launch_status();
      case 2:
        bias_residual_rms_norm_vec<2><<<(unsigned)rows, kReduceBlock, 0, as_stream(stream)>>>(in(projection), in(bias), in(residual), in(weight), out(hidden), out(normalized), cols, eps);
        return last_launch_status();
      case 3:
        bias_residual_rms_norm_vec<3><<<(unsigned)rows, kReduceBlock, 0, as_stream(stream)>>>(in(projection), in(bias), in(residual), in(weight), out(hidden), out(normalized), cols, eps);
        return last_launch_status();
      case 4:
        bias_residual_rms_norm_vec<4><<<(unsigned)rows, kReduceBlock, 0, as_stream(stream)>>>(in(projection), in(bias), in(residual), in(weight), out(hidden), out(normalized), cols, eps);
        return last_launch_status();
      default: break;
    }
  }
  bias_residual_rms_norm_kernel<<<static_cast<unsigned>(rows), kReduceBlock, 0,
                                  as_stream(stream)>>>(in(projection), in(bias), in(residual),
                                                       in(weight), out(hidden), out(normalized),
                                                       cols, eps);
  return last_launch_status();
}

extern "C" int apxinf_hip_native_bias_residual_layer_norm(
    const void* projection, const void* bias, const void* residual, const void* norm_weight,
    const void* norm_bias, void* hidden, void* normalized, int64_t rows, int cols, float eps,
    void* stream) {
  if (!valid_rows(rows, cols)) return kInvalidArgument;
  if (vec_slices(cols) > 0 && aligned16({projection, bias, residual, norm_weight, norm_bias, hidden, normalized})) {
    switch (vec_slices(cols)) {
      case 1:
        bias_residual_layer_norm_vec<1><<<(unsigned)rows, kReduceBlock, 0, as_stream(stream)>>>(in(projection), in(bias), in(residual), in(norm_weight), in(norm_bias), out(hidden), out(normalized), cols, eps);
        return last_launch_status();
      case 2:
        bias_residual_layer_norm_vec<2><<<(unsigned)rows, kReduceBlock, 0, as_stream(stream)>>>(in(projection), in(bias), in(residual), in(norm_weight), in(norm_bias), out(hidden), out(normalized), cols, eps);
        return last_launch_status();
      case 3:
        bias_residual_layer_norm_vec<3><<<(unsigned)rows, kReduceBlock, 0, as_stream(stream)>>>(in(projection), in(bias), in(residual), in(norm_weight), in(norm_bias), out(hidden), out(normalized), cols, eps);
        return last_launch_status();
      case 4:
        bias_residual_layer_norm_vec<4><<<(unsigned)rows, kReduceBlock, 0, as_stream(stream)>>>(in(projection), in(bias), in(residual), in(norm_weight), in(norm_bias), out(hidden), out(normalized), cols, eps);
        return last_launch_status();
      default: break;
    }
  }
  bias_residual_layer_norm_kernel<<<static_cast<unsigned>(rows), kReduceBlock, 0,
                                    as_stream(stream)>>>(
      in(projection), in(bias), in(residual), in(norm_weight), in(norm_bias), out(hidden),
      out(normalized), cols, eps);
  return last_launch_status();
}

// The qkv-fold variant of the entry above: `normalized` is [rows, cols + 8] --
// the normalized columns at stride `cols + 8`, then the ones-row pad V8 the
// next block's qkv GEMM consumes. Vec path only, for the same no-silent-
// fallback reason as `apxinf_hip_native_layer_norm_qkv`.
extern "C" int apxinf_hip_native_add_position_layer_norm_qkv(
    const void* projection, const void* position, const void* norm_weight,
    const void* norm_bias, void* positioned, void* normalized, int64_t rows, int cols,
    int tokens_per_view, float eps, void* stream) {
  if (!valid_rows(rows, cols) || tokens_per_view <= 0 || rows % tokens_per_view != 0) {
    return kInvalidArgument;
  }
  if (vec_slices(cols) > 0 &&
      aligned16({projection, position, norm_weight, norm_bias, positioned, normalized})) {
    switch (vec_slices(cols)) {
      case 1:
        add_position_layer_norm_vec<1, true><<<(unsigned)rows, kReduceBlock, 0, as_stream(stream)>>>(in(projection), in(position), in(norm_weight), in(norm_bias), out(positioned), out(normalized), cols, tokens_per_view, eps);
        return last_launch_status();
      case 2:
        add_position_layer_norm_vec<2, true><<<(unsigned)rows, kReduceBlock, 0, as_stream(stream)>>>(in(projection), in(position), in(norm_weight), in(norm_bias), out(positioned), out(normalized), cols, tokens_per_view, eps);
        return last_launch_status();
      case 3:
        add_position_layer_norm_vec<3, true><<<(unsigned)rows, kReduceBlock, 0, as_stream(stream)>>>(in(projection), in(position), in(norm_weight), in(norm_bias), out(positioned), out(normalized), cols, tokens_per_view, eps);
        return last_launch_status();
      case 4:
        add_position_layer_norm_vec<4, true><<<(unsigned)rows, kReduceBlock, 0, as_stream(stream)>>>(in(projection), in(position), in(norm_weight), in(norm_bias), out(positioned), out(normalized), cols, tokens_per_view, eps);
        return last_launch_status();
      default: break;
    }
  }
  return kInvalidArgument;
}

extern "C" int apxinf_hip_native_bias_residual_layer_norm_qkv(
    const void* projection, const void* bias, const void* residual, const void* norm_weight,
    const void* norm_bias, void* hidden, void* normalized, int64_t rows, int cols, float eps,
    void* stream) {
  if (!valid_rows(rows, cols)) return kInvalidArgument;
  if (vec_slices(cols) > 0 && aligned16({projection, bias, residual, norm_weight, norm_bias, hidden, normalized})) {
    switch (vec_slices(cols)) {
      case 1:
        bias_residual_layer_norm_vec<1, true><<<(unsigned)rows, kReduceBlock, 0, as_stream(stream)>>>(in(projection), in(bias), in(residual), in(norm_weight), in(norm_bias), out(hidden), out(normalized), cols, eps);
        return last_launch_status();
      case 2:
        bias_residual_layer_norm_vec<2, true><<<(unsigned)rows, kReduceBlock, 0, as_stream(stream)>>>(in(projection), in(bias), in(residual), in(norm_weight), in(norm_bias), out(hidden), out(normalized), cols, eps);
        return last_launch_status();
      case 3:
        bias_residual_layer_norm_vec<3, true><<<(unsigned)rows, kReduceBlock, 0, as_stream(stream)>>>(in(projection), in(bias), in(residual), in(norm_weight), in(norm_bias), out(hidden), out(normalized), cols, eps);
        return last_launch_status();
      case 4:
        bias_residual_layer_norm_vec<4, true><<<(unsigned)rows, kReduceBlock, 0, as_stream(stream)>>>(in(projection), in(bias), in(residual), in(norm_weight), in(norm_bias), out(hidden), out(normalized), cols, eps);
        return last_launch_status();
      default: break;
    }
  }
  return kInvalidArgument;
}

extern "C" int apxinf_hip_native_bias_residual_ada_layer_norm(
    const void* projection, const void* bias, const void* residual, const void* style,
    void* hidden, void* normalized, int64_t rows, int cols, float eps, void* stream) {
  if (rows <= 0 || cols <= 0) return kInvalidArgument;
  if (vec_slices(cols) > 0 && aligned16({projection, bias, residual, style, hidden, normalized})) {
    switch (vec_slices(cols)) {
      case 1:
        bias_residual_ada_layer_norm_vec<1><<<(unsigned)rows, kReduceBlock, 0, as_stream(stream)>>>(in(projection), in(bias), in(residual), in(style), out(hidden), out(normalized), cols, eps);
        return last_launch_status();
      case 2:
        bias_residual_ada_layer_norm_vec<2><<<(unsigned)rows, kReduceBlock, 0, as_stream(stream)>>>(in(projection), in(bias), in(residual), in(style), out(hidden), out(normalized), cols, eps);
        return last_launch_status();
      case 3:
        bias_residual_ada_layer_norm_vec<3><<<(unsigned)rows, kReduceBlock, 0, as_stream(stream)>>>(in(projection), in(bias), in(residual), in(style), out(hidden), out(normalized), cols, eps);
        return last_launch_status();
      case 4:
        bias_residual_ada_layer_norm_vec<4><<<(unsigned)rows, kReduceBlock, 0, as_stream(stream)>>>(in(projection), in(bias), in(residual), in(style), out(hidden), out(normalized), cols, eps);
        return last_launch_status();
      default: break;
    }
  }
  bias_residual_ada_layer_norm_kernel<<<static_cast<unsigned>(rows), kReduceBlock, 0,
                                        as_stream(stream)>>>(
      in(projection), in(bias), in(residual), in(style), out(hidden), out(normalized), cols,
      eps);
  return last_launch_status();
}

// Same as the offset-free entry with the style slices taken at element
// offsets inside (possibly shared) modulation rows. `gate_offset` points at
// the START of a 3-slot (scale, shift, gate) group — the kernel reads the
// group's gate slot at +2*cols internally; `norm_offset` points at the START
// of a (scale, shift) pair. The MolmoAct2 action block passes one modulation
// row with group(0)/group(1)/group(2) bases and the final layer's pair at 0.
extern "C" int apxinf_hip_native_ada_gate_residual_rms_norm_at(
    const void* projection, const void* residual, const void* gate_style, const void* norm_style,
    void* hidden, void* normalized, int64_t rows, int cols,
    int gate_offset, int norm_offset, float eps, void* stream) {
  if (!valid_rows(rows, cols) || gate_offset < 0 || norm_offset < 0)
    return kInvalidArgument;
  gate_style = static_cast<const bf16*>(gate_style) + gate_offset;
  norm_style = static_cast<const bf16*>(norm_style) + norm_offset;
  if (cols == 768 && aligned16({projection, residual, gate_style, norm_style, hidden, normalized})) {
    ada_gate_residual_rms_norm_768<<<(unsigned)rows, 384, 0, as_stream(stream)>>>(
        in(projection), in(residual), in(gate_style), in(norm_style),
        out(hidden), out(normalized), cols, eps);
    return last_launch_status();
  }
  if (vec_slices(cols) > 0 && aligned16({projection, residual, gate_style, norm_style, hidden, normalized})) {
    switch (vec_slices(cols)) {
      case 1:
        ada_gate_residual_rms_norm_vec<1><<<(unsigned)rows, kReduceBlock, 0, as_stream(stream)>>>(in(projection), in(residual), in(gate_style), in(norm_style), out(hidden), out(normalized), cols, eps);
        return last_launch_status();
      case 2:
        ada_gate_residual_rms_norm_vec<2><<<(unsigned)rows, kReduceBlock, 0, as_stream(stream)>>>(in(projection), in(residual), in(gate_style), in(norm_style), out(hidden), out(normalized), cols, eps);
        return last_launch_status();
      case 3:
        ada_gate_residual_rms_norm_vec<3><<<(unsigned)rows, kReduceBlock, 0, as_stream(stream)>>>(in(projection), in(residual), in(gate_style), in(norm_style), out(hidden), out(normalized), cols, eps);
        return last_launch_status();
      case 4:
        ada_gate_residual_rms_norm_vec<4><<<(unsigned)rows, kReduceBlock, 0, as_stream(stream)>>>(in(projection), in(residual), in(gate_style), in(norm_style), out(hidden), out(normalized), cols, eps);
        return last_launch_status();
      default: break;
    }
  }
  ada_gate_residual_rms_norm_kernel<<<static_cast<unsigned>(rows), kReduceBlock, 0,
                                      as_stream(stream)>>>(
      in(projection), in(residual), in(gate_style), in(norm_style), out(hidden), out(normalized),
      cols, eps);
  return last_launch_status();
}

extern "C" int apxinf_hip_native_ada_gate_residual_rms_norm(
    const void* projection, const void* residual, const void* gate_style, const void* norm_style,
    void* hidden, void* normalized, int64_t rows, int cols, float eps, void* stream) {
  return apxinf_hip_native_ada_gate_residual_rms_norm_at(
      projection, residual, gate_style, norm_style, hidden, normalized, rows, cols,
      0, 0, eps, stream);
}


extern "C" int apxinf_hip_native_rms_norm_per_head(const void* x, const void* weight,
                                                   const void* head_weight, void* y,
                                                   int64_t rows, int cols, int head_dim,
                                                   float eps, void* stream) {
  if (!valid_rows(rows, cols) || head_dim <= 0 || head_dim % 8 != 0 || head_dim > 256 ||
      cols % head_dim != 0 || cols / head_dim > 8 || cols > 2048) {
    return kInvalidArgument;
  }
  if (!aligned16({x, weight, head_weight, y})) return kInvalidArgument;
  rms_norm_per_head_kernel<<<static_cast<unsigned>(rows), kReduceBlock, 0,
                             as_stream(stream)>>>(in(x), in(weight), in(head_weight), out(y),
                                                  cols, head_dim, eps);
  return last_launch_status();
}


// ── M=10 Wave32-512B Pre-Packed Tiled WMMA + Fused Consumers ─────────────
namespace {

typedef short m10_short16 __attribute__((ext_vector_type(16)));
typedef float m10_float8 __attribute__((ext_vector_type(8)));
union M10Frag {
  m10_short16 s;
  uint4 u[2];
};

__device__ __forceinline__ uint4 m10_shuf_xor16(uint4 v, int lane) {
  const int peer = (lane ^ 16) << 2;
  uint4 r;
  r.x = static_cast<uint32_t>(__builtin_amdgcn_ds_bpermute(peer, static_cast<int>(v.x)));
  r.y = static_cast<uint32_t>(__builtin_amdgcn_ds_bpermute(peer, static_cast<int>(v.y)));
  r.z = static_cast<uint32_t>(__builtin_amdgcn_ds_bpermute(peer, static_cast<int>(v.z)));
  r.w = static_cast<uint32_t>(__builtin_amdgcn_ds_bpermute(peer, static_cast<int>(v.w)));
  return r;
}

// Pack row-major [K, N] BF16 -> [N/32, K/16, 2_sub, 32_lanes] uint4 (512B per 16x16 tile).
__global__ void pack_w32_n2_kernel(const bf16* __restrict__ src, uint4* __restrict__ dst,
                                   int K, int N) {
  const int64_t total_lanes = static_cast<int64_t>(N / 32) * (K / 16) * 2 * 32;
  for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total_lanes; idx += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    const int lane = static_cast<int>(idx & 31);
    const int64_t t = idx >> 5;
    const int sub = static_cast<int>(t & 1);
    const int64_t t2 = t >> 1;
    const int kt_total = K / 16;
    const int kt = static_cast<int>(t2 % kt_total);
    const int nt2 = static_cast<int>(t2 / kt_total);
    const int lane16 = lane & 15;
    const int hi = lane >> 4;
    const int n_idx = nt2 * 32 + sub * 16 + lane16;
    const int k0 = kt * 16 + hi * 8;
    uint16_t tmp[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      tmp[i] = src[static_cast<int64_t>(k0 + i) * N + n_idx];
    }
    dst[idx] = *reinterpret_cast<const uint4*>(tmp);
  }
}

// Pack row-major [K, 2*I] BF16 ([gate | up]) -> [I/16, K/16, 2(g/u), 32_lanes] uint4.
__global__ void pack_w32_gate_up_kernel(const bf16* __restrict__ src, uint4* __restrict__ dst,
                                        int K, int I) {
  const int64_t total_lanes = static_cast<int64_t>(I / 16) * (K / 16) * 2 * 32;
  const int N_full = 2 * I;
  for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total_lanes; idx += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    const int lane = static_cast<int>(idx & 31);
    const int64_t t = idx >> 5;
    const int is_up = static_cast<int>(t & 1);
    const int64_t t2 = t >> 1;
    const int kt_total = K / 16;
    const int kt = static_cast<int>(t2 % kt_total);
    const int nt = static_cast<int>(t2 / kt_total);
    const int lane16 = lane & 15;
    const int hi = lane >> 4;
    const int n_idx = is_up * I + nt * 16 + lane16;
    const int k0 = kt * 16 + hi * 8;
    uint16_t tmp[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      tmp[i] = src[static_cast<int64_t>(k0 + i) * N_full + n_idx];
    }
    dst[idx] = *reinterpret_cast<const uint4*>(tmp);
  }
}

// Fused M=10 gate_up + silu_mul (zero LDS, zero scratch, 4-deep K unroll, 210+ GB/s).
template <int I_DIM, int K_DIM, int WARPS_PER_BLK>
__global__ void __launch_bounds__(WARPS_PER_BLK * 32)
m10_w32_gate_up_silu_kernel(const bf16* __restrict__ A, const uint4* __restrict__ B_pack,
                            bf16* __restrict__ out) {
  constexpr int KT_TOTAL = K_DIM / 16;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int lane16 = lane & 15;
  const int hi = lane >> 4;
  const int nt = blockIdx.x * WARPS_PER_BLK + warp;
  if (nt * 16 >= I_DIM) return;

  m10_float8 gacc = m10_float8{};
  m10_float8 uacc = m10_float8{};
  const bool a_live = (lane16 < 10);
  const bf16* a_row = A + static_cast<int64_t>(lane16) * K_DIM + hi * 8;
  const uint4* bp = B_pack + (static_cast<int64_t>(nt) * KT_TOTAL) * 64 + lane;

  for (int kt = 0; kt < KT_TOTAL; kt += 4) {
    const uint4 g0 = bp[0],   u0 = bp[32];
    const uint4 g1 = bp[64],  u1 = bp[96];
    const uint4 g2 = bp[128], u2 = bp[160];
    const uint4 g3 = bp[192], u3 = bp[224];
    bp += 256;
    const uint4 a0 = a_live ? *reinterpret_cast<const uint4*>(a_row + (kt + 0) * 16) : make_uint4(0, 0, 0, 0);
    const uint4 a1 = a_live ? *reinterpret_cast<const uint4*>(a_row + (kt + 1) * 16) : make_uint4(0, 0, 0, 0);
    const uint4 a2 = a_live ? *reinterpret_cast<const uint4*>(a_row + (kt + 2) * 16) : make_uint4(0, 0, 0, 0);
    const uint4 a3 = a_live ? *reinterpret_cast<const uint4*>(a_row + (kt + 3) * 16) : make_uint4(0, 0, 0, 0);

    auto step = [&](uint4 a, uint4 g, uint4 u) {
      const uint4 ao = m10_shuf_xor16(a, lane);
      const uint4 go = m10_shuf_xor16(g, lane);
      const uint4 uo = m10_shuf_xor16(u, lane);
      M10Frag fa, fg, fu;
      fa.u[0] = hi ? ao : a; fa.u[1] = hi ? a : ao;
      fg.u[0] = hi ? go : g; fg.u[1] = hi ? g : go;
      fu.u[0] = hi ? uo : u; fu.u[1] = hi ? u : uo;
      gacc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(fa.s, fg.s, gacc);
      uacc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(fa.s, fu.s, uacc);
    };
    step(a0, g0, u0);
    step(a1, g1, u1);
    step(a2, g2, u2);
    step(a3, g3, u3);
  }

  const int col = nt * 16 + lane16;
#pragma unroll
  for (int r = 0; r < 5; ++r) {
    // Match BF16 rounding of separate gate_up GEMM -> packed_silu_mul.
    const float g = bf16_to_f32(f32_to_bf16(gacc[r]));
    const float u = bf16_to_f32(f32_to_bf16(uacc[r]));
    out[(r * 2 + hi) * I_DIM + col] = f32_to_bf16((g / (1.0f + expf(-g))) * u);
  }
}

// Wave32-512B 2-N-tile/warp 4-deep K-unrolled WMMA (K_SPLIT==1 writes BF16+bias, else F32 partials).
template <int N_COLS, int K_DIM, int K_SPLIT, int WARPS_PER_BLK>
__global__ void __launch_bounds__(WARPS_PER_BLK * 32)
m10_w32_n2_ku4_kernel(const bf16* __restrict__ A, const uint4* __restrict__ B_pack,
                      const bf16* __restrict__ bias, void* __restrict__ out) {
  constexpr int KT_TOTAL = K_DIM / 16;
  constexpr int KT_PER_SPLIT = KT_TOTAL / K_SPLIT;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int lane16 = lane & 15;
  const int hi = lane >> 4;
  const int nt2 = blockIdx.x * WARPS_PER_BLK + warp;
  if (nt2 * 32 >= N_COLS) return;
  const int kt_start = blockIdx.y * KT_PER_SPLIT;
  const int kt_end = kt_start + KT_PER_SPLIT;

  m10_float8 acc0 = m10_float8{};
  m10_float8 acc1 = m10_float8{};
  const bool a_live = (lane16 < 10);
  const bf16* a_row = A + static_cast<int64_t>(lane16) * K_DIM + hi * 8;
  const uint4* bp = B_pack + (static_cast<int64_t>(nt2) * KT_TOTAL + kt_start) * 64 + lane;

  for (int kt = kt_start; kt < kt_end; kt += 4) {
    const uint4 g0 = bp[0],   u0 = bp[32];
    const uint4 g1 = bp[64],  u1 = bp[96];
    const uint4 g2 = bp[128], u2 = bp[160];
    const uint4 g3 = bp[192], u3 = bp[224];
    bp += 256;
    const uint4 a0 = a_live ? *reinterpret_cast<const uint4*>(a_row + (kt + 0) * 16) : make_uint4(0, 0, 0, 0);
    const uint4 a1 = a_live ? *reinterpret_cast<const uint4*>(a_row + (kt + 1) * 16) : make_uint4(0, 0, 0, 0);
    const uint4 a2 = a_live ? *reinterpret_cast<const uint4*>(a_row + (kt + 2) * 16) : make_uint4(0, 0, 0, 0);
    const uint4 a3 = a_live ? *reinterpret_cast<const uint4*>(a_row + (kt + 3) * 16) : make_uint4(0, 0, 0, 0);

    auto step = [&](uint4 a, uint4 b0, uint4 b1) {
      const uint4 ao = m10_shuf_xor16(a, lane);
      const uint4 bo0 = m10_shuf_xor16(b0, lane);
      const uint4 bo1 = m10_shuf_xor16(b1, lane);
      M10Frag fa, fb0, fb1;
      fa.u[0] = hi ? ao : a;   fa.u[1] = hi ? a : ao;
      fb0.u[0] = hi ? bo0 : b0; fb0.u[1] = hi ? b0 : bo0;
      fb1.u[0] = hi ? bo1 : b1; fb1.u[1] = hi ? b1 : bo1;
      acc0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(fa.s, fb0.s, acc0);
      acc1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(fa.s, fb1.s, acc1);
    };
    step(a0, g0, u0);
    step(a1, g1, u1);
    step(a2, g2, u2);
    step(a3, g3, u3);
  }

  const int col0 = nt2 * 32 + lane16;
  const int col1 = col0 + 16;
  if constexpr (K_SPLIT == 1) {
    bf16* dst = reinterpret_cast<bf16*>(out);
    const float bv0 = bias ? bf16_to_f32(bias[col0]) : 0.0f;
    const float bv1 = bias ? bf16_to_f32(bias[col1]) : 0.0f;
#pragma unroll
    for (int r = 0; r < 5; ++r) {
      dst[(r * 2 + hi) * N_COLS + col0] = f32_to_bf16(acc0[r] + bv0);
      dst[(r * 2 + hi) * N_COLS + col1] = f32_to_bf16(acc1[r] + bv1);
    }
  } else {
    float* dst = reinterpret_cast<float*>(out) + static_cast<int64_t>(blockIdx.y) * (10 * N_COLS);
#pragma unroll
    for (int r = 0; r < 5; ++r) {
      dst[(r * 2 + hi) * N_COLS + col0] = acc0[r];
      dst[(r * 2 + hi) * N_COLS + col1] = acc1[r];
    }
  }
}

// 12-warp full-occupancy ada_gate_residual_rms_norm_768 consuming K_SPLIT F32 partials + optional bias.
template <int K_SPLIT>
__global__ void __launch_bounds__(384)
ada_gate_residual_rms_norm_768_splitk_kernel(
    const float* __restrict__ partials, const bf16* __restrict__ bias,
    const bf16* __restrict__ residual, const bf16* __restrict__ gate_style,
    const bf16* __restrict__ norm_style, bf16* __restrict__ hidden,
    bf16* __restrict__ normalized, float eps) {
  constexpr int cols = 768;
  __shared__ float wsum[12];
  const int row = blockIdx.x;
  const int64_t base = static_cast<int64_t>(row) * cols;
  const int v0 = threadIdx.x * 2;

  float s0 = 0.0f, s1 = 0.0f;
#pragma unroll
  for (int ks = 0; ks < K_SPLIT; ++ks) {
    const float2 pv = *reinterpret_cast<const float2*>(
        partials + static_cast<int64_t>(ks) * (10 * cols) + base + v0);
    s0 += pv.x;
    s1 += pv.y;
  }
  if (bias != nullptr) {
    const uint br = *reinterpret_cast<const uint*>(bias + v0);
    s0 += bf16_to_f32(static_cast<bf16>(br & 0xffffu));
    s1 += bf16_to_f32(static_cast<bf16>(br >> 16));
  }
  // Round projection+bias to BF16 to match unfused GEMM -> ada_gate_residual_rms_norm contract.
  const float p0 = bf16_to_f32(f32_to_bf16(s0));
  const float p1 = bf16_to_f32(f32_to_bf16(s1));

  const uint rr = *reinterpret_cast<const uint*>(residual + base + v0);
  const uint gr = *reinterpret_cast<const uint*>(gate_style + 2 * cols + v0);
  const float r0 = bf16_to_f32(static_cast<bf16>(rr & 0xffffu));
  const float r1 = bf16_to_f32(static_cast<bf16>(rr >> 16));
  const float g0 = bf16_to_f32(static_cast<bf16>(gr & 0xffffu));
  const float g1 = bf16_to_f32(static_cast<bf16>(gr >> 16));

  const bf16 h0 = f32_to_bf16(r0 + p0 * g0);
  const bf16 h1 = f32_to_bf16(r1 + p1 * g1);
  *reinterpret_cast<uint*>(hidden + base + v0) =
      static_cast<uint>(h0) | (static_cast<uint>(h1) << 16);

  const float c0 = bf16_to_f32(h0);
  const float c1 = bf16_to_f32(h1);
  float sq = c0 * c0 + c1 * c1;
  const int lane = threadIdx.x & 31;
#pragma unroll
  for (int off = 16; off >= 1; off >>= 1) {
    sq += __uint_as_float(
        __builtin_amdgcn_ds_bpermute((lane ^ off) << 2, __float_as_uint(sq)));
  }
  if (lane == 0) wsum[threadIdx.x >> 5] = sq;
  __syncthreads();

  float total = 0.0f;
#pragma unroll
  for (int w = 0; w < 12; ++w) total += wsum[w];
  const float inv = rsqrtf(total / static_cast<float>(cols) + eps);

  const uint scr = *reinterpret_cast<const uint*>(norm_style + v0);
  const uint shr = *reinterpret_cast<const uint*>(norm_style + cols + v0);
  const float sc0 = bf16_to_f32(static_cast<bf16>(scr & 0xffffu));
  const float sc1 = bf16_to_f32(static_cast<bf16>(scr >> 16));
  const float sh0 = bf16_to_f32(static_cast<bf16>(shr & 0xffffu));
  const float sh1 = bf16_to_f32(static_cast<bf16>(shr >> 16));

  const bf16 o0 = f32_to_bf16((c0 * inv) * (1.0f + sc0) + sh0);
  const bf16 o1 = f32_to_bf16((c1 * inv) * (1.0f + sc1) + sh1);
  *reinterpret_cast<uint*>(normalized + base + v0) =
      static_cast<uint>(o0) | (static_cast<uint>(o1) << 16);
}

}  // namespace

extern "C" int apxinf_hip_native_pack_w32_n2(const void* src, void* dst, int k, int n,
                                             void* stream) {
  if (k <= 0 || n <= 0 || (k % 16 != 0) || (n % 32 != 0) || src == nullptr || dst == nullptr) {
    return kInvalidArgument;
  }
  const int64_t total_lanes = static_cast<int64_t>(n / 32) * (k / 16) * 2 * 32;
  const unsigned blocks = static_cast<unsigned>((total_lanes + 255) / 256);
  pack_w32_n2_kernel<<<blocks, 256, 0, as_stream(stream)>>>(
      in(src), static_cast<uint4*>(dst), k, n);
  return last_launch_status();
}

extern "C" int apxinf_hip_native_pack_w32_gate_up(const void* src, void* dst, int k, int inner,
                                                  void* stream) {
  if (k <= 0 || inner <= 0 || (k % 16 != 0) || (inner % 16 != 0) || src == nullptr ||
      dst == nullptr) {
    return kInvalidArgument;
  }
  const int64_t total_lanes = static_cast<int64_t>(inner / 16) * (k / 16) * 2 * 32;
  const unsigned blocks = static_cast<unsigned>((total_lanes + 255) / 256);
  pack_w32_gate_up_kernel<<<blocks, 256, 0, as_stream(stream)>>>(
      in(src), static_cast<uint4*>(dst), k, inner);
  return last_launch_status();
}

extern "C" int apxinf_hip_native_m10_w32_gate_up_silu(const void* a, const void* b_pack, void* out,
                                                      int k, int inner, void* stream) {
  if (k != 768 || inner != 3072 || a == nullptr || b_pack == nullptr || out == nullptr) {
    return kInvalidArgument;
  }
  // 3072 / 16 = 192 tiles; 4 warps/block -> 48 blocks.
  m10_w32_gate_up_silu_kernel<3072, 768, 4><<<48, 128, 0, as_stream(stream)>>>(
      in(a), static_cast<const uint4*>(b_pack), static_cast<bf16*>(out));
  return last_launch_status();
}

extern "C" int apxinf_hip_native_m10_w32_gemm(const void* a, const void* b_pack, const void* bias,
                                              void* out, int k, int n, int k_split, void* stream) {
  if (a == nullptr || b_pack == nullptr || out == nullptr) return kInvalidArgument;
  if (k == 768 && n == 2304 && k_split == 1) {
    // 2304 / 32 = 72 warps; 4 warps/block -> 18 blocks.
    m10_w32_n2_ku4_kernel<2304, 768, 1, 4><<<dim3(18, 1), 128, 0, as_stream(stream)>>>(
        in(a), static_cast<const uint4*>(b_pack), in(bias), out);
    return last_launch_status();
  }
  if (k == 768 && n == 768 && k_split == 4) {
    // 768 / 32 = 24 warps; 4 warps/block -> 6 blocks x 4 splits = 24 blocks.
    m10_w32_n2_ku4_kernel<768, 768, 4, 4><<<dim3(6, 4), 128, 0, as_stream(stream)>>>(
        in(a), static_cast<const uint4*>(b_pack), nullptr, out);
    return last_launch_status();
  }
  if (k == 3072 && n == 768 && k_split == 8) {
    // 768 / 32 = 24 warps; 4 warps/block -> 6 blocks x 8 splits = 48 blocks.
    m10_w32_n2_ku4_kernel<768, 3072, 8, 4><<<dim3(6, 8), 128, 0, as_stream(stream)>>>(
        in(a), static_cast<const uint4*>(b_pack), nullptr, out);
    return last_launch_status();
  }
  return kInvalidArgument;
}

extern "C" int apxinf_hip_native_ada_gate_residual_rms_norm_768_splitk_at(
    const void* partials, int k_split, const void* bias, const void* residual,
    const void* gate_style, const void* norm_style, void* hidden, void* normalized,
    int gate_offset, int norm_offset, float eps, void* stream) {
  if (partials == nullptr || residual == nullptr || gate_style == nullptr ||
      norm_style == nullptr || hidden == nullptr || normalized == nullptr) {
    return kInvalidArgument;
  }
  const bf16* gs = in(gate_style) + gate_offset;
  const bf16* ns_ptr = in(norm_style) + norm_offset;
  if (k_split == 4) {
    ada_gate_residual_rms_norm_768_splitk_kernel<4><<<10, 384, 0, as_stream(stream)>>>(
        static_cast<const float*>(partials), in(bias), in(residual), gs, ns_ptr,
        static_cast<bf16*>(hidden), static_cast<bf16*>(normalized), eps);
    return last_launch_status();
  }
  if (k_split == 8) {
    ada_gate_residual_rms_norm_768_splitk_kernel<8><<<10, 384, 0, as_stream(stream)>>>(
        static_cast<const float*>(partials), in(bias), in(residual), gs, ns_ptr,
        static_cast<bf16*>(hidden), static_cast<bf16*>(normalized), eps);
    return last_launch_status();
  }
  return kInvalidArgument;
}


// ── Fused 2LDS 128x128x32 WMMA GEMM + SiLU*up for Text MLP (gate_up + silu_mul) ──
// Pre-packs [K, 2*I] row-major ([gate | up]) into [I/64][K/32][128 cols][4 uint4] once
// at load time (zero extra persistent VRAM). 8 warps/CTA (256 threads), 32 KB XOR-swizzled
// double-buffered LDS (zero bank conflicts, zero spills, 151 VGPRs), WGM=4 L2 swizzling,
// and coalesced uint4 epilogue via LDS; eliminates the intermediate [M, 2*I] buffer and
// standalone packed_silu_mul_vec kernel (-36 launches/nodes, -19 MiB arena).

using gu_short8 = short __attribute__((ext_vector_type(8)));

__device__ __forceinline__ m10_short16 gu_make_s16(uint4 a, uint4 b) {
  const gu_short8 lo = __builtin_bit_cast(gu_short8, a);
  const gu_short8 hi = __builtin_bit_cast(gu_short8, b);
  return m10_short16{lo[0], lo[1], lo[2], lo[3], lo[4], lo[5], lo[6], lo[7],
                     hi[0], hi[1], hi[2], hi[3], hi[4], hi[5], hi[6], hi[7]};
}

__device__ __forceinline__ bf16 gu_f2b_fast(float v) {
  uint32_t b = __float_as_uint(v);
  b += 0x7fffu + ((b >> 16) & 1u);
  return static_cast<bf16>(b >> 16);
}

__global__ void pack_gate_up_128x32_kernel(const bf16* __restrict__ B, uint4* __restrict__ B_pack,
                                           int K, int I) {
  const int kt32_total = K / 32;
  const int64_t total_u4 = static_cast<int64_t>(I / 64) * kt32_total * 512;
  const int N_full = 2 * I;
  for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total_u4; idx += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    const int c4 = static_cast<int>(idx & 3);
    const int local_col = static_cast<int>((idx >> 2) & 127);
    const int64_t t = idx >> 9;
    const int kt32 = static_cast<int>(t % kt32_total);
    const int nb = static_cast<int>(t / kt32_total);
    const int wn = local_col >> 6;
    const int is_up = (local_col >> 5) & 1;
    const int in_w = local_col & 31;
    const int n_col = is_up * I + nb * 64 + wn * 32 + in_w;
    const int k0 = kt32 * 32 + c4 * 8;
    uint16_t tmp[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) tmp[i] = B[static_cast<int64_t>(k0 + i) * N_full + n_col];
    B_pack[idx] = *reinterpret_cast<const uint4*>(tmp);
  }
}

template <int K_DIM, int I_DIM, int WGM>
__global__ void __launch_bounds__(256)
text_gate_up_silu_2lds_k32_kernel(const bf16* __restrict__ A, const uint4* __restrict__ B_pack,
                                  bf16* __restrict__ out, int m_dim) {
  constexpr int KT32 = K_DIM / 32;
  static_assert(KT32 >= 2 && (KT32 % 2) == 0, "K_DIM must be an even multiple of 32");
  const int m_blocks = gridDim.x;
  const int n_blocks = gridDim.y;
  int mb, nb;
  if constexpr (WGM == 1) {
    mb = blockIdx.x;
    nb = blockIdx.y;
  } else {
    const int linear = blockIdx.y * m_blocks + blockIdx.x;
    const int grp = linear / (m_blocks * WGM);
    const int rem = linear % (m_blocks * WGM);
    const int nb0 = grp * WGM;
    const int cur_w = min(WGM, n_blocks - nb0);
    mb = rem / cur_w;
    nb = nb0 + (rem % cur_w);
  }
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int lane16 = lane & 15;
  const int hi = lane >> 4;
  const int wm = warp >> 1;
  const int wn = warp & 1;

  __shared__ uint4 a_lds[2][128][4];
  __shared__ uint4 b_lds[2][128][4];

  const int m0 = mb * 128;
  const int r0 = tid >> 2, r1 = r0 + 64, c4 = tid & 3;
  const int sw0 = c4 ^ ((r0 >> 1) & 3);
  const int sw1 = c4 ^ ((r1 >> 1) & 3);
  const uint4* a_ptr0 =
      reinterpret_cast<const uint4*>(A + static_cast<int64_t>(min(m0 + r0, m_dim - 1)) * K_DIM) + c4;
  const uint4* a_ptr1 =
      reinterpret_cast<const uint4*>(A + static_cast<int64_t>(min(m0 + r1, m_dim - 1)) * K_DIM) + c4;
  const uint4* bp = B_pack + (static_cast<int64_t>(nb) * KT32) * 512 + tid;

  a_lds[0][r0][sw0] = a_ptr0[0];
  a_lds[0][r1][sw1] = a_ptr1[0];
  b_lds[0][r0][sw0] = bp[0];
  b_lds[0][r1][sw1] = bp[256];
  __syncthreads();

  m10_float8 c00 = {}, c01 = {}, c02 = {}, c03 = {};
  m10_float8 c10 = {}, c11 = {}, c12 = {}, c13 = {};
  const int ar0 = wm * 32 + lane16, ar1 = ar0 + 16;
  const int bc0 = wn * 64 + lane16, bc1 = bc0 + 16, bc2 = bc0 + 32, bc3 = bc0 + 48;
  const int asw = (ar0 >> 1) & 3, bsw = (bc0 >> 1) & 3;

  auto run_sub = [&](int buf, int ks) {
    const int c0 = (ks * 2) ^ bsw, c1 = (ks * 2 + 1) ^ bsw;
    const int a0 = (ks * 2) ^ asw, a1 = (ks * 2 + 1) ^ asw;
    const m10_short16 fb0 = gu_make_s16(b_lds[buf][bc0][c0], b_lds[buf][bc0][c1]);
    const m10_short16 fb1 = gu_make_s16(b_lds[buf][bc1][c0], b_lds[buf][bc1][c1]);
    const m10_short16 fa0 = gu_make_s16(a_lds[buf][ar0][a0], a_lds[buf][ar0][a1]);
    const m10_short16 fb2 = gu_make_s16(b_lds[buf][bc2][c0], b_lds[buf][bc2][c1]);
    const m10_short16 fb3 = gu_make_s16(b_lds[buf][bc3][c0], b_lds[buf][bc3][c1]);
    c00 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(fa0, fb0, c00);
    c01 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(fa0, fb1, c01);
    const m10_short16 fa1 = gu_make_s16(a_lds[buf][ar1][a0], a_lds[buf][ar1][a1]);
    c02 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(fa0, fb2, c02);
    c03 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(fa0, fb3, c03);
    c10 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(fa1, fb0, c10);
    c11 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(fa1, fb1, c11);
    c12 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(fa1, fb2, c12);
    c13 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(fa1, fb3, c13);
    __builtin_amdgcn_sched_barrier(0);
  };

  auto step = [&](int cur, int nxt, int next_kt) {
    const uint4* bpn = bp + static_cast<int64_t>(next_kt) * 512;
    const uint4 na0 = a_ptr0[next_kt * 4], na1 = a_ptr1[next_kt * 4];
    const uint4 nb0 = bpn[0], nb1 = bpn[256];
    run_sub(cur, 0);
    run_sub(cur, 1);
    a_lds[nxt][r0][sw0] = na0;
    a_lds[nxt][r1][sw1] = na1;
    b_lds[nxt][r0][sw0] = nb0;
    b_lds[nxt][r1][sw1] = nb1;
    __syncthreads();
  };

  for (int kt = 0; kt < KT32 - 2; kt += 2) {
    step(0, 1, kt + 1);
    step(1, 0, kt + 2);
  }
  step(0, 1, KT32 - 1);
  run_sub(1, 0);
  run_sub(1, 1);

  __syncthreads();
  bf16* ep_lds = reinterpret_cast<bf16*>(&a_lds[0][0][0]);
  constexpr float kNegLog2e = -1.4426950408889634f;
  auto write_ep = [&](int m_off, m10_float8 g0v, m10_float8 g1v, m10_float8 u0v, m10_float8 u1v) {
    const int rb = wm * 32 + m_off;
    const int c0 = wn * 32 + lane16, c1 = c0 + 16;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int r = rb + 2 * i + hi;
      // Match BF16 rounding of unfused gate_up GEMM -> packed_silu_mul.
      const float g0 = bf16_to_f32(gu_f2b_fast(g0v[i]));
      const float u0 = bf16_to_f32(gu_f2b_fast(u0v[i]));
      ep_lds[r * 64 + c0] = gu_f2b_fast((g0 / (1.0f + __builtin_amdgcn_exp2f(g0 * kNegLog2e))) * u0);
      const float g1 = bf16_to_f32(gu_f2b_fast(g1v[i]));
      const float u1 = bf16_to_f32(gu_f2b_fast(u1v[i]));
      ep_lds[r * 64 + c1] = gu_f2b_fast((g1 / (1.0f + __builtin_amdgcn_exp2f(g1 * kNegLog2e))) * u1);
    }
  };
  write_ep(0, c00, c01, c02, c03);
  write_ep(16, c10, c11, c12, c13);
  __syncthreads();

  const int col_u4 = tid & 7;
  const int row_in = tid >> 3;
  const uint4* ep_u4 = reinterpret_cast<const uint4*>(ep_lds);
#pragma unroll
  for (int p = 0; p < 4; ++p) {
    const int r = p * 32 + row_in;
    const int gm = m0 + r;
    if (gm < m_dim) {
      *reinterpret_cast<uint4*>(out + static_cast<int64_t>(gm) * I_DIM + nb * 64 + col_u4 * 8) =
          ep_u4[r * 8 + col_u4];
    }
  }
}

extern "C" int apxinf_hip_native_pack_gate_up_128x32(const void* src, void* dst, int k, int inner,
                                                     void* stream) {
  if (src == nullptr || dst == nullptr || k <= 0 || inner <= 0 || (k % 64) != 0 ||
      (inner % 64) != 0) {
    return kInvalidArgument;
  }
  const int64_t total_u4 = static_cast<int64_t>(inner / 64) * (k / 32) * 512;
  const int64_t raw_blocks = (total_u4 + 255) / 256;
  const unsigned blocks = static_cast<unsigned>(raw_blocks < 65535 ? raw_blocks : 65535);
  pack_gate_up_128x32_kernel<<<blocks, 256, 0, as_stream(stream)>>>(
      in(src), static_cast<uint4*>(dst), k, inner);
  return last_launch_status();
}

// 4-warp 2LDS 64x128x32 fused gate_up + silu_mul for smaller-M shapes such as
// MolmoAct2 adapter projector (M=392, K=1152, I=9728): 7x64=448 rows cuts empty
// M-tile padding from 23.4% (MT128) to 12.5%, uses 24 KiB LDS (2 WG/CU), zero
// scratch, and reuses the exact pack_gate_up_128x32_kernel weight layout.
template <int K_DIM, int I_DIM, int WGM>
__global__ void __launch_bounds__(128, 2)
adapter_gate_up_silu_2lds_64x128_k32_kernel(const bf16* __restrict__ A,
                                            const uint4* __restrict__ B_pack,
                                            bf16* __restrict__ out, int m_dim) {
  constexpr int KT32 = K_DIM / 32;
  static_assert(KT32 >= 2 && (KT32 % 2) == 0, "K_DIM must be an even multiple of 32");
  const int m_blocks = gridDim.x;
  const int n_blocks = gridDim.y;
  int mb, nb;
  if constexpr (WGM == 1) {
    mb = blockIdx.x;
    nb = blockIdx.y;
  } else {
    const int linear = blockIdx.y * m_blocks + blockIdx.x;
    const int grp = linear / (m_blocks * WGM);
    const int rem = linear % (m_blocks * WGM);
    const int nb0 = grp * WGM;
    const int cur_w = min(WGM, n_blocks - nb0);
    mb = rem / cur_w;
    nb = nb0 + (rem % cur_w);
  }
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int lane16 = lane & 15;
  const int hi = lane >> 4;
  const int wm = warp >> 1;
  const int wn = warp & 1;

  __shared__ uint4 a_lds[2][64][4];
  __shared__ uint4 b_lds[2][128][4];

  const int m0 = mb * 64;
  const int r0 = tid >> 2, r1 = r0 + 32, c4 = tid & 3;
  const int sw0 = c4 ^ ((r0 >> 1) & 3);
  const int sw1 = c4 ^ ((r1 >> 1) & 3);
  const int r2 = r0 + 64, r3 = r0 + 96;
  const uint4* a_ptr0 =
      reinterpret_cast<const uint4*>(A + static_cast<int64_t>(min(m0 + r0, m_dim - 1)) * K_DIM) + c4;
  const uint4* a_ptr1 =
      reinterpret_cast<const uint4*>(A + static_cast<int64_t>(min(m0 + r1, m_dim - 1)) * K_DIM) + c4;
  const uint4* bp = B_pack + (static_cast<int64_t>(nb) * KT32) * 512 + tid;

  a_lds[0][r0][sw0] = a_ptr0[0];
  a_lds[0][r1][sw1] = a_ptr1[0];
  b_lds[0][r0][sw0] = bp[0];
  b_lds[0][r1][sw1] = bp[128];
  b_lds[0][r2][sw0] = bp[256];
  b_lds[0][r3][sw1] = bp[384];
  __syncthreads();

  m10_float8 c00 = {}, c01 = {}, c02 = {}, c03 = {};
  m10_float8 c10 = {}, c11 = {}, c12 = {}, c13 = {};
  const int ar0 = wm * 32 + lane16, ar1 = ar0 + 16;
  const int bc0 = wn * 64 + lane16, bc1 = bc0 + 16, bc2 = bc0 + 32, bc3 = bc0 + 48;
  const int asw = (ar0 >> 1) & 3, bsw = (bc0 >> 1) & 3;

  auto run_sub = [&](int buf, int ks) {
    const int c0 = (ks * 2) ^ bsw, c1 = (ks * 2 + 1) ^ bsw;
    const int a0 = (ks * 2) ^ asw, a1 = (ks * 2 + 1) ^ asw;
    const m10_short16 fb0 = gu_make_s16(b_lds[buf][bc0][c0], b_lds[buf][bc0][c1]);
    const m10_short16 fb1 = gu_make_s16(b_lds[buf][bc1][c0], b_lds[buf][bc1][c1]);
    const m10_short16 fa0 = gu_make_s16(a_lds[buf][ar0][a0], a_lds[buf][ar0][a1]);
    const m10_short16 fb2 = gu_make_s16(b_lds[buf][bc2][c0], b_lds[buf][bc2][c1]);
    const m10_short16 fb3 = gu_make_s16(b_lds[buf][bc3][c0], b_lds[buf][bc3][c1]);
    c00 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(fa0, fb0, c00);
    c01 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(fa0, fb1, c01);
    const m10_short16 fa1 = gu_make_s16(a_lds[buf][ar1][a0], a_lds[buf][ar1][a1]);
    c02 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(fa0, fb2, c02);
    c03 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(fa0, fb3, c03);
    c10 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(fa1, fb0, c10);
    c11 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(fa1, fb1, c11);
    c12 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(fa1, fb2, c12);
    c13 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(fa1, fb3, c13);
    __builtin_amdgcn_sched_barrier(0);
  };

  auto step = [&](int cur, int nxt, int next_kt) {
    const uint4* bpn = bp + static_cast<int64_t>(next_kt) * 512;
    const uint4 na0 = a_ptr0[next_kt * 4], na1 = a_ptr1[next_kt * 4];
    const uint4 nb0 = bpn[0], nb1 = bpn[128], nb2 = bpn[256], nb3 = bpn[384];
    run_sub(cur, 0);
    run_sub(cur, 1);
    a_lds[nxt][r0][sw0] = na0;
    a_lds[nxt][r1][sw1] = na1;
    b_lds[nxt][r0][sw0] = nb0;
    b_lds[nxt][r1][sw1] = nb1;
    b_lds[nxt][r2][sw0] = nb2;
    b_lds[nxt][r3][sw1] = nb3;
    __syncthreads();
  };

  for (int kt = 0; kt < KT32 - 2; kt += 2) {
    step(0, 1, kt + 1);
    step(1, 0, kt + 2);
  }
  step(0, 1, KT32 - 1);
  run_sub(1, 0);
  run_sub(1, 1);

  __syncthreads();
  bf16* ep_lds = reinterpret_cast<bf16*>(&a_lds[0][0][0]);
  constexpr float kNegLog2e = -1.4426950408889634f;
  auto write_ep = [&](int m_off, m10_float8 g0v, m10_float8 g1v, m10_float8 u0v, m10_float8 u1v) {
    const int rb = wm * 32 + m_off;
    const int c0 = wn * 32 + lane16, c1 = c0 + 16;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int r = rb + 2 * i + hi;
      const float g0 = bf16_to_f32(gu_f2b_fast(g0v[i]));
      const float u0 = bf16_to_f32(gu_f2b_fast(u0v[i]));
      ep_lds[r * 64 + c0] = gu_f2b_fast((g0 / (1.0f + __builtin_amdgcn_exp2f(g0 * kNegLog2e))) * u0);
      const float g1 = bf16_to_f32(gu_f2b_fast(g1v[i]));
      const float u1 = bf16_to_f32(gu_f2b_fast(u1v[i]));
      ep_lds[r * 64 + c1] = gu_f2b_fast((g1 / (1.0f + __builtin_amdgcn_exp2f(g1 * kNegLog2e))) * u1);
    }
  };
  write_ep(0, c00, c01, c02, c03);
  write_ep(16, c10, c11, c12, c13);
  __syncthreads();

  const int col_u4 = tid & 7;
  const int row_in = tid >> 3;
  const uint4* ep_u4 = reinterpret_cast<const uint4*>(ep_lds);
#pragma unroll
  for (int p = 0; p < 4; ++p) {
    const int r = p * 16 + row_in;
    const int gm = m0 + r;
    if (gm < m_dim) {
      *reinterpret_cast<uint4*>(out + static_cast<int64_t>(gm) * I_DIM + nb * 64 + col_u4 * 8) =
          ep_u4[r * 8 + col_u4];
    }
  }
}

__device__ __forceinline__ float vis_gelu_tanh_fast(float v) {
  constexpr float kAlpha = 0.7978845608028654f;
  constexpr float kNeg2Log2e = -2.8853900817779268f;
  const float y = kAlpha * (v + 0.044715f * v * v * v);
  return v / (1.0f + __builtin_amdgcn_exp2f(kNeg2Log2e * y));
}

__global__ void pack_128x32_kernel(const bf16* __restrict__ B, uint4* __restrict__ B_pack,
                                   int K, int N) {
  const int kt32_total = K / 32;
  const int n_tiles = (N + 127) / 128;
  const int64_t total_u4 = static_cast<int64_t>(n_tiles) * kt32_total * 512;
  for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total_u4; idx += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    const int c4 = static_cast<int>(idx & 3);
    const int local_col = static_cast<int>((idx >> 2) & 127);
    const int64_t t = idx >> 9;
    const int kt32 = static_cast<int>(t % kt32_total);
    const int nb = static_cast<int>(t / kt32_total);
    const int n_col = nb * 128 + local_col;
    const int k0 = kt32 * 32 + c4 * 8;
    uint16_t tmp[8];
    if (n_col < N) {
#pragma unroll
      for (int i = 0; i < 8; ++i) tmp[i] = B[static_cast<int64_t>(k0 + i) * N + n_col];
    } else {
#pragma unroll
      for (int i = 0; i < 8; ++i) tmp[i] = 0;
    }
    B_pack[idx] = *reinterpret_cast<const uint4*>(tmp);
  }
}

template <int K_DIM, int N_DIM, int WGM>
__global__ void __launch_bounds__(256)
vis_fc1_bias_gelu_2lds_k32_kernel(const bf16* __restrict__ A, const uint4* __restrict__ B_pack,
                                  const bf16* __restrict__ bias, bf16* __restrict__ out,
                                  int m_dim) {
  constexpr int KT32 = K_DIM / 32;
  static_assert(KT32 >= 2 && (KT32 % 2) == 0, "K_DIM must be an even multiple of 32");
  const int m_blocks = gridDim.x;
  const int n_blocks = gridDim.y;
  int mb, nb;
  if constexpr (WGM == 1) {
    mb = blockIdx.x;
    nb = blockIdx.y;
  } else {
    const int linear = blockIdx.y * m_blocks + blockIdx.x;
    const int grp = linear / (m_blocks * WGM);
    const int rem = linear % (m_blocks * WGM);
    const int nb0 = grp * WGM;
    const int cur_w = min(WGM, n_blocks - nb0);
    mb = rem / cur_w;
    nb = nb0 + (rem % cur_w);
  }
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int lane16 = lane & 15;
  const int hi = lane >> 4;
  const int wm = warp >> 1;
  const int wn = warp & 1;

  __shared__ union {
    struct {
      uint4 a_lds[2][128][4];
      uint4 b_lds[2][128][4];
    };
    bf16 ep_lds[128][128];
  } smem;

  const int m0 = mb * 128;
  const int r0 = tid >> 2, r1 = r0 + 64, c4 = tid & 3;
  const int sw0 = c4 ^ ((r0 >> 1) & 3);
  const int sw1 = c4 ^ ((r1 >> 1) & 3);
  const uint4* a_ptr0 =
      reinterpret_cast<const uint4*>(A + static_cast<int64_t>(min(m0 + r0, m_dim - 1)) * K_DIM) + c4;
  const uint4* a_ptr1 =
      reinterpret_cast<const uint4*>(A + static_cast<int64_t>(min(m0 + r1, m_dim - 1)) * K_DIM) + c4;
  const uint4* bp = B_pack + (static_cast<int64_t>(nb) * KT32) * 512 + tid;

  smem.a_lds[0][r0][sw0] = a_ptr0[0];
  smem.a_lds[0][r1][sw1] = a_ptr1[0];
  smem.b_lds[0][r0][sw0] = bp[0];
  smem.b_lds[0][r1][sw1] = bp[256];
  __syncthreads();

  m10_float8 c00 = {}, c01 = {}, c02 = {}, c03 = {};
  m10_float8 c10 = {}, c11 = {}, c12 = {}, c13 = {};
  const int ar0 = wm * 32 + lane16, ar1 = ar0 + 16;
  const int bc0 = wn * 64 + lane16, bc1 = bc0 + 16, bc2 = bc0 + 32, bc3 = bc0 + 48;
  const int asw = (ar0 >> 1) & 3, bsw = (bc0 >> 1) & 3;

  auto run_sub = [&](int buf, int ks) {
    const int c0 = (ks * 2) ^ bsw, c1 = (ks * 2 + 1) ^ bsw;
    const int a0 = (ks * 2) ^ asw, a1 = (ks * 2 + 1) ^ asw;
    const m10_short16 fb0 = gu_make_s16(smem.b_lds[buf][bc0][c0], smem.b_lds[buf][bc0][c1]);
    const m10_short16 fb1 = gu_make_s16(smem.b_lds[buf][bc1][c0], smem.b_lds[buf][bc1][c1]);
    const m10_short16 fa0 = gu_make_s16(smem.a_lds[buf][ar0][a0], smem.a_lds[buf][ar0][a1]);
    const m10_short16 fb2 = gu_make_s16(smem.b_lds[buf][bc2][c0], smem.b_lds[buf][bc2][c1]);
    const m10_short16 fb3 = gu_make_s16(smem.b_lds[buf][bc3][c0], smem.b_lds[buf][bc3][c1]);
    c00 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(fa0, fb0, c00);
    c01 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(fa0, fb1, c01);
    const m10_short16 fa1 = gu_make_s16(smem.a_lds[buf][ar1][a0], smem.a_lds[buf][ar1][a1]);
    c02 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(fa0, fb2, c02);
    c03 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(fa0, fb3, c03);
    c10 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(fa1, fb0, c10);
    c11 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(fa1, fb1, c11);
    c12 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(fa1, fb2, c12);
    c13 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(fa1, fb3, c13);
    __builtin_amdgcn_sched_barrier(0);
  };

  auto step = [&](int cur, int nxt, int next_kt) {
    const uint4* bpn = bp + static_cast<int64_t>(next_kt) * 512;
    const uint4 na0 = a_ptr0[next_kt * 4], na1 = a_ptr1[next_kt * 4];
    const uint4 nb0 = bpn[0], nb1 = bpn[256];
    run_sub(cur, 0);
    run_sub(cur, 1);
    smem.a_lds[nxt][r0][sw0] = na0;
    smem.a_lds[nxt][r1][sw1] = na1;
    smem.b_lds[nxt][r0][sw0] = nb0;
    smem.b_lds[nxt][r1][sw1] = nb1;
    __syncthreads();
  };

  for (int kt = 0; kt < KT32 - 2; kt += 2) {
    step(0, 1, kt + 1);
    step(1, 0, kt + 2);
  }
  step(0, 1, KT32 - 1);
  run_sub(1, 0);
  run_sub(1, 1);

  __syncthreads();
  const int n0 = nb * 128;
  const int c0 = wn * 64 + lane16, c1 = c0 + 16, c2 = c0 + 32, c3 = c0 + 48;
  const float b0 = (n0 + c0 < N_DIM) ? bf16_to_f32(bias[n0 + c0]) : 0.0f;
  const float b1 = (n0 + c1 < N_DIM) ? bf16_to_f32(bias[n0 + c1]) : 0.0f;
  const float b2 = (n0 + c2 < N_DIM) ? bf16_to_f32(bias[n0 + c2]) : 0.0f;
  const float b3 = (n0 + c3 < N_DIM) ? bf16_to_f32(bias[n0 + c3]) : 0.0f;

  auto write_ep = [&](int m_off, m10_float8 v0, m10_float8 v1, m10_float8 v2, m10_float8 v3) {
    const int rb = wm * 32 + m_off;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int r = rb + 2 * i + hi;
      smem.ep_lds[r][c0] = gu_f2b_fast(vis_gelu_tanh_fast(bf16_to_f32(gu_f2b_fast(v0[i])) + b0));
      smem.ep_lds[r][c1] = gu_f2b_fast(vis_gelu_tanh_fast(bf16_to_f32(gu_f2b_fast(v1[i])) + b1));
      smem.ep_lds[r][c2] = gu_f2b_fast(vis_gelu_tanh_fast(bf16_to_f32(gu_f2b_fast(v2[i])) + b2));
      smem.ep_lds[r][c3] = gu_f2b_fast(vis_gelu_tanh_fast(bf16_to_f32(gu_f2b_fast(v3[i])) + b3));
    }
  };
  write_ep(0, c00, c01, c02, c03);
  write_ep(16, c10, c11, c12, c13);
  __syncthreads();

  const int col_u4 = tid & 15;
  const int row_in = tid >> 4;
  const uint4* ep_u4 = reinterpret_cast<const uint4*>(&smem.ep_lds[0][0]);
  const int gn = n0 + col_u4 * 8;
  if (gn < N_DIM) {
#pragma unroll
    for (int p = 0; p < 8; ++p) {
      const int r = p * 16 + row_in;
      const int gm = m0 + r;
      if (gm < m_dim) {
        *reinterpret_cast<uint4*>(out + static_cast<int64_t>(gm) * N_DIM + gn) =
            ep_u4[r * 16 + col_u4];
      }
    }
  }
}

extern "C" int apxinf_hip_native_pack_128x32(const void* src, void* dst, int k, int n,
                                             void* stream) {
  if (src == nullptr || dst == nullptr || k <= 0 || n <= 0 || (k % 64) != 0 || (n % 8) != 0) {
    return kInvalidArgument;
  }
  const int n_tiles = (n + 127) / 128;
  const int64_t total_u4 = static_cast<int64_t>(n_tiles) * (k / 32) * 512;
  const int64_t raw_blocks = (total_u4 + 255) / 256;
  const unsigned blocks = static_cast<unsigned>(raw_blocks < 65535 ? raw_blocks : 65535);
  pack_128x32_kernel<<<blocks, 256, 0, as_stream(stream)>>>(
      in(src), static_cast<uint4*>(dst), k, n);
  return last_launch_status();
}

extern "C" int apxinf_hip_native_gemm_bias_gelu_2lds(const void* a, const void* b_pack,
                                                      const void* bias, void* out, int m, int k,
                                                      int n, void* stream) {
  if (a == nullptr || b_pack == nullptr || bias == nullptr || out == nullptr || m <= 0) {
    return kInvalidArgument;
  }
  if (k == 1152 && n == 4304) {
    const unsigned m_blocks = static_cast<unsigned>((m + 127) / 128);
    const unsigned n_blocks = static_cast<unsigned>((n + 127) / 128);
    vis_fc1_bias_gelu_2lds_k32_kernel<1152, 4304, 4>
        <<<dim3(m_blocks, n_blocks), 256, 0, as_stream(stream)>>>(
            in(a), static_cast<const uint4*>(b_pack), in(bias), static_cast<bf16*>(out), m);
    return last_launch_status();
  }
  return kInvalidArgument;
}

extern "C" int apxinf_hip_native_gemm_gate_up_silu_2lds(const void* a, const void* b_pack,
                                                        void* out, int m, int k, int inner,
                                                        void* stream) {
  if (a == nullptr || b_pack == nullptr || out == nullptr || m <= 0) {
    return kInvalidArgument;
  }
  if (k == 2560 && inner == 9728) {
    const unsigned m_blocks = static_cast<unsigned>((m + 127) / 128);
    text_gate_up_silu_2lds_k32_kernel<2560, 9728, 4>
        <<<dim3(m_blocks, inner / 64), 256, 0, as_stream(stream)>>>(
            in(a), static_cast<const uint4*>(b_pack), static_cast<bf16*>(out), m);
    return last_launch_status();
  }
  if (k == 1152 && inner == 9728) {
    const unsigned m_blocks = static_cast<unsigned>((m + 63) / 64);
    adapter_gate_up_silu_2lds_64x128_k32_kernel<1152, 9728, 2>
        <<<dim3(m_blocks, inner / 64), 128, 0, as_stream(stream)>>>(
            in(a), static_cast<const uint4*>(b_pack), static_cast<bf16*>(out), m);
    return last_launch_status();
  }
  return kInvalidArgument;
}
