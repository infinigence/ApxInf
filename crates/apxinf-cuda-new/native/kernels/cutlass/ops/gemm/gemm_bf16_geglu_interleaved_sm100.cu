// Copyright 2026 ApxInf contributors.
// SM100 BF16 widened paired gate/up projection with a TMEM-to-register epilogue.
//
// Two specializations share this mainloop, selected by the `Contract` template
// parameter and differing only in the shape they accept, the activation their
// epilogue applies and how many times a value is rounded on the way to global
// memory:
//
//   GegluContract   M in {522,533}, K=2048, I=16384  tanh GeGLU, two roundings
//   SwigluContract  M == 3387,      K=2560, I=9216   SwiGLU,     one rounding
//
// Do not "unify" the two activations or the rendezvous element type: each is
// pinned bit-for-bit against a different AOT reference kernel. See
// `SwigluContract` for the exact constants that are load-bearing.
//
// The static weight is tiled as [gate256, up256].  A single explicit-2SM
// 128x512x64 SM100 GEMM therefore consumes each A K-stage once and computes
// adjacent gate/up accumulator regions. Each small epilogue subtile loads
// gate and up from TMEM, rounds both scaled values through BF16 RNE, applies
// the production GeGLU arithmetic, and writes compact BF16 output.  There is
// no full-N BF16 temporary.  The production entry is exact-shape only and
// requires a load-time validated physical interleaved weight.

#if defined(__CUDA_ARCH_FEAT_SM101_ALL)
#define CUTLASS_ARCH_MMA_SM100A_ENABLED 1
#endif

#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include "gemm_bf16_sm100.h"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <type_traits>

#include <cute/tensor.hpp>
#include <cutlass/arch/arch.h>
#include <cutlass/cutlass.h>
#include <cutlass/epilogue/collective/collective_builder.hpp>
#include <cutlass/epilogue/fusion/callbacks.hpp>
#include <cutlass/epilogue/fusion/sm90_callbacks_tma_warpspecialized.hpp>
#include <cutlass/gemm/collective/collective_builder.hpp>
#include <cutlass/gemm/device/gemm_universal_adapter.h>
#include <cutlass/gemm/kernel/gemm_universal.hpp>
#include <cutlass/layout/matrix.h>
#include <cutlass/numeric_types.h>
#include <cutlass/util/packed_stride.hpp>

using namespace cute;

namespace apxinf::cuda_new::cutlass_ops::bf16_dual_geglu_detail {

constexpr int APXINF_DUAL_GEGLU_WIDE_PAIR_IMPLEMENTED = 1;
constexpr int APXINF_DUAL_GEGLU_PAIRED_EPILOGUE_IMPLEMENTED = 1;

constexpr int kN = 16384;
constexpr int kFullN = 2 * kN;
constexpr int kK = 2048;
constexpr int kPairColumns = 256;

constexpr bool valid_production_m(int m) { return m == 522 || m == 533; }
static_assert(valid_production_m(522));
static_assert(valid_production_m(533));
static_assert(!valid_production_m(521));
static_assert(!valid_production_m(534));

#ifndef APXINF_DUAL_GEGLU_CLUSTER_M
#define APXINF_DUAL_GEGLU_CLUSTER_M 2
#endif
#ifndef APXINF_DUAL_GEGLU_CLUSTER_N
#define APXINF_DUAL_GEGLU_CLUSTER_N 2
#endif
#ifndef APXINF_DUAL_GEGLU_FAST_TANH
#define APXINF_DUAL_GEGLU_FAST_TANH 0
#endif
#ifndef APXINF_DUAL_GEGLU_ROUND_UP_HALF
#define APXINF_DUAL_GEGLU_ROUND_UP_HALF 1
#endif
#ifndef APXINF_DUAL_GEGLU_MONOLITHIC
#define APXINF_DUAL_GEGLU_MONOLITHIC 0
#endif
#ifndef APXINF_DUAL_GEGLU_GEMM_ALPHA
#define APXINF_DUAL_GEGLU_GEMM_ALPHA 1.0f
#endif
#ifndef APXINF_DUAL_GEGLU_OUTPUT_SCALE
#define APXINF_DUAL_GEGLU_OUTPUT_SCALE 1.0f
#endif
#ifndef APXINF_DUAL_GEGLU_SATURATE_TANH
#define APXINF_DUAL_GEGLU_SATURATE_TANH 0
#endif
#ifndef APXINF_DUAL_GEGLU_TILE_M
#define APXINF_DUAL_GEGLU_TILE_M 256
#endif
#ifndef APXINF_DUAL_GEGLU_TILE_N
#define APXINF_DUAL_GEGLU_TILE_N 256
#endif
#ifndef APXINF_DUAL_GEGLU_TILE_K
#define APXINF_DUAL_GEGLU_TILE_K 128
#endif
#ifndef APXINF_DUAL_GEGLU_LEGACY_EPI_M
#define APXINF_DUAL_GEGLU_LEGACY_EPI_M 0
#endif
#ifndef APXINF_DUAL_GEGLU_LEGACY_EPI_N
#define APXINF_DUAL_GEGLU_LEGACY_EPI_N 0
#endif
#ifndef APXINF_DUAL_GEGLU_STAGE_COUNT
#define APXINF_DUAL_GEGLU_STAGE_COUNT 0
#endif
#ifndef APXINF_DUAL_GEGLU_WIDE_STAGE_COUNT
#define APXINF_DUAL_GEGLU_WIDE_STAGE_COUNT 3
#endif
// MMA tile M for each contract's N512 paired tile. The atom's M follows it;
// `WidePairGemm::LegalAtomTile` derives (M, N/2, K) from the tile.
#ifndef APXINF_DUAL_GEGLU_WIDE_TILE_M
#define APXINF_DUAL_GEGLU_WIDE_TILE_M 128
#endif
#ifndef APXINF_DUAL_GEGLU_SWIGLU_TILE_M
#define APXINF_DUAL_GEGLU_SWIGLU_TILE_M 256
#endif
#ifndef APXINF_DUAL_GEGLU_SWIGLU_STAGE_COUNT
#define APXINF_DUAL_GEGLU_SWIGLU_STAGE_COUNT 3
#endif
#ifndef APXINF_DUAL_GEGLU_EPI_M
#define APXINF_DUAL_GEGLU_EPI_M 64
#endif
#ifndef APXINF_DUAL_GEGLU_EPI_N
#define APXINF_DUAL_GEGLU_EPI_N 64
#endif
#ifndef APXINF_DUAL_GEGLU_DOUBLE_BUFFER
#define APXINF_DUAL_GEGLU_DOUBLE_BUFFER 0
#endif
#ifndef APXINF_DUAL_GEGLU_TRACE_OWNERS
#define APXINF_DUAL_GEGLU_TRACE_OWNERS 0
#endif
#ifndef APXINF_DUAL_GEGLU_REGISTER_RENDEZVOUS
#define APXINF_DUAL_GEGLU_REGISTER_RENDEZVOUS 1
#endif
#ifndef APXINF_DUAL_GEGLU_MAINLOOP_SCHEDULE
// 0=auto, 1=explicit SM100 1-SM TMA, 2=explicit SM100 2-SM TMA.
#define APXINF_DUAL_GEGLU_MAINLOOP_SCHEDULE 0
#endif
#ifndef APXINF_DUAL_GEGLU_STREAMED_EVT
// Compute each output element as soon as possible instead of keeping a full
// scaled-up fragment live across the GELU loop.
#define APXINF_DUAL_GEGLU_STREAMED_EVT 0
#endif

constexpr float kGemmAlpha = APXINF_DUAL_GEGLU_GEMM_ALPHA;
constexpr float kOutputScale = APXINF_DUAL_GEGLU_OUTPUT_SCALE;
constexpr float kInverseOutputScale = 1.0f / kOutputScale;

#define CUDA_CHECK(expr)                                                        \
  do {                                                                          \
    cudaError_t status_ = (expr);                                                \
    if (status_ != cudaSuccess) {                                                \
      std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,       \
                   cudaGetErrorString(status_));                                 \
      std::exit(1);                                                              \
    }                                                                            \
  } while (0)

#define CUBLAS_CHECK(expr)                                                       \
  do {                                                                          \
    cublasStatus_t status_ = (expr);                                              \
    if (status_ != CUBLAS_STATUS_SUCCESS) {                                       \
      std::fprintf(stderr, "cuBLAS error %s:%d: %d\n", __FILE__, __LINE__,      \
                   static_cast<int>(status_));                                    \
      std::exit(1);                                                               \
    }                                                                             \
  } while (0)

__global__ void init_fp8(__nv_fp8_e4m3* data, size_t count, int salt) {
  size_t index = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index < count) {
    int value = static_cast<int>((index * 17 + static_cast<size_t>(salt)) % 23) - 11;
    // Use production-like quantized magnitudes.  With the real GEMM alpha
    // (~2.7e-4 for language layer 0), the former 0.03125 multiplier made the
    // entire scaled GeGLU output collapse to FP8 zero and could not exercise
    // the scale path meaningfully.
    data[index] = __nv_fp8_e4m3(static_cast<float>(value) * 2.0f);
  }
}

__global__ void init_bf16(__nv_bfloat16* data, size_t count, int salt) {
  size_t index = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index < count) {
    int value = static_cast<int>((index * 17 + static_cast<size_t>(salt)) % 31) - 15;
    data[index] = __float2bfloat16_rn(static_cast<float>(value) * 0.015625f);
  }
}

__global__ void pack_gate_up_tiles(
    const __nv_fp8_e4m3* source, __nv_fp8_e4m3* packed, size_t count) {
  size_t index = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= count) return;
  const int row = static_cast<int>(index / kFullN);
  const int dst_col = static_cast<int>(index - static_cast<size_t>(row) * kFullN);
  const int tile = dst_col / (2 * kPairColumns);
  const int within = dst_col - tile * (2 * kPairColumns);
  const int src_col = within < kPairColumns
      ? tile * kPairColumns + within
      : kN + tile * kPairColumns + (within - kPairColumns);
  packed[index] = source[static_cast<size_t>(row) * kFullN + src_col];
}

__global__ void pack_gate_up_tiles_bf16(
    const __nv_bfloat16* source, __nv_bfloat16* packed, size_t count) {
  size_t index = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= count) return;
  const int row = static_cast<int>(index / kFullN);
  const int dst_col = static_cast<int>(index - static_cast<size_t>(row) * kFullN);
  const int tile = dst_col / (2 * kPairColumns);
  const int within = dst_col - tile * (2 * kPairColumns);
  const int src_col = within < kPairColumns
      ? tile * kPairColumns + within
      : kN + tile * kPairColumns + (within - kPairColumns);
  packed[index] = source[static_cast<size_t>(row) * kFullN + src_col];
}

__global__ void evict_l2(uint32_t* data, size_t count, uint32_t seed) {
  size_t index = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index < count) data[index] = data[index] * 1664525u + seed + index;
}

__device__ __forceinline__ float production_gelu(float value) {
  constexpr float kAlpha = 0.7978845608028654f;
  return 0.5f * value *
         (1.0f + tanhf(kAlpha * (value + 0.044715f * value * value * value)));
}

// --- SwiGLU, transcribed from the gemm-swiglu-bf16 AOT kernel's SASS --------
// FMUL g,-1.4426950216293334961 ; MUFU.EX2 ; FADD +1 ; MUFU.RCP ;
// FMUL g*s ; FMUL u*silu ; F2FP.BF16.F32.PACK_AB
//
// Every constant and every instruction choice below is load-bearing. The
// reference was reproduced at 100.000000% bit-exactness over all 31,214,592
// outputs only with exactly this form:
//   * the multiplier is the f32 value of -log2(e). It is NOT the f64
//     1.4426950408889634 narrowed at compile time.
//   * `ex2.approx`/`rcp.approx` are the MUFU units. `expf`, `exp2f` and
//     `1.0f / x` all take the correctly-rounded libdevice path instead and do
//     not match.
//   * gate and up stay FP32 until the single store rounding.
//   * **`.ftz` is part of the reference, not an optimization.** The AOT
//     kernel's SASS contains 128 bare `MUFU.EX2` and 128 bare `MUFU.RCP` and
//     *zero* `FSETP`/`FSEL` (report 28).  Without `.ftz`, ptxas must preserve
//     IEEE subnormal behaviour that the MUFU unit does not have, and wraps
//     each one in a software range reduction:
//       ex2: `FSETP.GEU x,-126` + `@!P FMUL x,x,0.5` + `@!P FMUL r,r,r`
//       rcp: `FSETP.GT x,8.5e37` + `FSEL s,1,0.25` + `FMUL x,x,s` + `FMUL r,r,s`
//     i.e. 4 FMUL + 2 FSETP + 1 FSEL of pure overhead per output element,
//     which measured as `pipe_fma` 1.99x and `pipe_alu` 3.19x against the AOT
//     while `pipe_xu` was already exactly 1.000x.  Writing `.ftz` does not
//     relax the reference; it stops emulating something the reference never
//     did.
__device__ __forceinline__ float ex2_approx(float x) {
  float r;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
}

__device__ __forceinline__ float rcp_approx(float x) {
  float r;
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
}

__device__ __forceinline__ float quack_swiglu(float gate, float up) {
  const float t = ex2_approx(gate * -1.4426950216293334961f);
  const float s = rcp_approx(t + 1.0f);
  return up * (gate * s);
}

// Numerically identical to `swiglu_bf16_kernel<false>`, the two-step path a
// caller that projects gate/up to BF16 and then runs `silu_mul_rows_into`
// already takes. There the projection's store rounds gate and up to BF16,
// SiLU is evaluated in FP32 from those rounded values with the correctly
// rounded libdevice `expf` and a true IEEE divide, and only the product is
// rounded at the store. A fused epilogue that keeps gate/up in FP32 and uses
// `ex2.approx`/`rcp.approx` is a *different* (single-rounding) pipeline: it
// changes the model output enough to flip greedy tokens at long context, so
// any dispatch that swaps one path for the other has to reproduce these three
// rounding boundaries exactly.
__device__ __forceinline__ float silu_bf16_scalar(float g) {
  return g / (1.0f + expf(-g));
}

// Evaluating `silu_bf16_scalar` per output element costs about 70 cycles, which
// at 2048 rows is +0.23 ms per layer -- more than the fusion saves, and it
// turned a 1.43x win into a 0.96x loss. But its input is a BF16 value, so there
// are only 65536 of them: evaluate each once with the same `expf` and the table
// is exact by construction rather than by approximation. The fill is one kernel
// and one synchronize per process; in exchange the epilogue drops to a gather,
// a multiply and the store rounding, which buys back the whole epilogue cost.
constexpr int kSiluBf16LutSize = 1 << 16;
__device__ float kSiluBf16Lut[kSiluBf16LutSize];

__device__ __forceinline__ unsigned short bf16_bits(__nv_bfloat16 value) {
  return *reinterpret_cast<const unsigned short*>(&value);
}

__device__ __forceinline__ float silu_bf16_table(float gate) {
  const __nv_bfloat16 rounded = __float2bfloat16(gate);
  // Read-only after the one-time fill; `__ldg` keeps it in the read-only cache.
  return __ldg(&kSiluBf16Lut[bf16_bits(rounded)]);
}

__global__ void fill_silu_bf16_lut_kernel() {
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= kSiluBf16LutSize) return;
  const unsigned short bits = static_cast<unsigned short>(index);
  const __nv_bfloat16 value = *reinterpret_cast<const __nv_bfloat16*>(&bits);
  kSiluBf16Lut[index] = silu_bf16_scalar(__bfloat162float(value));
}

cudaError_t ensure_silu_bf16_lut(cudaStream_t stream);

struct SiluLutDeviceState {
  std::mutex mutex;
  bool ready = false;
  cudaError_t status = cudaSuccess;
};

SiluLutDeviceState& silu_lut_state(int device) {
  static SiluLutDeviceState states[64];
  if (device < 0 || device >= 64) {
    static SiluLutDeviceState invalid;
    return invalid;
  }
  return states[device];
}

// Fill only outside capture, and only mark the *current device* ready after
// the fill has actually executed. A process-wide once_flag would stick after
// a captured (never-run) fill, and would also share one flag across GPUs.
cudaError_t ensure_ready_silu_bf16_lut(cudaStream_t stream) {
  int device = 0;
  if (const cudaError_t status = cudaGetDevice(&device); status != cudaSuccess) {
    return status;
  }
  if (device < 0 || device >= 64) return cudaErrorInvalidDevice;
  cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
  if (const cudaError_t status = cudaStreamIsCapturing(stream, &capture);
      status != cudaSuccess) {
    return status;
  }
  auto& state = silu_lut_state(device);
  std::lock_guard<std::mutex> lock(state.mutex);
  if (state.ready && state.status == cudaSuccess) return cudaSuccess;
  if (capture != cudaStreamCaptureStatusNone) {
    return cudaErrorIllegalState;
  }
  state.status = ensure_silu_bf16_lut(stream);
  state.ready = state.status == cudaSuccess;
  return state.status;
}

// Fills the table and waits for it. The launch stream is synchronized rather
// than merely ordered so a later launch on a different stream cannot observe
// a partially written table.
cudaError_t ensure_silu_bf16_lut(cudaStream_t stream) {
  constexpr int kThreads = 256;
  constexpr int kBlocks = kSiluBf16LutSize / kThreads;
  fill_silu_bf16_lut_kernel<<<kBlocks, kThreads, 0, stream>>>();
  if (const cudaError_t status = cudaGetLastError(); status != cudaSuccess) {
    return status;
  }
  // A stream synchronize is illegal while the stream is being captured, and it
  // is also unnecessary there: the fill is ordered ahead of every reader in the
  // same capture. Outside a capture the sync is what lets a later launch on a
  // different stream read a complete table.
  cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
  if (const cudaError_t status = cudaStreamIsCapturing(stream, &capture);
      status != cudaSuccess) {
    return status;
  }
  if (capture != cudaStreamCaptureStatusNone) return cudaSuccess;
  return cudaStreamSynchronize(stream);
}

__device__ __forceinline__ float baseline_swiglu(float gate, float up) {
  const float u = __bfloat162float(__float2bfloat16(up));
  return silu_bf16_table(gate) * u;
}

// CUTLASS's bfloat16_t(float) converter compiles to F2F plus a software
// NaN/inf guard. The AOT kernel uses F2FP.BF16.F32.PACK, which does the same
// round-to-nearest-even in hardware two elements at a time: same numerics,
// fewer instructions.
__device__ __forceinline__ cutlass::bfloat16_t swiglu_store(float value) {
  __nv_bfloat16 h = __float2bfloat16(value);
  return cutlass::bfloat16_t::bitcast(
      *reinterpret_cast<uint16_t const*>(&h));
}

__device__ __forceinline__ float candidate_gelu(float value) {
  constexpr float kAlpha = 0.7978845608028654f;
  const float argument =
      kAlpha * (value + 0.044715f * value * value * value);
#if APXINF_DUAL_GEGLU_FAST_TANH
  return 0.5f * value * (1.0f + __tanhf(argument));
#elif APXINF_DUAL_GEGLU_SATURATE_TANH
  // CUDA's correctly rounded float tanh is already exactly +/-1 outside
  // this conservative interval.  Bypass the long-latency libdevice path in
  // the common saturated tail while preserving the same float value.
  const float tanh_value = fabsf(argument) >= 10.0f
      ? copysignf(1.0f, argument)
      : tanhf(argument);
  return 0.5f * value * (1.0f + tanh_value);
#else
  return production_gelu(value);
#endif
}

struct alignas(8) Fp8x8 {
  __nv_fp8x2_e4m3 pair0;
  __nv_fp8x2_e4m3 pair1;
  __nv_fp8x2_e4m3 pair2;
  __nv_fp8x2_e4m3 pair3;
};

__global__ void geglu_quant_packed8(
    const half* gate_up, __nv_fp8_e4m3* output, int rows, int inner,
    float inverse_scale) {
  const int groups_per_row = inner / 8;
  const int group_count = rows * groups_per_row;
  int group_index = blockIdx.x * blockDim.x + threadIdx.x;
  const int stride = blockDim.x * gridDim.x;
  for (; group_index < group_count; group_index += stride) {
    const int row = group_index / groups_per_row;
    const int group_col = group_index - row * groups_per_row;
    const int pair_col = group_col * 4;
    const half* row_input = gate_up + static_cast<int64_t>(row) * kFullN;
    const half2* gate2 = reinterpret_cast<const half2*>(row_input);
    const half2* up2 = reinterpret_cast<const half2*>(row_input + inner);
    const float2 gate0 = __half22float2(gate2[pair_col]);
    const float2 gate1 = __half22float2(gate2[pair_col + 1]);
    const float2 gate2_value = __half22float2(gate2[pair_col + 2]);
    const float2 gate3 = __half22float2(gate2[pair_col + 3]);
    const float2 up0 = __half22float2(up2[pair_col]);
    const float2 up1 = __half22float2(up2[pair_col + 1]);
    const float2 up2_value = __half22float2(up2[pair_col + 2]);
    const float2 up3 = __half22float2(up2[pair_col + 3]);
    float2 value0, value1, value2, value3;
    value0.x = production_gelu(gate0.x) * up0.x * inverse_scale;
    value0.y = production_gelu(gate0.y) * up0.y * inverse_scale;
    value1.x = production_gelu(gate1.x) * up1.x * inverse_scale;
    value1.y = production_gelu(gate1.y) * up1.y * inverse_scale;
    value2.x = production_gelu(gate2_value.x) * up2_value.x * inverse_scale;
    value2.y = production_gelu(gate2_value.y) * up2_value.y * inverse_scale;
    value3.x = production_gelu(gate3.x) * up3.x * inverse_scale;
    value3.y = production_gelu(gate3.y) * up3.y * inverse_scale;
    value0.x = fminf(448.0f, fmaxf(-448.0f, value0.x));
    value0.y = fminf(448.0f, fmaxf(-448.0f, value0.y));
    value1.x = fminf(448.0f, fmaxf(-448.0f, value1.x));
    value1.y = fminf(448.0f, fmaxf(-448.0f, value1.y));
    value2.x = fminf(448.0f, fmaxf(-448.0f, value2.x));
    value2.y = fminf(448.0f, fmaxf(-448.0f, value2.y));
    value3.x = fminf(448.0f, fmaxf(-448.0f, value3.x));
    value3.y = fminf(448.0f, fmaxf(-448.0f, value3.y));
    reinterpret_cast<Fp8x8*>(output + static_cast<int64_t>(row) * inner)
        [group_col] = {static_cast<__nv_fp8x2_e4m3>(value0),
                       static_cast<__nv_fp8x2_e4m3>(value1),
                       static_cast<__nv_fp8x2_e4m3>(value2),
                       static_cast<__nv_fp8x2_e4m3>(value3)};
  }
}

struct alignas(8) Bf16x4 {
  __nv_bfloat162 low;
  __nv_bfloat162 high;
};

__global__ void geglu_bf16_packed4(
    const __nv_bfloat16* gate_up, __nv_bfloat16* output,
    int rows, int inner) {
  const int quads_per_row = inner / 4;
  const int quad_count = rows * quads_per_row;
  int quad_index = blockIdx.x * blockDim.x + threadIdx.x;
  const int stride = blockDim.x * gridDim.x;
  for (; quad_index < quad_count; quad_index += stride) {
    const int row = quad_index / quads_per_row;
    const int col_quad = quad_index - row * quads_per_row;
    const __nv_bfloat16* row_input =
        gate_up + static_cast<int64_t>(row) * 2 * inner;
    const Bf16x4 gate = reinterpret_cast<const Bf16x4*>(row_input)[col_quad];
    const Bf16x4 up =
        reinterpret_cast<const Bf16x4*>(row_input + inner)[col_quad];
    reinterpret_cast<Bf16x4*>(
        output + static_cast<int64_t>(row) * inner)[col_quad] = Bf16x4{
      __floats2bfloat162_rn(
          production_gelu(__bfloat162float(gate.low.x)) * __bfloat162float(up.low.x),
          production_gelu(__bfloat162float(gate.low.y)) * __bfloat162float(up.low.y)),
      __floats2bfloat162_rn(
          production_gelu(__bfloat162float(gate.high.x)) * __bfloat162float(up.high.x),
          production_gelu(__bfloat162float(gate.high.y)) * __bfloat162float(up.high.y))};
  }
}

__global__ void geglu_quant_interleaved256(
    const half* gate_up, __nv_fp8_e4m3* output, int rows, int inner,
    float inverse_scale) {
  size_t index = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t count = static_cast<size_t>(rows) * inner;
  if (index >= count) return;
  const int row = static_cast<int>(index / inner);
  const int col = static_cast<int>(index - static_cast<size_t>(row) * inner);
  const int tile = col / kPairColumns;
  const int within = col - tile * kPairColumns;
  const int gate_col = tile * (2 * kPairColumns) + within;
  const int up_col = gate_col + kPairColumns;
  const half* input_row = gate_up + static_cast<size_t>(row) * kFullN;
  float value = production_gelu(__half2float(input_row[gate_col])) *
      __half2float(input_row[up_col]) * inverse_scale;
  value = fminf(448.0f, fmaxf(-448.0f, value));
  output[index] = __nv_fp8_e4m3(value);
}

template <class T>
struct Identity {
  CUTLASS_HOST_DEVICE T operator()(T const& value) const { return value; }
};

template <class T>
struct ProductionGelu;

template <>
struct ProductionGelu<float> {
  CUTLASS_DEVICE float operator()(float const& value) const {
    return candidate_gelu(value);
  }
};

template <class T, int N>
struct ProductionGelu<cutlass::Array<T, N>> {
  CUTLASS_DEVICE cutlass::Array<T, N> operator()(
      cutlass::Array<T, N> const& input) const {
    cutlass::Array<T, N> output;
    ProductionGelu<T> op;
    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < N; ++i) output[i] = op(input[i]);
    return output;
  }
};

template <class T>
struct ProductionGeGlu;

struct GeGluScaleArguments {
  float alpha = 1.0f;
  float inverse_scale = 1.0f;
};

template <>
struct ProductionGeGlu<float> {
  using Arguments = GeGluScaleArguments;

  CUTLASS_DEVICE float operator()(
      float const& gate, float const& up,
      Arguments const& arguments) const {
    const float scaled_up = up * arguments.alpha;
#if APXINF_DUAL_GEGLU_ROUND_UP_HALF
    const float rounded_up = __half2float(__float2half_rn(scaled_up));
#else
    const float rounded_up = scaled_up;
#endif
    return candidate_gelu(gate) * rounded_up * arguments.inverse_scale;
  }
};

template <class T, int N>
struct ProductionGeGlu<cutlass::Array<T, N>> {
  using Arguments = GeGluScaleArguments;

  CUTLASS_DEVICE cutlass::Array<T, N> operator()(
      cutlass::Array<T, N> const& gate,
      cutlass::Array<T, N> const& up,
      Arguments const& arguments) const {
    cutlass::Array<T, N> output;
#if APXINF_DUAL_GEGLU_STREAMED_EVT
    static_assert(APXINF_DUAL_GEGLU_ROUND_UP_HALF == 0,
                  "streamed EVT currently preserves the exact float path only");
    ProductionGelu<T> gelu;
    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < N; ++i) {
      // Preserve the production arithmetic order exactly:
      // gelu(gate) * (up * alpha) * inverse_scale.
      output[i] = gelu(gate[i]) * (up[i] * arguments.alpha) *
                  arguments.inverse_scale;
    }
#else
    cutlass::Array<T, N> scaled_up;
    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < N; ++i) scaled_up[i] = up[i] * arguments.alpha;
#if APXINF_DUAL_GEGLU_ROUND_UP_HALF
    cutlass::NumericArrayConverter<
        cutlass::half_t, T, N,
        cutlass::FloatRoundStyle::round_to_nearest> to_half;
    cutlass::NumericArrayConverter<
        T, cutlass::half_t, N,
        cutlass::FloatRoundStyle::round_to_nearest> to_compute;
    cutlass::Array<T, N> rounded_up = to_compute(to_half(scaled_up));
#else
    cutlass::Array<T, N> rounded_up = scaled_up;
#endif
    ProductionGelu<T> gelu;
    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < N; ++i) {
      output[i] = gelu(gate[i]) * rounded_up[i] * arguments.inverse_scale;
    }
#endif
    return output;
  }
};

using ElementInput = cutlass::bfloat16_t;
using ElementSource = cutlass::bfloat16_t;
using ElementOutput = cutlass::bfloat16_t;
using ElementAccumulator = float;
using ElementCompute = float;
constexpr auto kRound = cutlass::FloatRoundStyle::round_to_nearest;

using GateGeluEVT = cutlass::epilogue::fusion::Sm90EVT<
    cutlass::epilogue::fusion::Sm90Compute<ProductionGelu, ElementCompute,
                                            ElementCompute, kRound>,
    cutlass::epilogue::fusion::Sm90SrcFetch<ElementSource>>;
using RoundedUpEVT = cutlass::epilogue::fusion::Sm90EVT<
    cutlass::epilogue::fusion::Sm90Compute<Identity, ElementSource,
                                            ElementCompute, kRound>,
    cutlass::epilogue::fusion::Sm90AccFetch>;
using RawUpEVT = std::conditional_t<APXINF_DUAL_GEGLU_ROUND_UP_HALF != 0, RoundedUpEVT,
                                    cutlass::epilogue::fusion::Sm90AccFetch>;
using ScaledUpEVT = cutlass::epilogue::fusion::Sm90EVT<
    cutlass::epilogue::fusion::Sm90Compute<cutlass::multiplies, ElementCompute,
                                            ElementCompute, kRound>,
    cutlass::epilogue::fusion::Sm90ScalarBroadcast<
        ElementCompute, Stride<_0, _0, int64_t>>,
    RawUpEVT>;
using GeGluCoreEVT = cutlass::epilogue::fusion::Sm90EVT<
    cutlass::epilogue::fusion::Sm90Compute<cutlass::multiplies, ElementCompute,
                                            ElementCompute, kRound>,
    GateGeluEVT, ScaledUpEVT>;
using GeGluEVTBase = cutlass::epilogue::fusion::Sm90EVT<
    cutlass::epilogue::fusion::Sm90Compute<cutlass::multiplies, ElementOutput,
                                            ElementCompute, kRound>,
    cutlass::epilogue::fusion::Sm90ScalarBroadcast<
        ElementCompute, Stride<_0, _0, int64_t>>,
    GeGluCoreEVT>;
using MonolithicGeGluEVT = cutlass::epilogue::fusion::Sm90EVT<
    cutlass::epilogue::fusion::Sm90Compute<ProductionGeGlu, ElementOutput,
                                            ElementCompute, kRound>,
    cutlass::epilogue::fusion::Sm90SrcFetch<ElementSource>,
    cutlass::epilogue::fusion::Sm90AccFetch>;
using SelectedGeGluEVT = std::conditional_t<APXINF_DUAL_GEGLU_MONOLITHIC != 0,
                                            MonolithicGeGluEVT, GeGluEVTBase>;

struct GeGluEVT : SelectedGeGluEVT {
  using SelectedGeGluEVT::SelectedGeGluEVT;
};

struct GeGluOperation : cutlass::epilogue::fusion::FusionOperation {
  using ElementOutput = apxinf::cuda_new::cutlass_ops::bf16_dual_geglu_detail::ElementOutput;
  using ElementCompute = apxinf::cuda_new::cutlass_ops::bf16_dual_geglu_detail::ElementCompute;
  using ElementSource = apxinf::cuda_new::cutlass_ops::bf16_dual_geglu_detail::ElementSource;
  static constexpr bool IsSourceSupported = true;
};

}  // namespace apxinf::cuda_new::cutlass_ops::bf16_dual_geglu_detail

namespace cutlass::epilogue::fusion {
template <>
struct FusionCallbacksTraits<apxinf::cuda_new::cutlass_ops::bf16_dual_geglu_detail::GeGluEVT> {
  using DispatchPolicy = void;
  using Callbacks = apxinf::cuda_new::cutlass_ops::bf16_dual_geglu_detail::GeGluEVT;
  using Operation = apxinf::cuda_new::cutlass_ops::bf16_dual_geglu_detail::GeGluOperation;
  using CtaTile_MNK = void;
  using EpilogueTile_MN = void;
  using ElementCompute = apxinf::cuda_new::cutlass_ops::bf16_dual_geglu_detail::ElementCompute;
};
}  // namespace cutlass::epilogue::fusion

namespace apxinf::cuda_new::cutlass_ops::bf16_dual_geglu_detail {

template <class TileShape, class ClusterShape>
struct FusedUpGeGlu {
  using LayoutA = cutlass::layout::RowMajor;
  using LayoutB = cutlass::layout::RowMajor;
  using LayoutC = cutlass::layout::RowMajor;
  using LayoutD = cutlass::layout::RowMajor;
  static constexpr int AlignmentInput = 16;
  static constexpr int AlignmentC = 8;
  static constexpr int AlignmentD = 16;
  using EpilogueTile = std::conditional_t<
      APXINF_DUAL_GEGLU_LEGACY_EPI_M == 0,
      cutlass::epilogue::collective::EpilogueTileAuto,
      Shape<Int<APXINF_DUAL_GEGLU_LEGACY_EPI_M>, Int<APXINF_DUAL_GEGLU_LEGACY_EPI_N>>>;
  using EpilogueSchedule = std::conditional_t<
      APXINF_DUAL_GEGLU_LEGACY_EPI_M == 0,
      cutlass::epilogue::collective::EpilogueScheduleAuto,
      cutlass::epilogue::TmaWarpSpecialized1Sm>;
  using CollectiveEpilogue =
      typename cutlass::epilogue::collective::CollectiveBuilder<
          cutlass::arch::Sm100, cutlass::arch::OpClassTensorOp, TileShape,
          ClusterShape, EpilogueTile,
          ElementAccumulator, ElementCompute, ElementSource, LayoutC,
          AlignmentC, ElementOutput, LayoutD, AlignmentD,
          EpilogueSchedule,
          GeGluEVT>::CollectiveOp;
#if APXINF_DUAL_GEGLU_MAINLOOP_SCHEDULE == 0
  using MainloopSchedule = cutlass::gemm::collective::KernelScheduleAuto;
#elif APXINF_DUAL_GEGLU_MAINLOOP_SCHEDULE == 1
  using MainloopSchedule = cutlass::gemm::KernelTmaWarpSpecialized1SmSm100;
#elif APXINF_DUAL_GEGLU_MAINLOOP_SCHEDULE == 2
  using MainloopSchedule = cutlass::gemm::KernelTmaWarpSpecialized2SmSm100;
#else
#error "unsupported APXINF_DUAL_GEGLU_MAINLOOP_SCHEDULE"
#endif
#if APXINF_DUAL_GEGLU_STAGE_COUNT == 0
  using MainloopStages = cutlass::gemm::collective::StageCountAutoCarveout<
      static_cast<int>(sizeof(typename CollectiveEpilogue::SharedStorage))>;
#else
  using MainloopStages =
      cutlass::gemm::collective::StageCount<APXINF_DUAL_GEGLU_STAGE_COUNT>;
#endif
  using CollectiveMainloop =
      typename cutlass::gemm::collective::CollectiveBuilder<
          cutlass::arch::Sm100, cutlass::arch::OpClassTensorOp, ElementInput,
          LayoutA, AlignmentInput, ElementInput, LayoutB, AlignmentInput,
          ElementAccumulator, TileShape, ClusterShape,
          MainloopStages, MainloopSchedule>::CollectiveOp;
  using Kernel = cutlass::gemm::kernel::GemmUniversal<
      Shape<int, int, int, int>, CollectiveMainloop, CollectiveEpilogue, void>;
  using Device = cutlass::gemm::device::GemmUniversalAdapter<Kernel>;
};

// --- The two epilogue contracts --------------------------------------------
//
// Both consume the same N512 two-region TMEM accumulator and the same
// physically interleaved `[K, 2I]` B operand. They differ in the accepted
// problem shape, the rendezvous element type (which fixes how many roundings
// happen) and the activation.

struct GegluContract {
  static constexpr int kI = kN;
  static constexpr int kFullI = kFullN;
  static constexpr int kDepth = kK;
  // M128 x N512, pinned: this contract is bit-pinned against a different AOT
  // reference and has not been re-verified at M256. See `SwigluContract`.
  static constexpr int kTileM = APXINF_DUAL_GEGLU_WIDE_TILE_M;
  static constexpr int kStages = APXINF_DUAL_GEGLU_WIDE_STAGE_COUNT;
  // Off, deliberately. The hoist is semantically neutral (it replaces an
  // all-true `copy_if` with a `copy`), but this contract's only gate is a
  // pi0fast end-to-end run that report 28 could not execute, so it keeps the
  // exact store path it was last verified with.
  static constexpr bool kHoistFullTilePredicate = false;
  static constexpr bool valid_m(int m) { return valid_production_m(m); }
  // GeGLU rounds gate and up to BF16 on the way out of TMEM and rounds the
  // product again at the store: two roundings, which is what its reference
  // does.
  using ElementRendezvous = cutlass::bfloat16_t;
  CUTLASS_DEVICE static ElementRendezvous widen(float accumulator, float alpha) {
    return cutlass::bfloat16_t(accumulator * alpha);
  }
  CUTLASS_DEVICE static ElementOutput combine(ElementRendezvous gate,
                                              ElementRendezvous up) {
    return ElementOutput(production_gelu(static_cast<float>(gate)) *
                         static_cast<float>(up));
  }
};

struct SwigluContract {
  // Fixed-shape BF16 SwiGLU: y[3387,9216] from x[3387,2560] and
  // W[18432,2560], with the weight's gate half followed by its up half.
  static constexpr int kI = 9216;
  static constexpr int kFullI = 2 * kI;
  static constexpr int kDepth = 2560;
  static_assert(kI % kPairColumns == 0, "interleave must divide I");
  // M256 x N512, i.e. the AOT kernel's MMA_M.  The 2SM BF16 UMMA atom issues
  // one `UTCHMMA.2CTA` per (K-step x MMA_N) whatever its M, so an M256 atom
  // retires twice the FLOPs per tensor-pipe instruction that an M128 one does.
  // At M128 this operator issued 311,040 tensor instructions against the AOT
  // kernel's 161,280 for the same GEMM; at M256 it issues 161,280. Report 28.
  static constexpr int kTileM = APXINF_DUAL_GEGLU_SWIGLU_TILE_M;
  static constexpr int kStages = APXINF_DUAL_GEGLU_SWIGLU_STAGE_COUNT;
  // On. Both branches are covered by `qwen_drive_bf16_swiglu_equivalence`: at
  // M=3387 over a 256-row tile, M tiles 0-12 take the unpredicated store and
  // tile 13 (rows 3328-3583) takes the predicated one, which is what leaves
  // `[3387, 3584)` at zero.
  static constexpr bool kHoistFullTilePredicate = true;
  static constexpr bool valid_m(int m) { return m == 3387; }
  // SwiGLU keeps both operands in FP32 through the rendezvous: the reference
  // rounds exactly once, at the store. Rounding here as GeGLU does would be a
  // second rounding and is not bit-exact.
  using ElementRendezvous = float;
  CUTLASS_DEVICE static ElementRendezvous widen(float accumulator, float) {
    return accumulator;
  }
  CUTLASS_DEVICE static ElementOutput combine(ElementRendezvous gate,
                                              ElementRendezvous up) {
    return swiglu_store(quack_swiglu(gate, up));
  }
};

static_assert(SwigluContract::valid_m(3387));
static_assert(!SwigluContract::valid_m(3386));
static_assert(!SwigluContract::valid_m(3388));

// MiniCPM5-2B SwiGLU: hidden 2048, intermediate 6144. Same physical
// `[K, 2I]` `[gate256, up256]` weight contract as `SwigluContract`, but the
// epilogue reproduces `swiglu_bf16_kernel<false>` instead of the AOT kernel,
// because the MiniCPM5 prefill dispatch switches between this fused operator
// and the two-step `gate_up` projection + `silu_mul_rows_into` at a fixed M
// threshold. Those two paths must produce the same tokens, so this epilogue
// keeps the two-step path's BF16 boundaries (see `baseline_swiglu`); the
// single store rounding `SwigluContract` uses is a different pipeline.
//
// Tile-aligned M only. Every MiniCPM5 prefill length is a multiple of the
// 256-row tile, so the epilogue never takes its predicated tail and the caller
// never needs a padded staging buffer -- which matters here, because that
// buffer costs a full M x I device-to-device copy per layer (805 MB per layer
// at 64K, ~124 ms over 42 layers).
struct SwigluMiniCpm5Contract {
  static constexpr int kI = 6144;
  static constexpr int kFullI = 2 * kI;
  static constexpr int kDepth = 2048;
  static_assert(kI % kPairColumns == 0, "interleave must divide I");
  static constexpr int kTileM = APXINF_DUAL_GEGLU_SWIGLU_TILE_M;
  static constexpr int kStages = APXINF_DUAL_GEGLU_SWIGLU_STAGE_COUNT;
  static constexpr bool kHoistFullTilePredicate = true;
  static constexpr bool valid_m(int m) { return m > 0 && m % kTileM == 0; }
  // Both operands arrive as FP32 accumulators; `baseline_swiglu` rounds each
  // of them to BF16 before the nonlinearity, exactly as the two-step path's
  // BF16 projection store does.
  using ElementRendezvous = float;
  CUTLASS_DEVICE static ElementRendezvous widen(float accumulator, float) {
    return accumulator;
  }
  CUTLASS_DEVICE static ElementOutput combine(ElementRendezvous gate,
                                              ElementRendezvous up) {
    return swiglu_store(baseline_swiglu(gate, up));
  }
};

static_assert(SwigluMiniCpm5Contract::valid_m(2048));
static_assert(SwigluMiniCpm5Contract::valid_m(65536));
static_assert(!SwigluMiniCpm5Contract::valid_m(3387));
static_assert(!SwigluMiniCpm5Contract::valid_m(0));

template <class TileShape, class ClusterShape, class Contract = GegluContract>
struct WidePairGemm {
  using LayoutA = cutlass::layout::RowMajor;
  using LayoutB = cutlass::layout::RowMajor;
  using LayoutD = cutlass::layout::RowMajor;
  static constexpr int AlignmentInput = 16;
  static constexpr int AlignmentOutput = 8;
  // SM100's physical BF16 2SM UMMA atom is limited to N<=256.  The ordinary
  // builder incorrectly tries to create one N512 atom and fails statically.
  // Build a legal N256 atom first, then let CollectiveMma partition the N512
  // tile into two MMA_N regions.  One shared A descriptor/stage feeds both
  // N256 B regions and cute::gemm iterates the resulting MMA_N mode.
  //
  // The atom's M must track the tile's M, not be pinned at 128.  `UTCHMMA`
  // issue count is one per (k-step x MMA_N) regardless of the atom's M, so an
  // M128 atom under an M256 tile would double MMA_M and double the tensor-pipe
  // instruction count for identical FLOPs.  Report 28 measured exactly that:
  // the pinned M128 atom issued 1.93x the AOT kernel's `UTCHMMA.2CTA`.
  static constexpr int kTileM = size<0>(TileShape{});
  static constexpr int kTileN = size<1>(TileShape{});
  static constexpr int kTileK = size<2>(TileShape{});
  using LegalAtomTile = Shape<Int<kTileM>, Int<kTileN / 2>, Int<kTileK>>;
  static_assert(kTileM == 128 || kTileM == 256,
                "the SM100 BF16 2SM UMMA atom accepts only M128 or M256");
  static_assert(kTileN / 2 <= 256,
                "the SM100 BF16 2SM UMMA atom is limited to N<=256");
  // TMEM is 128 rows x 512 columns of 32 bits and the FP32 accumulator costs
  // one column per logical N.  A CTA of a 2SM pair owns TileM/2 x TileN of it,
  // so the number of accumulator stages that fit is fixed by the tile and must
  // not be hard-coded: an M256 x N512 tile fills TMEM exactly once.
  static constexpr int kAccumulatorStages =
      (128 * 512) / ((kTileM / 2) * kTileN);
  static_assert(kAccumulatorStages >= 1,
                "the accumulator for this tile does not fit in TMEM");
  // D8 streamed tile: one owner warp holds only eight FP32 accumulator values
  // per lane at a time. Gate and up rendezvous as FP16 in 1 KiB of shared
  // memory instead of co-residing as complete 64x64 register fragments.
  using PairedEpilogueTile =
      Shape<Int<APXINF_DUAL_GEGLU_EPI_M>, Int<APXINF_DUAL_GEGLU_EPI_N>>;
  using EpilogueSeedOperation = cutlass::epilogue::fusion::ScaledAcc<
      ElementOutput, float, float>;
  // Ask the supported physical-N256 builder only for its proven TMEM load op,
  // epilogue tile and row-major stride types.  The generated operation is not
  // invoked: PairedEpilogue below owns the full store semantics.
  using PhysicalNoSmemEpilogue =
      typename cutlass::epilogue::collective::CollectiveBuilder<
          cutlass::arch::Sm100, cutlass::arch::OpClassTensorOp,
          LegalAtomTile, ClusterShape, PairedEpilogueTile,
          float, float, void, LayoutD, AlignmentOutput, ElementOutput,
          LayoutD, AlignmentOutput,
          cutlass::epilogue::NoSmemWarpSpecialized2Sm,
          EpilogueSeedOperation>::CollectiveOp;

  class PairedEpilogue {
   public:
    using DispatchPolicy = cutlass::epilogue::Sm100NoSmem;
    using EpilogueTile = typename PhysicalNoSmemEpilogue::EpilogueTile;
    using ElementC = void;
    using StrideC = typename PhysicalNoSmemEpilogue::StrideC;
    using ElementD = ElementOutput;
    using StrideD = typename PhysicalNoSmemEpilogue::StrideD;
    using CopyOpT2R = typename PhysicalNoSmemEpilogue::CopyOpT2R;
    using ThreadEpilogueOp =
        typename PhysicalNoSmemEpilogue::ThreadEpilogueOp;
    using GmemTiledCopyC = void;
    using GmemTiledCopyD = void;

    static constexpr int ThreadCount = 128;
    static constexpr uint32_t TmaTransactionBytes = 0;
    // The ownership trace for the legal 64x64 epilogue proves that Gate and
    // Up always have the same owner warp for each logical tile.  The register
    // path therefore needs no inter-warp shared rendezvous at all.  Retain a
    // one-element placeholder because an empty Array is not portable C++.
    static constexpr int RendezvousElements =
        APXINF_DUAL_GEGLU_REGISTER_RENDEZVOUS ? 1 : size(EpilogueTile{});
    static constexpr int RendezvousStages = APXINF_DUAL_GEGLU_DOUBLE_BUFFER ? 2 : 1;
    struct SharedStorage {
      // The rendezvous element type comes from the contract: GeGLU may round
      // to BF16 here, SwiGLU must not (it would be a second rounding).
      alignas(128) cutlass::Array<
          typename Contract::ElementRendezvous,
          RendezvousElements * RendezvousStages> gate;
      alignas(128) cutlass::Array<
          typename Contract::ElementRendezvous,
          RendezvousElements * RendezvousStages> up;
    };

    struct Arguments {
      float alpha = 1.0f;
      float inverse_scale = 1.0f;
      ElementD* ptr_D = nullptr;
      StrideD dD{};
    };
    using Params = Arguments;

    template <class ProblemShape>
    static constexpr Params to_underlying_arguments(
        ProblemShape const&, Arguments const& args, void*) {
      return args;
    }
    template <class ProblemShape>
    static size_t get_workspace_size(ProblemShape const&, Arguments const&) {
      return 0;
    }
    template <class ProblemShape>
    static cutlass::Status initialize_workspace(
        ProblemShape const&, Arguments const&, void*, cudaStream_t,
        cutlass::CudaHostAdapter* = nullptr) {
      return cutlass::Status::kSuccess;
    }
    template <class ProblemShape>
    static bool can_implement(ProblemShape const& problem_shape,
                              Arguments const& args) {
      auto shape = append<4>(problem_shape, 1);
      auto [m, n, k, l] = shape;
      // `n` is the logical full N of the paired problem, i.e. 2 * I.
      bool exact_shape = Contract::valid_m(m) && n == Contract::kFullI &&
                         k == Contract::kDepth && l == 1;
      bool valid_args = args.ptr_D != nullptr && std::isfinite(args.alpha) &&
                        std::isfinite(args.inverse_scale);
      return exact_shape && valid_args;
    }

    CUTLASS_DEVICE PairedEpilogue(Params const& params, SharedStorage& shared)
        : params_(params), shared_(&shared) {}

    template <bool ReuseTmem = false, class AccumulatorPipeline,
              class AccumulatorPipelineState, class ProblemShapeMNKL,
              class CtaTileMNK, class CtaCoordMNKL, class AccEngine,
              class AccLayout>
    CUTLASS_DEVICE auto operator()(
        AccumulatorPipeline acc_pipeline,
        AccumulatorPipelineState acc_pipe_consumer_state,
        ProblemShapeMNKL problem_shape_mnkl, CtaTileMNK cta_tile_mnk,
        CtaCoordMNKL cta_coord_mnkl,
        cute::Tensor<AccEngine, AccLayout> accumulators, SharedStorage&) {
      using namespace cute;
      using Accumulator = typename AccEngine::value_type;
      static_assert(is_tmem<AccEngine>::value,
                    "paired epilogue requires TMEM accumulators");
      static_assert(rank(AccLayout{}) == 3,
                    "expected [MMA,MMA_M,MMA_N] accumulator layout");
      static_assert(size<1>(AccLayout{}) == 1,
                    "paired epilogue requires MMA_M extent one");
      static_assert(size<2>(AccLayout{}) == 2,
                    "paired epilogue requires gate/up MMA_N extent two");
      static_assert(rank(ProblemShapeMNKL{}) == 4);
      static_assert(rank(CtaCoordMNKL{}) == 4);
      static_assert(!ReuseTmem,
                    "D0 deliberately gates out overlapping-TMEM scheduling");

      auto [M, N_full, K, L] = problem_shape_mnkl;
      auto [m_coord, n_coord, k_coord, l_coord] = cta_coord_mnkl;
      auto compact_problem = make_shape(M, N_full / 2, L);
      auto compact_cta_tile = make_shape(get<0>(cta_tile_mnk),
                                         shape_div(get<1>(cta_tile_mnk), _2{}));
      auto compact_coord = make_coord(m_coord, n_coord, l_coord);

      Tensor mD = make_tensor(make_gmem_ptr(params_.ptr_D), compact_problem,
                              append<3>(params_.dD, _0{}));
      Tensor gD = local_tile(mD, compact_cta_tile, compact_coord);
      Tensor gD_epi = flat_divide(gD, EpilogueTile{});

      // The logical N512 mainloop is physically N256 x MMA_N=2.  Both slices
      // have identical M/N layouts and therefore share one T2R partition.
      Tensor tGate = accumulators(make_coord(_, _), _0{}, _0{});
      Tensor tUp = accumulators(make_coord(_, _), _0{}, _1{});
      Tensor tGate_epi = flat_divide(tGate, EpilogueTile{});
      Tensor tUp_epi = flat_divide(tUp, EpilogueTile{});
      // Build both ownership maps explicitly.  MMA_N0 and MMA_N1 may reside in
      // different TMEM subpartitions, so a warp must never blindly load both.
      auto gate_warp_partitioner =
          make_tmem_warp_partitioner(tGate_epi(_, _, _0{}, _0{}));
      auto up_warp_partitioner =
          make_tmem_warp_partitioner(tUp_epi(_, _, _0{}, _0{}));
      static_assert(size(typename decltype(gate_warp_partitioner)::TiledLayout_TV{}) <= 4);
      static_assert(size(typename decltype(up_warp_partitioner)::TiledLayout_TV{}) <= 4);
      auto tiled_t2r = make_tmem_copy(CopyOpT2R{},
                                      tGate_epi(_, _, _0{}, _0{}));
      int thread_idx = threadIdx.x % ThreadCount;
      int warp_idx = thread_idx / 32;
      auto thread_t2r = tiled_t2r.get_slice(thread_idx);
      Tensor tTR_tGate = thread_t2r.partition_S(tGate_epi);
      Tensor tTR_tUp = thread_t2r.partition_S(tUp_epi);
      Tensor tTR_gD = thread_t2r.partition_D(gD_epi);
      Tensor rAcc = make_tensor<Accumulator>(
          shape(tTR_gD(_, _, _, _0{}, _0{})));
      Tensor rGate = make_tensor<typename Contract::ElementRendezvous>(shape(rAcc));
      Tensor rUp = make_tensor<typename Contract::ElementRendezvous>(shape(rAcc));
      Tensor rD = make_tensor<ElementD>(shape(rAcc));

      Tensor coordD = make_identity_tensor(compact_problem);
      Tensor cD = local_tile(coordD, compact_cta_tile, compact_coord);
      Tensor tTR_cD = thread_t2r.partition_D(flat_divide(cD, EpilogueTile{}));
      constexpr auto common_layout =
          decltype(max_common_layout(tTR_gD(_, _, _, _0{}, _0{}), rD)){};
      constexpr int Vector = cute::min(Int<AlignmentOutput>{},
                                       size(common_layout));
      using VectorType = uint_bit_t<Vector * sizeof_bits_v<ElementD>>;

      constexpr int NumEpiM = CUTE_STATIC_V(size<3>(tTR_tGate));
      constexpr int NumEpiN = CUTE_STATIC_V(size<4>(tTR_tGate));
      // Whether every element of this CTA's output tile is inside the problem,
      // decided once from the tile's own last coordinate rather than from an
      // arithmetic restatement of the tiling.
      //
      // Measured, not assumed, why this is worth a branch: with the
      // per-element `elem_less` predicate always built, the epilogue's
      // coordinate and compare arithmetic costs ~6.9 extra instructions per
      // output element against the AOT kernel's store path -- report 28's pipe
      // breakdown is pipe_alu 3.19x and pipe_fma 1.98x with pipe_xu at exactly
      // 1.000x, i.e. the activation itself is already at parity and all of the
      // excess is addressing.  At M=3387 over a 256-row tile only 1 of 14 M
      // tiles is partial and N divides exactly, so 13 of 14 CTAs can store
      // unpredicated.  The partial tile keeps the predicate, and that is what
      // leaves the `[M, PADDED_M)` tail the down projection reads at zero.
      const bool whole_tile_in_bounds =
          Contract::kHoistFullTilePredicate &&
          elem_less(cD(size(cD) - 1), compact_problem);
      auto synchronize = []() CUTLASS_LAMBDA_FUNC_INLINE {
        cutlass::arch::NamedBarrier::sync(
            ThreadCount,
            cutlass::arch::ReservedNamedBarriers::EpilogueBarrier);
      };
      for (int epi_n = 0; epi_n < NumEpiN; ++epi_n) {
        for (int epi_m = 0; epi_m < NumEpiM; ++epi_m) {
          int linear_epi = epi_n * NumEpiM + epi_m;
          int rendezvous_stage =
              APXINF_DUAL_GEGLU_DOUBLE_BUFFER ? (linear_epi & 1) : 0;
          Tensor sGate = make_tensor(
              make_smem_ptr(shared_->gate.data() +
                            rendezvous_stage * RendezvousElements),
              make_layout(EpilogueTile{}));
          Tensor sUp = make_tensor(
              make_smem_ptr(shared_->up.data() +
                            rendezvous_stage * RendezvousElements),
              make_layout(EpilogueTile{}));
          Tensor tTR_sGate = thread_t2r.partition_D(sGate);
          Tensor tTR_sUp = thread_t2r.partition_D(sUp);
          Tensor tGateTile = tTR_tGate(_, _, _, epi_m, epi_n);
          Tensor tUpTile = tTR_tUp(_, _, _, epi_m, epi_n);
          int gate_owner = (tGateTile.data().dp_ / 32) % 4;
          int up_owner = (tUpTile.data().dp_ / 32) % 4;
          assert(gate_owner >= 0 && gate_owner < 4);
          assert(up_owner >= 0 && up_owner < 4);
#if APXINF_DUAL_GEGLU_TRACE_OWNERS
          if (blockIdx.x == 0 && blockIdx.y == 0 && blockIdx.z == 0 &&
              thread_idx == 0) {
            printf("dual_geglu_owner linear=%d epi_m=%d epi_n=%d gate=%d up=%d\\n",
                   linear_epi, epi_m, epi_n, gate_owner, up_owner);
          }
#endif

#if APXINF_DUAL_GEGLU_REGISTER_RENDEZVOUS
          // Runtime ownership tracing established the fixed sequence
          // (gate,up)=(0,0),(0,0),(2,2),(2,2).  Keep the equality as a device
          // fail-close: if a future CUTLASS layout changes ownership we must
          // not silently issue an illegal TMEM load.
          assert(gate_owner == up_owner);
          if (warp_idx == gate_owner) {
            copy(tiled_t2r, tGateTile, rAcc);
            CUTLASS_PRAGMA_UNROLL
            for (int i = 0; i < size(rAcc); ++i) {
              rGate(i) = Contract::widen(rAcc(i), params_.alpha);
            }
            copy(tiled_t2r, tUpTile, rAcc);
            CUTLASS_PRAGMA_UNROLL
            for (int i = 0; i < size(rAcc); ++i) {
              rUp(i) = Contract::widen(rAcc(i), params_.alpha);
            }
            CUTLASS_PRAGMA_UNROLL
            for (int i = 0; i < size(rD); ++i) {
              rD(i) = Contract::combine(rGate(i), rUp(i));
            }

            Tensor dst = recast<VectorType>(
                coalesce(tTR_gD(_, _, _, epi_m, epi_n)));
            Tensor src = recast<VectorType>(coalesce(rD));
            if (whole_tile_in_bounds) {
              copy(src, dst);
            } else {
              Tensor coord = tTR_cD(_, _, _, epi_m, epi_n);
              Tensor pred = lazy::transform(
                  coord, [&](auto const& c) CUTLASS_LAMBDA_FUNC_INLINE {
                    return elem_less(c, compact_problem);
                  });
              Tensor vec_pred = tensor<1>(zipped_divide(
                  coalesce(pred), common_layout.compose(Int<Vector>{})));
              copy_if(vec_pred, src, dst);
            }
          }
#else
          if (warp_idx == gate_owner) {
            copy(tiled_t2r, tGateTile, rAcc);
            CUTLASS_PRAGMA_UNROLL
            for (int i = 0; i < size(rAcc); ++i) {
              rGate(i) = Contract::widen(rAcc(i), params_.alpha);
            }
            copy(rGate, tTR_sGate);
          }
          if (warp_idx == up_owner) {
            copy(tiled_t2r, tUpTile, rAcc);
            CUTLASS_PRAGMA_UNROLL
            for (int i = 0; i < size(rAcc); ++i) {
              rUp(i) = Contract::widen(rAcc(i), params_.alpha);
            }
            copy(rUp, tTR_sUp);
          }
          cutlass::arch::fence_view_async_shared();
          synchronize();

          bool last = epi_m == NumEpiM - 1 && epi_n == NumEpiN - 1;
          if (last) {
            cutlass::arch::fence_view_async_tmem_load();
            acc_pipeline.consumer_release(acc_pipe_consumer_state);
            ++acc_pipe_consumer_state;
          }

          // Gate owner is the output consumer. Its register view addresses the
          // same D8 coordinates populated by both owner warps in shared.
          if (warp_idx == gate_owner) {
            copy(tTR_sGate, rGate);
            copy(tTR_sUp, rUp);
            CUTLASS_PRAGMA_UNROLL
            for (int i = 0; i < size(rD); ++i) {
              rD(i) = Contract::combine(rGate(i), rUp(i));
            }

            Tensor dst = recast<VectorType>(
                coalesce(tTR_gD(_, _, _, epi_m, epi_n)));
            Tensor src = recast<VectorType>(coalesce(rD));
            if (whole_tile_in_bounds) {
              copy(src, dst);
            } else {
              Tensor coord = tTR_cD(_, _, _, epi_m, epi_n);
              Tensor pred = lazy::transform(
                  coord, [&](auto const& c) CUTLASS_LAMBDA_FUNC_INLINE {
                    return elem_less(c, compact_problem);
                  });
              Tensor vec_pred = tensor<1>(zipped_divide(
                  coalesce(pred), common_layout.compose(Int<Vector>{})));
              copy_if(vec_pred, src, dst);
            }
          }
          if constexpr (!APXINF_DUAL_GEGLU_DOUBLE_BUFFER) {
            synchronize();
          }
#endif
        }
      }
#if APXINF_DUAL_GEGLU_REGISTER_RENDEZVOUS
      // Non-owner warps skip most of the loop and could otherwise release the
      // accumulator pipeline while owner warp 2 is still reading TMEM.  One
      // final full-CTA rendezvous is sufficient: it covers every TMEM read,
      // every output store, and the persistent CTA's next work tile.
      synchronize();
      cutlass::arch::fence_view_async_tmem_load();
      acc_pipeline.consumer_release(acc_pipe_consumer_state);
      ++acc_pipe_consumer_state;
#else
      // With ping-pong shared buffers, barrier i+1 proves consumer i finished
      // before producers can reuse buffer i at i+2. One final rendezvous is
      // still required before a persistent CTA advances to its next work tile.
      if constexpr (APXINF_DUAL_GEGLU_DOUBLE_BUFFER) {
        synchronize();
      }
#endif
      return make_tuple(acc_pipe_consumer_state);
    }

   private:
    Params const& params_;
    SharedStorage* shared_;
  };

  using CollectiveEpilogue =
      cutlass::epilogue::collective::detail::Sm100TmaWarpSpecializedAdapter<
          PairedEpilogue>;
  using AtomCollective =
      typename cutlass::gemm::collective::CollectiveBuilder<
          cutlass::arch::Sm100, cutlass::arch::OpClassTensorOp, ElementInput,
          LayoutA, AlignmentInput, ElementInput, LayoutB, AlignmentInput,
          float, LegalAtomTile, ClusterShape,
          cutlass::gemm::collective::StageCount<Contract::kStages>,
          cutlass::gemm::KernelTmaWarpSpecialized2SmSm100>::CollectiveOp;
  using DispatchPolicy = cutlass::gemm::MainloopSm100TmaUmmaWarpSpecialized<
      Contract::kStages, 2, kAccumulatorStages, ClusterShape>;
  using CollectiveMainloop = cutlass::gemm::collective::CollectiveMma<
      DispatchPolicy, TileShape,
      ElementInput, typename AtomCollective::StrideA,
      ElementInput, typename AtomCollective::StrideB,
      typename AtomCollective::TiledMma,
      typename AtomCollective::GmemTiledCopyA,
      typename AtomCollective::SmemLayoutAtomA,
      typename AtomCollective::SmemCopyAtomA,
      typename AtomCollective::TransformA,
      typename AtomCollective::GmemTiledCopyB,
      typename AtomCollective::SmemLayoutAtomB,
      typename AtomCollective::SmemCopyAtomB,
      typename AtomCollective::TransformB>;
  using Kernel = cutlass::gemm::kernel::GemmUniversal<
      Shape<int, int, int, int>, CollectiveMainloop, CollectiveEpilogue, void>;
  using Device = cutlass::gemm::device::GemmUniversalAdapter<Kernel>;
};

// --- Tile-scheduler rasterization ------------------------------------------
//
// `GemmUniversal` defaults to `PersistentTileSchedulerSm100` with
// `RasterOrderOptions::Heuristic` and `max_swizzle_size = 0`. The heuristic
// picks `AlongN` as soon as `tiles_m > tiles_n`; here
// `tiles_n = kFullI / 512 = 24`, so that happens between M=4096 and M=8192.
// With no swizzle `AlongN` walks N fastest, every M tile streams the whole
// 50 MB weight, and the fused kernel collapses from 144 to 50 TFLOPS
// (`reports/p4_mlp_ab.md` §0.5).
//
// Under `AlongM` the swizzle groups S consecutive N tiles per M row, so the
// weight band the group streams (S * 512 * K * 2 bytes, 2 MB per column tile)
// stays resident across the M rows that follow it.
//
// Changing the raster only reorders which CTA computes which tile; no tile
// changes its K accumulation order, so the result is bit-identical.
enum class RasterChoice { Heuristic, AlongM, AlongN };

struct RasterPolicy {
  RasterChoice choice = RasterChoice::Heuristic;
  int max_swizzle_size = 0;
};

// Production rule, from the 2026-12-08 Thor sweep over the six prefill
// shapes (`devlocal/minicpm5-thor-prefill/reports/pb_raster.md`). `AlongM`
// with a group at every length: the unswizzled heuristic is best only at
// <=4K, and the measured optimum narrows from S=8 at 8K to S=4 at 16K and
// S=2 at 32K/64K as the activation stream grows.
inline RasterPolicy production_raster_policy(int m, int full_n) {
  (void)full_n;
  const int tiles_m = m / 256;
  RasterPolicy policy;
  policy.choice = RasterChoice::AlongM;
  if (tiles_m <= 16) {
    policy.max_swizzle_size = 0;  // unswizzled AlongM (the old heuristic)
  } else if (tiles_m <= 32) {
    policy.max_swizzle_size = 8;
  } else if (tiles_m <= 64) {
    policy.max_swizzle_size = 4;
  } else {
    policy.max_swizzle_size = 2;
  }
  return policy;
}

// Measurement knob, parsed per launch (a host-side `getenv`, no stream
// interaction, so one process can sweep). Values:
//   auto | m | n | m:<swizzle> | n:<swizzle>
inline RasterPolicy raster_policy_for(int m, int full_n) {
  RasterPolicy policy = production_raster_policy(m, full_n);
  char const* value = std::getenv("APXINF_DUAL_GEGLU_SCHED");
  if (value == nullptr || *value == '\0' || std::strcmp(value, "auto") == 0) {
    return policy;
  }
  policy.choice = (*value == 'n') ? RasterChoice::AlongN : RasterChoice::AlongM;
  policy.max_swizzle_size = 1;
  if (char const* colon = std::strchr(value, ':')) {
    int parsed = std::atoi(colon + 1);
    policy.max_swizzle_size = parsed > 1 ? parsed : 1;
  }
  // The swizzle group must divide the cluster count along the major axis or
  // the last group would alias tiles. Fall back to no grouping.
  int tiles = policy.choice == RasterChoice::AlongM ? m / 256 : full_n / 512;
  if (policy.max_swizzle_size > 1 && tiles % policy.max_swizzle_size != 0) {
    policy.max_swizzle_size = 1;
  }
  return policy;
}

// One launch body for both contracts. Every operand pointer is captured by
// `initialize`, so the adapter is constructed per call rather than cached.
template <class Contract, class ClusterShape>
int launch_wide_pair(
    const void* activation, const void* interleaved_weight, void* output,
    int m, int n, int k, int full_n, cudaStream_t stream) {
  using Gemm = WidePairGemm<Shape<Int<Contract::kTileM>, _512, _64>,
                            ClusterShape, Contract>;
  using Device = typename Gemm::Device;
  using Kernel = typename Gemm::Kernel;
  using StrideA = typename Kernel::StrideA;
  using StrideB = typename Kernel::StrideB;
  using StrideD = typename Kernel::StrideD;
  StrideA stride_a = cutlass::make_cute_packed_stride(
      StrideA{}, cute::make_shape(m, k, 1));
  StrideB stride_b = cutlass::make_cute_packed_stride(
      StrideB{}, cute::make_shape(full_n, k, 1));
  StrideD stride_d = cutlass::make_cute_packed_stride(
      StrideD{}, cute::make_shape(m, n, 1));
  typename Kernel::MainloopArguments mainloop{
      static_cast<ElementInput const*>(activation), stride_a,
      static_cast<ElementInput const*>(interleaved_weight), stride_b};
  typename Kernel::EpilogueArguments epilogue{
      1.0f, 1.0f, static_cast<ElementOutput*>(output), stride_d};
  cutlass::KernelHardwareInfo hardware;
  cudaError_t cuda_status = cudaDeviceGetAttribute(
      &hardware.sm_count, cudaDevAttrMultiProcessorCount, 0);
  if (cuda_status != cudaSuccess) return -8;
  typename Kernel::TileSchedulerArguments scheduler{};
  {
    RasterPolicy policy = raster_policy_for(m, full_n);
    using OrderOptions = typename Kernel::TileScheduler::RasterOrderOptions;
    scheduler.max_swizzle_size = policy.max_swizzle_size;
    scheduler.raster_order = policy.choice == RasterChoice::AlongM
                                 ? OrderOptions::AlongM
                                 : policy.choice == RasterChoice::AlongN
                                       ? OrderOptions::AlongN
                                       : OrderOptions::Heuristic;
  }
  typename Kernel::Arguments arguments{
      cutlass::gemm::GemmUniversalMode::kGemm,
      {m, full_n, k, 1}, mainloop, epilogue, hardware, scheduler};
  Device operation;
  if (operation.can_implement(arguments) != cutlass::Status::kSuccess) return -1;
  if (operation.get_workspace_size(arguments) != 0) return -4;
  if (operation.initialize(arguments, nullptr, stream) != cutlass::Status::kSuccess)
    return -2;
  return operation.run(stream) == cutlass::Status::kSuccess ? 0 : -3;
}

// Production entry: exact BF16 M522/M533 language Gate/Up only. The input weight
// must already use the physical [gate256,up256] column order validated by the
// load-time raw-bit oracle. This path allocates no workspace and launches one
// graph-capturable node.
int production_dual_geglu_bf16(
    const void* activation, const void* interleaved_weight, void* output,
    int m, int n, int k, int full_n, cudaStream_t stream) {
  if (activation == nullptr || interleaved_weight == nullptr || output == nullptr ||
      stream == nullptr || !valid_production_m(m) || n != kN || k != kK ||
      full_n != kFullN || full_n != 2 * n ||
      (reinterpret_cast<uintptr_t>(activation) & 0xf) != 0 ||
      (reinterpret_cast<uintptr_t>(interleaved_weight) & 0xf) != 0 ||
      (reinterpret_cast<uintptr_t>(output) & 0xf) != 0) {
    return -6;
  }
  return launch_wide_pair<GegluContract, Shape<_2, _2, _1>>(
      activation, interleaved_weight, output, m, n, k, full_n, stream);
}

// Production entry: exact BF16 M3387 SwiGLU only. Same weight
// contract as the GeGLU entry -- physical `[K, 2I]` with `[gate256, up256]`
// column tiles -- and the same no-workspace single-node launch.
//
// Cluster (2,1), not (2,2). The (2,2) cluster was measured at 3.37x the
// duration with a bit-identical result, so this is a free choice numerically
// and an expensive one otherwise. Do not "align" it with the GeGLU entry.
int production_dual_swiglu_bf16(
    const void* activation, const void* interleaved_weight, void* output,
    int m, int n, int k, int full_n, cudaStream_t stream) {
  if (activation == nullptr || interleaved_weight == nullptr || output == nullptr ||
      stream == nullptr ||
      (reinterpret_cast<uintptr_t>(activation) & 0xf) != 0 ||
      (reinterpret_cast<uintptr_t>(interleaved_weight) & 0xf) != 0 ||
      (reinterpret_cast<uintptr_t>(output) & 0xf) != 0) {
    return -6;
  }
  // Two exact-shape contracts now share this entry; each owns its own shape
  // check, so a mismatched shape is still a contract error and not a fallback.
  if (full_n != 2 * n) return -6;
  if (n == SwigluContract::kI && k == SwigluContract::kDepth &&
      full_n == SwigluContract::kFullI && SwigluContract::valid_m(m)) {
    return launch_wide_pair<SwigluContract, Shape<_2, _1, _1>>(
        activation, interleaved_weight, output, m, n, k, full_n, stream);
  }
  if (n == SwigluMiniCpm5Contract::kI && k == SwigluMiniCpm5Contract::kDepth &&
      full_n == SwigluMiniCpm5Contract::kFullI &&
      SwigluMiniCpm5Contract::valid_m(m)) {
    // This epilogue reads `kSiluBf16Lut`. Fill it before the first launch; the
    // stored status makes a failed fill fail every later launch rather than
    // read an uninitialized table. `SwigluContract` above does not touch the
    // table, so the qwen shapes never pay for it. Readiness is per device and
    // is not marked during capture, so a discarded first capture can retry.
    if (const cudaError_t lut_status = ensure_ready_silu_bf16_lut(stream);
        lut_status != cudaSuccess) {
      return -7;
    }
    return launch_wide_pair<SwigluMiniCpm5Contract, Shape<_2, _1, _1>>(
        activation, interleaved_weight, output, m, n, k, full_n, stream);
  }
  return -6;
}

}  // namespace apxinf::cuda_new::cutlass_ops::bf16_dual_geglu_detail
