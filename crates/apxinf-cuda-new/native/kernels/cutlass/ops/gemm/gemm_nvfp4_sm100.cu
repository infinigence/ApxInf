// Copyright 2026 ApxInf contributors.
//
// NVFP4 (packed E2M1 data, unsigned-E4M3 block scales) GEMM for the SM100
// family. Compiled for sm_110a on Jetson Thor, where CUTLASS enables the same
// tcgen05 block-scaled MMA path via CUTE_ARCH_TCGEN05_MXF4NVF4_MMA_ENABLED.
//
// Tile selection was measured on Thor (20 SMs, 32 MiB L2):
//   * tile N=256 aborts the kernel on this device -- excluded entirely.
//   * cluster 2x1 is worth roughly +30% over 1x1 on large-M shapes.
//   * deep-K shapes lose >2x once the activation operand exceeds L2, which the
//     caller controls by chunking M, not by the tile choice.

#include "gemm_nvfp4_sm100.h"

#include <cuda_bf16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <memory>

#include "cutlass/cutlass.h"
#include "cutlass/numeric_types.h"
#include "cutlass/gemm/device/gemm_universal_adapter.h"
#include "cutlass/gemm/kernel/gemm_universal.hpp"
#include "cutlass/gemm/collective/collective_builder.hpp"
#include "cutlass/epilogue/collective/collective_builder.hpp"
#include "cutlass/util/packed_stride.hpp"

namespace apxinf::cuda_new::cutlass_ops {

struct Nvfp4GemmExecution {
  void* implementation = nullptr;
  int (*launch_fn)(void*) = nullptr;
  void (*destroy_fn)(void*) = nullptr;
  size_t workspace_bytes = 0;
};

namespace {

using namespace cute;

using ElementA = cutlass::nv_float4_t<cutlass::float_e2m1_t>;
using ElementB = cutlass::nv_float4_t<cutlass::float_e2m1_t>;
using ElementD = cutlass::bfloat16_t;
using ElementAcc = float;

// Both operands are K-contiguous: A is [M, K] row-major and B is the
// checkpoint's native [N, K], described to CUTLASS as a column-major [K, N].
using LayoutA = cutlass::layout::RowMajor;
using LayoutB = cutlass::layout::ColumnMajor;
using LayoutD = cutlass::layout::RowMajor;

constexpr int kAlignA = 32;
constexpr int kAlignB = 32;
constexpr int kAlignD = 8;

template <class MmaTile, class Cluster>
struct Kernel {
  using Epilogue = typename cutlass::epilogue::collective::CollectiveBuilder<
      cutlass::arch::Sm100, cutlass::arch::OpClassTensorOp, MmaTile, Cluster,
      cutlass::epilogue::collective::EpilogueTileAuto, ElementAcc, float, void,
      LayoutD, kAlignD, ElementD, LayoutD, kAlignD,
      cutlass::epilogue::collective::EpilogueScheduleAuto>::CollectiveOp;

  using Mainloop = typename cutlass::gemm::collective::CollectiveBuilder<
      cutlass::arch::Sm100, cutlass::arch::OpClassBlockScaledTensorOp, ElementA,
      LayoutA, kAlignA, ElementB, LayoutB, kAlignB, ElementAcc, MmaTile,
      Cluster,
      cutlass::gemm::collective::StageCountAutoCarveout<
          static_cast<int>(sizeof(typename Epilogue::SharedStorage))>,
      cutlass::gemm::collective::KernelScheduleAuto>::CollectiveOp;

  using Universal = cutlass::gemm::kernel::GemmUniversal<
      Shape<int, int, int, int>, Mainloop, Epilogue, void>;
  using Gemm = cutlass::gemm::device::GemmUniversalAdapter<Universal>;
};

// Ordered best-first for large M, which is where the choice matters; the
// autotuner still times all of them.
using Tactic0 = Kernel<Shape<_256, _128, _256>, Shape<_2, _1, _1>>;
using Tactic1 = Kernel<Shape<_128, _128, _256>, Shape<_2, _1, _1>>;
using Tactic2 = Kernel<Shape<_128, _128, _256>, Shape<_1, _1, _1>>;
using Tactic3 = Kernel<Shape<_128, _128, _128>, Shape<_1, _1, _1>>;

constexpr int kTacticCount = 4;

template <class Cfg>
int launch(const void* a, const void* a_sf, const void* b, const void* b_sf,
           void* out, void* workspace, size_t workspace_bytes, int m, int n,
           int k, float alpha, cudaStream_t stream) {
  using Gemm = typename Cfg::Gemm;
  using StrideA = typename Gemm::GemmKernel::StrideA;
  using StrideB = typename Gemm::GemmKernel::StrideB;
  using StrideD = typename Gemm::GemmKernel::StrideD;
  using SfConfig =
      typename Gemm::GemmKernel::CollectiveMainloop::Sm1xxBlkScaledConfig;
  using ElementSF = typename ElementA::ScaleFactorType;

  auto problem = cute::make_shape(m, n, k, 1);
  StrideA stride_a = cutlass::make_cute_packed_stride(StrideA{}, {m, k, 1});
  StrideB stride_b = cutlass::make_cute_packed_stride(StrideB{}, {n, k, 1});
  StrideD stride_d = cutlass::make_cute_packed_stride(StrideD{}, {m, n, 1});

  typename Gemm::Arguments args{
      cutlass::gemm::GemmUniversalMode::kGemm,
      problem,
      {reinterpret_cast<typename ElementA::DataType const*>(a), stride_a,
       reinterpret_cast<typename ElementB::DataType const*>(b), stride_b,
       reinterpret_cast<ElementSF const*>(a_sf),
       SfConfig::tile_atom_to_shape_SFA(problem),
       reinterpret_cast<ElementSF const*>(b_sf),
       SfConfig::tile_atom_to_shape_SFB(problem)},
      {{alpha, 0.0f},
       nullptr,
       stride_d,
       reinterpret_cast<ElementD*>(out),
       stride_d}};

  Gemm gemm;
  if (Gemm::get_workspace_size(args) > workspace_bytes) return -3;
  if (gemm.can_implement(args) != cutlass::Status::kSuccess) return -1;
  if (gemm.initialize(args, workspace, stream) != cutlass::Status::kSuccess) {
    return -2;
  }
  return gemm.run(stream) == cutlass::Status::kSuccess ? 0 : -4;
}

template <class Cfg>
struct PreparedNvfp4 {
  using Gemm = typename Cfg::Gemm;
  Gemm gemm;
  void* workspace = nullptr;
  size_t workspace_bytes = 0;
  cudaStream_t stream = nullptr;

  ~PreparedNvfp4() {
    if (workspace != nullptr) cudaFree(workspace);
  }
};

template <class Cfg>
int prepared_launch(void* opaque) {
  auto* prepared = static_cast<PreparedNvfp4<Cfg>*>(opaque);
  return prepared->gemm.run(prepared->stream) == cutlass::Status::kSuccess
             ? 0
             : -4;
}

template <class Cfg>
void prepared_destroy(void* opaque) {
  delete static_cast<PreparedNvfp4<Cfg>*>(opaque);
}

template <class Cfg>
Nvfp4GemmExecution* prepare_persistent(
    const void* a, const void* a_sf, const void* b, const void* b_sf,
    void* out, int m, int n, int k, int sf_vec, float alpha,
    cudaStream_t stream) {
  using Gemm = typename Cfg::Gemm;
  using StrideA = typename Gemm::GemmKernel::StrideA;
  using StrideB = typename Gemm::GemmKernel::StrideB;
  using StrideD = typename Gemm::GemmKernel::StrideD;
  using SfConfig =
      typename Gemm::GemmKernel::CollectiveMainloop::Sm1xxBlkScaledConfig;
  using ElementSF = typename ElementA::ScaleFactorType;

  auto prepared = std::make_unique<PreparedNvfp4<Cfg>>();
  auto problem = cute::make_shape(m, n, k, 1);
  StrideA stride_a = cutlass::make_cute_packed_stride(StrideA{}, {m, k, 1});
  StrideB stride_b = cutlass::make_cute_packed_stride(StrideB{}, {n, k, 1});
  StrideD stride_d = cutlass::make_cute_packed_stride(StrideD{}, {m, n, 1});
  typename Gemm::Arguments args{
      cutlass::gemm::GemmUniversalMode::kGemm,
      problem,
      {reinterpret_cast<typename ElementA::DataType const*>(a), stride_a,
       reinterpret_cast<typename ElementB::DataType const*>(b), stride_b,
       reinterpret_cast<ElementSF const*>(a_sf),
       SfConfig::tile_atom_to_shape_SFA(problem),
       reinterpret_cast<ElementSF const*>(b_sf),
       SfConfig::tile_atom_to_shape_SFB(problem)},
      {{alpha, 0.0f}, nullptr, stride_d, reinterpret_cast<ElementD*>(out),
       stride_d}};
  const size_t workspace_bytes = Gemm::get_workspace_size(args);
  if (workspace_bytes != 0) {
    if (cudaMalloc(&prepared->workspace, workspace_bytes) != cudaSuccess) {
      return nullptr;
    }
  }
  prepared->workspace_bytes = workspace_bytes;
  prepared->stream = stream;
  if (prepared->gemm.can_implement(args) != cutlass::Status::kSuccess ||
      prepared->gemm.initialize(args, prepared->workspace, stream) !=
          cutlass::Status::kSuccess) {
    return nullptr;
  }
  auto execution = std::make_unique<Nvfp4GemmExecution>();
  execution->implementation = prepared.release();
  execution->launch_fn = &prepared_launch<Cfg>;
  execution->destroy_fn = &prepared_destroy<Cfg>;
  execution->workspace_bytes = workspace_bytes;
  return execution.release();
}

template <class Cfg>
size_t workspace_for(int m, int n, int k) {
  using Gemm = typename Cfg::Gemm;
  using StrideA = typename Gemm::GemmKernel::StrideA;
  using StrideB = typename Gemm::GemmKernel::StrideB;
  using StrideD = typename Gemm::GemmKernel::StrideD;
  using SfConfig =
      typename Gemm::GemmKernel::CollectiveMainloop::Sm1xxBlkScaledConfig;
  using ElementSF = typename ElementA::ScaleFactorType;

  auto problem = cute::make_shape(m, n, k, 1);
  ElementSF const* no_scales = nullptr;
  typename Gemm::Arguments args{
      cutlass::gemm::GemmUniversalMode::kGemm,
      problem,
      {nullptr, cutlass::make_cute_packed_stride(StrideA{}, {m, k, 1}), nullptr,
       cutlass::make_cute_packed_stride(StrideB{}, {n, k, 1}),
       no_scales, SfConfig::tile_atom_to_shape_SFA(problem),
       no_scales, SfConfig::tile_atom_to_shape_SFB(problem)},
      {{1.0f, 0.0f}, nullptr,
       cutlass::make_cute_packed_stride(StrideD{}, {m, n, 1}), nullptr,
       cutlass::make_cute_packed_stride(StrideD{}, {m, n, 1})}};
  return Gemm::get_workspace_size(args);
}

// The atom layout depends only on SFVecSize, so tactic 0's view is
// authoritative for every tactic.
using CanonicalSfConfig =
    typename Tactic0::Gemm::GemmKernel::CollectiveMainloop::Sm1xxBlkScaledConfig;

// Write one block scale in whichever layout the consumer needs. The GEMM
// reads the tcgen05 atom layout; the GEMV indexes a plain row-major grid.
__device__ __forceinline__ void store_block_scale(
    uint8_t* __restrict__ scales, CanonicalSfConfig::LayoutSF layout,
    bool row_major, int row, int block, int sf_vec, int k_blocks,
    uint8_t code) {
  if (row_major) {
    scales[(long long)row * k_blocks + block] = code;
  } else {
    auto tensor = cute::make_tensor(scales, layout);
    tensor(row, block * sf_vec, 0) = code;
  }
}


__global__ void scatter_block_scales_kernel(const uint8_t* __restrict__ src,
                                            uint8_t* __restrict__ dst,
                                            int rows, int k, int sf_vec,
                                            int k_blocks,
                                            CanonicalSfConfig::LayoutSF layout) {
  const long long index = blockIdx.x * (long long)blockDim.x + threadIdx.x;
  const long long total = (long long)rows * k_blocks;
  if (index >= total) return;
  const int row = static_cast<int>(index / k_blocks);
  const int block = static_cast<int>(index % k_blocks);
  // The atom layout is addressed in element coordinates along K; every k
  // inside one block aliases to the same scale entry.
  auto tensor = cute::make_tensor(dst, layout);
  tensor(row, block * sf_vec, 0) = src[index];
}

// E2M1 codes: bit 3 is the sign, bits 0-2 index the magnitude ladder.
// Hardware convert gives IEEE round-to-nearest-even at the midpoints and
// preserves the sign of -0.0f; the old comparison ladder rounded half-up
// (vLLM parity defect D1, report 64).
__device__ __forceinline__ uint8_t quantize_e2m1(float value) {
  return __nv_cvt_float_to_fp4(value, __NV_E2M1, cudaRoundNearest);
}

// Encode a non-negative float as E4M3 (bias 7). Scale values are never
// negative, so this matches the unsigned encoding the kernel reads.
// SATFINITE saturates at 448 without producing NaN and, unlike the old
// frexpf ladder, keeps subnormal scales (codes 1..8) instead of flushing
// whole blocks to zero (vLLM parity defect D2, report 64).
__device__ __forceinline__ uint8_t quantize_e4m3_nonnegative(float value) {
  if (!(value > 0.0f)) return 0;
  return __nv_cvt_float_to_fp8(value, __NV_SATFINITE, __NV_E4M3);
}

__device__ __forceinline__ float dequantize_e4m3_nonnegative(uint8_t code) {
  const int exponent = (code >> 3) & 0x0F;
  const float fraction = static_cast<float>(code & 0x07);
  if (exponent == 0) return fraction / 8.0f * exp2f(-6.0f);
  return (1.0f + fraction / 8.0f) * exp2f(static_cast<float>(exponent - 7));
}

// One thread per block of `sf_vec` activation elements.
__global__ void quantize_activation_kernel(
    const __nv_bfloat16* __restrict__ src, uint8_t* __restrict__ packed,
    uint8_t* __restrict__ scales, int rows, int k, int sf_vec, int k_blocks,
    float input_scale, CanonicalSfConfig::LayoutSF layout, bool row_major) {
  const long long index = blockIdx.x * (long long)blockDim.x + threadIdx.x;
  const long long total = (long long)rows * k_blocks;
  if (index >= total) return;
  const int row = static_cast<int>(index / k_blocks);
  const int block = static_cast<int>(index % k_blocks);
  const long long base = (long long)row * k + (long long)block * sf_vec;

  float amax = 0.0f;
  for (int offset = 0; offset < sf_vec; ++offset) {
    amax = fmaxf(amax, fabsf(__bfloat162float(src[base + offset])));
  }

  // The block scale is stored relative to the per-tensor input_scale, so the
  // GEMM recovers absolute magnitudes by folding input_scale into alpha.
  const float block_scale = amax / 6.0f;
  const uint8_t scale_code = quantize_e4m3_nonnegative(block_scale / input_scale);
  store_block_scale(scales, layout, row_major, row, block, sf_vec, k_blocks,
                    scale_code);

  // Quantize against the scale that was actually stored, not the ideal one:
  // the E4M3 rounding is part of the encoding and must not be double-counted.
  const float effective = dequantize_e4m3_nonnegative(scale_code) * input_scale;
  const float inverse = effective > 0.0f ? 1.0f / effective : 0.0f;

  uint8_t* out = packed + ((long long)row * k + (long long)block * sf_vec) / 2;
  for (int offset = 0; offset < sf_vec; offset += 2) {
    const float low = __bfloat162float(src[base + offset]) * inverse;
    const float high = __bfloat162float(src[base + offset + 1]) * inverse;
    out[offset / 2] =
        static_cast<uint8_t>(quantize_e2m1(low) | (quantize_e2m1(high) << 4));
  }
}


// Quantize one block of `sf_vec` already-computed activation values into the
// packed operand and its block scale. Shared by every producer so the scale
// convention cannot drift between them.
template <int kV>
__device__ __forceinline__ void emit_nvfp4_block(
    const float* values, float input_scale, uint8_t* out,
    uint8_t& scale_code) {
  float amax = 0.0f;
#pragma unroll
  for (int offset = 0; offset < kV; ++offset) {
    amax = fmaxf(amax, fabsf(values[offset]));
  }
  scale_code = quantize_e4m3_nonnegative(amax / 6.0f / input_scale);
  const float effective = dequantize_e4m3_nonnegative(scale_code) * input_scale;
  const float inverse = effective > 0.0f ? 1.0f / effective : 0.0f;
#pragma unroll
  for (int offset = 0; offset < kV; offset += 2) {
    out[offset / 2] = static_cast<uint8_t>(
        quantize_e2m1(values[offset] * inverse) |
        (quantize_e2m1(values[offset + 1] * inverse) << 4));
  }
}

// Packed BF16 round-to-nearest-even for two floats: bit-identical to
// __bfloat162float(__float2bfloat16(x)) per element, using one F2FP pair
// conversion plus a shift/mask instead of two F2F+shift sequences.
__device__ __forceinline__ void round_bf16_pair(float a, float b, float& ra,
                                                float& rb) {
  __nv_bfloat162 packed = __floats2bfloat162_rn(a, b);
  const unsigned bits = *reinterpret_cast<const unsigned*>(&packed);
  ra = __uint_as_float(bits << 16);
  rb = __uint_as_float(bits & 0xFFFF0000u);
}

// Same bits as __expf(x) wherever 1.0f + __expf(x) can be affected: __expf's
// subnormal guard only changes outputs below 2^-126, which round to zero in
// the sum with 1.0f anyway. ex2.approx matches the MUFU.EX2 instruction and
// the constant matches __expf's log2(e) multiply exactly.
__device__ __forceinline__ float fast_exp2_neg(float x) {
  const float t = x * -1.4426950216293334961f;
  float r;
  asm("ex2.approx.f32 %0, %1;" : "=f"(r) : "f"(t));
  return r;
}

// Approximate-division variant of emit_nvfp4_block for the fused SwiGLU
// epilogue: same block-scale convention and packed layout, but uses
// approximate division (~1 ulp fp32) for the scale and reciprocal, and the
// packed two-element FP4 conversion instruction. The ~1 ulp differences sit
// far below the BF16/FP4 rounding boundaries.
__device__ __forceinline__ void emit_nvfp4_block_fast(
    const float* values, float input_scale, uint8_t* out,
    uint8_t& scale_code) {
  float amax = 0.0f;
#pragma unroll
  for (int offset = 0; offset < 16; ++offset) {
    amax = fmaxf(amax, fabsf(values[offset]));
  }
  scale_code = quantize_e4m3_nonnegative(__fdividef(amax, 6.0f * input_scale));
  const float effective = dequantize_e4m3_nonnegative(scale_code) * input_scale;
  const float inverse = effective > 0.0f ? __fdividef(1.0f, effective) : 0.0f;
#pragma unroll
  for (int offset = 0; offset < 16; offset += 2) {
    const float2 pair = make_float2(values[offset] * inverse,
                                    values[offset + 1] * inverse);
    out[offset / 2] = static_cast<uint8_t>(
        __nv_cvt_float2_to_fp4x2(pair, __NV_E2M1, cudaRoundNearest));
  }
}

// Load one 16-value scale block as two aligned 16-byte vectors and emit the
// packed FP4 values with one 64-bit store. One thread still owns the complete
// block, so amax, scale encoding, and element quantization retain the scalar
// kernel's operation order.
__global__ void quantize_activation_vector_kernel(
    const __nv_bfloat16* __restrict__ src, uint8_t* __restrict__ packed,
    uint8_t* __restrict__ scales, int rows, int k_blocks, float input_scale,
    CanonicalSfConfig::LayoutSF layout, bool row_major) {
  const long long index = blockIdx.x * (long long)blockDim.x + threadIdx.x;
  if (index >= (long long)rows * k_blocks) return;
  const int row = static_cast<int>(index / k_blocks);
  const int block = static_cast<int>(index % k_blocks);
  const uint4 first = reinterpret_cast<const uint4*>(src)[index * 2];
  const uint4 second = reinterpret_cast<const uint4*>(src)[index * 2 + 1];
  const auto* first_values =
      reinterpret_cast<const __nv_bfloat16*>(&first);
  const auto* second_values =
      reinterpret_cast<const __nv_bfloat16*>(&second);
  float values[16];
#pragma unroll
  for (int offset = 0; offset < 8; ++offset) {
    values[offset] = __bfloat162float(first_values[offset]);
    values[offset + 8] = __bfloat162float(second_values[offset]);
  }
  unsigned long long output;
  uint8_t code;
  emit_nvfp4_block<16>(values, input_scale,
                   reinterpret_cast<uint8_t*>(&output), code);
  reinterpret_cast<unsigned long long*>(packed)[index] = output;
  store_block_scale(scales, layout, row_major, row, block, 16, k_blocks, code);
}

// One block per row: reduce for RMSNorm, then quantize that row in place
// without ever materializing the normalized BF16 tensor.
__global__ void quantize_rms_norm_kernel(
    const __nv_bfloat16* __restrict__ src,
    const __nv_bfloat16* __restrict__ norm_weight,
    uint8_t* __restrict__ packed, uint8_t* __restrict__ scales, int rows,
    int k, int sf_vec, int k_blocks, float epsilon, float input_scale,
    CanonicalSfConfig::LayoutSF layout, bool row_major) {
  extern __shared__ float shared[];
  const int row = blockIdx.x;
  if (row >= rows) return;
  const long long base = (long long)row * k;

  float sum = 0.0f;
  for (int index = threadIdx.x; index < k; index += blockDim.x) {
    const float value = __bfloat162float(src[base + index]);
    sum += value * value;
  }
  for (int offset = 16; offset > 0; offset >>= 1) {
    sum += __shfl_down_sync(0xFFFFFFFFu, sum, offset);
  }
  if ((threadIdx.x & 31) == 0) shared[threadIdx.x >> 5] = sum;
  __syncthreads();
  if (threadIdx.x < 32) {
    const int warps = (blockDim.x + 31) / 32;
    float total = threadIdx.x < warps ? shared[threadIdx.x] : 0.0f;
    for (int offset = 16; offset > 0; offset >>= 1) {
      total += __shfl_down_sync(0xFFFFFFFFu, total, offset);
    }
    if (threadIdx.x == 0) shared[0] = total;
  }
  __syncthreads();
  const float norm = rsqrtf(shared[0] / static_cast<float>(k) + epsilon);

  float values[16];
  for (int block = threadIdx.x; block < k_blocks; block += blockDim.x) {
    const long long offset = base + (long long)block * 16;
#pragma unroll
    for (int index = 0; index < 16; ++index) {
      values[index] = __bfloat162float(src[offset + index]) * norm *
                      (1.0f + __bfloat162float(norm_weight[block * 16 + index]));
    }
    uint8_t code;
    emit_nvfp4_block<16>(values, input_scale, packed + offset / 2, code);
    store_block_scale(scales, layout, row_major, row, block, 16, k_blocks,
                      code);
  }
}

// Residual add fused into the RMSNorm+NVFP4 quantizer. The residual update
// (`residual += addend` in BF16, same rounding as the add kernel) runs in the
// reduction pass and each updated value is staged in shared memory, so the
// row is written once to `residual` and never re-read from global by the
// quantization pass. Reduction tree and per-element expressions are the
// quantize_rms_norm_kernel ones unchanged.
__global__ void quantize_rms_norm_add_kernel(
    const __nv_bfloat16* __restrict__ addend,
    __nv_bfloat16* __restrict__ residual,
    const __nv_bfloat16* __restrict__ norm_weight,
    uint8_t* __restrict__ packed, uint8_t* __restrict__ scales, int rows,
    int k, int k_blocks, float epsilon, float input_scale,
    CanonicalSfConfig::LayoutSF layout, bool row_major) {
  extern __shared__ char smem[];
  __nv_bfloat16* staged = reinterpret_cast<__nv_bfloat16*>(smem);
  float* shared =
      reinterpret_cast<float*>(smem + (size_t)k * sizeof(__nv_bfloat16));
  const int row = blockIdx.x;
  if (row >= rows) return;
  const long long base = (long long)row * k;
  const int vectors = k / 8;
  // Vectorized residual add into shared staging; the reduction and quant
  // passes keep the original element order and arithmetic.
  {
    uint4* staged_vec = reinterpret_cast<uint4*>(staged);
    const uint4* addend_vec = reinterpret_cast<const uint4*>(addend + base);
    uint4* residual_vec = reinterpret_cast<uint4*>(residual + base);
    for (int vector = threadIdx.x; vector < vectors; vector += blockDim.x) {
      const uint4 r = residual_vec[vector];
      const uint4 a = addend_vec[vector];
      const __nv_bfloat16* re = reinterpret_cast<const __nv_bfloat16*>(&r);
      const __nv_bfloat16* ae = reinterpret_cast<const __nv_bfloat16*>(&a);
      uint4 result;
      __nv_bfloat16* out = reinterpret_cast<__nv_bfloat16*>(&result);
#pragma unroll
      for (int i = 0; i < 8; ++i) out[i] = __hadd(re[i], ae[i]);
      staged_vec[vector] = result;
      residual_vec[vector] = result;
    }
  }
  __syncthreads();
  float sum = 0.0f;
  for (int index = threadIdx.x; index < k; index += blockDim.x) {
    const float value = __bfloat162float(staged[index]);
    sum += value * value;
  }
  for (int offset = 16; offset > 0; offset >>= 1) {
    sum += __shfl_down_sync(0xFFFFFFFFu, sum, offset);
  }
  if ((threadIdx.x & 31) == 0) shared[threadIdx.x >> 5] = sum;
  __syncthreads();
  if (threadIdx.x < 32) {
    const int warps = (blockDim.x + 31) / 32;
    float total = threadIdx.x < warps ? shared[threadIdx.x] : 0.0f;
    for (int offset = 16; offset > 0; offset >>= 1) {
      total += __shfl_down_sync(0xFFFFFFFFu, total, offset);
    }
    if (threadIdx.x == 0) shared[0] = total;
  }
  __syncthreads();
  const float norm = rsqrtf(shared[0] / static_cast<float>(k) + epsilon);

  const uint4* staged_vec = reinterpret_cast<const uint4*>(staged);
  const uint4* weight_vec = reinterpret_cast<const uint4*>(norm_weight);
  unsigned long long* packed_vec =
      reinterpret_cast<unsigned long long*>(packed + base / 2);
  for (int block = threadIdx.x; block < k_blocks; block += blockDim.x) {
    const uint4 low_vector = staged_vec[block * 2];
    const uint4 high_vector = staged_vec[block * 2 + 1];
    const uint4 low_weight = weight_vec[block * 2];
    const uint4 high_weight = weight_vec[block * 2 + 1];
    const auto* low = reinterpret_cast<const __nv_bfloat16*>(&low_vector);
    const auto* high = reinterpret_cast<const __nv_bfloat16*>(&high_vector);
    const auto* low_w = reinterpret_cast<const __nv_bfloat16*>(&low_weight);
    const auto* high_w = reinterpret_cast<const __nv_bfloat16*>(&high_weight);
    float values[16];
#pragma unroll
    for (int index = 0; index < 8; ++index) {
      values[index] = __bfloat162float(low[index]) * norm *
                      (1.0f + __bfloat162float(low_w[index]));
      values[index + 8] = __bfloat162float(high[index]) * norm *
                          (1.0f + __bfloat162float(high_w[index]));
    }
    uint8_t code;
    unsigned long long output;
    emit_nvfp4_block<16>(values, input_scale,
                         reinterpret_cast<uint8_t*>(&output), code);
    packed_vec[block] = output;
    store_block_scale(scales, layout, row_major, row, block, 16, k_blocks,
                      code);
  }
}

// One thread per block of `sf_vec` outputs: read gate and up, apply SwiGLU,
// quantize. The BF16 intermediate never exists.
__global__ void quantize_swiglu_kernel(const __nv_bfloat16* __restrict__ src,
                                       uint8_t* __restrict__ packed,
                                       uint8_t* __restrict__ scales, int rows,
                                       int k, int sf_vec, int k_blocks,
                                       float input_scale,
                                       CanonicalSfConfig::LayoutSF layout,
                                       bool row_major) {
  const long long index = blockIdx.x * (long long)blockDim.x + threadIdx.x;
  const long long total = (long long)rows * k_blocks;
  if (index >= total) return;
  const int row = static_cast<int>(index / k_blocks);
  const int block = static_cast<int>(index % k_blocks);
  const long long gate_base = (long long)row * 2 * k + (long long)block * 16;
  const long long up_base = gate_base + k;

  float values[16];
#pragma unroll
  for (int offset = 0; offset < 16; ++offset) {
    const float gate = __bfloat162float(src[gate_base + offset]);
    const float up = __bfloat162float(src[up_base + offset]);
    // Match the unfused reference semantics bf16(bf16(silu(gate)) * up): the
    // SiLU output and the product each round through BF16 before quantization
    // (vLLM parity defect D4, report 64 / Codex round 63).
    const float activated =
        __bfloat162float(__float2bfloat16(gate / (1.0f + __expf(-gate))));
    values[offset] = __bfloat162float(__float2bfloat16(activated * up));
  }
  uint8_t code;
  emit_nvfp4_block<16>(values, input_scale,
                   packed + ((long long)row * k + (long long)block * 16) / 2,
                   code);
  store_block_scale(scales, layout, row_major, row, block, 16, k_blocks,
                    code);
}

__global__ void quantize_swiglu_vector_kernel(
    const __nv_bfloat16* __restrict__ src, uint8_t* __restrict__ packed,
    uint8_t* __restrict__ scales, int rows, int width, int blocks_per_row,
    float input_scale, CanonicalSfConfig::LayoutSF layout, bool row_major) {
  const long long index = blockIdx.x * (long long)blockDim.x + threadIdx.x;
  if (index >= (long long)rows * blocks_per_row) return;
  const int row = static_cast<int>(index / blocks_per_row);
  const int block = static_cast<int>(index % blocks_per_row);
  const long long base = (long long)row * 2 * width + (long long)block * 16;
  const uint4 gate_first = reinterpret_cast<const uint4*>(src + base)[0];
  const uint4 gate_second = reinterpret_cast<const uint4*>(src + base)[1];
  const uint4 up_first = reinterpret_cast<const uint4*>(src + base + width)[0];
  const uint4 up_second = reinterpret_cast<const uint4*>(src + base + width)[1];
  const auto* gate_first_values = reinterpret_cast<const __nv_bfloat16*>(&gate_first);
  const auto* gate_second_values = reinterpret_cast<const __nv_bfloat16*>(&gate_second);
  const auto* up_first_values = reinterpret_cast<const __nv_bfloat16*>(&up_first);
  const auto* up_second_values = reinterpret_cast<const __nv_bfloat16*>(&up_second);
  float values[16];
#pragma unroll
  for (int offset = 0; offset < 8; ++offset) {
    const float gate_low = __bfloat162float(gate_first_values[offset]);
    const float gate_high = __bfloat162float(gate_second_values[offset]);
    // Same BF16 rounding boundaries as quantize_swiglu_kernel above (D4).
    const float activated_low =
        __bfloat162float(__float2bfloat16(gate_low / (1.0f + __expf(-gate_low))));
    const float activated_high =
        __bfloat162float(__float2bfloat16(gate_high / (1.0f + __expf(-gate_high))));
    values[offset] = __bfloat162float(__float2bfloat16(
        activated_low * __bfloat162float(up_first_values[offset])));
    values[offset + 8] = __bfloat162float(__float2bfloat16(
        activated_high * __bfloat162float(up_second_values[offset])));
  }
  unsigned long long output;
  uint8_t code;
  emit_nvfp4_block<16>(values, input_scale, reinterpret_cast<uint8_t*>(&output), code);
  reinterpret_cast<unsigned long long*>(packed)[index] = output;
  store_block_scale(scales, layout, row_major, row, block, 16, blocks_per_row, code);
}

}  // namespace

int nvfp4_gemm_tactic_count() { return kTacticCount; }

bool nvfp4_gemm_tactic_supported(int tactic, int m, int n, int k, int sf_vec) {
  if (tactic < 0 || tactic >= kTacticCount) return false;
  if (sf_vec != 16) return false;
  // The block-scaled MMA consumes 256 elements of K per instruction for the
  // _256 tiles; a shorter K would leave the scale atom partially covered.
  if (k % 128 != 0 || n % 64 != 0) return false;
  if (tactic == 3) return true;  // 128x128x128 has the loosest K requirement
  return k % 256 == 0;
}

size_t nvfp4_gemm_workspace_bytes(int m, int n, int k, int sf_vec, int tactic) {
  (void)sf_vec;
  switch (tactic) {
    case 0: return workspace_for<Tactic0>(m, n, k);
    case 1: return workspace_for<Tactic1>(m, n, k);
    case 2: return workspace_for<Tactic2>(m, n, k);
    case 3: return workspace_for<Tactic3>(m, n, k);
    default: return 0;
  }
}

int nvfp4_gemm_bf16(const void* a, const void* a_sf, const void* b,
                    const void* b_sf, void* out, void* workspace,
                    size_t workspace_bytes, int m, int n, int k, int sf_vec,
                    float alpha, int tactic, cudaStream_t stream) {
  if (sf_vec != 16) return -10;
  switch (tactic) {
    case 0:
      return launch<Tactic0>(a, a_sf, b, b_sf, out, workspace, workspace_bytes,
                             m, n, k, alpha, stream);
    case 1:
      return launch<Tactic1>(a, a_sf, b, b_sf, out, workspace, workspace_bytes,
                             m, n, k, alpha, stream);
    case 2:
      return launch<Tactic2>(a, a_sf, b, b_sf, out, workspace, workspace_bytes,
                             m, n, k, alpha, stream);
    case 3:
      return launch<Tactic3>(a, a_sf, b, b_sf, out, workspace, workspace_bytes,
                             m, n, k, alpha, stream);
    default:
      return -11;
  }
}

Nvfp4GemmExecution* nvfp4_gemm_prepare(
    const void* a, const void* a_sf, const void* b, const void* b_sf,
    void* out, int m, int n, int k, int sf_vec, float alpha, int tactic,
    cudaStream_t stream) {
  if (sf_vec != 16 || !nvfp4_gemm_tactic_supported(tactic, m, n, k, sf_vec)) {
    return nullptr;
  }
  switch (tactic) {
    case 0:
      return prepare_persistent<Tactic0>(a, a_sf, b, b_sf, out, m, n, k,
                                         sf_vec, alpha, stream);
    case 1:
      return prepare_persistent<Tactic1>(a, a_sf, b, b_sf, out, m, n, k,
                                         sf_vec, alpha, stream);
    case 2:
      return prepare_persistent<Tactic2>(a, a_sf, b, b_sf, out, m, n, k,
                                         sf_vec, alpha, stream);
    case 3:
      return prepare_persistent<Tactic3>(a, a_sf, b, b_sf, out, m, n, k,
                                         sf_vec, alpha, stream);
    default:
      return nullptr;
  }
}

int nvfp4_gemm_launch(Nvfp4GemmExecution* execution) {
  if (execution == nullptr || execution->implementation == nullptr) return -1;
  return execution->launch_fn(execution->implementation);
}

void nvfp4_gemm_destroy(Nvfp4GemmExecution* execution) {
  if (execution == nullptr) return;
  execution->destroy_fn(execution->implementation);
  delete execution;
}

size_t nvfp4_gemm_execution_workspace_bytes(
    const Nvfp4GemmExecution* execution) {
  return execution == nullptr ? 0 : execution->workspace_bytes;
}

size_t nvfp4_scale_buffer_bytes(int rows, int k, int sf_vec) {
  if (sf_vec != 16) return 0;
  // SFB is built from (N, K); SFA from (M, K). Both go through the same atom,
  // so either entry point gives the same size for a given row count.
  auto layout = CanonicalSfConfig::tile_atom_to_shape_SFB(
      cute::make_shape(1, rows, k, 1));
  return cute::cosize(layout);
}

int nvfp4_scatter_block_scales(const void* src_row_major, void* dst_atom,
                               int rows, int k, int sf_vec,
                               cudaStream_t stream) {
  if (sf_vec != 16) return -10;
  const int k_blocks = (k + sf_vec - 1) / sf_vec;
  auto layout = CanonicalSfConfig::tile_atom_to_shape_SFB(
      cute::make_shape(1, rows, k, 1));
  const size_t bytes = cute::cosize(layout);
  cudaError_t status = cudaMemsetAsync(dst_atom, 0, bytes, stream);
  if (status != cudaSuccess) return -20;
  const long long total = (long long)rows * k_blocks;
  const int threads = 256;
  const long long blocks = (total + threads - 1) / threads;
  scatter_block_scales_kernel<<<static_cast<int>(blocks), threads, 0, stream>>>(
      static_cast<const uint8_t*>(src_row_major),
      static_cast<uint8_t*>(dst_atom), rows, k, sf_vec, k_blocks, layout);
  return cudaGetLastError() == cudaSuccess ? 0 : -21;
}

int nvfp4_quantize_activation(const void* src_bf16, void* dst_packed,
                              void* dst_scales, int rows, int k, int sf_vec,
                              float input_scale, int row_major_scales,
                              cudaStream_t stream) {
  if (sf_vec != 16) return -10;
  if (k % sf_vec != 0) return -11;
  if (!(input_scale > 0.0f)) return -12;
  const int k_blocks = k / sf_vec;
  auto layout = CanonicalSfConfig::tile_atom_to_shape_SFB(
      cute::make_shape(1, rows, k, 1));
  const size_t bytes = row_major_scales
                           ? (size_t)rows * k_blocks
                           : cute::cosize(layout);
  // Padding entries must read as zero rather than as stale data.
  if (rows != 1 && cudaMemsetAsync(dst_scales, 0, bytes, stream) != cudaSuccess) return -20;
  const long long total = (long long)rows * k_blocks;
  const int threads = 256;
  const long long blocks = (total + threads - 1) / threads;
  const char* vector_flag = std::getenv("APXINF_NVFP4_VECTOR_QUANT");
  // The vector kernel halves prefill quantization time, but its fixed work is
  // slower for a single decode row. Enable only the multi-row fast path by
  // default and retain an explicit scalar escape hatch for A/B validation.
  const bool vector_enabled =
      vector_flag == nullptr || std::strcmp(vector_flag, "0") != 0;
  if (rows > 1 && vector_enabled &&
      reinterpret_cast<uintptr_t>(src_bf16) % 16 == 0 &&
      reinterpret_cast<uintptr_t>(dst_packed) % 8 == 0) {
    quantize_activation_vector_kernel<<<static_cast<int>(blocks), threads, 0,
                                        stream>>>(
        static_cast<const __nv_bfloat16*>(src_bf16),
        static_cast<uint8_t*>(dst_packed), static_cast<uint8_t*>(dst_scales),
        rows, k_blocks, input_scale, layout, row_major_scales != 0);
    return cudaGetLastError() == cudaSuccess ? 0 : -21;
  }
  quantize_activation_kernel<<<static_cast<int>(blocks), threads, 0, stream>>>(
      static_cast<const __nv_bfloat16*>(src_bf16),
      static_cast<uint8_t*>(dst_packed), static_cast<uint8_t*>(dst_scales),
      rows, k, sf_vec, k_blocks, input_scale, layout,
      row_major_scales != 0);
  return cudaGetLastError() == cudaSuccess ? 0 : -21;
}

int nvfp4_quantize_rms_norm(const void* src_bf16, const void* norm_weight,
                            void* dst_packed, void* dst_scales, int rows,
                            int k, int sf_vec, float epsilon,
                            float input_scale, int row_major_scales,
                            cudaStream_t stream) {
  if (sf_vec != 16 || k % sf_vec != 0) return -10;
  if (!(input_scale > 0.0f)) return -12;
  const int k_blocks = k / sf_vec;
  auto layout = CanonicalSfConfig::tile_atom_to_shape_SFB(
      cute::make_shape(1, rows, k, 1));
  const size_t scale_bytes = row_major_scales
                                 ? (size_t)rows * k_blocks
                                 : cute::cosize(layout);
  if (rows != 1 && cudaMemsetAsync(dst_scales, 0, scale_bytes, stream) != cudaSuccess) {
    return -20;
  }
  const int threads = k_blocks >= 256 ? 256 : ((k_blocks + 31) / 32) * 32;
  const int warps = (threads + 31) / 32;
  quantize_rms_norm_kernel<<<rows, threads, warps * sizeof(float), stream>>>(
      static_cast<const __nv_bfloat16*>(src_bf16),
      static_cast<const __nv_bfloat16*>(norm_weight),
      static_cast<uint8_t*>(dst_packed), static_cast<uint8_t*>(dst_scales),
      rows, k, sf_vec, k_blocks, epsilon, input_scale, layout,
      row_major_scales != 0);
  return cudaGetLastError() == cudaSuccess ? 0 : -21;
}

int nvfp4_quantize_rms_norm_add(
    const void* addend_bf16, void* residual_bf16, const void* norm_weight,
    void* dst_packed, void* dst_scales, int rows, int k, int sf_vec,
    float epsilon, float input_scale, int row_major_scales,
    cudaStream_t stream) {
  if (sf_vec != 16 || k % sf_vec != 0) return -10;
  if (!(input_scale > 0.0f)) return -12;
  const int k_blocks = k / sf_vec;
  auto layout = CanonicalSfConfig::tile_atom_to_shape_SFB(
      cute::make_shape(1, rows, k, 1));
  const size_t scale_bytes = row_major_scales
                                 ? (size_t)rows * k_blocks
                                 : cute::cosize(layout);
  if (rows != 1 &&
      cudaMemsetAsync(dst_scales, 0, scale_bytes, stream) != cudaSuccess) {
    return -20;
  }
  const int threads = k_blocks >= 256 ? 256 : ((k_blocks + 31) / 32) * 32;
  const int warps = (threads + 31) / 32;
  const size_t shared_bytes =
      warps * sizeof(float) + (size_t)k * sizeof(__nv_bfloat16);
  if (shared_bytes > 48 * 1024) return -13;
  quantize_rms_norm_add_kernel<<<rows, threads, shared_bytes, stream>>>(
      static_cast<const __nv_bfloat16*>(addend_bf16),
      static_cast<__nv_bfloat16*>(residual_bf16),
      static_cast<const __nv_bfloat16*>(norm_weight),
      static_cast<uint8_t*>(dst_packed), static_cast<uint8_t*>(dst_scales),
      rows, k, k_blocks, epsilon, input_scale, layout,
      row_major_scales != 0);
  return cudaGetLastError() == cudaSuccess ? 0 : -21;
}

int nvfp4_quantize_swiglu(const void* src_bf16, void* dst_packed,
                          void* dst_scales, int rows, int k, int sf_vec,
                          float input_scale, int row_major_scales,
                          cudaStream_t stream) {
  if (sf_vec != 16 || k % sf_vec != 0) return -10;
  if (!(input_scale > 0.0f)) return -12;
  const int k_blocks = k / sf_vec;
  auto layout = CanonicalSfConfig::tile_atom_to_shape_SFB(
      cute::make_shape(1, rows, k, 1));
  const size_t scale_bytes = row_major_scales
                                 ? (size_t)rows * k_blocks
                                 : cute::cosize(layout);
  if (rows != 1 && cudaMemsetAsync(dst_scales, 0, scale_bytes, stream) != cudaSuccess) {
    return -20;
  }
  const long long total = (long long)rows * k_blocks;
  const int threads = rows == 1 ? 64 : 256;
  const long long blocks = (total + threads - 1) / threads;
  const char* vector_flag = std::getenv("APXINF_QWEN38_VECTOR_ELEMENTWISE");
  if (vector_flag != nullptr && std::strcmp(vector_flag, "1") == 0 &&
      reinterpret_cast<uintptr_t>(src_bf16) % 16 == 0 &&
      reinterpret_cast<uintptr_t>(dst_packed) % 8 == 0) {
    quantize_swiglu_vector_kernel<<<static_cast<int>(blocks), threads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(src_bf16), static_cast<uint8_t*>(dst_packed),
        static_cast<uint8_t*>(dst_scales), rows, k, k_blocks, input_scale,
        layout, row_major_scales != 0);
    return cudaGetLastError() == cudaSuccess ? 0 : -21;
  }
  quantize_swiglu_kernel<<<static_cast<int>(blocks), threads, 0, stream>>>(
      static_cast<const __nv_bfloat16*>(src_bf16),
      static_cast<uint8_t*>(dst_packed), static_cast<uint8_t*>(dst_scales),
      rows, k, sf_vec, k_blocks, input_scale, layout,
      row_major_scales != 0);
  return cudaGetLastError() == cudaSuccess ? 0 : -21;
}

// Fused NVFP4 gate_up GEMM + SwiGLU + NVFP4 block-scale quantization.
//
// The weight is stored with gate/up rows interleaved per pair: output column
// 2*p is gate for pair p and column 2*p+1 is up for pair p. The GEMM computes
// the same 2*chunk_pairs columns as the unfused path (same block-scaled MMA,
// bit-identical accumulators), but the epilogue rounds each accumulator to
// BF16 (matching the BF16 intermediate), applies the exact SwiGLU expressions
// of quantize_swiglu_chunk_vector_kernel, quantizes every 16-pair block with
// emit_nvfp4_block, and writes the packed E2M1 activation plus its E4M3
// GemmAtom-layout block scale directly. No BF16 intermediate buffer and no
// second kernel launch.

template <class MmaTile, class Cluster>
struct FusedSwiGluGemm {
  using LayoutD = cutlass::layout::RowMajor;
  static constexpr int kAlignD = 8;
  using FusedElementD = cutlass::bfloat16_t;
  using EpilogueSeedOperation =
      cutlass::epilogue::fusion::ScaledAcc<FusedElementD, float, float>;

  // Ask the supported NoSmem builder only for its proven TMEM load op,
  // epilogue tile and stride types. FusedEpilogue below owns the semantics.
  using PhysicalNoSmemEpilogue =
      typename cutlass::epilogue::collective::CollectiveBuilder<
          cutlass::arch::Sm100, cutlass::arch::OpClassTensorOp, MmaTile, Cluster,
          cutlass::epilogue::collective::EpilogueTileAuto, float, float, void,
          LayoutD, kAlignD, FusedElementD, LayoutD, kAlignD,
          cutlass::epilogue::NoSmemWarpSpecialized2Sm,
          EpilogueSeedOperation>::CollectiveOp;

  class FusedEpilogue {
   public:
    using DispatchPolicy = cutlass::epilogue::Sm100NoSmem;
    using EpilogueTile = typename PhysicalNoSmemEpilogue::EpilogueTile;
    using ElementC = void;
    using StrideC = typename PhysicalNoSmemEpilogue::StrideC;
    using ElementD = FusedElementD;
    using StrideD = typename PhysicalNoSmemEpilogue::StrideD;
    using CopyOpT2R = typename PhysicalNoSmemEpilogue::CopyOpT2R;
    using ThreadEpilogueOp = typename PhysicalNoSmemEpilogue::ThreadEpilogueOp;
    using GmemTiledCopyC = void;
    using GmemTiledCopyD = void;

    static constexpr int ThreadCount = 256;
    static constexpr uint32_t TmaTransactionBytes = 0;

    struct SharedStorage {
      alignas(16) unsigned char unused;
    };

    struct Arguments {
      float alpha = 1.0f;
      float down_input_scale = 1.0f;
      void* packed = nullptr;
      void* scales = nullptr;
      int total_k = 0;
      int total_blocks = 0;
      int block_offset = 0;
      CanonicalSfConfig::LayoutSF layout{};
      int probe = 0;
      int fast_quant = 0;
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
      return m % 128 == 0 && n % 128 == 0 && k % 128 == 0 && l == 1 &&
             args.packed != nullptr && args.scales != nullptr &&
             args.total_k > 0 && args.total_k % 16 == 0 &&
             args.alpha > 0.0f && args.down_input_scale > 0.0f;
    }

    CUTLASS_DEVICE FusedEpilogue(Params const& params, SharedStorage&)
        : params_(params) {}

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
                    "fused epilogue requires TMEM accumulators");
      static_assert(rank(ProblemShapeMNKL{}) == 4);
      static_assert(rank(CtaCoordMNKL{}) == 4);

      auto [M, N, K, L] = problem_shape_mnkl;
      auto [m_coord, n_coord, k_coord, l_coord] = cta_coord_mnkl;

      Tensor tAcc = accumulators(make_coord(_, _), _0{}, _0{});
      Tensor tAcc_epi = flat_divide(tAcc, EpilogueTile{});
      Tensor coordD = make_identity_tensor(make_shape(M, N));
      Tensor cD = local_tile(coordD, take<0, 2>(cta_tile_mnk),
                             make_coord(m_coord, n_coord));
      Tensor cD_epi = flat_divide(cD, EpilogueTile{});

      TiledCopy tiled_t2r =
          make_tmem_copy(CopyOpT2R{}, tAcc_epi(_, _, _0{}, _0{}));
      // Two epilogue warp groups split the epilogue subtiles: group 0 (the
      // first four epilogue warps) owns subtiles [0, NumEpiN/2), group 1 owns
      // [NumEpiN/2, NumEpiN). Both groups use the same 128-thread TMEM copy
      // layout (warp w % 4 addresses lanes 32*(w%4)..32*(w%4)+31).
      int thread_idx = threadIdx.x % ThreadCount;
      int group = thread_idx < 128 ? 1 : 0;
      int local_idx = thread_idx & 127;
      auto thread_t2r = tiled_t2r.get_slice(local_idx);
      Tensor tTR_tAcc = thread_t2r.partition_S(tAcc_epi);
      Tensor tTR_cD = thread_t2r.partition_D(cD_epi);

      using SubShape = decltype(shape(tTR_cD(_, _, _, _0{}, _0{})));
      constexpr int kRegs = CUTE_STATIC_V(size(SubShape{}));
      constexpr int NumEpiM = CUTE_STATIC_V(size<3>(tTR_tAcc));
      constexpr int NumEpiN = CUTE_STATIC_V(size<4>(tTR_tAcc));
      static_assert(NumEpiM == 1 && NumEpiN == 4,
                    "unexpected epilogue subtile count");
      static_assert(kRegs % 32 == 0,
                    "thread fragment must cover whole 16-pair blocks");

      constexpr int kPairsPerBlock = 16;
      constexpr int kColsPerBlock = 32;
      constexpr int kSubtilesPerGroup = NumEpiN / 2;
      static_assert(kSubtilesPerGroup == 2,
                    "expected two epilogue subtiles per warp group");
      unsigned long long tile_outputs[kSubtilesPerGroup][2];
      uint8_t tile_codes[kSubtilesPerGroup][2];
      int tile_col0[kSubtilesPerGroup];
      auto process_subtile = [&](auto const& rAcc, int epi_n, int slot) {
        static_assert(kRegs == 64,
                      "epilogue fragment must be one row x two 16-pair blocks");
        unsigned long long outputs[2];
        uint8_t codes[2];
        CUTLASS_PRAGMA_UNROLL
        for (int block_in_tile = 0; block_in_tile < 2; ++block_in_tile) {
          float values[kPairsPerBlock];
          const int base = block_in_tile * kColsPerBlock;
          CUTLASS_PRAGMA_UNROLL
          for (int i = 0; i < kPairsPerBlock; i += 2) {
            float gate0, up0, gate1, up1;
            round_bf16_pair(rAcc(base + 2 * i) * params_.alpha,
                            rAcc(base + 2 * i + 1) * params_.alpha, gate0, up0);
            round_bf16_pair(rAcc(base + 2 * (i + 1)) * params_.alpha,
                            rAcc(base + 2 * (i + 1) + 1) * params_.alpha, gate1,
                            up1);
            // Same BF16 rounding boundaries and fast-math intrinsics as
            // quantize_swiglu_chunk_vector_kernel in this translation unit.
            float activated0, activated1;
            round_bf16_pair(
                __fdividef(gate0, 1.0f + fast_exp2_neg(gate0)),
                __fdividef(gate1, 1.0f + fast_exp2_neg(gate1)), activated0,
                activated1);
            round_bf16_pair(activated0 * up0, activated1 * up1, values[i],
                            values[i + 1]);
          }
          if (params_.fast_quant) {
            emit_nvfp4_block_fast(values, params_.down_input_scale,
                                  reinterpret_cast<uint8_t*>(
                                      &outputs[block_in_tile]),
                                  codes[block_in_tile]);
          } else {
            emit_nvfp4_block<16>(values, params_.down_input_scale,
                                 reinterpret_cast<uint8_t*>(
                                     &outputs[block_in_tile]),
                                 codes[block_in_tile]);
          }
        }
        tile_outputs[slot][0] = outputs[0];
        tile_outputs[slot][1] = outputs[1];
        tile_codes[slot][0] = codes[0];
        tile_codes[slot][1] = codes[1];
        tile_col0[slot] = static_cast<int>(get<1>(tTR_cD(0, 0, 0, _0{}, epi_n)));
      };
      auto flush_tile = [&]() {
        if (params_.probe != 0) {
          if (params_.probe == 2) {
            unsigned long long sink = 0;
            CUTLASS_PRAGMA_UNROLL
            for (int e = 0; e < kSubtilesPerGroup; ++e) {
              sink ^= tile_outputs[e][0] ^ tile_outputs[e][1];
            }
            if (static_cast<int>(sink) < 0) {
              *reinterpret_cast<unsigned long long*>(params_.packed) = sink;
            }
          }
          return;
        }
        const int row = static_cast<int>(get<0>(tTR_cD(0, 0, 0, _0{}, 0)));
        auto scale_tensor =
            cute::make_tensor(static_cast<uint8_t*>(params_.scales),
                              params_.layout);
        uint8_t* packed_base = static_cast<uint8_t*>(params_.packed);
        // The group's two subtiles are adjacent in both layouts: 4 consecutive
        // 16-pair blocks = 32 packed bytes (one 32B sector) and one 4-byte
        // GemmAtom scale group. Store them with streaming (evict-first) cache
        // hints so the activation write does not displace the GEMM working set
        // from L2.
        const int low = tile_col0[0] <= tile_col0[1] ? 0 : 1;
        // A 256x512 cluster can straddle the logical M or N boundary.
        // Each store covers one row and 128 input columns (64 pairs);
        // N is a multiple of 128. Predicate both stores only after every
        // warp group has completed its TMEM loads and pipeline release.
        if (row >= get<0>(problem_shape_mnkl) ||
            tile_col0[low] >= get<1>(problem_shape_mnkl)) return;
        const int high = low ^ 1;
        const int low_block =
            params_.block_offset + tile_col0[low] / kColsPerBlock;
        const long long packed_offset =
            ((long long)row * params_.total_k + (long long)low_block * 16) / 2;
        const unsigned v0 = static_cast<unsigned>(tile_outputs[low][0]);
        const unsigned v1 = static_cast<unsigned>(tile_outputs[low][0] >> 32);
        const unsigned v2 = static_cast<unsigned>(tile_outputs[low][1]);
        const unsigned v3 = static_cast<unsigned>(tile_outputs[low][1] >> 32);
        const unsigned v4 = static_cast<unsigned>(tile_outputs[high][0]);
        const unsigned v5 = static_cast<unsigned>(tile_outputs[high][0] >> 32);
        const unsigned v6 = static_cast<unsigned>(tile_outputs[high][1]);
        const unsigned v7 = static_cast<unsigned>(tile_outputs[high][1] >> 32);
        asm volatile(
            "st.global.cs.v8.b32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8};" ::
            "l"(packed_base + packed_offset),
            "r"(v0), "r"(v1), "r"(v2), "r"(v3),
            "r"(v4), "r"(v5), "r"(v6), "r"(v7)
            : "memory");
        const unsigned code4 =
            static_cast<unsigned>(tile_codes[low][0]) |
            (static_cast<unsigned>(tile_codes[low][1]) << 8) |
            (static_cast<unsigned>(tile_codes[high][0]) << 16) |
            (static_cast<unsigned>(tile_codes[high][1]) << 24);
        asm volatile("st.global.cs.b32 [%0], %1;" ::
            "l"(&scale_tensor(row, low_block * 16, 0)), "r"(code4)
            : "memory");
      };

      const int sub_base = group * kSubtilesPerGroup;
      if constexpr (!ReuseTmem) {
        // Two accumulator pipeline stages: the MMA warp works on the other
        // stage while this epilogue drains the current one. Each warp group
        // loads its two subtiles and releases the TMEM stage right after the
        // final TMEM load, before the SwiGLU + quantization + stores.
        Tensor rAcc0 = make_tensor<Accumulator>(SubShape{});
        Tensor rAcc1 = make_tensor<Accumulator>(SubShape{});
        copy(tiled_t2r, tTR_tAcc(_, _, _, _0{}, sub_base), rAcc0);
        copy(tiled_t2r, tTR_tAcc(_, _, _, _0{}, sub_base + 1), rAcc1);
        cutlass::arch::fence_view_async_tmem_load();
        acc_pipeline.consumer_release(acc_pipe_consumer_state);
        ++acc_pipe_consumer_state;
        if (params_.probe != 1) {
          process_subtile(rAcc0, sub_base, 0);
          process_subtile(rAcc1, sub_base + 1, 1);
        }
      } else {
        // Single accumulator pipeline stage with two overlapping pseudo-
        // stages: the current stage overlaps the next stage by exactly one
        // epilogue-tile column. The warp group owning that overlapping
        // subtile reads it first and releases TMEM right after its load; the
        // other group owns only non-overlapping columns and releases
        // immediately. Both groups then process their two subtiles while the
        // next MMA runs.
        const int first =
            acc_pipe_consumer_state.phase() == 0 ? NumEpiN - 1 : 0;
        const bool owns_first =
            first >= sub_base && first < sub_base + kSubtilesPerGroup;
        const int sub0 = owns_first ? first : sub_base;
        const int sub1 =
            owns_first ? (first == sub_base ? sub_base + 1 : sub_base)
                       : sub_base + 1;
        Tensor rAcc = make_tensor<Accumulator>(SubShape{});
        if (!owns_first) {
          acc_pipeline.consumer_release(acc_pipe_consumer_state);
          ++acc_pipe_consumer_state;
        }
        CUTLASS_PRAGMA_UNROLL
        for (int i = 0; i < kSubtilesPerGroup; ++i) {
          const int epi_n = (i == 0) ? sub0 : sub1;
          copy(tiled_t2r, tTR_tAcc(_, _, _, _0{}, epi_n), rAcc);
          cutlass::arch::fence_view_async_tmem_load();
          if (i == 0 && owns_first) {
            acc_pipeline.consumer_release(acc_pipe_consumer_state);
            ++acc_pipe_consumer_state;
          }
          if (params_.probe != 1) {
            process_subtile(rAcc, epi_n, i);
          }
        }
      }
      flush_tile();

      return make_tuple(acc_pipe_consumer_state);
    }

   private:
    Params const& params_;
  };

  using CollectiveEpilogue =
      cutlass::epilogue::collective::detail::Sm100TmaWarpSpecializedAdapter<
          FusedEpilogue>;
  using Mainloop = typename cutlass::gemm::collective::CollectiveBuilder<
      cutlass::arch::Sm100, cutlass::arch::OpClassBlockScaledTensorOp, ElementA,
      LayoutA, kAlignA, ElementB, LayoutB, kAlignB, ElementAcc, MmaTile,
      Cluster,
      cutlass::gemm::collective::StageCountAutoCarveout<
          static_cast<int>(sizeof(typename FusedEpilogue::SharedStorage))>,
      cutlass::gemm::collective::KernelScheduleAuto>::CollectiveOp;
  using Universal = cutlass::gemm::kernel::GemmUniversal<
      Shape<int, int, int, int>, Mainloop, CollectiveEpilogue, void>;
  using Gemm = cutlass::gemm::device::GemmUniversalAdapter<Universal>;
};

// N=256 MMA tile with a 2x2 cluster: the cluster tile becomes 256x512, so
// the activation (A) tile is multicast across two N-pairs and A L2 traffic is
// halved versus the 256x128 tile. Bit-identical accumulators (same K tile and
// block-scaled MMA order). The epilogue supports the single overlapping
// accumulator stage this tile selects.
using FusedSwiGluTactic0 =
    FusedSwiGluGemm<Shape<_256, _256, _256>, Shape<_2, _2, _1>>;

template <class Cfg>
struct PreparedFusedSwiGlu {
  using Gemm = typename Cfg::Gemm;
  Gemm gemm;
  void* workspace = nullptr;
  size_t workspace_bytes = 0;
  ~PreparedFusedSwiGlu() {
    if (workspace != nullptr) cudaFree(workspace);
  }
};

struct FusedSwiGluCacheEntry {
  const void* a;
  const void* a_sf;
  const void* b;
  const void* b_sf;
  void* packed;
  void* scales;
  int m, n, k, total_k, block_offset;
  float alpha, down_input_scale;
  void* implementation;
  int (*launch_fn)(void*, cudaStream_t);
};

template <class Cfg>
int fused_swiglu_launch(void* opaque, cudaStream_t stream) {
  auto* prepared = static_cast<PreparedFusedSwiGlu<Cfg>*>(opaque);
  return prepared->gemm.run(stream) == cutlass::Status::kSuccess ? 0 : -4;
}

template <class Cfg>
int fused_swiglu_prepare_and_launch(
    const void* a, const void* a_sf, const void* b, const void* b_sf,
    void* packed, void* scales, int m, int n, int k, int total_k,
    int block_offset, float alpha, float down_input_scale,
    cudaStream_t stream, void** implementation_out) {
  using Gemm = typename Cfg::Gemm;
  using StrideA = typename Gemm::GemmKernel::StrideA;
  using StrideB = typename Gemm::GemmKernel::StrideB;
  using SfConfig =
      typename Gemm::GemmKernel::CollectiveMainloop::Sm1xxBlkScaledConfig;
  using ElementSF = typename ElementA::ScaleFactorType;

  auto prepared = std::make_unique<PreparedFusedSwiGlu<Cfg>>();
  auto problem = cute::make_shape(m, n, k, 1);
  StrideA stride_a = cutlass::make_cute_packed_stride(StrideA{}, {m, k, 1});
  StrideB stride_b = cutlass::make_cute_packed_stride(StrideB{}, {n, k, 1});
  auto out_layout = CanonicalSfConfig::tile_atom_to_shape_SFB(
      cute::make_shape(1, m, total_k, 1));
  int probe = 0;
  if (const char* p = std::getenv("APXINF_QWEN38_FUSED_PROBE")) {
    if (p[0] == '1') probe = 1;
    else if (p[0] == '2') probe = 2;
  }
  int fast_quant = 0;
  if (const char* p = std::getenv("APXINF_QWEN38_FUSED_FASTQUANT")) {
    fast_quant = (p[0] == '1') ? 1 : 0;
  }
  int max_swizzle = 0;
  if (const char* p = std::getenv("APXINF_QWEN38_FUSED_SWIZZLE")) {
    max_swizzle = std::atoi(p);
  }
  auto raster = cutlass::gemm::kernel::detail::RasterOrderOptions::Heuristic;
  if (const char* p = std::getenv("APXINF_QWEN38_FUSED_RASTER")) {
    if (p[0] == 'm' || p[0] == 'M')
      raster = cutlass::gemm::kernel::detail::RasterOrderOptions::AlongM;
    else if (p[0] == 'n' || p[0] == 'N')
      raster = cutlass::gemm::kernel::detail::RasterOrderOptions::AlongN;
  }
  typename Gemm::Arguments args{
      cutlass::gemm::GemmUniversalMode::kGemm,
      problem,
      {reinterpret_cast<typename ElementA::DataType const*>(a), stride_a,
       reinterpret_cast<typename ElementB::DataType const*>(b), stride_b,
       reinterpret_cast<ElementSF const*>(a_sf),
       SfConfig::tile_atom_to_shape_SFA(problem),
       reinterpret_cast<ElementSF const*>(b_sf),
       SfConfig::tile_atom_to_shape_SFB(problem)},
      {alpha, down_input_scale, packed, scales, total_k, total_k / 16,
       block_offset, out_layout, probe, fast_quant},
      {},
      {max_swizzle, raster}};
  const size_t workspace_bytes = Gemm::get_workspace_size(args);
  if (workspace_bytes != 0) {
    if (cudaMalloc(&prepared->workspace, workspace_bytes) != cudaSuccess) {
      return -5;
    }
  }
  prepared->workspace_bytes = workspace_bytes;
  if (prepared->gemm.can_implement(args) != cutlass::Status::kSuccess ||
      prepared->gemm.initialize(args, prepared->workspace, stream) !=
          cutlass::Status::kSuccess) {
    return -2;
  }
  *implementation_out = prepared.release();
  return 0;
}

int nvfp4_fused_swiglu_gemm(
    const void* a, const void* a_sf, const void* b, const void* b_sf,
    void* packed, void* scales, int rows, int n, int k, int total_k,
    int block_offset, float alpha, float down_input_scale,
    cudaStream_t stream) {
  if (rows <= 0 || n <= 0 || k <= 0 || total_k <= 0 || block_offset < 0 ||
      (rows % 128) != 0 || (n % 128) != 0 || (k % 128) != 0 ||
      (total_k % 16) != 0 || block_offset + n / 32 > total_k / 16 ||
      !(alpha > 0.0f) || !(down_input_scale > 0.0f) || a == nullptr ||
      a_sf == nullptr || b == nullptr || b_sf == nullptr ||
      packed == nullptr || scales == nullptr) {
    return -10;
  }
  // The epilogue issues 32-byte (4-block) packed stores and 4-byte GemmAtom
  // scale stores, so both buffers and the block offset must be aligned to
  // their store widths.
  if ((reinterpret_cast<uintptr_t>(packed) & 31) != 0 ||
      (reinterpret_cast<uintptr_t>(scales) & 3) != 0 ||
      (block_offset % 4) != 0 || (total_k % 64) != 0) {
    return -13;
  }

  static std::vector<FusedSwiGluCacheEntry> cache;
  for (auto& entry : cache) {
    if (entry.a == a && entry.a_sf == a_sf && entry.b == b &&
        entry.b_sf == b_sf && entry.packed == packed &&
        entry.scales == scales && entry.m == rows && entry.n == n &&
        entry.k == k && entry.total_k == total_k &&
        entry.block_offset == block_offset && entry.alpha == alpha &&
        entry.down_input_scale == down_input_scale) {
      return entry.launch_fn(entry.implementation, stream);
    }
  }
  FusedSwiGluCacheEntry entry{};
  entry.a = a;
  entry.a_sf = a_sf;
  entry.b = b;
  entry.b_sf = b_sf;
  entry.packed = packed;
  entry.scales = scales;
  entry.m = rows;
  entry.n = n;
  entry.k = k;
  entry.total_k = total_k;
  entry.block_offset = block_offset;
  entry.alpha = alpha;
  entry.down_input_scale = down_input_scale;
  const int status = fused_swiglu_prepare_and_launch<FusedSwiGluTactic0>(
      a, a_sf, b, b_sf, packed, scales, rows, n, k, total_k, block_offset,
      alpha, down_input_scale, stream, &entry.implementation);
  if (status != 0) return status;
  entry.launch_fn = &fused_swiglu_launch<FusedSwiGluTactic0>;
  cache.push_back(entry);
  return entry.launch_fn(entry.implementation, stream);
}

}  // namespace apxinf::cuda_new::cutlass_ops
