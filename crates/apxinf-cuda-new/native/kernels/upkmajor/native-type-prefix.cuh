// Copyright 2026 apxinf contributors.
// BF16 GEMM with BF16 accumulator rounding followed by squared ReLU
// (relu(x)^2 = fmaxf(x,0)^2), the Cosmos3-Edge MoT MLP activation.

#if defined(__CUDA_ARCH_FEAT_SM101_ALL)
#define CUTLASS_ARCH_MMA_SM100A_ENABLED 1
#endif

#include <cuda_bf16.h>


#include <cuda_runtime.h>
#include <math.h>

#include <cstdint>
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
// packed_stride is only used by excluded runtime plan

using namespace cute;

#include "native-activation.cuh"

namespace apxinf_native_bf16_detail {

struct Relu2Arguments {};

CUTLASS_DEVICE float production_relu2(float acc) {
  const float value = __bfloat162float(__float2bfloat16_rn(acc));
  return fmaxf(value, 0.0f) * fmaxf(value, 0.0f);
}

template <class T>
struct StagedRelu2;
template <>
struct StagedRelu2<float> {
  using Arguments = Relu2Arguments;
  CUTLASS_DEVICE float operator()(float const& acc, Arguments const&) const {
    return production_relu2(acc);
  }
};
template <int N>
struct StagedRelu2<cutlass::Array<float, N>> {
  using Arguments = Relu2Arguments;
  CUTLASS_DEVICE cutlass::Array<cutlass::bfloat16_t, N> operator()(
      cutlass::Array<float, N> const& acc, Arguments const&) const {
    cutlass::Array<cutlass::bfloat16_t, N> result;
    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < N / 2; ++i) {
      union PackedBits { uint32_t bits; __nv_bfloat162 value; CUTLASS_DEVICE PackedBits():bits(0){} } rounded;
      rounded.value = __floats2bfloat162_rn(acc[2*i], acc[2*i+1]);
      const uint32_t y = native_relu2_from_rounded(rounded.bits);
      result[2*i] = cutlass::bfloat16_t::bitcast(uint16_t(y));
      result[2*i+1] = cutlass::bfloat16_t::bitcast(uint16_t(y >> 16));
    }
    if constexpr (N % 2) result[N-1] = cutlass::bfloat16_t(production_relu2(acc[N-1]));
    return result;
  }
};

using ElementSource = void;
using ElementOutput = cutlass::bfloat16_t;
using ElementCompute = float;
constexpr auto kRound = cutlass::FloatRoundStyle::round_to_nearest;
using Relu2EVTBase = cutlass::epilogue::fusion::Sm90EVT<
    cutlass::epilogue::fusion::Sm90Compute<
        StagedRelu2, ElementOutput, ElementCompute, kRound>,
    cutlass::epilogue::fusion::Sm90AccFetch>;

struct Relu2EVT : Relu2EVTBase {
  using Relu2EVTBase::Relu2EVTBase;
};

struct Relu2Operation : cutlass::epilogue::fusion::FusionOperation {
  using ElementOutput = apxinf_native_bf16_detail::ElementOutput;
  using ElementCompute = apxinf_native_bf16_detail::ElementCompute;
  using ElementSource = apxinf_native_bf16_detail::ElementSource;
  static constexpr bool IsSourceSupported = false;
};

}  // namespace apxinf_native_bf16_detail

namespace cutlass::epilogue::fusion {
template <>
struct FusionCallbacksTraits<apxinf_native_bf16_detail::Relu2EVT> {
  using DispatchPolicy = void;
  using Callbacks = apxinf_native_bf16_detail::Relu2EVT;
  using Operation = apxinf_native_bf16_detail::Relu2Operation;
  using CtaTile_MNK = void;
  using EpilogueTile_MN = void;
  using ElementCompute = apxinf_native_bf16_detail::ElementCompute;
};
}  // namespace cutlass::epilogue::fusion

namespace apxinf_native_bf16::cuda_new::cutlass_ops {

template <typename TileShape, typename ClusterShape,
          typename MainloopSchedule,
          int Swizzle_ = 0,
          cutlass::gemm::kernel::detail::RasterOrderOptions Raster_ =
              cutlass::gemm::kernel::detail::RasterOrderOptions::Heuristic>
struct StagedRelu2Gemm {
  static constexpr int Swizzle = Swizzle_;
  static constexpr auto Raster = Raster_;
  using ElementInput = cutlass::bfloat16_t;
  using ElementSource = void;
  using ElementOutput = cutlass::bfloat16_t;
  using ElementAccumulator = float;
  using ElementCompute = float;
  using LayoutA = cutlass::layout::RowMajor;
  using LayoutB = cutlass::layout::RowMajor;
  using LayoutC = cutlass::layout::RowMajor;
  using LayoutD = cutlass::layout::RowMajor;
  static constexpr int AlignmentInput = 16;
  static constexpr int AlignmentC = 8;
  static constexpr int AlignmentD = 8;

  using CollectiveEpilogue =
      typename cutlass::epilogue::collective::CollectiveBuilder<
          cutlass::arch::Sm100, cutlass::arch::OpClassTensorOp, TileShape,
          ClusterShape, cutlass::epilogue::collective::EpilogueTileAuto,
          ElementAccumulator, ElementCompute, ElementSource, LayoutC,
          AlignmentC, ElementOutput, LayoutD, AlignmentD,
          cutlass::epilogue::collective::EpilogueScheduleAuto,
          apxinf_native_bf16_detail::Relu2EVT>::CollectiveOp;
  using CollectiveMainloop =
      typename cutlass::gemm::collective::CollectiveBuilder<
          cutlass::arch::Sm100, cutlass::arch::OpClassTensorOp,
          ElementInput, LayoutA, AlignmentInput,
          ElementInput, LayoutB, AlignmentInput,
          ElementAccumulator, TileShape, ClusterShape,
          cutlass::gemm::collective::StageCountAutoCarveout<
              static_cast<int>(sizeof(
                  typename CollectiveEpilogue::SharedStorage))>,
          MainloopSchedule>::CollectiveOp;
  using Kernel = cutlass::gemm::kernel::GemmUniversal<
      Shape<int, int, int, int>, CollectiveMainloop, CollectiveEpilogue, void>;
  using Device = cutlass::gemm::device::GemmUniversalAdapter<Kernel>;
};

}  // namespace apxinf_native_bf16::cuda_new::cutlass_ops

