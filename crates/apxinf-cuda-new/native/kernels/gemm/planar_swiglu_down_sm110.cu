// VLM down projection consuming the paired epilogue's [K/256, M, 256] BF16 output.
#include "planar_swiglu_mainloop_sm110.cuh"

#include <cutlass/epilogue/collective/collective_builder.hpp>
#include <cutlass/gemm/device/gemm_universal_adapter.h>
#include <cutlass/gemm/kernel/gemm_universal.hpp>
#include <cutlass/util/packed_stride.hpp>

#include <new>

namespace apxinf::cuda_new::planar_swiglu {
namespace {

using Bf16 = cutlass::bfloat16_t;
using RowMajor = cutlass::layout::RowMajor;
using Tile = Shape<_256, _256, _128>;
// The two 2-SM MMA groups share B by multicast across M. There is no split-K.
using Cluster = Shape<_4, _1, _1>;
using Epilogue = typename cutlass::epilogue::collective::CollectiveBuilder<
    cutlass::arch::Sm100, cutlass::arch::OpClassTensorOp, Tile, Cluster,
    cutlass::epilogue::collective::EpilogueTileAuto, float, float, void, RowMajor,
    8, Bf16, RowMajor, 8, cutlass::epilogue::collective::EpilogueScheduleAuto>::CollectiveOp;
using Base = typename cutlass::gemm::collective::CollectiveBuilder<
    cutlass::arch::Sm100, cutlass::arch::OpClassTensorOp, Bf16, RowMajor, 16, Bf16, RowMajor, 16,
    float, Tile, Cluster,
    cutlass::gemm::collective::StageCountAutoCarveout<static_cast<int>(sizeof(Epilogue::SharedStorage))>,
    cutlass::gemm::KernelTmaWarpSpecialized2SmSm100>::CollectiveOp;
using Mainloop = CompactMainloop<Base, DownLayout>;
using Kernel = cutlass::gemm::kernel::GemmUniversal<Shape<int, int, int, int>, Mainloop, Epilogue, void>;
using Device = cutlass::gemm::device::GemmUniversalAdapter<Kernel>;

struct Plan {
  Kernel::Params params;
  cudaStream_t stream;
  int device;
};

}  // namespace

extern "C" int apxinf_planar_swiglu_down_prepare(int m, const void* planar, const void* weights,
                                                void* output, cudaStream_t stream, void** handle) {
  if (!handle) return cudaErrorInvalidValue;
  *handle = nullptr;
  if (!supported_rows(m) || !stream || !aligned(planar, 32) || !aligned(weights, 32) ||
      !aligned(output, 32)) return cudaErrorInvalidValue;
  cutlass::KernelHardwareInfo hw{};
  cudaError_t cuda = current_hardware(hw);
  if (cuda != cudaSuccess) return cuda;

  CUtensorMap b_map{};
  const CUresult driver = encode_b(b_map, weights, kHidden * kIntermediate, Mainloop::kBoxRows);
  if (driver != CUDA_SUCCESS) return status(driver);
  const auto sa = cutlass::make_cute_packed_stride(Kernel::StrideA{}, make_shape(m, kIntermediate, 1));
  const auto sb = cutlass::make_cute_packed_stride(Kernel::StrideB{}, make_shape(kHidden, kIntermediate, 1));
  const auto sc = cutlass::make_cute_packed_stride(Kernel::StrideC{}, make_shape(m, kHidden, 1));
  const auto sd = cutlass::make_cute_packed_stride(Kernel::StrideD{}, make_shape(m, kHidden, 1));
  Kernel::Arguments args{cutlass::gemm::GemmUniversalMode::kGemm, {m, kHidden, kIntermediate, 1},
      {{static_cast<const Bf16*>(planar), sa, static_cast<const Bf16*>(weights), sb}, &b_map},
      {{1.0f, 0.0f}, nullptr, sc, static_cast<Bf16*>(output), sd}, hw, {}};
  const auto result = Device::can_implement(args);
  if (result != cutlass::Status::kSuccess) return status(result);
  if (Device::get_workspace_size(args) != 0) return status(cutlass::Status::kErrorWorkspaceNull);

  // Equivalent to the workspace-free part of GemmUniversalAdapter::initialize:
  // set the function attribute and make host launch parameters. Do not call
  // initialize_workspace or submit any work to the stream during prepare.
  if constexpr (Kernel::SharedStorageSize >= (48 << 10)) {
    cuda = cudaFuncSetAttribute(cutlass::device_kernel<Kernel>,
                                cudaFuncAttributeMaxDynamicSharedMemorySize, Kernel::SharedStorageSize);
    if (cuda != cudaSuccess) return cuda;
  }
  auto* plan = new (std::nothrow) Plan{Kernel::to_underlying_arguments(args, nullptr), stream,
                                       hw.device_id};
  if (!plan) return cudaErrorMemoryAllocation;
  *handle = plan;
  return 0;
}

extern "C" int apxinf_planar_swiglu_down_enqueue(void* handle, cudaStream_t stream) {
  auto* plan = static_cast<Plan*>(handle);
  if (!plan || plan->stream != stream) return cudaErrorInvalidValue;
  int device = -1;
  const cudaError_t cuda = cudaGetDevice(&device);
  if (cuda != cudaSuccess) return cuda;
  if (device != plan->device) return cudaErrorInvalidDevice;
  // Its first load prologue can fetch immutable weights before the producer completes.
  return status(Device::run(plan->params, stream, nullptr, /*launch_with_pdl=*/true));
}

extern "C" void apxinf_planar_swiglu_down_destroy(void* handle) {
  delete static_cast<Plan*>(handle);
}

}  // namespace apxinf::cuda_new::planar_swiglu
