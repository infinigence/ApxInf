#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <memory>
#include <new>

#include <cute/tensor.hpp>
#include <cutlass/epilogue/collective/collective_builder.hpp>
#include <cutlass/epilogue/fusion/sm90_callbacks_tma_warpspecialized.hpp>
#include <cutlass/gemm/collective/collective_builder.hpp>
#include <cutlass/gemm/device/gemm_universal_adapter.h>
#include <cutlass/gemm/kernel/gemm_universal.hpp>
#include <cutlass/numeric_conversion.h>
#include <cutlass/util/packed_stride.hpp>

namespace cutlass::gemm::kernel::detail {

struct RoundedBiasGeluFixedClusters {};

template <class Cluster, uint32_t Stages>
struct RoundedBiasGeluScheduler : PersistentTileSchedulerSm100<Cluster, Stages> {
  using Base = PersistentTileSchedulerSm100<Cluster, Stages>;
  using Work = typename Base::WorkTileInfo;
  static constexpr bool IsDynamicPersistent = false;
  static_assert(cute::size<0>(Cluster{}) == 2 && cute::size<1>(Cluster{}) == 1 &&
                cute::size<2>(Cluster{}) == 1);

  CUTLASS_DEVICE RoundedBiasGeluScheduler(typename Base::CLCResponse* response,
                                         const typename Base::Params& params, dim3 rank)
      : Base(response, params, rank) {}

  template <class Problem, class Tile, class Atom, class CS>
  CUTLASS_HOST_DEVICE static dim3 get_grid_shape(const typename Base::Params& params,
      Problem problem, Tile tile, Atom atom, CS cluster, KernelHardwareInfo hw) {
    const auto original = Base::get_grid_shape(params, problem, tile, atom, cluster, hw);
    if (original.x != 24 || original.y != 17 || original.z != 1 || hw.sm_count != 20) {
      return dim3(0, 0, 0);
    }
    return dim3(20, 1, 1);
  }

  // Ten 2-CTA clusters traverse a 12-by-17 logical tile grid.
  CUTLASS_DEVICE static Work decode(int task, int rank) {
    if (task >= 12 * 17) return Work::invalid_work_tile();
    return {2 * (task % 12) + rank, task / 12, 0, true};
  }

  template <class CS>
  CUTLASS_DEVICE Work initial_work_tile_info(CS) const {
    return decode(int(blockIdx.x) / 2, int(blockIdx.x) % 2);
  }

  template <class Pipe, class State>
  CUTLASS_DEVICE auto fetch_next_work(Work current, Pipe&, State) const {
    const int task = 12 * current.N_idx + current.M_idx / 2;
    return cute::make_tuple(decode(task + 10, current.M_idx % 2), false);
  }
};

template <class Tile, class Cluster, uint32_t Stages>
struct TileSchedulerSelector<RoundedBiasGeluFixedClusters, arch::Sm100, Tile, Cluster, Stages, void> {
  using Scheduler = RoundedBiasGeluScheduler<Cluster, Stages>;
};

}  // namespace cutlass::gemm::kernel::detail

namespace apxinf::cuda_new::rounded_bias_gelu {
using namespace cute;
using Bf = cutlass::bfloat16_t;
using RowMajor = cutlass::layout::RowMajor;
using Tile = Shape<_128, _256, _64>;
using Cluster = Shape<_2, _1, _1>;
constexpr int M = 1458, N = 4304, K = 1152;
constexpr unsigned kTableWords = 65536;
constexpr auto kRound = cutlass::FloatRoundStyle::round_to_nearest;

struct GeluTable { const unsigned short* values; };

template <class T> struct RoundedBiasGelu;
template <> struct RoundedBiasGelu<float> { using Arguments = GeluTable; };
template <int Count> struct RoundedBiasGelu<cutlass::Array<float, Count>> {
  CUTLASS_DEVICE cutlass::Array<Bf, Count> operator()(const cutlass::Array<float, Count>& accumulator,
      const cutlass::Array<float, Count>& bias, const GeluTable& table) const {
    cutlass::Array<Bf, Count> output;
    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < Count; ++i) {
      const auto rounded = __float2bfloat16_rn(__fadd_rn(accumulator[i], bias[i]));
      output[i] = Bf::bitcast(__ldg(table.values + __bfloat16_as_ushort(rounded)));
    }
    return output;
  }
};

__global__ void make_gelu_table(unsigned short* table) {
  constexpr int kWidth = 8;
  const unsigned first = (blockIdx.x * blockDim.x + threadIdx.x) * kWidth;
  cutlass::Array<float, kWidth> fp;
  CUTLASS_PRAGMA_UNROLL
  for (int i = 0; i < kWidth; ++i) {
    const float x = __bfloat162float(__ushort_as_bfloat16(static_cast<unsigned short>(first + i)));
    const float inner = 0.7978845608028654f * (x + 0.044715f * x * x * x);
    fp[i] = 0.5f * x * (1.0f + tanhf(inner));
  }
  const auto bf = cutlass::NumericArrayConverter<Bf, float, kWidth, kRound>{}(fp);
  CUTLASS_PRAGMA_UNROLL
  for (int i = 0; i < kWidth; ++i) table[first + i] = static_cast<Bf>(bf[i]).raw();
}

using Acc = cutlass::epilogue::fusion::Sm90AccFetch;
using Bias = cutlass::epilogue::fusion::Sm90RowBroadcast<0, Tile, Bf, float, Stride<_0, _1, _0>>;
using Compute = cutlass::epilogue::fusion::Sm90Compute<RoundedBiasGelu, Bf, float, kRound>;
using Fusion = cutlass::epilogue::fusion::Sm90EVT<Compute, Acc, Bias>;
using Epilogue = typename cutlass::epilogue::collective::CollectiveBuilder<
    cutlass::arch::Sm100, cutlass::arch::OpClassTensorOp, Tile, Cluster,
    cutlass::epilogue::collective::EpilogueTileAuto, float, float, void, RowMajor,
    8, Bf, RowMajor, 8, cutlass::epilogue::collective::EpilogueScheduleAuto, Fusion>::CollectiveOp;
using Mainloop = typename cutlass::gemm::collective::CollectiveBuilder<
    cutlass::arch::Sm100, cutlass::arch::OpClassTensorOp, Bf, RowMajor, 16, Bf, RowMajor, 16,
    float, Tile, Cluster,
    cutlass::gemm::collective::StageCountAutoCarveout<static_cast<int>(sizeof(Epilogue::SharedStorage))>,
    cutlass::gemm::KernelTmaWarpSpecialized2SmSm100>::CollectiveOp;
using Kernel = cutlass::gemm::kernel::GemmUniversal<Shape<int, int, int, int>, Mainloop, Epilogue,
    cutlass::gemm::kernel::detail::RoundedBiasGeluFixedClusters>;
using Device = cutlass::gemm::device::GemmUniversalAdapter<Kernel>;

struct Plan {
  Device gemm;
  cudaStream_t stream = nullptr;
};

bool aligned(const void* ptr, std::uintptr_t alignment) {
  return ptr && reinterpret_cast<std::uintptr_t>(ptr) % alignment == 0;
}

extern "C" int apxinf_rounded_bias_gelu_prepare(const void* x, const void* w, const void* bias,
    void* y, const unsigned short* table, cudaStream_t stream, void** out) {
  if (!out) return -1;
  *out = nullptr;
  if (!stream || !aligned(x, 32) || !aligned(w, 32) || !aligned(bias, 32) ||
      !aligned(y, 32) || !aligned(table, 128)) return -1;
  cutlass::KernelHardwareInfo hw{};
  if (cudaGetDevice(&hw.device_id) != cudaSuccess ||
      cudaDeviceGetAttribute(&hw.sm_count, cudaDevAttrMultiProcessorCount, hw.device_id) != cudaSuccess ||
      hw.sm_count != 20) return -2;
  const auto sa = cutlass::make_cute_packed_stride(Kernel::StrideA{}, make_shape(M, K, 1));
  const auto sb = cutlass::make_cute_packed_stride(Kernel::StrideB{}, make_shape(N, K, 1));
  const auto sc = cutlass::make_cute_packed_stride(Kernel::StrideC{}, make_shape(M, N, 1));
  const auto sd = cutlass::make_cute_packed_stride(Kernel::StrideD{}, make_shape(M, N, 1));
  const Fusion::Arguments fuse{{}, typename Bias::Arguments{static_cast<const Bf*>(bias)}, {table}};
  const Kernel::Arguments args{cutlass::gemm::GemmUniversalMode::kGemm, {M, N, K, 1},
      {static_cast<const Bf*>(x), sa, static_cast<const Bf*>(w), sb},
      {fuse, nullptr, sc, static_cast<Bf*>(y), sd}, hw, {}};
  auto plan = std::unique_ptr<Plan>(new (std::nothrow) Plan());
  if (!plan || plan->gemm.can_implement(args) != cutlass::Status::kSuccess) return -3;
  if (Device::get_workspace_size(args) != 0) return -4;
  if (plan->gemm.initialize(args, nullptr, stream) != cutlass::Status::kSuccess) return -5;
  plan->stream = stream;
  *out = plan.release();
  return 0;
}

extern "C" int apxinf_rounded_bias_gelu_enqueue(void* handle, cudaStream_t stream) {
  auto* plan = static_cast<Plan*>(handle);
  if (!plan || plan->stream != stream) return -1;
  return plan->gemm.run(stream) == cutlass::Status::kSuccess ? 0 : -2;
}

extern "C" void apxinf_rounded_bias_gelu_destroy(void* handle) {
  delete static_cast<Plan*>(handle);
}

extern "C" int apxinf_rounded_bias_gelu_prepare_table(unsigned short* table, cudaStream_t stream) {
  if (!stream || !aligned(table, 128)) return -1;
  make_gelu_table<<<kTableWords / (8 * 256), 256, 0, stream>>>(table);
  return static_cast<int>(cudaGetLastError());
}
}  // namespace apxinf::cuda_new::rounded_bias_gelu
