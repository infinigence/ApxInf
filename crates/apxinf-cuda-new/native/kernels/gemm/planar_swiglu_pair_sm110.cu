// Paired VLM gate/up projection with the R268 planar BF16 SwiGLU epilogue.
#include "planar_swiglu_mainloop_sm110.cuh"

#include <cuda_bf16.h>
#include <cutlass/epilogue/collective/collective_builder.hpp>
#include <cutlass/gemm/device/gemm_universal_adapter.h>
#include <cutlass/gemm/kernel/gemm_universal.hpp>
#include <cutlass/util/packed_stride.hpp>

namespace cutlass::gemm::kernel::detail {

// Ten resident 2-SM clusters visit the 4x38 tile grid in a fixed round-robin.
struct PlanarSwigluFixedClusters {};

template <class Cluster, uint32_t Stages>
struct PlanarSwigluScheduler : PersistentTileSchedulerSm100<Cluster, Stages> {
  using Base = PersistentTileSchedulerSm100<Cluster, Stages>;
  using Work = typename Base::WorkTileInfo;
  static constexpr bool IsDynamicPersistent = false;
  static_assert(cute::size<0>(Cluster{}) == 2 && cute::size<1>(Cluster{}) == 1 &&
                cute::size<2>(Cluster{}) == 1);

  CUTLASS_DEVICE PlanarSwigluScheduler(typename Base::CLCResponse* response,
                                     typename Base::Params const& params, dim3 rank)
      : Base(response, params, rank) {}

  template <class Problem, class Tile, class Atom, class CS>
  CUTLASS_HOST_DEVICE static dim3 get_grid_shape(typename Base::Params const& params,
      Problem problem, Tile tile, Atom atom, CS cluster, KernelHardwareInfo hw) {
    auto original = Base::get_grid_shape(params, problem, tile, atom, cluster, hw);
    if (original.x != 8 || original.y != 38 || original.z != 1 || hw.sm_count != 20) {
      return dim3(0, 0, 0);
    }
    return dim3(20, 1, 1);
  }

  // M_idx is a CTA coordinate; the two ranks of each work tile advance together.
  CUTLASS_DEVICE static Work decode(int task, int rank) {
    if (task >= 4 * 38) return Work::invalid_work_tile();
    return {2 * (task % 4) + rank, task / 4, 0, true};
  }

  template <class CS>
  CUTLASS_DEVICE Work initial_work_tile_info(CS) const {
    return decode(int(blockIdx.x) / 2, int(blockIdx.x) % 2);
  }

  template <class Pipe, class State>
  CUTLASS_DEVICE auto fetch_next_work(Work cur, Pipe&, State) const {
    int id = 4 * cur.N_idx + cur.M_idx / 2;
    auto next = decode(id + 10, cur.M_idx % 2);
    // All CTAs signal when they reach their final tile. The down projection
    // may load B early, but must wait before accessing the planar output.
    if (!next.is_valid()) cudaTriggerProgrammaticLaunchCompletion();
    return cute::make_tuple(next, false);
  }
};

template <class Tile, class Cluster, uint32_t Stages>
struct TileSchedulerSelector<PlanarSwigluFixedClusters, arch::Sm100, Tile, Cluster, Stages, void> {
  using Scheduler = PlanarSwigluScheduler<Cluster, Stages>;
};

}  // namespace cutlass::gemm::kernel::detail

namespace apxinf::cuda_new::planar_swiglu {
namespace {

using Bf16 = cutlass::bfloat16_t;
using RowMajor = cutlass::layout::RowMajor;
using Tile = Shape<_128, _512, _64>;
using Cluster = Shape<_2, _1, _1>;
using AtomTile = Shape<_128, _256, _64>;
constexpr int kStages = 3;
constexpr int kFullN = 2 * kIntermediate;
constexpr int kRmsThreads = 128;
constexpr int kRmsPairs = kHidden / (2 * kRmsThreads);
static_assert(kRmsPairs * 2 * kRmsThreads == kHidden);

// BF16 residual and two-round weighted RMS. The even and odd accumulators
// reproduce the 256-lane reduction tree used by the separate RMS kernel.
__global__ void rounded_residual_rms(const __nv_bfloat162* a, const __nv_bfloat162* b,
    const __nv_bfloat162* weight, __nv_bfloat162* residual, __nv_bfloat162* normalized, float eps) {
  cudaTriggerProgrammaticLaunchCompletion();  // gate/up may now prefetch weights only
  const int lane = threadIdx.x;
  const int base = blockIdx.x * (kHidden / 2);
  __shared__ float partial[8], inverse;
  __nv_bfloat162 values[kRmsPairs];
  float even = 0.0f, odd = 0.0f;
#pragma unroll
  for (int j = 0; j < kRmsPairs; ++j) {
    const int i = base + lane + j * kRmsThreads;
    residual[i] = values[j] = __hadd2_rn(a[i], b[i]);
    const float2 v = __bfloat1622float2(values[j]);
    even = __fmaf_rn(v.x, v.x, even);
    odd = __fmaf_rn(v.y, v.y, odd);
  }
#pragma unroll
  for (int shift = 8; shift > 0; shift >>= 1) {
    even = __fadd_rn(even, __shfl_down_sync(0xffffffff, even, shift, 16));
    odd = __fadd_rn(odd, __shfl_down_sync(0xffffffff, odd, shift, 16));
  }
  if ((lane & 15) == 0) partial[lane >> 4] = __fadd_rn(even, odd);
  __syncthreads();
  if (lane < 32) {
    float sum = lane < 8 ? partial[lane] : 0.0f;
#pragma unroll
    for (int shift = 16; shift > 0; shift >>= 1) {
      sum = __fadd_rn(sum, __shfl_down_sync(0xffffffff, sum, shift));
    }
    if (lane == 0) inverse = rsqrtf(sum / kHidden + eps);
  }
  __syncthreads();
#pragma unroll
  for (int j = 0; j < kRmsPairs; ++j) {
    const int col = lane + j * kRmsThreads;
    const float2 v = __bfloat1622float2(values[j]);
    const float2 w = __bfloat1622float2(weight[col]);
    const auto unit = __floats2bfloat162_rn(__fmul_rn(v.x, inverse), __fmul_rn(v.y, inverse));
    const float2 z = __bfloat1622float2(unit);
    normalized[base + col] = __floats2bfloat162_rn(__fmul_rn(z.x, w.x), __fmul_rn(z.y, w.y));
  }
}

// Index by the exact bits of the rounded gate. Compute the same BF16 SiLU
// as the unfused path, including the intermediate activation round.
__global__ void fill_lut(unsigned short* lut) {
  const unsigned idx = blockIdx.x * blockDim.x + threadIdx.x;
  const float gate = __bfloat162float(__ushort_as_bfloat16(static_cast<unsigned short>(idx)));
  lut[idx] = __bfloat16_as_ushort(__float2bfloat16_rn(gate / (1.0f + expf(-gate))));
}

CUTLASS_DEVICE __nv_bfloat16 activation(__nv_bfloat16 gate, const unsigned short* lut) {
  return __ushort_as_bfloat16(__ldg(lut + __bfloat16_as_ushort(gate)));
}

CUTLASS_DEVICE uint32_t pack(__nv_bfloat16 lo, __nv_bfloat16 hi) {
  return uint32_t(__bfloat16_as_ushort(lo)) | (uint32_t(__bfloat16_as_ushort(hi)) << 16);
}

CUTLASS_DEVICE uint32_t product2(uint32_t silu, uint32_t up) {
  uint32_t out;
  asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(out) : "r"(silu), "r"(up));
  return out;
}

// Build the legal N256 atom with the stock builder; the actual N512 tile
// iterates it twice (gate and up). Use the stock no-SMEM epilogue only for its
// TMEM load and stride types. The planar epilogue owns the entire store.
using SeedEpilogue = typename cutlass::epilogue::collective::CollectiveBuilder<
    cutlass::arch::Sm100, cutlass::arch::OpClassTensorOp, AtomTile, Cluster, Shape<_64, _64>,
    float, float, void, RowMajor, 8, Bf16, RowMajor, 8, cutlass::epilogue::NoSmemWarpSpecialized2Sm,
    cutlass::epilogue::fusion::ScaledAcc<Bf16, float, float>>::CollectiveOp;

class PairedEpilogue {
 public:
  using DispatchPolicy = cutlass::epilogue::Sm100NoSmem;
  using EpilogueTile = SeedEpilogue::EpilogueTile;
  using ElementC = void;
  using StrideC = SeedEpilogue::StrideC;
  using ElementD = Bf16;
  using StrideD = SeedEpilogue::StrideD;
  using CopyOpT2R = SeedEpilogue::CopyOpT2R;
  using ThreadEpilogueOp = SeedEpilogue::ThreadEpilogueOp;
  using GmemTiledCopyC = void;
  using GmemTiledCopyD = void;
  static constexpr int ThreadCount = 128;
  static constexpr uint32_t TmaTransactionBytes = 0;

  // Keep the witness shared-storage footprint. Gate and up rendezvous in
  // registers, not in these reserved slots.
  struct SharedStorage { alignas(128) unsigned char reserved[256]; };
  struct Arguments {
    ElementD* ptr_D = nullptr;
    StrideD dD{};
    const unsigned short* lut = nullptr;
  };
  using Params = Arguments;

  template <class Problem>
  static constexpr Params to_underlying_arguments(Problem const&, Arguments const& args, void*) {
    return args;
  }
  template <class Problem>
  static size_t get_workspace_size(Problem const&, Arguments const&) { return 0; }
  template <class Problem>
  static cutlass::Status initialize_workspace(Problem const&, Arguments const&, void*,
      cudaStream_t, cutlass::CudaHostAdapter* = nullptr) {
    return cutlass::Status::kSuccess;
  }
  template <class Problem>
  static bool can_implement(Problem const& problem, Arguments const& args) {
    auto [m, n, k, l] = append<4>(problem, 1);
    return supported_rows(m) && n == kFullN && k == kHidden && l == 1 && args.ptr_D && args.lut;
  }

  CUTLASS_DEVICE PairedEpilogue(Params const& params, SharedStorage&) : params_(params) {}

  template <bool ReuseTmem = false, class Pipeline, class State, class Problem,
            class CtaTile, class CtaCoord, class AccEngine, class AccLayout>
  CUTLASS_DEVICE auto operator()(Pipeline pipeline, State state, Problem problem, CtaTile cta_tile,
                                CtaCoord cta_coord, Tensor<AccEngine, AccLayout> acc, SharedStorage&) {
    static_assert(is_tmem<AccEngine>::value && rank(AccLayout{}) == 3);
    static_assert(size<1>(AccLayout{}) == 1 && size<2>(AccLayout{}) == 2);
    static_assert(rank(Problem{}) == 4 && rank(CtaCoord{}) == 4 && !ReuseTmem);

    auto [m, full_n, k, l] = problem;
    auto [m_coord, n_coord, k_coord, l_coord] = cta_coord;
    auto compact = make_shape(m, full_n / 2, l);
    auto cta = make_shape(get<0>(cta_tile), shape_div(get<1>(cta_tile), _2{}));
    static_assert(size<1>(decltype(cta){}) == kPlane);
    // Output is [N/256, M, 256], without row padding between planes.
    auto* plane = params_.ptr_D + int64_t(n_coord) * m * kPlane;
    auto dst = make_tensor(make_gmem_ptr(plane), make_shape(m, Int<kPlane>{}, l),
                           make_stride(Int<kPlane>{}, _1{}, _0{}));
    auto dst_tile = local_tile(dst, cta, make_coord(m_coord, _0{}, l_coord));
    auto dst_epi = flat_divide(dst_tile, EpilogueTile{});

    auto gate_epi = flat_divide(acc(make_coord(_, _), _0{}, _0{}), EpilogueTile{});
    auto up_epi = flat_divide(acc(make_coord(_, _), _0{}, _1{}), EpilogueTile{});
    auto gate_partition = make_tmem_warp_partitioner(gate_epi(_, _, _0{}, _0{}));
    auto up_partition = make_tmem_warp_partitioner(up_epi(_, _, _0{}, _0{}));
    static_assert(size(typename decltype(gate_partition)::TiledLayout_TV{}) <= 4);
    static_assert(size(typename decltype(up_partition)::TiledLayout_TV{}) <= 4);
    auto tiled_t2r = make_tmem_copy(CopyOpT2R{}, gate_epi(_, _, _0{}, _0{}));
    const int thread = threadIdx.x % ThreadCount;
    const int warp = thread / 32;
    auto thread_t2r = tiled_t2r.get_slice(thread);
    auto gates = thread_t2r.partition_S(gate_epi);
    auto ups = thread_t2r.partition_S(up_epi);
    auto outputs = thread_t2r.partition_D(dst_epi);
    auto regs = make_tensor<typename AccEngine::value_type>(shape(outputs(_, _, _, _0{}, _0{})));
    auto rounded_gate = make_tensor<__nv_bfloat16>(shape(regs));
    auto rounded_up = make_tensor<__nv_bfloat16>(shape(regs));
    auto product = make_tensor<Bf16>(shape(regs));

    auto cD = local_tile(make_identity_tensor(compact), cta, make_coord(m_coord, n_coord, l_coord));
    auto coords = thread_t2r.partition_D(flat_divide(cD, EpilogueTile{}));
    constexpr auto common = decltype(max_common_layout(outputs(_, _, _, _0{}, _0{}), product)){};
    static_assert(decltype(size(common))::value >= 64);
    static_assert(decltype(size(product))::value == 64);
    const bool full_tile = elem_less(cD(size(cD) - 1), compact);

    constexpr int epi_m_tiles = CUTE_STATIC_V(size<3>(gates));
    constexpr int epi_n_tiles = CUTE_STATIC_V(size<4>(gates));
    for (int en = 0; en < epi_n_tiles; ++en) {
      for (int em = 0; em < epi_m_tiles; ++em) {
        auto gate = gates(_, _, _, em, en);
        auto up = ups(_, _, _, em, en);
        const int gate_owner = (gate.data().dp_ / 32) % 4;
        const int up_owner = (up.data().dp_ / 32) % 4;
        // Both operands are owned by the same warp for these fixed TMEM tiles.
        assert(gate_owner == up_owner);
        if (warp != gate_owner) continue;
        copy(tiled_t2r, gate, regs);
        CUTLASS_PRAGMA_UNROLL
        for (int i = 0; i < size(regs); ++i) rounded_gate(i) = __float2bfloat16_rn(regs(i));
        copy(tiled_t2r, up, regs);
        CUTLASS_PRAGMA_UNROLL
        for (int i = 0; i < size(regs); ++i) rounded_up(i) = __float2bfloat16_rn(regs(i));
        CUTLASS_PRAGMA_UNROLL
        for (int i = 0; i < size(product); i += 2) {
          const auto s0 = activation(rounded_gate(i), params_.lut);
          const auto s1 = activation(rounded_gate(i + 1), params_.lut);
          const auto p = product2(pack(s0, s1), pack(rounded_up(i), rounded_up(i + 1)));
          product(i) = Bf16::bitcast(uint16_t(p));
          product(i + 1) = Bf16::bitcast(uint16_t(p >> 16));
        }
        auto dst64 = coalesce(outputs(_, _, _, em, en));
        auto coord64 = coalesce(coords(_, _, _, em, en));
        auto parts = recast<uint64_t>(coalesce(product));
        // All 64 words are within one row; N divides the paired tile exactly.
        if (full_tile || elem_less(coord64(0), compact)) {
          CUTLASS_PRAGMA_UNROLL
          for (int i = 0; i < 4; ++i) {
            auto* ptr = &dst64(i * 16);
            asm volatile("st.global.v4.u64 [%0], {%1,%2,%3,%4};" ::
                "l"(ptr), "l"(parts(4 * i)), "l"(parts(4 * i + 1)),
                "l"(parts(4 * i + 2)), "l"(parts(4 * i + 3)) : "memory");
          }
        }
      }
    }
    // Non-owner warps must not release TMEM while an owner is still reading it.
    cutlass::arch::NamedBarrier::sync(ThreadCount, cutlass::arch::ReservedNamedBarriers::EpilogueBarrier);
    cutlass::arch::fence_view_async_tmem_load();
    pipeline.consumer_release(state);
    ++state;
    return make_tuple(state);
  }

 private:
  Params const& params_;
};

using Epilogue = cutlass::epilogue::collective::detail::Sm100TmaWarpSpecializedAdapter<PairedEpilogue>;
using Atom = typename cutlass::gemm::collective::CollectiveBuilder<
    cutlass::arch::Sm100, cutlass::arch::OpClassTensorOp, Bf16, RowMajor, 16, Bf16, RowMajor, 16,
    float, AtomTile, Cluster, cutlass::gemm::collective::StageCount<kStages>,
    cutlass::gemm::KernelTmaWarpSpecialized2SmSm100>::CollectiveOp;
// A 128x512 tile uses 64x512 TMEM per CTA, giving two accumulator stages.
using Dispatch = cutlass::gemm::MainloopSm100TmaUmmaWarpSpecialized<kStages, 2, 2, Cluster>;
using Base = cutlass::gemm::collective::CollectiveMma<Dispatch, Tile,
    Bf16, Atom::StrideA, Bf16, Atom::StrideB, Atom::TiledMma,
    Atom::GmemTiledCopyA, Atom::SmemLayoutAtomA, Atom::SmemCopyAtomA, Atom::TransformA,
    Atom::GmemTiledCopyB, Atom::SmemLayoutAtomB, Atom::SmemCopyAtomB, Atom::TransformB>;
using Mainloop = CompactMainloop<Base, PairLayout>;
using Kernel = cutlass::gemm::kernel::GemmUniversal<Shape<int, int, int, int>, Mainloop, Epilogue,
    cutlass::gemm::kernel::detail::PlanarSwigluFixedClusters>;
using Device = cutlass::gemm::device::GemmUniversalAdapter<Kernel>;

}  // namespace

extern "C" int apxinf_planar_swiglu_residual_rms(const void* a, const void* b, const void* weight,
    void* residual, void* normalized, int rows, float eps, cudaStream_t stream) {
  if (!supported_rows(rows) || !stream || eps != 1.0e-6f || !aligned(a, 4) ||
      !aligned(b, 4) || !aligned(weight, 4) || !aligned(residual, 4) || !aligned(normalized, 4)) {
    return cudaErrorInvalidValue;
  }
  using Pair = __nv_bfloat162;
  rounded_residual_rms<<<rows, kRmsThreads, 0, stream>>>(static_cast<const Pair*>(a),
      static_cast<const Pair*>(b), static_cast<const Pair*>(weight), static_cast<Pair*>(residual),
      static_cast<Pair*>(normalized), eps);
  return cudaGetLastError();
}

extern "C" int apxinf_planar_swiglu_prepare_lut(unsigned short* lut, cudaStream_t stream) {
  if (!stream || !aligned(lut, 128)) return cudaErrorInvalidValue;
  fill_lut<<<256, 256, 0, stream>>>(lut);
  return cudaGetLastError();
}

extern "C" int apxinf_planar_swiglu_pair(const void* input, const void* pair, void* planar,
                                        int m, cudaStream_t stream, const unsigned short* lut) {
  if (!supported_rows(m) || !stream || !aligned(input, 32) || !aligned(pair, 32) ||
      !aligned(planar, 32) || !aligned(lut, 128)) return cudaErrorInvalidValue;
  cutlass::KernelHardwareInfo hw{};
  const cudaError_t cuda = current_hardware(hw);
  if (cuda != cudaSuccess) return cuda;

  CUtensorMap b_map{};
  const CUresult driver = encode_b(b_map, pair, kFullN * kHidden, Mainloop::kBoxRows);
  if (driver != CUDA_SUCCESS) return status(driver);
  const auto sa = cutlass::make_cute_packed_stride(Kernel::StrideA{}, make_shape(m, kHidden, 1));
  const auto sb = cutlass::make_cute_packed_stride(Kernel::StrideB{}, make_shape(kFullN, kHidden, 1));
  const auto sd = cutlass::make_cute_packed_stride(Kernel::StrideD{}, make_shape(m, kIntermediate, 1));
  Kernel::Arguments args{cutlass::gemm::GemmUniversalMode::kGemm, {m, kFullN, kHidden, 1},
      {{static_cast<const Bf16*>(input), sa, static_cast<const Bf16*>(pair), sb}, &b_map},
      {static_cast<Bf16*>(planar), sd, lut}, hw, {}};
  auto result = Device::can_implement(args);
  if (result != cutlass::Status::kSuccess) return status(result);
  if (Device::get_workspace_size(args) != 0) return status(cutlass::Status::kErrorWorkspaceNull);
  Device operation;
  result = operation.initialize(args, nullptr, stream);
  if (result != cutlass::Status::kSuccess) return status(result);
  return status(operation.run(stream, nullptr, /*launch_with_pdl=*/true));
}

}  // namespace apxinf::cuda_new::planar_swiglu
