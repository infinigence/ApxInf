/*
 * Mainloop adapted from CUTLASS sm100_mma_warpspecialized.hpp.
 * Copyright (c) 2023 - 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions are met:
 * 1. Redistributions of source code must retain the above copyright notice, this
 * list of conditions and the following disclaimer.
 * 2. Redistributions in binary form must reproduce the above copyright notice,
 * this list of conditions and the following disclaimer in the documentation
 * and/or other materials provided with the distribution.
 * 3. Neither the name of the copyright holder nor the names of its
 * contributors may be used to endorse or promote products derived from
 * this software without specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 * AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
 * ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
 * LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
 * CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
 * SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
 * INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
 * CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
 * ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
 * POSSIBILITY OF SUCH DAMAGE.
 */
#pragma once

#include "planar_swiglu_sm110.cuh"

#include <cute/tensor.hpp>
#include <cutlass/gemm/collective/collective_builder.hpp>

#include <cstring>
#include <type_traits>

namespace apxinf::cuda_new::planar_swiglu {

using namespace cute;

struct PairLayout {};
struct DownLayout {};

// Reuse CUTLASS storage, pipelines and TMEM helpers without replacing a vendor
// specialization. The layout tag gives each packed variant its own identity.
template <class Base, class Layout>
struct CompactMainloop {
  static constexpr bool kDown = std::is_same_v<Layout, DownLayout>;
  static_assert(kDown || std::is_same_v<Layout, PairLayout>);
  using DispatchPolicy = typename Base::DispatchPolicy;
  using ClusterShape = typename DispatchPolicy::ClusterShape;
  using TileShape = typename Base::TileShape;
  using TiledMma = typename Base::TiledMma;
  using ArchTag = typename Base::ArchTag;
  using ElementA = typename Base::ElementA;
  using ElementB = typename Base::ElementB;
  using ElementAccumulator = typename Base::ElementAccumulator;
  using AtomThrShapeMNK = typename Base::AtomThrShapeMNK;
  using CtaShape_MNK = typename Base::CtaShape_MNK;
  using StrideA = typename Base::StrideA;
  using StrideB = typename Base::StrideB;
  using TmaInternalElementA = typename Base::TmaInternalElementA;
  using TmaInternalElementB = typename Base::TmaInternalElementB;
  using GmemTiledCopyA = typename Base::GmemTiledCopyA;
  using GmemTiledCopyB = typename Base::GmemTiledCopyB;
  using SmemLayoutA = typename Base::SmemLayoutA;
  using SmemLayoutB = typename Base::SmemLayoutB;
  using MainloopPipeline = typename Base::MainloopPipeline;
  using MainloopPipelineState = typename Base::MainloopPipelineState;
  using PipelineStorage = typename Base::PipelineStorage;
  using TensorStorage = typename Base::TensorStorage;
  static constexpr auto TmaTransactionBytes = Base::TmaTransactionBytes;

  static constexpr int kTileN = size<1>(TileShape{});
  static constexpr int kTileK = size<2>(TileShape{});
  static constexpr int kDepth = kDown ? kIntermediate : kHidden;
  static constexpr int kBoxRows = kDown ? 128 : 256;
  static_assert(!Base::IsDynamicCluster && !Base::IsRuntimeDataType);
  static_assert(size<0>(TileShape{}) == (kDown ? 256 : 128));
  static_assert(kTileN == (kDown ? 256 : 512) && kTileK == (kDown ? 128 : 64));
  static_assert(size<0>(ClusterShape{}) == (kDown ? 4 : 2));
  static_assert(size<3>(SmemLayoutB{}) == 3);
  static_assert(std::is_same_v<GmemTiledCopyB,
      std::conditional_t<kDown, SM100_TMA_2SM_LOAD_MULTICAST, SM100_TMA_2SM_LOAD>>);

  struct Arguments {
    typename Base::Arguments dense;
    const CUtensorMap* packed_b;
  };

  CUTE_HOST_DEVICE static auto a_shape(int m, int k, int l) {
    // Bound M within each plane so a partial M tile cannot read the next plane.
    if constexpr (kDown) return make_shape(m, make_shape(Int<kPlane>{}, k / kPlane), l);
    else return make_shape(m, k, l);
  }

  CUTE_HOST_DEVICE static auto a_stride(int m, StrideA stride) {
    if constexpr (kDown) {
      return make_stride(Int<kPlane>{}, make_stride(_1{}, int64_t(m) * kPlane), get<2>(stride));
    } else {
      return stride;
    }
  }

  CUTE_HOST_DEVICE static auto b_shape(int n, int k, int l) {
    return make_shape(make_shape(Int<kTileN>{}, n / kTileN), k, l);
  }

  CUTE_HOST_DEVICE static auto b_stride(int k, int64_t batch_stride) {
    return make_stride(make_stride(_1{}, int64_t(kTileN) * k), Int<kTileN>{}, batch_stride);
  }

  using ClusterLayout = decltype(tiled_divide(make_layout(ClusterShape{}),
                                             make_tile(typename TiledMma::AtomThrID{})));
  using TmaA = decltype(make_tma_atom_A_sm100<TmaInternalElementA>(
      GmemTiledCopyA{}, make_tensor(recast_ptr<TmaInternalElementA>(nullptr),
                                   a_shape(497, kDepth, 1), a_stride(497, StrideA{})),
      SmemLayoutA{}(_, _, _, _0{}), TileShape{}, TiledMma{}, ClusterLayout{}));
  using TmaB = decltype(make_tma_atom_B_sm100<TmaInternalElementB>(
      GmemTiledCopyB{}, make_tensor(recast_ptr<TmaInternalElementB>(nullptr),
                                   b_shape(kTileN, kDepth, 1), b_stride(kDepth, 0)),
      SmemLayoutB{}(_, _, _, _0{}), TileShape{}, TiledMma{}, ClusterLayout{}));

  struct Params {
    TmaA tma_load_a;
    TmaB tma_load_b;
  };

  template <class ProblemShape>
  static Params to_underlying_arguments(ProblemShape const& problem, Arguments const& args,
                                        void*, cutlass::KernelHardwareInfo const&) {
    auto [m, n, k, l] = append<4>(problem, 1);
    auto a = make_tensor(recast_ptr<TmaInternalElementA>(args.dense.ptr_A),
                         a_shape(m, k, l), a_stride(m, args.dense.dA));
    auto b = make_tensor(recast_ptr<TmaInternalElementB>(args.dense.ptr_B),
                         b_shape(n, k, l), b_stride(k, get<2>(args.dense.dB)));
    auto tma_a = make_tma_atom_A_sm100<TmaInternalElementA>(
        GmemTiledCopyA{}, a, SmemLayoutA{}(_, _, _, _0{}), TileShape{}, TiledMma{}, ClusterLayout{});
    // Keep the CuTe partition/SMEM mapping but use the physical packed slab
    // descriptor, whose encoding was checked by the host caller.
    auto tma_b = make_tma_atom_B_sm100<TmaInternalElementB>(
        GmemTiledCopyB{}, b, SmemLayoutB{}(_, _, _, _0{}), TileShape{}, TiledMma{}, ClusterLayout{});
    static_assert(sizeof(CUtensorMap) == sizeof(tma_b.tma_desc_));
    std::memcpy(&tma_b.tma_desc_, args.packed_b, sizeof(CUtensorMap));
    return {tma_a, tma_b};
  }

  template <class ProblemShape>
  static bool can_implement(ProblemShape const& problem, Arguments const& args) {
    return Base::can_implement(problem, args.dense);
  }

  CUTLASS_DEVICE CompactMainloop(Params const& params, ClusterShape, uint32_t rank)
      : tma_a_(&params.tma_load_a), tma_b_(&params.tma_load_b), rank_(rank) {}

  CUTLASS_DEVICE void prefetch_tma_descriptors() {
    cute::prefetch_tma_descriptor(tma_a_->get_tma_descriptor());
    cute::prefetch_tma_descriptor(tma_b_->get_tma_descriptor());
  }

  template <class EpilogueTile, bool Overlap>
  CUTLASS_DEVICE static auto init_tmem_tensors(EpilogueTile tile) {
    return Base::template init_tmem_tensors<EpilogueTile, Overlap>(tile);
  }

  template <class TmemStorage>
  CUTLASS_DEVICE static void set_tmem_offsets(TmemStorage& storage, uint32_t addr) {
    Base::set_tmem_offsets(storage, addr);
  }

  template <class TmemStorage>
  CUTLASS_DEVICE static auto slice_accumulator(TmemStorage storage, int stage) {
    return Base::slice_accumulator(storage, stage);
  }

  template <class Problem>
  CUTLASS_DEVICE auto load_init(Problem const& problem, TensorStorage& storage) const {
    auto [m, n, k, l] = problem;
    auto g_a = local_tile(tma_a_->get_tma_tensor(a_shape(m, k, l)), TileShape{},
                          make_coord(_, _, _), Step<_1, Underscore, _1>{});
    auto g_b = local_tile(tma_b_->get_tma_tensor(b_shape(n, k, l)), TileShape{},
                          make_coord(_, _, _), Step<Underscore, _1, _1>{});
    auto cta_mma = TiledMma{}.get_slice(blockIdx.x % size(typename TiledMma::AtomThrID{}));
    auto s_a = make_tensor(make_smem_ptr(storage.smem_A.begin()), SmemLayoutA{});
    auto s_b = make_tensor(make_smem_ptr(storage.smem_B.begin()), SmemLayoutB{});

    auto coord = ClusterLayout{}.get_flat_coord(rank_);
    auto [part_a, dst_a] = tma_partition(*tma_a_, get<2>(coord), make_layout(size<2>(ClusterLayout{})),
        group_modes<0,3>(s_a), group_modes<0,3>(cta_mma.partition_A(g_a)));
    auto [part_b, dst_b] = tma_partition(*tma_b_, get<1>(coord), make_layout(size<1>(ClusterLayout{})),
        group_modes<0,3>(s_b), group_modes<0,3>(cta_mma.partition_B(g_b)));
    return typename Base::template LoadParams<std::decay_t<decltype(shape<3>(g_a))>,
        std::decay_t<decltype(part_a)>, std::decay_t<decltype(part_b)>,
        std::decay_t<decltype(dst_a)>, std::decay_t<decltype(dst_b)>>{
        shape<3>(g_a), part_a, part_b, dst_a, dst_b,
        create_tma_multicast_mask<2>(ClusterLayout{}, coord),
        create_tma_multicast_mask<1>(ClusterLayout{}, coord)};
  }

  template <class LoadParams, class TileCoord, class KTileIterator>
  CUTLASS_DEVICE auto load(MainloopPipeline pipeline, MainloopPipelineState state,
                           LoadParams const& inputs, TileCoord const& cta,
                           KTileIterator kt, int k_tiles) {
    auto [unused_k_tiles, part_a, unused_part_b, dst_a, dst_b, mask_a, mask_b] = inputs;
    auto src_a = part_a(_, get<0>(cta) / size(typename TiledMma::AtomThrID{}), _, get<3>(cta));
    {
      // The kernel calls load with at most Stages tiles on its first prologue.
      // Each barrier still expects both transfers: B alone cannot release MMA.
      if (state.count() == 0 && k_tiles > 0 && k_tiles <= MainloopPipeline::Stages) {
        auto a_state = state;
        auto a_kt = kt;
        CUTLASS_PRAGMA_NO_UNROLL
        for (int i = 0; i < k_tiles; ++i) {
          pipeline.producer_acquire(state, pipeline.producer_try_acquire(state));
          if (cute::elect_one_sync()) {
            issue_packed_b(dst_b(_, state.index()), pipeline.producer_get_barrier(state),
                           mask_b, int(get<1>(cta)), int(*kt));
          }
          ++state;
          ++kt;
        }
        cudaGridDependencySynchronize();
        CUTLASS_PRAGMA_NO_UNROLL
        for (int i = 0; i < k_tiles; ++i) {
          if (cute::elect_one_sync()) {
            copy(tma_a_->with(*pipeline.producer_get_barrier(a_state), mask_a),
                 src_a(_, *a_kt), dst_a(_, a_state.index()));
          }
          ++a_state;
          ++a_kt;
        }
        return cute::make_tuple(state, kt);
      }
      if (state.count() == 0) cudaGridDependencySynchronize();
    }
    auto token = pipeline.producer_try_acquire(state);
    CUTLASS_PRAGMA_NO_UNROLL
    while (k_tiles > 0) {
      pipeline.producer_acquire(state, token);
      auto* barrier = pipeline.producer_get_barrier(state);
      const int stage = state.index();
      ++state;
      token = pipeline.producer_try_acquire(state);
      if (cute::elect_one_sync()) {
        copy(tma_a_->with(*barrier, mask_a), src_a(_, *kt), dst_a(_, stage));
        issue_packed_b(dst_b(_, stage), barrier, mask_b,
                       int(get<1>(cta)), int(*kt));
      }
      --k_tiles;
      ++kt;
    }
    return cute::make_tuple(state, kt);
  }

  CUTLASS_DEVICE void load_tail(MainloopPipeline pipeline, MainloopPipelineState state) {
    pipeline.producer_tail(state);
  }

  template <class TmemStorage>
  CUTLASS_DEVICE auto mma_init(TmemStorage, TensorStorage& storage) const {
    auto s_a = make_tensor(make_smem_ptr(storage.smem_A.begin()), SmemLayoutA{});
    auto s_b = make_tensor(make_smem_ptr(storage.smem_B.begin()), SmemLayoutB{});
    auto frag_a = TiledMma::make_fragment_A(s_a);
    auto frag_b = TiledMma::make_fragment_B(s_b);
    return typename Base::template MmaParams<TiledMma, decltype(frag_a), decltype(frag_b)>{
        TiledMma{}, frag_a, frag_b};
  }

  template <class AccPipeline, class FrgEngine, class FrgLayout, class MmaParams, class CtaCoord>
  CUTLASS_DEVICE auto mma(cute::tuple<MainloopPipeline, AccPipeline> pipelines,
                           cute::tuple<MainloopPipelineState, typename AccPipeline::PipelineState> states,
                           cute::tuple<cute::Tensor<FrgEngine, FrgLayout>> const& acc_pair,
                           MmaParams const& inputs, CtaCoord, int k_tiles) {
    static_assert(is_tmem<FrgEngine>::value && rank(FrgLayout{}) == 3);
    auto acc = get<0>(acc_pair);
    auto [tiled_mma, frag_a, frag_b] = inputs;
    auto [pipeline, acc_pipeline] = pipelines;
    auto [state, acc_state] = states;
    auto token = pipeline.consumer_try_wait(state, k_tiles <= 0);
    tiled_mma.accumulate_ = UMMA::ScaleOut::Zero;
    acc_pipeline.producer_acquire(acc_state);
    CUTLASS_PRAGMA_NO_UNROLL
    while (k_tiles > 0) {
      pipeline.consumer_wait(state, token);
      const int stage = state.index();
      auto old_state = state;
      ++state;
      --k_tiles;
      token = pipeline.consumer_try_wait(state, k_tiles <= 0);
      CUTLASS_PRAGMA_UNROLL
      for (int block = 0; block < size<2>(frag_a); ++block) {
        cute::gemm(tiled_mma, frag_a(_, _, block, stage), frag_b(_, _, block, stage), acc);
        tiled_mma.accumulate_ = UMMA::ScaleOut::One;
      }
      pipeline.consumer_release(old_state);
    }
    return state;
  }

 private:
  template <class Tensor, class Barrier>
  CUTLASS_DEVICE void issue_packed_b(Tensor dst, Barrier* barrier, uint16_t multicast,
                                    int n_tile, int k_tile) const {
    const int slab_pair = (n_tile * (kDepth / kTileK) + k_tile) * 2;
    const int rank = int(rank_);
    auto* smem = cute::raw_pointer_cast(dst.data());
    auto* desc = tma_b_->get_tma_descriptor();
    auto* barrier_ptr = reinterpret_cast<uint64_t*>(barrier);
    constexpr auto hint = static_cast<uint64_t>(cute::TMA::CacheHintSm100::EVICT_NORMAL);
    if constexpr (kDown) {
      const int box = rank >> 1;
      const int slab = (slab_pair + (rank & 1)) * 2 + box;
      // The CuTe partition advances half a box for the second M group.
      // Advance the other half to reach the complete peer-owned box.
      auto* box_dst = reinterpret_cast<char*>(smem) + box * (kBoxRows * 64);
      SM100_TMA_2SM_LOAD_MULTICAST_2D::copy(desc, barrier_ptr, multicast, hint, box_dst,
                                            0, slab * kBoxRows);
    } else {
      SM100_TMA_2SM_LOAD_2D::copy(desc, barrier_ptr, hint, smem,
                                  0, (slab_pair + rank) * kBoxRows);
    }
  }

  TmaA const* tma_a_;
  TmaB const* tma_b_;
  uint32_t rank_;
};

}  // namespace apxinf::cuda_new::planar_swiglu
