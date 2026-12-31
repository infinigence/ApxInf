/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef APXINF_GEMM_KERNEL_VISION_QKV_SPLIT_MATMUL_TLA_HPP
#define APXINF_GEMM_KERNEL_VISION_QKV_SPLIT_MATMUL_TLA_HPP

#include <type_traits>

#include "catlass/catlass.hpp"
#include "catlass/arch/resource.hpp"
#include "catlass/coord.hpp"
#include "catlass/gemm_coord.hpp"
#include "catlass/matrix_coord.hpp"
#include "tla/layout.hpp"
#include "tla/tensor.hpp"

namespace ApxInf::Gemm::Kernel {

// Basic BF16 GEMM C = A * B + bias whose destination is three separate tensors:
// the N axis of B is laid out as [Q | K | V] and each whole L1 N tile is written
// to the matching Q/K/V buffer.  The split width must be a multiple of the L1
// N tile so no tile straddles a destination boundary.  This removes the
// standalone vendor SplitV launch (and its [M, 3N] intermediate traffic) for
// the vision encoder QKV projection.
template <class BlockMmad_, class BlockScheduler_>
class VisionQkvSplitMatmulTla {
public:
    using BlockMmad = BlockMmad_;
    using ArchTag = typename BlockMmad::ArchTag;
    using L1TileShape = typename BlockMmad::L1TileShape;
    using ElementA = typename BlockMmad::ElementA;
    using LayoutA = typename BlockMmad::LayoutA;
    using ElementB = typename BlockMmad::ElementB;
    using LayoutB = typename BlockMmad::LayoutB;
    using ElementC = typename BlockMmad::ElementC;
    using LayoutC = typename BlockMmad::LayoutC;
    using ElementBias = typename BlockMmad::ElementBias;
    using ElementAccumulator = typename BlockMmad::ElementAccumulator;
    using BlockScheduler = BlockScheduler_;

    static constexpr uint32_t L1_TILE_M = tla::get<0>(L1TileShape{});
    static constexpr uint32_t L1_TILE_N = tla::get<1>(L1TileShape{});
    static constexpr uint32_t L1_TILE_K = tla::get<2>(L1TileShape{});

    struct Params {
        GemmCoord problemShape;
        GM_ADDR ptrA;
        LayoutA layoutA;
        GM_ADDR ptrB;
        LayoutB layoutB;
        GM_ADDR ptrQ;
        GM_ADDR ptrK;
        GM_ADDR ptrV;
        LayoutC layoutQ;
        LayoutC layoutK;
        LayoutC layoutV;
        GM_ADDR ptrBias;
        uint32_t splitQ;
        uint32_t splitKV;

        CATLASS_HOST_DEVICE
        Params()
        {}

        CATLASS_HOST_DEVICE
        Params(
            GemmCoord const& problemShape_, GM_ADDR ptrA_, LayoutA layoutA_, GM_ADDR ptrB_,
            LayoutB layoutB_, GM_ADDR ptrQ_, GM_ADDR ptrK_, GM_ADDR ptrV_,
            LayoutC layoutQ_, LayoutC layoutK_, LayoutC layoutV_,
            GM_ADDR ptrBias_, uint32_t splitQ_, uint32_t splitKV_)
            : problemShape(problemShape_),
              ptrA(ptrA_),
              layoutA(layoutA_),
              ptrB(ptrB_),
              layoutB(layoutB_),
              ptrQ(ptrQ_),
              ptrK(ptrK_),
              ptrV(ptrV_),
              layoutQ(layoutQ_),
              layoutK(layoutK_),
              layoutV(layoutV_),
              ptrBias(ptrBias_),
              splitQ(splitQ_),
              splitKV(splitKV_)
        {}
    };

    struct Arguments {
        GemmCoord problemShape;
        uint8_t* ptrA;
        LayoutA layoutA;
        uint8_t* ptrB;
        LayoutB layoutB;
        uint8_t* ptrQ;
        uint8_t* ptrK;
        uint8_t* ptrV;
        LayoutC layoutQ;
        LayoutC layoutK;
        LayoutC layoutV;
        uint8_t* ptrBias{nullptr};
        uint32_t splitQ{0};
        uint32_t splitKV{0};
    };

    static bool CanImplement(const Arguments& args)
    {
        return args.splitQ != 0 && args.splitKV != 0 &&
               args.splitQ % L1_TILE_N == 0 && args.splitKV % L1_TILE_N == 0 &&
               args.problemShape.n() == args.splitQ + 2u * args.splitKV;
    }

    static size_t GetWorkspaceSize(const Arguments& args)
    {
        (void)args;
        return 0;
    }

    static Params ToUnderlyingArguments(const Arguments& args, uint8_t* workspace)
    {
        (void)workspace;
        return Params{args.problemShape, args.ptrA, args.layoutA, args.ptrB, args.layoutB,
                      args.ptrQ,         args.ptrK, args.ptrV,
                      args.layoutQ,      args.layoutK, args.layoutV, args.ptrBias,
                      args.splitQ,       args.splitKV};
    }

    CATLASS_DEVICE
    VisionQkvSplitMatmulTla()
    {}

    template <int32_t CORE_TYPE = g_coreType>
    CATLASS_DEVICE void operator()(Params const& params);

    /// Executes one Matmul
    template <>
    CATLASS_DEVICE void operator()<AscendC::AIC>(Params const& params)
    {
        BlockScheduler matmulBlockScheduler(params.problemShape, MakeCoord(L1_TILE_M, L1_TILE_N));
        uint32_t coreLoops = matmulBlockScheduler.GetCoreLoops();

        Arch::Resource<ArchTag> resource;
        BlockMmad blockMmad(resource);

        AscendC::GlobalTensor<ElementA> gmA;
        gmA.SetGlobalBuffer((__gm__ ElementA*)params.ptrA);
        AscendC::GlobalTensor<ElementB> gmB;
        gmB.SetGlobalBuffer((__gm__ ElementB*)params.ptrB);
        AscendC::GlobalTensor<ElementC> gmQ;
        gmQ.SetGlobalBuffer((__gm__ ElementC*)params.ptrQ);
        AscendC::GlobalTensor<ElementC> gmK;
        gmK.SetGlobalBuffer((__gm__ ElementC*)params.ptrK);
        AscendC::GlobalTensor<ElementC> gmV;
        gmV.SetGlobalBuffer((__gm__ ElementC*)params.ptrV);

        if (CeilDiv(params.problemShape.m(), L1_TILE_M) == 1) {
            gmB.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        }
        if (CeilDiv(params.problemShape.n(), L1_TILE_N) == 3) {
            gmA.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        }

        using GlobalTensorBiasType = std::conditional_t<std::is_void_v<ElementBias>, uint8_t, ElementBias>;
        AscendC::GlobalTensor<GlobalTensorBiasType> gmBias;
        if constexpr (!std::is_void_v<ElementBias>) {
            gmBias.SetGlobalBuffer((__gm__ ElementBias*)params.ptrBias);
        }

        auto layoutBias = tla::MakeLayout(params.problemShape.n());

        auto tensorA = tla::MakeTensor(gmA, params.layoutA, Arch::PositionGM{});
        auto tensorB = tla::MakeTensor(gmB, params.layoutB, Arch::PositionGM{});
        auto tensorQ = tla::MakeTensor(gmQ, params.layoutQ, Arch::PositionGM{});
        auto tensorK = tla::MakeTensor(gmK, params.layoutK, Arch::PositionGM{});
        auto tensorV = tla::MakeTensor(gmV, params.layoutV, Arch::PositionGM{});
        auto tensorBias = tla::MakeTensor(gmBias, layoutBias, Arch::PositionGM{});

        for (uint32_t loopIdx = AscendC::GetBlockIdx(); loopIdx < coreLoops;
             loopIdx += AscendC::GetBlockNum()) {
            GemmCoord blockCoord = matmulBlockScheduler.GetBlockCoord(loopIdx);
            GemmCoord actualBlockShape = matmulBlockScheduler.GetActualBlockShape(blockCoord);

            uint32_t nGlobal = blockCoord.n() * L1_TILE_N;
            uint32_t which = nGlobal < params.splitQ
                                 ? 0u
                                 : (nGlobal < params.splitQ + params.splitKV ? 1u : 2u);
            uint32_t nLocal = which == 0 ? nGlobal
                                         : (which == 1 ? nGlobal - params.splitQ
                                                       : nGlobal - params.splitQ - params.splitKV);

            auto tensorBlockA = GetTileA(
                tensorA, blockCoord.m() * L1_TILE_M, blockCoord.k() * L1_TILE_K,
                actualBlockShape.m(), actualBlockShape.k());
            auto tensorBlockB = GetTile(
                tensorB, tla::MakeCoord(blockCoord.k() * L1_TILE_K, nGlobal),
                tla::MakeShape(actualBlockShape.k(), actualBlockShape.n()));
            auto tensorBlockC = GetTile(
                which == 0 ? tensorQ : (which == 1 ? tensorK : tensorV),
                tla::MakeCoord(blockCoord.m() * L1_TILE_M, nLocal),
                tla::MakeShape(actualBlockShape.m(), actualBlockShape.n()));

            if constexpr (std::is_void_v<ElementBias>) {
                blockMmad(tensorBlockA, tensorBlockB, tensorBlockC, actualBlockShape);
            } else {
                auto tensorBlockBias = GetTile(
                    tensorBias, tla::MakeCoord(nGlobal), tla::MakeShape(actualBlockShape.n()));
                blockMmad(tensorBlockA, tensorBlockB, tensorBlockC, actualBlockShape, tensorBlockBias);
            }
        }

        if constexpr (BlockMmad::DispatchPolicy::ASYNC) {
            blockMmad.template SynchronizeBlock<decltype(tensorQ)>();
        }

        AscendC::PipeBarrier<PIPE_ALL>();
    }

    template <>
    CATLASS_DEVICE void operator()<AscendC::AIV>(Params const& params)
    {}

private:
    template <class TensorA>
    CATLASS_DEVICE auto GetTileA(
        TensorA& tensorA, uint32_t mIndex, uint32_t kIndex, uint32_t mSize, uint32_t kSize)
    {
        if constexpr (tla::detail::isVector<LayoutA>::value) {
            return GetTile(tensorA, tla::MakeCoord(kIndex), tla::MakeShape(kSize));
        } else {
            return GetTile(tensorA, tla::MakeCoord(mIndex, kIndex), tla::MakeShape(mSize, kSize));
        }
    }
};

} // namespace ApxInf::Gemm::Kernel

#endif // APXINF_GEMM_KERNEL_VISION_QKV_SPLIT_MATMUL_TLA_HPP
