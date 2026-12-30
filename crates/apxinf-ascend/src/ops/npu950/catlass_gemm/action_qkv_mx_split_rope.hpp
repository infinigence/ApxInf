// Fused MXFP4 W4A4 action QKV projection + F32 bias + SplitQKV + RoPE +
// Q pre-scale, in a single mixed AIC/AIV kernel.
//
// The GEMM tile is 32 rows x 256 columns (one full head) x L1K512, matching
// the plain V4B MX GEMM's K accumulation order.  The AIC streams each tile's
// float accumulator (with bias already folded by the Mmad bias operand) to the
// paired AIVs' UB via L0C->UB SPLIT_M.  The AIVs round to BF16 (the existing
// plain GEMM output rounding point), split by head and apply the exact
// head-replicated RoPE butterfly plus the Q 1/sqrt(256) pre-scale.
#ifndef APXINF_ACTION_QKV_MX_SPLIT_ROPE_HPP
#define APXINF_ACTION_QKV_MX_SPLIT_ROPE_HPP

#include <cstdint>
#include "catlass/catlass.hpp"
#include "catlass/arch/resource.hpp"
#include "catlass/arch/cross_core_sync.hpp"
#include "catlass/coord.hpp"
#include "catlass/gemm_coord.hpp"
#include "catlass/matrix_coord.hpp"
#include "catlass/gemm/block/block_mmad.hpp"
#include "catlass/gemm/block/block_swizzle.hpp"
#include "catlass/gemm/dispatch_policy.hpp"
#include "catlass/gemm/gemm_type.hpp"
#include "catlass/layout/layout.hpp"
#include "tla/layout.hpp"
#include "tla/tensor.hpp"
#include "kernel_operator.h"

using namespace Catlass;
using namespace tla;

namespace ApxInf::Gemm::Kernel {

template <class BlockMmad_, class BlockScheduler_>
class ActionQkvMxSplitRopeTla {
public:
    using BlockMmad = BlockMmad_;
    using ArchTag = typename BlockMmad::ArchTag;
    using L1TileShape = typename BlockMmad::L1TileShape;
    using ElementA = typename BlockMmad::ElementA;
    using LayoutA = typename BlockMmad::LayoutA;
    using ElementB = typename BlockMmad::ElementB;
    using LayoutB = typename BlockMmad::LayoutB;
    using ElementMxScaleA = typename BlockMmad::TileCopy::ElementMxScaleA;
    using LayoutMxScaleA = typename BlockMmad::TileCopy::LayoutMxScaleA;
    using ElementMxScaleB = typename BlockMmad::TileCopy::ElementMxScaleB;
    using LayoutMxScaleB = typename BlockMmad::TileCopy::LayoutMxScaleB;
    using ElementBias = typename BlockMmad::ElementBias;
    using BlockScheduler = BlockScheduler_;

    static constexpr uint32_t L1_TILE_M = tla::get<0>(L1TileShape{});
    static constexpr uint32_t L1_TILE_N = tla::get<1>(L1TileShape{});
    static constexpr uint32_t L1_TILE_K = tla::get<2>(L1TileShape{});
    static constexpr uint32_t UB_HALF_M = L1_TILE_M / 2;
    static constexpr uint32_t ELEMS = UB_HALF_M * L1_TILE_N;
    static constexpr uint8_t AIC_SYNC_AIV_MODE = 4;
    static constexpr uint16_t AIV_DONE_FLAG = 6;
    static constexpr uint16_t AIC_READY_FLAG = 8;
    static constexpr uint16_t AIV1_OFFSET = 16;

    struct Params {
        GemmCoord problemShape;
        GM_ADDR ptrA;
        LayoutA layoutA;
        GM_ADDR ptrB;
        LayoutB layoutB;
        GM_ADDR ptrMxScaleA;
        LayoutMxScaleA layoutMxScaleA;
        GM_ADDR ptrMxScaleB;
        LayoutMxScaleB layoutMxScaleB;
        GM_ADDR ptrBias;
        GM_ADDR ptrCos;
        GM_ADDR ptrSin;
        GM_ADDR ptrQ;
        GM_ADDR ptrK;
        GM_ADDR ptrV;
    };

    struct Arguments {
        GemmCoord problemShape;
        uint8_t* ptrA;
        LayoutA layoutA;
        uint8_t* ptrB;
        LayoutB layoutB;
        uint8_t* ptrMxScaleA;
        LayoutMxScaleA layoutMxScaleA;
        uint8_t* ptrMxScaleB;
        LayoutMxScaleB layoutMxScaleB;
        uint8_t* ptrBias;
        uint8_t* ptrCos;
        uint8_t* ptrSin;
        uint8_t* ptrQ;
        uint8_t* ptrK;
        uint8_t* ptrV;
    };

    static bool CanImplement(const Arguments&) { return true; }
    static size_t GetWorkspaceSize(const Arguments&) { return 0; }
    static Params ToUnderlyingArguments(const Arguments& a, uint8_t*)
    {
        Params p{};
        p.problemShape = a.problemShape;
        p.ptrA = a.ptrA; p.layoutA = a.layoutA;
        p.ptrB = a.ptrB; p.layoutB = a.layoutB;
        p.ptrMxScaleA = a.ptrMxScaleA; p.layoutMxScaleA = a.layoutMxScaleA;
        p.ptrMxScaleB = a.ptrMxScaleB; p.layoutMxScaleB = a.layoutMxScaleB;
        p.ptrBias = a.ptrBias;
        p.ptrCos = a.ptrCos; p.ptrSin = a.ptrSin;
        p.ptrQ = a.ptrQ; p.ptrK = a.ptrK; p.ptrV = a.ptrV;
        return p;
    }

    CATLASS_DEVICE ActionQkvMxSplitRopeTla() {}
    CATLASS_DEVICE ~ActionQkvMxSplitRopeTla() {}

    template <int32_t CORE_TYPE = g_coreType>
    CATLASS_DEVICE void operator()(Params const& params);

    template <>
    CATLASS_DEVICE void operator()<AscendC::AIC>(Params const& params)
    {
        constexpr uint32_t N_TILES = 10u;
        uint32_t mTiles = ::CeilDiv(params.problemShape.m(), L1_TILE_M);
        uint32_t taskCount = mTiles * N_TILES;
        uint32_t taskIdx = AscendC::GetBlockIdx();
        if (taskIdx < taskCount) {
            uint32_t mTile = taskIdx / N_TILES;
            uint32_t nTile = taskIdx % N_TILES;
            uint32_t mOffset = mTile * L1_TILE_M;
            uint32_t nOffset = nTile * L1_TILE_N;
            uint32_t actualM = AscendC::Std::min(L1_TILE_M, params.problemShape.m() - mOffset);
            uint32_t actualN = AscendC::Std::min(L1_TILE_N, params.problemShape.n() - nOffset);
            uint32_t actualK = params.problemShape.k();

            BlockMmad blockMmad(resource);
            AscendC::GlobalTensor<ElementA> gmA;
            gmA.SetGlobalBuffer((__gm__ ElementA*)params.ptrA);
            AscendC::GlobalTensor<ElementB> gmB;
            gmB.SetGlobalBuffer((__gm__ ElementB*)params.ptrB);
            AscendC::GlobalTensor<ElementMxScaleA> gmSA;
            gmSA.SetGlobalBuffer((__gm__ ElementMxScaleA*)params.ptrMxScaleA);
            AscendC::GlobalTensor<ElementMxScaleB> gmSB;
            gmSB.SetGlobalBuffer((__gm__ ElementMxScaleB*)params.ptrMxScaleB);
            AscendC::GlobalTensor<ElementBias> gmBias;
            gmBias.SetGlobalBuffer((__gm__ ElementBias*)params.ptrBias);

            auto tensorA = tla::MakeTensor(gmA, params.layoutA, Arch::PositionGM{});
            auto tensorB = tla::MakeTensor(gmB, params.layoutB, Arch::PositionGM{});
            auto tensorSA = tla::MakeTensor(gmSA, params.layoutMxScaleA, Arch::PositionGM{});
            auto tensorSB = tla::MakeTensor(gmSB, params.layoutMxScaleB, Arch::PositionGM{});
            auto layoutBias = tla::MakeLayout(params.problemShape.n());
            auto tensorBias = tla::MakeTensor(gmBias, layoutBias, Arch::PositionGM{});

            auto tA = GetTile(tensorA, tla::MakeCoord(mOffset, 0),
                              tla::MakeShape(actualM, actualK));
            auto tB = GetTile(tensorB, tla::MakeCoord(0, nOffset),
                              tla::MakeShape(actualK, actualN));
            auto tSA = GetTile(
                tensorSA, tla::MakeCoord(mOffset, 0),
                tla::MakeShape(actualM, CeilDiv<MX_SCALE_GROUP_NUM>(actualK)));
            auto tSB = GetTile(
                tensorSB, tla::MakeCoord(0, nOffset),
                tla::MakeShape(CeilDiv<MX_SCALE_GROUP_NUM>(actualK), actualN));
            auto tBias = GetTile(tensorBias, tla::MakeCoord(nOffset),
                                 tla::MakeShape(actualN));

            AscendC::LocalTensor<float> ubRes(
                AscendC::TPosition::VECCALC, 0, ELEMS);
            auto ubLayout = tla::MakeLayout(
                tla::MakeShape(actualM, actualN),
                tla::MakeStride(static_cast<int64_t>(actualN), tla::Int<1>{}));
            auto tC = tla::MakeTensor(ubRes, ubLayout, Arch::PositionUB{});
            blockMmad(tA, tB, tC, GemmCoord{actualM, actualN, actualK}, tSA, tSB, tBias);
            AscendC::CrossCoreSetFlag<AIC_SYNC_AIV_MODE, PIPE_FIX>(AIC_READY_FLAG);
            AscendC::CrossCoreSetFlag<AIC_SYNC_AIV_MODE, PIPE_FIX>(
                AIC_READY_FLAG + AIV1_OFFSET);
            AscendC::CrossCoreWaitFlag<AIC_SYNC_AIV_MODE, PIPE_FIX>(AIV_DONE_FLAG);
            AscendC::CrossCoreWaitFlag<AIC_SYNC_AIV_MODE, PIPE_FIX>(
                AIV_DONE_FLAG + AIV1_OFFSET);
        }
        AscendC::PipeBarrier<PIPE_ALL>();
    }

    template <>
    CATLASS_DEVICE void operator()<AscendC::AIV>(Params const& params)
    {
        constexpr uint32_t N_TILES = 10u;
        uint32_t mTiles = ::CeilDiv(params.problemShape.m(), L1_TILE_M);
        uint32_t taskCount = mTiles * N_TILES;
        uint32_t aicIdx = AscendC::GetBlockIdx() / AscendC::GetTaskRation();
        if (aicIdx >= taskCount) {
            AscendC::PipeBarrier<PIPE_ALL>();
            return;
        }
        uint32_t subBlockIdx = AscendC::GetSubBlockIdx();
        uint16_t subOff = subBlockIdx == 1 ? AIV1_OFFSET : 0;

        uint32_t mTile = aicIdx / N_TILES;
        uint32_t head = aicIdx % N_TILES;
        uint32_t mOffset = mTile * L1_TILE_M;
        uint32_t actualM = AscendC::Std::min(L1_TILE_M, params.problemShape.m() - mOffset);
        uint32_t halfM = ::CeilDiv(actualM, 2u);
        uint32_t localM = subBlockIdx == 1 ? actualM - halfM : halfM;
        uint32_t localOffset = subBlockIdx * halfM;
        uint32_t globalRow = mOffset + localOffset;
        if (localM == 0) {
            AscendC::CrossCoreWaitFlag<AIC_SYNC_AIV_MODE, PIPE_V>(AIC_READY_FLAG + subOff);
            AscendC::CrossCoreSetFlag<AIC_SYNC_AIV_MODE, PIPE_MTE3>(AIV_DONE_FLAG + subOff);
            AscendC::PipeBarrier<PIPE_ALL>();
            return;
        }
        uint32_t elems = localM * 256u;
        // UB layout (128 KiB total, well inside 248 KiB):
        //   [0..16K)   float  srcF from L0C->UB
        //   [16K..24K) BF16   qkvBf (GEMM output rounding point)
        //   [24K..40K) float  f
        //   [40K..56K) float  outF
        //   [56K..72K) float  g
        //   [72K..80K) BF16   cosBf
        //   [80K..88K) BF16   sinBf
        //   [88K..104K) float cosF
        //   [104K..120K) float sinF
        //   [120K..128K) BF16 outBf
        auto srcF = AscendC::LocalTensor<float>(
            AscendC::TPosition::VECCALC, 0, ELEMS);
        auto qkvBf = AscendC::LocalTensor<bfloat16_t>(
            AscendC::TPosition::VECCALC, 16384, ELEMS);
        auto f = AscendC::LocalTensor<float>(
            AscendC::TPosition::VECCALC, 24576, ELEMS);
        auto outF = AscendC::LocalTensor<float>(
            AscendC::TPosition::VECCALC, 40960, ELEMS);
        auto g = AscendC::LocalTensor<float>(
            AscendC::TPosition::VECCALC, 57344, ELEMS);
        auto cosBf = AscendC::LocalTensor<bfloat16_t>(
            AscendC::TPosition::VECCALC, 73728, ELEMS);
        auto sinBf = AscendC::LocalTensor<bfloat16_t>(
            AscendC::TPosition::VECCALC, 81920, ELEMS);
        auto cosF = AscendC::LocalTensor<float>(
            AscendC::TPosition::VECCALC, 90112, ELEMS);
        auto sinF = AscendC::LocalTensor<float>(
            AscendC::TPosition::VECCALC, 106496, ELEMS);
        auto outBf = AscendC::LocalTensor<bfloat16_t>(
            AscendC::TPosition::VECCALC, 122880, ELEMS);

        if (head < 9u) {
            // cos/sin do not depend on the GEMM: prefetch and widen them while
            // the AIC is still computing this head's projection tile.
            // compact [rows, 256] table: every head shares the same slice
            AscendC::GlobalTensor<bfloat16_t> gmCos, gmSin;
            gmCos.SetGlobalBuffer((__gm__ bfloat16_t*)params.ptrCos);
            gmSin.SetGlobalBuffer((__gm__ bfloat16_t*)params.ptrSin);
            uint32_t srcOff = globalRow * 256u;
            AscendC::DataCopy(cosBf, gmCos[srcOff], elems);
            AscendC::DataCopy(sinBf, gmSin[srcOff], elems);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
            AscendC::Cast(cosF, cosBf, AscendC::RoundMode::CAST_NONE, elems);
            AscendC::Cast(sinF, sinBf, AscendC::RoundMode::CAST_NONE, elems);
        }
        AscendC::CrossCoreWaitFlag<AIC_SYNC_AIV_MODE, PIPE_V>(AIC_READY_FLAG + subOff);
        AscendC::Cast(qkvBf, srcF, AscendC::RoundMode::CAST_RINT, elems);
        if (head < 9u) {
            AscendC::Cast(f, qkvBf, AscendC::RoundMode::CAST_NONE, elems);
            AscendC::Mul(g, f, sinF, elems);
            // Per-row butterfly on the two 128-element halves.  sin already
            // carries the negated second half, matching dit_qkv_split_rope.
            AscendC::BinaryRepeatParams rp;
            rp.dstBlkStride = 1;
            rp.src0BlkStride = 1;
            rp.src1BlkStride = 1;
            rp.dstRepStride = 32;
            rp.src0RepStride = 32;
            rp.src1RepStride = 32;
            for (uint32_t chunk = 0; chunk < 4u; ++chunk) {
                uint32_t off = chunk * 64u;
                AscendC::Mul(outF[off], f[off], cosF[off], 64u, localM, rp);
            }
            // Partner g element is the other half of the same row.
            for (uint32_t chunk = 0; chunk < 2u; ++chunk) {
                uint32_t off = chunk * 64u;
                AscendC::Add(outF[off], outF[off], g[off + 128u], 64u, localM, rp);
                AscendC::Add(outF[off + 128u], outF[off + 128u], g[off], 64u, localM, rp);
            }
            AscendC::GlobalTensor<bfloat16_t> gmQ, gmK;
            gmQ.SetGlobalBuffer((__gm__ bfloat16_t*)params.ptrQ);
            gmK.SetGlobalBuffer((__gm__ bfloat16_t*)params.ptrK);
            if (head < 8u) {
                AscendC::Muls(outF, outF, 0.0625f, elems);
                AscendC::Cast(outBf, outF, AscendC::RoundMode::CAST_RINT, elems);
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(1);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(1);
                AscendC::DataCopyExtParams dp{
                    static_cast<uint16_t>(localM), 512u, 0,
                    static_cast<int64_t>((8u * 256u - 256u) * 2u), 0};
                AscendC::DataCopyPad(
                    gmQ[(globalRow * 8u + head) * 256u], outBf, dp);
            } else {
                AscendC::Cast(outBf, outF, AscendC::RoundMode::CAST_RINT, elems);
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(1);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(1);
                AscendC::DataCopy(gmK[globalRow * 256u], outBf, elems);
            }
        } else {
            AscendC::GlobalTensor<bfloat16_t> gmV;
            gmV.SetGlobalBuffer((__gm__ bfloat16_t*)params.ptrV);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(1);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(1);
            AscendC::DataCopy(gmV[globalRow * 256u], qkvBf, elems);
        }
        AscendC::CrossCoreSetFlag<AIC_SYNC_AIV_MODE, PIPE_MTE3>(AIV_DONE_FLAG + subOff);
        AscendC::PipeBarrier<PIPE_ALL>();
    }

private:
    Arch::Resource<ArchTag> resource;
};

} // namespace ApxInf::Gemm::Kernel

#endif
