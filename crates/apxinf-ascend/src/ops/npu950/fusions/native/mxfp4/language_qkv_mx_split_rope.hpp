// Fused language-prefix MXFP4 W4A4 QKV GEMM + split + RoPE.
//
// Tile M128xN256 (one full head) x L1K1024, two-slot AIC->UB SPLIT_M
// pipeline.  Output is bit-identical to the plain V4 GEMM output
// (BF16 RINT) followed by the row-blocked language split+RoPE vector kernel.
#ifndef APXINF_LANGUAGE_QKV_MX_SPLIT_ROPE_HPP
#define APXINF_LANGUAGE_QKV_MX_SPLIT_ROPE_HPP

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
class LanguageQkvMxSplitRopeTla {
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
    using ElementC = float;
    using BlockScheduler = BlockScheduler_;

    static constexpr uint32_t L1_TILE_M = tla::get<0>(L1TileShape{});
    static constexpr uint32_t L1_TILE_N = tla::get<1>(L1TileShape{});
    static constexpr uint32_t L1_TILE_K = tla::get<2>(L1TileShape{});
    static constexpr uint32_t UB_HALF_M = L1_TILE_M / 2;
    static constexpr uint32_t ELEMS = UB_HALF_M * L1_TILE_N;
    static constexpr uint32_t SLOT_BYTES = ELEMS * sizeof(float);
    static constexpr uint8_t AIC_SYNC_AIV_MODE = 4;
    static constexpr uint16_t AIV_FINISH_FLAG = 6;
    static constexpr uint16_t AIC_FINISH_FLAG = 8;
    static constexpr uint16_t AIV1_OFFSET = 16;
    static constexpr uint32_t CHUNK_ROWS = 16u;
    static constexpr uint32_t CHUNK_ELEMS = CHUNK_ROWS * 256u;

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
        p.ptrCos = a.ptrCos; p.ptrSin = a.ptrSin;
        p.ptrQ = a.ptrQ; p.ptrK = a.ptrK; p.ptrV = a.ptrV;
        return p;
    }

    CATLASS_DEVICE LanguageQkvMxSplitRopeTla() {}
    CATLASS_DEVICE ~LanguageQkvMxSplitRopeTla() {}

    template <int32_t CORE_TYPE = g_coreType>
    CATLASS_DEVICE void operator()(Params const& params);

    template <>
    CATLASS_DEVICE void operator()<AscendC::AIC>(Params const& params)
    {
        BlockScheduler sched(params.problemShape, MakeCoord(L1_TILE_M, L1_TILE_N));
        uint32_t coreLoops = sched.GetCoreLoops();
        Arch::Resource<ArchTag> resource;
        BlockMmad blockMmad(resource);

        AscendC::GlobalTensor<ElementA> gmA;
        gmA.SetGlobalBuffer((__gm__ ElementA*)params.ptrA);
        AscendC::GlobalTensor<ElementB> gmB;
        gmB.SetGlobalBuffer((__gm__ ElementB*)params.ptrB);
        AscendC::GlobalTensor<ElementMxScaleA> gmSA;
        gmSA.SetGlobalBuffer((__gm__ ElementMxScaleA*)params.ptrMxScaleA);
        AscendC::GlobalTensor<ElementMxScaleB> gmSB;
        gmSB.SetGlobalBuffer((__gm__ ElementMxScaleB*)params.ptrMxScaleB);
        auto tensorA = tla::MakeTensor(gmA, params.layoutA, Arch::PositionGM{});
        auto tensorB = tla::MakeTensor(gmB, params.layoutB, Arch::PositionGM{});
        auto tensorSA = tla::MakeTensor(gmSA, params.layoutMxScaleA, Arch::PositionGM{});
        auto tensorSB = tla::MakeTensor(gmSB, params.layoutMxScaleB, Arch::PositionGM{});

        uint16_t stage = 0;
        for (uint32_t loopIdx = AscendC::GetBlockIdx(); loopIdx < coreLoops;
             loopIdx += AscendC::GetBlockNum()) {
            GemmCoord bc = sched.GetBlockCoord(loopIdx);
            GemmCoord actual = sched.GetActualBlockShape(bc);
            AscendC::CrossCoreWaitFlag<AIC_SYNC_AIV_MODE, PIPE_FIX>(AIV_FINISH_FLAG + stage);
            AscendC::CrossCoreWaitFlag<AIC_SYNC_AIV_MODE, PIPE_FIX>(
                AIV_FINISH_FLAG + AIV1_OFFSET + stage);
            auto tA = GetTile(tensorA, tla::MakeCoord(bc.m() * L1_TILE_M, bc.k() * L1_TILE_K),
                              tla::MakeShape(actual.m(), actual.k()));
            auto tB = GetTile(tensorB, tla::MakeCoord(bc.k() * L1_TILE_K, bc.n() * L1_TILE_N),
                              tla::MakeShape(actual.k(), actual.n()));
            auto tSA = GetTile(tensorSA,
                               tla::MakeCoord(bc.m() * L1_TILE_M,
                                              bc.k() * L1_TILE_K / MX_SCALE_GROUP_NUM),
                               tla::MakeShape(actual.m(),
                                              CeilDiv<MX_SCALE_GROUP_NUM>(actual.k())));
            auto tSB = GetTile(tensorSB,
                               tla::MakeCoord(bc.k() * L1_TILE_K / MX_SCALE_GROUP_NUM,
                                              bc.n() * L1_TILE_N),
                               tla::MakeShape(CeilDiv<MX_SCALE_GROUP_NUM>(actual.k()),
                                              actual.n()));
            AscendC::LocalTensor<ElementC> mmRes(
                AscendC::TPosition::VECCALC, stage * SLOT_BYTES, ELEMS);
            auto ubLayout = tla::MakeLayout(
                tla::MakeShape(actual.m(), actual.n()),
                tla::MakeStride(static_cast<int64_t>(actual.n()), tla::Int<1>{}));
            auto tC = tla::MakeTensor(mmRes, ubLayout, Arch::PositionUB{});
            blockMmad(tA, tB, tC, GemmCoord{actual.m(), actual.n(), actual.k()}, tSA, tSB);
            AscendC::CrossCoreSetFlag<AIC_SYNC_AIV_MODE, PIPE_FIX>(AIC_FINISH_FLAG + stage);
            AscendC::CrossCoreSetFlag<AIC_SYNC_AIV_MODE, PIPE_FIX>(
                AIC_FINISH_FLAG + AIV1_OFFSET + stage);
            stage ^= 1u;
        }
        AscendC::CrossCoreWaitFlag<AIC_SYNC_AIV_MODE, PIPE_FIX>(AIV_FINISH_FLAG);
        AscendC::CrossCoreWaitFlag<AIC_SYNC_AIV_MODE, PIPE_FIX>(
            AIV_FINISH_FLAG + AIV1_OFFSET);
        AscendC::CrossCoreWaitFlag<AIC_SYNC_AIV_MODE, PIPE_FIX>(AIV_FINISH_FLAG + 1);
        AscendC::CrossCoreWaitFlag<AIC_SYNC_AIV_MODE, PIPE_FIX>(
            AIV_FINISH_FLAG + AIV1_OFFSET + 1);
        AscendC::PipeBarrier<PIPE_ALL>();
    }

    template <>
    CATLASS_DEVICE void operator()<AscendC::AIV>(Params const& params)
    {
        BlockScheduler sched(params.problemShape, MakeCoord(L1_TILE_M, L1_TILE_N));
        uint32_t coreLoops = sched.GetCoreLoops();
        uint32_t aicoreIndex = AscendC::GetBlockIdx() / AscendC::GetTaskRation();
        uint32_t aicoreNum = AscendC::GetBlockNum();
        uint32_t subBlockIdx = AscendC::GetSubBlockIdx();
        uint16_t subOff = subBlockIdx == 1 ? AIV1_OFFSET : 0;

        constexpr uint32_t OFF_QKVBF = 2u * SLOT_BYTES;
        constexpr uint32_t OFF_F = OFF_QKVBF + CHUNK_ELEMS * sizeof(bfloat16_t);
        constexpr uint32_t OFF_G = OFF_F + CHUNK_ELEMS * sizeof(float);
        constexpr uint32_t OFF_COSF = OFF_G + CHUNK_ELEMS * sizeof(float);
        constexpr uint32_t OFF_SINF = OFF_COSF + CHUNK_ELEMS * sizeof(float);
        constexpr uint32_t OFF_OUTF = OFF_SINF + CHUNK_ELEMS * sizeof(float);
        constexpr uint32_t OFF_COSBF = OFF_OUTF + CHUNK_ELEMS * sizeof(float);
        constexpr uint32_t OFF_SINBF = OFF_COSBF + CHUNK_ELEMS * sizeof(bfloat16_t);
        constexpr uint32_t OFF_OUTBF = OFF_SINBF + CHUNK_ELEMS * sizeof(bfloat16_t);

        auto qkvBf = AscendC::LocalTensor<bfloat16_t>(
            AscendC::TPosition::VECCALC, OFF_QKVBF, CHUNK_ELEMS);
        auto f = AscendC::LocalTensor<float>(AscendC::TPosition::VECCALC, OFF_F, CHUNK_ELEMS);
        auto g = AscendC::LocalTensor<float>(AscendC::TPosition::VECCALC, OFF_G, CHUNK_ELEMS);
        auto cosF = AscendC::LocalTensor<float>(AscendC::TPosition::VECCALC, OFF_COSF, CHUNK_ELEMS);
        auto sinF = AscendC::LocalTensor<float>(AscendC::TPosition::VECCALC, OFF_SINF, CHUNK_ELEMS);
        auto outF = AscendC::LocalTensor<float>(AscendC::TPosition::VECCALC, OFF_OUTF, CHUNK_ELEMS);
        auto cosBf = AscendC::LocalTensor<bfloat16_t>(AscendC::TPosition::VECCALC, OFF_COSBF, CHUNK_ELEMS);
        auto sinBf = AscendC::LocalTensor<bfloat16_t>(AscendC::TPosition::VECCALC, OFF_SINBF, CHUNK_ELEMS);
        auto outBf = AscendC::LocalTensor<bfloat16_t>(AscendC::TPosition::VECCALC, OFF_OUTBF, CHUNK_ELEMS);

        AscendC::GlobalTensor<bfloat16_t> gCos, gSin, gQ, gK, gV;
        gCos.SetGlobalBuffer((__gm__ bfloat16_t*)params.ptrCos);
        gSin.SetGlobalBuffer((__gm__ bfloat16_t*)params.ptrSin);
        gQ.SetGlobalBuffer((__gm__ bfloat16_t*)params.ptrQ);
        gK.SetGlobalBuffer((__gm__ bfloat16_t*)params.ptrK);
        gV.SetGlobalBuffer((__gm__ bfloat16_t*)params.ptrV);

        AscendC::CrossCoreSetFlag<AIC_SYNC_AIV_MODE, PIPE_MTE3>(AIV_FINISH_FLAG + subOff);
        AscendC::CrossCoreSetFlag<AIC_SYNC_AIV_MODE, PIPE_MTE3>(AIV_FINISH_FLAG + subOff + 1);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(0);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(0);
        uint16_t stage = 0;
        for (uint32_t loopIdx = aicoreIndex; loopIdx < coreLoops; loopIdx += aicoreNum) {
            GemmCoord bc = sched.GetBlockCoord(loopIdx);
            GemmCoord actual = sched.GetActualBlockShape(bc);
            AscendC::CrossCoreWaitFlag<AIC_SYNC_AIV_MODE, PIPE_V>(AIC_FINISH_FLAG + subOff + stage);
            uint32_t head = bc.n();
            uint32_t halfM = ::CeilDiv(actual.m(), AscendC::GetTaskRation());
            uint32_t mOffset = subBlockIdx * halfM;
            uint32_t localM = subBlockIdx == 1 ? actual.m() - halfM : halfM;
            if (localM == 0u) {
                AscendC::CrossCoreSetFlag<AIC_SYNC_AIV_MODE, PIPE_MTE3>(
                    AIV_FINISH_FLAG + subOff + stage);
                stage ^= 1u;
                continue;
            }
            uint32_t globalRow = bc.m() * L1_TILE_M + mOffset;
            uint32_t rows = localM;
            for (uint32_t r0 = 0; r0 < rows; r0 += CHUNK_ROWS) {
                uint32_t nr = rows - r0;
                if (nr > CHUNK_ROWS) nr = CHUNK_ROWS;
                uint32_t elems = nr * 256u;
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(0);
                AscendC::LocalTensor<float> srcF(
                    AscendC::TPosition::VECCALC,
                    stage * SLOT_BYTES + r0 * 256u * sizeof(float), elems);
                if (head < 9u) {
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(0);
                    AscendC::DataCopy(cosBf, gCos[(globalRow + r0) * 256u], elems);
                    AscendC::DataCopy(sinBf, gSin[(globalRow + r0) * 256u], elems);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
                    AscendC::Cast(cosF, cosBf, AscendC::RoundMode::CAST_NONE, elems);
                    AscendC::Cast(sinF, sinBf, AscendC::RoundMode::CAST_NONE, elems);
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(0);
                    AscendC::Cast(qkvBf, srcF, AscendC::RoundMode::CAST_RINT, elems);
                    AscendC::Cast(f, qkvBf, AscendC::RoundMode::CAST_NONE, elems);
                    AscendC::Mul(g, f, sinF, elems);
                    AscendC::Mul(outF, f, cosF, elems);
                    AscendC::BinaryRepeatParams rp;
                    rp.dstBlkStride = 1;
                    rp.src0BlkStride = 1;
                    rp.src1BlkStride = 1;
                    rp.dstRepStride = 32;
                    rp.src0RepStride = 32;
                    rp.src1RepStride = 32;
                    for (uint32_t chunk = 0; chunk < 2u; ++chunk) {
                        uint32_t off = chunk * 64u;
                        AscendC::Sub(outF[off], outF[off], g[off + 128u], 64u, nr, rp);
                        AscendC::Add(outF[off + 128u], outF[off + 128u], g[off], 64u, nr, rp);
                    }
                    AscendC::Cast(outBf, outF, AscendC::RoundMode::CAST_RINT, elems);
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
                    if (head < 8u) {
                        AscendC::DataCopyExtParams dp{
                            static_cast<uint16_t>(nr), 512u, 0,
                            static_cast<int64_t>((8u * 256u - 256u) * 2u), 0};
                        AscendC::DataCopyPad(
                            gQ[((globalRow + r0) * 8u + head) * 256u], outBf, dp);
                    } else {
                        AscendC::DataCopy(gK[(globalRow + r0) * 256u], outBf, elems);
                    }
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(0);
                } else {
                    AscendC::Cast(qkvBf, srcF, AscendC::RoundMode::CAST_RINT, elems);
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
                    AscendC::DataCopy(gV[(globalRow + r0) * 256u], qkvBf, elems);
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(0);
                }
            }
            AscendC::CrossCoreSetFlag<AIC_SYNC_AIV_MODE, PIPE_MTE3>(
                AIV_FINISH_FLAG + subOff + stage);
            stage ^= 1u;
        }
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(0);
        AscendC::PipeBarrier<PIPE_ALL>();
    }

private:
    Arch::Resource<ArchTag> resource;
};

} // namespace ApxInf::Gemm::Kernel

#endif
