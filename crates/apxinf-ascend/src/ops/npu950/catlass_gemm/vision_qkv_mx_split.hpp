// Fused MXFP4 W4A4 QKV projection + BF16 bias + SplitV for the SigLIP
// vision encoder ([768, 1152] @ [1152, 3456] -> q/k/v [768, 1152]).
//
// The plain MX GEMM output is rounded to BF16, bias is added in float and the
// result rounded to BF16 again (matching the previous plain-GEMM ->
// qkv_split_bias_v2 BF16 rounding points), then each N tile (128 wide, an
// exact divisor of the 1152-wide Q/K/V segments) is scattered to its segment.
#ifndef APXINF_VISION_QKV_MX_SPLIT_HPP
#define APXINF_VISION_QKV_MX_SPLIT_HPP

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
class MxGemmQkvSplitTla {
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
        GM_ADDR ptrQ;
        GM_ADDR ptrK;
        GM_ADDR ptrV;
        GM_ADDR ptrBias;
        uint32_t qCols;
        uint32_t kvCols;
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
        uint8_t* ptrQ;
        uint8_t* ptrK;
        uint8_t* ptrV;
        uint8_t* ptrBias;
        uint32_t qCols;
        uint32_t kvCols;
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
        p.ptrQ = a.ptrQ; p.ptrK = a.ptrK; p.ptrV = a.ptrV;
        p.ptrBias = a.ptrBias; p.qCols = a.qCols; p.kvCols = a.kvCols;
        return p;
    }

    CATLASS_DEVICE MxGemmQkvSplitTla() {}
    CATLASS_DEVICE ~MxGemmQkvSplitTla() {}

    template <int32_t CORE_TYPE = g_coreType>
    CATLASS_DEVICE void operator()(Params const& params);

    template <>
    CATLASS_DEVICE void operator()<AscendC::AIC>(Params const& params)
    {
        BlockScheduler sched(params.problemShape, MakeCoord(L1_TILE_M, L1_TILE_N));
        uint32_t coreLoops = sched.GetCoreLoops();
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
        uint32_t nCols = params.problemShape.n();
        uint32_t qCols = params.qCols;
        uint32_t kvCols = params.kvCols;

        AscendC::GlobalTensor<bfloat16_t> gmQ, gmK, gmV, gmBias;
        gmQ.SetGlobalBuffer((__gm__ bfloat16_t*)params.ptrQ);
        gmK.SetGlobalBuffer((__gm__ bfloat16_t*)params.ptrK);
        gmV.SetGlobalBuffer((__gm__ bfloat16_t*)params.ptrV);
        gmBias.SetGlobalBuffer((__gm__ bfloat16_t*)params.ptrBias);

        constexpr uint32_t TMP_BASE = 2 * SLOT_BYTES + 512;
        constexpr uint32_t BIAS_BF_BASE = TMP_BASE + 2 * ELEMS * sizeof(bfloat16_t);
        constexpr uint32_t BIAS_F_BASE = BIAS_BF_BASE + 2 * 128 * sizeof(bfloat16_t);
        AscendC::CrossCoreSetFlag<AIC_SYNC_AIV_MODE, PIPE_MTE3>(AIV_FINISH_FLAG + subOff);
        AscendC::CrossCoreSetFlag<AIC_SYNC_AIV_MODE, PIPE_MTE3>(AIV_FINISH_FLAG + subOff + 1);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(0);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(1);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(0);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(1);
        uint16_t stage = 0;
        for (uint32_t loopIdx = aicoreIndex; loopIdx < coreLoops; loopIdx += aicoreNum) {
            GemmCoord bc = sched.GetBlockCoord(loopIdx);
            GemmCoord actual = sched.GetActualBlockShape(bc);
            AscendC::CrossCoreWaitFlag<AIC_SYNC_AIV_MODE, PIPE_V>(AIC_FINISH_FLAG + subOff + stage);
            uint32_t halfM = ::CeilDiv(actual.m(), AscendC::GetTaskRation());
            uint32_t mOffset = subBlockIdx * halfM;
            uint32_t localM = subBlockIdx == 1 ? actual.m() - halfM : halfM;
            uint32_t singleN = actual.n();
            uint32_t elems = localM * singleN;
            uint32_t nOffset = bc.n() * L1_TILE_N;
            uint32_t globalRow = bc.m() * L1_TILE_M + mOffset;
            if (localM == 0 || elems == 0) {
                AscendC::CrossCoreSetFlag<AIC_SYNC_AIV_MODE, PIPE_MTE3>(
                    AIV_FINISH_FLAG + subOff + stage);
                stage ^= 1u;
                continue;
            }
            AscendC::LocalTensor<float> mmRes(
                AscendC::TPosition::VECCALC, stage * SLOT_BYTES, ELEMS);
            AscendC::LocalTensor<bfloat16_t> tmpStage(
                AscendC::TPosition::VECCALC,
                TMP_BASE + stage * ELEMS * sizeof(bfloat16_t), ELEMS);
            AscendC::LocalTensor<bfloat16_t> biasBf(
                AscendC::TPosition::VECCALC,
                BIAS_BF_BASE + stage * 128 * sizeof(bfloat16_t), 128);
            AscendC::LocalTensor<float> biasF(
                AscendC::TPosition::VECCALC,
                BIAS_F_BASE + stage * 128 * sizeof(float), 128);
            // Load the 128-wide bias slice and widen it once for this tile.
            {
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(stage);
                AscendC::DataCopy(biasBf, gmBias[nOffset], singleN);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(stage);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(stage);
                AscendC::Cast(biasF, biasBf, AscendC::RoundMode::CAST_NONE, singleN);
                AscendC::PipeBarrier<PIPE_V>();
            }
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(stage);
            CastRoundAddRound(
                reinterpret_cast<__ubuf__ bfloat16_t*>(tmpStage.GetPhyAddr()),
                reinterpret_cast<__ubuf__ float*>(mmRes.GetPhyAddr()),
                reinterpret_cast<__ubuf__ float*>(biasF.GetPhyAddr()),
                static_cast<uint16_t>(localM), singleN);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(stage);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(stage);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(stage);
            uint32_t seg = nOffset / qCols;
            uint32_t colIn = nOffset - seg * qCols;
            uint32_t dstStride = (qCols - singleN) * sizeof(bfloat16_t);
            AscendC::DataCopyExtParams dp{
                static_cast<uint16_t>(localM),
                static_cast<uint32_t>(singleN * sizeof(bfloat16_t)),
                0, static_cast<int64_t>(dstStride), 0};
            if (seg == 0) {
                AscendC::DataCopyPad(gmQ[globalRow * qCols + colIn], tmpStage, dp);
            } else if (seg == 1) {
                AscendC::DataCopyPad(gmK[globalRow * kvCols + colIn], tmpStage, dp);
            } else {
                AscendC::DataCopyPad(gmV[globalRow * kvCols + colIn], tmpStage, dp);
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(stage);
            AscendC::CrossCoreSetFlag<AIC_SYNC_AIV_MODE, PIPE_MTE3>(
                AIV_FINISH_FLAG + subOff + stage);
            stage ^= 1u;
        }
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(1);
        AscendC::PipeBarrier<PIPE_ALL>();
    }

private:
    CATLASS_DEVICE void CastRoundAddRound(
        __ubuf__ bfloat16_t* dst, __ubuf__ float* src, __ubuf__ float* bias,
        uint16_t rows, uint32_t cols)
    {
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
        __VEC_SCOPE__
        {
            using namespace AscendC::Reg;
            static constexpr CastTrait toBf = {
                RegLayout::ZERO, SatMode::NO_SAT, MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
            static constexpr CastTrait toF = {
                RegLayout::ZERO, SatMode::UNKNOWN, MaskMergeMode::ZEROING, RoundMode::CAST_NONE};
            MaskReg mask;
            RegTensor<float> fReg, biasReg;
            RegTensor<bfloat16_t> bfReg;
            uint16_t nBlocks = static_cast<uint16_t>((cols + 63u) / 64u);
            for (uint16_t c = 0; c < nBlocks; ++c) {
                uint32_t col = static_cast<uint32_t>(c) * 64u;
                uint32_t width = (cols - col > 64u) ? 64u : (cols - col);
                uint32_t tmp = width;
                mask = UpdateMask<float>(tmp);
                LoadAlign(biasReg, bias + col);
                for (uint16_t r = 0; r < rows; ++r) {
                    LoadAlign(fReg, src + r * cols + col);
                    Cast<bfloat16_t, float, toBf>(bfReg, fReg, mask);
                    Cast<float, bfloat16_t, toF>(fReg, bfReg, mask);
                    Add(fReg, fReg, biasReg, mask);
                    Cast<bfloat16_t, float, toBf>(bfReg, fReg, mask);
                    StoreAlign<bfloat16_t, StoreDist::DIST_PACK_B32>(
                        dst + r * cols + col, bfReg, mask);
                }
            }
        }
#else
        (void)dst; (void)src; (void)bias; (void)rows; (void)cols;
#endif
    }

    Arch::Resource<ArchTag> resource;
};

} // namespace ApxInf::Gemm::Kernel

#endif
