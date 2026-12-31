// Fused MXFP4 W4A4 vision fc1 GEMM + bias + GELU + zero-pad + activation MX
// quant ([768,1152] @ [1152,4304] -> codes/scales for the padded 4352 width).
//
// AIC computes 256x160x512 MX GEMM tiles (bias folded into the accumulator in
// the same K-chunk order as the plain V2B GEMM) and streams each tile as BF16
// (fixpipe FP32->BF16 RINT, the retained GEMM output rounding point) to the
// paired AIVs' UB via L0C->UB SPLIT_M (two UB slots).  AIV widens to FP32,
// applies the exact tanh-GELU of vit_gelu_pad_mx_quant, rounds to BF16 and
// quantizes each 128x160 tile row-wise into MXFP4 blocks (tile width is a
// multiple of the 32-element MX block and tile starts are block aligned).
#ifndef APXINF_MX_GEMM_GELU_QUANT_HPP
#define APXINF_MX_GEMM_GELU_QUANT_HPP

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
#include "mx_quant_regbase.h"

using namespace Catlass;
using namespace tla;

namespace ApxInf::Gemm::Kernel {

__aicore__ inline void mxfq_trans_rows_fast(
    __ubuf__ uint8_t* src, __ubuf__ uint8_t* dst, uint16_t rows,
    uint32_t copyBytes, uint32_t srcStride, uint32_t dstStride)
{
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
    __VEC_SCOPE__
    {
        using namespace AscendC::Reg;
        MaskReg mask;
        for (uint16_t r = 0; r < rows; ++r) {
            uint32_t elemNum = copyBytes;
            mask = UpdateMask<uint8_t>(elemNum);
            RegTensor<uint8_t> vreg;
            UnalignReg u0;
            __ubuf__ uint8_t* rowSrc = src + r * srcStride;
            LoadUnAlignPre(u0, rowSrc);
            LoadUnAlign(vreg, u0, rowSrc);
            __ubuf__ uint8_t* rowDst = dst + r * dstStride;
            StoreAlign<uint8_t, StoreDist::DIST_NORM_B8>(rowDst, vreg, mask);
        }
    }
#endif
}

template <class BlockMmad_, class BlockScheduler_>
class MxGemmGeluQuantTla {
public:
    using BlockMmad = BlockMmad_;
    using ArchTag = typename BlockMmad::ArchTag;
    using L1TileShape = typename BlockMmad::L1TileShape;
    using ElementA = typename BlockMmad::ElementA;
    using LayoutA = typename BlockMmad::LayoutA;
    using ElementB = typename BlockMmad::ElementB;
    using LayoutB = typename BlockMmad::LayoutB;
    using ElementC = typename BlockMmad::ElementC;
    using ElementMxScaleA = typename BlockMmad::TileCopy::ElementMxScaleA;
    using LayoutMxScaleA = typename BlockMmad::TileCopy::LayoutMxScaleA;
    using ElementMxScaleB = typename BlockMmad::TileCopy::ElementMxScaleB;
    using LayoutMxScaleB = typename BlockMmad::TileCopy::LayoutMxScaleB;
    using BlockScheduler = BlockScheduler_;

    static constexpr uint32_t L1_TILE_M = tla::get<0>(L1TileShape{});
    static constexpr uint32_t L1_TILE_N = tla::get<1>(L1TileShape{});
    static constexpr uint32_t L1_TILE_K = tla::get<2>(L1TileShape{});
    static constexpr uint32_t HALF_M = L1_TILE_M / 2;
    static constexpr uint32_t SLOT_BYTES = HALF_M * L1_TILE_N * sizeof(float);
    static constexpr uint32_t SLOT_ELEMS = HALF_M * L1_TILE_N;
    static constexpr uint32_t OUT_N = 4352u;
    static constexpr uint32_t OUT_BLOCKS = OUT_N / 32u;
    static constexpr uint32_t PAD_N = L1_TILE_N;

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
        uint8_t* ptrCodes;
        uint8_t* ptrScales;
    };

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
        GM_ADDR ptrCodes;
        GM_ADDR ptrScales;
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
        p.ptrBias = a.ptrBias; p.ptrCodes = a.ptrCodes; p.ptrScales = a.ptrScales;
        return p;
    }

    CATLASS_DEVICE MxGemmGeluQuantTla() {}
    CATLASS_DEVICE ~MxGemmGeluQuantTla() {}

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
        AscendC::GlobalTensor<float> gmBias;
        gmBias.SetGlobalBuffer((__gm__ float*)params.ptrBias);
        auto tensorA = tla::MakeTensor(gmA, params.layoutA, Arch::PositionGM{});
        auto tensorB = tla::MakeTensor(gmB, params.layoutB, Arch::PositionGM{});
        auto tensorSA = tla::MakeTensor(gmSA, params.layoutMxScaleA, Arch::PositionGM{});
        auto tensorSB = tla::MakeTensor(gmSB, params.layoutMxScaleB, Arch::PositionGM{});
        auto layoutBias = tla::MakeLayout(params.problemShape.n());
        auto tensorBias = tla::MakeTensor(gmBias, layoutBias, Arch::PositionGM{});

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
            AscendC::LocalTensor<float> slot(
                AscendC::TPosition::VECCALC, stage * SLOT_BYTES, SLOT_ELEMS);
            auto ubLayout = tla::MakeLayout(
                tla::MakeShape(actual.m(), actual.n()),
                tla::MakeStride(static_cast<int64_t>(actual.n()), tla::Int<1>{}));
            auto tC = tla::MakeTensor(slot, ubLayout, Arch::PositionUB{});
            auto tBias = GetTile(tensorBias, tla::MakeCoord(bc.n() * L1_TILE_N),
                                 tla::MakeShape(actual.n()));
            blockMmad(tA, tB, tC, GemmCoord{actual.m(), actual.n(), actual.k()}, tSA, tSB, tBias);
            AscendC::CrossCoreSetFlag<AIC_SYNC_AIV_MODE, PIPE_FIX>(AIC_FINISH_FLAG + stage);
            AscendC::CrossCoreSetFlag<AIC_SYNC_AIV_MODE, PIPE_FIX>(
                AIC_FINISH_FLAG + AIV1_OFFSET + stage);
            stage ^= 1u;
        }
        AscendC::CrossCoreWaitFlag<AIC_SYNC_AIV_MODE, PIPE_FIX>(AIV_FINISH_FLAG);
        AscendC::CrossCoreWaitFlag<AIC_SYNC_AIV_MODE, PIPE_FIX>(AIV_FINISH_FLAG + AIV1_OFFSET);
        AscendC::CrossCoreWaitFlag<AIC_SYNC_AIV_MODE, PIPE_FIX>(AIV_FINISH_FLAG + 1);
        AscendC::CrossCoreWaitFlag<AIC_SYNC_AIV_MODE, PIPE_FIX>(AIV_FINISH_FLAG + AIV1_OFFSET + 1);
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

        constexpr uint32_t OFF_BF16 = 2u * SLOT_BYTES;
        constexpr uint32_t OFF_G = OFF_BF16 + HALF_M * PAD_N * sizeof(bfloat16_t);
        constexpr uint32_t OFF_H = OFF_G + 4096u * sizeof(float);
        auto gBuf = AscendC::LocalTensor<float>(AscendC::TPosition::VECCALC, OFF_G, 4096u);
        auto hBuf = AscendC::LocalTensor<float>(AscendC::TPosition::VECCALC, OFF_H, 4096u);
        auto bf16Out = AscendC::LocalTensor<bfloat16_t>(
            AscendC::TPosition::VECCALC, OFF_BF16, HALF_M * PAD_N);

        AscendC::GlobalTensor<uint8_t> gmCodes, gmScales;
        gmCodes.SetGlobalBuffer((__gm__ uint8_t*)params.ptrCodes);
        gmScales.SetGlobalBuffer((__gm__ uint8_t*)params.ptrScales);
        AscendC::CrossCoreSetFlag<AIC_SYNC_AIV_MODE, PIPE_MTE3>(AIV_FINISH_FLAG + subOff);
        AscendC::CrossCoreSetFlag<AIC_SYNC_AIV_MODE, PIPE_MTE3>(AIV_FINISH_FLAG + subOff + 1);
        uint16_t stage = 0;
        for (uint32_t loopIdx = aicoreIndex; loopIdx < coreLoops; loopIdx += aicoreNum) {
            GemmCoord bc = sched.GetBlockCoord(loopIdx);
            GemmCoord actual = sched.GetActualBlockShape(bc);
            uint32_t actualN = actual.n();
            uint32_t mStart = bc.m() * L1_TILE_M + subBlockIdx * HALF_M;
            uint32_t nStart = bc.n() * L1_TILE_N;

            AscendC::CrossCoreWaitFlag<AIC_SYNC_AIV_MODE, PIPE_V>(AIC_FINISH_FLAG + subOff + stage);
            uint32_t slotOff = stage * SLOT_BYTES;
            auto slotF = AscendC::LocalTensor<float>(
                AscendC::TPosition::VECCALC, slotOff, SLOT_ELEMS);
            uint32_t elems = HALF_M * actualN;
            // retained GEMM output BF16 rounding point (bias already folded
            // into the AIC accumulator with the same K-chunk order)
            AscendC::Cast(bf16Out, slotF, AscendC::RoundMode::CAST_RINT, elems);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(slotF, bf16Out, AscendC::RoundMode::CAST_NONE, elems);
            AscendC::PipeBarrier<PIPE_V>();
            if (actualN == PAD_N) {
                for (uint32_t off = 0; off < elems; off += 4096u) {
                    uint32_t n = elems - off;
                    if (n > 4096u) n = 4096u;
                    AscendC::Mul(gBuf, slotF[off], slotF[off], n);
                    AscendC::Muls(hBuf, gBuf, -0.071354814f, n);
                    AscendC::Adds(hBuf, hBuf, -1.5957691216057308f, n);
                    AscendC::Mul(hBuf, hBuf, slotF[off], n);
                    AscendC::Exp(hBuf, hBuf, n);
                    AscendC::Adds(hBuf, hBuf, 1.0f, n);
                    AscendC::Div(gBuf, slotF[off], hBuf, n);
                    AscendC::Cast(bf16Out[off], gBuf, AscendC::RoundMode::CAST_RINT, n);
                }
                AscendC::PipeBarrier<PIPE_V>();
            } else {
                for (uint32_t off = 0; off < elems; off += 4096u) {
                    uint32_t n = elems - off;
                    if (n > 4096u) n = 4096u;
                    AscendC::Mul(gBuf, slotF[off], slotF[off], n);
                    AscendC::Muls(hBuf, gBuf, -0.071354814f, n);
                    AscendC::Adds(hBuf, hBuf, -1.5957691216057308f, n);
                    AscendC::Mul(hBuf, hBuf, slotF[off], n);
                    AscendC::Exp(hBuf, hBuf, n);
                    AscendC::Adds(hBuf, hBuf, 1.0f, n);
                    AscendC::Div(slotF[off], slotF[off], hBuf, n);
                    AscendC::PipeBarrier<PIPE_V>();
                }
                AscendC::PipeBarrier<PIPE_V>();
                for (uint32_t rr = 0; rr < HALF_M; ++rr) {
                    AscendC::Cast(bf16Out[rr * PAD_N], slotF[rr * actualN],
                                  AscendC::RoundMode::CAST_RINT, actualN);
                    AscendC::Duplicate(
                        bf16Out[rr * PAD_N + actualN].template ReinterpretCast<uint16_t>(),
                        static_cast<uint16_t>(0), PAD_N - actualN);
                }
                AscendC::PipeBarrier<PIPE_V>();
            }

            constexpr uint32_t Q_CODES = 0u;
            constexpr uint32_t Q_SCALES = HALF_M * PAD_N / 2u;
            constexpr uint32_t Q_MAXEXP = Q_SCALES + HALF_M * (PAD_N / 32u);
            constexpr uint32_t Q_HALF = Q_MAXEXP + HALF_M * (PAD_N / 32u) * 2u;
            constexpr uint32_t Q_SCALES_A = Q_HALF + HALF_M * (PAD_N / 32u) * 2u;
            auto qCodes = AscendC::LocalTensor<uint8_t>(
                AscendC::TPosition::VECCALC, slotOff + Q_CODES, HALF_M * PAD_N / 2u);
            auto qScales = AscendC::LocalTensor<uint8_t>(
                AscendC::TPosition::VECCALC, slotOff + Q_SCALES, HALF_M * (PAD_N / 32u));
            auto qMaxExp = AscendC::LocalTensor<uint16_t>(
                AscendC::TPosition::VECCALC, slotOff + Q_MAXEXP, HALF_M * (PAD_N / 32u));
            auto qHalf = AscendC::LocalTensor<uint16_t>(
                AscendC::TPosition::VECCALC, slotOff + Q_HALF, HALF_M * (PAD_N / 32u));
            auto qScalesA = AscendC::LocalTensor<uint8_t>(
                AscendC::TPosition::VECCALC, slotOff + Q_SCALES_A, HALF_M * 32u);

            ApxMxQuant::MxQuantRowBF16(
                reinterpret_cast<__ubuf__ bfloat16_t*>(bf16Out.GetPhyAddr()),
                HALF_M * PAD_N,
                reinterpret_cast<__ubuf__ uint16_t*>(qMaxExp.GetPhyAddr()),
                reinterpret_cast<__ubuf__ uint16_t*>(qHalf.GetPhyAddr()),
                reinterpret_cast<__ubuf__ uint8_t*>(qScales.GetPhyAddr()),
                reinterpret_cast<__ubuf__ uint8_t*>(qCodes.GetPhyAddr()));
            AscendC::PipeBarrier<PIPE_V>();
            mxfq_trans_rows_fast(
                reinterpret_cast<__ubuf__ uint8_t*>(qScales.GetPhyAddr()),
                reinterpret_cast<__ubuf__ uint8_t*>(qScalesA.GetPhyAddr()),
                static_cast<uint16_t>(HALF_M), PAD_N / 32u, PAD_N / 32u, 32u);
            AscendC::PipeBarrier<PIPE_V>();

            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(1);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(1);
            uint64_t codeOff = static_cast<uint64_t>(mStart) * (OUT_N / 2u) + nStart / 2u;
            AscendC::DataCopyPad(gmCodes[codeOff], qCodes,
                AscendC::DataCopyExtParams{
                    static_cast<uint16_t>(HALF_M), PAD_N / 2u, 0,
                    static_cast<int64_t>((OUT_N / 2u) - (PAD_N / 2u)), 0});
            uint64_t scaleOff = static_cast<uint64_t>(mStart) * OUT_BLOCKS + nStart / 32u;
            AscendC::DataCopyPad(gmScales[scaleOff], qScalesA,
                AscendC::DataCopyExtParams{
                    static_cast<uint16_t>(HALF_M), PAD_N / 32u, 0,
                    static_cast<int64_t>(OUT_BLOCKS - (PAD_N / 32u)), 0});
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(2);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(2);
            AscendC::CrossCoreSetFlag<AIC_SYNC_AIV_MODE, PIPE_MTE3>(AIV_FINISH_FLAG + subOff + stage);
            stage ^= 1u;
        }
        AscendC::PipeBarrier<PIPE_ALL>();
    }

private:
    static constexpr uint8_t AIC_SYNC_AIV_MODE = 4;
    static constexpr uint16_t AIV_FINISH_FLAG = 6;
    static constexpr uint16_t AIC_FINISH_FLAG = 8;
    static constexpr uint16_t AIV1_OFFSET = 16;
    Arch::Resource<ArchTag> resource;
};

} // namespace ApxInf::Gemm::Kernel

#endif
