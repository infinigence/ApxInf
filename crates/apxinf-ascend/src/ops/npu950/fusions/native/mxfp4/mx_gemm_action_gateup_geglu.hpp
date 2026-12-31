// Fused MXFP4 W4A4 action gate/up GEMM + GeGLU + activation MX quant.
//
// Phase 1 (AIC): the tuned 256x160x512 plain MX GEMM (same tile, bias and
// rounding path as mx_gemm_v16_b) writes the biased BF16 [M, 2N] gate/up
// projection into a scratch buffer.  Phase 2 (AIV): after the AIC->AIV
// barrier, each vector core runs one row of the exact pi05_geglu_mx_quant
// arithmetic (act * gelu(gate), BF16 round, MX quant) and writes packed
// E2M1 codes/E8M0 scales directly.
#ifndef APXINF_MX_GEMM_ACTION_GATEUP_GEGLU_HPP
#define APXINF_MX_GEMM_ACTION_GATEUP_GEGLU_HPP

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

template <class BlockMmad_, class BlockScheduler_>
class MxGateUpGeGluQuantTla {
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
    using ElementC = bfloat16_t;
    using ElementBias = typename BlockMmad::ElementBias;
    using BlockScheduler = BlockScheduler_;

    static constexpr uint32_t L1_TILE_M = tla::get<0>(L1TileShape{});
    static constexpr uint32_t L1_TILE_N = tla::get<1>(L1TileShape{});
    static constexpr uint32_t L1_TILE_K = tla::get<2>(L1TileShape{});
    static constexpr uint32_t COLS = 4096u;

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
        GM_ADDR ptrScratch;
        GM_ADDR ptrBias;
        GM_ADDR ptrCodes;
        GM_ADDR ptrScales;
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
        uint8_t* ptrScratch;
        uint8_t* ptrBias;
        uint8_t* ptrCodes;
        uint8_t* ptrScales;
    };

    static bool CanImplement(const Arguments&) { return true; }
    static size_t GetWorkspaceSize(const Arguments&) { return 0; }
    static Params ToUnderlyingArguments(const Arguments& args, uint8_t*)
    {
        return Params{args.problemShape, args.ptrA, args.layoutA, args.ptrB, args.layoutB,
                      args.ptrMxScaleA, args.layoutMxScaleA, args.ptrMxScaleB,
                      args.layoutMxScaleB, args.ptrScratch, args.ptrBias,
                      args.ptrCodes, args.ptrScales};
    }

    CATLASS_DEVICE MxGateUpGeGluQuantTla() {}
    CATLASS_DEVICE ~MxGateUpGeGluQuantTla() {}

    template <int32_t CORE_TYPE = g_coreType>
    CATLASS_DEVICE void operator()(Params const& params);

    template <>
    CATLASS_DEVICE void operator()<AscendC::AIC>(Params const& params)
    {
        BlockScheduler matmulBlockScheduler(params.problemShape, MakeCoord(L1_TILE_M, L1_TILE_N));
        uint32_t coreLoops = matmulBlockScheduler.GetCoreLoops();
        BlockMmad blockMmad(resource);

        AscendC::GlobalTensor<ElementA> gmA;
        gmA.SetGlobalBuffer((__gm__ ElementA*)params.ptrA);
        AscendC::GlobalTensor<ElementB> gmB;
        gmB.SetGlobalBuffer((__gm__ ElementB*)params.ptrB);
        AscendC::GlobalTensor<ElementMxScaleA> gmMxScaleA;
        gmMxScaleA.SetGlobalBuffer((__gm__ ElementMxScaleA*)params.ptrMxScaleA);
        AscendC::GlobalTensor<ElementMxScaleB> gmMxScaleB;
        gmMxScaleB.SetGlobalBuffer((__gm__ ElementMxScaleB*)params.ptrMxScaleB);
        AscendC::GlobalTensor<ElementC> gmC;
        gmC.SetGlobalBuffer((__gm__ ElementC*)params.ptrScratch);
        AscendC::GlobalTensor<ElementBias> gmBias;
        gmBias.SetGlobalBuffer((__gm__ ElementBias*)params.ptrBias);

        if (CeilDiv(params.problemShape.m(), L1_TILE_M) == 1) {
            gmB.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        }
        auto layoutC = tla::MakeLayout<ElementC, layout::RowMajor>(
            params.problemShape.m(), params.problemShape.n());
        auto layoutBias = tla::MakeLayout(params.problemShape.n());
        auto tensorA = tla::MakeTensor(gmA, params.layoutA, Arch::PositionGM{});
        auto tensorB = tla::MakeTensor(gmB, params.layoutB, Arch::PositionGM{});
        auto tensorMxScaleA = tla::MakeTensor(gmMxScaleA, params.layoutMxScaleA, Arch::PositionGM{});
        auto tensorMxScaleB = tla::MakeTensor(gmMxScaleB, params.layoutMxScaleB, Arch::PositionGM{});
        auto tensorC = tla::MakeTensor(gmC, layoutC, Arch::PositionGM{});
        auto tensorBias = tla::MakeTensor(gmBias, layoutBias, Arch::PositionGM{});

        for (uint32_t loopIdx = AscendC::GetBlockIdx(); loopIdx < coreLoops;
             loopIdx += AscendC::GetBlockNum()) {
            GemmCoord blockCoord = matmulBlockScheduler.GetBlockCoord(loopIdx);
            GemmCoord actualBlockShape = matmulBlockScheduler.GetActualBlockShape(blockCoord);

            auto tensorBlockA = GetTile(
                tensorA, tla::MakeCoord(blockCoord.m() * L1_TILE_M, blockCoord.k() * L1_TILE_K),
                tla::MakeShape(actualBlockShape.m(), actualBlockShape.k()));
            auto tensorBlockB = GetTile(
                tensorB, tla::MakeCoord(blockCoord.k() * L1_TILE_K, blockCoord.n() * L1_TILE_N),
                tla::MakeShape(actualBlockShape.k(), actualBlockShape.n()));
            auto tensorBlockMxScaleA = GetTile(
                tensorMxScaleA,
                tla::MakeCoord(blockCoord.m() * L1_TILE_M,
                               blockCoord.k() * L1_TILE_K / MX_SCALE_GROUP_NUM),
                tla::MakeShape(actualBlockShape.m(),
                               CeilDiv<MX_SCALE_GROUP_NUM>(actualBlockShape.k())));
            auto tensorBlockMxScaleB = GetTile(
                tensorMxScaleB,
                tla::MakeCoord(blockCoord.k() * L1_TILE_K / MX_SCALE_GROUP_NUM,
                               blockCoord.n() * L1_TILE_N),
                tla::MakeShape(CeilDiv<MX_SCALE_GROUP_NUM>(actualBlockShape.k()),
                               actualBlockShape.n()));
            auto tensorBlockC = GetTile(
                tensorC, tla::MakeCoord(blockCoord.m() * L1_TILE_M, blockCoord.n() * L1_TILE_N),
                tla::MakeShape(actualBlockShape.m(), actualBlockShape.n()));
            auto tensorBlockBias = GetTile(
                tensorBias, tla::MakeCoord(blockCoord.n() * L1_TILE_N),
                tla::MakeShape(actualBlockShape.n()));
            blockMmad(tensorBlockA, tensorBlockB, tensorBlockC, actualBlockShape,
                      tensorBlockMxScaleA, tensorBlockMxScaleB, tensorBlockBias);
        }

        Catlass::Arch::CrossCoreSetFlag<0x2, PIPE_FIX>(flagAicFinish);
        AscendC::PipeBarrier<PIPE_ALL>();
    }

    template <>
    CATLASS_DEVICE void operator()<AscendC::AIV>(Params const& params)
    {
        uint32_t aivNum = AscendC::GetBlockNum() * AscendC::GetSubBlockNum();
        uint32_t aivId = AscendC::GetBlockIdx();
        uint32_t rows = params.problemShape.m();
        uint32_t n = params.problemShape.n();
        Catlass::Arch::CrossCoreWaitFlag<0x2, PIPE_MTE2>(flagAicFinish);
        Catlass::Arch::CrossCoreBarrier<0x0, PIPE_MTE2>();
        if (n != 2u * COLS) {
            AscendC::PipeBarrier<PIPE_ALL>();
            return;
        }
        constexpr uint32_t OFF_A = 0;
        constexpr uint32_t OFF_B = OFF_A + COLS * 2;
        constexpr uint32_t OFF_F = OFF_B + COLS * 2;
        constexpr uint32_t OFF_G = OFF_F + COLS * 4;
        constexpr uint32_t OFF_H = OFF_G + COLS * 4;
        constexpr uint32_t OFF_O = OFF_H + COLS * 4;
        constexpr uint32_t OFF_MAX = OFF_O + COLS * 2;
        constexpr uint32_t OFF_HALF = OFF_MAX + 512;
        constexpr uint32_t OFF_SCALE = OFF_HALF + 512;
        constexpr uint32_t OFF_CODE = OFF_SCALE + 256;

        auto aBf = AscendC::LocalTensor<bfloat16_t>(AscendC::TPosition::VECCALC, OFF_A, COLS);
        auto bBf = AscendC::LocalTensor<bfloat16_t>(AscendC::TPosition::VECCALC, OFF_B, COLS);
        auto f = AscendC::LocalTensor<float>(AscendC::TPosition::VECCALC, OFF_F, COLS);
        auto g = AscendC::LocalTensor<float>(AscendC::TPosition::VECCALC, OFF_G, COLS);
        auto h = AscendC::LocalTensor<float>(AscendC::TPosition::VECCALC, OFF_H, COLS);
        auto o = AscendC::LocalTensor<bfloat16_t>(AscendC::TPosition::VECCALC, OFF_O, COLS);
        auto maxExp = AscendC::LocalTensor<uint16_t>(AscendC::TPosition::VECCALC, OFF_MAX, 256);
        auto halfScale = AscendC::LocalTensor<uint16_t>(AscendC::TPosition::VECCALC, OFF_HALF, 256);
        auto scaleOut = AscendC::LocalTensor<uint8_t>(AscendC::TPosition::VECCALC, OFF_SCALE, 256);
        auto codeOut = AscendC::LocalTensor<uint8_t>(AscendC::TPosition::VECCALC, OFF_CODE, COLS / 2);

        AscendC::GlobalTensor<bfloat16_t> gmScratch;
        AscendC::GlobalTensor<uint8_t> gmCodes, gmScales;
        gmScratch.SetGlobalBuffer((__gm__ bfloat16_t*)params.ptrScratch);
        gmCodes.SetGlobalBuffer((__gm__ uint8_t*)params.ptrCodes);
        gmScales.SetGlobalBuffer((__gm__ uint8_t*)params.ptrScales);

        for (uint32_t row = aivId; row < rows; row += aivNum) {
            AscendC::DataCopy(aBf, gmScratch[row * (2u * COLS)], COLS);
            AscendC::DataCopy(bBf, gmScratch[row * (2u * COLS) + COLS], COLS);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
            AscendC::Cast(f, aBf, AscendC::RoundMode::CAST_NONE, COLS);
            AscendC::Cast(g, bBf, AscendC::RoundMode::CAST_NONE, COLS);
            AscendC::Mul(h, g, g, COLS);
            AscendC::Muls(h, h, -0.071354814f, COLS);
            AscendC::Adds(h, h, -1.5957691216057308f, COLS);
            AscendC::Mul(h, h, g, COLS);
            AscendC::Exp(h, h, COLS);
            AscendC::Adds(h, h, 1.0f, COLS);
            AscendC::Div(g, g, h, COLS);
            AscendC::Mul(f, f, g, COLS);
            AscendC::Cast(o, f, AscendC::RoundMode::CAST_RINT, COLS);
            AscendC::PipeBarrier<PIPE_V>();
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
            ApxMxQuant::MxQuantRowBF16(
                reinterpret_cast<__ubuf__ bfloat16_t*>(o.GetPhyAddr()), COLS,
                reinterpret_cast<__ubuf__ uint16_t*>(maxExp.GetPhyAddr()),
                reinterpret_cast<__ubuf__ uint16_t*>(halfScale.GetPhyAddr()),
                reinterpret_cast<__ubuf__ uint8_t*>(scaleOut.GetPhyAddr()),
                reinterpret_cast<__ubuf__ uint8_t*>(codeOut.GetPhyAddr()));
#endif
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(2);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(2);
            AscendC::DataCopy(gmCodes[row * (COLS / 2)], codeOut, COLS / 2);
            AscendC::DataCopy(gmScales[row * (COLS / 32)], scaleOut, COLS / 32);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(3);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(3);
        }
        AscendC::PipeBarrier<PIPE_ALL>();
    }

private:
    static constexpr Arch::FlagID FLAG_AIC_FINISH = 0;
    Arch::CrossCoreFlag flagAicFinish{FLAG_AIC_FINISH};
    Arch::Resource<ArchTag> resource;
};

} // namespace ApxInf::Gemm::Kernel

#endif
