// Fused MXFP4 W4A4 GEMM + residual add + RMSNorm + MX quant for the PI0.5
// language o_proj/down projections (M=951, N=2048, k=2048 or 16384).
//
// Phase 1 (AIC): plain CatLASS MX GEMM writes the BF16 projection into the
// hidden-output buffer.  Phase 2 (AIV): while the cube phase runs, vector
// cores prefetch their assigned residual rows and gamma into UB; after the
// AIC->AIV barrier they sum the projection, run the BF16-round-point RMSNorm
// and MX quant, and overwrite hidden_out with the residual sum.
#ifndef APXINF_MX_GEMM_ADD_RMSNORM_QUANT_HPP
#define APXINF_MX_GEMM_ADD_RMSNORM_QUANT_HPP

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
class MxGemmAddRmsNormQuantTla {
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
    using ElementAccumulator = typename BlockMmad::ElementAccumulator;
    using BlockScheduler = BlockScheduler_;

    static constexpr uint32_t L1_TILE_M = tla::get<0>(L1TileShape{});
    static constexpr uint32_t L1_TILE_N = tla::get<1>(L1TileShape{});
    static constexpr uint32_t L1_TILE_K = tla::get<2>(L1TileShape{});
    static constexpr uint32_t COLS = 2048u;
    static constexpr uint32_t CHUNK = 7u;
    static constexpr uint32_t MAX_ROWS = 18u;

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
        GM_ADDR ptrResidual;
        GM_ADDR ptrGamma;
        GM_ADDR ptrHiddenOut;
        GM_ADDR ptrCodes;
        GM_ADDR ptrScales;
        float eps;

        CATLASS_HOST_DEVICE Params() {}
        CATLASS_HOST_DEVICE Params(
            GemmCoord const& problemShape_, GM_ADDR ptrA_, LayoutA const& layoutA_,
            GM_ADDR ptrB_, LayoutB const& layoutB_, GM_ADDR ptrMxScaleA_,
            LayoutMxScaleA const& layoutMxScaleA_, GM_ADDR ptrMxScaleB_,
            LayoutMxScaleB const& layoutMxScaleB_, GM_ADDR ptrResidual_, GM_ADDR ptrGamma_,
            GM_ADDR ptrHiddenOut_, GM_ADDR ptrCodes_, GM_ADDR ptrScales_, float eps_)
            : problemShape(problemShape_), ptrA(ptrA_), layoutA(layoutA_), ptrB(ptrB_),
              layoutB(layoutB_), ptrMxScaleA(ptrMxScaleA_), layoutMxScaleA(layoutMxScaleA_),
              ptrMxScaleB(ptrMxScaleB_), layoutMxScaleB(layoutMxScaleB_),
              ptrResidual(ptrResidual_), ptrGamma(ptrGamma_), ptrHiddenOut(ptrHiddenOut_),
              ptrCodes(ptrCodes_), ptrScales(ptrScales_), eps(eps_) {}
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
        uint8_t* ptrResidual;
        uint8_t* ptrGamma;
        uint8_t* ptrHiddenOut;
        uint8_t* ptrCodes;
        uint8_t* ptrScales;
        float eps;
    };

    static bool CanImplement(const Arguments&) { return true; }
    static size_t GetWorkspaceSize(const Arguments&) { return 0; }
    static Params ToUnderlyingArguments(const Arguments& args, uint8_t*)
    {
        return Params{args.problemShape, args.ptrA, args.layoutA, args.ptrB, args.layoutB,
                      args.ptrMxScaleA, args.layoutMxScaleA, args.ptrMxScaleB,
                      args.layoutMxScaleB, args.ptrResidual, args.ptrGamma,
                      args.ptrHiddenOut, args.ptrCodes, args.ptrScales, args.eps};
    }

    CATLASS_DEVICE MxGemmAddRmsNormQuantTla() {}
    CATLASS_DEVICE ~MxGemmAddRmsNormQuantTla() {}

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
        gmC.SetGlobalBuffer((__gm__ ElementC*)params.ptrHiddenOut);

        auto layoutC = tla::MakeLayout<ElementC, layout::RowMajor>(
            params.problemShape.m(), params.problemShape.n());
        auto tensorA = tla::MakeTensor(gmA, params.layoutA, Arch::PositionGM{});
        auto tensorB = tla::MakeTensor(gmB, params.layoutB, Arch::PositionGM{});
        auto tensorMxScaleA = tla::MakeTensor(gmMxScaleA, params.layoutMxScaleA, Arch::PositionGM{});
        auto tensorMxScaleB = tla::MakeTensor(gmMxScaleB, params.layoutMxScaleB, Arch::PositionGM{});
        auto tensorC = tla::MakeTensor(gmC, layoutC, Arch::PositionGM{});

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

            blockMmad(tensorBlockA, tensorBlockB, tensorBlockC, actualBlockShape,
                      tensorBlockMxScaleA, tensorBlockMxScaleB);
        }

        Catlass::Arch::CrossCoreSetFlag<0x2, PIPE_FIX>(flagAicFinish);
        AscendC::PipeBarrier<PIPE_ALL>();
    }

    template <>
    CATLASS_DEVICE void operator()<AscendC::AIV>(Params const& params)
    {
        uint32_t aivNum = AscendC::GetBlockNum() * AscendC::GetSubBlockNum();
        uint32_t aivId = AscendC::GetBlockIdx();
        uint32_t m = params.problemShape.m();
        uint32_t n = params.problemShape.n();
        if (n != COLS || aivId >= m) {
            Catlass::Arch::CrossCoreWaitFlag<0x2, PIPE_MTE2>(flagAicFinish);
            Catlass::Arch::CrossCoreBarrier<0x0, PIPE_MTE2>();
            AscendC::PipeBarrier<PIPE_ALL>();
            return;
        }
        uint32_t rowsPer = (m + aivNum - 1u) / aivNum;
        uint32_t start = aivId * rowsPer;
        if (start >= m) {
            Catlass::Arch::CrossCoreWaitFlag<0x2, PIPE_MTE2>(flagAicFinish);
            Catlass::Arch::CrossCoreBarrier<0x0, PIPE_MTE2>();
            AscendC::PipeBarrier<PIPE_ALL>();
            return;
        }
        uint32_t nrTotal = m - start;
        if (nrTotal > rowsPer) nrTotal = rowsPer;

        constexpr uint32_t tile = COLS;
        constexpr uint32_t MAXE = CHUNK * tile;
        constexpr uint32_t RES_BYTES = MAX_ROWS * tile * 2u;
        constexpr uint32_t OFF_RES_BF = 0;
        constexpr uint32_t OFF_PROJ_BF = RES_BYTES;
        constexpr uint32_t OFF_HOUT_BF = OFF_PROJ_BF + MAXE * 2;
        constexpr uint32_t OFF_NORM_BF = OFF_HOUT_BF + MAXE * 2;
        constexpr uint32_t OFF_GAM_BF = OFF_NORM_BF + MAXE * 2;
        constexpr uint32_t OFF_GAMF = OFF_GAM_BF + tile * 2;
        constexpr uint32_t OFF_F = OFF_GAMF + tile * 4;
        constexpr uint32_t OFF_R = OFF_F + MAXE * 4;
        constexpr uint32_t OFF_MAXEXP = OFF_R + CHUNK * 8 * 4;
        constexpr uint32_t OFF_HALF = OFF_MAXEXP + 1024;
        constexpr uint32_t OFF_SCALES = OFF_HALF + 1024;
        constexpr uint32_t OFF_CODES = OFF_SCALES + MAXE / 32;

        auto resBf = AscendC::LocalTensor<bfloat16_t>(AscendC::TPosition::VECCALC, OFF_RES_BF, MAX_ROWS * tile);
        auto projBf = AscendC::LocalTensor<bfloat16_t>(AscendC::TPosition::VECCALC, OFF_PROJ_BF, MAXE);
        auto houtBf = AscendC::LocalTensor<bfloat16_t>(AscendC::TPosition::VECCALC, OFF_HOUT_BF, MAXE);
        auto normBf = AscendC::LocalTensor<bfloat16_t>(AscendC::TPosition::VECCALC, OFF_NORM_BF, MAXE);
        auto gamBf = AscendC::LocalTensor<bfloat16_t>(AscendC::TPosition::VECCALC, OFF_GAM_BF, tile);
        auto gamF = AscendC::LocalTensor<float>(AscendC::TPosition::VECCALC, OFF_GAMF, tile);
        auto f = AscendC::LocalTensor<float>(AscendC::TPosition::VECCALC, OFF_F, MAXE);
        auto r = AscendC::LocalTensor<float>(AscendC::TPosition::VECCALC, OFF_R, CHUNK * 8);
        auto maxExp = AscendC::LocalTensor<uint16_t>(AscendC::TPosition::VECCALC, OFF_MAXEXP, 512);
        auto halfScale = AscendC::LocalTensor<uint16_t>(AscendC::TPosition::VECCALC, OFF_HALF, 512);
        auto scaleOut = AscendC::LocalTensor<uint8_t>(AscendC::TPosition::VECCALC, OFF_SCALES, MAXE / 32);
        auto codeOut = AscendC::LocalTensor<uint8_t>(AscendC::TPosition::VECCALC, OFF_CODES, MAXE / 2);

        AscendC::GlobalTensor<bfloat16_t> gmProj, gmRes, gmGam, gmHout;
        AscendC::GlobalTensor<uint8_t> gmCodes, gmScales;
        gmProj.SetGlobalBuffer((__gm__ bfloat16_t*)params.ptrHiddenOut);
        gmRes.SetGlobalBuffer((__gm__ bfloat16_t*)params.ptrResidual);
        gmGam.SetGlobalBuffer((__gm__ bfloat16_t*)params.ptrGamma);
        gmHout.SetGlobalBuffer((__gm__ bfloat16_t*)params.ptrHiddenOut);
        gmCodes.SetGlobalBuffer((__gm__ uint8_t*)params.ptrCodes);
        gmScales.SetGlobalBuffer((__gm__ uint8_t*)params.ptrScales);

        uint32_t totalElems = nrTotal * tile;
        AscendC::DataCopy(gamBf, gmGam[0], tile);
        AscendC::DataCopy(resBf, gmRes[start * tile], totalElems);
        Catlass::Arch::CrossCoreWaitFlag<0x2, PIPE_MTE2>(flagAicFinish);
        Catlass::Arch::CrossCoreBarrier<0x0, PIPE_MTE2>();
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(1);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(1);
        AscendC::Cast(gamF, gamBf, AscendC::RoundMode::CAST_NONE, tile);
        AscendC::PipeBarrier<PIPE_V>();

        for (uint32_t offR = 0; offR < nrTotal; offR += CHUNK) {
            uint32_t nr = nrTotal - offR;
            if (nr > CHUNK) nr = CHUNK;
            uint32_t elems = nr * tile;
            uint32_t rowBase = start + offR;
            AscendC::DataCopy(projBf, gmProj[rowBase * tile], elems);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
            __ubuf__ bfloat16_t* pP = reinterpret_cast<__ubuf__ bfloat16_t*>(projBf.GetPhyAddr());
            __ubuf__ bfloat16_t* pR = reinterpret_cast<__ubuf__ bfloat16_t*>(
                reinterpret_cast<__ubuf__ bfloat16_t*>(resBf.GetPhyAddr()) + offR * tile);
            __ubuf__ bfloat16_t* pH = reinterpret_cast<__ubuf__ bfloat16_t*>(houtBf.GetPhyAddr());
            __ubuf__ bfloat16_t* pN = reinterpret_cast<__ubuf__ bfloat16_t*>(normBf.GetPhyAddr());
            __ubuf__ float* pF = reinterpret_cast<__ubuf__ float*>(f.GetPhyAddr());
            __ubuf__ float* pGF = reinterpret_cast<__ubuf__ float*>(gamF.GetPhyAddr());
            __ubuf__ float* pSum = reinterpret_cast<__ubuf__ float*>(r.GetPhyAddr());
            __VEC_SCOPE__
            {
                using namespace AscendC::Reg;
                static constexpr CastTrait toBf = {
                    RegLayout::ZERO, SatMode::NO_SAT, MaskMergeMode::ZEROING, AscendC::RoundMode::CAST_RINT};
                static constexpr CastTrait toF = {
                    RegLayout::ZERO, SatMode::UNKNOWN, MaskMergeMode::ZEROING, AscendC::RoundMode::UNKNOWN};
                MaskReg maskAll = CreateMask<float, MaskPattern::ALL>();
                MaskReg maskOne = CreateMask<float, MaskPattern::VL1>();
                constexpr uint16_t NB = tile / 64u;
                for (uint16_t rr = 0; rr < static_cast<uint16_t>(nr); ++rr) {
                    RegTensor<float> sqAcc;
                    Duplicate(sqAcc, 0.0f);
                    for (uint16_t c = 0; c < NB; ++c) {
                        uint32_t off = static_cast<uint32_t>(rr) * tile + static_cast<uint32_t>(c) * 64u;
                        RegTensor<bfloat16_t> pb, rb, hb;
                        RegTensor<float> pf, rf, ff, sqTmp;
                        LoadAlign<bfloat16_t, LoadDist::DIST_UNPACK_B16>(pb, pP + off);
                        Cast<float, bfloat16_t, toF>(pf, pb, maskAll);
                        LoadAlign<bfloat16_t, LoadDist::DIST_UNPACK_B16>(rb, pR + off);
                        Cast<float, bfloat16_t, toF>(rf, rb, maskAll);
                        Add(ff, pf, rf, maskAll);
                        Cast<bfloat16_t, float, toBf>(hb, ff, maskAll);
                        StoreAlign<bfloat16_t, StoreDist::DIST_PACK_B32>(pH + off, hb, maskAll);
                        StoreAlign<float, StoreDist::DIST_NORM_B32>(pF + off, ff, maskAll);
                        Mul(sqTmp, ff, ff, maskAll);
                        Add(sqAcc, sqAcc, sqTmp, maskAll);
                    }
                    RegTensor<float> qReg;
                    ReduceSum(qReg, sqAcc, maskAll);
                    StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(
                        pSum + static_cast<uint32_t>(rr) * 8u, qReg, maskOne);
                }
            }
#endif
            AscendC::SetFlag<AscendC::HardEvent::V_S>(4);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(4);
            for (uint32_t rr = 0; rr < nr; ++rr) {
                float iv = 1.0f / sqrt(r.GetValue(rr * 8u) / tile + params.eps);
                r.SetValue(rr * 8u + 1u, iv);
            }
            AscendC::SetFlag<AscendC::HardEvent::S_V>(5);
            AscendC::WaitFlag<AscendC::HardEvent::S_V>(5);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
            __VEC_SCOPE__
            {
                using namespace AscendC::Reg;
                static constexpr CastTrait toBf = {
                    RegLayout::ZERO, SatMode::NO_SAT, MaskMergeMode::ZEROING, AscendC::RoundMode::CAST_RINT};
                MaskReg maskAll = CreateMask<float, MaskPattern::ALL>();
                constexpr uint16_t NB = tile / 64u;
                for (uint16_t rr = 0; rr < static_cast<uint16_t>(nr); ++rr) {
                    RegTensor<float> invReg;
                    LoadAlign<float, LoadDist::DIST_BRC_B32>(
                        invReg, pSum + static_cast<uint32_t>(rr) * 8u + 1u);
                    for (uint16_t c = 0; c < NB; ++c) {
                        uint32_t col = static_cast<uint32_t>(c) * 64u;
                        uint32_t off = static_cast<uint32_t>(rr) * tile + col;
                        RegTensor<float> ff, gReg;
                        RegTensor<bfloat16_t> nb;
                        LoadAlign(ff, pF + off);
                        LoadAlign(gReg, pGF + col);
                        Mul(ff, ff, invReg, maskAll);
                        Mul(ff, ff, gReg, maskAll);
                        Cast<bfloat16_t, float, toBf>(nb, ff, maskAll);
                        StoreAlign<bfloat16_t, StoreDist::DIST_PACK_B32>(pN + off, nb, maskAll);
                    }
                }
            }
#endif
            AscendC::PipeBarrier<PIPE_V>();
            ApxMxQuant::MxQuantRowBF16(
                reinterpret_cast<__ubuf__ bfloat16_t*>(normBf.GetPhyAddr()), elems,
                reinterpret_cast<__ubuf__ uint16_t*>(maxExp.GetPhyAddr()),
                reinterpret_cast<__ubuf__ uint16_t*>(halfScale.GetPhyAddr()),
                reinterpret_cast<__ubuf__ uint8_t*>(scaleOut.GetPhyAddr()),
                reinterpret_cast<__ubuf__ uint8_t*>(codeOut.GetPhyAddr()));
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(6);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(2);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(2);
            AscendC::DataCopy(gmHout[rowBase * tile], houtBf, elems);
            AscendC::DataCopy(gmCodes[rowBase * (tile / 2)], codeOut, nr * (tile / 2));
            AscendC::DataCopy(gmScales[rowBase * (tile / 32)], scaleOut, nr * (tile / 32));
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(3);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(3);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(6);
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
