// Fused MXFP4 W4A4 GEMM + gate multiply + residual add + RMSNorm + MX quant
// for the PI0.5 action expert o/down projections (M=50, N=1024).
//
// Phase 1 (AIC): the plain CatLASS MX GEMM writes the BF16 projection into
// the hidden-output scratch buffer.  Phase 2 (AIV): after a cross-core
// barrier all 2*blockDim vector cores share the rows, each running the exact
// per-row gate-add-RMSNorm-MX-quant arithmetic of dit_gate_add_rmsnorm_mx_quant
// (BF16 rounding points unchanged).
#ifndef APXINF_MX_GEMM_NORM_QUANT_HPP
#define APXINF_MX_GEMM_NORM_QUANT_HPP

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
class MxGemmGateNormQuantTla {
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
        GM_ADDR ptrProj;
        GM_ADDR ptrGate;
        GM_ADDR ptrResidual;
        GM_ADDR ptrGamma;
        GM_ADDR ptrHiddenOut;
        GM_ADDR ptrCodes;
        GM_ADDR ptrScales;
        GM_ADDR ptrNormOut;
        float eps;

        CATLASS_HOST_DEVICE Params() {}
        CATLASS_HOST_DEVICE Params(
            GemmCoord const& problemShape_, GM_ADDR ptrA_, LayoutA const& layoutA_,
            GM_ADDR ptrB_, LayoutB const& layoutB_, GM_ADDR ptrMxScaleA_,
            LayoutMxScaleA const& layoutMxScaleA_, GM_ADDR ptrMxScaleB_,
            LayoutMxScaleB const& layoutMxScaleB_, GM_ADDR ptrProj_, GM_ADDR ptrGate_,
            GM_ADDR ptrResidual_, GM_ADDR ptrGamma_, GM_ADDR ptrHiddenOut_,
            GM_ADDR ptrCodes_, GM_ADDR ptrScales_, GM_ADDR ptrNormOut_, float eps_)
            : problemShape(problemShape_), ptrA(ptrA_), layoutA(layoutA_), ptrB(ptrB_),
              layoutB(layoutB_), ptrMxScaleA(ptrMxScaleA_), layoutMxScaleA(layoutMxScaleA_),
              ptrMxScaleB(ptrMxScaleB_), layoutMxScaleB(layoutMxScaleB_), ptrProj(ptrProj_),
              ptrGate(ptrGate_), ptrResidual(ptrResidual_), ptrGamma(ptrGamma_),
              ptrHiddenOut(ptrHiddenOut_), ptrCodes(ptrCodes_), ptrScales(ptrScales_),
              ptrNormOut(ptrNormOut_), eps(eps_) {}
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
        uint8_t* ptrProj;
        uint8_t* ptrGate;
        uint8_t* ptrResidual;
        uint8_t* ptrGamma;
        uint8_t* ptrHiddenOut;
        uint8_t* ptrCodes;
        uint8_t* ptrScales;
        uint8_t* ptrNormOut;
        float eps;
    };

    static bool CanImplement(const Arguments&) { return true; }
    static size_t GetWorkspaceSize(const Arguments&) { return 0; }
    static Params ToUnderlyingArguments(const Arguments& args, uint8_t*)
    {
        return Params{args.problemShape, args.ptrA, args.layoutA, args.ptrB, args.layoutB,
                      args.ptrMxScaleA, args.layoutMxScaleA, args.ptrMxScaleB,
                      args.layoutMxScaleB, args.ptrProj, args.ptrGate, args.ptrResidual,
                      args.ptrGamma, args.ptrHiddenOut, args.ptrCodes, args.ptrScales,
                      args.ptrNormOut, args.eps};
    }

    CATLASS_DEVICE MxGemmGateNormQuantTla() {}
    CATLASS_DEVICE ~MxGemmGateNormQuantTla() {}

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
        gmC.SetGlobalBuffer((__gm__ ElementC*)params.ptrProj);

        if (CeilDiv(params.problemShape.m(), L1_TILE_M) == 1 &&
            params.problemShape.k() > 2048u) {
            gmB.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        }
        if (CeilDiv(params.problemShape.n(), L1_TILE_N) == 1) {
            gmA.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        }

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
        if (n != 1024u || aivId >= m) {
            Catlass::Arch::CrossCoreWaitFlag<0x2, PIPE_MTE2>(flagAicFinish);
            Catlass::Arch::CrossCoreBarrier<0x0, PIPE_MTE2>();
            AscendC::PipeBarrier<PIPE_ALL>();
            return;
        }
        uint32_t chunk = (m + aivNum - 1u) / aivNum;
        if (chunk > 4u) chunk = 4u;
        if (chunk == 0u) chunk = 1u;

        constexpr uint32_t tile = 1024;
        constexpr uint32_t MAXE = 4 * tile;
        constexpr uint32_t OFF_PROJ_BF = 0;
        constexpr uint32_t OFF_GATE_BF = 8192;
        constexpr uint32_t OFF_RES_BF = 16384;
        constexpr uint32_t OFF_GAM_BF = 24576;
        constexpr uint32_t OFF_HOUT_BF = 26624;
        constexpr uint32_t OFF_F = 34816;
        constexpr uint32_t OFF_GAMF = 83968;
        constexpr uint32_t OFF_NORM_BF = 88064;
        constexpr uint32_t OFF_R = 96256;
        constexpr uint32_t OFF_MAXEXP = 96384;
        constexpr uint32_t OFF_HALF = 96896;
        constexpr uint32_t OFF_SCALES = 97408;
        constexpr uint32_t OFF_CODES = 97568;
        auto projBf = AscendC::LocalTensor<bfloat16_t>(AscendC::TPosition::VECCALC, OFF_PROJ_BF, MAXE);
        auto gateBf = AscendC::LocalTensor<bfloat16_t>(AscendC::TPosition::VECCALC, OFF_GATE_BF, MAXE);
        auto resBf = AscendC::LocalTensor<bfloat16_t>(AscendC::TPosition::VECCALC, OFF_RES_BF, MAXE);
        auto gamBf = AscendC::LocalTensor<bfloat16_t>(AscendC::TPosition::VECCALC, OFF_GAM_BF, tile);
        auto houtBf = AscendC::LocalTensor<bfloat16_t>(AscendC::TPosition::VECCALC, OFF_HOUT_BF, MAXE);
        auto f = AscendC::LocalTensor<float>(AscendC::TPosition::VECCALC, OFF_F, MAXE);
        auto gamF = AscendC::LocalTensor<float>(AscendC::TPosition::VECCALC, OFF_GAMF, tile);
        auto normBf = AscendC::LocalTensor<bfloat16_t>(AscendC::TPosition::VECCALC, OFF_NORM_BF, MAXE);
        auto r = AscendC::LocalTensor<float>(AscendC::TPosition::VECCALC, OFF_R, 4 * 8);
        auto maxExp = AscendC::LocalTensor<uint16_t>(AscendC::TPosition::VECCALC, OFF_MAXEXP, 128);
        auto halfScale = AscendC::LocalTensor<uint16_t>(AscendC::TPosition::VECCALC, OFF_HALF, 128);
        auto scaleOut = AscendC::LocalTensor<uint8_t>(AscendC::TPosition::VECCALC, OFF_SCALES, 128);
        auto codeOut = AscendC::LocalTensor<uint8_t>(AscendC::TPosition::VECCALC, OFF_CODES, 2048);

        AscendC::GlobalTensor<bfloat16_t> gmProj, gmGate, gmRes, gmGam, gmHout;
        AscendC::GlobalTensor<uint8_t> gmCodes, gmScales;
        AscendC::GlobalTensor<bfloat16_t> gmNormOut;
        gmProj.SetGlobalBuffer((__gm__ bfloat16_t*)params.ptrProj);
        gmGate.SetGlobalBuffer((__gm__ bfloat16_t*)params.ptrGate);
        gmRes.SetGlobalBuffer((__gm__ bfloat16_t*)params.ptrResidual);
        gmGam.SetGlobalBuffer((__gm__ bfloat16_t*)params.ptrGamma);
        gmHout.SetGlobalBuffer((__gm__ bfloat16_t*)params.ptrHiddenOut);
        gmCodes.SetGlobalBuffer((__gm__ uint8_t*)params.ptrCodes);
        gmScales.SetGlobalBuffer((__gm__ uint8_t*)params.ptrScales);
        if (params.ptrNormOut != nullptr) {
            gmNormOut.SetGlobalBuffer((__gm__ bfloat16_t*)params.ptrNormOut);
        }

        uint32_t base = aivId * chunk;
        if (base >= m) {
            Catlass::Arch::CrossCoreWaitFlag<0x2, PIPE_MTE2>(flagAicFinish);
            Catlass::Arch::CrossCoreBarrier<0x0, PIPE_MTE2>();
            AscendC::PipeBarrier<PIPE_ALL>();
            return;
        }
        AscendC::DataCopy(gamBf, gmGam[0], tile);
        uint32_t nr = m - base;
        if (nr > chunk) nr = chunk;
        uint32_t elems = nr * tile;
        {
            AscendC::DataCopy(gateBf, gmGate[base * tile], elems);
            AscendC::DataCopy(resBf, gmRes[base * tile], elems);
        }
        Catlass::Arch::CrossCoreWaitFlag<0x2, PIPE_MTE2>(flagAicFinish);
        Catlass::Arch::CrossCoreBarrier<0x0, PIPE_MTE2>();
        AscendC::DataCopy(projBf, gmProj[base * tile], elems);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
        AscendC::Cast(gamF, gamBf, AscendC::RoundMode::CAST_NONE, tile);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
        __ubuf__ bfloat16_t* pP = reinterpret_cast<__ubuf__ bfloat16_t*>(projBf.GetPhyAddr());
        __ubuf__ bfloat16_t* pG = reinterpret_cast<__ubuf__ bfloat16_t*>(gateBf.GetPhyAddr());
        __ubuf__ bfloat16_t* pR = reinterpret_cast<__ubuf__ bfloat16_t*>(resBf.GetPhyAddr());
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
                    RegTensor<bfloat16_t> pb, gb, rb, hb;
                    RegTensor<float> pf, gf, rf, ff, sqTmp;
                    LoadAlign<bfloat16_t, LoadDist::DIST_UNPACK_B16>(pb, pP + off);
                    Cast<float, bfloat16_t, toF>(pf, pb, maskAll);
                    LoadAlign<bfloat16_t, LoadDist::DIST_UNPACK_B16>(gb, pG + off);
                    Cast<float, bfloat16_t, toF>(gf, gb, maskAll);
                    Mul(ff, pf, gf, maskAll);
                    Cast<bfloat16_t, float, toBf>(hb, ff, maskAll);
                    Cast<float, bfloat16_t, toF>(ff, hb, maskAll);
                    LoadAlign<bfloat16_t, LoadDist::DIST_UNPACK_B16>(rb, pR + off);
                    Cast<float, bfloat16_t, toF>(rf, rb, maskAll);
                    Add(ff, ff, rf, maskAll);
                    Cast<bfloat16_t, float, toBf>(hb, ff, maskAll);
                    StoreAlign<bfloat16_t, StoreDist::DIST_PACK_B32>(pH + off, hb, maskAll);
                    StoreAlign<float, StoreDist::DIST_NORM_B32>(pF + off, ff, maskAll);
                    Mul(sqTmp, ff, ff, maskAll);
                    Add(sqAcc, sqAcc, sqTmp, maskAll);
                }
                RegTensor<float> qReg;
                ReduceSum(qReg, sqAcc, maskAll);
                StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(pSum + (static_cast<uint32_t>(rr)) * 8u, qReg, maskOne);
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
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(2);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(2);
        AscendC::DataCopy(gmHout[base * tile], houtBf, elems);
        if (params.ptrNormOut != nullptr) {
            AscendC::DataCopy(gmNormOut[base * tile], normBf, elems);
        }
        AscendC::DataCopy(gmCodes[base * (tile / 2)], codeOut, nr * (tile / 2));
        AscendC::DataCopy(gmScales[base * (tile / 32)], scaleOut, nr * (tile / 32));
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(3);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(3);
        AscendC::PipeBarrier<PIPE_ALL>();
    }

private:
    static constexpr Arch::FlagID FLAG_AIC_FINISH = 0;
    Arch::CrossCoreFlag flagAicFinish{FLAG_AIC_FINISH};
    Arch::Resource<ArchTag> resource;
};

} // namespace ApxInf::Gemm::Kernel

#endif
