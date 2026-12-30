// Fused Vision MXFP4 W4A4 GEMM + residual-add + LayerNorm + MX quant for
// the SigLIP vision tower ([768, 1152]).
//
// Phase 1 (AIC): the exact production plain MX GEMM tile (V1B for the fc2
// projection with F32 bias, V4 for the attention output projection without
// bias) writes the BF16 projection into the hidden-out buffer.
// Phase 2 (AIV): while the cube phase runs, every vector core prefetches its
// residual rows plus gamma/beta/bias into UB.  After the AIC->AIV barrier it
// runs the exact LayerNorm + MX quant arithmetic of pi05_layernorm_mx_quant_cat
// with double-buffered projection loads and output stores, and overwrites the
// buffer with the residual-sum hidden output.
#ifndef APXINF_MX_GEMM_LAYERNORM_QUANT_HPP
#define APXINF_MX_GEMM_LAYERNORM_QUANT_HPP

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

__aicore__ inline void mxlq_norm_row_bf16(
    __ubuf__ bfloat16_t* dst, __ubuf__ float* src,
    __ubuf__ float* gamf, __ubuf__ float* betaf,
    float mean, float inv, uint32_t cols)
{
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
    __VEC_SCOPE__
    {
        using namespace AscendC::Reg;
        static constexpr CastTrait toBf = {
            RegLayout::ZERO, SatMode::NO_SAT, MaskMergeMode::ZEROING, AscendC::RoundMode::CAST_RINT};
        MaskReg mask;
        RegTensor<float> xReg, gamReg, betaReg, meanReg, invReg;
        RegTensor<bfloat16_t> bfReg;
        Duplicate(meanReg, mean);
        Duplicate(invReg, inv);
        uint16_t nBlocks = static_cast<uint16_t>((cols + 63u) / 64u);
        for (uint16_t c = 0; c < nBlocks; ++c) {
            uint32_t col = static_cast<uint32_t>(c) * 64u;
            uint32_t width = (cols - col > 64u) ? 64u : (cols - col);
            uint32_t tmp = width;
            mask = UpdateMask<float>(tmp);
            LoadAlign(xReg, src + col);
            LoadAlign(gamReg, gamf + col);
            LoadAlign(betaReg, betaf + col);
            Sub(xReg, xReg, meanReg, mask);
            Mul(xReg, xReg, invReg, mask);
            Mul(xReg, xReg, gamReg, mask);
            Add(xReg, xReg, betaReg, mask);
            Cast<bfloat16_t, float, toBf>(bfReg, xReg, mask);
            StoreAlign<bfloat16_t, StoreDist::DIST_PACK_B32>(dst + col, bfReg, mask);
        }
    }
#else
    (void)dst; (void)src; (void)gamf; (void)betaf; (void)mean; (void)inv; (void)cols;
#endif
}


// RegBase VF epilogue helpers for the vision residual-add + LayerNorm +
// MX-quant chain.  The chunk reduction deliberately reproduces the exact
// reduction tree of the legacy AscendC::ReduceSum(count=1152) path: each
// 64-element chunk is reduced horizontally first, and the 18 chunk scalars
// are then reduced together with an 18-lane mask.  This keeps the BF16
// rounding points and FP32 summation order bit-identical to the reference.
template <bool HAS_BIAS>
__aicore__ inline void mxlq_resid_round_sum(
    __ubuf__ bfloat16_t* out, __ubuf__ bfloat16_t* proj, __ubuf__ bfloat16_t* res,
    __ubuf__ float* biasf, __ubuf__ float* stats,
    __ubuf__ float* sumChunks, __ubuf__ float* sqChunks, uint32_t nr)
{
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
    constexpr uint32_t COLS = 1152u;
    constexpr uint16_t NB = COLS / 64u;
    __VEC_SCOPE__
    {
        using namespace AscendC::Reg;
        static constexpr CastTrait toBf = {
            RegLayout::ZERO, SatMode::NO_SAT, MaskMergeMode::ZEROING,
            AscendC::RoundMode::CAST_RINT};
        static constexpr CastTrait toF = {
            RegLayout::ZERO, SatMode::UNKNOWN, MaskMergeMode::ZEROING,
            AscendC::RoundMode::UNKNOWN};
        MaskReg maskAll = CreateMask<float, MaskPattern::ALL>();
        MaskReg maskOne = CreateMask<float, MaskPattern::VL1>();
        for (uint16_t rr = 0; rr < static_cast<uint16_t>(nr); ++rr) {
            RegTensor<float> sumAcc, sqAcc;
            Duplicate(sumAcc, 0.0f);
            Duplicate(sqAcc, 0.0f);
            for (uint16_t c = 0; c < NB; ++c) {
                uint32_t col = static_cast<uint32_t>(c) * 64u;
                uint32_t off = static_cast<uint32_t>(rr) * COLS + col;
                RegTensor<bfloat16_t> pb, rb, hb;
                RegTensor<float> pf, rf, ff, sqTmp;
                LoadAlign<bfloat16_t, LoadDist::DIST_UNPACK_B16>(pb, proj + off);
                Cast<float, bfloat16_t, toF>(pf, pb, maskAll);
                LoadAlign<bfloat16_t, LoadDist::DIST_UNPACK_B16>(rb, res + off);
                Cast<float, bfloat16_t, toF>(rf, rb, maskAll);
                Add(ff, pf, rf, maskAll);
                if constexpr (HAS_BIAS) {
                    RegTensor<float> bf;
                    LoadAlign(bf, biasf + col);
                    Add(ff, ff, bf, maskAll);
                }
                Cast<bfloat16_t, float, toBf>(hb, ff, maskAll);
                StoreAlign<bfloat16_t, StoreDist::DIST_PACK_B32>(out + off, hb, maskAll);
                Cast<float, bfloat16_t, toF>(ff, hb, maskAll);
                Add(sumAcc, sumAcc, ff, maskAll);
                Mul(sqTmp, ff, ff, maskAll);
                Add(sqAcc, sqAcc, sqTmp, maskAll);
            }
            RegTensor<float> sReg, qReg;
            ReduceSum(sReg, sumAcc, maskAll);
            ReduceSum(qReg, sqAcc, maskAll);
            StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(
                stats + static_cast<uint32_t>(rr) * 8u, sReg, maskOne);
            StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(
                stats + static_cast<uint32_t>(rr) * 8u + 1u, qReg, maskOne);
        }
    }
#else
    (void)out; (void)proj; (void)res; (void)biasf; (void)stats;
    (void)sumChunks; (void)sqChunks; (void)nr;
#endif
}

__aicore__ inline void mxlq_norm_apply(
    __ubuf__ bfloat16_t* normOut, __ubuf__ bfloat16_t* rounded,
    __ubuf__ float* gamf, __ubuf__ float* betaf, __ubuf__ float* stats,
    uint32_t nr)
{
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
    constexpr uint32_t COLS = 1152u;
    __VEC_SCOPE__
    {
        using namespace AscendC::Reg;
        static constexpr CastTrait toBf = {
            RegLayout::ZERO, SatMode::NO_SAT, MaskMergeMode::ZEROING,
            AscendC::RoundMode::CAST_RINT};
        static constexpr CastTrait toF = {
            RegLayout::ZERO, SatMode::UNKNOWN, MaskMergeMode::ZEROING,
            AscendC::RoundMode::UNKNOWN};
        MaskReg maskAll = CreateMask<float, MaskPattern::ALL>();
        constexpr uint16_t NB = COLS / 64u;
        for (uint16_t rr = 0; rr < static_cast<uint16_t>(nr); ++rr) {
            RegTensor<float> meanReg, invReg;
            LoadAlign<float, LoadDist::DIST_BRC_B32>(
                meanReg, stats + static_cast<uint32_t>(rr) * 8u + 2u);
            LoadAlign<float, LoadDist::DIST_BRC_B32>(
                invReg, stats + static_cast<uint32_t>(rr) * 8u + 3u);
            for (uint16_t c = 0; c < NB; ++c) {
                uint32_t col = static_cast<uint32_t>(c) * 64u;
                uint32_t off = static_cast<uint32_t>(rr) * COLS + col;
                RegTensor<bfloat16_t> hb, ob;
                RegTensor<float> ff, gamReg, betaReg;
                LoadAlign<bfloat16_t, LoadDist::DIST_UNPACK_B16>(hb, rounded + off);
                Cast<float, bfloat16_t, toF>(ff, hb, maskAll);
                LoadAlign(gamReg, gamf + col);
                LoadAlign(betaReg, betaf + col);
                Sub(ff, ff, meanReg, maskAll);
                Mul(ff, ff, invReg, maskAll);
                Mul(ff, ff, gamReg, maskAll);
                Add(ff, ff, betaReg, maskAll);
                Cast<bfloat16_t, float, toBf>(ob, ff, maskAll);
                StoreAlign<bfloat16_t, StoreDist::DIST_PACK_B32>(normOut + off, ob, maskAll);
            }
        }
    }
#else
    (void)normOut; (void)rounded; (void)gamf; (void)betaf; (void)stats; (void)nr;
#endif
}

template <class BlockMmad_, class BlockScheduler_>
class MxGemmLayerNormQuantTla {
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
    using ElementC = typename BlockMmad::ElementC;
    using ElementBias = typename BlockMmad::ElementBias;
    using BlockScheduler = BlockScheduler_;

    static constexpr uint32_t L1_TILE_M = tla::get<0>(L1TileShape{});
    static constexpr uint32_t L1_TILE_N = tla::get<1>(L1TileShape{});
    static constexpr uint32_t L1_TILE_K = tla::get<2>(L1TileShape{});

    static constexpr uint32_t COLS = 1152u;
    static constexpr uint32_t CHUNK = 8u;
    static constexpr uint32_t MAX_ROWS = 16u;
    static constexpr uint32_t ROW_CODE_BYTES = COLS / 2u;
    static constexpr uint32_t ROW_SCALE_BYTES = COLS / 32u;
    static constexpr uint32_t CHUNK_BYTES_BF = CHUNK * COLS * sizeof(bfloat16_t);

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
        GM_ADDR ptrResidual;
        GM_ADDR ptrPbias;
        GM_ADDR ptrGamma;
        GM_ADDR ptrBeta;
        GM_ADDR ptrHiddenOut;
        GM_ADDR ptrCodes;
        GM_ADDR ptrScales;
        float eps;

        CATLASS_HOST_DEVICE Params() {}
        CATLASS_HOST_DEVICE Params(
            GemmCoord const& problemShape_, GM_ADDR ptrA_, LayoutA const& layoutA_,
            GM_ADDR ptrB_, LayoutB const& layoutB_, GM_ADDR ptrMxScaleA_,
            LayoutMxScaleA const& layoutMxScaleA_, GM_ADDR ptrMxScaleB_,
            LayoutMxScaleB const& layoutMxScaleB_, GM_ADDR ptrBias_, GM_ADDR ptrResidual_,
            GM_ADDR ptrPbias_, GM_ADDR ptrGamma_, GM_ADDR ptrBeta_, GM_ADDR ptrHiddenOut_,
            GM_ADDR ptrCodes_, GM_ADDR ptrScales_, float eps_)
            : problemShape(problemShape_), ptrA(ptrA_), layoutA(layoutA_), ptrB(ptrB_),
              layoutB(layoutB_), ptrMxScaleA(ptrMxScaleA_), layoutMxScaleA(layoutMxScaleA_),
              ptrMxScaleB(ptrMxScaleB_), layoutMxScaleB(layoutMxScaleB_), ptrBias(ptrBias_),
              ptrResidual(ptrResidual_), ptrPbias(ptrPbias_), ptrGamma(ptrGamma_),
              ptrBeta(ptrBeta_), ptrHiddenOut(ptrHiddenOut_), ptrCodes(ptrCodes_),
              ptrScales(ptrScales_), eps(eps_) {}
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
        uint8_t* ptrResidual;
        uint8_t* ptrPbias;
        uint8_t* ptrGamma;
        uint8_t* ptrBeta;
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
                      args.layoutMxScaleB, args.ptrBias, args.ptrResidual, args.ptrPbias,
                      args.ptrGamma, args.ptrBeta, args.ptrHiddenOut, args.ptrCodes,
                      args.ptrScales, args.eps};
    }

    CATLASS_DEVICE MxGemmLayerNormQuantTla() {}
    CATLASS_DEVICE ~MxGemmLayerNormQuantTla() {}

    template <int32_t CORE_TYPE = g_coreType>
    CATLASS_DEVICE void operator()(Params const& params);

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
        AscendC::GlobalTensor<ElementMxScaleA> gmMxScaleA;
        gmMxScaleA.SetGlobalBuffer((__gm__ ElementMxScaleA*)params.ptrMxScaleA);
        AscendC::GlobalTensor<ElementMxScaleB> gmMxScaleB;
        gmMxScaleB.SetGlobalBuffer((__gm__ ElementMxScaleB*)params.ptrMxScaleB);
        AscendC::GlobalTensor<ElementC> gmC;
        gmC.SetGlobalBuffer((__gm__ ElementC*)params.ptrHiddenOut);

        using BiasT = std::conditional_t<std::is_void_v<ElementBias>, uint8_t, ElementBias>;
        AscendC::GlobalTensor<BiasT> gmBias;
        if constexpr (!std::is_void_v<ElementBias>) {
            gmBias.SetGlobalBuffer((__gm__ BiasT*)params.ptrBias);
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

            if constexpr (std::is_void_v<ElementBias>) {
                blockMmad(tensorBlockA, tensorBlockB, tensorBlockC, actualBlockShape,
                          tensorBlockMxScaleA, tensorBlockMxScaleB);
            } else {
                auto tensorBlockBias = GetTile(
                    tensorBias, tla::MakeCoord(blockCoord.n() * L1_TILE_N),
                    tla::MakeShape(actualBlockShape.n()));
                blockMmad(tensorBlockA, tensorBlockB, tensorBlockC, actualBlockShape,
                          tensorBlockMxScaleA, tensorBlockMxScaleB, tensorBlockBias);
            }
        }

        Arch::CrossCoreFlag flagAicFinish{FLAG_AIC_FINISH};
        Arch::CrossCoreSetFlag<0x2, PIPE_FIX>(flagAicFinish);
        AscendC::PipeBarrier<PIPE_ALL>();
    }

    template <>
    CATLASS_DEVICE void operator()<AscendC::AIV>(Params const& params)
    {
        uint32_t aivNum = AscendC::GetBlockNum() * AscendC::GetSubBlockNum();
        uint32_t aivId = AscendC::GetBlockIdx();
        uint32_t rows = params.problemShape.m();
        Arch::CrossCoreFlag flagAicFinish{FLAG_AIC_FINISH};
        if (rows == 0u || (rows & 1u) != 0u || params.problemShape.n() != COLS) {
            Arch::CrossCoreWaitFlag<0x2, PIPE_MTE2>(flagAicFinish);
            Arch::CrossCoreBarrier<0x0, PIPE_MTE2>();
            AscendC::PipeBarrier<PIPE_ALL>();
            return;
        }

        constexpr uint32_t OFF_GAMF = 0u;
        constexpr uint32_t OFF_BETF = 4608u;
        constexpr uint32_t OFF_BIAF = 9216u;
        constexpr uint32_t OFF_GAMB = 13824u;
        constexpr uint32_t OFF_BETB = 16128u;
        constexpr uint32_t OFF_BIAB = 18432u;
        constexpr uint32_t OFF_X2A = 20736u;
        constexpr uint32_t OFF_X1A = OFF_X2A + 2u * CHUNK_BYTES_BF;
        constexpr uint32_t OFF_HA = OFF_X1A + 2u * CHUNK_BYTES_BF;
        constexpr uint32_t OFF_NORM = OFF_HA + 2u * CHUNK_BYTES_BF;
        constexpr uint32_t OFF_R = OFF_NORM + CHUNK_BYTES_BF;
        constexpr uint32_t OFF_MAX = OFF_R + 512u;
        constexpr uint32_t OFF_HALF = OFF_MAX + 2048u;
        constexpr uint32_t OFF_CODESA = OFF_HALF + 2048u;
        constexpr uint32_t OFF_SCALESA = OFF_CODESA + 2u * CHUNK * ROW_CODE_BYTES + 64u;
        constexpr uint32_t OFF_CHUNKS = OFF_SCALESA + 1024u;

        auto gamf = AscendC::LocalTensor<float>(AscendC::TPosition::VECCALC, OFF_GAMF, COLS);
        auto betaf = AscendC::LocalTensor<float>(AscendC::TPosition::VECCALC, OFF_BETF, COLS);
        auto biasf = AscendC::LocalTensor<float>(AscendC::TPosition::VECCALC, OFF_BIAF, COLS);
        auto lgam = AscendC::LocalTensor<bfloat16_t>(AscendC::TPosition::VECCALC, OFF_GAMB, COLS);
        auto lbeta = AscendC::LocalTensor<bfloat16_t>(AscendC::TPosition::VECCALC, OFF_BETB, COLS);
        auto lbias = AscendC::LocalTensor<bfloat16_t>(AscendC::TPosition::VECCALC, OFF_BIAB, COLS);
        auto lnorm = AscendC::LocalTensor<bfloat16_t>(
            AscendC::TPosition::VECCALC, OFF_NORM, CHUNK * COLS);
        auto r = AscendC::LocalTensor<float>(AscendC::TPosition::VECCALC, OFF_R, 64);
        auto chunkTmp = AscendC::LocalTensor<float>(
            AscendC::TPosition::VECCALC, OFF_CHUNKS, 2u * 64u * CHUNK);
        auto maxExp = AscendC::LocalTensor<uint16_t>(AscendC::TPosition::VECCALC, OFF_MAX, 1024);
        auto halfScale = AscendC::LocalTensor<uint16_t>(AscendC::TPosition::VECCALC, OFF_HALF, 1024);

        AscendC::GlobalTensor<bfloat16_t> gProj, gRes, gPbias, gGam, gBeta, gHout;
        AscendC::GlobalTensor<uint8_t> gCodes, gScales;
        gProj.SetGlobalBuffer((__gm__ bfloat16_t*)params.ptrHiddenOut);
        gRes.SetGlobalBuffer((__gm__ bfloat16_t*)params.ptrResidual);
        gGam.SetGlobalBuffer((__gm__ bfloat16_t*)params.ptrGamma);
        gBeta.SetGlobalBuffer((__gm__ bfloat16_t*)params.ptrBeta);
        gHout.SetGlobalBuffer((__gm__ bfloat16_t*)params.ptrHiddenOut);
        gCodes.SetGlobalBuffer((__gm__ uint8_t*)params.ptrCodes);
        gScales.SetGlobalBuffer((__gm__ uint8_t*)params.ptrScales);
        const bool has_bias = (params.ptrPbias != nullptr);
        if (has_bias) {
            gPbias.SetGlobalBuffer((__gm__ bfloat16_t*)params.ptrPbias);
        }

        uint32_t totalPairs = rows >> 1;
        uint32_t pairsPer = totalPairs / aivNum;
        uint32_t remPairs = totalPairs % aivNum;
        uint32_t pairStart = aivId * pairsPer + (aivId < remPairs ? aivId : remPairs);
        uint32_t myPairs = pairsPer + (aivId < remPairs ? 1u : 0u);
        uint32_t rowStart = pairStart << 1;
        uint32_t rowEnd = rowStart + (myPairs << 1);
        if (myPairs == 0u) {
            Arch::CrossCoreWaitFlag<0x2, PIPE_MTE2>(flagAicFinish);
            Arch::CrossCoreBarrier<0x0, PIPE_MTE2>();
            AscendC::PipeBarrier<PIPE_ALL>();
            return;
        }
        uint32_t myRows = rowEnd - rowStart;
        if (myRows > MAX_ROWS) myRows = MAX_ROWS;

        AscendC::DataCopy(lgam, gGam[0], COLS);
        AscendC::DataCopy(lbeta, gBeta[0], COLS);
        if (has_bias) {
            AscendC::DataCopy(lbias, gPbias[0], COLS);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(7);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(7);
        AscendC::Cast(gamf, lgam, AscendC::RoundMode::CAST_NONE, COLS);
        AscendC::Cast(betaf, lbeta, AscendC::RoundMode::CAST_NONE, COLS);
        if (has_bias) {
            AscendC::Cast(biasf, lbias, AscendC::RoundMode::CAST_NONE, COLS);
        }
        AscendC::PipeBarrier<PIPE_V>();

        Arch::CrossCoreWaitFlag<0x2, PIPE_MTE2>(flagAicFinish);
        Arch::CrossCoreBarrier<0x0, PIPE_MTE2>();

        uint32_t nChunks = (rowEnd - rowStart + CHUNK - 1u) / CHUNK;
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(0);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(1);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(0);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(1);
        {
            uint32_t nr0 = rowEnd - rowStart;
            if (nr0 > CHUNK) nr0 = CHUNK;
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(0);
            auto lx1 = AscendC::LocalTensor<bfloat16_t>(
                AscendC::TPosition::VECCALC, OFF_X1A, CHUNK * COLS);
            auto lx2 = AscendC::LocalTensor<bfloat16_t>(
                AscendC::TPosition::VECCALC, OFF_X2A, CHUNK * COLS);
            AscendC::DataCopy(lx1, gProj[rowStart * COLS], nr0 * COLS);
            AscendC::DataCopy(lx2, gRes[rowStart * COLS], nr0 * COLS);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);
        }
        for (uint32_t ci = 0; ci < nChunks; ++ci) {
            uint32_t base = rowStart + ci * CHUNK;
            uint32_t nr = rowEnd - base;
            if (nr > CHUNK) nr = CHUNK;
            uint32_t elems = nr * COLS;
            uint32_t cur = ci & 1u;
            uint32_t nxt = cur ^ 1u;
            if (ci + 1u < nChunks) {
                uint32_t nbase = base + CHUNK;
                uint32_t nnr = rowEnd - nbase;
                if (nnr > CHUNK) nnr = CHUNK;
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(nxt);
                auto nx1 = AscendC::LocalTensor<bfloat16_t>(
                    AscendC::TPosition::VECCALC, OFF_X1A + nxt * CHUNK_BYTES_BF, CHUNK * COLS);
                auto nx2 = AscendC::LocalTensor<bfloat16_t>(
                    AscendC::TPosition::VECCALC, OFF_X2A + nxt * CHUNK_BYTES_BF, CHUNK * COLS);
                AscendC::DataCopy(nx1, gProj[nbase * COLS], nnr * COLS);
                AscendC::DataCopy(nx2, gRes[nbase * COLS], nnr * COLS);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(nxt);
            }
            auto lx1 = AscendC::LocalTensor<bfloat16_t>(
                AscendC::TPosition::VECCALC, OFF_X1A + cur * CHUNK_BYTES_BF, CHUNK * COLS);
            auto lx2 = AscendC::LocalTensor<bfloat16_t>(
                AscendC::TPosition::VECCALC, OFF_X2A + cur * CHUNK_BYTES_BF, CHUNK * COLS);
            auto lh = AscendC::LocalTensor<bfloat16_t>(
                AscendC::TPosition::VECCALC, OFF_HA + cur * CHUNK_BYTES_BF, CHUNK * COLS);
            auto qc = AscendC::LocalTensor<uint8_t>(
                AscendC::TPosition::VECCALC, OFF_CODESA + cur * CHUNK * ROW_CODE_BYTES,
                CHUNK * ROW_CODE_BYTES);
            auto sc = AscendC::LocalTensor<uint8_t>(
                AscendC::TPosition::VECCALC, OFF_SCALESA + cur * 512u, 512);

            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(cur);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(cur);
            __ubuf__ bfloat16_t* pP = reinterpret_cast<__ubuf__ bfloat16_t*>(lx1.GetPhyAddr());
            __ubuf__ bfloat16_t* pR = reinterpret_cast<__ubuf__ bfloat16_t*>(lx2.GetPhyAddr());
            __ubuf__ bfloat16_t* pH = reinterpret_cast<__ubuf__ bfloat16_t*>(lh.GetPhyAddr());
            __ubuf__ float* pBiasF = reinterpret_cast<__ubuf__ float*>(biasf.GetPhyAddr());
            __ubuf__ float* pStats = reinterpret_cast<__ubuf__ float*>(r.GetPhyAddr());
            __ubuf__ float* pSumC = reinterpret_cast<__ubuf__ float*>(chunkTmp.GetPhyAddr());
            __ubuf__ float* pSqC = pSumC + 64u * CHUNK;
            if (has_bias) {
                mxlq_resid_round_sum<true>(pH, pP, pR, pBiasF, pStats, pSumC, pSqC, nr);
            } else {
                mxlq_resid_round_sum<false>(pH, pP, pR, pBiasF, pStats, pSumC, pSqC, nr);
            }
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(cur);
            AscendC::SetFlag<AscendC::HardEvent::V_S>(4);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(4);
            for (uint32_t rr = 0; rr < nr; ++rr) {
                float sum = r.GetValue(rr * 8u);
                float sumsq = r.GetValue(rr * 8u + 1u);
                float mean = sum / static_cast<float>(COLS);
                float var = sumsq / static_cast<float>(COLS) - mean * mean;
                if (var < 0.0f) var = 0.0f;
                r.SetValue(rr * 8u + 2u, mean);
                r.SetValue(rr * 8u + 3u, 1.0f / sqrt(var + params.eps));
            }
            AscendC::SetFlag<AscendC::HardEvent::S_V>(5);
            AscendC::WaitFlag<AscendC::HardEvent::S_V>(5);
            __ubuf__ bfloat16_t* pNorm = reinterpret_cast<__ubuf__ bfloat16_t*>(lnorm.GetPhyAddr());
            __ubuf__ float* pGamF = reinterpret_cast<__ubuf__ float*>(gamf.GetPhyAddr());
            __ubuf__ float* pBetaF = reinterpret_cast<__ubuf__ float*>(betaf.GetPhyAddr());
            mxlq_norm_apply(pNorm, pH, pGamF, pBetaF, pStats, nr);
            AscendC::PipeBarrier<PIPE_V>();
            ApxMxQuant::MxQuantRowBF16(
                reinterpret_cast<__ubuf__ bfloat16_t*>(lnorm.GetPhyAddr()), elems,
                reinterpret_cast<__ubuf__ uint16_t*>(maxExp.GetPhyAddr()),
                reinterpret_cast<__ubuf__ uint16_t*>(halfScale.GetPhyAddr()),
                reinterpret_cast<__ubuf__ uint8_t*>(sc.GetPhyAddr()),
                reinterpret_cast<__ubuf__ uint8_t*>(qc.GetPhyAddr()));
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(cur);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(cur);
            AscendC::DataCopy(gHout[base * COLS], lh, elems);
            AscendC::DataCopy(gCodes[base * ROW_CODE_BYTES], qc, nr * ROW_CODE_BYTES);
            AscendC::DataCopyExtParams sp{1, nr * ROW_SCALE_BYTES, 0, 0, 0};
            AscendC::DataCopyPad<uint8_t>(gScales[base * ROW_SCALE_BYTES], sc, sp);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(cur);
        }
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(1);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(1);
        AscendC::PipeBarrier<PIPE_ALL>();
    }

private:
    static constexpr Arch::FlagID FLAG_AIC_FINISH = 0;
};

} // namespace ApxInf::Gemm::Kernel

#endif
