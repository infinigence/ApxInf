// Fused BF16 PV GEMM + attention-output MXFP4 quant for the PI0.5 action MQA.
//
// Attention probs [400,1001] @ V [1001,256] is a tiny M=400, N=256, K=1001
// BF16 GEMM. The stock aclnnMm launch is followed by a separate
// aclnnDynamicMxQuant on the [50,2048] flattened output. This kernel computes
// the GEMM into float UB tiles (SPLIT_M, 8 rows per AIV), rounds them to BF16
// and quantizes each 256-column row into the packed [50,1024] E2M1 codes and
// [50,64] E8M0 scales consumed by the action output projection. The BF16
// attention output is also stored when `ptrAttnOut` is non-null.
#ifndef APXINF_ACTION_ATTENTION_PV_HPP
#define APXINF_ACTION_ATTENTION_PV_HPP

#include <type_traits>

#include "catlass/catlass.hpp"
#include "catlass/arch/resource.hpp"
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
class ActionAttnPvQuantTla {
public:
    using BlockMmad = BlockMmad_;
    using ArchTag = typename BlockMmad::ArchTag;
    using L1TileShape = typename BlockMmad::L1TileShape;
    using ElementA = typename BlockMmad::ElementA;
    using LayoutA = typename BlockMmad::LayoutA;
    using ElementB = typename BlockMmad::ElementB;
    using LayoutB = typename BlockMmad::LayoutB;
    using ElementC = typename BlockMmad::ElementC;
    using BlockScheduler = BlockScheduler_;

    static constexpr uint32_t L1_TILE_M = tla::get<0>(L1TileShape{});
    static constexpr uint32_t L1_TILE_N = tla::get<1>(L1TileShape{});
    static constexpr uint32_t L1_TILE_K = tla::get<2>(L1TileShape{});
    static constexpr uint32_t UB_HALF_M = L1_TILE_M / 2;
    static constexpr uint32_t ELEMS = UB_HALF_M * L1_TILE_N;
    static constexpr uint8_t AIC_SYNC_AIV_MODE = 4;
    static constexpr uint16_t AIV_FREE_FLAG = 6;
    static constexpr uint16_t AIC_READY_FLAG = 8;
    static constexpr uint16_t AIV1_OFFSET = 16;
    static constexpr uint32_t UB_FLOAT_BYTES = ELEMS * sizeof(float);
    static constexpr uint32_t UB_BF16_BYTES = ELEMS * sizeof(bfloat16_t);
    static constexpr uint32_t UB_CODES_BYTES = ELEMS / 2;
    static constexpr uint32_t UB_SCALES_BYTES = ELEMS / 32;
    static constexpr uint32_t UB_OFF_BF16 = UB_FLOAT_BYTES;
    static constexpr uint32_t UB_OFF_CODES = UB_OFF_BF16 + UB_BF16_BYTES;
    static constexpr uint32_t UB_OFF_SCALES = UB_OFF_CODES + UB_CODES_BYTES;
    static constexpr uint32_t UB_OFF_MAXEXP = UB_OFF_SCALES + UB_SCALES_BYTES;
    static constexpr uint32_t UB_OFF_HALF = UB_OFF_MAXEXP + UB_SCALES_BYTES * sizeof(uint16_t);
    static constexpr uint32_t UB_OFF_ALIGNED = UB_OFF_HALF + UB_SCALES_BYTES * sizeof(uint16_t);
    static constexpr uint32_t UB_ALIGNED_BYTES = UB_HALF_M * 32;

    struct Params {
        GemmCoord problemShape;
        GM_ADDR ptrA;
        LayoutA layoutA;
        GM_ADDR ptrB;
        LayoutB layoutB;
        GM_ADDR ptrAttnOut;
        GM_ADDR ptrCodes;
        GM_ADDR ptrScales;

        CATLASS_HOST_DEVICE Params() {}
        CATLASS_HOST_DEVICE Params(
            GemmCoord problemShape_, GM_ADDR ptrA_, LayoutA layoutA_, GM_ADDR ptrB_,
            LayoutB layoutB_, GM_ADDR ptrAttnOut_, GM_ADDR ptrCodes_, GM_ADDR ptrScales_)
            : problemShape(problemShape_), ptrA(ptrA_), layoutA(layoutA_), ptrB(ptrB_),
              layoutB(layoutB_), ptrAttnOut(ptrAttnOut_), ptrCodes(ptrCodes_), ptrScales(ptrScales_) {}
    };

    struct Arguments {
        GemmCoord problemShape;
        uint8_t* ptrA;
        LayoutA layoutA;
        uint8_t* ptrB;
        LayoutB layoutB;
        uint8_t* ptrAttnOut;
        uint8_t* ptrCodes;
        uint8_t* ptrScales;
    };

    static bool CanImplement(const Arguments&) { return true; }
    static size_t GetWorkspaceSize(const Arguments&) { return 0; }
    static Params ToUnderlyingArguments(const Arguments& args, uint8_t*)
    {
        return Params{args.problemShape, args.ptrA, args.layoutA, args.ptrB, args.layoutB,
                      args.ptrAttnOut, args.ptrCodes, args.ptrScales};
    }

    CATLASS_DEVICE ActionAttnPvQuantTla() {}
    CATLASS_DEVICE ~ActionAttnPvQuantTla() {}

    template <int32_t CORE_TYPE = g_coreType>
    CATLASS_DEVICE void operator()(Params const& params);

    template <>
    CATLASS_DEVICE void operator()<AscendC::AIC>(Params const& params)
    {
        BlockMmad blockMmad(resource);
        uint32_t coreIdx = AscendC::GetBlockIdx();
        uint32_t coreNum = AscendC::GetBlockNum();
        BlockScheduler scheduler(params.problemShape, MakeCoord(L1_TILE_M, L1_TILE_N));
        uint32_t coreLoops = scheduler.GetCoreLoops();

        AscendC::GlobalTensor<ElementA> gmA;
        gmA.SetGlobalBuffer((__gm__ ElementA*)params.ptrA);
        AscendC::GlobalTensor<ElementB> gmB;
        gmB.SetGlobalBuffer((__gm__ ElementB*)params.ptrB);
        auto tensorA = tla::MakeTensor(gmA, params.layoutA, Arch::PositionGM{});
        auto tensorB = tla::MakeTensor(gmB, params.layoutB, Arch::PositionGM{});

        AscendC::LocalTensor<float> resUb =
            AscendC::LocalTensor<float>(AscendC::TPosition::VECCALC, 0, ELEMS);
        for (uint32_t loopIdx = coreIdx; loopIdx < coreLoops; loopIdx += coreNum) {
            GemmCoord blockCoord = scheduler.GetBlockCoord(loopIdx);
            GemmCoord actual = scheduler.GetActualBlockShape(blockCoord);
            auto tensorBlockA = GetTile(
                tensorA, tla::MakeCoord(blockCoord.m() * L1_TILE_M, blockCoord.k() * L1_TILE_K),
                tla::MakeShape(actual.m(), actual.k()));
            auto tensorBlockB = GetTile(
                tensorB, tla::MakeCoord(blockCoord.k() * L1_TILE_K, blockCoord.n() * L1_TILE_N),
                tla::MakeShape(actual.k(), actual.n()));
            auto ubLayout = tla::MakeLayout(
                tla::MakeShape(actual.m(), actual.n()),
                tla::MakeStride(static_cast<int64_t>(actual.n()), tla::Int<1>{}));
            auto tensorBlockC = tla::MakeTensor(resUb, ubLayout, Arch::PositionUB{});
            AscendC::CrossCoreWaitFlag<AIC_SYNC_AIV_MODE, PIPE_FIX>(AIV_FREE_FLAG);
            AscendC::CrossCoreWaitFlag<AIC_SYNC_AIV_MODE, PIPE_FIX>(AIV_FREE_FLAG + AIV1_OFFSET);
            blockMmad(tensorBlockA, tensorBlockB, tensorBlockC, actual);
            AscendC::CrossCoreSetFlag<AIC_SYNC_AIV_MODE, PIPE_FIX>(AIC_READY_FLAG);
            AscendC::CrossCoreSetFlag<AIC_SYNC_AIV_MODE, PIPE_FIX>(AIC_READY_FLAG + AIV1_OFFSET);
        }
        AscendC::CrossCoreWaitFlag<AIC_SYNC_AIV_MODE, PIPE_FIX>(AIV_FREE_FLAG);
        AscendC::CrossCoreWaitFlag<AIC_SYNC_AIV_MODE, PIPE_FIX>(AIV_FREE_FLAG + AIV1_OFFSET);
        AscendC::PipeBarrier<PIPE_ALL>();
    }

    template <>
    CATLASS_DEVICE void operator()<AscendC::AIV>(Params const& params)
    {
        uint32_t aicoreIndex = AscendC::GetBlockIdx() / AscendC::GetTaskRation();
        uint32_t aicoreNum = AscendC::GetBlockNum();
        uint32_t subBlockIdx = AscendC::GetSubBlockIdx();
        uint16_t sub1 = subBlockIdx == 1 ? AIV1_OFFSET : 0;
        BlockScheduler scheduler(params.problemShape, MakeCoord(L1_TILE_M, L1_TILE_N));
        uint32_t coreLoops = scheduler.GetCoreLoops();
        uint32_t N = params.problemShape.n();

        auto resUb = AscendC::LocalTensor<float>(AscendC::TPosition::VECCALC, 0, ELEMS);
        auto bfUb = AscendC::LocalTensor<bfloat16_t>(AscendC::TPosition::VECCALC, UB_OFF_BF16, ELEMS);
        auto codesUb = AscendC::LocalTensor<uint8_t>(AscendC::TPosition::VECCALC, UB_OFF_CODES, UB_CODES_BYTES);
        auto scalesUb = AscendC::LocalTensor<uint8_t>(AscendC::TPosition::VECCALC, UB_OFF_SCALES, UB_SCALES_BYTES);
        auto alignedScalesUb = AscendC::LocalTensor<uint8_t>(
            AscendC::TPosition::VECCALC, UB_OFF_ALIGNED, UB_ALIGNED_BYTES);
        auto maxExpUb = AscendC::LocalTensor<uint16_t>(
            AscendC::TPosition::VECCALC, UB_OFF_MAXEXP, ELEMS / 32);
        auto halfScaleUb = AscendC::LocalTensor<uint16_t>(
            AscendC::TPosition::VECCALC, UB_OFF_HALF, ELEMS / 32);

        AscendC::GlobalTensor<bfloat16_t> gmAttn;
        AscendC::GlobalTensor<uint8_t> gmCodes, gmScales;
        bool writeAttn = params.ptrAttnOut != nullptr;
        if (writeAttn) {
            gmAttn.SetGlobalBuffer((__gm__ bfloat16_t*)params.ptrAttnOut);
        }
        gmCodes.SetGlobalBuffer((__gm__ uint8_t*)params.ptrCodes);
        gmScales.SetGlobalBuffer((__gm__ uint8_t*)params.ptrScales);

        AscendC::CrossCoreSetFlag<AIC_SYNC_AIV_MODE, PIPE_MTE3>(AIV_FREE_FLAG + sub1);
        for (uint32_t loopIdx = aicoreIndex; loopIdx < coreLoops; loopIdx += aicoreNum) {
            GemmCoord blockCoord = scheduler.GetBlockCoord(loopIdx);
            GemmCoord actual = scheduler.GetActualBlockShape(blockCoord);
            AscendC::CrossCoreWaitFlag<AIC_SYNC_AIV_MODE, PIPE_V>(AIC_READY_FLAG + sub1);
            uint32_t halfM = ::CeilDiv(actual.m(), AscendC::GetTaskRation());
            uint32_t localM = subBlockIdx == 1 ? actual.m() - halfM : halfM;
            uint32_t mOffset = subBlockIdx * halfM;
            if (localM == 0) {
                AscendC::CrossCoreSetFlag<AIC_SYNC_AIV_MODE, PIPE_MTE3>(AIV_FREE_FLAG + sub1);
                continue;
            }
            uint32_t globalRow = blockCoord.m() * L1_TILE_M + mOffset;
            uint32_t colOffset = blockCoord.n() * L1_TILE_N;
            uint32_t tileN = actual.n();
            uint32_t elems = localM * tileN;
            AscendC::Cast(bfUb, resUb, AscendC::RoundMode::CAST_RINT, elems);
            AscendC::PipeBarrier<PIPE_V>();
            ApxMxQuant::MxQuantRowBF16(
                reinterpret_cast<__ubuf__ bfloat16_t*>(bfUb.GetPhyAddr()), elems,
                reinterpret_cast<__ubuf__ uint16_t*>(maxExpUb.GetPhyAddr()),
                reinterpret_cast<__ubuf__ uint16_t*>(halfScaleUb.GetPhyAddr()),
                reinterpret_cast<__ubuf__ uint8_t*>(scalesUb.GetPhyAddr()),
                reinterpret_cast<__ubuf__ uint8_t*>(codesUb.GetPhyAddr()));
            TransMxScaleLayout(
                reinterpret_cast<__ubuf__ uint8_t*>(scalesUb.GetPhyAddr()),
                reinterpret_cast<__ubuf__ uint8_t*>(alignedScalesUb.GetPhyAddr()),
                static_cast<uint16_t>(localM), tileN / 32, tileN / 32);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
            if (writeAttn) {
                AscendC::DataCopyExtParams ap{
                    static_cast<uint16_t>(localM),
                    static_cast<uint32_t>(tileN * sizeof(bfloat16_t)),
                    0,
                    static_cast<int64_t>((N - tileN) * sizeof(bfloat16_t)),
                    0};
                AscendC::DataCopyPad(gmAttn[globalRow * N + colOffset], bfUb, ap);
            }
            AscendC::DataCopyExtParams cp{
                static_cast<uint16_t>(localM),
                static_cast<uint32_t>(tileN / 2),
                0,
                static_cast<int64_t>((N - tileN) / 2),
                0};
            AscendC::DataCopyPad(gmCodes[globalRow * (N / 2) + colOffset / 2], codesUb, cp);
            AscendC::DataCopyExtParams sp{
                static_cast<uint16_t>(localM),
                static_cast<uint32_t>(tileN / 32),
                0,
                static_cast<int64_t>((N - tileN) / 32),
                0};
            AscendC::DataCopyPad(gmScales[globalRow * (N / 32) + colOffset / 32], alignedScalesUb, sp);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(0);
            AscendC::CrossCoreSetFlag<AIC_SYNC_AIV_MODE, PIPE_MTE3>(AIV_FREE_FLAG + sub1);
        }
        AscendC::PipeBarrier<PIPE_ALL>();
    }

private:
    CATLASS_DEVICE void TransMxScaleLayout(
        __ubuf__ uint8_t* src, __ubuf__ uint8_t* dst, uint16_t mSize, uint32_t blockScaleN,
        uint32_t rowSrcStride)
    {
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
        __VEC_SCOPE__
        {
            using namespace AscendC::Reg;
            MaskReg mask;
            for (uint16_t mIdx = 0; mIdx < mSize; ++mIdx) {
                uint32_t elemNum = blockScaleN;
                mask = UpdateMask<uint8_t>(elemNum);
                RegTensor<uint8_t> vreg;
                UnalignReg u0;
                __ubuf__ uint8_t* rowSrc = src + mIdx * rowSrcStride;
                LoadUnAlignPre(u0, rowSrc);
                LoadUnAlign(vreg, u0, rowSrc);
                __ubuf__ uint8_t* rowDst = dst + mIdx * 32;
                StoreAlign<uint8_t, StoreDist::DIST_NORM_B8>(rowDst, vreg, mask);
            }
        }
#endif
    }

    Arch::Resource<ArchTag> resource;
};

} // namespace ApxInf::Gemm::Kernel
#endif
