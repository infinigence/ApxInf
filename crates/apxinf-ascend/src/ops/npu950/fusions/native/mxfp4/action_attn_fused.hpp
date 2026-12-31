#ifndef APXINF_ACTION_ATTN_FUSED_HPP
#define APXINF_ACTION_ATTN_FUSED_HPP

#include <cstdint>
#include <tiling/tiling_api.h>
#include "catlass/catlass.hpp"
#include "catlass/arch/arch.hpp"
#include "catlass/arch/resource.hpp"
#include "catlass/arch/cross_core_sync.hpp"
#include "catlass/coord.hpp"
#include "catlass/epilogue/tile/copy_gm_to_ub.hpp"
#include "catlass/epilogue/tile/copy_ub_to_gm.hpp"
#include "catlass/gemm_coord.hpp"
#include "catlass/layout/layout.hpp"
#include "tla/layout.hpp"
#include "kernel_operator.h"
#include "mx_quant_regbase.h"

namespace ApxInf::Gemm::Kernel {

using namespace Catlass;

template <class MatmulKernel_, class PvGmBlockMmad_, class BlockScheduler_>
class ActionAttnFusedTla {
public:
    using MatmulKernel = MatmulKernel_;
    using PvGmBlockMmad = PvGmBlockMmad_;
    using ArchTag = typename MatmulKernel::ArchTag;
    using QkElementA = typename MatmulKernel::ElementA;
    using QkElementB = typename MatmulKernel::ElementB;
    using QkElementC = typename MatmulKernel::ElementC;
    using QkTensorType = Catlass::Gemm::GemmType<QkElementC, layout::RowMajor>;
    using CopyGmToUb = Catlass::Epilogue::Tile::CopyGm2Ub<ArchTag, QkTensorType>;
    using CopyUbToGm = Catlass::Epilogue::Tile::CopyUb2Gm<ArchTag, QkTensorType>;
    using PvElementA = typename PvGmBlockMmad::ElementA;
    using PvElementB = typename PvGmBlockMmad::ElementB;
    using PvElementC = typename PvGmBlockMmad::ElementC;
    static constexpr uint32_t PV_TILE_M = 64u;
    static constexpr uint32_t PV_TILE_N = 128u;
    static constexpr uint32_t PV_TILES_M = 7u;
    static constexpr uint32_t PV_TILES_N = 2u;
    static constexpr uint32_t PV_SPLITS = 2u;
    static constexpr uint32_t PV_TASKS = PV_TILES_M * PV_TILES_N * PV_SPLITS;
    static constexpr uint32_t PV_K_SPLIT = 501u;

    struct Arguments {
        GM_ADDR q;
        GM_ADDR k;
        GM_ADDR probs;
        GM_ADDR v;
        GM_ADDR attnOut;
        GM_ADDR codes;
        GM_ADDR scales;
        GM_ADDR partial;
    };
    struct Params {
        GM_ADDR q;
        GM_ADDR k;
        GM_ADDR probs;
        GM_ADDR v;
        GM_ADDR attnOut;
        GM_ADDR codes;
        GM_ADDR scales;
        GM_ADDR partial;
    };
    static bool CanImplement(Arguments const& a) {
        return a.q && a.k && a.probs && a.v && a.codes && a.scales && a.partial;
    }
    static size_t GetWorkspaceSize(Arguments const&) { return 0; }
    static Params ToUnderlyingArguments(Arguments const& a, uint8_t*) {
        return Params{a.q, a.k, a.probs, a.v, a.attnOut, a.codes, a.scales, a.partial};
    }

    CATLASS_DEVICE ActionAttnFusedTla() : qkDone(QK_DONE_FLAG), probsDone(PROBS_DONE_FLAG), pvDone(PV_DONE_FLAG) {}

    CATLASS_DEVICE void operator()(Params const& params)
    {
        if ASCEND_IS_AIC {
            run_qk_aic(params);
            Arch::CrossCoreBarrier<0x0, PIPE_FIX>();
            Arch::CrossCoreSetFlag<0x2, PIPE_FIX>(qkDone);
            Arch::CrossCoreWaitFlag<0x2, PIPE_MTE2>(probsDone);
            run_pv_split_aic(params);
            Arch::CrossCoreBarrier<0x0, PIPE_FIX>();
            Arch::CrossCoreSetFlag<0x2, PIPE_FIX>(pvDone);
        }
        if ASCEND_IS_AIV {
            Arch::CrossCoreWaitFlag<0x2, PIPE_MTE2>(qkDone);
            run_qk_epilogue(params);
            Arch::CrossCoreBarrier<0x0, PIPE_MTE3>();
            Arch::CrossCoreSetFlag<0x2, PIPE_MTE3>(probsDone);
            Arch::CrossCoreWaitFlag<0x2, PIPE_MTE2>(pvDone);
            run_pv_reduce_epilogue(params);
        }
        AscendC::PipeBarrier<PIPE_ALL>();
    }

private:
    CATLASS_DEVICE void run_qk_aic(Params const& params)
    {
        auto problemShape = GemmCoord{400u, 1001u, 256u};
        auto layoutC = tla::MakeLayout<QkElementC, layout::RowMajor>(400u, 1001u);
        auto layoutA = tla::MakeLayout<QkElementA, layout::RowMajor>(400u, 256u);
        auto layoutB = tla::MakeLayout<QkElementB, layout::ColumnMajor>(256u, 1001u);
        typename MatmulKernel::Params mp{
            1u, problemShape,
            params.q, layoutA, static_cast<int64_t>(400u) * 256u,
            params.k, layoutB, static_cast<int64_t>(256u) * 1001u,
            params.probs, layoutC, static_cast<int64_t>(400u) * 1001u};
        MatmulKernel matmul;
        matmul.template operator()<AscendC::AIC>(mp);
    }

    CATLASS_DEVICE void run_qk_epilogue(Params const& params)
    {
        constexpr uint32_t elementBytes = sizeof(QkElementC);
        constexpr uint32_t alignedN = 1008u;
        constexpr uint32_t rowsPerTile = 8u;
        constexpr uint64_t totalRows = 400u;
        constexpr uint64_t tileCount = (totalRows + rowsPerTile - 1u) / rowsPerTile;
        uint32_t vectorCoreIdx = AscendC::GetBlockIdx();
        uint32_t vectorCoreNum = AscendC::GetBlockNum() * AscendC::GetSubBlockNum();
        constexpr uint32_t tileElems = rowsPerTile * alignedN;
        constexpr uint32_t srcBytes = tileElems * elementBytes;
        constexpr uint32_t fBytes = tileElems * 4u;
        constexpr uint32_t offSrc = 0u;
        constexpr uint32_t offSrcF = offSrc + srcBytes;
        constexpr uint32_t offDstF = offSrcF + fBytes;
        constexpr uint32_t offDst = offDstF + fBytes;
        constexpr uint32_t offTmp = offDst + srcBytes;
        constexpr uint32_t tmpBytes = ArchTag::UB_SIZE - offTmp;
        auto srcLocal = resource.ubBuf.template GetBufferByByte<QkElementC>(offSrc);
        auto srcF = resource.ubBuf.template GetBufferByByte<float>(offSrcF);
        auto dstF = resource.ubBuf.template GetBufferByByte<float>(offDstF);
        auto dstLocal = resource.ubBuf.template GetBufferByByte<QkElementC>(offDst);
        auto tmpLocal = resource.ubBuf.template GetBufferByByte<uint8_t>(offTmp);
        srcLocal.SetSize(tileElems);
        srcF.SetSize(tileElems);
        dstF.SetSize(tileElems);
        dstLocal.SetSize(tileElems);
        tmpLocal.SetSize(tmpBytes);
        AscendC::tiling::SoftMaxTiling softmaxTiling{};
        AscendC::GlobalTensor<QkElementC> gm;
        gm.SetGlobalBuffer(reinterpret_cast<__gm__ QkElementC*>(params.probs));
        CopyGmToUb copyGmToUb;
        CopyUbToGm copyUbToGm;
        for (uint64_t tileIdx = vectorCoreIdx; tileIdx < tileCount; tileIdx += vectorCoreNum) {
            uint64_t rowStart = tileIdx * rowsPerTile;
            uint32_t actualRows = static_cast<uint32_t>(
                AscendC::Std::min(static_cast<uint64_t>(rowsPerTile), totalRows - rowStart));
            uint64_t gmOffset = rowStart * 1001u;
            layout::RowMajor gmLayout(actualRows, 1001u, 1001u);
            layout::RowMajor ubLayout(actualRows, 1001u, alignedN);
            copyGmToUb(srcLocal, gm[gmOffset], ubLayout, gmLayout);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
            AscendC::Cast(srcF, srcLocal, AscendC::RoundMode::CAST_NONE, actualRows * alignedN);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::SoftMaxShapeInfo shapeInfo{actualRows, alignedN, actualRows, 1001u};
            AscendC::SoftMax<float>(dstF, srcF, tmpLocal, softmaxTiling, shapeInfo);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(dstLocal, dstF, AscendC::RoundMode::CAST_RINT, actualRows * alignedN);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(0);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(1);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(1);
            copyUbToGm(gm[gmOffset], dstLocal, gmLayout, ubLayout);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(1);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(1);
        }
    }

    CATLASS_DEVICE void run_pv_split_aic(Params const& params)
    {
        PvGmBlockMmad blockMmad(resource);
        uint32_t coreIdx = AscendC::GetBlockIdx();
        uint32_t coreNum = AscendC::GetBlockNum();
        AscendC::GlobalTensor<PvElementA> gmA;
        gmA.SetGlobalBuffer((__gm__ PvElementA*)params.probs);
        AscendC::GlobalTensor<PvElementB> gmB;
        gmB.SetGlobalBuffer((__gm__ PvElementB*)params.v);
        AscendC::GlobalTensor<PvElementC> gmC;
        gmC.SetGlobalBuffer((__gm__ PvElementC*)params.partial);
        auto layoutA = tla::MakeLayout<PvElementA, layout::RowMajor>(400u, 1001u);
        auto layoutB = tla::MakeLayout<PvElementB, layout::RowMajor>(1001u, 256u);
        auto layoutC = tla::MakeLayout<PvElementC, layout::RowMajor>(400u * PV_SPLITS, 256u);
        auto tensorA = tla::MakeTensor(gmA, layoutA, Arch::PositionGM{});
        auto tensorB = tla::MakeTensor(gmB, layoutB, Arch::PositionGM{});
        auto tensorC = tla::MakeTensor(gmC, layoutC, Arch::PositionGM{});
        for (uint32_t task = coreIdx; task < PV_TASKS; task += coreNum) {
            uint32_t mTile = task % PV_TILES_M;
            uint32_t rem = task / PV_TILES_M;
            uint32_t nTile = rem % PV_TILES_N;
            uint32_t split = rem / PV_TILES_N;
            uint32_t kStart = split * PV_K_SPLIT;
            uint32_t kEnd = (split + 1u == PV_SPLITS) ? 1001u : (kStart + PV_K_SPLIT);
            if (kStart >= 1001u) continue;
            uint32_t kLen = kEnd - kStart;
            uint32_t mStart = mTile * PV_TILE_M;
            uint32_t nStart = nTile * PV_TILE_N;
            uint32_t mValid = (mStart + PV_TILE_M <= 400u) ? PV_TILE_M : (400u - mStart);
            auto tA = GetTile(tensorA, tla::MakeCoord(mStart, kStart),
                              tla::MakeShape(mValid, kLen));
            auto tB = GetTile(tensorB, tla::MakeCoord(kStart, nStart),
                              tla::MakeShape(kLen, PV_TILE_N));
            auto tC = GetTile(tensorC, tla::MakeCoord(mStart + split * 400u, nStart),
                              tla::MakeShape(mValid, PV_TILE_N));
            blockMmad(tA, tB, tC, GemmCoord{mValid, PV_TILE_N, kLen});
        }
    }

    CATLASS_DEVICE void run_pv_reduce_epilogue(Params const& params)
    {
        constexpr uint32_t rowsPerTile = 8u;
        constexpr uint32_t totalRows = 400u;
        constexpr uint32_t N = 256u;
        constexpr uint32_t tileCount = 50u;
        constexpr uint32_t maxElems = rowsPerTile * N;
        constexpr uint32_t offPa = 0u;
        constexpr uint32_t offBf = offPa + PV_SPLITS * maxElems * sizeof(float);
        constexpr uint32_t offCodes = offBf + maxElems * sizeof(bfloat16_t);
        constexpr uint32_t offScales = offCodes + maxElems / 2u;
        constexpr uint32_t offAligned = offScales + maxElems / 32u + 64u;
        constexpr uint32_t offMaxExp = offAligned + rowsPerTile * 32u;
        constexpr uint32_t offHalf = offMaxExp + maxElems / 32u * sizeof(uint16_t) + 64u;
        auto paUb = resource.ubBuf.template GetBufferByByte<float>(offPa);
        auto bfUb = resource.ubBuf.template GetBufferByByte<bfloat16_t>(offBf);
        auto codesUb = resource.ubBuf.template GetBufferByByte<uint8_t>(offCodes);
        auto scalesUb = resource.ubBuf.template GetBufferByByte<uint8_t>(offScales);
        auto alignedUb = resource.ubBuf.template GetBufferByByte<uint8_t>(offAligned);
        auto maxExpUb = resource.ubBuf.template GetBufferByByte<uint16_t>(offMaxExp);
        auto halfScaleUb = resource.ubBuf.template GetBufferByByte<uint16_t>(offHalf);
        paUb.SetSize(PV_SPLITS * maxElems);
        bfUb.SetSize(maxElems); codesUb.SetSize(maxElems / 2u);
        scalesUb.SetSize(maxElems / 32u + 64u);
        alignedUb.SetSize(rowsPerTile * 32u);
        maxExpUb.SetSize(maxElems / 32u + 32u);
        halfScaleUb.SetSize(maxElems / 32u + 32u);
        uint32_t vectorCoreIdx = AscendC::GetBlockIdx();
        uint32_t vectorCoreNum = AscendC::GetBlockNum() * AscendC::GetSubBlockNum();
        AscendC::GlobalTensor<float> gmPartial;
        gmPartial.SetGlobalBuffer((__gm__ float*)params.partial);
        AscendC::GlobalTensor<uint8_t> gmCodes, gmScales;
        gmCodes.SetGlobalBuffer((__gm__ uint8_t*)params.codes);
        gmScales.SetGlobalBuffer((__gm__ uint8_t*)params.scales);
        for (uint64_t tileIdx = vectorCoreIdx; tileIdx < tileCount; tileIdx += vectorCoreNum) {
            uint64_t rowStart = tileIdx * rowsPerTile;
            uint32_t actualRows = static_cast<uint32_t>(
                AscendC::Std::min(static_cast<uint64_t>(rowsPerTile), (uint64_t)totalRows - rowStart));
            uint32_t elems = actualRows * N;
            for (uint32_t s = 0; s < PV_SPLITS; ++s) {
                AscendC::DataCopy(paUb[s * maxElems],
                    gmPartial[(s * 400u + rowStart) * N], elems);
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
            for (uint32_t s = 1; s < PV_SPLITS; ++s) {
                AscendC::Add(paUb, paUb, paUb[s * maxElems], elems);
                AscendC::PipeBarrier<PIPE_V>();
            }
            AscendC::Cast(bfUb, paUb, AscendC::RoundMode::CAST_RINT, elems);
            AscendC::PipeBarrier<PIPE_V>();
            ApxMxQuant::MxQuantRowBF16(
                reinterpret_cast<__ubuf__ bfloat16_t*>(bfUb.GetPhyAddr()), elems,
                reinterpret_cast<__ubuf__ uint16_t*>(maxExpUb.GetPhyAddr()),
                reinterpret_cast<__ubuf__ uint16_t*>(halfScaleUb.GetPhyAddr()),
                reinterpret_cast<__ubuf__ uint8_t*>(scalesUb.GetPhyAddr()),
                reinterpret_cast<__ubuf__ uint8_t*>(codesUb.GetPhyAddr()));
            TransMxScaleLayout(
                reinterpret_cast<__ubuf__ uint8_t*>(scalesUb.GetPhyAddr()),
                reinterpret_cast<__ubuf__ uint8_t*>(alignedUb.GetPhyAddr()),
                static_cast<uint16_t>(actualRows), N / 32u, N / 32u);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
            AscendC::DataCopy(gmCodes[rowStart * (N / 2u)], codesUb, elems / 2u);
            AscendC::DataCopyExtParams sp{
                static_cast<uint16_t>(actualRows), N / 32u, 0, 0, 0};
            AscendC::DataCopyPad(gmScales[rowStart * (N / 32u)], alignedUb, sp);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(0);
        }
    }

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

    static constexpr Arch::FlagID QK_DONE_FLAG = 0;
    static constexpr Arch::FlagID PROBS_DONE_FLAG = 2;
    static constexpr Arch::FlagID PV_DONE_FLAG = 4;
    Arch::CrossCoreFlag qkDone;
    Arch::CrossCoreFlag probsDone;
    Arch::CrossCoreFlag pvDone;
    Arch::Resource<ArchTag> resource;
};

} // namespace ApxInf::Gemm::Kernel

#endif
