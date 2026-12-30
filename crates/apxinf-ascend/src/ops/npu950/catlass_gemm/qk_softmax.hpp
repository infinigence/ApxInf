#ifndef APXINF_QK_SOFTMAX_HPP
#define APXINF_QK_SOFTMAX_HPP

#include <cstdint>
#include <tiling/tiling_api.h>
#include "catlass/catlass.hpp"
#include "catlass/arch/arch.hpp"
#include "catlass/arch/resource.hpp"
#include "catlass/arch/cross_core_sync.hpp"
#include "catlass/epilogue/tile/copy_gm_to_ub.hpp"
#include "catlass/epilogue/tile/copy_ub_to_gm.hpp"
#include "catlass/gemm_coord.hpp"
#include "catlass/layout/layout.hpp"
#include "tla/layout.hpp"

namespace ApxInf::Gemm::Kernel {

using namespace Catlass;

template <class MatmulKernel_, class LayoutTagA_, class LayoutTagB_, class LayoutTagC_>
class QkSoftmaxTla {
public:
    using MatmulKernel = MatmulKernel_;
    using ElementA = typename MatmulKernel::ElementA;
    using ElementB = typename MatmulKernel::ElementB;
    using ElementC = typename MatmulKernel::ElementC;
    using ArchTag = typename MatmulKernel::ArchTag;
    using LayoutTagA = LayoutTagA_;
    using LayoutTagB = LayoutTagB_;
    using LayoutTagC = LayoutTagC_;
    using LayoutC = decltype(tla::MakeLayout<ElementC, LayoutTagC>(1u, 1u));
    using TensorType = Catlass::Gemm::GemmType<ElementC, layout::RowMajor>;
    using CopyGmToUb = Catlass::Epilogue::Tile::CopyGm2Ub<ArchTag, TensorType>;
    using CopyUbToGm = Catlass::Epilogue::Tile::CopyUb2Gm<ArchTag, TensorType>;

    struct Arguments {
        uint32_t batch;
        GemmCoord problemShape;
        GM_ADDR ptrA;
        GM_ADDR ptrB;
        GM_ADDR ptrC;
    };
    struct Params {
        uint32_t batch;
        uint32_t m;
        uint32_t n;
        uint32_t k;
        uint32_t alignedN;
        uint32_t rowsPerTile;
        GM_ADDR ptrA;
        GM_ADDR ptrB;
        GM_ADDR ptrC;
    };
    static bool CanImplement(Arguments const& a) {
        return a.batch > 0 && a.problemShape.m() > 0 && a.problemShape.n() > 0 &&
               a.problemShape.k() > 0 && a.ptrA && a.ptrB && a.ptrC;
    }
    static size_t GetWorkspaceSize(Arguments const&) { return 0; }
    static Params ToUnderlyingArguments(Arguments const& a, uint8_t*) {
        uint32_t alignedN = ((a.problemShape.n() + 15u) / 16u) * 16u;
        return Params{a.batch, a.problemShape.m(), a.problemShape.n(), a.problemShape.k(),
                      alignedN, 8u, a.ptrA, a.ptrB, a.ptrC};
    }

    CATLASS_DEVICE QkSoftmaxTla() : aicDone(AIC_DONE_FLAG) {}

    CATLASS_DEVICE void operator()(Params const& params)
    {
        if ASCEND_IS_AIC {
            auto problemShape = GemmCoord{params.m, params.n, params.k};
            LayoutC layoutC = tla::MakeLayout<ElementC, LayoutTagC>(params.m, params.n);
            auto layoutA = tla::MakeLayout<ElementA, LayoutTagA>(params.m, params.k);
            auto layoutB = tla::MakeLayout<ElementB, LayoutTagB>(params.k, params.n);
            typename MatmulKernel::Params mp{
                params.batch, problemShape,
                params.ptrA, layoutA, static_cast<int64_t>(params.m) * params.k,
                params.ptrB, layoutB, static_cast<int64_t>(params.k) * params.n,
                params.ptrC, layoutC, static_cast<int64_t>(params.m) * params.n};
            MatmulKernel matmul;
            matmul.template operator()<AscendC::AIC>(mp);
            Arch::CrossCoreBarrier<0x0, PIPE_FIX>();
            Arch::CrossCoreSetFlag<0x2, PIPE_FIX>(aicDone);
        }
        if ASCEND_IS_AIV {
            Arch::CrossCoreWaitFlag<0x2, PIPE_MTE2>(aicDone);
            run_epilogue(params);
        }
        AscendC::PipeBarrier<PIPE_ALL>();
    }

private:
    CATLASS_DEVICE void run_epilogue(Params const& params)
    {
        constexpr uint32_t elementBytes = sizeof(ElementC);
        uint32_t alignedN = params.alignedN;
        uint32_t rowsPerTile = params.rowsPerTile;
        uint64_t totalRows = static_cast<uint64_t>(params.batch) * params.m;
        uint64_t tileCount = CeilDiv(totalRows, static_cast<uint64_t>(rowsPerTile));
        uint32_t vectorCoreIdx = AscendC::GetBlockIdx();
        uint32_t vectorCoreNum = AscendC::GetBlockNum() * AscendC::GetSubBlockNum();
        uint32_t tileElems = rowsPerTile * alignedN;
        uint32_t srcBytes = tileElems * elementBytes;
        uint32_t fBytes = tileElems * 4u;
        uint32_t offSrc = 0u;
        uint32_t offSrcF = offSrc + srcBytes;
        uint32_t offDstF = offSrcF + fBytes;
        uint32_t offDst = offDstF + fBytes;
        uint32_t offTmp = offDst + srcBytes;
        uint32_t tmpBytes = ArchTag::UB_SIZE - offTmp;
        auto srcLocal = resource.ubBuf.template GetBufferByByte<ElementC>(offSrc);
        auto srcF = resource.ubBuf.template GetBufferByByte<float>(offSrcF);
        auto dstF = resource.ubBuf.template GetBufferByByte<float>(offDstF);
        auto dstLocal = resource.ubBuf.template GetBufferByByte<ElementC>(offDst);
        auto tmpLocal = resource.ubBuf.template GetBufferByByte<uint8_t>(offTmp);
        srcLocal.SetSize(tileElems);
        srcF.SetSize(tileElems);
        dstF.SetSize(tileElems);
        dstLocal.SetSize(tileElems);
        tmpLocal.SetSize(tmpBytes);
        AscendC::tiling::SoftMaxTiling softmaxTiling{};
        GlobalTensor<ElementC> gm;
        gm.SetGlobalBuffer(reinterpret_cast<__gm__ ElementC*>(params.ptrC));
        CopyGmToUb copyGmToUb;
        CopyUbToGm copyUbToGm;
        for (uint64_t tileIdx = vectorCoreIdx; tileIdx < tileCount; tileIdx += vectorCoreNum) {
            uint64_t rowStart = tileIdx * rowsPerTile;
            uint32_t actualRows = static_cast<uint32_t>(
                AscendC::Std::min(static_cast<uint64_t>(rowsPerTile), totalRows - rowStart));
            uint64_t gmOffset = rowStart * static_cast<uint64_t>(params.n);
            layout::RowMajor gmLayout(actualRows, params.n, params.n);
            layout::RowMajor ubLayout(actualRows, params.n, alignedN);
            copyGmToUb(srcLocal, gm[gmOffset], ubLayout, gmLayout);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
            AscendC::Cast(srcF, srcLocal, AscendC::RoundMode::CAST_NONE, actualRows * alignedN);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::SoftMaxShapeInfo shapeInfo{actualRows, alignedN, actualRows, params.n};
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

    static constexpr Arch::FlagID AIC_DONE_FLAG = 0;
    Arch::CrossCoreFlag aicDone;
    Arch::Resource<ArchTag> resource;
};

} // namespace ApxInf::Gemm::Kernel

#endif
