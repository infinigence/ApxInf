//! Basic BF16 GEMM with fused bias for the PI0.5 action-expert gate/up
//! projection ([50,1024] @ [1024,8192]).  Catlass is faster than the vendor
//! fused matmul on this weight-bandwidth-bound ascent-950 shape.

#ifndef K_MAX_SHAPE_DIM
#define K_MAX_SHAPE_DIM 0
#endif

#include "catlass/gemm/kernel/basic_matmul_tla.hpp"

#include "dual_gelu_epilogue.hpp"
#include "dual_matmul_gelu_tla.hpp"
#include "vision_qkv_split_matmul_tla.hpp"
#include "mx_geglu_quant_matmul.hpp"
#include "action_attention_pv.hpp"
#include "mx_gemm_norm_quant.hpp"
#include "mx_gemm_add_rmsnorm_quant.hpp"
#include "mx_gemm_action_gateup_geglu.hpp"
#include "mx_gemm_layernorm_quant.hpp"
#include "mx_gemm_gelu_quant.hpp"
#include "language_qkv_mx_split_rope.hpp"
#include "vision_qkv_mx_split.hpp"
#include "catlass/gemm/kernel/mx_matmul_tla.hpp"
#include "catlass/gemm/kernel/batched_matmul_tla.hpp"
#include "qk_softmax.hpp"
#include "action_attn_fused.hpp"
#include "action_qkv_mx_split_rope.hpp"

#include "catlass/gemm/block/block_mmad_dual_shared_a.h"
#include "splitk_matmul_mul.hpp"

#include "catlass/arch/arch.hpp"
#include "catlass/catlass.hpp"
#include "catlass/gemm/block/block_mmad.hpp"
#include "catlass/gemm/block/block_swizzle.hpp"
#include "catlass/gemm/device/device_gemm.hpp"
#include "catlass/gemm/dispatch_policy.hpp"
#include "catlass/gemm/gemm_type.hpp"
#include "catlass/layout/layout.hpp"
#include "catlass/status.hpp"
#include "tla/layout.hpp"

#include <acl/acl.h>
#include <platform/platform_ascendc.h>

#include <mutex>
#include <type_traits>

using namespace Catlass;
using namespace tla;

namespace apxinf_vision_post {

using ArchTag = Arch::Ascend950;
using EA = float4_e2m1x2_t;
using EB = float4_e2m1x2_t;
using ES = float8_e8m0_t;
using LayoutSA = decltype(tla::MakeMxScaleLayout<ES, layout::RowMajor, false>(1u, 1u));
using LayoutSB = decltype(tla::MakeMxScaleLayout<ES, layout::ColumnMajor, true>(1u, 1u));
using Policy = Gemm::MmadMx<ArchTag, true, 4, 1, false, 2, 2, 2, 2>;
using Policy4 = Gemm::MmadMx<ArchTag, true, 4, 1, false, 2, 2, 2, 2>;
using PolicyGelu = Gemm::MmadMx<ArchTag, true, 4, 1, false, 2, 2, 2, 2>;

template <class L1T, class L0T, class BType>
using LnKernelOf = ApxInf::Gemm::Kernel::MxGemmLayerNormQuantTla<
    Gemm::Block::BlockMmadTla<
        Policy, L1T, L0T, EA, EB, bfloat16_t, BType,
        Gemm::Tile::PackedMxTileCopyTla<
            ArchTag, EA, layout::RowMajor, EB, layout::ColumnMajor,
            ES, LayoutSA, ES, LayoutSB, bfloat16_t, layout::RowMajor, BType>>,
    Gemm::Block::GemmIdentityBlockSwizzle<3, 0>>;
using Fc2Kernel = LnKernelOf<
    Shape<Int<256>, Int<128>, Int<1024>>, Shape<Int<256>, Int<128>, Int<256>>, float>;
using OutKernel = LnKernelOf<
    Shape<Int<256>, Int<128>, Int<512>>, Shape<Int<256>, Int<128>, Int<256>>, void>;

using Fc1L1T = Shape<Int<256>, Int<128>, Int<512>>;
using Fc1L0T = Shape<Int<256>, Int<128>, Int<256>>;
using Fc1Kernel = ApxInf::Gemm::Kernel::MxGemmGeluQuantTla<
    Gemm::Block::BlockMmadTla<
        PolicyGelu, Fc1L1T, Fc1L0T, EA, EB, float, float,
        Gemm::Tile::PackedMxTileCopyTlaToUB<
            ArchTag, EA, layout::RowMajor, EB, layout::ColumnMajor,
            ES, LayoutSA, ES, LayoutSB, float, layout::RowMajor, float,
            Gemm::Tile::CopyL0CToUBMode::SPLIT_M>>,
    Gemm::Block::GemmIdentityBlockSwizzle<3, 0>>;

} // namespace apxinf_vision_post

__aicore__ inline void vit_post_layer_boundary()
{
    constexpr uint8_t MODE = 4;
    constexpr uint16_t AIV_DONE = 10;
    if ASCEND_IS_AIC {
        AscendC::CrossCoreWaitFlag<MODE, PIPE_S>(AIV_DONE);
        AscendC::CrossCoreWaitFlag<MODE, PIPE_S>(AIV_DONE + 16);
    }
    if ASCEND_IS_AIV {
        Catlass::Arch::CrossCoreBarrier<0x0, PIPE_MTE3>();
        uint16_t subOff = AscendC::GetSubBlockIdx() == 1 ? 16 : 0;
        AscendC::CrossCoreSetFlag<MODE, PIPE_MTE3>(AIV_DONE + subOff);
    }
}

__aicore__ inline void vit_post_trans_scales(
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

__aicore__ inline void vit_post_quant_stage_aiv(
    GM_ADDR x, GM_ADDR codes, GM_ADDR scales)
{
    using ArchTag = Arch::Ascend950;
    constexpr uint32_t rows = 768u;
    constexpr uint32_t cols = 1152u;
    constexpr uint32_t padCols = 1280u;
    constexpr uint32_t rowCodeBytes = cols / 2u;
    constexpr uint32_t rowScaleBytes = cols / 32u;
    constexpr uint32_t codeRowStride = padCols / 2u;
    constexpr uint32_t scaleRowStride = padCols / 32u;
    constexpr uint32_t scaleDstStride = 64u;
    constexpr uint32_t CHUNK = 16u;
    uint32_t aivNum = AscendC::GetBlockNum() * AscendC::GetSubBlockNum();
    uint32_t aivId = AscendC::GetBlockIdx();
    uint32_t baseRows = rows / aivNum;
    uint32_t remRows = rows % aivNum;
    uint32_t rowStart = aivId * baseRows + (aivId < remRows ? aivId : remRows);
    uint32_t myRows = baseRows + (aivId < remRows ? 1u : 0u);
    if (myRows == 0u) return;
    uint32_t rowEnd = rowStart + myRows;

    Arch::Resource<ArchTag> resource;
    constexpr uint32_t OFF_A = 0u;
    constexpr uint32_t OFF_CODES = OFF_A + CHUNK * padCols * sizeof(bfloat16_t);
    constexpr uint32_t OFF_SCALES = OFF_CODES + CHUNK * codeRowStride;
    constexpr uint32_t OFF_MAX = OFF_SCALES + CHUNK * scaleRowStride;
    constexpr uint32_t OFF_HALF = OFF_MAX + 2048u;
    constexpr uint32_t OFF_SB = OFF_HALF + 2048u;
    auto aBf = resource.ubBuf.template GetBufferByByte<bfloat16_t>(OFF_A);
    auto qCodes = resource.ubBuf.template GetBufferByByte<uint8_t>(OFF_CODES);
    auto qScales = resource.ubBuf.template GetBufferByByte<uint8_t>(OFF_SCALES);
    auto maxExp = resource.ubBuf.template GetBufferByByte<uint16_t>(OFF_MAX);
    auto halfScale = resource.ubBuf.template GetBufferByByte<uint16_t>(OFF_HALF);
    auto sb = resource.ubBuf.template GetBufferByByte<uint8_t>(OFF_SB);

    AscendC::GlobalTensor<bfloat16_t> gx;
    AscendC::GlobalTensor<uint8_t> gc, gs;
    gx.SetGlobalBuffer((__gm__ bfloat16_t*)x);
    gc.SetGlobalBuffer((__gm__ uint8_t*)codes);
    gs.SetGlobalBuffer((__gm__ uint8_t*)scales);
    for (uint32_t base = rowStart; base < rowEnd; base += CHUNK) {
        uint32_t nr = rowEnd - base;
        if (nr > CHUNK) nr = CHUNK;
        for (uint32_t r = 0; r < nr; ++r) {
            AscendC::DataCopy(aBf[r * padCols], gx[(base + r) * cols], cols);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
        for (uint32_t r = 0; r < nr; ++r) {
            auto tail = aBf[r * padCols + cols].template ReinterpretCast<uint16_t>();
            AscendC::Duplicate(tail, static_cast<uint16_t>(0), padCols - cols);
        }
        AscendC::PipeBarrier<PIPE_V>();
        uint32_t elems = nr * padCols;
        ApxMxQuant::MxQuantRowBF16(
            reinterpret_cast<__ubuf__ bfloat16_t*>(aBf.GetPhyAddr()), elems,
            reinterpret_cast<__ubuf__ uint16_t*>(maxExp.GetPhyAddr()),
            reinterpret_cast<__ubuf__ uint16_t*>(halfScale.GetPhyAddr()),
            reinterpret_cast<__ubuf__ uint8_t*>(qScales.GetPhyAddr()),
            reinterpret_cast<__ubuf__ uint8_t*>(qCodes.GetPhyAddr()));
        vit_post_trans_scales(
            reinterpret_cast<__ubuf__ uint8_t*>(qScales.GetPhyAddr()),
            reinterpret_cast<__ubuf__ uint8_t*>(sb.GetPhyAddr()),
            static_cast<uint16_t>(nr), rowScaleBytes, scaleRowStride, scaleDstStride);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(1);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(1);
        constexpr uint32_t srcGapBlocks = (codeRowStride - rowCodeBytes) / 32u;
        AscendC::DataCopyPad(gc[base * rowCodeBytes], qCodes,
            AscendC::DataCopyExtParams{
                static_cast<uint16_t>(nr), rowCodeBytes,
                static_cast<int64_t>(srcGapBlocks), 0, 0});
        AscendC::DataCopyPad<uint8_t>(gs[base * rowScaleBytes], sb,
            AscendC::DataCopyExtParams{
                static_cast<uint16_t>(nr), rowScaleBytes, 0, 0, 0});
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(3);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(3);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(2);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(2);
    }
}

struct VisionLayerPostFusedParams {
    GM_ADDR attention;
    GM_ADDR residual;
    GM_ADDR attnCodes;
    GM_ADDR attnScales;
    GM_ADDR outB;
    GM_ADDR outBs;
    GM_ADDR outPbias;
    GM_ADDR norm2Gamma;
    GM_ADDR norm2Beta;
    GM_ADDR hidden1;
    GM_ADDR fc1InCodes;
    GM_ADDR fc1InScales;
    GM_ADDR fc1B;
    GM_ADDR fc1Bs;
    GM_ADDR fc1Bias;
    GM_ADDR fc1OutCodes;
    GM_ADDR fc1OutScales;
    GM_ADDR fc2B;
    GM_ADDR fc2Bs;
    GM_ADDR fc2Bias;
    GM_ADDR nextGamma;
    GM_ADDR nextBeta;
    GM_ADDR hidden2;
    GM_ADDR nextOutCodes;
    GM_ADDR nextOutScales;
    float eps;
};

extern "C" __global__ __aicore__ void vit_layer_post_fused(
    VisionLayerPostFusedParams p)
{
    using namespace apxinf_vision_post;
    using ArchTag = Arch::Ascend950;

    if ASCEND_IS_AIV {
        vit_post_quant_stage_aiv(p.attention, p.attnCodes, p.attnScales);
    }
    vit_post_layer_boundary();

    {
        using Kernel = apxinf_vision_post::OutKernel;
        typename Kernel::Params sp{};
        sp.problemShape = GemmCoord{768u, 1152u, 1152u};
        sp.ptrA = p.attnCodes;
        sp.layoutA = MakeLayout<EA, layout::RowMajor>(768u, 1152u);
        sp.ptrB = p.outB;
        sp.layoutB = MakeLayout<EB, layout::ColumnMajor>(1152u, 1152u);
        sp.ptrMxScaleA = p.attnScales;
        sp.layoutMxScaleA = MakeMxScaleLayout<ES, layout::RowMajor, false>(768u, 36u);
        sp.ptrMxScaleB = p.outBs;
        sp.layoutMxScaleB = MakeMxScaleLayout<ES, layout::ColumnMajor, true>(36u, 1152u);
        sp.ptrBias = nullptr;
        sp.ptrResidual = p.residual;
        sp.ptrPbias = p.outPbias;
        sp.ptrGamma = p.norm2Gamma;
        sp.ptrBeta = p.norm2Beta;
        sp.ptrHiddenOut = p.hidden1;
        sp.ptrCodes = p.fc1InCodes;
        sp.ptrScales = p.fc1InScales;
        sp.eps = p.eps;
        Kernel op;
        op(sp);
    }
    vit_post_layer_boundary();

    {
        using Kernel = apxinf_vision_post::Fc1Kernel;
        typename Kernel::Params sp{};
        sp.problemShape = GemmCoord{768u, 4304u, 1152u};
        sp.ptrA = p.fc1InCodes;
        sp.layoutA = MakeLayout<EA, layout::RowMajor>(768u, 1152u);
        sp.ptrB = p.fc1B;
        sp.layoutB = MakeLayout<EB, layout::ColumnMajor>(1152u, 4304u);
        sp.ptrMxScaleA = p.fc1InScales;
        sp.layoutMxScaleA = MakeMxScaleLayout<ES, layout::RowMajor, false>(768u, 36u);
        sp.ptrMxScaleB = p.fc1Bs;
        sp.layoutMxScaleB = MakeMxScaleLayout<ES, layout::ColumnMajor, true>(36u, 4304u);
        sp.ptrBias = p.fc1Bias;
        sp.ptrCodes = p.fc1OutCodes;
        sp.ptrScales = p.fc1OutScales;
        Kernel op;
        op(sp);
    }
    vit_post_layer_boundary();

    {
        using Kernel = apxinf_vision_post::Fc2Kernel;
        typename Kernel::Params sp{};
        sp.problemShape = GemmCoord{768u, 1152u, 4352u};
        sp.ptrA = p.fc1OutCodes;
        sp.layoutA = MakeLayout<EA, layout::RowMajor>(768u, 4352u);
        sp.ptrB = p.fc2B;
        sp.layoutB = MakeLayout<EB, layout::ColumnMajor>(4352u, 1152u);
        sp.ptrMxScaleA = p.fc1OutScales;
        sp.layoutMxScaleA = MakeMxScaleLayout<ES, layout::RowMajor, false>(768u, 136u);
        sp.ptrMxScaleB = p.fc2Bs;
        sp.layoutMxScaleB = MakeMxScaleLayout<ES, layout::ColumnMajor, true>(136u, 1152u);
        sp.ptrBias = p.fc2Bias;
        sp.ptrResidual = p.hidden1;
        sp.ptrPbias = nullptr;
        sp.ptrGamma = p.nextGamma;
        sp.ptrBeta = p.nextBeta;
        sp.ptrHiddenOut = p.hidden2;
        sp.ptrCodes = p.nextOutCodes;
        sp.ptrScales = p.nextOutScales;
        sp.eps = p.eps;
        Kernel op;
        op(sp);
    }
    AscendC::PipeBarrier<PIPE_ALL>();
}

extern "C" int launch_vision_layer_post_fused(void* stream, const void* hostArgs)
{
    if (stream == nullptr || hostArgs == nullptr) return 1;
    auto const* a = reinterpret_cast<const VisionLayerPostFusedParams*>(hostArgs);
    if (a->attention == nullptr || a->residual == nullptr || a->attnCodes == nullptr ||
        a->attnScales == nullptr || a->outB == nullptr || a->outBs == nullptr ||
        a->norm2Gamma == nullptr || a->norm2Beta == nullptr || a->hidden1 == nullptr ||
        a->fc1InCodes == nullptr || a->fc1InScales == nullptr || a->fc1B == nullptr ||
        a->fc1Bs == nullptr || a->fc1Bias == nullptr || a->fc1OutCodes == nullptr ||
        a->fc1OutScales == nullptr || a->fc2B == nullptr || a->fc2Bs == nullptr ||
        a->fc2Bias == nullptr || a->nextGamma == nullptr || a->nextBeta == nullptr ||
        a->hidden2 == nullptr || a->nextOutCodes == nullptr ||
        a->nextOutScales == nullptr) {
        return 1;
    }
    auto coreNum = platform_ascendc::PlatformAscendCManager::GetInstance()->GetCoreNumAic();
    if (coreNum == 0u) coreNum = 1u;
    vit_layer_post_fused<<<coreNum, dynUBufSize,
        reinterpret_cast<aclrtStream>(stream)>>>(*a);
    return 0;
}
