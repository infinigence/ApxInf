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

namespace apxinf_lang_post {

using ArchTag = Arch::Ascend950;
using EA = float4_e2m1x2_t;
using EB = float4_e2m1x2_t;
using ES = float8_e8m0_t;
using LayoutSA = decltype(tla::MakeMxScaleLayout<ES, layout::RowMajor, false>(1u, 1u));
using LayoutSB = decltype(tla::MakeMxScaleLayout<ES, layout::ColumnMajor, true>(1u, 1u));

using NormPolicy = Gemm::MmadMx<ArchTag, true, 4, 1, false, 2, 2, 2, 2>;
template <class L1T, class L0T>
using NormKernelOf = ApxInf::Gemm::Kernel::MxGemmAddRmsNormQuantTla<
    Gemm::Block::BlockMmadTla<
        NormPolicy, L1T, L0T, EA, EB, bfloat16_t, void,
        Gemm::Tile::PackedMxTileCopyTla<
            ArchTag, EA, layout::RowMajor, EB, layout::ColumnMajor,
            ES, LayoutSA, ES, LayoutSB, bfloat16_t, layout::RowMajor, void>>,
    Gemm::Block::GemmIdentityBlockSwizzle<3, 0>>;
using OProjKernel = NormKernelOf<
    Shape<Int<192>, Int<192>, Int<512>>, Shape<Int<192>, Int<192>, Int<256>>>;
using DownKernel = NormKernelOf<
    Shape<Int<192>, Int<192>, Int<1024>>, Shape<Int<192>, Int<192>, Int<256>>>;

using MxElementA = float4_e2m1x2_t;
using MxElementB = float4_e2m1x2_t;
using MxElementScale = float8_e8m0_t;
using MxScaleLayoutA = decltype(tla::MakeMxScaleLayout<MxElementScale, layout::RowMajor, false>(1u, 1u));
using MxScaleLayoutB = decltype(tla::MakeMxScaleLayout<MxElementScale, layout::ColumnMajor, true>(1u, 1u));
using MxResidentPolicy = Gemm::MmadMx<ArchTag, true, 1, 1, true, 2, 2, 2, 2>;
using GateUpKernel = ApxInf::Gemm::Kernel::MxGeGluQuantMatmulTla<
    Gemm::Block::BlockMmadTla<
        MxResidentPolicy, Shape<Int<240>, Int<128>, Int<1024>>,
        Shape<Int<240>, Int<128>, Int<256>>,
        MxElementA, MxElementB, float, void,
        Gemm::Tile::PackedMxTileCopyTlaToUB<
            ArchTag, MxElementA, layout::RowMajor, MxElementB, layout::ColumnMajor,
            MxElementScale, MxScaleLayoutA, MxElementScale, MxScaleLayoutB,
            float, layout::RowMajor, void, Gemm::Tile::CopyL0CToUBMode::SPLIT_M>>,
    ApxInf::Epilogue::BlockEpilogueMxGeGluQuant<
        ArchTag, float, float, bfloat16_t, int8_t, uint8_t,
        false, 240, 128, 2, true>,
    Gemm::Block::GemmIdentityBlockSwizzle<4, 0>>;

} // namespace apxinf_lang_post

__aicore__ inline void lang_post_layer_boundary()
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

__aicore__ inline void lang_post_quant_stage_aiv(
    GM_ADDR x, GM_ADDR codes, GM_ADDR scales)
{
    using ArchTag = Arch::Ascend950;
    constexpr uint32_t rows = 951u;
    constexpr uint32_t cols = 2048u;
    constexpr uint32_t padCols = 2048u;
    constexpr uint32_t rowCodeBytes = cols / 2u;
    constexpr uint32_t rowScaleBytes = cols / 32u;
    constexpr uint32_t CHUNK = 17u;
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
    constexpr uint32_t OFF_SCALES = OFF_CODES + CHUNK * rowCodeBytes;
    constexpr uint32_t OFF_MAX = OFF_SCALES + CHUNK * rowScaleBytes;
    constexpr uint32_t OFF_HALF = OFF_MAX + 2560u;
    constexpr uint32_t OFF_SB = OFF_HALF + 2560u;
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
        AscendC::DataCopy(aBf, gx[base * cols], nr * cols);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
        uint32_t elems = nr * padCols;
        ApxMxQuant::MxQuantRowBF16(
            reinterpret_cast<__ubuf__ bfloat16_t*>(aBf.GetPhyAddr()), elems,
            reinterpret_cast<__ubuf__ uint16_t*>(maxExp.GetPhyAddr()),
            reinterpret_cast<__ubuf__ uint16_t*>(halfScale.GetPhyAddr()),
            reinterpret_cast<__ubuf__ uint8_t*>(sb.GetPhyAddr()),
            reinterpret_cast<__ubuf__ uint8_t*>(qCodes.GetPhyAddr()));
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(1);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(1);
        AscendC::DataCopy(gc[base * rowCodeBytes], qCodes, nr * rowCodeBytes);
        AscendC::DataCopy(gs[base * rowScaleBytes], sb, nr * rowScaleBytes);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(3);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(3);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(2);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(2);
    }
}

struct LanguageLayerPostFusedParams {
    GM_ADDR attention;
    GM_ADDR residual;
    GM_ADDR postGamma;
    GM_ADDR attnCodes;
    GM_ADDR attnScales;
    GM_ADDR outB;
    GM_ADDR outBs;
    GM_ADDR hidden1;
    GM_ADDR gateInCodes;
    GM_ADDR gateInScales;
    GM_ADDR gateB;
    GM_ADDR gateBs;
    GM_ADDR gateOutCodes;
    GM_ADDR gateOutScales;
    GM_ADDR downB;
    GM_ADDR downBs;
    GM_ADDR nextGamma;
    GM_ADDR hidden2;
    GM_ADDR nextOutCodes;
    GM_ADDR nextOutScales;
    float eps;
};

extern "C" __global__ __aicore__ void lang_layer_post_fused(
    LanguageLayerPostFusedParams p)
{
    using namespace apxinf_lang_post;
    using ArchTag = Arch::Ascend950;

    if ASCEND_IS_AIV {
        lang_post_quant_stage_aiv(p.attention, p.attnCodes, p.attnScales);
    }
    lang_post_layer_boundary();

    {
        using Kernel = apxinf_lang_post::OProjKernel;
        typename Kernel::Params sp{};
        sp.problemShape = GemmCoord{951u, 2048u, 2048u};
        sp.ptrA = p.attnCodes;
        sp.layoutA = MakeLayout<EA, layout::RowMajor>(951u, 2048u);
        sp.ptrB = p.outB;
        sp.layoutB = MakeLayout<EB, layout::ColumnMajor>(2048u, 2048u);
        sp.ptrMxScaleA = p.attnScales;
        sp.layoutMxScaleA = MakeMxScaleLayout<ES, layout::RowMajor, false>(951u, 64u);
        sp.ptrMxScaleB = p.outBs;
        sp.layoutMxScaleB = MakeMxScaleLayout<ES, layout::ColumnMajor, true>(64u, 2048u);
        sp.ptrResidual = p.residual;
        sp.ptrGamma = p.postGamma;
        sp.ptrHiddenOut = p.hidden1;
        sp.ptrCodes = p.gateInCodes;
        sp.ptrScales = p.gateInScales;
        sp.eps = p.eps;
        Kernel op;
        op(sp);
    }
    lang_post_layer_boundary();

    {
        using Kernel = apxinf_lang_post::GateUpKernel;
        typename Kernel::Params sp{};
        sp.problemShape = GemmCoord{951u, 32768u, 2048u};
        sp.ptrA = p.gateInCodes;
        sp.layoutA = MakeLayout<EA, layout::RowMajor>(951u, 2048u);
        sp.ptrB = p.gateB;
        sp.layoutB = MakeLayout<EB, layout::ColumnMajor>(2048u, 32768u);
        sp.ptrMxScaleA = p.gateInScales;
        sp.layoutMxScaleA = MakeMxScaleLayout<ES, layout::RowMajor, false>(951u, 64u);
        sp.ptrMxScaleB = p.gateBs;
        sp.layoutMxScaleB = MakeMxScaleLayout<ES, layout::ColumnMajor, true>(64u, 32768u);
        sp.epilogueParams.quantOutGmAddr = p.gateOutCodes;
        sp.epilogueParams.quantScaleGmAddr = p.gateOutScales;
        sp.epilogueParams.baseM = 951u;
        sp.epilogueParams.baseN = 16384u;
        sp.epilogueParams.baseK = 2048u;
        sp.epilogueParams.biasGmAddr = nullptr;
        Kernel op;
        op(sp);
    }
    lang_post_layer_boundary();

    {
        using Kernel = apxinf_lang_post::DownKernel;
        typename Kernel::Params sp{};
        sp.problemShape = GemmCoord{951u, 2048u, 16384u};
        sp.ptrA = p.gateOutCodes;
        sp.layoutA = MakeLayout<EA, layout::RowMajor>(951u, 16384u);
        sp.ptrB = p.downB;
        sp.layoutB = MakeLayout<EB, layout::ColumnMajor>(16384u, 2048u);
        sp.ptrMxScaleA = p.gateOutScales;
        sp.layoutMxScaleA = MakeMxScaleLayout<ES, layout::RowMajor, false>(951u, 512u);
        sp.ptrMxScaleB = p.downBs;
        sp.layoutMxScaleB = MakeMxScaleLayout<ES, layout::ColumnMajor, true>(512u, 2048u);
        sp.ptrResidual = p.hidden1;
        sp.ptrGamma = p.nextGamma;
        sp.ptrHiddenOut = p.hidden2;
        sp.ptrCodes = p.nextOutCodes;
        sp.ptrScales = p.nextOutScales;
        sp.eps = p.eps;
        Kernel op;
        op(sp);
    }
    AscendC::PipeBarrier<PIPE_ALL>();
}

extern "C" int launch_language_layer_post_fused(void* stream, const void* hostArgs)
{
    if (stream == nullptr || hostArgs == nullptr) return 1;
    auto const* a = reinterpret_cast<const LanguageLayerPostFusedParams*>(hostArgs);
    if (a->attention == nullptr || a->residual == nullptr || a->postGamma == nullptr ||
        a->attnCodes == nullptr || a->attnScales == nullptr || a->outB == nullptr ||
        a->outBs == nullptr || a->hidden1 == nullptr || a->gateInCodes == nullptr ||
        a->gateInScales == nullptr || a->gateB == nullptr || a->gateBs == nullptr ||
        a->gateOutCodes == nullptr || a->gateOutScales == nullptr ||
        a->downB == nullptr || a->downBs == nullptr || a->nextGamma == nullptr ||
        a->hidden2 == nullptr || a->nextOutCodes == nullptr ||
        a->nextOutScales == nullptr) {
        return 1;
    }
    auto coreNum = platform_ascendc::PlatformAscendCManager::GetInstance()->GetCoreNumAic();
    if (coreNum == 0u) coreNum = 1u;
    lang_layer_post_fused<<<coreNum, dynUBufSize,
        reinterpret_cast<aclrtStream>(stream)>>>(*a);
    return 0;
}
