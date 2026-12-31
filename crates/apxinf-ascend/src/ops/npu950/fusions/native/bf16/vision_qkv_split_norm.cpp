// Fused vision AddLayerNorm (post-MLP residual + next-layer norm1) with the
// QKV projection [768,1152] @ [1152,3456] + bias + Q/K/V split on a 28-block
// MIX AIC+AIV kernel. The 56 paired AIV workers compute
//   hidden     = bf16((x2 + proj_bias) + x1)
//   normalized = bf16(layer_norm(hidden_fp32, gamma, beta))
// into GM while the Cube prefetches the first weight stages, then a cross-core
// barrier releases the Cube GEMM (pre-packed zN weight, Cube BT bias, direct
// L0C->GM BF16 fixpipe into the three segment buffers).
#include "kernel_operator.h"

#ifndef CATLASS_ARCH
#define CATLASS_ARCH 3510
#endif
#include "catlass/catlass.hpp"
#include "catlass/arch/arch.hpp"
#include "catlass/arch/resource.hpp"
#include "catlass/coord.hpp"
#include "catlass/detail/callback.hpp"
#include "catlass/gemm_coord.hpp"
#include "catlass/matrix_coord.hpp"
#include "catlass/gemm/block/block_swizzle.hpp"
#include "catlass/gemm/dispatch_policy.hpp"
#include "catlass/gemm/gemm_type.hpp"
#include "catlass/gemm/block/block_mmad.hpp"
#include "catlass/gemm/tile/tile_copy.hpp"
#include "catlass/layout/layout.hpp"
#include "tla/layout.hpp"
#include "tla/tensor.hpp"

namespace {
using namespace Catlass;
using namespace tla;

using ArchTag = Arch::Ascend950;
constexpr uint32_t kRows = 768;
constexpr uint32_t kHidden = 1152;
constexpr uint32_t kSegment = 1152;
constexpr uint32_t kWidth = 3 * kSegment;
constexpr uint32_t kL1M = 256;
constexpr uint32_t kL1N = 128;
constexpr uint32_t kL1K = 128;
constexpr uint32_t kL0K = 64;
constexpr uint32_t kBlocks = 28;

using LayoutTagA = layout::RowMajor;
using LayoutTagB = layout::zN;
using LayoutTagO = layout::RowMajor;
using ElementA = bfloat16_t;
using ElementB = bfloat16_t;
using ElementO = bfloat16_t;
using ElementBias = bfloat16_t;

constexpr uint32_t kPreloadStages = 3;
constexpr uint32_t kL1AStages = 4;
constexpr uint32_t kL1BStages = 4;
constexpr uint32_t kL0AStages = 2;
constexpr uint32_t kL0BStages = 2;
constexpr uint32_t kL0CStages = 1;
constexpr bool kEnableUnitFlag = true;
constexpr bool kEnableShuffleK = false;
constexpr bool kUseHf32 = false;
constexpr bool kEnableL1Resident = true;

using DispatchPolicy = Gemm::MmadPreloadAsyncWithCallback<
    ArchTag, kPreloadStages, kL1AStages, kL1BStages, kL0AStages, kL0BStages, kL0CStages,
    kEnableUnitFlag, kEnableShuffleK, kUseHf32, kEnableL1Resident>;
using L1TileShape = Shape<Int<kL1M>, Int<kL1N>, Int<kL1K>>;
using L0TileShape = Shape<Int<kL1M>, Int<kL1N>, Int<kL0K>>;
using TileCopy = Gemm::Tile::PackedTileCopyTla<
    ArchTag, ElementA, LayoutTagA, ElementB, LayoutTagB, ElementO, LayoutTagO, ElementBias>;
using BlockMmadTla = Gemm::Block::BlockMmadTla<
    DispatchPolicy, L1TileShape, L0TileShape, ElementA, ElementB, ElementO, ElementBias, TileCopy>;
using BlockScheduler = Gemm::Block::GemmIdentityBlockSwizzle<3, 1>;

#ifdef __DAV_CUBE__
CATLASS_DEVICE void RunCube(
    GM_ADDR input, GM_ADDR weight, GM_ADDR bias,
    GM_ADDR outQ, GM_ADDR outK, GM_ADDR outV)
{
    Arch::Resource<ArchTag> resource;
    BlockMmadTla blockMmad(resource);
    AscendC::GlobalTensor<ElementA> gmA;
    gmA.SetGlobalBuffer(reinterpret_cast<__gm__ ElementA*>(input));
    AscendC::GlobalTensor<ElementB> gmB;
    gmB.SetGlobalBuffer(reinterpret_cast<__gm__ ElementB*>(weight));
    AscendC::GlobalTensor<ElementBias> gmBias;
    gmBias.SetGlobalBuffer(reinterpret_cast<__gm__ ElementBias*>(bias));
    AscendC::GlobalTensor<ElementO> gmO;

    auto layoutA = MakeLayout<ElementA, LayoutTagA>(kRows, kHidden);
    auto layoutB = MakeLayout<ElementB, LayoutTagB>(kHidden, kWidth);
    auto layoutBias = MakeLayout(kWidth);
    auto layoutO = MakeLayout<ElementO, LayoutTagO>(kRows, kSegment);
    auto tensorA = MakeTensor(gmA, layoutA, Arch::PositionGM{});
    auto tensorB = MakeTensor(gmB, layoutB, Arch::PositionGM{});
    auto tensorBias = MakeTensor(gmBias, layoutBias, Arch::PositionGM{});
    auto tensorODummy = MakeTensor(gmO, layoutO, Arch::PositionGM{});
    using TensorO = decltype(tensorODummy);

    constexpr uint32_t kNTilesPerSegment = kSegment / kL1N;
    BlockScheduler scheduler({kRows, kWidth, kHidden}, MakeCoord(kL1M, kL1N));
    uint32_t coreIdx = AscendC::GetBlockIdx() / AscendC::GetSubBlockNum();
    uint32_t coreNum = AscendC::GetBlockNum();
    bool firstTile = true;
    for (uint32_t tile = coreIdx; tile < scheduler.GetCoreLoops(); tile += coreNum) {
        auto coord = scheduler.GetBlockCoord(tile);
        auto actualShape = scheduler.GetActualBlockShape(coord);
        uint32_t seg = coord.n() / kNTilesPerSegment;
        uint32_t localN = coord.n() - seg * kNTilesPerSegment;
        GM_ADDR outPtr = seg == 0 ? outQ : (seg == 1 ? outK : outV);
        gmO.SetGlobalBuffer(reinterpret_cast<__gm__ ElementO*>(outPtr));
        auto tensorO = MakeTensor(gmO, layoutO, Arch::PositionGM{});
        auto tileA = tla::GetTile(
            tensorA, tla::MakeCoord(coord.m() * kL1M, coord.k() * kL1K),
            tla::MakeShape(actualShape.m(), actualShape.k()));
        auto tileB = tla::GetTile(
            tensorB, tla::MakeCoord(coord.k() * kL1K, coord.n() * kL1N),
            tla::MakeShape(actualShape.k(), actualShape.n()));
        auto tileBias = tla::GetTile(
            tensorBias, tla::MakeCoord(coord.n() * kL1N),
            tla::MakeShape(actualShape.n()));
        auto tileO = tla::GetTile(
            tensorO, tla::MakeCoord(coord.m() * kL1M, localN * kL1N),
            tla::MakeShape(actualShape.m(), actualShape.n()));
        if (firstTile) {
            blockMmad.PreloadB(tileB, actualShape);
            AscendC::SyncAll<false>();
            firstTile = false;
        }
        blockMmad(tileA, tileB, tileO, actualShape, tileBias);
    }
    blockMmad.template SynchronizeBlock<TensorO>();
    AscendC::PipeBarrier<PIPE_ALL>();
}
#endif

#ifdef __DAV_VEC__
#if (defined(CATLASS_ARCH) && CATLASS_ARCH == 3510)
CATLASS_DEVICE_SIMD_VF void AddLayerNormChunkVf(
    __ubuf__ ElementO* hiddenUb, __ubuf__ ElementO* normUb,
    __ubuf__ float* fUb, __ubuf__ float* rUb,
    __ubuf__ float* biasUb, __ubuf__ float* gammaUb, __ubuf__ float* betaUb,
    uint32_t rows, float invCols, float eps)
{
    using namespace AscendC::Reg;
    static constexpr CastTrait castTraitB32ToB16 = {
        RegLayout::ZERO, SatMode::NO_SAT, MaskMergeMode::ZEROING, AscendC::RoundMode::CAST_RINT};
    constexpr uint32_t kCols = 1152;
    constexpr uint32_t kVl = 64;
    constexpr uint32_t kLoops = kCols / kVl;
    MaskReg preg = CreateMask<float, MaskPattern::ALL>();
    RegTensor<float> sReg, x1Reg, x2Reg, bReg, gReg, tReg;
    RegTensor<float> sumReg, sumsqReg, sqReg, meanReg, varReg, stdReg, rstdReg, oneReg, tmpReg;
    RegTensor<ElementO> dstReg;
    Duplicate(oneReg, 1.0f, preg);
    for (uint32_t row = 0; row < rows; ++row) {
        __ubuf__ float* sRow = fUb + row * kCols;
        __ubuf__ float* rRow = rUb + row * kCols;
        __ubuf__ ElementO* hRow = hiddenUb + row * kCols;
        __ubuf__ ElementO* nRow = normUb + row * kCols;
        Duplicate(sumReg, 0.0f, preg);
        Duplicate(sumsqReg, 0.0f, preg);
        for (uint32_t i = 0; i < kLoops; ++i) {
            uint32_t off = i * kVl;
            LoadAlign<float>(x1Reg, sRow + off);
            LoadAlign<float>(x2Reg, rRow + off);
            LoadAlign<float>(bReg, biasUb + off);
            Add(sReg, x2Reg, bReg, preg);
            Add(sReg, sReg, x1Reg, preg);
            StoreAlign<float>(sRow + off, sReg, preg);
            Add(sumReg, sumReg, sReg, preg);
            MulAddDst(sumsqReg, sReg, sReg, preg);
            Cast<ElementO, float, castTraitB32ToB16>(dstReg, sReg, preg);
            StoreAlign<ElementO, StoreDist::DIST_PACK_B32>(hRow + off, dstReg, preg);
        }
        ReduceSum(tmpReg, sumReg, preg);
        Duplicate(sumReg, tmpReg, preg);
        ReduceSum(tmpReg, sumsqReg, preg);
        Duplicate(sqReg, tmpReg, preg);
        Muls(meanReg, sumReg, invCols, preg);
        Muls(sqReg, sqReg, invCols, preg);
        Mul(tmpReg, meanReg, meanReg, preg);
        Sub(varReg, sqReg, tmpReg, preg);
        Adds(varReg, varReg, eps, preg);
        Sqrt(stdReg, varReg, preg);
        Div(rstdReg, oneReg, stdReg, preg);
        LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
        for (uint32_t i = 0; i < kLoops; ++i) {
            uint32_t off = i * kVl;
            LoadAlign<float>(sReg, sRow + off);
            LoadAlign<float>(gReg, gammaUb + off);
            LoadAlign<float>(bReg, betaUb + off);
            Sub(sReg, sReg, meanReg, preg);
            Mul(sReg, sReg, rstdReg, preg);
            MulDstAdd(sReg, gReg, bReg, preg);
            Cast<ElementO, float, castTraitB32ToB16>(dstReg, sReg, preg);
            StoreAlign<ElementO, StoreDist::DIST_PACK_B32>(nRow + off, dstReg, preg);
        }
    }
}
#endif

CATLASS_DEVICE void RunAddLayerNorm(
    GM_ADDR x1, GM_ADDR residual, GM_ADDR projBias,
    GM_ADDR gamma, GM_ADDR beta,
    GM_ADDR hiddenOut, GM_ADDR normOut, float eps)
{
    constexpr uint32_t kTotalRows = 768;
    constexpr uint32_t kCols = 1152;
    constexpr uint32_t kMaxRows = 14;
    constexpr uint32_t kBfRows = kMaxRows * kCols * sizeof(bfloat16_t);
    constexpr uint32_t kFpRows = kMaxRows * kCols * sizeof(float);
    constexpr uint32_t kFxOffset = 2 * kBfRows;
    constexpr uint32_t kFrOffset = kFxOffset + kFpRows;
    constexpr uint32_t kBiasFOffset = kFrOffset + kFpRows;
    constexpr uint32_t kGammaFOffset = kBiasFOffset + kCols * sizeof(float);
    constexpr uint32_t kBetaFOffset = kGammaFOffset + kCols * sizeof(float);
    constexpr uint32_t kTmpBfOffset = kBetaFOffset + kCols * sizeof(float);
    constexpr uint32_t kUbTotal = kTmpBfOffset + 3 * kCols * sizeof(bfloat16_t);
    static_assert(kUbTotal <= ArchTag::UB_SIZE, "UB overflow");
    constexpr float kInvCols = 1.0f / static_cast<float>(kCols);

    Arch::Resource<ArchTag> resource;
    uint32_t worker = AscendC::GetBlockIdx();
    uint32_t rowStart, nrows;
    if (worker < 48u) {
        rowStart = worker * 14u;
        nrows = 14u;
    } else {
        rowStart = 672u + (worker - 48u) * 12u;
        nrows = 12u;
    }

    auto bh = resource.ubBuf.GetBufferByByte<bfloat16_t>(0);
    auto bn = resource.ubBuf.GetBufferByByte<bfloat16_t>(kBfRows);
    auto f = resource.ubBuf.GetBufferByByte<float>(kFxOffset);
    auto r = resource.ubBuf.GetBufferByByte<float>(kFrOffset);
    auto biasF = resource.ubBuf.GetBufferByByte<float>(kBiasFOffset);
    auto gammaF = resource.ubBuf.GetBufferByByte<float>(kGammaFOffset);
    auto betaF = resource.ubBuf.GetBufferByByte<float>(kBetaFOffset);
    auto tmpBf = resource.ubBuf.GetBufferByByte<bfloat16_t>(kTmpBfOffset);

    AscendC::GlobalTensor<bfloat16_t> GX1, GRes, GBias, GGamma, GBeta, GH, GN;
    GX1.SetGlobalBuffer((__gm__ bfloat16_t*)x1);
    GRes.SetGlobalBuffer((__gm__ bfloat16_t*)residual);
    GBias.SetGlobalBuffer((__gm__ bfloat16_t*)projBias);
    GGamma.SetGlobalBuffer((__gm__ bfloat16_t*)gamma);
    GBeta.SetGlobalBuffer((__gm__ bfloat16_t*)beta);
    GH.SetGlobalBuffer((__gm__ bfloat16_t*)hiddenOut);
    GN.SetGlobalBuffer((__gm__ bfloat16_t*)normOut);

    AscendC::DataCopy(tmpBf[0], GBias, kCols);
    AscendC::DataCopy(tmpBf[kCols], GGamma, kCols);
    AscendC::DataCopy(tmpBf[2 * kCols], GBeta, kCols);
    uint32_t baseRow = rowStart;
    uint32_t elems = nrows * kCols;
    AscendC::DataCopy(bh, GX1[baseRow * kCols], elems);
    AscendC::DataCopy(bn, GRes[baseRow * kCols], elems);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    AscendC::Cast(biasF, tmpBf[0], AscendC::RoundMode::CAST_NONE, kCols);
    AscendC::Cast(gammaF, tmpBf[kCols], AscendC::RoundMode::CAST_NONE, kCols);
    AscendC::Cast(betaF, tmpBf[2 * kCols], AscendC::RoundMode::CAST_NONE, kCols);
    AscendC::Cast(f, bh, AscendC::RoundMode::CAST_NONE, elems);
    AscendC::Cast(r, bn, AscendC::RoundMode::CAST_NONE, elems);
    AscendC::PipeBarrier<PIPE_V>();
    __ubuf__ ElementO* hPtr = (__ubuf__ ElementO*)bh.GetPhyAddr();
    __ubuf__ ElementO* nPtr = (__ubuf__ ElementO*)bn.GetPhyAddr();
    __ubuf__ float* fPtr = (__ubuf__ float*)f.GetPhyAddr();
    __ubuf__ float* rPtr = (__ubuf__ float*)r.GetPhyAddr();
    __ubuf__ float* biasPtr = (__ubuf__ float*)biasF.GetPhyAddr();
    __ubuf__ float* gammaPtr = (__ubuf__ float*)gammaF.GetPhyAddr();
    __ubuf__ float* betaPtr = (__ubuf__ float*)betaF.GetPhyAddr();
    AddLayerNormChunkVf(hPtr, nPtr, fPtr, rPtr, biasPtr, gammaPtr, betaPtr, nrows, kInvCols, eps);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
    AscendC::DataCopy(GH[baseRow * kCols], bh, elems);
    AscendC::DataCopy(GN[baseRow * kCols], bn, elems);
    AscendC::PipeBarrier<PIPE_ALL>();
}
#endif

}  // namespace

extern "C" __global__ __aicore__ void vision_qkv_split_norm_kernel(
    GM_ADDR x1, GM_ADDR residual, GM_ADDR projBias,
    GM_ADDR gamma, GM_ADDR beta, GM_ADDR hiddenOut,
    GM_ADDR input, GM_ADDR weight, GM_ADDR bias,
    GM_ADDR outQ, GM_ADDR outK, GM_ADDR outV, float eps)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
#ifdef __DAV_CUBE__
    RunCube(input, weight, bias, outQ, outK, outV);
#elif defined(__DAV_VEC__)
    RunAddLayerNorm(x1, residual, projBias, gamma, beta, hiddenOut, input, eps);
    AscendC::SyncAll<false>();
#endif
}

#ifndef ASCENDC_CPU_DEBUG
extern "C" int launch_vision_qkv_split_norm_950(
    void* stream, void* x1, void* residual, void* projBias,
    void* gamma, void* beta, void* hiddenOut, void* input,
    void* weight, void* bias, void* outQ, void* outK, void* outV, float eps)
{
    vision_qkv_split_norm_kernel<<<kBlocks, nullptr, stream>>>(
        x1, residual, projBias, gamma, beta, hiddenOut, input, weight, bias, outQ, outK, outV, eps);
    return 0;
}
#endif
