// Fuse the vision FC1 projection [768,1152]@[1152,4304] + bias + GELU with a
// 950 MIX AIC+AIV kernel whose epilogue reads the GEMM tile straight from UB
// (L0C -> UB, SPLIT_M rows across the two paired AIVs).  The Cube runs the
// CATLASS BlockMmadTla loop over the canonical RowMajor BF16 weight; each AIV
// adds the matching BF16 bias slice, computes gelu_tanh in RegBase registers
// and writes BF16 to the canonical [768,4304] activation.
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
constexpr uint32_t kWidth = 4304;
constexpr uint32_t kL1M = 192;
constexpr uint32_t kL1N = 160;
constexpr uint32_t kL1K = 128;
constexpr uint32_t kL0K = 64;
constexpr uint32_t kUbStages = 2;
constexpr uint32_t kMaxSubRows = kL1M / 2;
constexpr uint32_t kStageBytes = kMaxSubRows * kL1N * sizeof(float);
constexpr uint32_t kUbTileBytes = kUbStages * kStageBytes;
constexpr uint32_t kDstBytes = kMaxSubRows * kL1N * sizeof(bfloat16_t);
constexpr uint32_t kDstOffset = kUbTileBytes;
constexpr uint32_t kBiasBfOffset = kDstOffset + kDstBytes;
constexpr uint32_t kBiasBfBytes = ((kL1N * sizeof(bfloat16_t) + 31) / 32) * 32;
constexpr uint32_t kBiasFpOffset = kBiasBfOffset + kBiasBfBytes;
constexpr uint32_t kBiasFpElems = kL1N;
static_assert(kDstOffset + kDstBytes + kBiasBfBytes + kBiasFpElems * sizeof(float) <= ArchTag::UB_SIZE,
              "UB overflow");

using LayoutTagA = layout::RowMajor;
using LayoutTagB = layout::zN;
using LayoutTagO = layout::RowMajor;
using LayoutTagMmOut = layout::RowMajor;
using ElementA = bfloat16_t;
using ElementB = bfloat16_t;
using ElementO = bfloat16_t;
using ElementMmOut = float;

constexpr uint32_t kPreloadStages = 2;
constexpr uint32_t kL1AStages = 4;
constexpr uint32_t kL1BStages = 4;
constexpr uint32_t kL0AStages = 2;
constexpr uint32_t kL0BStages = 2;
constexpr uint32_t kL0CStages = 2;
constexpr bool kEnableUnitFlag = false;
constexpr bool kEnableShuffleK = false;
constexpr bool kUseHf32 = false;
constexpr bool kEnableL1Resident = true;

using DispatchPolicy = Gemm::MmadPreloadAsyncWithCallbackL0CToUB<
    ArchTag, kPreloadStages, kL1AStages, kL1BStages, kL0AStages, kL0BStages, kL0CStages,
    kEnableUnitFlag, kEnableShuffleK, kUseHf32, kEnableL1Resident>;
using L1TileShape = Shape<Int<kL1M>, Int<kL1N>, Int<kL1K>>;
using L0TileShape = Shape<Int<kL1M>, Int<kL1N>, Int<kL0K>>;
using TileCopy = Gemm::Tile::PackedTileCopyTlaToUB<
    ArchTag, ElementA, LayoutTagA, ElementB, LayoutTagB, ElementMmOut, LayoutTagMmOut, void,
    Gemm::Tile::CopyL0CToUBMode::SPLIT_M, false, Gemm::Tile::ScaleGranularity::NO_QUANT>;
using BlockMmadTla = Gemm::Block::BlockMmadTla<
    DispatchPolicy, L1TileShape, L0TileShape, ElementA, ElementB, ElementMmOut, void, TileCopy>;
using BlockScheduler = Gemm::Block::GemmIdentityBlockSwizzle<3, 1>;
using LayoutMmOut = typename BlockMmadTla::LayoutC;
using TensorMmOut = tla::Tensor<
    AscendC::LocalTensor<ElementMmOut>, LayoutMmOut, tla::Coord<tla::_0, tla::_0>,
    AscendC::TPosition::VECCALC>;

constexpr uint16_t kCrossCoreSyncMode4 = 4;
constexpr uint16_t kAivToAicFlag = 6;
constexpr uint16_t kAicToAivFlag = 8;
constexpr uint16_t kFlagIdMax = 16;

#ifdef __DAV_CUBE__
struct CubeWaitIdle {
    uint32_t stage{0};
    CATLASS_DEVICE void operator()() const
    {
        AscendC::CrossCoreWaitFlag<kCrossCoreSyncMode4, PIPE_FIX>(kAivToAicFlag + stage);
        AscendC::CrossCoreWaitFlag<kCrossCoreSyncMode4, PIPE_FIX>(kAivToAicFlag + kFlagIdMax + stage);
    }
};
struct CubeSetReady {
    uint32_t stage{0};
    CATLASS_DEVICE void operator()() const
    {
        AscendC::CrossCoreSetFlag<kCrossCoreSyncMode4, PIPE_FIX>(kAicToAivFlag + stage);
        AscendC::CrossCoreSetFlag<kCrossCoreSyncMode4, PIPE_FIX>(kAicToAivFlag + kFlagIdMax + stage);
    }
};

CATLASS_DEVICE void RunCube(GM_ADDR input, GM_ADDR weight, bool wait_norm)
{
    Arch::Resource<ArchTag> resource;
    BlockMmadTla blockMmad(resource);
    AscendC::GlobalTensor<ElementA> gmA;
    gmA.SetGlobalBuffer(reinterpret_cast<__gm__ ElementA*>(input));
    AscendC::GlobalTensor<ElementB> gmB;
    gmB.SetGlobalBuffer(reinterpret_cast<__gm__ ElementB*>(weight));
    auto layoutA = MakeLayout<ElementA, LayoutTagA>(kRows, kHidden);
    auto layoutB = MakeLayout<ElementB, LayoutTagB>(kHidden, kWidth);
    auto tensorA = MakeTensor(gmA, layoutA, Arch::PositionGM{});
    auto tensorB = MakeTensor(gmB, layoutB, Arch::PositionGM{});

    BlockScheduler scheduler({kRows, kWidth, kHidden}, MakeCoord(kL1M, kL1N));
    uint32_t coreIdx = AscendC::GetBlockIdx() / AscendC::GetSubBlockNum();
    uint32_t coreNum = AscendC::GetBlockNum();
    CubeWaitIdle waiters[2] = {CubeWaitIdle{0}, CubeWaitIdle{1}};
    CubeSetReady readyers[2] = {CubeSetReady{0}, CubeSetReady{1}};
    Callback beforeCb[2] = {MakeCallback(&waiters[0]), MakeCallback(&waiters[1])};
    Callback afterCb[2] = {MakeCallback(&readyers[0]), MakeCallback(&readyers[1])};
    uint32_t loop = 0;
    bool firstTile = true;
    for (uint32_t tile = coreIdx; tile < scheduler.GetCoreLoops(); tile += coreNum, ++loop) {
        auto coord = scheduler.GetBlockCoord(tile);
        auto actualShape = scheduler.GetActualBlockShape(coord);
        uint32_t ubStage = loop % kUbStages;
        auto ubBase = resource.ubBuf.GetBufferByByte<ElementMmOut>(ubStage * kStageBytes);
        uint32_t roundCols = RoundUp<16>(actualShape.n());
        auto ubLayout = MakeLayout<ElementMmOut, LayoutTagMmOut>(actualShape.m(), roundCols);
        auto tensorBlockC = MakeTensor(ubBase, ubLayout, Arch::PositionUB{});
        auto tileA = tla::GetTile(
            tensorA, tla::MakeCoord(coord.m() * kL1M, coord.k() * kL1K),
            tla::MakeShape(actualShape.m(), actualShape.k()));
        auto tileB = tla::GetTile(
            tensorB, tla::MakeCoord(coord.k() * kL1K, coord.n() * kL1N),
            tla::MakeShape(actualShape.k(), actualShape.n()));
        if (firstTile) {
            if (wait_norm) {
                blockMmad.PreloadB(tileB, actualShape);
                AscendC::SyncAll<false>();
            }
            firstTile = false;
        }
        blockMmad(tileA, tileB, tensorBlockC, actualShape, EmptyClass(), beforeCb[ubStage], afterCb[ubStage]);
    }
    if constexpr (BlockMmadTla::DispatchPolicy::ASYNC) {
        blockMmad.template SynchronizeBlock<TensorMmOut>();
    }
    AscendC::PipeBarrier<PIPE_ALL>();
    for (uint32_t stage = 0; stage < kUbStages; ++stage) {
        CubeWaitIdle drain{stage};
        drain();
    }
}
#endif

#ifdef __DAV_VEC__
#if (defined(CATLASS_ARCH) && CATLASS_ARCH == 3510)
CATLASS_DEVICE_SIMD_VF void GeluBiasVf(
    __ubuf__ ElementO* dstUb, __ubuf__ ElementMmOut* srcUb, __ubuf__ ElementMmOut* biasUb,
    uint32_t rows, uint32_t cols, uint32_t dstRowStride, uint32_t srcRowStride)
{
    using namespace AscendC::Reg;
    static constexpr CastTrait castTraitB32ToB16 = {
        RegLayout::ZERO, SatMode::NO_SAT, MaskMergeMode::ZEROING, AscendC::RoundMode::CAST_RINT};
    static constexpr float POS_SQRT_EIGHT_OVER_PI = 1.595769121 * 0.044715;
    static constexpr float TANH_APPROX_FACTOR = 1 / 0.044715;
    const uint16_t vlSize = static_cast<uint16_t>(AscendC::GetVecLen() / sizeof(float));
    const uint16_t fullLoops = static_cast<uint16_t>(cols / vlSize);
    const uint32_t tail = cols - static_cast<uint32_t>(fullLoops) * vlSize;
    const bool hasTail = tail > 0;
    MaskReg pregFullB32 = CreateMask<float, MaskPattern::ALL>();
    uint32_t tailCount = tail;
    MaskReg pregTailB32 = UpdateMask<float>(tailCount);
    RegTensor<float> xReg;
    RegTensor<float> biasReg;
    RegTensor<float> computeVreg;
    RegTensor<ElementO> dstVreg;
    for (uint32_t rowIdx = 0; rowIdx < rows; ++rowIdx) {
        __ubuf__ ElementMmOut* srcRow = srcUb + rowIdx * srcRowStride;
        __ubuf__ ElementO* dstRow = dstUb + rowIdx * dstRowStride;
        __ubuf__ ElementMmOut* biasRow = biasUb;
        for (uint16_t loopIdx = 0; loopIdx < fullLoops; ++loopIdx) {
            uint32_t offset = loopIdx * vlSize;
            LoadAlign<float>(xReg, srcRow + offset);
            LoadAlign<float>(biasReg, biasRow + offset);
            Add(xReg, xReg, biasReg, pregFullB32);
            Mul(computeVreg, xReg, xReg, pregFullB32);
            Mul(computeVreg, computeVreg, xReg, pregFullB32);
            Axpy(computeVreg, xReg, TANH_APPROX_FACTOR, pregFullB32);
            Muls(computeVreg, computeVreg, POS_SQRT_EIGHT_OVER_PI, pregFullB32);
            Mins(computeVreg, computeVreg, 20.0f, pregFullB32);
            Maxs(computeVreg, computeVreg, -20.0f, pregFullB32);
            Muls(computeVreg, computeVreg, -1.0f, pregFullB32);
            Exp(computeVreg, computeVreg, pregFullB32);
            Adds(computeVreg, computeVreg, 1.0f, pregFullB32);
            Div(computeVreg, xReg, computeVreg, pregFullB32);
            Cast<ElementO, float, castTraitB32ToB16>(dstVreg, computeVreg, pregFullB32);
            StoreAlign<ElementO, StoreDist::DIST_PACK_B32>(dstRow + offset, dstVreg, pregFullB32);
        }
        if (hasTail) {
            uint32_t offset = static_cast<uint32_t>(fullLoops) * vlSize;
            LoadAlign<float>(xReg, srcRow + offset);
            LoadAlign<float>(biasReg, biasRow + offset);
            Add(xReg, xReg, biasReg, pregTailB32);
            Mul(computeVreg, xReg, xReg, pregTailB32);
            Mul(computeVreg, computeVreg, xReg, pregTailB32);
            Axpy(computeVreg, xReg, TANH_APPROX_FACTOR, pregTailB32);
            Muls(computeVreg, computeVreg, POS_SQRT_EIGHT_OVER_PI, pregTailB32);
            Mins(computeVreg, computeVreg, 20.0f, pregTailB32);
            Maxs(computeVreg, computeVreg, -20.0f, pregTailB32);
            Muls(computeVreg, computeVreg, -1.0f, pregTailB32);
            Exp(computeVreg, computeVreg, pregTailB32);
            Adds(computeVreg, computeVreg, 1.0f, pregTailB32);
            Div(computeVreg, xReg, computeVreg, pregTailB32);
            Cast<ElementO, float, castTraitB32ToB16>(dstVreg, computeVreg, pregTailB32);
            StoreAlign<ElementO, StoreDist::DIST_PACK_B32>(dstRow + offset, dstVreg, pregTailB32);
        }
    }
}
#endif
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

#ifdef __DAV_VEC__
CATLASS_DEVICE void RunVec(GM_ADDR bias, GM_ADDR output)
{
    Arch::Resource<ArchTag> resource;
    AscendC::GlobalTensor<ElementO> gmO;
    gmO.SetGlobalBuffer(reinterpret_cast<__gm__ ElementO*>(output));
    AscendC::GlobalTensor<bfloat16_t> gmBias;
    gmBias.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(bias));
    for (uint32_t stage = 0; stage < kUbStages; ++stage) {
        AscendC::CrossCoreSetFlag<kCrossCoreSyncMode4, PIPE_MTE3>(kAivToAicFlag + stage);
    }
    BlockScheduler scheduler({kRows, kWidth, kHidden}, MakeCoord(kL1M, kL1N));
    uint32_t coreIdx = AscendC::GetBlockIdx() / AscendC::GetSubBlockNum();
    uint32_t coreNum = AscendC::GetBlockNum();
    uint32_t subIdx = AscendC::GetSubBlockIdx();
    uint32_t subNum = AscendC::GetSubBlockNum();
    uint32_t loop = 0;
    for (uint32_t tile = coreIdx; tile < scheduler.GetCoreLoops(); tile += coreNum, ++loop) {
        auto coord = scheduler.GetBlockCoord(tile);
        auto actualShape = scheduler.GetActualBlockShape(coord);
        uint32_t ubStage = loop % kUbStages;
        uint32_t outCols = actualShape.n();
        auto biasBf = resource.ubBuf.GetBufferByByte<bfloat16_t>(kBiasBfOffset);
        auto biasFp = resource.ubBuf.GetBufferByByte<float>(kBiasFpOffset);
        AscendC::DataCopyExtParams biasParams{
            1, static_cast<uint32_t>(outCols * sizeof(bfloat16_t)), 0, 0, 0};
        AscendC::DataCopyPadExtParams<bfloat16_t> biasPad{false, 0, 0, 0};
        AscendC::DataCopyPad(biasBf, gmBias[coord.n() * kL1N], biasParams, biasPad);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        AscendC::Cast(biasFp, biasBf, AscendC::RoundMode::CAST_NONE, outCols);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::CrossCoreWaitFlag<kCrossCoreSyncMode4, PIPE_V>(kAicToAivFlag + ubStage);

        uint32_t roundCols = RoundUp<16>(outCols);
        uint32_t subRowLen = (actualShape.m() + subNum - 1) / subNum;
        uint32_t subRowStart = subIdx * subRowLen;
        if (subRowStart < actualShape.m()) {
            uint32_t subRows = actualShape.m() - subRowStart;
            if (subRows > subRowLen) subRows = subRowLen;
            auto srcStage = resource.ubBuf.GetBufferByByte<float>(ubStage * kStageBytes);
            auto dstStage = resource.ubBuf.GetBufferByByte<ElementO>(kDstOffset);
            __ubuf__ float* srcPtr = (__ubuf__ float*)srcStage.GetPhyAddr();
            __ubuf__ ElementO* dstPtr = (__ubuf__ ElementO*)dstStage.GetPhyAddr();
            __ubuf__ float* biasPtr = (__ubuf__ float*)biasFp.GetPhyAddr();
            GeluBiasVf(dstPtr, srcPtr, biasPtr, subRows, outCols, outCols, roundCols);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            uint32_t rowStart = coord.m() * kL1M + subRowStart;
            uint32_t colStart = coord.n() * kL1N;
            AscendC::DataCopyExtParams copyParams{
                static_cast<uint16_t>(subRows),
                outCols * static_cast<uint32_t>(sizeof(ElementO)),
                0,
                (kWidth - outCols) * static_cast<uint32_t>(sizeof(ElementO)),
                0};
            AscendC::DataCopyPad(gmO[rowStart * kWidth + colStart], dstStage, copyParams);
            AscendC::PipeBarrier<PIPE_ALL>();
        }
        AscendC::CrossCoreSetFlag<kCrossCoreSyncMode4, PIPE_MTE3>(kAivToAicFlag + ubStage);
    }
    AscendC::PipeBarrier<PIPE_ALL>();
}
#endif
}  // namespace

extern "C" __global__ __aicore__ void vision_fc1_gelu_kernel(
    GM_ADDR input, GM_ADDR weight, GM_ADDR bias, GM_ADDR output)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
#ifdef __DAV_CUBE__
    RunCube(input, weight, false);
#elif defined(__DAV_VEC__)
    RunVec(bias, output);
#endif
}

extern "C" __global__ __aicore__ void vision_fc1_gelu_norm_kernel(
    GM_ADDR x1, GM_ADDR residual, GM_ADDR projBias,
    GM_ADDR gamma, GM_ADDR beta, GM_ADDR hiddenOut,
    GM_ADDR input, GM_ADDR weight, GM_ADDR bias, GM_ADDR output, float eps)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
#ifdef __DAV_CUBE__
    RunCube(input, weight, true);
#elif defined(__DAV_VEC__)
    RunAddLayerNorm(x1, residual, projBias, gamma, beta, hiddenOut, input, eps);
    AscendC::SyncAll<false>();
    RunVec(bias, output);
#endif
}

#ifndef ASCENDC_CPU_DEBUG
extern "C" int launch_vision_fc1_gelu_bf16(void* stream, void* input, void* weight, void* bias, void* output)
{
    vision_fc1_gelu_kernel<<<28, nullptr, stream>>>(input, weight, bias, output);
    return 0;
}

extern "C" int launch_vision_fc1_gelu_norm_bf16(
    void* stream, void* x1, void* residual, void* projBias,
    void* gamma, void* beta, void* hiddenOut, void* input,
    void* weight, void* bias, void* output, float eps)
{
    vision_fc1_gelu_norm_kernel<<<28, nullptr, stream>>>(
        x1, residual, projBias, gamma, beta, hiddenOut, input, weight, bias, output, eps);
    return 0;
}
#endif
