// Fuse the action-expert QKV projection [50,1024]@[1024,2560] + folded bias
// with QKV split + RoPE (and direct KV-cache writes) using a 950 MIX AIC+AIV
// kernel. The Cube runs a CATLASS BlockMmadTla loop over the RowMajor BF16
// weight; each paired AIV receives one [50, 256] head tile straight from L0C
// via UB (SPLIT_M rows), adds the matching BF16 bias slice in FP32, applies
// half-layout RoPE for q heads 0..7 and k head 8, or a plain BF16 cast for the
// v head 9, writing canonical q [50,8,256] and KV rows into the persistent
// caches (the caller has already offset the k/v pointers to the append row).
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
constexpr uint32_t kRows = 50;
constexpr uint32_t kHidden = 1024;
constexpr uint32_t kWidth = 2560;
constexpr uint32_t kQHeads = 8;
constexpr uint32_t kHeadDim = 256;
constexpr uint32_t kHalfCols = kHeadDim / 2;
constexpr uint32_t kL1M = 64;
constexpr uint32_t kL1N = 256;
constexpr uint32_t kL1K = 128;
constexpr uint32_t kL0K = 64;
constexpr uint32_t kUbStages = 2;
constexpr uint32_t kMaxSubRows = kL1M / 2;
constexpr uint32_t kRowChunk = 32;
constexpr uint32_t kStageBytes = kMaxSubRows * kL1N * sizeof(float);
constexpr uint32_t kDstOffset = kUbStages * kStageBytes;
constexpr uint32_t kDstBytes = kRowChunk * kL1N * sizeof(bfloat16_t);
constexpr uint32_t kCosOffset = kDstOffset + kDstBytes;
constexpr uint32_t kSinOffset = kCosOffset + kRowChunk * kHalfCols * sizeof(float);
constexpr uint32_t kBiasBfOffset = kSinOffset + kRowChunk * kHalfCols * sizeof(float);
constexpr uint32_t kBiasBfBytes = ((kL1N * sizeof(bfloat16_t) + 31) / 32) * 32;
constexpr uint32_t kBiasFpOffset = kBiasBfOffset + kBiasBfBytes;
constexpr uint32_t kUbTotal = kBiasFpOffset + kL1N * sizeof(float);
static_assert(kUbTotal <= ArchTag::UB_SIZE, "UB overflow");

using LayoutTagA = layout::RowMajor;
using LayoutTagB = layout::zN;
using LayoutTagO = layout::RowMajor;
using LayoutTagMmOut = layout::RowMajor;
using ElementA = bfloat16_t;
using ElementB = bfloat16_t;
using ElementO = bfloat16_t;
using ElementMmOut = float;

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

CATLASS_DEVICE void RunCube(GM_ADDR input, GM_ADDR weight, uint32_t do_norm)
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
    CubeWaitIdle waiters[kUbStages] = {CubeWaitIdle{0}, CubeWaitIdle{1}};
    CubeSetReady readyers[kUbStages] = {CubeSetReady{0}, CubeSetReady{1}};
    Callback beforeCb[kUbStages] = {MakeCallback(&waiters[0]), MakeCallback(&waiters[1])};
    Callback afterCb[kUbStages] = {MakeCallback(&readyers[0]), MakeCallback(&readyers[1])};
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
            if (do_norm) {
                // Start the weight fetch before waiting for the paired AIV norm.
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
    CubeWaitIdle drain0{0};
    CubeWaitIdle drain1{1};
    drain0();
    drain1();
}
#endif

#ifdef __DAV_VEC__
#if (defined(CATLASS_ARCH) && CATLASS_ARCH == 3510)
CATLASS_DEVICE_SIMD_VF void RopeBiasVf(
    __ubuf__ ElementO* dstUb, __ubuf__ ElementMmOut* srcUb,
    __ubuf__ ElementMmOut* biasUb,
    __ubuf__ float* cosUb, __ubuf__ float* sinUb,
    uint32_t rows, uint32_t dstRowStride, uint32_t srcRowStride, uint32_t csRowStride,
    float scale)
{
    using namespace AscendC::Reg;
    static constexpr CastTrait castTraitB32ToB16 = {
        RegLayout::ZERO, SatMode::NO_SAT, MaskMergeMode::ZEROING, AscendC::RoundMode::CAST_RINT};
    const uint16_t vlSize = static_cast<uint16_t>(AscendC::GetVecLen() / sizeof(float));
    const uint16_t fullLoops = static_cast<uint16_t>(kHalfCols / vlSize);
    const uint32_t tail = kHalfCols - static_cast<uint32_t>(fullLoops) * vlSize;
    const bool hasTail = tail > 0;
    MaskReg pregFullB32 = CreateMask<float, MaskPattern::ALL>();
    uint32_t tailCount = tail;
    MaskReg pregTailB32 = UpdateMask<float>(tailCount);
    RegTensor<float> x1Reg;
    RegTensor<float> x2Reg;
    RegTensor<float> b1Reg;
    RegTensor<float> b2Reg;
    RegTensor<float> cReg;
    RegTensor<float> sReg;
    RegTensor<float> tAReg;
    RegTensor<float> tBReg;
    RegTensor<float> o1Reg;
    RegTensor<float> o2Reg;
    RegTensor<ElementO> d1Reg;
    RegTensor<ElementO> d2Reg;
    for (uint32_t rowIdx = 0; rowIdx < rows; ++rowIdx) {
        __ubuf__ float* srcRow = srcUb + rowIdx * srcRowStride;
        __ubuf__ ElementO* dstRow = dstUb + rowIdx * dstRowStride;
        __ubuf__ float* cRow = cosUb + rowIdx * csRowStride;
        __ubuf__ float* sRow = sinUb + rowIdx * csRowStride;
        for (uint16_t loopIdx = 0; loopIdx < fullLoops; ++loopIdx) {
            uint32_t offset = static_cast<uint32_t>(loopIdx) * vlSize;
            LoadAlign<float>(x1Reg, srcRow + offset);
            LoadAlign<float>(x2Reg, srcRow + kHalfCols + offset);
            LoadAlign<float>(b1Reg, biasUb + offset);
            LoadAlign<float>(b2Reg, biasUb + kHalfCols + offset);
            Add(x1Reg, x1Reg, b1Reg, pregFullB32);
            Add(x2Reg, x2Reg, b2Reg, pregFullB32);
            LoadAlign<float>(cReg, cRow + offset);
            LoadAlign<float>(sReg, sRow + offset);
            Mul(tAReg, x2Reg, sReg, pregFullB32);
            Mul(tBReg, x1Reg, sReg, pregFullB32);
            Mul(o1Reg, x1Reg, cReg, pregFullB32);
            Sub(o1Reg, o1Reg, tAReg, pregFullB32);
            Mul(o2Reg, x2Reg, cReg, pregFullB32);
            Add(o2Reg, o2Reg, tBReg, pregFullB32);
            Muls(o1Reg, o1Reg, scale, pregFullB32);
            Muls(o2Reg, o2Reg, scale, pregFullB32);
            Cast<ElementO, float, castTraitB32ToB16>(d1Reg, o1Reg, pregFullB32);
            StoreAlign<ElementO, StoreDist::DIST_PACK_B32>(dstRow + offset, d1Reg, pregFullB32);
            Cast<ElementO, float, castTraitB32ToB16>(d2Reg, o2Reg, pregFullB32);
            StoreAlign<ElementO, StoreDist::DIST_PACK_B32>(
                dstRow + kHalfCols + offset, d2Reg, pregFullB32);
        }
        if (hasTail) {
            uint32_t offset = static_cast<uint32_t>(fullLoops) * vlSize;
            LoadAlign<float>(x1Reg, srcRow + offset);
            LoadAlign<float>(x2Reg, srcRow + kHalfCols + offset);
            LoadAlign<float>(b1Reg, biasUb + offset);
            LoadAlign<float>(b2Reg, biasUb + kHalfCols + offset);
            Add(x1Reg, x1Reg, b1Reg, pregTailB32);
            Add(x2Reg, x2Reg, b2Reg, pregTailB32);
            LoadAlign<float>(cReg, cRow + offset);
            LoadAlign<float>(sReg, sRow + offset);
            Mul(tAReg, x2Reg, sReg, pregTailB32);
            Mul(tBReg, x1Reg, sReg, pregTailB32);
            Mul(o1Reg, x1Reg, cReg, pregTailB32);
            Sub(o1Reg, o1Reg, tAReg, pregTailB32);
            Mul(o2Reg, x2Reg, cReg, pregTailB32);
            Add(o2Reg, o2Reg, tBReg, pregTailB32);
            Muls(o1Reg, o1Reg, scale, pregTailB32);
            Muls(o2Reg, o2Reg, scale, pregTailB32);
            Cast<ElementO, float, castTraitB32ToB16>(d1Reg, o1Reg, pregTailB32);
            StoreAlign<ElementO, StoreDist::DIST_PACK_B32>(dstRow + offset, d1Reg, pregTailB32);
            Cast<ElementO, float, castTraitB32ToB16>(d2Reg, o2Reg, pregTailB32);
            StoreAlign<ElementO, StoreDist::DIST_PACK_B32>(
                dstRow + kHalfCols + offset, d2Reg, pregTailB32);
        }
    }
}

CATLASS_DEVICE_SIMD_VF void CastBiasVf(
    __ubuf__ ElementO* dstUb, __ubuf__ ElementMmOut* srcUb,
    __ubuf__ ElementMmOut* biasUb,
    uint32_t rows, uint32_t dstRowStride, uint32_t srcRowStride)
{
    using namespace AscendC::Reg;
    static constexpr CastTrait castTraitB32ToB16 = {
        RegLayout::ZERO, SatMode::NO_SAT, MaskMergeMode::ZEROING, AscendC::RoundMode::CAST_RINT};
    const uint16_t vlSize = static_cast<uint16_t>(AscendC::GetVecLen() / sizeof(float));
    const uint16_t fullLoops = static_cast<uint16_t>(kHeadDim / vlSize);
    const uint32_t tail = kHeadDim - static_cast<uint32_t>(fullLoops) * vlSize;
    const bool hasTail = tail > 0;
    MaskReg pregFullB32 = CreateMask<float, MaskPattern::ALL>();
    uint32_t tailCount = tail;
    MaskReg pregTailB32 = UpdateMask<float>(tailCount);
    RegTensor<float> xReg;
    RegTensor<float> bReg;
    RegTensor<ElementO> dReg;
    for (uint32_t rowIdx = 0; rowIdx < rows; ++rowIdx) {
        __ubuf__ float* srcRow = srcUb + rowIdx * srcRowStride;
        __ubuf__ ElementO* dstRow = dstUb + rowIdx * dstRowStride;
        for (uint16_t loopIdx = 0; loopIdx < fullLoops; ++loopIdx) {
            uint32_t offset = static_cast<uint32_t>(loopIdx) * vlSize;
            LoadAlign<float>(xReg, srcRow + offset);
            LoadAlign<float>(bReg, biasUb + offset);
            Add(xReg, xReg, bReg, pregFullB32);
            Cast<ElementO, float, castTraitB32ToB16>(dReg, xReg, pregFullB32);
            StoreAlign<ElementO, StoreDist::DIST_PACK_B32>(dstRow + offset, dReg, pregFullB32);
        }
        if (hasTail) {
            uint32_t offset = static_cast<uint32_t>(fullLoops) * vlSize;
            LoadAlign<float>(xReg, srcRow + offset);
            LoadAlign<float>(bReg, biasUb + offset);
            Add(xReg, xReg, bReg, pregTailB32);
            Cast<ElementO, float, castTraitB32ToB16>(dReg, xReg, pregTailB32);
            StoreAlign<ElementO, StoreDist::DIST_PACK_B32>(dstRow + offset, dReg, pregTailB32);
        }
    }
}
#endif
#endif

#ifdef __DAV_VEC__
// Pre-norm stage fused into the action QKV kernel: computes
//   hidden     = bf16(bf16(x * gate) + residual)
//   normalized = bf16((hidden / rms(hidden)) * weight)
// for the deferred post-MLP gated residual of the previous layer, then the
// AIVs barrier with the Cube before the QKV GEMM reads `out` (normalized).
CATLASS_DEVICE void RunNorm(
    GM_ADDR x, GM_ADDR residual, GM_ADDR gate, GM_ADDR weight,
    GM_ADDR hidden, GM_ADDR out, float eps, uint32_t mode)
{
    constexpr uint32_t kMaxRows = 3;
    constexpr uint32_t kCols = 1024;
    constexpr uint32_t kRowBytes = kCols * sizeof(bfloat16_t);
    constexpr uint32_t kFpRowBytes = kCols * sizeof(float);
    Arch::Resource<ArchTag> resource;
    uint32_t worker = AscendC::GetBlockIdx();
    uint32_t rowStart;
    uint32_t nrows;
    if (worker < 10u) {
        rowStart = worker * 3u;
        nrows = 3u;
    } else {
        rowStart = 30u + (worker - 10u) * 2u;
        nrows = 2u;
    }
    uint32_t elems = nrows * kCols;
    auto bx = resource.ubBuf.GetBufferByByte<bfloat16_t>(0);
    auto by = resource.ubBuf.GetBufferByByte<bfloat16_t>(kMaxRows * kRowBytes);
    auto bt = resource.ubBuf.GetBufferByByte<bfloat16_t>(2 * kMaxRows * kRowBytes);
    auto bo = resource.ubBuf.GetBufferByByte<bfloat16_t>(3 * kMaxRows * kRowBytes);
    auto bl = resource.ubBuf.GetBufferByByte<bfloat16_t>(4 * kMaxRows * kRowBytes);
    auto bg = resource.ubBuf.GetBufferByByte<bfloat16_t>(5 * kMaxRows * kRowBytes);
    auto bw = resource.ubBuf.GetBufferByByte<bfloat16_t>(6 * kMaxRows * kRowBytes);
    uint32_t fpBase = 6 * kMaxRows * kRowBytes + kRowBytes;
    auto bf = resource.ubBuf.GetBufferByByte<float>(fpBase);
    auto bg32 = resource.ubBuf.GetBufferByByte<float>(fpBase + kMaxRows * kFpRowBytes);
    auto br = resource.ubBuf.GetBufferByByte<float>(fpBase + 2 * kMaxRows * kFpRowBytes);
    auto bsq = resource.ubBuf.GetBufferByByte<float>(fpBase + 3 * kMaxRows * kFpRowBytes);
    auto bw32 = resource.ubBuf.GetBufferByByte<float>(fpBase + 4 * kMaxRows * kFpRowBytes);
    auto bred = resource.ubBuf.GetBufferByByte<float>(fpBase + 4 * kMaxRows * kFpRowBytes + kFpRowBytes);
    auto lx = bx; auto ly = by; auto lh = bt; auto ln = bo; auto lg = bg; auto lw = bw;
    auto f = bf; auto g = bg32; auto r = br; auto sq = bsq; auto w = bw32; auto red = bred;

    AscendC::GlobalTensor<bfloat16_t> GX, GY, GG, GW, GH, GO;
    GX.SetGlobalBuffer((__gm__ bfloat16_t*)x);
    GY.SetGlobalBuffer((__gm__ bfloat16_t*)residual);
    GG.SetGlobalBuffer((__gm__ bfloat16_t*)gate);
    GW.SetGlobalBuffer((__gm__ bfloat16_t*)weight);
    GH.SetGlobalBuffer((__gm__ bfloat16_t*)hidden);
    GO.SetGlobalBuffer((__gm__ bfloat16_t*)out);
    uint32_t off = rowStart * kCols;
    AscendC::DataCopy(lx, GX[off], elems);
    AscendC::DataCopy(lw, GW, kCols);
    if (mode == 1u) {
        AscendC::DataCopy(ly, GY[off], elems);
        AscendC::DataCopy(lg, GG, kCols);
        for (uint32_t rw = 1; rw < nrows; ++rw) {
            AscendC::DataCopy(lg[rw * kCols], GG, kCols);
        }
    }
    AscendC::PipeBarrier<PIPE_ALL>();
    AscendC::Cast(f, lx, AscendC::RoundMode::CAST_NONE, elems);
    if (mode == 1u) {
        AscendC::Cast(r, ly, AscendC::RoundMode::CAST_NONE, elems);
        AscendC::Cast(g, lg, AscendC::RoundMode::CAST_NONE, elems);
        AscendC::Cast(w, lw, AscendC::RoundMode::CAST_NONE, kCols);
        AscendC::Mul(f, f, g, elems);
        AscendC::Cast(lh, f, AscendC::RoundMode::CAST_RINT, elems);
        AscendC::Cast(f, lh, AscendC::RoundMode::CAST_NONE, elems);
        AscendC::Add(f, f, r, elems);
        AscendC::Cast(lh, f, AscendC::RoundMode::CAST_RINT, elems);
        AscendC::Cast(f, lh, AscendC::RoundMode::CAST_NONE, elems);
    } else {
        AscendC::Cast(w, lw, AscendC::RoundMode::CAST_NONE, kCols);
    }
    AscendC::Mul(sq, f, f, elems);
    AscendC::PipeBarrier<PIPE_V>();
    for (uint32_t rw = 0; rw < nrows; ++rw) {
        uint32_t ro = rw * kCols;
        AscendC::ReduceSum(red, sq[ro], sq[ro], kCols);
        AscendC::PipeBarrier<PIPE_V>();
        float denom = red.GetValue(0) / static_cast<float>(kCols) + eps;
        float inv = 1.0f / sqrt(denom);
        AscendC::Muls(f[ro], f[ro], inv, kCols);
        AscendC::Mul(sq[ro], f[ro], w, kCols);
        AscendC::Cast(ln[ro], sq[ro], AscendC::RoundMode::CAST_RINT, kCols);
    }
    AscendC::PipeBarrier<PIPE_ALL>();
    if (mode == 1u) {
        AscendC::DataCopy(GH[off], lh, elems);
    }
    AscendC::DataCopy(GO[off], ln, elems);
    AscendC::PipeBarrier<PIPE_ALL>();
}

CATLASS_DEVICE void RunVec(GM_ADDR bias, GM_ADDR cos, GM_ADDR sin, GM_ADDR q, GM_ADDR k, GM_ADDR v)
{
    Arch::Resource<ArchTag> resource;
    AscendC::GlobalTensor<bfloat16_t> gmBias;
    gmBias.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(bias));
    AscendC::GlobalTensor<float> gmCos;
    gmCos.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(cos));
    AscendC::GlobalTensor<float> gmSin;
    gmSin.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(sin));
    AscendC::GlobalTensor<ElementO> gmQ;
    gmQ.SetGlobalBuffer(reinterpret_cast<__gm__ ElementO*>(q));
    AscendC::GlobalTensor<ElementO> gmK;
    gmK.SetGlobalBuffer(reinterpret_cast<__gm__ ElementO*>(k));
    AscendC::GlobalTensor<ElementO> gmV;
    gmV.SetGlobalBuffer(reinterpret_cast<__gm__ ElementO*>(v));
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
        uint32_t nTile = coord.n();
        auto biasBf = resource.ubBuf.GetBufferByByte<bfloat16_t>(kBiasBfOffset);
        auto biasFp = resource.ubBuf.GetBufferByByte<float>(kBiasFpOffset);
        AscendC::DataCopyExtParams biasParams{
            1, static_cast<uint32_t>(kHeadDim * sizeof(bfloat16_t)), 0, 0, 0};
        AscendC::DataCopyPadExtParams<bfloat16_t> biasPad{false, 0, 0, 0};
        AscendC::DataCopyPad(biasBf, gmBias[nTile * kHeadDim], biasParams, biasPad);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        AscendC::Cast(biasFp, biasBf, AscendC::RoundMode::CAST_NONE, kHeadDim);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::CrossCoreWaitFlag<kCrossCoreSyncMode4, PIPE_V>(kAicToAivFlag + ubStage);

        uint32_t roundCols = RoundUp<16>(actualShape.n());
        uint32_t subRowLen = (actualShape.m() + subNum - 1) / subNum;
        uint32_t subRowStart = subIdx * subRowLen;
        bool rope = nTile < kQHeads + 1;
        if (subRowStart < actualShape.m()) {
            uint32_t subRowsAll = actualShape.m() - subRowStart;
            if (subRowsAll > subRowLen) subRowsAll = subRowLen;
            uint32_t rowStart = coord.m() * kL1M + subRowStart;
            auto srcStage = resource.ubBuf.GetBufferByByte<float>(ubStage * kStageBytes);
            auto dstStage = resource.ubBuf.GetBufferByByte<ElementO>(kDstOffset);
            __ubuf__ float* biasPtr = (__ubuf__ float*)biasFp.GetPhyAddr();
            for (uint32_t cstart = 0; cstart < subRowsAll; cstart += kRowChunk) {
                uint32_t rowsChunk = subRowsAll - cstart;
                if (rowsChunk > kRowChunk) rowsChunk = kRowChunk;
                uint32_t chunkRowStart = rowStart + cstart;
                if (rope) {
                    auto cosUb = resource.ubBuf.GetBufferByByte<float>(kCosOffset);
                    auto sinUb = resource.ubBuf.GetBufferByByte<float>(kSinOffset);
                    AscendC::DataCopyExtParams csParams{
                        static_cast<uint16_t>(rowsChunk),
                        kHalfCols * static_cast<uint32_t>(sizeof(float)),
                        (kHeadDim - kHalfCols) * static_cast<uint32_t>(sizeof(float)),
                        0, 0};
                    AscendC::DataCopyPadExtParams<float> csPad{false, 0, 0, 0};
                    AscendC::DataCopyPad(
                        cosUb, gmCos[chunkRowStart * kHeadDim], csParams, csPad);
                    AscendC::DataCopyPad(
                        sinUb, gmSin[chunkRowStart * kHeadDim], csParams, csPad);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
                }
                __ubuf__ float* srcPtr =
                    (__ubuf__ float*)srcStage.GetPhyAddr() + cstart * kHeadDim;
                __ubuf__ ElementO* dstPtr =
                    (__ubuf__ ElementO*)dstStage.GetPhyAddr();
                if (rope) {
                    auto cosUb = resource.ubBuf.GetBufferByByte<float>(kCosOffset);
                    auto sinUb = resource.ubBuf.GetBufferByByte<float>(kSinOffset);
                    __ubuf__ float* cosPtr = (__ubuf__ float*)cosUb.GetPhyAddr();
                    __ubuf__ float* sinPtr = (__ubuf__ float*)sinUb.GetPhyAddr();
                    // Fold the 1/sqrt(256)=1/16 attention scale into Q heads only.
                    float qScale = (nTile < kQHeads) ? 0.0625f : 1.0f;
                    RopeBiasVf(dstPtr, srcPtr, biasPtr, cosPtr, sinPtr, rowsChunk, kHeadDim,
                               kHeadDim, kHalfCols, qScale);
                } else {
                    CastBiasVf(dstPtr, srcPtr, biasPtr, rowsChunk, kHeadDim, kHeadDim);
                }
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                if (nTile < kQHeads) {
                    AscendC::DataCopyExtParams outParams{
                        static_cast<uint16_t>(rowsChunk),
                        kHeadDim * static_cast<uint32_t>(sizeof(ElementO)),
                        0,
                        (kQHeads * kHeadDim - kHeadDim) *
                            static_cast<uint32_t>(sizeof(ElementO)),
                        0};
                    AscendC::DataCopyPad(
                        gmQ[(static_cast<uint64_t>(chunkRowStart) * kQHeads + nTile) *
                            kHeadDim],
                        dstStage, outParams);
                } else if (nTile == kQHeads) {
                    AscendC::DataCopyExtParams outParams{
                        static_cast<uint16_t>(rowsChunk),
                        kHeadDim * static_cast<uint32_t>(sizeof(ElementO)),
                        0, 0, 0};
                    AscendC::DataCopyPad(
                        gmK[static_cast<uint64_t>(chunkRowStart) * kHeadDim],
                        dstStage, outParams);
                } else {
                    AscendC::DataCopyExtParams outParams{
                        static_cast<uint16_t>(rowsChunk),
                        kHeadDim * static_cast<uint32_t>(sizeof(ElementO)),
                        0, 0, 0};
                    AscendC::DataCopyPad(
                        gmV[static_cast<uint64_t>(chunkRowStart) * kHeadDim],
                        dstStage, outParams);
                }
            }
        }
        AscendC::CrossCoreSetFlag<kCrossCoreSyncMode4, PIPE_MTE3>(kAivToAicFlag + ubStage);
    }
    AscendC::PipeBarrier<PIPE_ALL>();
}
#endif
}  // namespace

extern "C" __global__ __aicore__ void action_qkv_rope_kernel(
    GM_ADDR input, GM_ADDR weight, GM_ADDR bias, GM_ADDR cos, GM_ADDR sin,
    GM_ADDR q, GM_ADDR k, GM_ADDR v,
    GM_ADDR nx, GM_ADDR nresidual, GM_ADDR ngate, GM_ADDR nweight, GM_ADDR nhidden,
    uint32_t do_norm, float eps)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
#ifdef __DAV_CUBE__
    RunCube(input, weight, do_norm);
#elif defined(__DAV_VEC__)
    if (do_norm) {
        RunNorm(nx, nresidual, ngate, nweight, nhidden, input, eps, do_norm);
        AscendC::SyncAll<false>();
    }
    RunVec(bias, cos, sin, q, k, v);
#endif
}

#ifndef ASCENDC_CPU_DEBUG
extern "C" int launch_action_qkv_rope(
    void* stream, void* input, void* weight, void* bias, void* cos, void* sin,
    void* q, void* k, void* v)
{
    action_qkv_rope_kernel<<<10, nullptr, stream>>>(
        input, weight, bias, cos, sin, q, k, v,
        nullptr, nullptr, nullptr, nullptr, nullptr, 0u, 0.0f);
    return 0;
}

extern "C" int launch_action_norm_qkv_rope(
    void* stream, void* input, void* weight, void* bias, void* cos, void* sin,
    void* q, void* k, void* v,
    void* x, void* residual, void* gate, void* nweight, void* hidden, float eps)
{
    action_qkv_rope_kernel<<<10, nullptr, stream>>>(
        input, weight, bias, cos, sin, q, k, v,
        x, residual, gate, nweight, hidden, 1u, eps);
    return 0;
}

extern "C" int launch_action_norm_only_qkv_rope(
    void* stream, void* input, void* weight, void* bias, void* cos, void* sin,
    void* q, void* k, void* v, void* x, void* nweight, float eps)
{
    action_qkv_rope_kernel<<<10, nullptr, stream>>>(
        input, weight, bias, cos, sin, q, k, v,
        x, nullptr, nullptr, nweight, nullptr, 2u, eps);
    return 0;
}
#endif
