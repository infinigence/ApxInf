// Fuse the LM QKV projection [951,2048]@[2048,2560] with QKV split + RoPE
// (and direct KV-cache writes) using a 950 MIX AIC+AIV kernel. The Cube runs
// a CATLASS BlockMmadTla loop over the RowMajor BF16 weight; the paired AIVs
// receive each [m, 256] tile straight from L0C via UB (SPLIT_M rows) and
// either apply half-layout RoPE (q heads 0..7, k head 8) or a plain BF16 cast
// (v head 9), writing canonical q [951,8,256] and KV rows into the caches.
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
constexpr uint32_t kRows = 951;
constexpr uint32_t kHidden = 2048;
constexpr uint32_t kWidth = 2560;
constexpr uint32_t kQHeads = 8;
constexpr uint32_t kHeadDim = 256;
constexpr uint32_t kHalfCols = kHeadDim / 2;
constexpr uint32_t kL1M = 192;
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
constexpr uint32_t kUbTotal = kSinOffset + kRowChunk * kHalfCols * sizeof(float);
static_assert(kUbTotal <= ArchTag::UB_SIZE, "UB overflow");

using LayoutTagA = layout::RowMajor;
using LayoutTagB = layout::zN;
using LayoutTagO = layout::RowMajor;
using LayoutTagMmOut = layout::RowMajor;
using ElementA = bfloat16_t;
using ElementB = bfloat16_t;
using ElementO = bfloat16_t;
using ElementMmOut = float;

constexpr uint32_t kPreloadStages = 1;
constexpr uint32_t kL1AStages = 2;
constexpr uint32_t kL1BStages = 2;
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

CATLASS_DEVICE void RunCube(GM_ADDR input, GM_ADDR weight)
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
CATLASS_DEVICE_SIMD_VF void RopeVf(
    __ubuf__ ElementO* dstUb, __ubuf__ ElementMmOut* srcUb,
    __ubuf__ float* cosUb, __ubuf__ float* sinUb,
    uint32_t rows, uint32_t dstRowStride, uint32_t srcRowStride, uint32_t csRowStride)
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
            LoadAlign<float>(cReg, cRow + offset);
            LoadAlign<float>(sReg, sRow + offset);
            Mul(tAReg, x2Reg, sReg, pregFullB32);
            Mul(tBReg, x1Reg, sReg, pregFullB32);
            Mul(o1Reg, x1Reg, cReg, pregFullB32);
            Sub(o1Reg, o1Reg, tAReg, pregFullB32);
            Mul(o2Reg, x2Reg, cReg, pregFullB32);
            Add(o2Reg, o2Reg, tBReg, pregFullB32);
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
            LoadAlign<float>(cReg, cRow + offset);
            LoadAlign<float>(sReg, sRow + offset);
            Mul(tAReg, x2Reg, sReg, pregTailB32);
            Mul(tBReg, x1Reg, sReg, pregTailB32);
            Mul(o1Reg, x1Reg, cReg, pregTailB32);
            Sub(o1Reg, o1Reg, tAReg, pregTailB32);
            Mul(o2Reg, x2Reg, cReg, pregTailB32);
            Add(o2Reg, o2Reg, tBReg, pregTailB32);
            Cast<ElementO, float, castTraitB32ToB16>(d1Reg, o1Reg, pregTailB32);
            StoreAlign<ElementO, StoreDist::DIST_PACK_B32>(dstRow + offset, d1Reg, pregTailB32);
            Cast<ElementO, float, castTraitB32ToB16>(d2Reg, o2Reg, pregTailB32);
            StoreAlign<ElementO, StoreDist::DIST_PACK_B32>(
                dstRow + kHalfCols + offset, d2Reg, pregTailB32);
        }
    }
}

CATLASS_DEVICE_SIMD_VF void CastVf(
    __ubuf__ ElementO* dstUb, __ubuf__ ElementMmOut* srcUb,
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
    RegTensor<ElementO> dReg;
    for (uint32_t rowIdx = 0; rowIdx < rows; ++rowIdx) {
        __ubuf__ float* srcRow = srcUb + rowIdx * srcRowStride;
        __ubuf__ ElementO* dstRow = dstUb + rowIdx * dstRowStride;
        for (uint16_t loopIdx = 0; loopIdx < fullLoops; ++loopIdx) {
            uint32_t offset = static_cast<uint32_t>(loopIdx) * vlSize;
            LoadAlign<float>(xReg, srcRow + offset);
            Cast<ElementO, float, castTraitB32ToB16>(dReg, xReg, pregFullB32);
            StoreAlign<ElementO, StoreDist::DIST_PACK_B32>(dstRow + offset, dReg, pregFullB32);
        }
        if (hasTail) {
            uint32_t offset = static_cast<uint32_t>(fullLoops) * vlSize;
            LoadAlign<float>(xReg, srcRow + offset);
            Cast<ElementO, float, castTraitB32ToB16>(dReg, xReg, pregTailB32);
            StoreAlign<ElementO, StoreDist::DIST_PACK_B32>(dstRow + offset, dReg, pregTailB32);
        }
    }
}
#endif
#endif

#ifdef __DAV_VEC__
CATLASS_DEVICE void RunVec(GM_ADDR cos, GM_ADDR sin, GM_ADDR q, GM_ADDR k, GM_ADDR v)
{
    Arch::Resource<ArchTag> resource;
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
    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID2);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID3);
    uint32_t loop = 0;
    for (uint32_t tile = coreIdx; tile < scheduler.GetCoreLoops(); tile += coreNum, ++loop) {
        auto coord = scheduler.GetBlockCoord(tile);
        auto actualShape = scheduler.GetActualBlockShape(coord);
        uint32_t ubStage = loop % kUbStages;
        uint32_t nTile = coord.n();
        uint32_t subRowLen = (actualShape.m() + subNum - 1) / subNum;
        uint32_t subRowStart = subIdx * subRowLen;
        bool rope = nTile < 9;
        AscendC::CrossCoreWaitFlag<kCrossCoreSyncMode4, PIPE_V>(kAicToAivFlag + ubStage);

        if (subRowStart < actualShape.m()) {
            uint32_t subRowsAll = actualShape.m() - subRowStart;
            if (subRowsAll > subRowLen) subRowsAll = subRowLen;
            uint32_t rowStart = coord.m() * kL1M + subRowStart;
            auto srcStage = resource.ubBuf.GetBufferByByte<float>(ubStage * kStageBytes);
            auto dstStage = resource.ubBuf.GetBufferByByte<ElementO>(kDstOffset);
            for (uint32_t cstart = 0; cstart < subRowsAll; cstart += kRowChunk) {
                uint32_t rowsChunk = subRowsAll - cstart;
                if (rowsChunk > kRowChunk) rowsChunk = kRowChunk;
                uint32_t chunkRowStart = rowStart + cstart;
                if (rope) {
                    auto cosUb = resource.ubBuf.GetBufferByByte<float>(kCosOffset);
                    auto sinUb = resource.ubBuf.GetBufferByByte<float>(kSinOffset);
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID3);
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
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID2);
                if (rope) {
                    auto cosUb = resource.ubBuf.GetBufferByByte<float>(kCosOffset);
                    auto sinUb = resource.ubBuf.GetBufferByByte<float>(kSinOffset);
                    __ubuf__ float* cosPtr = (__ubuf__ float*)cosUb.GetPhyAddr();
                    __ubuf__ float* sinPtr = (__ubuf__ float*)sinUb.GetPhyAddr();
                    RopeVf(dstPtr, srcPtr, cosPtr, sinPtr, rowsChunk, kHeadDim, kHeadDim,
                           kHalfCols);
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID3);
                } else {
                    CastVf(dstPtr, srcPtr, rowsChunk, kHeadDim, kHeadDim);
                }
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID1);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID1);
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
                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID2);
            }
        }
        AscendC::CrossCoreSetFlag<kCrossCoreSyncMode4, PIPE_MTE3>(kAivToAicFlag + ubStage);
    }
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID2);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID3);
    AscendC::PipeBarrier<PIPE_ALL>();
}
#endif
}  // namespace

extern "C" __global__ __aicore__ void lm_qkv_rope_kernel(
    GM_ADDR input, GM_ADDR weight, GM_ADDR cos, GM_ADDR sin,
    GM_ADDR q, GM_ADDR k, GM_ADDR v)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
#ifdef __DAV_CUBE__
    RunCube(input, weight);
#elif defined(__DAV_VEC__)
    RunVec(cos, sin, q, k, v);
#endif
}

#ifndef ASCENDC_CPU_DEBUG
extern "C" int launch_lm_qkv_rope(
    void* stream, void* input, void* weight, void* cos, void* sin,
    void* q, void* k, void* v)
{
    lm_qkv_rope_kernel<<<28, nullptr, stream>>>(input, weight, cos, sin, q, k, v);
    return 0;
}
#endif
