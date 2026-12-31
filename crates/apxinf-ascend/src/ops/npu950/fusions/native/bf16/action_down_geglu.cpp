// Fuse the action-expert GeGLU activation [50,8192] -> [50,4096] into the
// following down projection [50,4096]@[4096,1024] -> [50,1024] with one 950
// MIX AIC+AIV launch. The paired AIVs compute gelu(gate)*up in FP32 from the
// raw gate/up GEMM output (viewed as [400,1024] = 400 rows of
// [gate_chunk(512) | up_chunk(512)]) and write the canonical [50,4096]
// activation; the Cube prefetches the first weight stages, barriers with the
// AIVs, then runs the CATLASS down-projection GEMM and casts the FP32 tiles to
// canonical BF16 output via the L0C->UB SPLIT_M epilogue.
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
constexpr uint32_t kHidden = 4096;
constexpr uint32_t kWidth = 1024;
constexpr uint32_t kL1M = 64;
constexpr uint32_t kL1N = 64;
constexpr uint32_t kL1K = 256;
constexpr uint32_t kL0K = 256;
constexpr uint32_t kUbStages = 2;
constexpr uint32_t kMaxSubRows = kL1M / 2;
constexpr uint32_t kRowChunk = 32;
constexpr uint32_t kStageBytes = kMaxSubRows * kL1N * sizeof(float);
constexpr uint32_t kDstOffset = kUbStages * kStageBytes;
constexpr uint32_t kDstBytes = kRowChunk * kL1N * sizeof(bfloat16_t);
static_assert(kDstOffset + kDstBytes <= ArchTag::UB_SIZE, "UB overflow");

using LayoutTagA = layout::RowMajor;
using LayoutTagB = layout::zN;
using LayoutTagO = layout::RowMajor;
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

using DispatchPolicy = Gemm::MmadPreloadAsyncWithCallback<
    ArchTag, kPreloadStages, kL1AStages, kL1BStages, kL0AStages, kL0BStages, kL0CStages,
    kEnableUnitFlag, kEnableShuffleK, kUseHf32, kEnableL1Resident>;
using L1TileShape = Shape<Int<kL1M>, Int<kL1N>, Int<kL1K>>;
using L0TileShape = Shape<Int<kL1M>, Int<kL1N>, Int<kL0K>>;
using TileCopy = Gemm::Tile::PackedTileCopyTla<
    ArchTag, ElementA, LayoutTagA, ElementB, LayoutTagB, ElementO, LayoutTagO>;
using BlockMmadTla = Gemm::Block::BlockMmadTla<
    DispatchPolicy, L1TileShape, L0TileShape, ElementA, ElementB, ElementO, void, TileCopy>;
using BlockScheduler = Gemm::Block::GemmIdentityBlockSwizzle<3, 1>;

constexpr uint16_t kCrossCoreSyncMode4 = 4;
constexpr uint16_t kAivToAicFlag = 6;
constexpr uint16_t kAicToAivFlag = 8;
constexpr uint16_t kFlagIdMax = 16;

#ifdef __DAV_CUBE__
CATLASS_DEVICE void RunCube(GM_ADDR input, GM_ADDR weight, GM_ADDR out)
{
    Arch::Resource<ArchTag> resource;
    BlockMmadTla blockMmad(resource);
    AscendC::GlobalTensor<ElementA> gmA;
    gmA.SetGlobalBuffer(reinterpret_cast<__gm__ ElementA*>(input));
    AscendC::GlobalTensor<ElementB> gmB;
    gmB.SetGlobalBuffer(reinterpret_cast<__gm__ ElementB*>(weight));
    AscendC::GlobalTensor<ElementO> gmO;
    gmO.SetGlobalBuffer(reinterpret_cast<__gm__ ElementO*>(out));
    auto layoutA = MakeLayout<ElementA, LayoutTagA>(kRows, kHidden);
    auto layoutB = MakeLayout<ElementB, LayoutTagB>(kHidden, kWidth);
    auto layoutO = MakeLayout<ElementO, LayoutTagO>(kRows, kWidth);
    auto tensorA = MakeTensor(gmA, layoutA, Arch::PositionGM{});
    auto tensorB = MakeTensor(gmB, layoutB, Arch::PositionGM{});
    auto tensorO = MakeTensor(gmO, layoutO, Arch::PositionGM{});
    using TensorO = decltype(tensorO);

    BlockScheduler scheduler({kRows, kWidth, kHidden}, MakeCoord(kL1M, kL1N));
    uint32_t coreIdx = AscendC::GetBlockIdx() / AscendC::GetSubBlockNum();
    uint32_t coreNum = AscendC::GetBlockNum();
    bool firstTile = true;
    for (uint32_t tile = coreIdx; tile < scheduler.GetCoreLoops(); tile += coreNum) {
        auto coord = scheduler.GetBlockCoord(tile);
        auto actualShape = scheduler.GetActualBlockShape(coord);
        auto tileA = tla::GetTile(
            tensorA, tla::MakeCoord(coord.m() * kL1M, coord.k() * kL1K),
            tla::MakeShape(actualShape.m(), actualShape.k()));
        auto tileB = tla::GetTile(
            tensorB, tla::MakeCoord(coord.k() * kL1K, coord.n() * kL1N),
            tla::MakeShape(actualShape.k(), actualShape.n()));
        auto tileO = tla::GetTile(
            tensorO, tla::MakeCoord(coord.m() * kL1M, coord.n() * kL1N),
            tla::MakeShape(actualShape.m(), actualShape.n()));
        if (firstTile) {
            blockMmad.PreloadB(tileB, actualShape);
            AscendC::SyncAll<false>();
            firstTile = false;
        }
        blockMmad(tileA, tileB, tileO, actualShape);
    }
    blockMmad.template SynchronizeBlock<TensorO>();
    AscendC::PipeBarrier<PIPE_ALL>();
}
#endif

#ifdef __DAV_VEC__
// GeGLU prologue: raw gate_up [400,1024] (400 rows of [gate(512)|up(512)])
// -> canonical activated [400,512] = [50,4096]. 32 AIV workers split the 400
// rows (16 x 13 + 16 x 12). Output BF16 uses the same CAST_RINT point as the
// standalone aclnnGeluMul lane.
#if (defined(CATLASS_ARCH) && CATLASS_ARCH == 3510)
CATLASS_DEVICE_SIMD_VF void GegluRawVf(
    __ubuf__ ElementO* dstUb, __ubuf__ float* srcUb,
    uint32_t rows, uint32_t outCols, uint32_t srcRowStride)
{
    using namespace AscendC::Reg;
    static constexpr CastTrait castTraitB32ToB16 = {
        RegLayout::ZERO, SatMode::NO_SAT, MaskMergeMode::ZEROING, AscendC::RoundMode::CAST_RINT};
    const uint16_t vlSize = static_cast<uint16_t>(AscendC::GetVecLen() / sizeof(float));
    const uint16_t fullLoops = static_cast<uint16_t>(outCols / vlSize);
    const uint32_t tail = outCols - static_cast<uint32_t>(fullLoops) * vlSize;
    const bool hasTail = tail > 0;
    MaskReg pregFullB32 = CreateMask<float, MaskPattern::ALL>();
    uint32_t tailCount = tail;
    MaskReg pregTailB32 = UpdateMask<float>(tailCount);
    RegTensor<float> gReg;
    RegTensor<float> uReg;
    RegTensor<float> tReg;
    RegTensor<float> sReg;
    RegTensor<ElementO> dstVreg;
    for (uint32_t rowIdx = 0; rowIdx < rows; ++rowIdx) {
        __ubuf__ float* gRow = srcUb + rowIdx * srcRowStride;
        __ubuf__ float* uRow = gRow + outCols;
        __ubuf__ ElementO* dstRow = dstUb + rowIdx * outCols;
        for (uint16_t loopIdx = 0; loopIdx < fullLoops; ++loopIdx) {
            uint32_t offset = static_cast<uint32_t>(loopIdx) * vlSize;
            LoadAlign<float>(gReg, gRow + offset);
            LoadAlign<float>(uReg, uRow + offset);
            Mul(tReg, gReg, gReg, pregFullB32);
            Mul(tReg, tReg, gReg, pregFullB32);
            Muls(tReg, tReg, 0.044715f, pregFullB32);
            Add(tReg, tReg, gReg, pregFullB32);
            Muls(tReg, tReg, -1.595769121f, pregFullB32);
            Exp(tReg, tReg, pregFullB32);
            Adds(tReg, tReg, 1.0f, pregFullB32);
            Div(sReg, gReg, tReg, pregFullB32);
            Mul(sReg, sReg, uReg, pregFullB32);
            Cast<ElementO, float, castTraitB32ToB16>(dstVreg, sReg, pregFullB32);
            StoreAlign<ElementO, StoreDist::DIST_PACK_B32>(dstRow + offset, dstVreg, pregFullB32);
        }
        if (hasTail) {
            uint32_t offset = static_cast<uint32_t>(fullLoops) * vlSize;
            LoadAlign<float>(gReg, gRow + offset);
            LoadAlign<float>(uReg, uRow + offset);
            Mul(tReg, gReg, gReg, pregTailB32);
            Mul(tReg, tReg, gReg, pregTailB32);
            Muls(tReg, tReg, 0.044715f, pregTailB32);
            Add(tReg, tReg, gReg, pregTailB32);
            Muls(tReg, tReg, -1.595769121f, pregTailB32);
            Exp(tReg, tReg, pregTailB32);
            Adds(tReg, tReg, 1.0f, pregTailB32);
            Div(sReg, gReg, tReg, pregTailB32);
            Mul(sReg, sReg, uReg, pregTailB32);
            Cast<ElementO, float, castTraitB32ToB16>(dstVreg, sReg, pregTailB32);
            StoreAlign<ElementO, StoreDist::DIST_PACK_B32>(dstRow + offset, dstVreg, pregTailB32);
        }
    }
}
#endif

CATLASS_DEVICE void RunGegluPro(GM_ADDR gateUp, GM_ADDR bias, GM_ADDR activated)
{
    constexpr uint32_t kMaxRows = 13;
    constexpr uint32_t kInCols = 1024;
    constexpr uint32_t kOutCols = 512;
    constexpr uint32_t kInBytes = kMaxRows * kInCols * sizeof(bfloat16_t);
    constexpr uint32_t kOutBytes = kMaxRows * kOutCols * sizeof(bfloat16_t);
    constexpr uint32_t kFpBytes = kMaxRows * kInCols * sizeof(float);
    constexpr uint32_t kScratch = kOutCols * sizeof(float);
    constexpr uint32_t kBiasBfOffset = kInBytes + kOutBytes + kFpBytes + 2 * kScratch;
    constexpr uint32_t kBiasBfBytes = 8 * kInCols * sizeof(bfloat16_t);
    constexpr uint32_t kBiasFpOffset = kBiasBfOffset + kBiasBfBytes;
    constexpr uint32_t kBiasFpBytes = 8 * kInCols * sizeof(float);
    static_assert(kBiasFpOffset + kBiasFpBytes <= ArchTag::UB_SIZE, "UB overflow");
    Arch::Resource<ArchTag> resource;
    auto bx = resource.ubBuf.GetBufferByByte<bfloat16_t>(0);
    auto bo = resource.ubBuf.GetBufferByByte<bfloat16_t>(kInBytes);
    auto f = resource.ubBuf.GetBufferByByte<float>(kInBytes + kOutBytes);
    auto s1 = resource.ubBuf.GetBufferByByte<float>(kInBytes + kOutBytes + kFpBytes);
    auto s2 = resource.ubBuf.GetBufferByByte<float>(kInBytes + kOutBytes + kFpBytes + kScratch);
    auto bb = resource.ubBuf.GetBufferByByte<bfloat16_t>(kBiasBfOffset);
    auto fb = resource.ubBuf.GetBufferByByte<float>(kBiasFpOffset);
    AscendC::GlobalTensor<bfloat16_t> GIn, GOut, GBias;
    GIn.SetGlobalBuffer((__gm__ bfloat16_t*)gateUp);
    GOut.SetGlobalBuffer((__gm__ bfloat16_t*)activated);
    if (bias != nullptr) {
        GBias.SetGlobalBuffer((__gm__ bfloat16_t*)bias);
    }

    uint32_t worker = AscendC::GetBlockIdx();
    uint32_t rowStart, nrows;
    if (worker < 16u) {
        rowStart = worker * 13u;
        nrows = 13u;
    } else {
        rowStart = 208u + (worker - 16u) * 12u;
        nrows = 12u;
    }
    uint32_t inElems = nrows * kInCols;
    AscendC::DataCopy(bx, GIn[rowStart * kInCols], inElems);
    if (bias != nullptr) {
        AscendC::DataCopy(bb, GBias, 8 * kInCols);
    }
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    AscendC::Cast(f, bx, AscendC::RoundMode::CAST_NONE, inElems);
    if (bias != nullptr) {
        AscendC::Cast(fb, bb, AscendC::RoundMode::CAST_NONE, 8 * kInCols);
    }
    AscendC::PipeBarrier<PIPE_V>();
#if (defined(CATLASS_ARCH) && CATLASS_ARCH == 3510)
    if (bias == nullptr) {
        __ubuf__ float* fptr = (__ubuf__ float*)f.GetPhyAddr();
        __ubuf__ ElementO* boptr = (__ubuf__ ElementO*)bo.GetPhyAddr();
        GegluRawVf(boptr, fptr, nrows, kOutCols, kInCols);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID1);
        AscendC::DataCopy(GOut[rowStart * kOutCols], bo, nrows * kOutCols);
        AscendC::PipeBarrier<PIPE_ALL>();
        return;
    }
#endif
    for (uint32_t r = 0; r < nrows; ++r) {
        if (bias != nullptr) {
            uint32_t bi = ((rowStart + r) & 7u) * kInCols;
            AscendC::Add(f[r * kInCols], f[r * kInCols], fb[bi], kInCols);
        }
        auto g = f[r * kInCols];
        auto u = f[r * kInCols + kOutCols];
        AscendC::Mul(s1, g, g, kOutCols);
        AscendC::Mul(s1, s1, g, kOutCols);
        AscendC::Muls(s1, s1, 0.044715f, kOutCols);
        AscendC::Add(s1, s1, g, kOutCols);
        AscendC::Muls(s1, s1, 1.595769121f, kOutCols);
        AscendC::Muls(s1, s1, -1.0f, kOutCols);
        AscendC::Exp(s1, s1, kOutCols);
        AscendC::Adds(s1, s1, 1.0f, kOutCols);
        AscendC::Div(s2, g, s1, kOutCols);
        AscendC::Mul(s2, s2, u, kOutCols);
        AscendC::Cast(bo[r * kOutCols], s2, AscendC::RoundMode::CAST_RINT, kOutCols);
        AscendC::PipeBarrier<PIPE_V>();
    }
    AscendC::PipeBarrier<PIPE_ALL>();
    AscendC::DataCopy(GOut[rowStart * kOutCols], bo, nrows * kOutCols);
    AscendC::PipeBarrier<PIPE_ALL>();
}
#endif

}  // namespace

extern "C" __global__ __aicore__ void action_down_geglu_kernel(
    GM_ADDR gate_up, GM_ADDR bias, GM_ADDR activated, GM_ADDR weight, GM_ADDR out)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
#ifdef __DAV_CUBE__
    RunCube(activated, weight, out);
#elif defined(__DAV_VEC__)
    RunGegluPro(gate_up, bias, activated);
    AscendC::SyncAll<false>();
#endif
}

#ifndef ASCENDC_CPU_DEBUG
extern "C" int launch_action_down_geglu(
    void* stream, void* gate_up, void* bias, void* activated, void* weight, void* out)
{
    action_down_geglu_kernel<<<16, nullptr, stream>>>(gate_up, bias, activated, weight, out);
    return 0;
}
#endif
