// Fuse the LM gate/up projection [951,2048]@[2048,32768] with GeGLU using a
// 950 MIX AIC+AIV kernel whose epilogue reads the GEMM tile straight from UB
// (L0C -> UB, SPLIT_M rows across the two paired AIVs). The weight columns are
// interleaved in 128-column chunks [gate_chunk | up_chunk] so each Cube tile
// of N=256 carries the complete pair for 128 output columns; the paired AIVs
// compute gelu(gate)*up in RegBase registers and write canonical [951,16384].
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
constexpr uint32_t kWidth = 16384;
constexpr uint32_t kGemmWidth = 2 * kWidth;
constexpr uint32_t kL1M = 192;
constexpr uint32_t kL1N = 256;
constexpr uint32_t kHalfCols = kL1N / 2;
constexpr uint32_t kL1K = 128;
constexpr uint32_t kL0K = 64;
constexpr uint32_t kUbStages = 2;
constexpr uint32_t kMaxSubRows = kL1M / 2;
constexpr uint32_t kStageBytes = kMaxSubRows * kL1N * sizeof(float);
static_assert(kUbStages * kStageBytes <= ArchTag::UB_SIZE, "UB overflow");

using LayoutTagA = layout::RowMajor;
using LayoutTagB = layout::RowMajor;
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
using BlockScheduler = Gemm::Block::GemmIdentityBlockSwizzle<5, 1>;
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
    auto layoutB = MakeLayout<ElementB, LayoutTagB>(kHidden, kGemmWidth);
    auto tensorA = MakeTensor(gmA, layoutA, Arch::PositionGM{});
    auto tensorB = MakeTensor(gmB, layoutB, Arch::PositionGM{});

    BlockScheduler scheduler({kRows, kGemmWidth, kHidden}, MakeCoord(kL1M, kL1N));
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
CATLASS_DEVICE_SIMD_VF void GegluVf(
    __ubuf__ ElementO* dstUb, __ubuf__ ElementMmOut* gateUb, __ubuf__ ElementMmOut* upUb,
    uint32_t rows, uint32_t cols, uint32_t dstRowStride, uint32_t srcRowStride)
{
    using namespace AscendC::Reg;
    static constexpr CastTrait castTraitB32ToB16 = {
        RegLayout::ZERO, SatMode::NO_SAT, MaskMergeMode::ZEROING, AscendC::RoundMode::CAST_RINT};
    static constexpr float POS_SQRT_EIGHT_OVER_PI = 1.595769121 * 0.044715;
    static constexpr float TANH_APPROX_FACTOR = 1 / 0.044715;
    const uint16_t vlSize = static_cast<uint16_t>(AscendC::GetVecLen() / sizeof(float));
    const uint16_t loops = AscendC::CeilDivision(cols, vlSize);
    MaskReg pregFullB32 = CreateMask<float, MaskPattern::ALL>();
    RegTensor<float> gateReg;
    RegTensor<float> upReg;
    RegTensor<float> computeVreg;
    RegTensor<float> geluScaleReg;
    RegTensor<ElementO> dstVreg;
    for (uint16_t rowIdx = 0; rowIdx < rows; ++rowIdx) {
        __ubuf__ ElementMmOut* gateRow = gateUb + rowIdx * srcRowStride;
        __ubuf__ ElementMmOut* upRow = upUb + rowIdx * srcRowStride;
        __ubuf__ ElementO* dstRow = dstUb + rowIdx * dstRowStride;
        for (uint16_t loopIdx = 0; loopIdx < loops; ++loopIdx) {
            uint32_t offset = loopIdx * vlSize;
            LoadAlign<float>(gateReg, gateRow + offset);
            LoadAlign<float>(upReg, upRow + offset);
            Mul(computeVreg, gateReg, gateReg, pregFullB32);
            Mul(computeVreg, computeVreg, gateReg, pregFullB32);
            Axpy(computeVreg, gateReg, TANH_APPROX_FACTOR, pregFullB32);
            Muls(computeVreg, computeVreg, POS_SQRT_EIGHT_OVER_PI, pregFullB32);
            Mins(geluScaleReg, computeVreg, 0.0f, pregFullB32);
            Exp(geluScaleReg, geluScaleReg, pregFullB32);
            Abs(computeVreg, computeVreg, pregFullB32);
            Muls(computeVreg, computeVreg, -1.0f, pregFullB32);
            Exp(computeVreg, computeVreg, pregFullB32);
            Adds(computeVreg, computeVreg, 1.0f, pregFullB32);
            Div(computeVreg, gateReg, computeVreg, pregFullB32);
            Mul(computeVreg, computeVreg, geluScaleReg, pregFullB32);
            Mul(computeVreg, computeVreg, upReg, pregFullB32);
            Cast<ElementO, float, castTraitB32ToB16>(dstVreg, computeVreg, pregFullB32);
            StoreAlign<ElementO, StoreDist::DIST_PACK_B32>(dstRow + offset, dstVreg, pregFullB32);
        }
    }
}
#endif
#endif

#ifdef __DAV_VEC__
CATLASS_DEVICE void RunVec(GM_ADDR output)
{
    Arch::Resource<ArchTag> resource;
    AscendC::GlobalTensor<ElementO> gmO;
    gmO.SetGlobalBuffer(reinterpret_cast<__gm__ ElementO*>(output));
    for (uint32_t stage = 0; stage < kUbStages; ++stage) {
        AscendC::CrossCoreSetFlag<kCrossCoreSyncMode4, PIPE_MTE3>(kAivToAicFlag + stage);
    }
    BlockScheduler scheduler({kRows, kGemmWidth, kHidden}, MakeCoord(kL1M, kL1N));
    uint32_t coreIdx = AscendC::GetBlockIdx() / AscendC::GetSubBlockNum();
    uint32_t coreNum = AscendC::GetBlockNum();
    uint32_t subIdx = AscendC::GetSubBlockIdx();
    uint32_t subNum = AscendC::GetSubBlockNum();
    uint32_t loop = 0;
    for (uint32_t tile = coreIdx; tile < scheduler.GetCoreLoops(); tile += coreNum, ++loop) {
        auto coord = scheduler.GetBlockCoord(tile);
        auto actualShape = scheduler.GetActualBlockShape(coord);
        uint32_t ubStage = loop % kUbStages;
        AscendC::CrossCoreWaitFlag<kCrossCoreSyncMode4, PIPE_V>(kAicToAivFlag + ubStage);

        uint32_t roundCols = RoundUp<16>(actualShape.n());
        uint32_t subRowLen = (actualShape.m() + subNum - 1) / subNum;
        uint32_t subRowStart = subIdx * subRowLen;
        if (subRowStart < actualShape.m()) {
            uint32_t subRows = actualShape.m() - subRowStart;
            if (subRows > subRowLen) subRows = subRowLen;
            auto srcStage = resource.ubBuf.GetBufferByByte<float>(ubStage * kStageBytes);
            __ubuf__ float* srcPtr = (__ubuf__ float*)srcStage.GetPhyAddr();
            __ubuf__ ElementO* dstPtr = (__ubuf__ ElementO*)srcPtr;
            GegluVf(dstPtr, srcPtr, srcPtr + kHalfCols, subRows, kHalfCols, kHalfCols, roundCols);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            uint32_t rowStart = coord.m() * kL1M + subRowStart;
            uint32_t colStart = coord.n() * kHalfCols;
            AscendC::DataCopyExtParams copyParams{
                static_cast<uint16_t>(subRows),
                kHalfCols * static_cast<uint32_t>(sizeof(ElementO)),
                0,
                (kWidth - kHalfCols) * static_cast<uint32_t>(sizeof(ElementO)),
                0};
            AscendC::DataCopyPad(gmO[rowStart * kWidth + colStart],
                srcStage.ReinterpretCast<ElementO>(), copyParams);
        }
        AscendC::CrossCoreSetFlag<kCrossCoreSyncMode4, PIPE_MTE3>(kAivToAicFlag + ubStage);
    }
    AscendC::PipeBarrier<PIPE_ALL>();
}
#endif
}  // namespace

extern "C" __global__ __aicore__ void lm_gate_up_geglu_kernel(
    GM_ADDR input, GM_ADDR weight, GM_ADDR output)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
#ifdef __DAV_CUBE__
    RunCube(input, weight);
#elif defined(__DAV_VEC__)
    RunVec(output);
#endif
}

#ifndef ASCENDC_CPU_DEBUG
extern "C" int launch_lm_gate_up_geglu(void* stream, void* input, void* weight, void* output)
{
    lm_gate_up_geglu_kernel<<<28, nullptr, stream>>>(input, weight, output);
    return 0;
}
#endif
