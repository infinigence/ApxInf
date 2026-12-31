// Fuse the final action layer's gated residual + RMS norm
//   normalized = bf16((bf16(bf16(projected * gate) + residual) / rms) * weight)
// with the action_out projection [50,1024]@[1024,32] + bias and the Euler
// update  updated = bf16(state + dt * velocity)
// using one 950 MIX AIC+AIV launch. The paired AIVs compute `normalized` from
// the MatMulV3 down-projection output before a cross-core barrier; the Cube
// prefetches the whole 64 KB action_out weight while the prologue runs, then
// runs the RowMajor GEMM and the AIV epilogue adds the bias in FP32, casts the
// BF16 velocity, applies the single-rounding Euler update and writes `updated`.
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
constexpr uint32_t kWidth = 32;
constexpr uint32_t kL1M = 64;
constexpr uint32_t kL1N = 32;
constexpr uint32_t kL1K = 256;
constexpr uint32_t kL0K = 64;
constexpr uint32_t kUbStages = 2;
constexpr uint32_t kMaxSubRows = kL1M / 2;
constexpr uint32_t kStageBytes = kMaxSubRows * kL1N * sizeof(float);
constexpr uint32_t kDstOffset = kUbStages * kStageBytes;
constexpr uint32_t kDstBytes = kMaxSubRows * kL1N * sizeof(bfloat16_t);
constexpr uint32_t kStateBfOffset = kDstOffset + kDstBytes;
constexpr uint32_t kStateBfBytes = kMaxSubRows * kL1N * sizeof(bfloat16_t);
constexpr uint32_t kStateFpOffset = kStateBfOffset + kStateBfBytes;
constexpr uint32_t kStateFpBytes = kMaxSubRows * kL1N * sizeof(float);
constexpr uint32_t kUpdOffset = kStateFpOffset + kStateFpBytes;
constexpr uint32_t kUpdBytes = kMaxSubRows * kL1N * sizeof(bfloat16_t);
constexpr uint32_t kBiasBfOffset = kUpdOffset + kUpdBytes;
constexpr uint32_t kBiasBfBytes = ((kL1N * sizeof(bfloat16_t) + 31) / 32) * 32;
constexpr uint32_t kBiasFpOffset = kBiasBfOffset + kBiasBfBytes;
constexpr uint32_t kUbTotal = kBiasFpOffset + kL1N * sizeof(float);
static_assert(kUbTotal <= ArchTag::UB_SIZE, "UB overflow");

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
    if (coreIdx < scheduler.GetCoreLoops()) {
        auto coord = scheduler.GetBlockCoord(coreIdx);
        auto actualShape = scheduler.GetActualBlockShape(coord);
        auto tileB = tla::GetTile(
            tensorB, tla::MakeCoord(coord.k() * kL1K, coord.n() * kL1N),
            tla::MakeShape(actualShape.k(), actualShape.n()));
        blockMmad.PreloadB(tileB, actualShape);
    }
    AscendC::SyncAll<false>();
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
// Final norm prologue: one row per AIV worker (workers 0..49). Replays the
// `fused_gate_residual_rms` CAST_RINT points exactly; `hidden` is not stored
// because only `normalized` feeds action_out on the last layer.
CATLASS_DEVICE void RunNorm(
    GM_ADDR projected, GM_ADDR residual, GM_ADDR gate, GM_ADDR weight,
    GM_ADDR normalized, float eps)
{
    constexpr uint32_t kMaxRows = 4;
    constexpr uint32_t kCols = 1024;
    Arch::Resource<ArchTag> resource;
    uint32_t worker = AscendC::GetBlockIdx();
    if (worker >= 13u) {
        return;
    }
    uint32_t rowStart = worker * 4u;
    uint32_t nrows = kRows - rowStart;
    if (nrows > 4u) nrows = 4u;
    uint32_t elems = nrows * kCols;
    auto bx = resource.ubBuf.GetBufferByByte<bfloat16_t>(0);
    auto by = resource.ubBuf.GetBufferByByte<bfloat16_t>(kMaxRows * kCols * sizeof(bfloat16_t));
    auto bt = resource.ubBuf.GetBufferByByte<bfloat16_t>(2 * kMaxRows * kCols * sizeof(bfloat16_t));
    auto bo = resource.ubBuf.GetBufferByByte<bfloat16_t>(3 * kMaxRows * kCols * sizeof(bfloat16_t));
    auto bg = resource.ubBuf.GetBufferByByte<bfloat16_t>(4 * kMaxRows * kCols * sizeof(bfloat16_t));
    auto bw = resource.ubBuf.GetBufferByByte<bfloat16_t>(5 * kMaxRows * kCols * sizeof(bfloat16_t));
    uint32_t fpBase = 6 * kMaxRows * kCols * sizeof(bfloat16_t);
    auto bf = resource.ubBuf.GetBufferByByte<float>(fpBase);
    auto bg32 = resource.ubBuf.GetBufferByByte<float>(fpBase + kMaxRows * kCols * sizeof(float));
    auto br = resource.ubBuf.GetBufferByByte<float>(fpBase + 2 * kMaxRows * kCols * sizeof(float));
    auto bsq = resource.ubBuf.GetBufferByByte<float>(fpBase + 3 * kMaxRows * kCols * sizeof(float));
    auto bw32 = resource.ubBuf.GetBufferByByte<float>(fpBase + 4 * kMaxRows * kCols * sizeof(float));
    auto bred = resource.ubBuf.GetBufferByByte<float>(fpBase + 4 * kMaxRows * kCols * sizeof(float) + kCols * sizeof(float));
    auto lx = bx; auto ly = by; auto lh = bt; auto ln = bo; auto lg = bg; auto lw = bw;
    auto f = bf; auto g = bg32; auto r = br; auto sq = bsq; auto w = bw32; auto red = bred;

    AscendC::GlobalTensor<bfloat16_t> GX, GY, GG, GW, GO;
    GX.SetGlobalBuffer((__gm__ bfloat16_t*)projected);
    GY.SetGlobalBuffer((__gm__ bfloat16_t*)residual);
    GG.SetGlobalBuffer((__gm__ bfloat16_t*)gate);
    GW.SetGlobalBuffer((__gm__ bfloat16_t*)weight);
    GO.SetGlobalBuffer((__gm__ bfloat16_t*)normalized);
    uint32_t off = rowStart * kCols;
    AscendC::DataCopy(lx, GX[off], elems);
    AscendC::DataCopy(ly, GY[off], elems);
    AscendC::DataCopy(lg, GG, kCols);
    AscendC::DataCopy(lw, GW, kCols);
    for (uint32_t rw = 1; rw < nrows; ++rw) {
        AscendC::DataCopy(lg[rw * kCols], GG, kCols);
    }
    AscendC::PipeBarrier<PIPE_ALL>();
    AscendC::Cast(f, lx, AscendC::RoundMode::CAST_NONE, elems);
    AscendC::Cast(r, ly, AscendC::RoundMode::CAST_NONE, elems);
    AscendC::Cast(g, lg, AscendC::RoundMode::CAST_NONE, elems);
    AscendC::Cast(w, lw, AscendC::RoundMode::CAST_NONE, kCols);
    AscendC::Mul(f, f, g, elems);
    AscendC::Cast(lh, f, AscendC::RoundMode::CAST_RINT, elems);
    AscendC::Cast(f, lh, AscendC::RoundMode::CAST_NONE, elems);
    AscendC::Add(f, f, r, elems);
    AscendC::Cast(lh, f, AscendC::RoundMode::CAST_RINT, elems);
    AscendC::Cast(f, lh, AscendC::RoundMode::CAST_NONE, elems);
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
    AscendC::DataCopy(GO[off], ln, elems);
    AscendC::PipeBarrier<PIPE_ALL>();
}

CATLASS_DEVICE void RunVec(GM_ADDR bias, GM_ADDR state, GM_ADDR updated, float dt)
{
    Arch::Resource<ArchTag> resource;
    AscendC::GlobalTensor<bfloat16_t> gmBias, gmState;
    gmBias.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(bias));
    gmState.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(state));
    AscendC::GlobalTensor<ElementO> gmOut;
    gmOut.SetGlobalBuffer(reinterpret_cast<__gm__ ElementO*>(updated));
    auto biasBf = resource.ubBuf.GetBufferByByte<bfloat16_t>(kBiasBfOffset);
    auto biasFp = resource.ubBuf.GetBufferByByte<float>(kBiasFpOffset);
    AscendC::DataCopyExtParams biasParams{
        1, static_cast<uint32_t>(kL1N * sizeof(bfloat16_t)), 0, 0, 0};
    AscendC::DataCopyPadExtParams<bfloat16_t> biasPad{false, 0, 0, 0};
    AscendC::DataCopyPad(biasBf, gmBias, biasParams, biasPad);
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
        uint32_t roundCols = RoundUp<16>(actualShape.n());
        uint32_t subRowLen = (actualShape.m() + subNum - 1) / subNum;
        uint32_t subRowStart = subIdx * subRowLen;
        uint32_t rowStart = coord.m() * kL1M + subRowStart;
        // Prefetch state while Cube finishes the tiny GEMM.
        auto stateBf = resource.ubBuf.GetBufferByByte<bfloat16_t>(kStateBfOffset);
        auto stateFp = resource.ubBuf.GetBufferByByte<float>(kStateFpOffset);
        if (subRowStart < actualShape.m()) {
            uint32_t subRows = actualShape.m() - subRowStart;
            if (subRows > subRowLen) subRows = subRowLen;
            AscendC::DataCopy(stateBf, gmState[static_cast<uint64_t>(rowStart) * kWidth],
                subRows * kWidth);
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::Cast(biasFp, biasBf, AscendC::RoundMode::CAST_NONE, kL1N);
            AscendC::Cast(stateFp, stateBf, AscendC::RoundMode::CAST_NONE, subRows * kWidth);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::CrossCoreWaitFlag<kCrossCoreSyncMode4, PIPE_V>(kAicToAivFlag + ubStage);
            auto srcStage = resource.ubBuf.GetBufferByByte<float>(ubStage * kStageBytes);
            auto velStage = resource.ubBuf.GetBufferByByte<ElementO>(kDstOffset);
            auto updStage = resource.ubBuf.GetBufferByByte<ElementO>(kUpdOffset);
            uint8_t rowStrideBlocks =
                static_cast<uint8_t>((roundCols * sizeof(float)) / 32);
            const AscendC::BinaryRepeatParams biasBroadcast{
                1, 1, 1, rowStrideBlocks, rowStrideBlocks, 0};
            AscendC::Add(srcStage, srcStage, biasFp, 32, subRows, biasBroadcast);
            AscendC::Cast(velStage, srcStage, AscendC::RoundMode::CAST_RINT, subRows * roundCols);
            AscendC::Cast(srcStage, velStage, AscendC::RoundMode::CAST_NONE, subRows * roundCols);
            AscendC::Muls(srcStage, srcStage, dt, subRows * roundCols);
            AscendC::Add(srcStage, srcStage, stateFp, subRows * roundCols);
            AscendC::Cast(updStage, srcStage, AscendC::RoundMode::CAST_RINT, subRows * roundCols);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            AscendC::DataCopy(gmOut[static_cast<uint64_t>(rowStart) * kWidth], updStage,
                subRows * kWidth);
        } else {
            AscendC::CrossCoreWaitFlag<kCrossCoreSyncMode4, PIPE_V>(kAicToAivFlag + ubStage);
        }
        AscendC::CrossCoreSetFlag<kCrossCoreSyncMode4, PIPE_MTE3>(kAivToAicFlag + ubStage);
    }
    AscendC::PipeBarrier<PIPE_ALL>();
}
#endif
}  // namespace

extern "C" __global__ __aicore__ void action_out_norm_euler_kernel(
    GM_ADDR projected, GM_ADDR gate, GM_ADDR residual, GM_ADDR norm_weight,
    GM_ADDR normalized, GM_ADDR gemm_weight, GM_ADDR bias, GM_ADDR state,
    GM_ADDR updated, float eps, float dt)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
#ifdef __DAV_CUBE__
    RunCube(normalized, gemm_weight);
#elif defined(__DAV_VEC__)
    RunNorm(projected, residual, gate, norm_weight, normalized, eps);
    AscendC::SyncAll<false>();
    RunVec(bias, state, updated, dt);
#endif
}

#ifndef ASCENDC_CPU_DEBUG
extern "C" int launch_action_out_norm_euler(
    void* stream, void* projected, void* gate, void* residual, void* norm_weight,
    void* normalized, void* gemm_weight, void* bias, void* state, void* updated,
    float eps, float dt)
{
    action_out_norm_euler_kernel<<<8, nullptr, stream>>>(
        projected, gate, residual, norm_weight, normalized, gemm_weight, bias, state,
        updated, eps, dt);
    return 0;
}
#endif
