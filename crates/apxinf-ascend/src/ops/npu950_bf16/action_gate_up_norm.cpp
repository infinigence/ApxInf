// Fuse the action-expert post-attention gated residual + RMS norm
//   hidden     = bf16(bf16(bf16(projected * gate) + residual))
//   normalized = bf16((hidden / rms(hidden)) * weight)
// with the bias-free gate/up projection [50,1024] @ [1024,8192] using one
// 26-block MIX AIC+AIV kernel. Each of the first 50 AIV workers owns one row
// of the norm and writes `hidden` and `normalized`; the Cube prefetches the
// first 3 NZ weight stages into L1 while the prologue runs, then runs the
// single 64x320 (26-tile) GEMM with the gate/up bias added in Cube via the
// hardware bias table (BT) during the first K tile, and writes BF16 straight
// from L0C to GM via the fixpipe F32->BF16 cast.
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
constexpr uint32_t kWidth = 8192;
constexpr uint32_t kL1M = 64;
constexpr uint32_t kL1N = 320;
constexpr uint32_t kL1K = 64;
constexpr uint32_t kL0K = 32;
// Prologue: 6 bf16 row buffers (2 KB) + 6 fp32 row buffers (4 KB) = 36 KB.
constexpr uint32_t kBfRow = kHidden * sizeof(bfloat16_t);
constexpr uint32_t kFpRow = kHidden * sizeof(float);
constexpr uint32_t kPX = 0;
constexpr uint32_t kPRes = kPX + kBfRow;
constexpr uint32_t kPGate = kPRes + kBfRow;
constexpr uint32_t kPWeight = kPGate + kBfRow;
constexpr uint32_t kPHidden = kPWeight + kBfRow;
constexpr uint32_t kPNorm = kPHidden + kBfRow;
constexpr uint32_t kPF = kPNorm + kBfRow;
constexpr uint32_t kPR = kPF + kFpRow;
constexpr uint32_t kPG = kPR + kFpRow;
constexpr uint32_t kPW = kPG + kFpRow;
constexpr uint32_t kPSq = kPW + kFpRow;
constexpr uint32_t kPRed = kPSq + kFpRow;
constexpr uint32_t kUbTotal = kPRed + kFpRow;
static_assert(kUbTotal <= ArchTag::UB_SIZE, "UB overflow");

using LayoutTagA = layout::RowMajor;
using LayoutTagB = layout::zN;
using LayoutTagO = layout::RowMajor;
using ElementA = bfloat16_t;
using ElementB = bfloat16_t;
using ElementO = bfloat16_t;
using ElementBias = bfloat16_t;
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
    ArchTag, ElementA, LayoutTagA, ElementB, LayoutTagB, ElementO, LayoutTagO, ElementBias>;
using BlockMmadTla = Gemm::Block::BlockMmadTla<
    DispatchPolicy, L1TileShape, L0TileShape, ElementA, ElementB, ElementO, ElementBias, TileCopy>;
using BlockScheduler = Gemm::Block::GemmIdentityBlockSwizzle<3, 1>;

#ifdef __DAV_CUBE__
CATLASS_DEVICE void RunCube(GM_ADDR input, GM_ADDR weight, GM_ADDR bias, GM_ADDR out)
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
    gmO.SetGlobalBuffer(reinterpret_cast<__gm__ ElementO*>(out));
    auto layoutA = MakeLayout<ElementA, LayoutTagA>(kRows, kHidden);
    auto layoutB = MakeLayout<ElementB, LayoutTagB>(kHidden, kWidth);
    auto layoutBias = MakeLayout(kWidth);
    auto layoutO = MakeLayout<ElementO, LayoutTagO>(kRows, kWidth);
    auto tensorA = MakeTensor(gmA, layoutA, Arch::PositionGM{});
    auto tensorB = MakeTensor(gmB, layoutB, Arch::PositionGM{});
    auto tensorBias = MakeTensor(gmBias, layoutBias, Arch::PositionGM{});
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
        if (firstTile) {
            blockMmad.PreloadB(tileB, actualShape);
            AscendC::SyncAll<false>();
            firstTile = false;
        }
        auto tileBias = tla::GetTile(
            tensorBias, tla::MakeCoord(coord.n() * kL1N),
            tla::MakeShape(actualShape.n()));
        auto tileO = tla::GetTile(
            tensorO, tla::MakeCoord(coord.m() * kL1M, coord.n() * kL1N),
            tla::MakeShape(actualShape.m(), actualShape.n()));
        blockMmad(tileA, tileB, tileO, actualShape, tileBias);
    }
    blockMmad.template SynchronizeBlock<TensorO>();
    AscendC::PipeBarrier<PIPE_ALL>();
}
#endif

#ifdef __DAV_VEC__
CATLASS_DEVICE void RunNorm(GM_ADDR projected, GM_ADDR residual, GM_ADDR gate,
                            GM_ADDR weight, GM_ADDR hidden, GM_ADDR normalized, float eps)
{
    Arch::Resource<ArchTag> resource;
    uint32_t worker = AscendC::GetBlockIdx();
    if (worker >= kRows) {
        return;
    }
    auto bx = resource.ubBuf.GetBufferByByte<bfloat16_t>(kPX);
    auto by = resource.ubBuf.GetBufferByByte<bfloat16_t>(kPRes);
    auto bg = resource.ubBuf.GetBufferByByte<bfloat16_t>(kPGate);
    auto bw = resource.ubBuf.GetBufferByByte<bfloat16_t>(kPWeight);
    auto bh = resource.ubBuf.GetBufferByByte<bfloat16_t>(kPHidden);
    auto bn = resource.ubBuf.GetBufferByByte<bfloat16_t>(kPNorm);
    auto f = resource.ubBuf.GetBufferByByte<float>(kPF);
    auto r = resource.ubBuf.GetBufferByByte<float>(kPR);
    auto g = resource.ubBuf.GetBufferByByte<float>(kPG);
    auto w = resource.ubBuf.GetBufferByByte<float>(kPW);
    auto sq = resource.ubBuf.GetBufferByByte<float>(kPSq);
    auto red = resource.ubBuf.GetBufferByByte<float>(kPRed);

    AscendC::GlobalTensor<bfloat16_t> GX, GY, GG, GW, GH, GO;
    GX.SetGlobalBuffer((__gm__ bfloat16_t*)projected);
    GY.SetGlobalBuffer((__gm__ bfloat16_t*)residual);
    GG.SetGlobalBuffer((__gm__ bfloat16_t*)gate);
    GW.SetGlobalBuffer((__gm__ bfloat16_t*)weight);
    GH.SetGlobalBuffer((__gm__ bfloat16_t*)hidden);
    GO.SetGlobalBuffer((__gm__ bfloat16_t*)normalized);
    uint32_t off = worker * kHidden;
    AscendC::DataCopy(bx, GX[off], kHidden);
    AscendC::DataCopy(by, GY[off], kHidden);
    AscendC::DataCopy(bg, GG, kHidden);
    AscendC::DataCopy(bw, GW, kHidden);
    AscendC::PipeBarrier<PIPE_ALL>();
    AscendC::Cast(f, bx, AscendC::RoundMode::CAST_NONE, kHidden);
    AscendC::Cast(r, by, AscendC::RoundMode::CAST_NONE, kHidden);
    AscendC::Cast(g, bg, AscendC::RoundMode::CAST_NONE, kHidden);
    AscendC::Cast(w, bw, AscendC::RoundMode::CAST_NONE, kHidden);
    AscendC::Mul(f, f, g, kHidden);
    AscendC::Cast(bh, f, AscendC::RoundMode::CAST_RINT, kHidden);
    AscendC::Cast(f, bh, AscendC::RoundMode::CAST_NONE, kHidden);
    AscendC::Add(f, f, r, kHidden);
    AscendC::Cast(bh, f, AscendC::RoundMode::CAST_RINT, kHidden);
    AscendC::Cast(f, bh, AscendC::RoundMode::CAST_NONE, kHidden);
    AscendC::Mul(sq, f, f, kHidden);
    AscendC::ReduceSum(red, sq, sq, kHidden);
    AscendC::PipeBarrier<PIPE_V>();
    float denom = red.GetValue(0) / static_cast<float>(kHidden) + eps;
    float inv = 1.0f / sqrt(denom);
    AscendC::Muls(f, f, inv, kHidden);
    AscendC::Mul(sq, f, w, kHidden);
    AscendC::Cast(bn, sq, AscendC::RoundMode::CAST_RINT, kHidden);
    AscendC::PipeBarrier<PIPE_ALL>();
    AscendC::DataCopy(GH[off], bh, kHidden);
    AscendC::DataCopy(GO[off], bn, kHidden);
    AscendC::PipeBarrier<PIPE_ALL>();
}
#endif
}  // namespace

extern "C" __global__ __aicore__ void action_gate_up_norm_kernel(
    GM_ADDR projected, GM_ADDR residual, GM_ADDR gate, GM_ADDR norm_weight,
    GM_ADDR hidden, GM_ADDR normalized, GM_ADDR weight, GM_ADDR bias, GM_ADDR out, float eps)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
#ifdef __DAV_CUBE__
    RunCube(normalized, weight, bias, out);
#elif defined(__DAV_VEC__)
    RunNorm(projected, residual, gate, norm_weight, hidden, normalized, eps);
    AscendC::SyncAll<false>();
#endif
}

#ifndef ASCENDC_CPU_DEBUG
extern "C" int launch_action_gate_up_norm(
    void* stream, void* projected, void* residual, void* gate, void* norm_weight,
    void* hidden, void* normalized, void* weight, void* bias, void* out, float eps)
{
    action_gate_up_norm_kernel<<<26, nullptr, stream>>>(
        projected, residual, gate, norm_weight, hidden, normalized, weight, bias, out, eps);
    return 0;
}
#endif
