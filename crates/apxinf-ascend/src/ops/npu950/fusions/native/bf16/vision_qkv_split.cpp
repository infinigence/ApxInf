// Fuse the vision QKV projection [768,1152] @ [1152,3456] + bias with the Q/K/V
// split via one 28-block AIC-only 950 kernel. The pre-packed zN BF16 weight is
// tiled in 128-column N blocks (9 per Q/K/V segment), the BF16 bias is folded
// into the Cube via the hardware bias table (BT), and the fixpipe casts the
// FP32 accumulator straight to BF16 into the three segment output buffers
// [768,1152] (the canonical [768,16,72] layout consumed by vision MHA).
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
    uint32_t coreIdx = AscendC::GetBlockIdx();
    uint32_t coreNum = AscendC::GetBlockNum();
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
        blockMmad(tileA, tileB, tileO, actualShape, tileBias);
    }
    blockMmad.template SynchronizeBlock<TensorO>();
    AscendC::PipeBarrier<PIPE_ALL>();
}
}  // namespace

extern "C" __global__ __aicore__ void vision_qkv_split_kernel(
    GM_ADDR input, GM_ADDR weight, GM_ADDR bias,
    GM_ADDR outQ, GM_ADDR outK, GM_ADDR outV)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
#ifdef __DAV_CUBE__
    RunCube(input, weight, bias, outQ, outK, outV);
#endif
}

#ifndef ASCENDC_CPU_DEBUG
extern "C" int launch_vision_qkv_split_950(
    void* stream, void* input, void* weight, void* bias,
    void* outQ, void* outK, void* outV)
{
    vision_qkv_split_kernel<<<kBlocks, nullptr, stream>>>(
        input, weight, bias, outQ, outK, outV);
    return 0;
}
#endif
