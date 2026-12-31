// Action-expert output projection [50,2048] @ [2048,1024] on a 22-block
// AIC-only 950 kernel. Uses 48-column N tiles (22 tiles, one per block) with
// a pre-packed zN BF16 weight and direct L0C->GM F32->BF16 fixpipe output,
// replacing the 16-block MatMulV3 lane that spent ~3.5 us per launch in
// fixpipe/launch overhead.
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
constexpr uint32_t kHidden = 2048;
constexpr uint32_t kWidth = 1024;
constexpr uint32_t kL1M = 64;
constexpr uint32_t kL1N = 64;
constexpr uint32_t kL1K = 512;
constexpr uint32_t kL0K = 256;
constexpr uint32_t kBlocks = 16;

using LayoutTagA = layout::RowMajor;
using LayoutTagB = layout::zN;
using LayoutTagO = layout::RowMajor;
using ElementA = bfloat16_t;
using ElementB = bfloat16_t;
using ElementO = bfloat16_t;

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
    uint32_t coreIdx = AscendC::GetBlockIdx();
    uint32_t coreNum = AscendC::GetBlockNum();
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
        blockMmad(tileA, tileB, tileO, actualShape);
    }
    blockMmad.template SynchronizeBlock<TensorO>();
    AscendC::PipeBarrier<PIPE_ALL>();
}
}  // namespace

extern "C" __global__ __aicore__ void action_output_950_kernel(
    GM_ADDR input, GM_ADDR weight, GM_ADDR out)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
#ifdef __DAV_CUBE__
    RunCube(input, weight, out);
#endif
}

#ifndef ASCENDC_CPU_DEBUG
extern "C" int launch_action_output_950(
    void* stream, void* input, void* weight, void* out)
{
    action_output_950_kernel<<<kBlocks, nullptr, stream>>>(input, weight, out);
    return 0;
}
#endif
