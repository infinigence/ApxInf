#include "kernel_operator.h"
#include "catlass/arch/arch.hpp"
#include "catlass/gemm/dispatch_policy.hpp"
#include "catlass/gemm/block/block_mmad.hpp"
#include "catlass/gemm/block/block_swizzle.hpp"

namespace {
using namespace Catlass;
using Nd = Gemm::GemmType<bfloat16_t, layout::RowMajor>;
using Nz = Gemm::GemmType<bfloat16_t, layout::zN>;

constexpr uint32_t Rows = 951;
constexpr uint32_t Width = 32768;
constexpr uint32_t Hidden = 2048;
constexpr uint32_t TileRows = 128;
constexpr uint32_t TileCols = 256;

struct PackedTileCopy : Gemm::Tile::TileCopy<Arch::AtlasA2, Nd, Nz, Nd> {
    struct CopyL0CToGm {
        CATLASS_DEVICE
        void operator()(const AscendC::GlobalTensor<bfloat16_t> &dst,
            const AscendC::LocalTensor<float> &src, const layout::RowMajor &tile,
            const layout::zN &l0c, uint8_t unitFlag = 0)
        {
            const auto packedLayout = layout::zN::MakeLayout<bfloat16_t>(Rows, Width);
            const auto dstTile = packedLayout.GetTileLayout({tile.shape(0), tile.shape(1)});
            Gemm::Tile::CopyL0CToGm<Arch::AtlasA2, float, Nz>{}(
                dst, src, dstTile, l0c, unitFlag);
        }
    };
};
}

extern "C" __global__ __aicore__ void apxinf_prefix_gate_up_packed_910b(
    GM_ADDR a, GM_ADDR b, GM_ADDR c)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    using namespace AscendC;

    using Pipeline = Gemm::Block::BlockMmad<
        Gemm::MmadAtlasA2Pingpong<true>, GemmShape<TileRows, TileCols, 256>,
        GemmShape<TileRows, TileCols, 64>, Nd, Nz, Nd, void, PackedTileCopy>;
    Gemm::Block::GemmIdentityBlockSwizzle<8, 0> scheduler(
        {Rows, Width, Hidden}, MakeCoord(TileRows, TileCols));

    GlobalTensor<bfloat16_t> input, weight, output;
    input.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(a));
    weight.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(b));
    output.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(c));
    const auto aLayout = layout::RowMajor(Rows, Hidden);
    const auto bLayout = layout::zN::MakeLayout<bfloat16_t>(Hidden, Width);
    const auto cLayout = layout::zN::MakeLayout<bfloat16_t>(Rows, Width);
    // BlockMmad requires an ND C descriptor. Use it for the logical tile
    // extent, and compute the physical output address and writeback in zN.
    const auto cExtent = layout::RowMajor(Rows, Width);

    Arch::Resource<Arch::AtlasA2> resource;
    Pipeline matmul(resource);
    for (uint32_t tile = GetBlockIdx(); tile < scheduler.GetCoreLoops(); tile += GetBlockNum()) {
        const auto coord = scheduler.GetBlockCoord(tile);
        const uint32_t row = coord.m() * TileRows;
        const uint32_t col = coord.n() * TileCols;
        matmul(input[aLayout.GetOffset({row, 0})], aLayout,
               weight[bLayout.GetOffset({0, col})], bLayout,
               output[cLayout.GetOffset({row, col})], cExtent,
               scheduler.GetActualBlockShape(coord));
    }
}
