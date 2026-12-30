#include "kernel_operator.h"
#include "catlass/arch/arch.hpp"
#include "catlass/gemm/dispatch_policy.hpp"
#include "catlass/gemm/block/block_mmad.hpp"

extern "C" __global__ __aicore__ void apxinf_swiglu_down_448_bf16_910b(
    GM_ADDR input, GM_ADDR weight, GM_ADDR output)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    using namespace AscendC;
    using namespace Catlass;

    constexpr uint32_t Rows = 448;
    constexpr uint32_t InputWidth = 6144;
    constexpr uint32_t OutputWidth = 2048;
    constexpr uint32_t TileRows = 96;
    constexpr uint32_t TileCols = 256;
    constexpr uint32_t RowTiles = (Rows + TileRows - 1) / TileRows;
    // Each core owns two adjacent column tiles in one row band.
    const uint32_t row = (GetBlockIdx() % RowTiles) * TileRows;
    const uint32_t firstCol = (GetBlockIdx() / RowTiles) * (2 * TileCols);
    const uint32_t validRows = Rows - row < TileRows ? Rows - row : TileRows;

    using Nd = Gemm::GemmType<bfloat16_t, layout::RowMajor>;
    using Nz = Gemm::GemmType<bfloat16_t, layout::zN>;
    using TileCopy = Gemm::Tile::TileCopy<Arch::AtlasA2, Nd, Nz, Nd>;
    struct PackedTileCopy : TileCopy {
        using CopyGmToL1A = Gemm::Tile::CopyGmToL1<Arch::AtlasA2, Nz>;
    };
    using Pipeline = Gemm::Block::BlockMmad<
        Gemm::MmadAtlasA2Preload<true, false>, GemmShape<TileRows, TileCols, 256>,
        GemmShape<TileRows, TileCols, 64>, Nz, Nz, Nd, void, PackedTileCopy>;

    GlobalTensor<bfloat16_t> a, b, out;
    a.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(input));
    b.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(weight));
    out.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(output));
    const auto aLayout = layout::zN::MakeLayout<bfloat16_t>(Rows, InputWidth);
    const auto bLayout = layout::zN::MakeLayout<bfloat16_t>(InputWidth, OutputWidth);
    const auto cLayout = layout::RowMajor(Rows, OutputWidth);
    Arch::Resource<Arch::AtlasA2> resource;
    Pipeline matmul(resource);
    const uint32_t secondCol = firstCol + TileCols;
    const auto inputTile = a[aLayout.GetOffset({row, 0})];
    const auto firstWeight = b[bLayout.GetOffset({0, firstCol})];
    const auto secondWeight = b[bLayout.GetOffset({0, secondCol})];
    const GemmCoord shape{validRows, TileCols, InputWidth};
    // Overlap the second tile's first K panel with the first tile's last panel.
    // Both tiles retain the same K order and BF16 writeback.
    matmul(inputTile, aLayout, firstWeight, bLayout, out[cLayout.GetOffset({row, firstCol})],
           cLayout, inputTile, secondWeight, shape, shape, true, true);
    matmul(inputTile, aLayout, secondWeight, bLayout, out[cLayout.GetOffset({row, secondCol})],
           cLayout, inputTile, secondWeight, shape, shape, false, false);
}
