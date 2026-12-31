#pragma once

#include <type_traits>
#include "kernel_operator.h"
#include "catlass/arch/arch.hpp"
#include "catlass/gemm/dispatch_policy.hpp"
#include "catlass/gemm/block/block_mmad.hpp"

namespace {

template <bool Packed>
__aicore__ inline void ProjectPrefixDown(
    GM_ADDR input, GM_ADDR weight, GM_ADDR output)
{
    using namespace AscendC;
    using namespace Catlass;

    constexpr uint32_t Rows = 951;
    constexpr uint32_t InputWidth = 16384;
    constexpr uint32_t OutputWidth = 2048;
    // Each of the 20 Cube cores owns a 192-by-512 output region.
    constexpr uint32_t CoreRows = 192;
    constexpr uint32_t CoreCols = 512;
    // A packed activation supports a taller tile, reusing each weight panel
    // across the full row region while keeping the L0C footprint at 96 KiB.
    constexpr uint32_t TileRows = Packed ? CoreRows : 96;
    constexpr uint32_t TileCols = Packed ? 128 : 256;
    // The packed tile uses 480 KiB of L1 for two BF16 A/B panels.
    constexpr uint32_t L1Depth = Packed ? 384 : 256;
    constexpr uint32_t RowGroups = (Rows + CoreRows - 1) / CoreRows;
    const uint32_t firstRow = (GetBlockIdx() % RowGroups) * CoreRows;
    const uint32_t firstCol = (GetBlockIdx() / RowGroups) * CoreCols;

    using Nd = Gemm::GemmType<bfloat16_t, layout::RowMajor>;
    using Nz = Gemm::GemmType<bfloat16_t, layout::zN>;
    using Activation = std::conditional_t<Packed, Nz, Nd>;
    using TileCopy = Gemm::Tile::TileCopy<Arch::AtlasA2, Nd, Nz, Nd>;
    struct PackedTileCopy : TileCopy {
        using CopyGmToL1A = Gemm::Tile::CopyGmToL1<Arch::AtlasA2, Nz>;
    };
    using Copy = std::conditional_t<Packed, PackedTileCopy, TileCopy>;
    using Pipeline = Gemm::Block::BlockMmad<
        Gemm::MmadAtlasA2Pingpong<true>, GemmShape<TileRows, TileCols, L1Depth>,
        GemmShape<TileRows, TileCols, 64>, Activation, Nz, Nd, void, Copy>;

    GlobalTensor<bfloat16_t> a, b, out;
    a.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(input));
    b.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(weight));
    out.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(output));
    const auto aLayout = [] {
        if constexpr (Packed) {
            return layout::zN::MakeLayout<bfloat16_t>(Rows, InputWidth);
        } else {
            return layout::RowMajor(Rows, InputWidth);
        }
    }();
    const auto bLayout = layout::zN::MakeLayout<bfloat16_t>(InputWidth, OutputWidth);
    const auto cLayout = layout::RowMajor(Rows, OutputWidth);

    Arch::Resource<Arch::AtlasA2> resource;
    Pipeline matmul(resource);
    for (uint32_t row = firstRow; row < firstRow + CoreRows; row += TileRows) {
        const uint32_t validRows = Rows - row < TileRows ? Rows - row : TileRows;
        for (uint32_t col = firstCol; col < firstCol + CoreCols; col += TileCols) {
            matmul(a[aLayout.GetOffset({row, 0})], aLayout,
                   b[bLayout.GetOffset({0, col})], bLayout,
                   out[cLayout.GetOffset({row, col})], cLayout,
                   {validRows, TileCols, InputWidth});
        }
    }
}

} // namespace
