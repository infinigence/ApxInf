#pragma once

#include "kernel_operator.h"
#include "catlass/arch/arch.hpp"
#include "catlass/gemm/dispatch_policy.hpp"
#include "catlass/gemm/block/block_mmad.hpp"

namespace {
using namespace AscendC;

// Row-major BF16 input times a FRACTAL_NZ packed [Inner, Width] weight,
// written as row-major BF16. Each block owns one row band and a contiguous
// range of column tiles so consecutive calls share the same activation rows.
template <uint32_t Rows_, uint32_t Inner_, uint32_t Width_, uint32_t CubeCores_,
          uint32_t TileRows_, uint32_t TileCols_, uint32_t L1K_ = 256, uint32_t L0K_ = 64>
struct ProjectionGeometry {
    static constexpr uint32_t Rows = Rows_;
    static constexpr uint32_t Inner = Inner_;
    static constexpr uint32_t Width = Width_;
    static constexpr uint32_t CubeCores = CubeCores_;
    static constexpr uint32_t TileRows = TileRows_;
    static constexpr uint32_t TileCols = TileCols_;
    static constexpr uint32_t RowTiles = (Rows + TileRows - 1) / TileRows;
    static constexpr uint32_t ColGroups = CubeCores / RowTiles;
    static constexpr uint32_t GroupCols = Width / ColGroups;
    static constexpr uint32_t TilesPerCore = GroupCols / TileCols;
    static constexpr uint32_t L1K = L1K_;
    static constexpr uint32_t L0K = L0K_;
    static_assert(RowTiles > 0 && CubeCores % RowTiles == 0);
    static_assert(Width % ColGroups == 0 && GroupCols % TileCols == 0);
    static_assert(Inner % L1K == 0 && L1K % L0K == 0);
};

template <class G>
__aicore__ inline void ProjectRows(GM_ADDR input, GM_ADDR weight, GM_ADDR output)
{
    using namespace Catlass;
    using Nd = Gemm::GemmType<bfloat16_t, layout::RowMajor>;
    using Nz = Gemm::GemmType<bfloat16_t, layout::zN>;
    using TileCopy = Gemm::Tile::TileCopy<Arch::AtlasA2, Nd, Nz, Nd>;
    using Pipeline = Gemm::Block::BlockMmad<
        Gemm::MmadAtlasA2Pingpong<true>,
        GemmShape<G::TileRows, G::TileCols, G::L1K>,
        GemmShape<G::TileRows, G::TileCols, G::L0K>,
        Nd, Nz, Nd, void, TileCopy>;

    GlobalTensor<bfloat16_t> a, b, out;
    a.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(input));
    b.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(weight));
    out.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(output));
    const auto aLayout = layout::RowMajor(G::Rows, G::Inner);
    const auto bLayout = layout::zN::MakeLayout<bfloat16_t>(G::Inner, G::Width);
    const auto cLayout = layout::RowMajor(G::Rows, G::Width);
    Arch::Resource<Arch::AtlasA2> resource;
    Pipeline matmul(resource);

    const uint32_t core = GetBlockIdx();
    const uint32_t row = (core % G::RowTiles) * G::TileRows;
    const uint32_t firstCol = (core / G::RowTiles) * G::GroupCols;
    const uint32_t validRows = G::Rows - row < G::TileRows ? G::Rows - row : G::TileRows;
    const GemmCoord shape{validRows, G::TileCols, G::Inner};
    const auto inputTile = a[row * G::Inner];
    for (uint32_t tile = 0; tile < G::TilesPerCore; ++tile) {
        const uint32_t column = firstCol + tile * G::TileCols;
        matmul(inputTile, aLayout, b[bLayout.GetOffset({0, column})], bLayout,
               out[cLayout.GetOffset({row, column})], cLayout, shape);
    }
}

// Full-tile row-major BF16 x FRACTAL_NZ weight projection distributed
// round-robin over the cube cores. Each output tile keeps the same K panel
// order and BF16 writeback as ProjectionGeometry.
template <uint32_t Rows_, uint32_t Inner_, uint32_t Width_, uint32_t CubeCores_,
          uint32_t TileRows_, uint32_t TileCols_, uint32_t L1K_ = 256, uint32_t L0K_ = 64>
struct TiledProjectionGeometry {
    static constexpr uint32_t Rows = Rows_;
    static constexpr uint32_t Inner = Inner_;
    static constexpr uint32_t Width = Width_;
    static constexpr uint32_t CubeCores = CubeCores_;
    static constexpr uint32_t TileRows = TileRows_;
    static constexpr uint32_t TileCols = TileCols_;
    static constexpr uint32_t RowTiles = (Rows + TileRows - 1) / TileRows;
    static constexpr uint32_t ColTiles = Width / TileCols;
    static constexpr uint32_t Tiles = RowTiles * ColTiles;
    static constexpr uint32_t L1K = L1K_;
    static constexpr uint32_t L0K = L0K_;
    static_assert(Width % TileCols == 0);
    static_assert(Inner % L1K == 0 && L1K % L0K == 0);
};

template <class G>
__aicore__ inline void ProjectTiles(GM_ADDR input, GM_ADDR weight, GM_ADDR output)
{
    using namespace Catlass;
    using Nd = Gemm::GemmType<bfloat16_t, layout::RowMajor>;
    using Nz = Gemm::GemmType<bfloat16_t, layout::zN>;
    using TileCopy = Gemm::Tile::TileCopy<Arch::AtlasA2, Nd, Nz, Nd>;
    using Pipeline = Gemm::Block::BlockMmad<
        Gemm::MmadAtlasA2Pingpong<true>,
        GemmShape<G::TileRows, G::TileCols, G::L1K>,
        GemmShape<G::TileRows, G::TileCols, G::L0K>,
        Nd, Nz, Nd, void, TileCopy>;

    GlobalTensor<bfloat16_t> a, b, out;
    a.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(input));
    b.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(weight));
    out.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(output));
    const auto aLayout = layout::RowMajor(G::Rows, G::Inner);
    const auto bLayout = layout::zN::MakeLayout<bfloat16_t>(G::Inner, G::Width);
    const auto cLayout = layout::RowMajor(G::Rows, G::Width);
    Arch::Resource<Arch::AtlasA2> resource;
    Pipeline matmul(resource);

    for (uint32_t tile = GetBlockIdx(); tile < G::Tiles; tile += G::CubeCores) {
        const uint32_t row = (tile / G::ColTiles) * G::TileRows;
        const uint32_t column = (tile % G::ColTiles) * G::TileCols;
        const uint32_t validRows = G::Rows - row < G::TileRows ? G::Rows - row : G::TileRows;
        const GemmCoord shape{validRows, G::TileCols, G::Inner};
        matmul(a[row * G::Inner], aLayout, b[bLayout.GetOffset({0, column})], bLayout,
               out[cLayout.GetOffset({row, column})], cLayout, shape);
    }
}
} // namespace
