#pragma once

#include "kernel_operator.h"
#if defined(__DAV_C220_CUBE__)
#include <type_traits>
#include "catlass/arch/arch.hpp"
#include "catlass/gemm/dispatch_policy.hpp"
#include "catlass/gemm/block/block_mmad.hpp"
#endif

namespace {
using namespace AscendC;

template <uint32_t Rows_, uint32_t Inner_, uint32_t Width_, uint32_t CubeCores_,
          uint32_t TileRows_, uint32_t TileCols_, uint32_t BatchRows_,
          uint32_t Slots_, bool Interleave_ = false>
struct Geometry {
    static constexpr uint32_t Rows = Rows_;
    static constexpr uint32_t Inner = Inner_;
    static constexpr uint32_t Width = Width_;
    static constexpr uint32_t CubeCores = CubeCores_;
    static constexpr uint32_t TileRows = TileRows_;
    static constexpr uint32_t TileCols = TileCols_;
    static constexpr uint32_t BatchRows = BatchRows_;
    static constexpr uint32_t Slots = Slots_;
    static constexpr bool Interleave = Interleave_;
    static constexpr uint32_t RowTiles = (Rows + TileRows - 1) / TileRows;
    static constexpr uint32_t Tiles = RowTiles * (Width / TileCols);
    static constexpr uint32_t TileElements = TileRows * TileCols;
    static_assert(Width % TileCols == 0 && TileRows % (2 * BatchRows) == 0);

    __aicore__ static inline uint32_t TileRow(uint32_t tile)
    {
        // Rotate rows by column tile to distribute a short M tail.
        return (tile % RowTiles + tile / RowTiles) % RowTiles * TileRows;
    }

    __aicore__ static inline uint32_t TileCol(uint32_t tile)
    {
        return tile / RowTiles * TileCols;
    }

    __aicore__ static inline uint32_t ValidRows(uint32_t row)
    {
        return row + TileRows <= Rows ? TileRows : Rows - row;
    }

    __aicore__ static inline uint32_t SlotOffset(uint32_t core, uint32_t slot)
    {
        return (core * Slots + slot) * 2 * TileElements;
    }
};

using Prefill = Geometry<528, 2048, 6144, 20, 128, 256, 32, 2>;
// One pair per cube core. Both vector lanes apply the epilogue to eight rows.
using Action = Geometry<16, 1024, 2048, 16, 16, 128, 8, 1, true>;
static_assert(Action::Tiles == Action::CubeCores);
constexpr uint16_t Ready = 4;
constexpr uint16_t Released = 6;
constexpr uint8_t IntraCore = 2;

#if defined(__DAV_C220_CUBE__)
template <uint32_t TileRows>
struct PackedProjectionCopy {
    using Bf16Nz = Catlass::Gemm::GemmType<bfloat16_t, Catlass::layout::zN>;
    using Copy = Catlass::Gemm::Tile::CopyL0CToGm<Catlass::Arch::AtlasA2, float, Bf16Nz>;

    __aicore__ inline void operator()(
        const GlobalTensor<bfloat16_t>& dst, const LocalTensor<float>& src,
        const Catlass::layout::RowMajor& active, const Catlass::layout::zN& accum,
        uint8_t unitFlag = 0)
    {
        // BlockMmad supplies the active shape. Keep the slot's full NZ stride
        // even when Fixpipe writes only the final 16 rows.
        const auto slot = Catlass::layout::zN::MakeLayout<bfloat16_t>(TileRows, active.shape(1));
        const auto tile = slot.GetTileLayout({active.shape(0), active.shape(1)});
        Copy{}(dst, src, tile, accum, unitFlag);
    }
};

template <class G, bool Packed = false>
__aicore__ inline void Project(GM_ADDR input, GM_ADDR weight, GM_ADDR scratch)
{
    using namespace Catlass;
    constexpr auto TileRows = G::TileRows;
    constexpr auto TileCols = G::TileCols;
    constexpr auto ProjectedCols = G::Interleave ? 2 * TileCols : TileCols;
    constexpr auto Inner = G::Inner;
    using Nd = Gemm::GemmType<bfloat16_t, layout::RowMajor>;
    using Nz = Gemm::GemmType<bfloat16_t, layout::zN>;
    using DefaultTileCopy = Gemm::Tile::TileCopy<Arch::AtlasA2, Nd, Nz, Nd>;
    struct PackedTileCopy : DefaultTileCopy {
        using CopyL0CToGm = PackedProjectionCopy<TileRows>;
    };
    using TileCopy = std::conditional_t<Packed, PackedTileCopy, DefaultTileCopy>;
    // Preload the next Prefill projection's first K panel while computing the
    // last panel of this projection. Keep K in its original order.
    using Dispatch = std::conditional_t<Packed, Gemm::MmadAtlasA2Preload<true, false>,
                                        Gemm::MmadAtlasA2Pingpong<true>>;
    using Pipeline = Gemm::Block::BlockMmad<
        Dispatch, GemmShape<TileRows, ProjectedCols, 256>,
        GemmShape<TileRows, ProjectedCols, 64>, Nd, Nz, Nd, void, TileCopy>;
    static_assert(Packed != G::Interleave);

    GlobalTensor<bfloat16_t> a, b, staging;
    a.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(input));
    b.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(weight));
    staging.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(scratch));

    Arch::Resource<Arch::AtlasA2> resource;
    Pipeline matmul(resource);
    const auto aLayout = layout::RowMajor(G::Rows, Inner);
    const auto bLayout = layout::zN::MakeLayout<bfloat16_t>(Inner, 2 * G::Width);
    const auto cLayout = layout::RowMajor(TileRows, ProjectedCols);
    const uint32_t core = GetBlockIdx();
    for (uint32_t tile = core, wave = 0; tile < G::Tiles; tile += G::CubeCores, ++wave) {
        const uint16_t slot = wave % G::Slots;
        if (wave >= G::Slots) {
            CrossCoreWaitFlag(Released + slot);
        }
        const uint32_t row = G::TileRow(tile);
        const uint32_t column = G::TileCol(tile);
        const uint32_t offset = G::SlotOffset(core, slot);
        // Fixpipe rounds each projected value to BF16 before the epilogue reads it.
        if constexpr (G::Interleave) {
            matmul(a[row * Inner], aLayout, b[bLayout.GetOffset({0, 2 * column})], bLayout,
                   staging[offset], cLayout, {G::ValidRows(row), ProjectedCols, Inner});
        } else {
            const auto inputTile = a[row * Inner];
            const auto upWeight = b[bLayout.GetOffset({0, G::Width + column})];
            const GemmCoord shape{G::ValidRows(row), TileCols, Inner};
            const bool hasNext = tile + G::CubeCores < G::Tiles;
            const uint32_t next = hasNext ? tile + G::CubeCores : tile;
            const uint32_t nextRow = G::TileRow(next);
            const uint32_t nextCol = G::TileCol(next);
            matmul(inputTile, aLayout, b[bLayout.GetOffset({0, column})], bLayout,
                   staging[offset], cLayout, inputTile, upWeight, shape, shape, wave == 0, true);
            // The lookahead only reads input and weights. The slot wait at the
            // top of the loop still protects the next projection's writeback.
            matmul(inputTile, aLayout, upWeight, bLayout, staging[offset + G::TileElements],
                   cLayout, a[nextRow * Inner], b[bLayout.GetOffset({0, nextCol})], shape,
                   {G::ValidRows(nextRow), TileCols, Inner}, false, hasNext);
        }
        CrossCoreSetFlag<IntraCore, PIPE_FIX>(Ready + slot);
    }
}
#endif

#if defined(__DAV_C220_VEC__)
template <class G, bool Packed>
__aicore__ inline void LoadBatch(
    TQue<QuePosition::VECIN, 2> &queue, const GlobalTensor<bfloat16_t> &staging,
    uint32_t slot, uint32_t row, uint16_t rows)
{
    const uint32_t elements = rows * G::TileCols;
    constexpr auto Bf16Block = 32 / sizeof(bfloat16_t);
    constexpr auto ColumnBlocks = G::TileCols / Bf16Block;
    auto source = queue.AllocTensor<bfloat16_t>();
    if constexpr (Packed) {
        const auto offset = slot + row * Bf16Block;
        const DataCopyParams Load{ColumnBlocks, rows, static_cast<uint16_t>(G::TileRows - rows), 0};
        DataCopy(source, staging[offset], Load);
        DataCopy(source[elements], staging[offset + G::TileElements], Load);
    } else {
        const auto offset = slot + row * 2 * G::TileCols;
        const DataCopyParams Load{G::BatchRows, ColumnBlocks, ColumnBlocks, 0};
        DataCopy(source, staging[offset], Load);
        DataCopy(source[elements], staging[offset + G::TileCols], Load);
    }
    queue.EnQue(source);
}

template <class G, bool Packed = false>
__aicore__ inline void Activate(GM_ADDR scratch, GM_ADDR output)
{
    constexpr auto LaneRows = G::TileRows / 2;
    constexpr auto TileCols = G::TileCols;
    constexpr auto BatchRows = G::BatchRows;
    constexpr auto BatchElements = BatchRows * TileCols;
    constexpr auto FloatTiles = Packed ? 2 : 3;
    constexpr auto Bf16Block = 32 / sizeof(bfloat16_t);
    constexpr auto ColumnBlocks = TileCols / Bf16Block;
    static_assert(Packed != G::Interleave);
    static_assert(!Packed || (G::Rows % Bf16Block == 0 && BatchRows % Bf16Block == 0));
    static_assert(Packed || G::Rows % BatchRows == 0);
    // Two input slots hold gate and up, and two output slots hold the product.
    static_assert((6 * sizeof(bfloat16_t) + FloatTiles * sizeof(float)) * BatchElements
                  <= 192 * 1024);
    GlobalTensor<bfloat16_t> staging, out;
    staging.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(scratch));
    out.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(output));

    TPipe pipe;
    TQue<QuePosition::VECIN, 2> inputs;
    TQue<QuePosition::VECOUT, 2> outputs;
    TBuf<TPosition::VECCALC> work;
    pipe.InitBuffer(inputs, 2, 2 * BatchElements * sizeof(bfloat16_t));
    pipe.InitBuffer(outputs, 2, BatchElements * sizeof(bfloat16_t));
    pipe.InitBuffer(work, FloatTiles * BatchElements * sizeof(float));
    auto gate = work.Get<float>();
    auto up = gate[BatchElements];
    // Prefill reuses the denominator tile for up after division finishes.
    auto denominator = Packed ? up : up[BatchElements];

    const DataCopyParams StoreNd{BatchRows, ColumnBlocks, 0,
                                 (G::Width - TileCols) / Bf16Block};
    // Copy only valid rows in the final NZ tile, in whole BF16 fractals.
    const auto batchRows = [](uint32_t remaining) -> uint16_t {
        return Packed && remaining < BatchRows ? remaining : BatchRows;
    };
    const uint32_t core = GetBlockIdx() / 2;
    const uint32_t lane = GetSubBlockIdx() * LaneRows;
    for (uint32_t tile = core, wave = 0; tile < G::Tiles; tile += G::CubeCores, ++wave) {
        const uint16_t slot = wave % G::Slots;
        const uint32_t offset = G::SlotOffset(core, slot);
        const uint32_t row = G::TileRow(tile);
        const uint32_t col = G::TileCol(tile);
        const uint32_t laneEnd = lane + LaneRows;
        const uint32_t end = G::ValidRows(row) < laneEnd ? G::ValidRows(row) : laneEnd;

        CrossCoreWaitFlag(Ready + slot);
        if (lane < end) {
            LoadBatch<G, Packed>(inputs, staging, offset, lane, batchRows(end - lane));
        }
        for (uint32_t r = lane; r < end; r += BatchRows) {
            if (r + BatchRows < end) {
                LoadBatch<G, Packed>(inputs, staging, offset, r + BatchRows,
                                     batchRows(end - r - BatchRows));
            }
            const auto rows = batchRows(end - r);
            const uint32_t elements = rows * TileCols;
            auto source = inputs.DeQue<bfloat16_t>();
            auto result = outputs.AllocTensor<bfloat16_t>();
            Cast(gate, source, RoundMode::CAST_NONE, elements);
            if constexpr (!Packed) {
                Cast(up, source[elements], RoundMode::CAST_NONE, elements);
                inputs.FreeTensor(source);
            }
            PipeBarrier<PIPE_V>();
            Muls(denominator, gate, -1.0f, elements);
            PipeBarrier<PIPE_V>();
            Exp(denominator, denominator, elements);
            PipeBarrier<PIPE_V>();
            Adds(denominator, denominator, 1.0f, elements);
            PipeBarrier<PIPE_V>();
            Div(gate, gate, denominator, elements);
            PipeBarrier<PIPE_V>();
            Cast(result, gate, RoundMode::CAST_RINT, elements);
            if constexpr (Packed) {
                Cast(up, source[elements], RoundMode::CAST_NONE, elements);
                inputs.FreeTensor(source);
            }
            PipeBarrier<PIPE_V>();
            // Preserve the SiLU writeback that the separate BF16 Mul would read.
            Cast(gate, result, RoundMode::CAST_NONE, elements);
            PipeBarrier<PIPE_V>();
            Mul(gate, gate, up, elements);
            PipeBarrier<PIPE_V>();
            Cast(result, gate, RoundMode::CAST_RINT, elements);
            outputs.EnQue(result);
            result = outputs.DeQue<bfloat16_t>();
            if constexpr (Packed) {
                const DataCopyParams StoreNz{ColumnBlocks, rows, 0,
                                             static_cast<uint16_t>(G::Rows - rows)};
                DataCopy(out[col * G::Rows + (row + r) * Bf16Block], result, StoreNz);
            } else {
                DataCopy(out[(row + r) * G::Width + col], result, StoreNd);
            }
            outputs.FreeTensor(result);
        }
        // Both lanes release each reused slot, including the inactive tail lane.
        if (tile + G::Slots * G::CubeCores < G::Tiles) {
            CrossCoreSetFlag<IntraCore, PIPE_MTE3>(Released + slot);
        }
    }
}
#endif
} // namespace
