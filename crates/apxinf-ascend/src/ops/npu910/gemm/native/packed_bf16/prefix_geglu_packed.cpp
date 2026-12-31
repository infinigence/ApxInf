#include "geglu_impl.h"

using namespace AscendC;

namespace {
constexpr uint32_t Rows = 951;
constexpr uint32_t PaddedRows = 960;
constexpr uint32_t Width = 16384;
constexpr uint32_t Lanes = 16;
constexpr uint32_t TileRows = 64;
constexpr uint32_t TileCols = 64;
constexpr uint32_t Tile = TileRows * TileCols;
constexpr uint32_t TilesPerColumn = PaddedRows / TileRows;

__aicore__ inline uint32_t TileOffset(uint32_t tile)
{
    return tile / TilesPerColumn * TileCols * PaddedRows
        + tile % TilesPerColumn * TileRows * Lanes;
}

__aicore__ inline void LoadTile(TQue<QuePosition::VECIN, 2> &queue,
    const GlobalTensor<bfloat16_t> &input, uint32_t tile)
{
    const uint32_t offset = TileOffset(tile);
    auto local = queue.AllocTensor<bfloat16_t>();
    const DataCopyParams copy{TileCols / Lanes, TileRows, PaddedRows - TileRows, 0};
    DataCopy(local, input[offset], copy);
    DataCopy(local[Tile], input[Width * PaddedRows + offset], copy);
    queue.EnQue(local);
}
}

extern "C" __global__ __aicore__ void apxinf_prefix_geglu_packed_910b(GM_ADDR input, GM_ADDR output)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    GlobalTensor<bfloat16_t> inputGm, outputGm;
    inputGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(input), 2 * PaddedRows * Width);
    outputGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(output), PaddedRows * Width);

    TPipe pipe;
    TQue<QuePosition::VECIN, 2> inputQueue;
    TQue<QuePosition::VECOUT, 2> outputQueue;
    TBuf<TPosition::VECCALC> scratch;
    pipe.InitBuffer(inputQueue, 2, 2 * Tile * sizeof(bfloat16_t));
    pipe.InitBuffer(outputQueue, 2, Tile * sizeof(bfloat16_t));
    pipe.InitBuffer(scratch, 3 * Tile * sizeof(float));

    constexpr uint32_t tiles = TilesPerColumn * (Width / TileCols);
    const uint32_t start = tiles * GetBlockIdx() / GetBlockNum();
    const uint32_t end = tiles * (GetBlockIdx() + 1) / GetBlockNum();
    if (start == end) {
        return;
    }
    LoadTile(inputQueue, inputGm, start);
    for (uint32_t tile = start; tile < end; ++tile) {
        if (tile + 1 < end) {
            LoadTile(inputQueue, inputGm, tile + 1);
        }
        auto source = inputQueue.DeQue<bfloat16_t>();
        auto up = scratch.Get<float>();
        auto result = outputQueue.AllocTensor<bfloat16_t>();
        EvaluateGeGlu<Tile>(result, source, up, up[Tile], up[2 * Tile]);
        inputQueue.FreeTensor(source);

        // The final row tile includes nine padding rows in every column fractal.
        if (tile % TilesPerColumn == TilesPerColumn - 1) {
            constexpr uint32_t valid = (Rows % TileRows) * Lanes;
            constexpr uint32_t padding = (PaddedRows - Rows) * Lanes;
            PipeBarrier<PIPE_V>();
            for (uint32_t fractal = 0; fractal < TileCols / Lanes; ++fractal) {
                Duplicate(result[fractal * TileRows * Lanes + valid].ReinterpretCast<uint16_t>(),
                    uint16_t{0}, padding);
            }
        }
        outputQueue.EnQue(result);
        result = outputQueue.DeQue<bfloat16_t>();
        const DataCopyParams store{TileCols / Lanes, TileRows, 0, PaddedRows - TileRows};
        DataCopy(outputGm[TileOffset(tile)], result, store);
        outputQueue.FreeTensor(result);
    }
}
