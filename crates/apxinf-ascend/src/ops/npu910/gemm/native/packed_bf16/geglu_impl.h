#pragma once

#include "kernel_operator.h"

using namespace AscendC;

namespace {
template <uint32_t Tile>
__aicore__ inline void EvaluateGeGlu(const LocalTensor<bfloat16_t> &result,
    const LocalTensor<bfloat16_t> &source, LocalTensor<float> up,
    LocalTensor<float> gate, LocalTensor<float> work)
{
    Cast(up, source, RoundMode::CAST_NONE, Tile);
    Cast(gate, source[Tile], RoundMode::CAST_NONE, Tile);
    PipeBarrier<PIPE_V>();

    // GELU's tanh approximation expressed as x / (1 + exp(-2 * z)),
    // where z = sqrt(2/pi) * (x + 0.044715 * x^3).
    // Clamp only the exponential argument's input to avoid cubic overflow.
    Mins(work, gate, 16.0f, Tile);
    PipeBarrier<PIPE_V>();
    Maxs(gate, work, -16.0f, Tile);
    PipeBarrier<PIPE_V>();
    Mul(work, gate, gate, Tile);
    PipeBarrier<PIPE_V>();
    Muls(work, work, -0.071354816f, Tile);
    PipeBarrier<PIPE_V>();
    Adds(work, work, -1.595769122f, Tile);
    PipeBarrier<PIPE_V>();
    Mul(work, work, gate, Tile);
    PipeBarrier<PIPE_V>();
    Exp(work, work, Tile);
    // Restore the original gate for the linear factor.
    Cast(gate, source[Tile], RoundMode::CAST_NONE, Tile);
    PipeBarrier<PIPE_V>();
    Adds(work, work, 1.0f, Tile);
    PipeBarrier<PIPE_V>();
    Div(work, gate, work, Tile);
    PipeBarrier<PIPE_V>();
    Mul(up, up, work, Tile);
    PipeBarrier<PIPE_V>();
    Cast(result, up, RoundMode::CAST_RINT, Tile);
}

template <uint32_t Width, uint32_t Tile>
__aicore__ inline void PrefetchTile(
    TQue<QuePosition::VECIN, 2> &queue, GlobalTensor<bfloat16_t> &inputGm, uint32_t tile)
{
    constexpr uint32_t tilesPerRow = Width / Tile;
    constexpr uint32_t elementsPerBlock = 32 / sizeof(bfloat16_t);
    const uint32_t inputOffset = (tile / tilesPerRow) * 2 * Width + (tile % tilesPerRow) * Tile;
    const DataCopyParams copy{2, Tile / elementsPerBlock, (Width - Tile) / elementsPerBlock, 0};
    auto source = queue.AllocTensor<bfloat16_t>();
    DataCopy(source, inputGm[inputOffset], copy);
    queue.EnQue(source);
}

template <uint32_t Width, uint32_t Tile, uint32_t PackedRows = 0>
__aicore__ inline void RunGeGlu(GM_ADDR input, GM_ADDR output, uint32_t rows)
{
    GlobalTensor<bfloat16_t> inputGm, outputGm;
    inputGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(input), 2 * rows * Width);
    outputGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(output), (PackedRows == 0 ? rows : PackedRows) * Width);

    TPipe pipe;
    TQue<QuePosition::VECIN, 2> inputQueue;
    TQue<QuePosition::VECOUT, 2> outputQueue;
    TBuf<TPosition::VECCALC> scratch;
    pipe.InitBuffer(inputQueue, 2, 2 * Tile * sizeof(bfloat16_t));
    pipe.InitBuffer(outputQueue, 2, Tile * sizeof(bfloat16_t));
    pipe.InitBuffer(scratch, 3 * Tile * sizeof(float));
    auto up = scratch.Get<float>();
    auto gate = up[Tile];
    auto work = gate[Tile];

    constexpr uint32_t tilesPerRow = Width / Tile;
    const uint32_t validTiles = rows * tilesPerRow;
    const uint32_t totalTiles = PackedRows == 0 ? validTiles : PackedRows * tilesPerRow;
    const uint32_t start = totalTiles * GetBlockIdx() / GetBlockNum();
    const uint32_t end = totalTiles * (GetBlockIdx() + 1) / GetBlockNum();
    if (start == end) {
        return;
    }
    if (start < validTiles) {
        PrefetchTile<Width, Tile>(inputQueue, inputGm, start);
    }
    for (uint32_t tile = start; tile < end; ++tile) {
        if (tile + 1 < end && tile + 1 < validTiles) {
            PrefetchTile<Width, Tile>(inputQueue, inputGm, tile + 1);
        }
        auto result = outputQueue.AllocTensor<bfloat16_t>();
        if (PackedRows == 0 || tile < validTiles) {
            auto source = inputQueue.DeQue<bfloat16_t>();

            EvaluateGeGlu<Tile>(result, source, up, gate, work);
            inputQueue.FreeTensor(source);
        } else {
            Duplicate(result.ReinterpretCast<uint16_t>(), static_cast<uint16_t>(0), Tile);
        }
        outputQueue.EnQue(result);

        result = outputQueue.DeQue<bfloat16_t>();
        if constexpr (PackedRows == 0) {
            DataCopy(outputGm[tile * Tile], result, Tile);
        } else {
            constexpr uint32_t blockElements = 32 / sizeof(bfloat16_t);
            const uint32_t row = tile / tilesPerRow;
            const uint32_t column = (tile % tilesPerRow) * Tile;
            const uint32_t offset = column * PackedRows + row * blockElements;
            // zN groups each 16-column block across all 64 rows.
            const DataCopyParams copy{Tile / blockElements, 1, 0, PackedRows - 1};
            DataCopy(outputGm[offset], result, copy);
        }
        outputQueue.FreeTensor(result);
    }
}
} // namespace
