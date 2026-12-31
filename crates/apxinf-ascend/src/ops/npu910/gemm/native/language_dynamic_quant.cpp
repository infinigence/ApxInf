#include "kernel_operator.h"

using namespace AscendC;

namespace {
constexpr uint32_t Rows = 951;
constexpr uint32_t Cols = 2048;
constexpr uint32_t RowsPerBlock = 24;
constexpr uint32_t TileRows = 4;
constexpr uint32_t Blocks = (Rows + RowsPerBlock - 1) / RowsPerBlock;
constexpr uint32_t TileElements = TileRows * Cols;
constexpr uint32_t VectorLanes = 64;
static_assert(TileElements / VectorLanes <= 255);
static_assert(RowsPerBlock % TileRows == 0 && RowsPerBlock % 8 == 0);

__aicore__ inline void EnqueueInput(TQue<QuePosition::VECIN, 1>& queue,
                                   const GlobalTensor<bfloat16_t>& input,
                                   uint32_t first, uint32_t count) {
    auto local = queue.AllocTensor<bfloat16_t>();
    DataCopy(local, input[first * Cols], count * Cols);
    queue.EnQue(local);
}

__aicore__ inline void RunDynamicQuant(GM_ADDR input, GM_ADDR codes, GM_ADDR scales) {
    const uint32_t first = GetBlockIdx() * RowsPerBlock;
    const uint32_t end = first + RowsPerBlock < Rows ? first + RowsPerBlock : Rows;

    TPipe pipe;
    TQue<QuePosition::VECIN, 1> inputQueue;
    TQue<QuePosition::VECOUT, 1> codeQueue, scaleQueue;
    TBuf<TPosition::VECCALC> valuesBuffer, workBuffer, partialBuffer, reduceBuffer;
    TBuf<TPosition::VECCALC> scaleTileBuffer, offsetBuffer;
    pipe.InitBuffer(inputQueue, 1, TileElements * sizeof(bfloat16_t));
    pipe.InitBuffer(codeQueue, 1, TileElements * sizeof(int8_t));
    pipe.InitBuffer(scaleQueue, 1, RowsPerBlock * sizeof(float));
    pipe.InitBuffer(valuesBuffer, TileElements * sizeof(float));
    pipe.InitBuffer(workBuffer, TileElements * sizeof(float));
    pipe.InitBuffer(partialBuffer, TileElements / VectorLanes * sizeof(float));
    pipe.InitBuffer(reduceBuffer, (8 + 3) * 32);
    pipe.InitBuffer(scaleTileBuffer, RowsPerBlock / TileRows * 32);
    pipe.InitBuffer(offsetBuffer, RowsPerBlock * sizeof(uint32_t));

    GlobalTensor<bfloat16_t> gx;
    GlobalTensor<int8_t> gc;
    GlobalTensor<float> gs;
    gx.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(input));
    gc.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(codes));
    gs.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(scales));

    auto values = valuesBuffer.Get<float>();
    auto work = workBuffer.Get<float>();
    auto partials = partialBuffer.Get<float>();
    auto broadcast = reduceBuffer.Get<float>();
    auto maxima = broadcast[64];
    auto limit = maxima[8];
    auto factors = limit[8];
    auto scaleTiles = scaleTileBuffer.Get<float>();
    auto offsets = offsetBuffer.Get<uint32_t>();
    for (uint32_t i = 0; i < end - first; ++i) {
        offsets.SetValue(i, (i / TileRows * 8 + i % TileRows) * sizeof(float));
    }
    auto ready = pipe.FetchEventID(HardEvent::S_V);
    SetFlag<HardEvent::S_V>(ready);
    WaitFlag<HardEvent::S_V>(ready);
    Duplicate(limit, 127.0f, 8);

    EnqueueInput(inputQueue, gx, first, TileRows);
    for (uint32_t row = first; row < end; row += TileRows) {
        const uint32_t count = end - row < TileRows ? end - row : TileRows;
        const uint32_t elements = count * Cols;
        auto in = inputQueue.DeQue<bfloat16_t>();
        Cast(values, in, RoundMode::CAST_NONE, elements);
        inputQueue.FreeTensor(in);
        const uint32_t next = row + TileRows;
        if (next < end) {
            EnqueueInput(inputQueue, gx, next, end - next < TileRows ? end - next : TileRows);
        }

        Abs(work, values, elements);
        WholeReduceMax(partials, work, VectorLanes, elements / VectorLanes, 1, 1, 8,
                       ReduceOrder::ORDER_ONLY_VALUE);
        WholeReduceMax(maxima, partials, Cols / VectorLanes, count, 1, 1,
                       Cols / VectorLanes / 8, ReduceOrder::ORDER_ONLY_VALUE);
        // Match CANN's separate scale multiplication and code-path division.
        Muls(scaleTiles[(row - first) / TileRows * 8], maxima, 1.0f / 127.0f, count);
        Div(factors, limit, maxima, count);
        Brcb(broadcast, factors, 1, {1, 8});
        for (uint32_t i = 0; i < count; ++i) {
            auto data = values[i * Cols];
            Mul(data, data, broadcast[i * 8], VectorLanes, Cols / VectorLanes, {1, 1, 0, 8, 8, 0});
        }

        auto out = codeQueue.AllocTensor<int8_t>();
        auto integers = work.ReinterpretCast<int16_t>();
        auto halves = values.ReinterpretCast<half>();
        Cast(integers, values, RoundMode::CAST_RINT, elements);
        Cast(halves, integers, RoundMode::CAST_ROUND, elements);
        Cast(out, halves, RoundMode::CAST_TRUNC, elements);
        codeQueue.EnQue(out);
        auto quantized = codeQueue.DeQue<int8_t>();
        DataCopy(gc[row * Cols], quantized, elements);
        codeQueue.FreeTensor(quantized);
    }

    auto localScales = scaleQueue.AllocTensor<float>();
    Gather(localScales, scaleTiles, offsets, 0, end - first);
    scaleQueue.EnQue(localScales);
    auto out = scaleQueue.DeQue<float>();
    DataCopyPad(gs[first], out, DataCopyExtParams{1, (end - first) * uint32_t{sizeof(float)}, 0, 0, 0});
    scaleQueue.FreeTensor(out);
}
}

extern "C" __global__ __aicore__ void pi05_language_dynamic_quant(
    GM_ADDR input, GM_ADDR codes, GM_ADDR scales) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    RunDynamicQuant(input, codes, scales);
}

#ifndef ASCENDC_CPU_DEBUG
extern "C" void launch_language_dynamic_quant(void* stream, void* input, void* codes, void* scales) {
    pi05_language_dynamic_quant<<<Blocks, nullptr, stream>>>(input, codes, scales);
}
#endif
