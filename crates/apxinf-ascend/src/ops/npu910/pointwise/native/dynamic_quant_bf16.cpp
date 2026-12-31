// Per-token symmetric dynamic quantization (BF16 -> INT8 codes + F32 scales)
// matching aclnnDynamicQuant: scale = amax * (1/127), codes =
// RINT(x * (127 / amax)). Zero rows are guarded with a tiny amax floor.

#include "kernel_operator.h"

using namespace AscendC;

namespace {
constexpr uint32_t VectorLanes = 64;

template <uint32_t Cols, uint32_t RowsPerBlock, uint32_t TileRows>
__aicore__ inline void EnqueueInput(
    TQue<QuePosition::VECIN, 1> &queue, const GlobalTensor<bfloat16_t> &input,
    uint32_t first, uint32_t count)
{
    auto local = queue.AllocTensor<bfloat16_t>();
    DataCopy(local, input[first * Cols], count * Cols);
    queue.EnQue(local);
}

template <uint32_t Cols, uint32_t RowsPerBlock, uint32_t TileRows>
__aicore__ inline void RunDynamicQuant(
    GM_ADDR input, GM_ADDR codes, GM_ADDR scales, uint32_t rows)
{
    constexpr uint32_t TileElements = TileRows * Cols;
    constexpr uint32_t PartialStride = Cols / VectorLanes;
    static_assert(Cols % VectorLanes == 0 && RowsPerBlock % TileRows == 0);
    static_assert(PartialStride <= 128 && TileElements / VectorLanes <= 255);
    const uint32_t first = GetBlockIdx() * RowsPerBlock;
    if (first >= rows) {
        return;
    }
    const uint32_t end = first + RowsPerBlock < rows ? first + RowsPerBlock : rows;

    TPipe pipe;
    TQue<QuePosition::VECIN, 1> inputQueue;
    TQue<QuePosition::VECOUT, 1> codeQueue, scaleQueue;
    TBuf<TPosition::VECCALC> valuesBuffer, workBuffer, partialBuffer, reduceBuffer;
    TBuf<TPosition::VECCALC> scaleTileBuffer, offsetBuffer;
    pipe.InitBuffer(inputQueue, 1, TileElements * sizeof(bfloat16_t));
    pipe.InitBuffer(codeQueue, 1, TileElements * sizeof(int8_t));
    pipe.InitBuffer(scaleQueue, 1, (RowsPerBlock * sizeof(float) + 31) / 32 * 32);
    pipe.InitBuffer(valuesBuffer, TileElements * sizeof(float));
    pipe.InitBuffer(workBuffer, TileElements * sizeof(float));
    pipe.InitBuffer(partialBuffer, TileElements / VectorLanes * sizeof(float));
    pipe.InitBuffer(reduceBuffer, (8 + 4) * 32);
    pipe.InitBuffer(scaleTileBuffer, RowsPerBlock / TileRows * 32);
    pipe.InitBuffer(offsetBuffer, (RowsPerBlock * sizeof(uint32_t) + 31) / 32 * 32);

    GlobalTensor<bfloat16_t> gx;
    GlobalTensor<int8_t> gc;
    GlobalTensor<float> gs;
    gx.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(input));
    gc.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t *>(codes));
    gs.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(scales));

    auto values = valuesBuffer.Get<float>();
    auto work = workBuffer.Get<float>();
    auto partials = partialBuffer.Get<float>();
    auto broadcast = reduceBuffer.Get<float>();
    auto maxima = broadcast[64];
    auto limit = maxima[8];
    auto factors = limit[8];
    auto extra = factors[8];
    auto scaleTiles = scaleTileBuffer.Get<float>();
    auto offsets = offsetBuffer.Get<uint32_t>();
    for (uint32_t i = 0; i < end - first; ++i) {
        offsets.SetValue(i, (i / TileRows * 8 + i % TileRows) * sizeof(float));
    }
    auto ready = pipe.FetchEventID(HardEvent::S_V);
    SetFlag<HardEvent::S_V>(ready);
    WaitFlag<HardEvent::S_V>(ready);
    Duplicate(limit, 127.0f, 8);

    EnqueueInput<Cols, RowsPerBlock, TileRows>(
        inputQueue, gx, first, end - first < TileRows ? end - first : TileRows);
    for (uint32_t row = first; row < end; row += TileRows) {
        const uint32_t count = end - row < TileRows ? end - row : TileRows;
        const uint32_t elements = count * Cols;
        auto in = inputQueue.DeQue<bfloat16_t>();
        Cast(values, in, RoundMode::CAST_NONE, elements);
        inputQueue.FreeTensor(in);
        const uint32_t next = row + TileRows;
        if (next < end) {
            EnqueueInput<Cols, RowsPerBlock, TileRows>(
                inputQueue, gx, next, end - next < TileRows ? end - next : TileRows);
        }
        PipeBarrier<PIPE_V>();
        Abs(work, values, elements);
        PipeBarrier<PIPE_V>();
        WholeReduceMax(partials, work, VectorLanes, elements / VectorLanes, 1, 1, 8,
                       ReduceOrder::ORDER_ONLY_VALUE);
        PipeBarrier<PIPE_V>();
        if constexpr (PartialStride <= VectorLanes) {
            WholeReduceMax(maxima, partials, PartialStride, count, 1, 1,
                           PartialStride / 8, ReduceOrder::ORDER_ONLY_VALUE);
        } else {
            // 6144 columns: 96 partial maxima per row; reduce the two
            // 32-aligned halves of every row in the tile.
            WholeReduceMax(maxima, partials, VectorLanes, count, 1, 1,
                           PartialStride / 8, ReduceOrder::ORDER_ONLY_VALUE);
            WholeReduceMax(extra, partials[VectorLanes], PartialStride - VectorLanes, count, 1, 1,
                           PartialStride / 8, ReduceOrder::ORDER_ONLY_VALUE);
            PipeBarrier<PIPE_V>();
            Max(maxima, maxima, extra, 8);
        }
        PipeBarrier<PIPE_V>();
        Adds(maxima, maxima, 1e-30f, count);
        PipeBarrier<PIPE_V>();
        Muls(scaleTiles[(row - first) / TileRows * 8], maxima, 1.0f / 127.0f, count);
        Div(factors, limit, maxima, count);
        PipeBarrier<PIPE_V>();
        Brcb(broadcast, factors, 1, {1, 8});
        PipeBarrier<PIPE_V>();
        for (uint32_t i = 0; i < count; ++i) {
            auto data = values[i * Cols];
            Mul(data, data, broadcast[i * 8], VectorLanes, Cols / VectorLanes,
                {1, 1, 0, 8, 8, 0});
        }
        PipeBarrier<PIPE_V>();
        auto out = codeQueue.AllocTensor<int8_t>();
        auto integers = work.ReinterpretCast<int16_t>();
        auto halves = values.ReinterpretCast<half>();
        Cast(integers, values, RoundMode::CAST_RINT, elements);
        PipeBarrier<PIPE_V>();
        Cast(halves, integers, RoundMode::CAST_ROUND, elements);
        PipeBarrier<PIPE_V>();
        Cast(out, halves, RoundMode::CAST_TRUNC, elements);
        codeQueue.EnQue(out);
        auto quantized = codeQueue.DeQue<int8_t>();
        DataCopy(gc[row * Cols], quantized, elements);
        codeQueue.FreeTensor(quantized);
        PipeBarrier<PIPE_V>();
    }

    auto localScales = scaleQueue.AllocTensor<float>();
    PipeBarrier<PIPE_V>();
    Gather(localScales, scaleTiles, offsets, 0, end - first);
    scaleQueue.EnQue(localScales);
    auto out = scaleQueue.DeQue<float>();
    DataCopyPad(gs[first], out,
                DataCopyExtParams{1, (end - first) * uint32_t{sizeof(float)}, 0, 0, 0});
    scaleQueue.FreeTensor(out);
}
} // namespace

extern "C" __global__ __aicore__ void apxinf_dynamic_quant_2048_bf16_910b(
    GM_ADDR input, GM_ADDR codes, GM_ADDR scales, uint32_t rows)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    RunDynamicQuant<2048, 24, 4>(input, codes, scales, rows);
}

extern "C" __global__ __aicore__ void apxinf_dynamic_quant_6144_bf16_910b(
    GM_ADDR input, GM_ADDR codes, GM_ADDR scales, uint32_t rows)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    RunDynamicQuant<6144, 10, 2>(input, codes, scales, rows);
}

// 320-row suffix variant: eight rows per block spread over all 40 AIV blocks
// (the ten-row schedule uses only 32 blocks for 320 rows).
extern "C" __global__ __aicore__ void apxinf_dynamic_quant_6144_320_bf16_910b(
    GM_ADDR input, GM_ADDR codes, GM_ADDR scales, uint32_t rows)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    RunDynamicQuant<6144, 8, 2>(input, codes, scales, rows);
}
