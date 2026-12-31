#pragma once

#include "kernel_operator.h"

namespace {
using namespace AscendC;

constexpr uint32_t RMS_QUANT_WIDTH = 2048;
constexpr uint32_t RMS_QUANT_TILE_ROWS = 4;

__aicore__ inline void enqueue_rms_quant_input(
    TQue<QuePosition::VECIN, 2>& queue, const GlobalTensor<bfloat16_t>& x,
    const GlobalTensor<bfloat16_t>& residual, uint32_t first, uint32_t count) {
    auto input = queue.AllocTensor<bfloat16_t>();
    DataCopy(input, x[first * RMS_QUANT_WIDTH], count * RMS_QUANT_WIDTH);
    DataCopy(input[RMS_QUANT_TILE_ROWS * RMS_QUANT_WIDTH],
             residual[first * RMS_QUANT_WIDTH], count * RMS_QUANT_WIDTH);
    queue.EnQue(input);
}

// Quantize the rounded normalization while the tile is still in UB.
template <uint32_t OutputDepth>
__aicore__ inline void AddRmsDynamicQuant(
    GM_ADDR x, GM_ADDR residual, GM_ADDR weight, GM_ADDR hidden,
    GM_ADDR codes, GM_ADDR scales, uint32_t rows, float eps) {
    constexpr uint32_t tile = RMS_QUANT_TILE_ROWS;
    constexpr uint32_t cols = RMS_QUANT_WIDTH;
    uint32_t rowsPerBlock = (rows + GetBlockNum() - 1) / GetBlockNum();
    uint32_t first = GetBlockIdx() * rowsPerBlock;
    uint32_t end = first + rowsPerBlock < rows ? first + rowsPerBlock : rows;
    if (first >= end) return;

    TPipe pipe;
    TQue<QuePosition::VECIN, 2> inputQueue;
    TQue<QuePosition::VECIN, 1> weightQueue;
    TQue<QuePosition::VECOUT, OutputDepth> hiddenQueue, codeQueue;
    TQue<QuePosition::VECOUT, 1> scaleQueue;
    TBuf<TPosition::VECCALC> fBuffer, gBuffer, gammaBuffer, reduceBuffer, scratchBuffer;
    TBuf<TPosition::VECCALC> scaleTilesBuffer, offsetsBuffer;
    pipe.InitBuffer(inputQueue, 2, 2 * tile * cols * sizeof(bfloat16_t));
    pipe.InitBuffer(weightQueue, 1, cols * sizeof(bfloat16_t));
    pipe.InitBuffer(hiddenQueue, OutputDepth, tile * cols * sizeof(bfloat16_t));
    pipe.InitBuffer(codeQueue, OutputDepth, tile * cols * sizeof(int8_t));
    pipe.InitBuffer(scaleQueue, 1, (rowsPerBlock + 7) / 8 * 32);
    pipe.InitBuffer(fBuffer, tile * cols * sizeof(float));
    pipe.InitBuffer(gBuffer, tile * cols * sizeof(float));
    pipe.InitBuffer(gammaBuffer, cols * sizeof(float));
    pipe.InitBuffer(reduceBuffer, (8 + 4) * 32);
    pipe.InitBuffer(scaleTilesBuffer, (rowsPerBlock + tile - 1) / tile * 32);
    pipe.InitBuffer(offsetsBuffer, (rowsPerBlock + 7) / 8 * 32);
    pipe.InitBuffer(scratchBuffer, tile * cols / 64 * sizeof(float));

    GlobalTensor<bfloat16_t> gx, gr, gw, gh;
    GlobalTensor<int8_t> gc;
    GlobalTensor<float> gs;
    gx.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(x));
    gr.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(residual));
    gw.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(weight));
    gh.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(hidden));
    gc.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(codes));
    gs.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(scales));

    auto f = fBuffer.Get<float>();
    auto g = gBuffer.Get<float>();
    auto gamma = gammaBuffer.Get<float>();
    auto partials = scratchBuffer.Get<float>();
    auto broadcast = reduceBuffer.Get<float>();
    auto packed = broadcast[64];
    auto factors = packed[8];
    auto one = factors[8];
    auto limit = one[8];
    auto scaleTiles = scaleTilesBuffer.Get<float>();
    auto scaleOffsets = offsetsBuffer.Get<uint32_t>();
    // Each tile writes one aligned scale slot. Gather the live scales once at the end.
    for (uint32_t i = 0; i < end - first; ++i) {
        scaleOffsets.SetValue(i, (i / tile * 8 + i % tile) * sizeof(float));
    }
    auto scalarReady = GetTPipePtr()->FetchEventID(HardEvent::S_V);
    SetFlag<HardEvent::S_V>(scalarReady);
    WaitFlag<HardEvent::S_V>(scalarReady);
    auto localScales = scaleQueue.AllocTensor<float>();
    auto localWeight = weightQueue.AllocTensor<bfloat16_t>();
    DataCopy(localWeight, gw, cols);
    weightQueue.EnQue(localWeight);
    enqueue_rms_quant_input(inputQueue, gx, gr, first, end - first < tile ? end - first : tile);
    localWeight = weightQueue.DeQue<bfloat16_t>();
    Cast(gamma, localWeight, RoundMode::CAST_NONE, cols);
    weightQueue.FreeTensor(localWeight);
    Duplicate(one, 1.0f, 8);
    Duplicate(limit, 127.0f, 8);

    for (uint32_t row = first; row < end; row += tile) {
        uint32_t count = end - row < tile ? end - row : tile;
        uint32_t elements = count * cols;
        auto input = inputQueue.DeQue<bfloat16_t>();
        Cast(f, input, RoundMode::CAST_NONE, elements);
        Cast(g, input[tile * cols], RoundMode::CAST_NONE, elements);
        inputQueue.FreeTensor(input);
        uint32_t ahead = row + tile;
        if (ahead < end) {
            enqueue_rms_quant_input(inputQueue, gx, gr, ahead, end - ahead < tile ? end - ahead : tile);
        }

        // CANN writes a rounded residual but computes RMS from the FP32 sum.
        auto sum = hiddenQueue.template AllocTensor<bfloat16_t>();
        Add(f, f, g, elements);
        Cast(sum, f, RoundMode::CAST_RINT, elements);
        hiddenQueue.EnQue(sum);
        auto hiddenOut = hiddenQueue.template DeQue<bfloat16_t>();
        DataCopy(gh[row * cols], hiddenOut, elements);
        hiddenQueue.FreeTensor(hiddenOut);

        Mul(g, f, f, elements);
        Muls(g, g, 1.0f / cols, elements);
        WholeReduceSum(partials, g, 64, elements / 64, 1, 1, 8);
        WholeReduceSum(packed, partials, cols / 64, count, 1, 1, cols / 64 / 8);
        Adds(packed, packed, eps, count);
        Sqrt(packed, packed, count);
        Div(factors, one, packed, count);
        Brcb(broadcast, factors, 1, {1, 8});
        for (uint32_t i = 0; i < count; ++i) {
            auto values = f[i * cols];
            Mul(values, values, broadcast[i * 8], 64, cols / 64, {1, 1, 0, 8, 8, 0});
        }
        // Preserve AddRmsNorm's BF16 rounding before and after weighting.
        auto rounded = g.ReinterpretCast<bfloat16_t>();
        Cast(rounded, f, RoundMode::CAST_RINT, elements);
        Cast(f, rounded, RoundMode::CAST_NONE, elements);
        for (uint32_t i = 0; i < count; ++i) {
            auto values = f[i * cols];
            Mul(values, values, gamma, cols);
        }
        Cast(rounded, f, RoundMode::CAST_RINT, elements);
        Cast(f, rounded, RoundMode::CAST_NONE, elements);
        Abs(g, f, elements);
        WholeReduceMax(partials, g, 64, elements / 64, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
        WholeReduceMax(packed, partials, cols / 64, count, 1, 1, cols / 64 / 8,
                       ReduceOrder::ORDER_ONLY_VALUE);
        // DynamicQuant stores max * (1/127) and uses a separate vector division for the codes.
        Muls(scaleTiles[(row - first) / tile * 8], packed, 1.0f / 127.0f, count);
        Div(factors, limit, packed, count);
        Brcb(broadcast, factors, 1, {1, 8});
        for (uint32_t i = 0; i < count; ++i) {
            auto values = f[i * cols];
            Mul(values, values, broadcast[i * 8], 64, cols / 64, {1, 1, 0, 8, 8, 0});
        }
        auto out = codeQueue.template AllocTensor<int8_t>();
        auto integers = g.ReinterpretCast<int16_t>();
        auto halves = f.ReinterpretCast<half>();
        Cast(integers, f, RoundMode::CAST_RINT, elements);
        Cast(halves, integers, RoundMode::CAST_ROUND, elements);
        Cast(out, halves, RoundMode::CAST_TRUNC, elements);
        codeQueue.EnQue(out);
        auto codeOut = codeQueue.template DeQue<int8_t>();
        DataCopy(gc[row * cols], codeOut, elements);
        codeQueue.FreeTensor(codeOut);
    }

    Gather(localScales, scaleTiles, scaleOffsets, 0, end - first);
    scaleQueue.EnQue(localScales);
    auto scaleOut = scaleQueue.DeQue<float>();
    DataCopyPad(gs[first], scaleOut, DataCopyExtParams{1, (end - first) * uint32_t{sizeof(float)}, 0, 0, 0});
    scaleQueue.FreeTensor(scaleOut);
}
}  // namespace
