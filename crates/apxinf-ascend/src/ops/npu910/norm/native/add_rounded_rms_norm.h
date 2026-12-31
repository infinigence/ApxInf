#pragma once

#include "kernel_operator.h"

namespace {
using namespace AscendC;

constexpr uint32_t ADD_RMS_WIDTH = 2048;
constexpr uint32_t ADD_RMS_TILE_ROWS = 4;

__aicore__ inline void enqueue_add_rms_input(
    TQue<QuePosition::VECIN, 2>& queue, const GlobalTensor<bfloat16_t>& x,
    const GlobalTensor<bfloat16_t>& residual, uint32_t first, uint32_t count) {
    auto input = queue.AllocTensor<bfloat16_t>();
    DataCopy(input, x[first * ADD_RMS_WIDTH], count * ADD_RMS_WIDTH);
    DataCopy(input[ADD_RMS_TILE_ROWS * ADD_RMS_WIDTH],
             residual[first * ADD_RMS_WIDTH], count * ADD_RMS_WIDTH);
    queue.EnQue(input);
}

// Normalize the same BF16 residual that is written back to global memory.
__aicore__ inline void AddRoundedRmsNorm(
    GM_ADDR x, GM_ADDR residual, GM_ADDR weight, GM_ADDR hidden,
    GM_ADDR normalized, uint32_t rows, float eps) {
    constexpr uint32_t tile = ADD_RMS_TILE_ROWS;
    constexpr uint32_t cols = ADD_RMS_WIDTH;
    uint32_t rowsPerBlock = (rows + GetBlockNum() - 1) / GetBlockNum();
    uint32_t first = GetBlockIdx() * rowsPerBlock;
    uint32_t end = first + rowsPerBlock < rows ? first + rowsPerBlock : rows;
    if (first >= end) return;

    TPipe pipe;
    TQue<QuePosition::VECIN, 2> inputQueue;
    TQue<QuePosition::VECIN, 1> weightQueue;
    // Single-buffer the residual output to keep four rows within the 192 KiB UB.
    TQue<QuePosition::VECOUT, 1> hiddenQueue;
    TQue<QuePosition::VECOUT, 2> normQueue;
    TBuf<TPosition::VECCALC> fBuffer, gBuffer, gammaBuffer, reduceBuffer, scratchBuffer;
    pipe.InitBuffer(inputQueue, 2, 2 * tile * cols * sizeof(bfloat16_t));
    pipe.InitBuffer(weightQueue, 1, cols * sizeof(bfloat16_t));
    pipe.InitBuffer(hiddenQueue, 1, tile * cols * sizeof(bfloat16_t));
    pipe.InitBuffer(normQueue, 2, tile * cols * sizeof(bfloat16_t));
    pipe.InitBuffer(fBuffer, tile * cols * sizeof(float));
    pipe.InitBuffer(gBuffer, tile * cols * sizeof(float));
    pipe.InitBuffer(gammaBuffer, cols * sizeof(float));
    pipe.InitBuffer(reduceBuffer, (8 + 4) * 32);
    pipe.InitBuffer(scratchBuffer, tile * cols / 64 * sizeof(float));

    GlobalTensor<bfloat16_t> gx, gr, gw, gh, gn;
    gx.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(x));
    gr.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(residual));
    gw.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(weight));
    gh.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(hidden));
    gn.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(normalized));

    auto f = fBuffer.Get<float>();
    auto g = gBuffer.Get<float>();
    auto gamma = gammaBuffer.Get<float>();
    auto partials = scratchBuffer.Get<float>();
    auto broadcast = reduceBuffer.Get<float>();
    auto packed = broadcast[64];
    auto factors = packed[8];
    auto one = factors[8];
    auto localWeight = weightQueue.AllocTensor<bfloat16_t>();
    DataCopy(localWeight, gw, cols);
    weightQueue.EnQue(localWeight);
    enqueue_add_rms_input(inputQueue, gx, gr, first, end - first < tile ? end - first : tile);
    localWeight = weightQueue.DeQue<bfloat16_t>();
    Cast(gamma, localWeight, RoundMode::CAST_NONE, cols);
    weightQueue.FreeTensor(localWeight);
    Duplicate(one, 1.0f, 8);

    for (uint32_t row = first; row < end; row += tile) {
        uint32_t count = end - row < tile ? end - row : tile;
        uint32_t elements = count * cols;
        auto input = inputQueue.DeQue<bfloat16_t>();
        Cast(f, input, RoundMode::CAST_NONE, elements);
        Cast(g, input[tile * cols], RoundMode::CAST_NONE, elements);
        inputQueue.FreeTensor(input);
        uint32_t ahead = row + tile;
        if (ahead < end) {
            enqueue_add_rms_input(inputQueue, gx, gr, ahead, end - ahead < tile ? end - ahead : tile);
        }

        // Match the BF16 residual boundary of separate Add and RMSNorm.
        auto sum = hiddenQueue.AllocTensor<bfloat16_t>();
        Add(f, f, g, elements);
        Cast(sum, f, RoundMode::CAST_RINT, elements);
        Cast(f, sum, RoundMode::CAST_NONE, elements);
        hiddenQueue.EnQue(sum);
        auto hiddenOut = hiddenQueue.DeQue<bfloat16_t>();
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
        auto normalizedOut = normQueue.AllocTensor<bfloat16_t>();
        for (uint32_t i = 0; i < count; ++i) {
            auto values = f[i * cols];
            Mul(values, values, gamma, cols);
        }
        Cast(normalizedOut, f, RoundMode::CAST_RINT, elements);
        normQueue.EnQue(normalizedOut);
        auto out = normQueue.DeQue<bfloat16_t>();
        DataCopy(gn[row * cols], out, elements);
        normQueue.FreeTensor(out);
    }
}
}  // namespace
