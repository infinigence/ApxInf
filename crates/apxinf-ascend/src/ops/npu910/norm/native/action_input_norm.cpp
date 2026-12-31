#include "kernel_operator.h"

using namespace AscendC;

extern "C" __global__ __aicore__ void pi05_action_input_norm(
    GM_ADDR projection, GM_ADDR bias, GM_ADDR style, GM_ADDR hidden, GM_ADDR normalized,
    float eps) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    constexpr uint32_t rows = 50;
    constexpr uint32_t cols = 1024;
    const uint32_t first = GetBlockIdx() * rows / GetBlockNum();
    const uint32_t end = (GetBlockIdx() + 1) * rows / GetBlockNum();
    const uint32_t blockRows = end - first;
    const uint32_t count = blockRows * cols;

    TPipe pipe;
    TQue<QuePosition::VECIN, 1> inputQueue;
    TQue<QuePosition::VECOUT, 1> outputQueue;
    TBuf<TPosition::VECCALC> valuesBuffer, squareBuffer, styleBuffer, sumsBuffer;
    pipe.InitBuffer(inputQueue, 1, (count + 3 * cols) * sizeof(bfloat16_t));
    pipe.InitBuffer(outputQueue, 1, 2 * count * sizeof(bfloat16_t));
    pipe.InitBuffer(valuesBuffer, count * sizeof(float));
    pipe.InitBuffer(squareBuffer, count * sizeof(float));
    pipe.InitBuffer(styleBuffer, 3 * cols * sizeof(float));
    constexpr uint32_t sumStride = 32 / sizeof(float);
    pipe.InitBuffer(sumsBuffer, blockRows * sumStride * sizeof(float));

    GlobalTensor<bfloat16_t> gx, gb, gs, gh, gn;
    gx.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(projection), rows * cols);
    gb.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(bias), cols);
    gs.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(style), 2 * cols);
    gh.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(hidden), rows * cols);
    gn.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(normalized), rows * cols);

    auto input = inputQueue.AllocTensor<bfloat16_t>();
    DataCopy(input, gx[first * cols], count);
    DataCopy(input[count], gb, cols);
    DataCopy(input[count + cols], gs, 2 * cols);
    inputQueue.EnQue(input);
    input = inputQueue.DeQue<bfloat16_t>();

    auto values = valuesBuffer.Get<float>();
    auto squares = squareBuffer.Get<float>();
    auto biasF32 = styleBuffer.Get<float>();
    auto scale = biasF32[cols];
    auto shift = biasF32[2 * cols];
    auto sums = sumsBuffer.Get<float>();
    Cast(values, input, RoundMode::CAST_NONE, count);
    Cast(biasF32, input[count], RoundMode::CAST_NONE, 3 * cols);
    inputQueue.FreeTensor(input);
    PipeBarrier<PIPE_V>();
    for (uint32_t row = 0; row < blockRows; ++row) {
        const uint32_t offset = row * cols;
        Add(values[offset], values[offset], biasF32, cols);
    }
    PipeBarrier<PIPE_V>();

    auto out = outputQueue.AllocTensor<bfloat16_t>();
    auto norm = out[count];
    // The residual and the RMSNorm both consume the BF16-rounded bias sum.
    Cast(out, values, RoundMode::CAST_RINT, count);
    PipeBarrier<PIPE_V>();
    Cast(values, out, RoundMode::CAST_NONE, count);
    PipeBarrier<PIPE_V>();
    Mul(squares, values, values, count);
    PipeBarrier<PIPE_V>();
    for (uint32_t row = 0; row < blockRows; ++row) {
        auto rowSquares = squares[row * cols];
        ReduceSum(sums[row * sumStride], rowSquares, rowSquares, cols);
    }
    PipeBarrier<PIPE_ALL>();
    for (uint32_t row = 0; row < blockRows; ++row) {
        const uint32_t offset = row * cols;
        const float inv = 1.0f / sqrt(sums.GetValue(row * sumStride) / cols + eps);
        Muls(values[offset], values[offset], inv, cols);
    }
    PipeBarrier<PIPE_V>();
    // Match the rounding after RMS, scale multiplication, and residual add.
    Cast(norm, values, RoundMode::CAST_RINT, count);
    PipeBarrier<PIPE_V>();
    Cast(values, norm, RoundMode::CAST_NONE, count);
    PipeBarrier<PIPE_V>();
    for (uint32_t row = 0; row < blockRows; ++row) {
        const uint32_t offset = row * cols;
        Mul(squares[offset], values[offset], scale, cols);
    }
    PipeBarrier<PIPE_V>();
    Cast(norm, squares, RoundMode::CAST_RINT, count);
    PipeBarrier<PIPE_V>();
    Cast(squares, norm, RoundMode::CAST_NONE, count);
    PipeBarrier<PIPE_V>();
    Add(squares, squares, values, count);
    PipeBarrier<PIPE_V>();
    Cast(norm, squares, RoundMode::CAST_RINT, count);
    PipeBarrier<PIPE_V>();
    Cast(squares, norm, RoundMode::CAST_NONE, count);
    PipeBarrier<PIPE_V>();
    for (uint32_t row = 0; row < blockRows; ++row) {
        const uint32_t offset = row * cols;
        Add(values[offset], squares[offset], shift, cols);
    }
    PipeBarrier<PIPE_V>();
    Cast(norm, values, RoundMode::CAST_RINT, count);

    outputQueue.EnQue(out);
    out = outputQueue.DeQue<bfloat16_t>();
    DataCopy(gh[first * cols], out, count);
    DataCopy(gn[first * cols], out[count], count);
    outputQueue.FreeTensor(out);
}
