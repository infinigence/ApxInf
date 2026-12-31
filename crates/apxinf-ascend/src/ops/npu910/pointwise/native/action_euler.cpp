#include "kernel_operator.h"

using namespace AscendC;

extern "C" __global__ __aicore__ void pi05_action_euler(
    GM_ADDR state, GM_ADDR velocity, GM_ADDR bias, GM_ADDR output, float dt) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    constexpr uint32_t rows = 50;
    constexpr uint32_t cols = 32;
    constexpr uint32_t capacity = rows * cols;
    const uint32_t first = GetBlockIdx() * rows / GetBlockNum();
    const uint32_t end = (GetBlockIdx() + 1) * rows / GetBlockNum();
    const uint32_t count = (end - first) * cols;

    TPipe pipe;
    TQue<QuePosition::VECIN, 1> inputQueue;
    TQue<QuePosition::VECOUT, 1> outputQueue;
    TBuf<TPosition::VECCALC> valuesBuffer, stateBuffer, biasBuffer;
    pipe.InitBuffer(inputQueue, 1, (2 * count + cols) * sizeof(bfloat16_t));
    pipe.InitBuffer(outputQueue, 1, count * sizeof(bfloat16_t));
    pipe.InitBuffer(valuesBuffer, count * sizeof(float));
    pipe.InitBuffer(stateBuffer, count * sizeof(float));
    pipe.InitBuffer(biasBuffer, cols * sizeof(float));

    GlobalTensor<bfloat16_t> gs, gv, gb, go;
    gs.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(state), capacity);
    gv.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(velocity), capacity);
    gb.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(bias), cols);
    go.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(output), capacity);

    auto input = inputQueue.AllocTensor<bfloat16_t>();
    DataCopy(input, gv[first * cols], count);
    DataCopy(input[count], gs[first * cols], count);
    DataCopy(input[2 * count], gb, cols);
    inputQueue.EnQue(input);
    input = inputQueue.DeQue<bfloat16_t>();

    auto values = valuesBuffer.Get<float>();
    auto stateF32 = stateBuffer.Get<float>();
    auto biasF32 = biasBuffer.Get<float>();
    Cast(values, input, RoundMode::CAST_NONE, count);
    Cast(stateF32, input[count], RoundMode::CAST_NONE, count);
    Cast(biasF32, input[2 * count], RoundMode::CAST_NONE, cols);
    inputQueue.FreeTensor(input);

    auto out = outputQueue.AllocTensor<bfloat16_t>();
    constexpr uint16_t rowStride = cols * sizeof(float) / 32;
    const BinaryRepeatParams broadcastBias{1, 1, 1, rowStride, rowStride, 0};
    Add(values, values, biasF32, cols, end - first, broadcastBias);
    // Preserve the BF16 rounding of the separate bias, scaling, and state add.
    Cast(out, values, RoundMode::CAST_RINT, count);
    Cast(values, out, RoundMode::CAST_NONE, count);
    Muls(values, values, dt, count);
    Cast(out, values, RoundMode::CAST_RINT, count);
    Cast(values, out, RoundMode::CAST_NONE, count);
    Add(values, stateF32, values, count);
    Cast(out, values, RoundMode::CAST_RINT, count);

    outputQueue.EnQue(out);
    out = outputQueue.DeQue<bfloat16_t>();
    DataCopy(go[first * cols], out, count);
    outputQueue.FreeTensor(out);
}
