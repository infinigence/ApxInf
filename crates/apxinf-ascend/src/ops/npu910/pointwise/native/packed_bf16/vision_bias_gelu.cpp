#include "kernel_operator.h"
#include "lib/activation/gelu.h"

using namespace AscendC;

extern "C" __global__ __aicore__ void apxinf_vision_bias_gelu_910b(
    GM_ADDR input, GM_ADDR bias, GM_ADDR output)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    constexpr uint32_t rows = 768;
    constexpr uint32_t width = 4304;
    constexpr uint32_t bf16Bytes = width * sizeof(bfloat16_t);
    constexpr uint32_t fp32Bytes = width * sizeof(float);
    static_assert(bf16Bytes % 32 == 0);

    GlobalTensor<bfloat16_t> inputGm, biasGm, outputGm;
    inputGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(input), rows * width);
    biasGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(bias), width);
    outputGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(output), rows * width);

    TPipe pipe;
    TQue<QuePosition::VECIN, 2> inputQueue;
    TQue<QuePosition::VECOUT, 2> outputQueue;
    TBuf<TPosition::VECCALC> vectors, geluScratch;
    pipe.InitBuffer(inputQueue, 2, bf16Bytes);
    pipe.InitBuffer(outputQueue, 2, bf16Bytes);
    pipe.InitBuffer(vectors, 3 * fp32Bytes);
    pipe.InitBuffer(geluScratch, 2 * fp32Bytes);
    auto biasFp32 = vectors.Get<float>();
    auto x = biasFp32[width];
    auto activated = x[width];

    auto biasLocal = inputQueue.AllocTensor<bfloat16_t>();
    DataCopy(biasLocal, biasGm, width);
    inputQueue.EnQue(biasLocal);
    biasLocal = inputQueue.DeQue<bfloat16_t>();
    Cast(biasFp32, biasLocal, RoundMode::CAST_NONE, width);
    inputQueue.FreeTensor(biasLocal);

    const uint32_t start = rows * GetBlockIdx() / GetBlockNum();
    const uint32_t end = rows * (GetBlockIdx() + 1) / GetBlockNum();
    auto first = inputQueue.AllocTensor<bfloat16_t>();
    DataCopy(first, inputGm[start * width], width);
    inputQueue.EnQue(first);
    for (uint32_t row = start; row < end; ++row) {
        if (row + 1 < end) {
            auto next = inputQueue.AllocTensor<bfloat16_t>();
            DataCopy(next, inputGm[(row + 1) * width], width);
            inputQueue.EnQue(next);
        }
        auto source = inputQueue.DeQue<bfloat16_t>();
        auto result = outputQueue.AllocTensor<bfloat16_t>();
        Cast(x, source, RoundMode::CAST_NONE, width);
        inputQueue.FreeTensor(source);
        PipeBarrier<PIPE_V>();
        Add(x, x, biasFp32, width);
        PipeBarrier<PIPE_V>();
        // Match the intermediate BF16 rounding of the separate bias add.
        Cast(result, x, RoundMode::CAST_RINT, width);
        PipeBarrier<PIPE_V>();
        Cast(x, result, RoundMode::CAST_NONE, width);
        PipeBarrier<PIPE_V>();
        // The CANN GELU operator uses the tanh approximation on this target.
        Gelu(activated, x, geluScratch.Get<uint8_t>(), width);
        PipeBarrier<PIPE_V>();
        Cast(result, activated, RoundMode::CAST_RINT, width);
        outputQueue.EnQue(result);
        result = outputQueue.DeQue<bfloat16_t>();
        DataCopy(outputGm[row * width], result, width);
        outputQueue.FreeTensor(result);
    }
}
