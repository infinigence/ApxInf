#include "kernel_operator.h"

using namespace AscendC;

extern "C" __global__ __aicore__ void apxinf_swiglu_bf16_910b(
    GM_ADDR gate, GM_ADDR up, GM_ADDR output, uint32_t elements)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    constexpr uint32_t tileSize = 2048;
    const uint32_t tiles = elements / tileSize;
    GlobalTensor<bfloat16_t> gateGm, upGm, outGm;
    gateGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(gate), elements);
    upGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(up), elements);
    outGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(output), elements);

    TPipe pipe;
    TQue<QuePosition::VECIN, 1> inputs;
    TQue<QuePosition::VECOUT, 1> outputs;
    TBuf<TPosition::VECCALC> scratch;
    pipe.InitBuffer(inputs, 1, 2 * tileSize * sizeof(bfloat16_t));
    pipe.InitBuffer(outputs, 1, tileSize * sizeof(bfloat16_t));
    pipe.InitBuffer(scratch, 3 * tileSize * sizeof(float));
    auto x = scratch.Get<float>();
    auto y = x[tileSize];
    auto work = y[tileSize];

    for (uint32_t tile = GetBlockIdx(); tile < tiles; tile += GetBlockNum()) {
        const uint32_t offset = tile * tileSize;
        auto input = inputs.AllocTensor<bfloat16_t>();
        DataCopy(input, gateGm[offset], tileSize);
        DataCopy(input[tileSize], upGm[offset], tileSize);
        inputs.EnQue(input);

        input = inputs.DeQue<bfloat16_t>();
        auto out = outputs.AllocTensor<bfloat16_t>();
        Cast(x, input, RoundMode::CAST_NONE, tileSize);
        Cast(y, input[tileSize], RoundMode::CAST_NONE, tileSize);
        PipeBarrier<PIPE_V>();
        Muls(work, x, -1.0f, tileSize);
        PipeBarrier<PIPE_V>();
        Exp(work, work, tileSize);
        PipeBarrier<PIPE_V>();
        Adds(work, work, 1.0f, tileSize);
        PipeBarrier<PIPE_V>();
        Div(x, x, work, tileSize);
        PipeBarrier<PIPE_V>();
        Cast(out, x, RoundMode::CAST_RINT, tileSize);
        PipeBarrier<PIPE_V>();
        // Preserve the BF16 observation point between SiLU and multiply.
        Cast(x, out, RoundMode::CAST_NONE, tileSize);
        PipeBarrier<PIPE_V>();
        Mul(x, x, y, tileSize);
        PipeBarrier<PIPE_V>();
        Cast(out, x, RoundMode::CAST_RINT, tileSize);
        inputs.FreeTensor(input);
        outputs.EnQue(out);

        out = outputs.DeQue<bfloat16_t>();
        DataCopy(outGm[offset], out, tileSize);
        outputs.FreeTensor(out);
    }
}
