#include "kernel_operator.h"
#include "sigmoid_f32.h"

using namespace AscendC;

namespace {
template <uint32_t Tile>
__aicore__ inline void Apply(GM_ADDR input, GM_ADDR gate, GM_ADDR output, uint32_t tiles)
{
    GlobalTensor<bfloat16_t> inputGm, gateGm, outGm;
    inputGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(input), tiles * Tile);
    gateGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(gate), tiles * Tile);
    outGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(output), tiles * Tile);

    TPipe pipe;
    TQue<QuePosition::VECIN, 1> inputs;
    TQue<QuePosition::VECOUT, 1> outputs;
    TBuf<TPosition::VECCALC> scratch;
    pipe.InitBuffer(inputs, 1, 2 * Tile * sizeof(bfloat16_t));
    pipe.InitBuffer(outputs, 1, Tile * sizeof(bfloat16_t));
    pipe.InitBuffer(scratch, 3 * Tile * sizeof(float));
    auto factor = scratch.Get<float>();
    auto work = factor[Tile];
    auto values = work[Tile];

    const uint32_t first = GetBlockIdx() * tiles / GetBlockNum();
    const uint32_t end = (GetBlockIdx() + 1) * tiles / GetBlockNum();
    for (uint32_t tile = first; tile < end; ++tile) {
        const uint32_t offset = tile * Tile;
        auto local = inputs.AllocTensor<bfloat16_t>();
        DataCopy(local, gateGm[offset], Tile);
        DataCopy(local[Tile], inputGm[offset], Tile);
        inputs.EnQue(local);
        local = inputs.DeQue<bfloat16_t>();

        auto result = outputs.AllocTensor<bfloat16_t>();
        Cast(factor, local, RoundMode::CAST_NONE, Tile);
        PipeBarrier<PIPE_V>();
        apxinf_910b::SigmoidF32(factor, work, values, Tile);
        Cast(result, factor, RoundMode::CAST_RINT, Tile);
        Cast(values, local[Tile], RoundMode::CAST_NONE, Tile);
        inputs.FreeTensor(local);
        PipeBarrier<PIPE_V>();
        // Match the separate BF16 Sigmoid output consumed by Mul.
        Cast(factor, result, RoundMode::CAST_NONE, Tile);
        PipeBarrier<PIPE_V>();
        Mul(factor, values, factor, Tile);
        PipeBarrier<PIPE_V>();
        Cast(result, factor, RoundMode::CAST_RINT, Tile);
        outputs.EnQue(result);
        result = outputs.DeQue<bfloat16_t>();
        DataCopy(outGm[offset], result, Tile);
        outputs.FreeTensor(result);
    }
}
} // namespace

extern "C" __global__ __aicore__ void apxinf_sigmoid_mul_bf16_910b(
    GM_ADDR input, GM_ADDR gate, GM_ADDR output, uint32_t rows)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    constexpr uint32_t Width = 2048;
    if (rows == 16) {
        Apply<1024>(input, gate, output, rows * Width / 1024);
    } else {
        Apply<4096>(input, gate, output, rows * Width / 4096);
    }
}
