#include "geglu_impl.h"

namespace {
constexpr uint32_t Rows = 50;
constexpr uint32_t PaddedRows = 64;
constexpr uint32_t Width = 4096;
constexpr uint32_t Lanes = 16;
constexpr uint32_t Fractals = 2;
constexpr uint32_t Tile = Fractals * Rows * Lanes;
constexpr uint32_t PadRows = PaddedRows - Rows;

__aicore__ inline void LoadTile(TQue<QuePosition::VECIN, 2> &queue,
    const GlobalTensor<bfloat16_t> &input, uint32_t tile)
{
    const uint32_t offset = tile * Fractals * PaddedRows * Lanes;
    auto local = queue.AllocTensor<bfloat16_t>();
    const DataCopyParams copy{Fractals, Rows, PadRows, 0};
    DataCopy(local, input[offset], copy);
    DataCopy(local[Tile], input[Width * PaddedRows + offset], copy);
    queue.EnQue(local);
}
}

extern "C" __global__ __aicore__ void apxinf_action_geglu_nz_910b(
    GM_ADDR input, GM_ADDR output)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    GlobalTensor<bfloat16_t> inputGm, outputGm;
    inputGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(input), 2 * PaddedRows * Width);
    outputGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(output), PaddedRows * Width);

    TPipe pipe;
    TQue<QuePosition::VECIN, 2> inputQueue;
    TQue<QuePosition::VECOUT, 2> outputQueue;
    TBuf<TPosition::VECCALC> scratch;
    pipe.InitBuffer(inputQueue, 2, 2 * Tile * sizeof(bfloat16_t));
    pipe.InitBuffer(outputQueue, 2, (Tile + Fractals * PadRows * Lanes) * sizeof(bfloat16_t));
    pipe.InitBuffer(scratch, 3 * Tile * sizeof(float));
    auto work = scratch.Get<float>();

    constexpr uint32_t tiles = Width / (Fractals * Lanes);
    const uint32_t start = tiles * GetBlockIdx() / GetBlockNum();
    const uint32_t end = tiles * (GetBlockIdx() + 1) / GetBlockNum();
    if (start == end) {
        return;
    }
    LoadTile(inputQueue, inputGm, start);
    for (uint32_t tile = start; tile < end; ++tile) {
        if (tile + 1 < end) {
            LoadTile(inputQueue, inputGm, tile + 1);
        }
        auto source = inputQueue.DeQue<bfloat16_t>();
        auto result = outputQueue.AllocTensor<bfloat16_t>();
        EvaluateGeGlu<Tile>(result, source, work, work[Tile], work[2 * Tile]);
        inputQueue.FreeTensor(source);
        // Do not read the invalid rows of gate/up. Write zeroes for the
        // 14 padding rows the Cube down projection reads in each fractal.
        Duplicate(result[Tile].ReinterpretCast<uint16_t>(), uint16_t{0}, Fractals * PadRows * Lanes);
        outputQueue.EnQue(result);
        result = outputQueue.DeQue<bfloat16_t>();
        const uint32_t offset = tile * Fractals * PaddedRows * Lanes;
        const DataCopyParams valid{Fractals, Rows, 0, PadRows};
        const DataCopyParams padding{Fractals, PadRows, 0, Rows};
        DataCopy(outputGm[offset], result, valid);
        DataCopy(outputGm[offset + Rows * Lanes], result[Tile], padding);
        outputQueue.FreeTensor(result);
    }
}
