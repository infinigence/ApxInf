#include "kernel_operator.h"

using namespace AscendC;

extern "C" __global__ __aicore__ void apxinf_vision_qkv_bias_910b(
    GM_ADDR input, GM_ADDR bias, GM_ADDR q, GM_ADDR k, GM_ADDR v)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);

    constexpr uint32_t rows = 768;
    constexpr uint32_t projectionWidth = 1152;
    constexpr uint32_t rowWidth = 3 * projectionWidth;
    constexpr uint32_t tileRows = 4;
    constexpr uint32_t tileElements = tileRows * rowWidth;
    constexpr uint32_t tileBytes = tileElements * sizeof(bfloat16_t);
    constexpr uint16_t projectionBlocks = projectionWidth * sizeof(bfloat16_t) / 32;
    static_assert(rows % tileRows == 0 && projectionWidth * sizeof(bfloat16_t) % 32 == 0);

    GlobalTensor<bfloat16_t> inputGm, biasGm, qGm, kGm, vGm;
    inputGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(input), rows * rowWidth);
    biasGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(bias), rowWidth);
    qGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(q), rows * projectionWidth);
    kGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(k), rows * projectionWidth);
    vGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(v), rows * projectionWidth);

    TPipe pipe;
    TQue<QuePosition::VECIN, 2> inputs;
    TQue<QuePosition::VECOUT, 2> outputs;
    TBuf<TPosition::VECCALC> biasBuffer, projectedBuffer;
    pipe.InitBuffer(inputs, 2, tileBytes);
    pipe.InitBuffer(outputs, 2, tileBytes);
    pipe.InitBuffer(biasBuffer, rowWidth * sizeof(float));
    pipe.InitBuffer(projectedBuffer, tileElements * sizeof(float));

    auto biasLocal = inputs.AllocTensor<bfloat16_t>();
    DataCopy(biasLocal, biasGm, rowWidth);
    inputs.EnQue(biasLocal);
    biasLocal = inputs.DeQue<bfloat16_t>();
    auto biasFp32 = biasBuffer.Get<float>();
    Cast(biasFp32, biasLocal, RoundMode::CAST_NONE, rowWidth);
    inputs.FreeTensor(biasLocal);

    const uint32_t tiles = rows / tileRows;
    const uint32_t start = tiles * GetBlockIdx() / GetBlockNum();
    const uint32_t end = tiles * (GetBlockIdx() + 1) / GetBlockNum();
    auto first = inputs.AllocTensor<bfloat16_t>();
    DataCopy(first, inputGm[start * tileElements], tileElements);
    inputs.EnQue(first);

    auto projected = projectedBuffer.Get<float>();
    // The UB still holds interleaved projection rows. Copy each slice to its
    // own contiguous GM tensor, skipping the other two slices in the UB.
    const DataCopyParams splitRows{tileRows, projectionBlocks, 2 * projectionBlocks, 0};
    for (uint32_t tile = start; tile < end; ++tile) {
        if (tile + 1 < end) {
            auto next = inputs.AllocTensor<bfloat16_t>();
            DataCopy(next, inputGm[(tile + 1) * tileElements], tileElements);
            inputs.EnQue(next);
        }
        auto inputLocal = inputs.DeQue<bfloat16_t>();
        auto outputLocal = outputs.AllocTensor<bfloat16_t>();
        Cast(projected, inputLocal, RoundMode::CAST_NONE, tileElements);
        inputs.FreeTensor(inputLocal);
        PipeBarrier<PIPE_V>();
        for (uint32_t row = 0; row < tileRows; ++row) {
            auto values = projected[row * rowWidth];
            Add(values, values, biasFp32, rowWidth);
        }
        PipeBarrier<PIPE_V>();
        Cast(outputLocal, projected, RoundMode::CAST_RINT, tileElements);
        outputs.EnQue(outputLocal);
        outputLocal = outputs.DeQue<bfloat16_t>();
        const uint32_t offset = tile * tileRows * projectionWidth;
        DataCopy(qGm[offset], outputLocal, splitRows);
        DataCopy(kGm[offset], outputLocal[projectionWidth], splitRows);
        DataCopy(vGm[offset], outputLocal[2 * projectionWidth], splitRows);
        outputs.FreeTensor(outputLocal);
    }
}
