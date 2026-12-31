#pragma once

#include "adarms_gate_row.h"

__aicore__ inline void LoadAdaGateRow(TQue<QuePosition::VECIN, 2> &queue,
                                     GlobalTensor<bfloat16_t> x, GlobalTensor<bfloat16_t> residual,
                                     uint32_t off) {
    auto row = queue.AllocTensor<bfloat16_t>();
    DataCopy(row, x[off], kAdaGateCols);
    DataCopy(row[kAdaGateCols], residual[off], kAdaGateCols);
    queue.EnQue(row);
}

__aicore__ inline void RunAdaRmsGatePipelined(
    GM_ADDR x, GM_ADDR residual, GM_ADDR gate_style, GM_ADDR style,
    GM_ADDR hidden, GM_ADDR out, uint32_t rows, float eps) {
    uint32_t row = GetBlockIdx();
    if (row >= rows) return;
    // Each input slot holds projection/residual and each output slot holds hidden/norm.
    TPipe pipe;
    TQue<QuePosition::VECIN, 2> inQueue;
    TQue<QuePosition::VECOUT, 2> outQueue;
    pipe.InitBuffer(inQueue, 2, 2 * kAdaGateCols * sizeof(bfloat16_t));
    pipe.InitBuffer(outQueue, 2, 2 * kAdaGateCols * sizeof(bfloat16_t));
    GlobalTensor<bfloat16_t> gx, gr, gg, gs, gh, go;
    gx.SetGlobalBuffer((__gm__ bfloat16_t*)x);
    gr.SetGlobalBuffer((__gm__ bfloat16_t*)residual);
    gg.SetGlobalBuffer((__gm__ bfloat16_t*)gate_style);
    gs.SetGlobalBuffer((__gm__ bfloat16_t*)style);
    gh.SetGlobalBuffer((__gm__ bfloat16_t*)hidden);
    go.SetGlobalBuffer((__gm__ bfloat16_t*)out);

    LoadAdaGateRow(inQueue, gx, gr, row * kAdaGateCols);
    AdaRmsGateRow compute;
    compute.Init(pipe, gg, gs);
    const uint32_t stride = GetBlockNum();
    for (; row < rows; row += stride) {
        if (row + stride < rows) {
            LoadAdaGateRow(inQueue, gx, gr, (row + stride) * kAdaGateCols);
        }
        auto input = inQueue.DeQue<bfloat16_t>();
        auto output = outQueue.AllocTensor<bfloat16_t>();
        compute.Run(input, input[kAdaGateCols], output, output[kAdaGateCols], eps);
        inQueue.FreeTensor(input);
        outQueue.EnQue(output);
        output = outQueue.DeQue<bfloat16_t>();
        DataCopy(gh[row * kAdaGateCols], output, kAdaGateCols);
        DataCopy(go[row * kAdaGateCols], output[kAdaGateCols], kAdaGateCols);
        outQueue.FreeTensor(output);
    }
}
