#include "kernel_operator.h"
#include "adv_api/reduce/reduce.h"

using namespace AscendC;

namespace {
constexpr uint32_t Rows = 768;
constexpr uint32_t Cols = 1152;
constexpr uint32_t TileRows = 8;
constexpr uint32_t Blocks = 40;
constexpr uint32_t Repeat = 64;
constexpr uint32_t BlockFloats = 8;
constexpr uint32_t WorkBufferGapBytes = 256;

__aicore__ inline void LoadInputTile(
    TQue<QuePosition::VECIN, 1>& queue, const GlobalTensor<bfloat16_t>& input,
    const GlobalTensor<bfloat16_t>& residual, uint32_t offset) {
    constexpr uint32_t Elements = TileRows * Cols;
    auto packed = queue.AllocTensor<bfloat16_t>();
    DataCopy(packed, input[offset], Elements);
    DataCopy(packed[Elements], residual[offset], Elements);
    queue.EnQue(packed);
}

__aicore__ inline void RunAddLayerNorm(
    GM_ADDR input, GM_ADDR residual, GM_ADDR bias, GM_ADDR weight, GM_ADDR normBias,
    GM_ADDR hidden, GM_ADDR normalized, float eps) {
    static_assert(Rows % TileRows == 0 && Rows / TileRows >= Blocks);
    constexpr uint32_t Elements = TileRows * Cols;
    constexpr uint32_t Tiles = Rows / TileRows;
    const uint32_t first = GetBlockIdx() * Tiles / Blocks * TileRows;
    const uint32_t end = (GetBlockIdx() + 1) * Tiles / Blocks * TileRows;

    GlobalTensor<bfloat16_t> gx, gr, gb, gw, gn, gh, gy;
    gx.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(input));
    gr.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(residual));
    gb.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(bias));
    gw.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(weight));
    gn.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(normBias));
    gh.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(hidden));
    gy.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(normalized));

    TPipe pipe;
    TQue<QuePosition::VECIN, 1> paramQueue;
    TQue<QuePosition::VECIN, 1> inputQueue;
    TQue<QuePosition::VECOUT, 1> outputQueue;
    TBuf<TPosition::VECCALC> paramBuffer, valueBuffer, workBuffer, statsBuffer;
    pipe.InitBuffer(paramQueue, 1, 3 * Cols * sizeof(bfloat16_t));
    pipe.InitBuffer(inputQueue, 1, 2 * Elements * sizeof(bfloat16_t));
    pipe.InitBuffer(outputQueue, 1, Elements * sizeof(bfloat16_t));
    pipe.InitBuffer(paramBuffer, 3 * Cols * sizeof(float));
    // Stagger the starting addresses of the two FP32 tiles in UB.
    pipe.InitBuffer(valueBuffer, Elements * sizeof(float) + WorkBufferGapBytes);
    pipe.InitBuffer(workBuffer, Elements * sizeof(float));
    pipe.InitBuffer(statsBuffer, (Repeat + 2 * BlockFloats) * sizeof(float));

    auto packedParams = paramQueue.AllocTensor<bfloat16_t>();
    DataCopy(packedParams, gb, Cols);
    DataCopy(packedParams[Cols], gw, Cols);
    DataCopy(packedParams[2 * Cols], gn, Cols);
    paramQueue.EnQue(packedParams);
    auto bf16Params = paramQueue.DeQue<bfloat16_t>();
    auto params = paramBuffer.Get<float>();
    Cast(params, bf16Params, RoundMode::CAST_NONE, 3 * Cols);
    paramQueue.FreeTensor(bf16Params);

    auto values = valueBuffer.Get<float>();
    auto work = workBuffer.Get<float>();
    auto broadcast = statsBuffer.Get<float>();
    auto stats = broadcast[Repeat];
    auto ones = stats[BlockFloats];
    Duplicate(ones, 1.0f, BlockFloats);
    constexpr uint32_t rowShape[] = {TileRows, Cols};
    const BinaryRepeatParams rowScalar{1, 1, 0, 8, 8, 0};
    for (uint32_t row = first; row < end; row += TileRows) {
        const uint32_t offset = row * Cols;
        LoadInputTile(inputQueue, gx, gr, offset);
        auto in = inputQueue.DeQue<bfloat16_t>();
        Cast(values, in, RoundMode::CAST_NONE, Elements);
        Cast(work, in[Elements], RoundMode::CAST_NONE, Elements);
        inputQueue.FreeTensor(in);
        Add(values, values, work, Elements);
        for (uint32_t i = 0; i < TileRows; ++i) {
            auto x = values[i * Cols];
            Add(x, x, params, Cols);
        }

        // Start the residual store before the FP32 statistics and reuse its
        // UB slot for the normalized output once the store retires.
        auto residualOut = outputQueue.AllocTensor<bfloat16_t>();
        Cast(residualOut, values, RoundMode::CAST_RINT, Elements);
        outputQueue.EnQue(residualOut);
        residualOut = outputQueue.DeQue<bfloat16_t>();
        DataCopy(gh[offset], residualOut, Elements);
        outputQueue.FreeTensor(residualOut);

        // Use the dead FP32 work tile as scratch and scale one sum per row.
        ReduceSum<float, Pattern::Reduce::AR>(
            stats, values, work.ReinterpretCast<uint8_t>(), rowShape, true);
        Muls(stats, stats, 1.0f / Cols, TileRows);
        Brcb(broadcast, stats, 1, {1, 8});
        for (uint32_t i = 0; i < TileRows; ++i) {
            auto x = values[i * Cols];
            Sub(x, x, broadcast[i * BlockFloats], Repeat, Cols / Repeat, rowScalar);
        }

        Mul(work, values, values, Elements);
        ReduceSum<float, Pattern::Reduce::AR, true>(stats, work, rowShape, true);
        Muls(stats, stats, 1.0f / Cols, TileRows);
        Adds(stats, stats, eps, TileRows);
        Sqrt(stats, stats, TileRows);
        Div(stats, ones, stats, TileRows);
        Brcb(broadcast, stats, 1, {1, 8});
        for (uint32_t i = 0; i < TileRows; ++i) {
            auto x = values[i * Cols];
            Mul(x, x, broadcast[i * BlockFloats], Repeat, Cols / Repeat, rowScalar);
            Mul(x, x, params[Cols], Cols);
            Add(x, x, params[2 * Cols], Cols);
        }

        auto out = outputQueue.AllocTensor<bfloat16_t>();
        Cast(out, values, RoundMode::CAST_RINT, Elements);
        outputQueue.EnQue(out);
        auto result = outputQueue.DeQue<bfloat16_t>();
        DataCopy(gy[offset], result, Elements);
        outputQueue.FreeTensor(result);
    }
}
}

extern "C" __global__ __aicore__ void pi05_vision_add_layer_norm(
    GM_ADDR input, GM_ADDR residual, GM_ADDR bias, GM_ADDR weight, GM_ADDR normBias,
    GM_ADDR hidden, GM_ADDR normalized, float eps) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    RunAddLayerNorm(input, residual, bias, weight, normBias, hidden, normalized, eps);
}

#ifndef ASCENDC_CPU_DEBUG
extern "C" void launch_vision_add_layer_norm(
    void* stream, void* input, void* residual, void* bias, void* weight, void* normBias,
    void* hidden, void* normalized, float eps) {
    pi05_vision_add_layer_norm<<<Blocks, nullptr, stream>>>(
        input, residual, bias, weight, normBias, hidden, normalized, eps);
}
#endif
