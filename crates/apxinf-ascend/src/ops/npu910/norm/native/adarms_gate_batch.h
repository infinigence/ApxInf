#pragma once

#include "adarms_gate_row.h"

constexpr uint32_t kAdaGateRows = 50;

// Keep all rows assigned to one core in UB. Only style broadcasts and the
// individual row reductions need to issue separate instructions per row.
template<bool Split, uint32_t StaticRows = 0>
__aicore__ inline void RunAdaRmsGateBatch(
    GM_ADDR projection, GM_ADDR residual, GM_ADDR gate, GM_ADDR style,
    GM_ADDR hidden, GM_ADDR normalized, float eps) {
    constexpr uint32_t cols = kAdaGateCols;
    constexpr uint32_t sumStride = 32 / sizeof(float);
    const uint32_t first = GetBlockIdx() * kAdaGateRows / GetBlockNum();
    const uint32_t end = (GetBlockIdx() + 1) * kAdaGateRows / GetBlockNum();
    const uint32_t rows = StaticRows ? StaticRows : end - first;
    const uint32_t count = rows * cols;

    TPipe pipe;
    TBuf<TPosition::VECCALC> inputBuffer, outputBuffer, valuesBuffer, tempBuffer;
    TBuf<TPosition::VECCALC> styleBuffer, sumsBuffer;
    constexpr uint32_t projectionBytes = Split ? 2 * sizeof(float) : sizeof(bfloat16_t);
    pipe.InitBuffer(inputBuffer, count * projectionBytes + (count + 3 * cols) * sizeof(bfloat16_t));
    pipe.InitBuffer(outputBuffer, 2 * count * sizeof(bfloat16_t));
    pipe.InitBuffer(valuesBuffer, count * sizeof(float));
    pipe.InitBuffer(tempBuffer, (count + (Split ? 3 * cols : 0)) * sizeof(float));
    if constexpr (!Split) {
        pipe.InitBuffer(styleBuffer, 3 * cols * sizeof(float));
    }
    pipe.InitBuffer(sumsBuffer, rows * sumStride * sizeof(float));

    GlobalTensor<bfloat16_t> gr, gg, gs, gh, gn;
    gr.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(residual));
    gg.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(gate));
    gs.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(style));
    gh.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(hidden));
    gn.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(normalized));

    auto input = inputBuffer.Get<bfloat16_t>();
    auto localResidual = input[count * projectionBytes / sizeof(bfloat16_t)];
    auto localStyle = localResidual[count];
    auto out = outputBuffer.Get<bfloat16_t>();
    auto norm = out[count];
    auto values = valuesBuffer.Get<float>();
    auto temp = tempBuffer.Get<float>();
    auto gateF32 = Split ? temp[count] : styleBuffer.Get<float>();
    auto scale = gateF32[cols];
    auto shift = gateF32[2 * cols];
    auto sums = sumsBuffer.Get<float>();

    if constexpr (Split) {
        GlobalTensor<float> partials;
        partials.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(projection));
        auto local = input.ReinterpretCast<float>();
        constexpr uint16_t blocksPerRow = cols * sizeof(float) / 32;
        // The down projection stores two consecutive FP32 partials per row.
        const DataCopyParams gather{static_cast<uint16_t>(rows), blocksPerRow, blocksPerRow, 0};
        DataCopy(local, partials[2 * first * cols], gather);
        DataCopy(local[count], partials[(2 * first + 1) * cols], gather);
    } else {
        GlobalTensor<bfloat16_t> gx;
        gx.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(projection));
        DataCopy(input, gx[first * cols], count);
    }
    DataCopy(localResidual, gr[first * cols], count);
    DataCopy(localStyle, gg[2 * cols], cols);
    DataCopy(localStyle[cols], gs, 2 * cols);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

    if constexpr (Split) {
        // Residual and style are adjacent in the input and FP32 staging.
        Cast(temp, localResidual, RoundMode::CAST_NONE, count + 3 * cols);
        auto local = input.ReinterpretCast<float>();
        Add(values, local, local[count], count);
        PipeBarrier<PIPE_V>();
        Cast(norm, values, RoundMode::CAST_RINT, count);
        PipeBarrier<PIPE_V>();
        Cast(values, norm, RoundMode::CAST_NONE, count);
    } else {
        Cast(gateF32, localStyle, RoundMode::CAST_NONE, 3 * cols);
        Cast(values, input, RoundMode::CAST_NONE, count);
        Cast(temp, localResidual, RoundMode::CAST_NONE, count);
    }
    PipeBarrier<PIPE_V>();
    for (uint32_t row = 0; row < rows; ++row) {
        auto v = values[row * cols];
        Mul(v, v, gateF32, cols);
    }
    PipeBarrier<PIPE_V>();
    Cast(norm, values, RoundMode::CAST_RINT, count);
    PipeBarrier<PIPE_V>();
    Cast(values, norm, RoundMode::CAST_NONE, count);
    PipeBarrier<PIPE_V>();
    Add(values, values, temp, count);
    PipeBarrier<PIPE_V>();
    // Publish the rounded residual while Vector continues with the norm.
    Cast(out, values, RoundMode::CAST_RINT, count);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    DataCopy(gh[first * cols], out, count);
    PipeBarrier<PIPE_V>();
    Cast(values, out, RoundMode::CAST_NONE, count);
    PipeBarrier<PIPE_V>();

    Mul(temp, values, values, count);
    PipeBarrier<PIPE_V>();
    for (uint32_t row = 0; row < rows; ++row) {
        auto square = temp[row * cols];
        ReduceSum(sums[row * sumStride], square, square, cols);
    }
    // Keep the retained scalar inverse-RMS arithmetic, with one wait per batch.
    SetFlag<HardEvent::V_S>(EVENT_ID0);
    WaitFlag<HardEvent::V_S>(EVENT_ID0);
    for (uint32_t row = 0; row < rows; ++row) {
        const float inv = 1.0f / sqrt(sums.GetValue(row * sumStride) / cols + eps);
        auto v = values[row * cols];
        Muls(v, v, inv, cols);
    }
    PipeBarrier<PIPE_V>();

    Cast(norm, values, RoundMode::CAST_RINT, count);
    PipeBarrier<PIPE_V>();
    Cast(values, norm, RoundMode::CAST_NONE, count);
    PipeBarrier<PIPE_V>();
    for (uint32_t row = 0; row < rows; ++row) {
        Mul(temp[row * cols], values[row * cols], scale, cols);
    }
    PipeBarrier<PIPE_V>();
    Cast(norm, temp, RoundMode::CAST_RINT, count);
    PipeBarrier<PIPE_V>();
    Cast(temp, norm, RoundMode::CAST_NONE, count);
    PipeBarrier<PIPE_V>();
    Add(temp, temp, values, count);
    PipeBarrier<PIPE_V>();
    Cast(norm, temp, RoundMode::CAST_RINT, count);
    PipeBarrier<PIPE_V>();
    Cast(temp, norm, RoundMode::CAST_NONE, count);
    PipeBarrier<PIPE_V>();
    for (uint32_t row = 0; row < rows; ++row) {
        auto v = temp[row * cols];
        Add(v, v, shift, cols);
    }
    PipeBarrier<PIPE_V>();
    Cast(norm, temp, RoundMode::CAST_RINT, count);

    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    DataCopy(gn[first * cols], norm, count);
}
