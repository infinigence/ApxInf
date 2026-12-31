#pragma once

#include "adv_api/activation/softmax.h"
#include "action_padding_mask.h"

constexpr uint32_t SMALL_MQA_ROWS = 400;
constexpr uint32_t SMALL_MQA_COLS = 1001;
constexpr uint32_t SMALL_MQA_PADDED_KEYS = 1024;
// The ND FP32 reduction needs one 8-float block and 64 scratch floats per row.
constexpr uint32_t SMALL_MQA_WORK_BYTES = 4 * 1024;

template<bool Padded, uint32_t Pitch, bool MaskBeforeReduction = false, bool DynamicPadding = false>
__aicore__ inline void ComputeSmallMqaScaledSoftmax(
    const LocalTensor<bfloat16_t>& result, const LocalTensor<bfloat16_t>& logits,
    const LocalTensor<float>& values, const LocalTensor<float>& probabilities,
    const LocalTensor<uint8_t>& work, uint32_t count, uint32_t validPrefix = ACTION_PREFIX_SLOTS) {
    constexpr uint32_t cols = SMALL_MQA_COLS;
    constexpr uint32_t fp32Block = 32 / sizeof(float);
    static_assert(!MaskBeforeReduction || (Padded && Pitch == SMALL_MQA_PADDED_KEYS));
    const uint32_t elements = count * Pitch;
    Cast(values, logits, RoundMode::CAST_NONE, elements);
    PipeBarrier<PIPE_V>();
    Muls(values, values, 0.0625f, elements);
    PipeBarrier<PIPE_V>();

    if constexpr (DynamicPadding) {
        static_assert(Padded && Pitch == ACTION_KV_PITCH);
        MaskActionPadding(values, count, validPrefix);
    } else if constexpr (MaskBeforeReduction) {
        // Finite live scores make these padded keys contribute exp(-large) = 0.
        uint64_t tailMask[2] = {~uint64_t(0) << (64 - (Pitch - cols)), 0};
        Duplicate(values[Pitch - 64], -3.402823466e+38f, tailMask, count, 1, Pitch / fp32Block);
        PipeBarrier<PIPE_V>();
    }
    const SoftMaxShapeInfo shape{count, Pitch, count, (MaskBeforeReduction || DynamicPadding) ? Pitch : cols};
    SoftMaxTiling tiling{};
    tiling.srcM = tiling.outMaxM = tiling.splitM = tiling.reduceM = count;
    tiling.srcK = tiling.splitK = Pitch;
    tiling.srcSize = tiling.splitSize = elements;
    tiling.outMaxK = tiling.reduceK = fp32Block;
    tiling.outMaxSize = tiling.reduceSize = count * fp32Block;
    tiling.rangeM = 1;
    SoftMax<float>(probabilities, values, work, tiling, shape);
    PipeBarrier<PIPE_V>();
    Cast(result, probabilities, RoundMode::CAST_RINT, elements);
    if constexpr (Padded && !MaskBeforeReduction && !DynamicPadding) {
        // PV consumes all physical columns, including the 23 inactive lanes.
        PipeBarrier<PIPE_V>();
        uint64_t tailMask[2] = {0, ~uint64_t(0) << (64 - (Pitch - cols))};
        Duplicate(result[Pitch - 128], static_cast<bfloat16_t>(0.0f), tailMask, count, 1, Pitch / 16);
    }
}

template<bool Padded, uint32_t TileRows = 13, bool DynamicPadding = false>
__aicore__ inline void SmallMqaScaledSoftmax(GM_ADDR logits, GM_ADDR probs, GM_ADDR length = nullptr) {
    constexpr uint32_t rows = SMALL_MQA_ROWS;
    constexpr uint32_t cols = SMALL_MQA_COLS;
    constexpr uint32_t pitch = Padded ? SMALL_MQA_PADDED_KEYS : 1008;
    constexpr uint32_t tileElements = TileRows * pitch;
    const uint32_t block = GetBlockIdx();
    const uint32_t blocks = GetBlockNum();
    if (block >= blocks) return;
    const uint32_t first = block * rows / blocks;
    const uint32_t blockEnd = (block + 1) * rows / blocks;
    const uint32_t end = blockEnd < rows ? blockEnd : rows;

    GlobalTensor<bfloat16_t> input, output;
    constexpr uint32_t elements = rows * (Padded ? pitch : cols);
    input.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(logits), elements);
    output.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(probs), elements);
    TPipe pipe;
    TQue<QuePosition::VECIN, 1> inputQueue;
    TQue<QuePosition::VECOUT, 1> outputQueue;
    TBuf<TPosition::VECCALC> valuesBuffer, probBuffer, workBuffer;
    pipe.InitBuffer(inputQueue, 1, tileElements * sizeof(bfloat16_t));
    pipe.InitBuffer(outputQueue, 1, tileElements * sizeof(bfloat16_t));
    pipe.InitBuffer(valuesBuffer, tileElements * sizeof(float));
    pipe.InitBuffer(probBuffer, tileElements * sizeof(float));
    pipe.InitBuffer(workBuffer, SMALL_MQA_WORK_BYTES);
    auto values = valuesBuffer.Get<float>();
    auto probabilities = probBuffer.Get<float>();
    auto work = workBuffer.Get<uint8_t>();

    const uint32_t validPrefix = DynamicPadding ? ReadActionPrefixLength(length) : ACTION_PREFIX_SLOTS;
    for (uint32_t row = first; row < end; row += TileRows) {
        const uint32_t count = end - row < TileRows ? end - row : TileRows;
        const DataCopyExtParams copy{static_cast<uint16_t>(count), cols * sizeof(bfloat16_t), 0, 0, 0};
        auto local = inputQueue.AllocTensor<bfloat16_t>();
        if constexpr (Padded) {
            DataCopy(local, input[row * pitch], count * pitch);
        } else {
            DataCopyPad(local, input[row * cols], copy,
                        DataCopyPadExtParams<bfloat16_t>{true, 0, pitch - cols, 0});
        }
        inputQueue.EnQue(local);
        local = inputQueue.DeQue<bfloat16_t>();
        auto result = outputQueue.AllocTensor<bfloat16_t>();
        ComputeSmallMqaScaledSoftmax<Padded, pitch, false, DynamicPadding>(
            result, local, values, probabilities, work, count, validPrefix);
        inputQueue.FreeTensor(local);
        outputQueue.EnQue(result);
        result = outputQueue.DeQue<bfloat16_t>();
        if constexpr (Padded) {
            DataCopy(output[row * pitch], result, count * pitch);
        } else {
            DataCopyPad(output[row * cols], result, copy);
        }
        outputQueue.FreeTensor(result);
    }
}
