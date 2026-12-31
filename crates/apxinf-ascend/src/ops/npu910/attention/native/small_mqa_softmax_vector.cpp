#include "kernel_operator.h"

using namespace AscendC;
#include "small_mqa_scaled_softmax.h"

namespace {
// The 910B4 can assign ten complete query rows to each Vector core.
constexpr uint32_t kSharedTileBlocks = 40;
}

extern "C" __global__ __aicore__ void padded_small_mqa_scaled_softmax_vector(
    GM_ADDR logits, GM_ADDR probs) {
    if (GetBlockNum() != kSharedTileBlocks) {
        SmallMqaScaledSoftmax<true, 12>(logits, probs);
        return;
    }

    constexpr uint32_t pitch = SMALL_MQA_PADDED_KEYS;
    static_assert(SMALL_MQA_ROWS % kSharedTileBlocks == 0);
    constexpr uint32_t tileRows = SMALL_MQA_ROWS / kSharedTileBlocks;
    constexpr uint32_t tileElements = tileRows * pitch;
    const uint32_t offset = GetBlockIdx() * tileElements;

    GlobalTensor<bfloat16_t> input, output;
    constexpr uint32_t elements = SMALL_MQA_ROWS * pitch;
    input.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(logits), elements);
    output.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(probs), elements);

    constexpr uint32_t valuesOffset = tileElements * sizeof(bfloat16_t);
    constexpr uint32_t probabilitiesOffset = valuesOffset + tileElements * sizeof(float);
    constexpr uint32_t workOffset = probabilitiesOffset + tileElements * sizeof(float);
    static_assert(workOffset + SMALL_MQA_WORK_BYTES <= 192 * 1024);

    // Each block handles one tile. The input cast finishes before the final
    // cast writes probabilities back into the same BF16 transfer buffer.
    InitSocState();
    const LocalTensor<bfloat16_t> local(TPosition::VECCALC, 0, tileElements);
    const LocalTensor<float> values(TPosition::VECCALC, valuesOffset, tileElements);
    const LocalTensor<float> probabilities(TPosition::VECCALC, probabilitiesOffset, tileElements);
    const LocalTensor<uint8_t> work(TPosition::VECCALC, workOffset, SMALL_MQA_WORK_BYTES);
    DataCopy(local, input[offset], tileElements);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    ComputeSmallMqaScaledSoftmax<true, pitch, true>(
        local, local, values, probabilities, work, tileRows);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    DataCopy(output[offset], local, tileElements);
    // Complete the output DMA before the static UB is reused by another task.
    PipeBarrier<PIPE_ALL>();
}

#ifndef ASCENDC_CPU_DEBUG
extern "C" int launch_padded_small_mqa_scaled_softmax_vector(
    void* stream, void* logits, void* probs, uint32_t blocks) {
    padded_small_mqa_scaled_softmax_vector<<<blocks, nullptr, stream>>>(logits, probs);
    return 0;
}
#endif
