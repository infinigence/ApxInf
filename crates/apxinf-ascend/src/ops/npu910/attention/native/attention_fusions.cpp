#include "kernel_operator.h"
using namespace AscendC;

#include "small_mqa_scaled_softmax.h"
extern "C" __global__ __aicore__ void small_mqa_scaled_softmax(GM_ADDR logits, GM_ADDR probs) {
    SmallMqaScaledSoftmax<false>(logits, probs);
}

extern "C" __global__ __aicore__ void padded_small_mqa_scaled_softmax(GM_ADDR logits, GM_ADDR probs) {
    SmallMqaScaledSoftmax<true>(logits, probs);
}

extern "C" __global__ __aicore__ void init_padded_small_mqa_cache(GM_ADDR key, GM_ADDR value) {
    constexpr uint32_t headDim = 256;
    constexpr uint32_t tail = (SMALL_MQA_PADDED_KEYS - SMALL_MQA_COLS) * headDim;
    constexpr uint32_t offset = SMALL_MQA_COLS * headDim;
    GlobalTensor<bfloat16_t> keyTail, valueTail;
    keyTail.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(key) + offset);
    valueTail.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(value) + offset);
    TPipe pipe;
    TQue<QuePosition::VECOUT, 1> outputQueue;
    pipe.InitBuffer(outputQueue, 1, tail * sizeof(bfloat16_t));
    auto zeros = outputQueue.AllocTensor<bfloat16_t>();
    Duplicate(zeros, static_cast<bfloat16_t>(0.0f), tail);
    outputQueue.EnQue(zeros);
    zeros = outputQueue.DeQue<bfloat16_t>();
    DataCopy(keyTail, zeros, tail);
    DataCopy(valueTail, zeros, tail);
    outputQueue.FreeTensor(zeros);
}

extern "C" __global__ __aicore__ void padded_small_mqa_dynamic_softmax(
    GM_ADDR logits, GM_ADDR probs, GM_ADDR validPrefix) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    SmallMqaScaledSoftmax<true, 13, true>(logits, probs, validPrefix);
}

#ifndef ASCENDC_CPU_DEBUG
extern "C" int launch_padded_small_mqa_dynamic_softmax(
    void* stream, void* logits, void* probabilities, void* validPrefix, uint32_t blocks) {
    padded_small_mqa_dynamic_softmax<<<blocks, nullptr, stream>>>(logits, probabilities, validPrefix);
    return 0;
}

extern "C" int launch_small_mqa_scaled_softmax(
    void* stream, void* logits, void* probs, uint32_t blocks) {
    small_mqa_scaled_softmax<<<blocks, nullptr, stream>>>(logits, probs);
    return 0;
}
extern "C" int launch_padded_small_mqa_scaled_softmax(
    void* stream, void* logits, void* probs, uint32_t blocks) {
    padded_small_mqa_scaled_softmax<<<blocks, nullptr, stream>>>(logits, probs);
    return 0;
}
extern "C" int launch_init_padded_small_mqa_cache(void* stream, void* key, void* value) {
    init_padded_small_mqa_cache<<<1, nullptr, stream>>>(key, value);
    return 0;
}
#endif
