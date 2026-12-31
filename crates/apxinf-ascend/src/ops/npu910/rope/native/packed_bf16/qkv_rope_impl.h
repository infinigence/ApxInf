#pragma once

#include "kernel_operator.h"

namespace apxinf::qkv_rope {
using namespace AscendC;

constexpr uint32_t kHeadDim = 256;
constexpr uint32_t kQueryCols = 8 * kHeadDim;
constexpr uint32_t kRotaryCols = kQueryCols + kHeadDim;
constexpr uint32_t kQkvCols = kRotaryCols + kHeadDim;
constexpr uint32_t kRotaryHeads = kRotaryCols / kHeadDim;

__aicore__ inline void RotateQk(
    LocalTensor<float> output, LocalTensor<float> input,
    LocalTensor<float> cos, LocalTensor<float> sin, LocalTensor<float> cross)
{
    constexpr uint32_t lanes = 64;
    constexpr uint32_t half = kHeadDim / 2;
    constexpr uint32_t headStride = kHeadDim * sizeof(float) / 32;
    // Each repeat visits the same 64 lanes of the next head and reuses the
    // position's cos/sin. The upper and lower halves are paired within a head.
    const BinaryRepeatParams broadcast{1, 1, 1, headStride, headStride, 0};
    const BinaryRepeatParams perHead{1, 1, 1, headStride, headStride, headStride};

    for (uint32_t lane = 0; lane < half; lane += lanes) {
        Mul(output[lane], input[lane], cos[lane], lanes, kRotaryHeads, broadcast);
        Mul(output[lane + half], input[lane + half], cos[lane + half], lanes,
            kRotaryHeads, broadcast);
        Mul(cross[lane], input[lane + half], sin[lane], lanes, kRotaryHeads, broadcast);
        Mul(cross[lane + half], input[lane], sin[lane + half], lanes, kRotaryHeads, broadcast);
    }
    PipeBarrier<PIPE_V>();
    for (uint32_t lane = 0; lane < half; lane += lanes) {
        Sub(output[lane], output[lane], cross[lane], lanes, kRotaryHeads, perHead);
        Add(output[lane + half], output[lane + half], cross[lane + half], lanes,
            kRotaryHeads, perHead);
    }
}
} // namespace apxinf::qkv_rope
