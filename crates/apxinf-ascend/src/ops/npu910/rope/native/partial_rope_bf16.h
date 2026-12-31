#pragma once

#include "kernel_operator.h"

namespace apxinf::partial_rope_bf16 {
using namespace AscendC;

constexpr uint32_t QueryHeads = 8;
constexpr uint32_t KeyHeads = 2;
constexpr uint32_t Heads = QueryHeads + KeyHeads;
constexpr uint32_t Width = 256;
constexpr uint32_t Rotary = 64;
constexpr uint32_t Half = Rotary / 2;
constexpr uint32_t QueryWidth = QueryHeads * Width;
constexpr uint32_t KeyWidth = KeyHeads * Width;
constexpr uint32_t RowWidth = Heads * Width;
constexpr uint32_t FloatLanes = 32 / sizeof(float);

__aicore__ inline void Rotate(LocalTensor<float> values, LocalTensor<float> cos,
                             LocalTensor<float> signedSin, LocalTensor<float> cross)
{
    constexpr uint8_t headStride = Width / FloatLanes;
    constexpr uint8_t crossStride = Rotary / FloatLanes;
    const BinaryRepeatParams crossProduct{1, 1, 1, crossStride, headStride, 0};
    const BinaryRepeatParams cosProduct{1, 1, 1, headStride, headStride, 0};
    const BinaryRepeatParams sum{1, 1, 1, headStride, headStride, crossStride};
    Mul(cross, values[Half], signedSin, Half, Heads, crossProduct);
    Mul(cross[Half], values, signedSin[Half], Half, Heads, crossProduct);
    PipeBarrier<PIPE_V>();
    Mul(values, values, cos, Rotary, Heads, cosProduct);
    PipeBarrier<PIPE_V>();
    Add(values, values, cross, Rotary, Heads, sum);
}
} // namespace apxinf::partial_rope_bf16
