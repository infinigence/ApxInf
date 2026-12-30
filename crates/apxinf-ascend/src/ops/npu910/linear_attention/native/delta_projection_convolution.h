#pragma once

#include "kernel_operator.h"

// Keep the tap order and BF16 rounding aligned with the standalone causal convolution.

namespace DeltaProjectionConvolution {
using namespace AscendC;

template <uint16_t Rows, uint16_t Width>
__aicore__ inline void MultiplyTap(
    LocalTensor<float> dst, LocalTensor<float> x, LocalTensor<float> tap)
{
    constexpr uint32_t VectorLanes = 64;
    constexpr uint8_t rowStride = Width * sizeof(float) / 32;
    const BinaryRepeatParams broadcast{1, 1, 1, rowStride, rowStride, 0};
    for (uint32_t column = 0; column < Width; column += VectorLanes) {
        Mul(dst[column], x[column], tap[column], VectorLanes, Rows, broadcast);
    }
}

// x contains three history rows followed by the tile's projected tokens.
template <uint16_t Rows, uint16_t Width>
__aicore__ inline void Apply(LocalTensor<bfloat16_t> out, LocalTensor<float> x,
                            LocalTensor<float> coefficients, LocalTensor<float> sum,
                            LocalTensor<float> work)
{
    constexpr uint32_t Elements = Rows * Width;
    // Accumulate the four taps in increasing delay order with one fused
    // multiply-add per tap instead of a separate Mul and Add pass.
    constexpr uint32_t VectorLanes = 64;
    constexpr uint8_t rowStride = Width * sizeof(float) / 32;
    const BinaryRepeatParams broadcast{1, 1, 1, rowStride, rowStride, 0};
    for (uint32_t column = 0; column < Width; column += VectorLanes) {
        Mul(sum[column], x[3 * Width + column], coefficients[column],
            VectorLanes, Rows, broadcast);
    }
    PipeBarrier<PIPE_V>();
    for (uint32_t delay = 1; delay < 4; ++delay) {
        for (uint32_t column = 0; column < Width; column += VectorLanes) {
            MulAddDst(sum[column], x[(3 - delay) * Width + column],
                      coefficients[delay * Width + column], VectorLanes, Rows, broadcast);
        }
        PipeBarrier<PIPE_V>();
    }
    Cast(out, sum, RoundMode::CAST_RINT, Elements);
    PipeBarrier<PIPE_V>();
    // SiLU observes the BF16 convolution result.
    Cast(sum, out, RoundMode::CAST_NONE, Elements);
    PipeBarrier<PIPE_V>();
    Muls(work, sum, -1.0f, Elements);
    PipeBarrier<PIPE_V>();
    Exp(work, work, Elements);
    PipeBarrier<PIPE_V>();
    Adds(work, work, 1.0f, Elements);
    PipeBarrier<PIPE_V>();
    Div(sum, sum, work, Elements);
    PipeBarrier<PIPE_V>();
    Cast(out, sum, RoundMode::CAST_RINT, Elements);
}
} // namespace DeltaProjectionConvolution
