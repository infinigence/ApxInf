#pragma once

#include "kernel_operator.h"

namespace apxinf_910b {

__aicore__ inline void SigmoidF32(AscendC::LocalTensor<float> values,
                                  AscendC::LocalTensor<float> work,
                                  AscendC::LocalTensor<float> numerator, uint32_t count)
{
    using namespace AscendC;
    // Sigmoid(x) = exp(min(x, 0)) / (1 + exp(-abs(x))).
    Abs(work, values, count);
    Mins(numerator, values, 0.0f, count);
    PipeBarrier<PIPE_V>();
    Muls(work, work, -1.0f, count);
    PipeBarrier<PIPE_V>();
    Exp(numerator, numerator, count);
    Exp(work, work, count);
    PipeBarrier<PIPE_V>();
    Adds(work, work, 1.0f, count);
    PipeBarrier<PIPE_V>();
    Div(values, numerator, work, count);
    PipeBarrier<PIPE_V>();
}

} // namespace apxinf_910b
