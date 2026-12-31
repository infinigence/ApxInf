#include "kernel_operator.h"

using namespace AscendC;
#include "vision_gelu_quant.h"

extern "C" __global__ __aicore__ void pi05_vision_gelu_quant(
    GM_ADDR input, GM_ADDR codes, GM_ADDR scales) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    RunGeluDynamicQuant<InputCols>(input, codes, scales);
}

#ifndef ASCENDC_CPU_DEBUG
extern "C" void launch_vision_gelu_quant(void* stream, void* input, void* codes, void* scales) {
    pi05_vision_gelu_quant<<<Blocks, nullptr, stream>>>(input, codes, scales);
}
#endif
