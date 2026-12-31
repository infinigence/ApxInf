#include "kernel_operator.h"
using namespace AscendC;

#include "geglu_dynamic_quant.h"

extern "C" __global__ __aicore__ void geglu_dynamic_quant(
    GM_ADDR x, GM_ADDR codes, GM_ADDR scales, uint32_t rows) {
    GegluDynamicQuant(x, codes, scales, rows);
}

#ifndef ASCENDC_CPU_DEBUG
extern "C" int launch_geglu_dynamic_quant(
    void* stream, void* x, void* codes, void* scales, uint32_t rows, uint32_t blocks) {
    geglu_dynamic_quant<<<blocks, nullptr, stream>>>(x, codes, scales, rows);
    return 0;
}
#endif
