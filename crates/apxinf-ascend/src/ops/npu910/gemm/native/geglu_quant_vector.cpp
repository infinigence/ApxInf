#include "kernel_operator.h"

using namespace AscendC;
#include "geglu_dynamic_quant.h"

extern "C" __global__ __aicore__ void geglu_dynamic_quant_vector(
    GM_ADDR x, GM_ADDR codes, GM_ADDR scales, uint32_t rows) {
    GegluDynamicQuant<true>(x, codes, scales, rows);
}

extern "C" __global__ __aicore__ void geglu_paired_dynamic_quant_vector(
    GM_ADDR x, GM_ADDR codes, GM_ADDR scales, uint32_t rows) {
    // Match the NZ weight and channel scale packing in try_w8a8_geglu_dynamic_quant.
    GegluDynamicQuant<true, 64>(x, codes, scales, rows);
}

#ifndef ASCENDC_CPU_DEBUG
extern "C" int launch_geglu_dynamic_quant_vector(
    void* stream, void* x, void* codes, void* scales, uint32_t rows, uint32_t blocks) {
    geglu_dynamic_quant_vector<<<blocks, nullptr, stream>>>(x, codes, scales, rows);
    return 0;
}

extern "C" int launch_geglu_paired_dynamic_quant_vector(
    void* stream, void* x, void* codes, void* scales, uint32_t rows, uint32_t blocks) {
    geglu_paired_dynamic_quant_vector<<<blocks, nullptr, stream>>>(x, codes, scales, rows);
    return 0;
}
#endif
