#include "kernel_operator.h"

using namespace AscendC;
#include "adarms_gate_batch.h"

// The 910B4 projection-and-norm chain was fastest with two or three rows per block.
constexpr uint32_t kActionGateBlocks = 20;

extern "C" __global__ __aicore__ void fused_adarms_gate_vector(
    GM_ADDR x, GM_ADDR residual, GM_ADDR gate_style, GM_ADDR style,
    GM_ADDR hidden, GM_ADDR out, float eps) {
    RunAdaRmsGateBatch<false>(x, residual, gate_style, style, hidden, out, eps);
}

#ifndef ASCENDC_CPU_DEBUG
extern "C" int launch_adarms_gate_vector(
    void* stream, void* x, void* residual, void* gate, void* style,
    void* hidden, void* out, float eps) {
    fused_adarms_gate_vector<<<kActionGateBlocks, nullptr, stream>>>(
        x, residual, gate, style, hidden, out, eps);
    return 0;
}
#endif
