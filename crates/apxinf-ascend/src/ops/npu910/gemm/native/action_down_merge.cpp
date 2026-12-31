#include "kernel_operator.h"

using namespace AscendC;
#include "adarms_gate_batch.h"

namespace {
constexpr uint32_t kMergeBlocks = 20;
static_assert(kAdaGateRows == kMergeBlocks * 5 / 2);
}

extern "C" __global__ __aicore__ void fused_action_down_merge_adarms_gate(
    GM_ADDR partials, GM_ADDR residual, GM_ADDR gate_style, GM_ADDR style,
    GM_ADDR hidden, GM_ADDR out, float eps) {
    // The proportional partition gives alternating batches of two and three rows.
    if (GetBlockIdx() % 2 == 0) {
        RunAdaRmsGateBatch<true, 2>(partials, residual, gate_style, style, hidden, out, eps);
    } else {
        RunAdaRmsGateBatch<true, 3>(partials, residual, gate_style, style, hidden, out, eps);
    }
}
#ifndef ASCENDC_CPU_DEBUG
extern "C" void launch_pi05_action_down_merge_norm(
    void* stream, void* partials, void* residual, void* gate, void* style,
    void* hidden, void* normalized, float eps) {
    fused_action_down_merge_adarms_gate<<<kMergeBlocks, nullptr, stream>>>(
        partials, residual, gate, style, hidden, normalized, eps);
}
#endif
