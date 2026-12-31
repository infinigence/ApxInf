#include "kernel_operator.h"

using namespace AscendC;
#include "vision_qkv_bias.h"

extern "C" __global__ __aicore__ void pi05_vision_qkv_bias_vector(
    GM_ADDR x, GM_ADDR bias, GM_ADDR q, GM_ADDR k, GM_ADDR v) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    SplitVisionQkvBias<4, true>(x, bias, q, k, v);
}
