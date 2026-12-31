#include "add_rounded_rms_norm.h"

extern "C" __global__ __aicore__ void pi05_add_rounded_rms_norm_vector(
    GM_ADDR x, GM_ADDR residual, GM_ADDR weight, GM_ADDR hidden,
    GM_ADDR normalized, uint32_t rows, float eps) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    AddRoundedRmsNorm(x, residual, weight, hidden, normalized, rows, eps);
}
