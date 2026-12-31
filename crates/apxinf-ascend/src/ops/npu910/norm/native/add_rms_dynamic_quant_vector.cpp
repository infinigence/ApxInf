#include "add_rms_dynamic_quant.h"

extern "C" __global__ __aicore__ void pi05_add_rms_dynamic_quant_vector(
    GM_ADDR x, GM_ADDR residual, GM_ADDR weight, GM_ADDR hidden,
    GM_ADDR codes, GM_ADDR scales, uint32_t rows, float eps) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    AddRmsDynamicQuant<1>(x, residual, weight, hidden, codes, scales, rows, eps);
}
