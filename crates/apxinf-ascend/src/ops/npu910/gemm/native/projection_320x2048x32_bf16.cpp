#include "bf16_projection.h"

extern "C" __global__ __aicore__ void apxinf_gemm_projection_320x2048x32_bf16_910b(
    GM_ADDR input, GM_ADDR weight, GM_ADDR output)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    // Ten 32-row bands cover the 320 rows with one tile each.
    using G = ProjectionGeometry<320, 2048, 32, 10, 32, 32, 512, 128>;
    ProjectRows<G>(input, weight, output);
}
