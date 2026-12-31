#include "bf16_projection.h"

extern "C" __global__ __aicore__ void apxinf_gemm_projection_448x2048x32_bf16_910b(
    GM_ADDR input, GM_ADDR weight, GM_ADDR output)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    // Four 112-row bands cover the 448 rows with one tile each.
    using G = ProjectionGeometry<448, 2048, 32, 4, 112, 32, 512, 128>;
    ProjectRows<G>(input, weight, output);
}
