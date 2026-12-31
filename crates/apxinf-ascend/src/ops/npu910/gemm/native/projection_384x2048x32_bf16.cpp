#include "bf16_projection.h"

extern "C" __global__ __aicore__ void apxinf_gemm_projection_384x2048x32_bf16_910b(
    GM_ADDR input, GM_ADDR weight, GM_ADDR output)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    // Five 80-row bands cover the 384 rows with one tile each.
    using G = ProjectionGeometry<384, 2048, 32, 5, 80, 32, 512, 128>;
    ProjectRows<G>(input, weight, output);
}
