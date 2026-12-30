#include "bf16_projection.h"

extern "C" __global__ __aicore__ void apxinf_gemm_projection_448x2048x2048_bf16_910b(
    GM_ADDR input, GM_ADDR weight, GM_ADDR output)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    using G = ProjectionGeometry<448, 2048, 2048, 20, 96, 256>;
    ProjectRows<G>(input, weight, output);
}
