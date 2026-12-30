#include "bf16_projection.h"

extern "C" __global__ __aicore__ void apxinf_gemm_projection_528x2048x6144_bf16_910b(
    GM_ADDR input, GM_ADDR weight, GM_ADDR output)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    using G = ProjectionGeometry<528, 2048, 6144, 20, 112, 256>;
    ProjectRows<G>(input, weight, output);
}
