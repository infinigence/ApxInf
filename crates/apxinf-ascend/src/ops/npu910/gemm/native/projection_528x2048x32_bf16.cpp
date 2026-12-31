#include "bf16_projection.h"

extern "C" __global__ __aicore__ void apxinf_gemm_projection_528x2048x32_bf16_910b(
    GM_ADDR input, GM_ADDR weight, GM_ADDR output)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    // Five 112-row bands cover the 528 rows with one tile each. Wider L1 and
    // L0 K panels cut the serialized panel and MMAD steps per core.
    using G = ProjectionGeometry<528, 2048, 32, 5, 112, 32, 512, 128>;
    ProjectRows<G>(input, weight, output);
}
