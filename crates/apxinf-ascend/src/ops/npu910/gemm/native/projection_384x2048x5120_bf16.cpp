#include "bf16_projection.h"

extern "C" __global__ __aicore__ void apxinf_gemm_projection_384x2048x5120_bf16_910b(
    GM_ADDR input, GM_ADDR weight, GM_ADDR output)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    using G = TiledProjectionGeometry<384, 2048, 5120, 20, 128, 256>;
    ProjectTiles<G>(input, weight, output);
}
