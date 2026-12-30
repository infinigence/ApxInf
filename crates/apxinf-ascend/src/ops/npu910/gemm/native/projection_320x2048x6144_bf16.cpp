#include "bf16_projection.h"

extern "C" __global__ __aicore__ void apxinf_gemm_projection_320x2048x6144_bf16_910b(
    GM_ADDR input, GM_ADDR weight, GM_ADDR output)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    // 320 rows tile into five 64-row bands; 120 tiles balance six per core.
    using G = TiledProjectionGeometry<320, 2048, 6144, 20, 64, 256>;
    ProjectTiles<G>(input, weight, output);
}
