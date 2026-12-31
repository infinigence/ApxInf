#include "bf16_projection.h"

extern "C" __global__ __aicore__ void apxinf_gemm_projection_320x2048x5120_bf16_910b(
    GM_ADDR input, GM_ADDR weight, GM_ADDR output)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    // 100 tiles of 64x256 balance five per core.
    using G = TiledProjectionGeometry<320, 2048, 5120, 20, 64, 256>;
    ProjectTiles<G>(input, weight, output);
}
