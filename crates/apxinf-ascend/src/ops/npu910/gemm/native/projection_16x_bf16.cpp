#include "bf16_projection.h"

// Fixed 16-row Action projections. These replace the aclnnMatmul /
// aclnnMatMulWeightNz launches on the sequential Euler action path:
// the 150 [16, 2048] x [2048, 1024] down/o_proj projections and the
// 30 [16, 1024] x [1024, 5120] packed QKV projections.
extern "C" __global__ __aicore__ void apxinf_gemm_projection_16x2048x1024_bf16_910b(
    GM_ADDR input, GM_ADDR weight, GM_ADDR output)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    // Sixteen blocks own one 64-column output strip each.
    using G = ProjectionGeometry<16, 2048, 1024, 16, 16, 64>;
    ProjectRows<G>(input, weight, output);
}

extern "C" __global__ __aicore__ void apxinf_gemm_projection_16x1024x5120_bf16_910b(
    GM_ADDR input, GM_ADDR weight, GM_ADDR output)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    // Twenty blocks own one 256-column output strip each; the 256-column
    // weight panel is double buffered in L1 with L1K = 256.
    using G = ProjectionGeometry<16, 1024, 5120, 20, 16, 256, 256, 64>;
    ProjectRows<G>(input, weight, output);
}
