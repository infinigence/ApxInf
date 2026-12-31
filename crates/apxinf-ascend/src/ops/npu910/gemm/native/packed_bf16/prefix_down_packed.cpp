#include "prefix_down_impl.h"

extern "C" __global__ __aicore__ void apxinf_prefix_down_packed_910b(
    GM_ADDR input, GM_ADDR weight, GM_ADDR output)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    ProjectPrefixDown<true>(input, weight, output);
}
