#include "geglu_impl.h"

extern "C" __global__ __aicore__ void apxinf_geglu_910b(
    GM_ADDR input, GM_ADDR output, uint32_t rows, uint32_t width)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    if (width == 4096) {
        RunGeGlu<4096, 2048>(input, output, rows);
    } else {
        RunGeGlu<16384, 4096>(input, output, rows);
    }
}
