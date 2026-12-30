#include "gate_up_swiglu_bf16.h"

extern "C" __global__ __aicore__ void apxinf_gate_up_swiglu_448_bf16_910b(
    GM_ADDR input, GM_ADDR weight, GM_ADDR scratch, GM_ADDR output)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    using Prefill448 = Geometry<448, 2048, 6144, 20, 128, 256, 32, 2>;
#if defined(__DAV_C220_CUBE__)
    Project<Prefill448, true>(input, weight, scratch);
#elif defined(__DAV_C220_VEC__)
    Activate<Prefill448, true>(scratch, output);
#endif
}
