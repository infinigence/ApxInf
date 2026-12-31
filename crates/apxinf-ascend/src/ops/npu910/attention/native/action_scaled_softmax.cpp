#include "action_scaled_softmax_impl.h"

extern "C" __global__ __aicore__ void apxinf_action_scaled_softmax_910b(
    GM_ADDR scores, GM_ADDR probabilities)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    ScaledSoftmax<kKeys, 1008>(scores, probabilities);
}
