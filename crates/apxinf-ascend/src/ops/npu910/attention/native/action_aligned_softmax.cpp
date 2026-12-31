#include "action_scaled_softmax_impl.h"

extern "C" __global__ __aicore__ void apxinf_action_aligned_softmax_910b(
    GM_ADDR scores, GM_ADDR probabilities)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    ScaledSoftmax<1024, 1024>(scores, probabilities);
}

extern "C" __global__ __aicore__ void apxinf_action_dynamic_softmax_910b(
    GM_ADDR scores, GM_ADDR probabilities, GM_ADDR validPrefix)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    ScaledSoftmax<1024, 1024, true>(scores, probabilities, validPrefix);
}
