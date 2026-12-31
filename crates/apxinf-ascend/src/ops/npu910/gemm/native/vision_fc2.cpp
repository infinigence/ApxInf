#include "w8a8_down.h"

extern "C" __global__ __aicore__ void pi05_vision_fc2(
    GM_ADDR input, GM_ADDR weight, GM_ADDR rows, GM_ADDR channels,
    GM_ADDR workspace, GM_ADDR output) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    // Use reordered K loads and two 48-row stripes per Vector lane.
    using Down = W8a8Down<768, 4352, 1152, 18, /*OptimizeL1Loads=*/true, /*Stripe=*/48>;
    const int block = GetBlockIdx() / GetTaskRation();
    GlobalTensor<int32_t> slots;
    slots.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(workspace) + block * 2 * Down::SlotSize);
    if ASCEND_IS_AIC {
        Down::Produce(input, weight, slots, block);
    }
    if ASCEND_IS_AIV {
        Down::Consume(rows, channels, output, slots, block, GetSubBlockIdx());
    }
}
