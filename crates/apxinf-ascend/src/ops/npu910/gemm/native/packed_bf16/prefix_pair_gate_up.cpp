#include "kernel_operator.h"
#include "prefix_gate_up_layout.h"

using namespace AscendC;

// The normal NZ weight groups all up columns before all gate columns. Pair
// up and gate groups so each Cube tile produces a complete GeGLU tile.
extern "C" __global__ __aicore__ void apxinf_prefix_pair_gate_up_910b(GM_ADDR input, GM_ADDR output)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if defined(__DAV_C220_VEC__)
    constexpr uint32_t Chunk = 16384;
    using namespace PrefixGateUpLayout;
    constexpr uint32_t Half = Width * Hidden;
    constexpr uint32_t Group = HalfCols * Hidden;
    constexpr uint32_t TailGroup = TailHalfCols * Hidden;
    static_assert(Group % Chunk == 0 && TailGroup % Chunk == 0);
    GlobalTensor<bfloat16_t> source, dest;
    source.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(input));
    dest.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(output));

    TPipe pipe;
    TQueBind<QuePosition::VECIN, QuePosition::VECOUT, 2> queue;
    pipe.InitBuffer(queue, 2, Chunk * sizeof(bfloat16_t));
    for (uint32_t chunk = GetBlockIdx(); chunk < 2 * Half / Chunk; chunk += GetBlockNum()) {
        const uint32_t offset = chunk * Chunk;
        const uint32_t half = offset / Half;
        const uint32_t withinHalf = offset % Half;
        const uint32_t groupStart = withinHalf / Group * Group;
        const uint32_t groupSize = groupStart + Group <= Half ? Group : TailGroup;
        const uint32_t paired = 2 * groupStart + half * groupSize + withinHalf - groupStart;
        auto tile = queue.AllocTensor<bfloat16_t>();
        DataCopy(tile, source[offset], Chunk);
        queue.EnQue(tile);
        tile = queue.DeQue<bfloat16_t>();
        DataCopy(dest[paired], tile, Chunk);
        queue.FreeTensor(tile);
    }
#endif
}
