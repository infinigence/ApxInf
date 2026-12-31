#include "kernel_operator.h"

using namespace AscendC;

namespace {
constexpr uint32_t Heads = 16;
constexpr uint32_t Width = 128;
constexpr uint32_t ChunkRows = 48;
constexpr uint32_t FloatsPerBlock = 32 / sizeof(float);
// A half-head tile fits in UB and gives each block one contiguous update
// with a single decay load and scalar wait.
constexpr uint32_t Tile = (Width / 2) * Width;
constexpr uint32_t TilesPerHead = Width * Width / Tile;
constexpr uint32_t TileCount = Heads * TilesPerHead;
constexpr uint32_t InputElements = 3 * Tile + FloatsPerBlock;
static_assert(TileCount == 32);
static_assert((InputElements + 2 * Tile) * sizeof(float) <= 192 * 1024);
} // namespace

extern "C" __global__ __aicore__ void apxinf_delta_state_scan_910b(
    GM_ADDR previous, GM_ADDR projection, GM_ADDR expCumulative, GM_ADDR updateAndOutput)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const uint32_t tile = GetBlockIdx();
    if (tile >= TileCount) return;

    GlobalTensor<float> previousGm, projectionGm, expGm, stateGm;
    previousGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(previous));
    projectionGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(projection));
    expGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(expCumulative));
    stateGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(updateAndOutput));

    TPipe pipe;
    TQue<QuePosition::VECIN, 1> input;
    TQue<QuePosition::VECOUT, 1> output;
    TBuf<TPosition::VECCALC> scratch;
    pipe.InitBuffer(input, 1, InputElements * sizeof(float));
    pipe.InitBuffer(output, 1, Tile * sizeof(float));
    pipe.InitBuffer(scratch, Tile * sizeof(float));
    const auto difference = scratch.Get<float>();

    const uint32_t offset = tile * Tile;
    const uint32_t head = tile / TilesPerHead;
    const uint32_t lastBlock = (head + 1) * ChunkRows - FloatsPerBlock;
    auto in = input.AllocTensor<float>();
    // The scalar needs only the final decay value. Make its DMA visible
    // before waiting for the larger state copies on the vector pipeline.
    DataCopy(in[3 * Tile], expGm[lastBlock], FloatsPerBlock);
    SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
    DataCopy(in, previousGm[offset], Tile);
    DataCopy(in[Tile], projectionGm[offset], Tile);
    DataCopy(in[2 * Tile], stateGm[offset], Tile);
    input.EnQue(in);
    in = input.DeQue<float>();
    WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
    const float decay = in.GetValue(InputElements - 1);

    auto out = output.AllocTensor<float>();
    Sub(difference, in[2 * Tile], in[Tile], Tile);
    Muls(out, in, decay, Tile);
    PipeBarrier<PIPE_V>();
    Add(out, out, difference, Tile);
    input.FreeTensor(in);
    output.EnQue(out);
    out = output.DeQue<float>();
    DataCopy(stateGm[offset], out, Tile);
    output.FreeTensor(out);
}
