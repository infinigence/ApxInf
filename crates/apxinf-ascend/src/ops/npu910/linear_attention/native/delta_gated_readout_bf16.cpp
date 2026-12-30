#include "kernel_operator.h"

using namespace AscendC;

namespace {
constexpr uint32_t Tokens = 528, ChunkRows = 48, Heads = 16, Width = 128;
constexpr uint16_t TileRows = 24;
constexpr uint32_t TilesPerHead = ChunkRows / TileRows;
constexpr uint32_t TilesPerChunk = Heads * TilesPerHead;
constexpr uint32_t Tiles = Tokens / ChunkRows * TilesPerChunk;
constexpr uint32_t Elements = TileRows * Width;
constexpr uint32_t VectorLanes = 64;
constexpr uint32_t FloatLanesPerBlock = 8;
constexpr uint8_t RowBlocks = Width / FloatLanesPerBlock;
constexpr uint8_t HalfRowBlocks = VectorLanes / FloatLanesPerBlock;
constexpr uint16_t CopyBlocks = Width * sizeof(bfloat16_t) / 32;
constexpr uint16_t GapBlocks = (Heads - 1) * CopyBlocks;
constexpr uint32_t GateOffset = 2 * Elements * sizeof(float) / sizeof(bfloat16_t);
constexpr uint32_t WeightOffset = GateOffset + Elements;

struct Inputs {
    GlobalTensor<float> intra, prior;
    GlobalTensor<bfloat16_t> gate, weight;
};

__aicore__ inline uint32_t TndOffset(uint32_t tile)
{
    const uint32_t row = tile / TilesPerChunk * ChunkRows + tile % TilesPerHead * TileRows;
    const uint32_t head = tile / TilesPerHead % Heads;
    return (row * Heads + head) * Width;
}

__aicore__ inline void LoadTile(
    TQue<QuePosition::VECIN, 2>& queue, const Inputs& input, uint32_t tile)
{
    auto local = queue.AllocTensor<float>();
    DataCopy(local, input.intra[tile * Elements], Elements);
    // The prior input starts at chunk 1. Chunk 0 has no incoming state.
    if (tile >= TilesPerChunk) {
        DataCopy(local[Elements], input.prior[(tile - TilesPerChunk) * Elements], Elements);
    }
    auto bf16 = local.ReinterpretCast<bfloat16_t>();
    DataCopy(bf16[GateOffset], input.gate[TndOffset(tile)],
             DataCopyParams{TileRows, CopyBlocks, GapBlocks, 0});
    DataCopy(bf16[WeightOffset], input.weight, Width);
    queue.EnQue(local);
}
} // namespace

extern "C" __global__ __aicore__ void apxinf_delta_gated_readout_bf16_910b(
    GM_ADDR intra, GM_ADDR prior, GM_ADDR gate, GM_ADDR weight, GM_ADDR output, float eps)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const uint32_t first = GetBlockIdx();
    const uint32_t stride = GetBlockNum();
    if (first >= Tiles) return;

    Inputs input;
    input.intra.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(intra));
    input.prior.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(prior));
    input.gate.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(gate));
    input.weight.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(weight));
    GlobalTensor<bfloat16_t> outputGm;
    outputGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(output));

    TPipe pipe;
    TQue<QuePosition::VECIN, 2> inputs;
    TQue<QuePosition::VECOUT, 2> outputs;
    TBuf<TPosition::VECCALC> scratch, bf16Scratch;
    pipe.InitBuffer(inputs, 2, (WeightOffset + Width) * sizeof(bfloat16_t));
    pipe.InitBuffer(outputs, 2, Elements * sizeof(bfloat16_t));
    pipe.InitBuffer(scratch,
                    (3 * Elements + TileRows * (1 + FloatLanesPerBlock)) * sizeof(float));
    pipe.InitBuffer(bf16Scratch, Elements * sizeof(bfloat16_t));
    auto data = scratch.Get<float>();
    auto work = data[Elements];
    auto aux = work[Elements];
    auto stats = aux[Elements];
    auto broadcast = stats[TileRows];
    auto rounded = bf16Scratch.Get<bfloat16_t>();

    LoadTile(inputs, input, first);
    for (uint32_t tile = first; tile < Tiles; tile += stride) {
        if (tile + stride < Tiles) {
            LoadTile(inputs, input, tile + stride);
        }
        auto local = inputs.DeQue<float>();
        auto bf16 = local.ReinterpretCast<bfloat16_t>();
        auto out = outputs.AllocTensor<bfloat16_t>();
        if (tile < TilesPerChunk) {
            Cast(rounded, local, RoundMode::CAST_RINT, Elements);
        } else {
            Add(data, local, local[Elements], Elements);
            PipeBarrier<PIPE_V>();
            Cast(rounded, data, RoundMode::CAST_RINT, Elements);
        }

        // The BF16 readout is widened for unweighted RMS normalization.
        PipeBarrier<PIPE_V>();
        Cast(data, rounded, RoundMode::CAST_NONE, Elements);
        PipeBarrier<PIPE_V>();
        Mul(work, data, data, Elements);
        PipeBarrier<PIPE_V>();
        Add(aux, work, work[VectorLanes], VectorLanes, TileRows,
            {1, 1, 1, HalfRowBlocks, RowBlocks, RowBlocks});
        PipeBarrier<PIPE_V>();
        WholeReduceSum(stats, aux, VectorLanes, TileRows, 1, 1, HalfRowBlocks);
        PipeBarrier<PIPE_V>();
        Muls(stats, stats, 1.0f / Width, TileRows);
        PipeBarrier<PIPE_V>();
        Adds(stats, stats, eps, TileRows);
        PipeBarrier<PIPE_V>();
        Rsqrt(stats, stats, TileRows);
        PipeBarrier<PIPE_V>();
        Brcb(broadcast, stats, TileRows / FloatLanesPerBlock, {1, FloatLanesPerBlock});
        PipeBarrier<PIPE_V>();
        const BinaryRepeatParams rowScale{1, 1, 0, RowBlocks, RowBlocks, 1};
        Mul(data, data, broadcast, VectorLanes, TileRows, rowScale);
        Mul(data[VectorLanes], data[VectorLanes], broadcast, VectorLanes, TileRows, rowScale);
        PipeBarrier<PIPE_V>();

        // The learned weight multiplication reads and produces BF16 values.
        Cast(rounded, data, RoundMode::CAST_RINT, Elements);
        Cast(aux, bf16[WeightOffset], RoundMode::CAST_NONE, Width);
        PipeBarrier<PIPE_V>();
        Cast(data, rounded, RoundMode::CAST_NONE, Elements);
        PipeBarrier<PIPE_V>();
        const BinaryRepeatParams weightScale{1, 1, 1, RowBlocks, RowBlocks, 0};
        Mul(data, data, aux, VectorLanes, TileRows, weightScale);
        Mul(data[VectorLanes], data[VectorLanes], aux[VectorLanes], VectorLanes, TileRows, weightScale);
        PipeBarrier<PIPE_V>();
        Cast(rounded, data, RoundMode::CAST_RINT, Elements);
        Cast(work, bf16[GateOffset], RoundMode::CAST_NONE, Elements);
        PipeBarrier<PIPE_V>();
        Cast(data, rounded, RoundMode::CAST_NONE, Elements);

        // SiLU reads the BF16 projection and stays in FP32 through the gating product.
        Muls(aux, work, -1.0f, Elements);
        PipeBarrier<PIPE_V>();
        Exp(aux, aux, Elements);
        PipeBarrier<PIPE_V>();
        Adds(aux, aux, 1.0f, Elements);
        PipeBarrier<PIPE_V>();
        Div(work, work, aux, Elements);
        PipeBarrier<PIPE_V>();
        Mul(data, data, work, Elements);
        PipeBarrier<PIPE_V>();
        Cast(out, data, RoundMode::CAST_RINT, Elements);
        inputs.FreeTensor(local);
        outputs.EnQue(out);

        out = outputs.DeQue<bfloat16_t>();
        DataCopy(outputGm[TndOffset(tile)], out, DataCopyParams{TileRows, CopyBlocks, 0, GapBlocks});
        outputs.FreeTensor(out);
    }
}
