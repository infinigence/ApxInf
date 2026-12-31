#include "kernel_operator.h"

using namespace AscendC;

namespace {
constexpr uint32_t Chunks = 11;
constexpr uint32_t Rows = 48;
constexpr uint32_t Heads = 16;
constexpr uint32_t Elements = Rows * Heads;
constexpr uint16_t PlaneBlocks = Heads * sizeof(bfloat16_t) / 32;
constexpr uint16_t RowBlocks = Heads * sizeof(float) / 32;

__aicore__ inline void PrepareBeta(LocalTensor<float> values, LocalTensor<float> work,
                                  LocalTensor<float> other, LocalTensor<bfloat16_t> rounded)
{
    // Sigmoid(b) = exp(min(b, 0)) / (1 + exp(-abs(b))).
    Abs(work, values, Elements);
    Mins(other, values, 0.0f, Elements);
    PipeBarrier<PIPE_V>();
    Muls(work, work, -1.0f, Elements);
    PipeBarrier<PIPE_V>();
    Exp(other, other, Elements);
    Exp(work, work, Elements);
    PipeBarrier<PIPE_V>();
    Adds(work, work, 1.0f, Elements);
    PipeBarrier<PIPE_V>();
    Div(values, other, work, Elements);
    PipeBarrier<PIPE_V>();
    // The recurrence widens beta after its observable BF16 round.
    Cast(rounded, values, RoundMode::CAST_RINT, Elements);
    PipeBarrier<PIPE_V>();
    Cast(values, rounded, RoundMode::CAST_NONE, Elements);
    PipeBarrier<PIPE_V>();
}

__aicore__ inline void PrepareLogDecay(LocalTensor<float> values, LocalTensor<float> work,
                                      LocalTensor<float> other, LocalTensor<float> constants)
{
    const BinaryRepeatParams broadcastHead{1, 1, 1, RowBlocks, RowBlocks, 0};
    Add(values, values, constants, Heads, Rows, broadcastHead);
    PipeBarrier<PIPE_V>();
    Abs(work, values, Elements);
    PipeBarrier<PIPE_V>();
    Add(other, values, work, Elements);
    PipeBarrier<PIPE_V>();
    Muls(work, work, -1.0f, Elements);
    PipeBarrier<PIPE_V>();
    Muls(other, other, 0.5f, Elements);
    Exp(work, work, Elements);
    PipeBarrier<PIPE_V>();
    Adds(work, work, 1.0f, Elements);
    PipeBarrier<PIPE_V>();
    Ln(work, work, Elements);
    PipeBarrier<PIPE_V>();
    Add(values, other, work, Elements);
    PipeBarrier<PIPE_V>();
    Mul(values, values, constants[Heads], Heads, Rows, broadcastHead);
    PipeBarrier<PIPE_V>();
}

__aicore__ inline void InclusivePrefix(LocalTensor<float> values)
{
    constexpr uint8_t TileRows = 8;
    constexpr uint8_t TileBlocks = TileRows * RowBlocks;
    static_assert(Rows % TileRows == 0);

    // Scan each eight-row tile, advancing all tiles and heads in parallel.
    const BinaryRepeatParams acrossTiles{1, 1, 1, TileBlocks, TileBlocks, TileBlocks};
    for (uint32_t row = 1; row < TileRows; ++row) {
        auto current = values[row * Heads];
        Add(current, current, values[(row - 1) * Heads], Heads, Rows / TileRows, acrossTiles);
        PipeBarrier<PIPE_V>();
    }

    // Every row of a tile receives the same carry. The local prefix and
    // this addition both preserve monotonicity for nonpositive log decays.
    const BinaryRepeatParams carryAcrossRows{1, 1, 1, RowBlocks, RowBlocks, 0};
    for (uint32_t first = TileRows; first < Rows; first += TileRows) {
        auto tile = values[first * Heads];
        Add(tile, tile, values[(first - 1) * Heads], Heads, TileRows, carryAcrossRows);
        PipeBarrier<PIPE_V>();
    }
}
} // namespace

extern "C" __global__ __aicore__ void apxinf_delta_projected_gates_910b(
    GM_ADDR ab, GM_ADDR dtBias, GM_ADDR negativeDecay, GM_ADDR transposeOffsets,
    GM_ADDR beta, GM_ADDR cumulative, GM_ADDR expCumulative, GM_ADDR outgoingDecay)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    // Run the decay and beta planes on separate cores. Each decay core owns
    // all 48 rows of a chunk, so the prefix resets without cross-core traffic.
    const uint32_t block = GetBlockIdx();
    if (block >= 2 * Chunks) return;
    const bool betaPlane = block % 2 != 0;
    const uint32_t chunk = block / 2;

    GlobalTensor<bfloat16_t> abGm;
    GlobalTensor<float> biasGm, decayGm, betaGm, cumulativeGm, expGm, outgoingGm;
    GlobalTensor<uint32_t> offsetsGm;
    abGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(ab));
    biasGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(dtBias));
    decayGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(negativeDecay));
    offsetsGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(transposeOffsets));
    betaGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(beta));
    cumulativeGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(cumulative));
    expGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(expCumulative));
    outgoingGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(outgoingDecay));

    TPipe pipe;
    TQue<QuePosition::VECIN, 1> inputs;
    TQue<QuePosition::VECOUT, 1> outputs;
    TBuf<TPosition::VECCALC> scratch, roundedBeta;
    pipe.InitBuffer(inputs, 1, Elements * sizeof(bfloat16_t) +
                    2 * Heads * sizeof(float) + Elements * sizeof(uint32_t));
    pipe.InitBuffer(outputs, 1, 3 * Elements * sizeof(float));
    pipe.InitBuffer(scratch, 3 * Elements * sizeof(float));
    pipe.InitBuffer(roundedBeta, Elements * sizeof(bfloat16_t));

    auto input = inputs.AllocTensor<bfloat16_t>();
    const uint32_t projectionOffset = chunk * Elements * 2 + (betaPlane ? Heads : 0);
    DataCopy(input, abGm[projectionOffset], DataCopyParams{Rows, PlaneBlocks, PlaneBlocks, 0});
    auto constants = input[Elements].ReinterpretCast<float>();
    if (!betaPlane) {
        DataCopy(constants, biasGm, Heads);
        DataCopy(constants[Heads], decayGm, Heads);
    }
    DataCopy(constants[2 * Heads].ReinterpretCast<uint32_t>(), offsetsGm, Elements);
    inputs.EnQue(input);

    input = inputs.DeQue<bfloat16_t>();
    constants = input[Elements].ReinterpretCast<float>();
    auto offsets = constants[2 * Heads].ReinterpretCast<uint32_t>();
    auto values = scratch.Get<float>();
    auto work = values[Elements];
    auto other = work[Elements];
    auto out = outputs.AllocTensor<float>();
    Cast(values, input, RoundMode::CAST_NONE, Elements);
    PipeBarrier<PIPE_V>();
    if (betaPlane) {
        PrepareBeta(values, work, other, roundedBeta.Get<bfloat16_t>());
        Gather(out, values, offsets, 0, Elements);
    } else {
        PrepareLogDecay(values, work, other, constants);
        InclusivePrefix(values);
        Gather(out, values, offsets, 0, Elements);
        // Build exp(prefix[last] - prefix[row]) for every head in this chunk.
        const BinaryRepeatParams broadcastLast{1, 1, 1, RowBlocks, 0, RowBlocks};
        Sub(other, values[(Rows - 1) * Heads], values, Heads, Rows, broadcastLast);
        PipeBarrier<PIPE_V>();
        Exp(out[Elements], out, Elements);
        Gather(out[2 * Elements], other, offsets, 0, Elements);
        PipeBarrier<PIPE_V>();
        Exp(out[2 * Elements], out[2 * Elements], Elements);
    }
    inputs.FreeTensor(input);
    outputs.EnQue(out);

    out = outputs.DeQue<float>();
    const uint32_t outputOffset = chunk * Elements;
    if (betaPlane) {
        DataCopy(betaGm[outputOffset], out, Elements);
    } else {
        DataCopy(cumulativeGm[outputOffset], out, Elements);
        DataCopy(expGm[outputOffset], out[Elements], Elements);
        DataCopy(outgoingGm[outputOffset], out[2 * Elements], Elements);
    }
    outputs.FreeTensor(out);
}
