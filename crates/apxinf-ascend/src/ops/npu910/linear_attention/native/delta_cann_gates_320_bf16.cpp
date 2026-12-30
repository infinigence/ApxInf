#include "kernel_operator.h"

using namespace AscendC;

namespace {
constexpr uint32_t Rows = 320;
constexpr uint32_t TileRows = 16;
constexpr uint32_t Tiles = Rows / TileRows;
constexpr uint32_t Heads = 16;
constexpr uint32_t Projected = 2 * Heads;
constexpr uint32_t Elements = TileRows * Heads;
constexpr uint16_t RowBlocks = Heads * sizeof(float) / 32;
} // namespace

// Compute beta (BF16) and log decay (FP32) from the packed A/B gate projection
// [320, 32] BF16 for the native chunk gated delta rule.
extern "C" __global__ __aicore__ void apxinf_delta_cann_gates_320_bf16_910b(
    GM_ADDR ab, GM_ADDR dtBias, GM_ADDR negativeDecay, GM_ADDR beta, GM_ADDR logDecay)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const uint32_t tile = GetBlockIdx();
    if (tile >= Tiles) return;

    GlobalTensor<bfloat16_t> abGm, betaGm;
    GlobalTensor<float> biasGm, decayGm, logGm;
    abGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(ab));
    betaGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(beta));
    biasGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(dtBias));
    decayGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(negativeDecay));
    logGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(logDecay));

    TPipe pipe;
    TQue<QuePosition::VECIN, 1> inputs;
    TQue<QuePosition::VECOUT, 1> betaOut;
    TQue<QuePosition::VECOUT, 1> logOut;
    TBuf<TPosition::VECCALC> scratch;
    pipe.InitBuffer(inputs, 1, 2 * Elements * sizeof(bfloat16_t) + 2 * Heads * sizeof(float));
    pipe.InitBuffer(betaOut, 1, Elements * sizeof(bfloat16_t));
    pipe.InitBuffer(logOut, 1, Elements * sizeof(float));
    pipe.InitBuffer(scratch, 3 * Elements * sizeof(float));

    const uint32_t rowBase = tile * TileRows;
    auto input = inputs.AllocTensor<bfloat16_t>();
    // A occupies columns 0..15 and B occupies columns 16..31 of each row.
    DataCopy(input, abGm[rowBase * Projected], DataCopyParams{TileRows, 1, 1, 0});
    DataCopy(input[Elements], abGm[rowBase * Projected + Heads],
             DataCopyParams{TileRows, 1, 1, 0});
    auto constants = input[2 * Elements].ReinterpretCast<float>();
    DataCopy(constants, biasGm, Heads);
    DataCopy(constants[Heads], decayGm, Heads);
    inputs.EnQue(input);

    input = inputs.DeQue<bfloat16_t>();
    constants = input[2 * Elements].ReinterpretCast<float>();
    auto other = scratch.Get<float>();
    auto work = other[Elements];
    auto betaValues = work[Elements];
    auto logValues = logOut.AllocTensor<float>();
    auto roundedBeta = betaOut.AllocTensor<bfloat16_t>();
    Cast(logValues, input, RoundMode::CAST_NONE, Elements);
    Cast(betaValues, input[Elements], RoundMode::CAST_NONE, Elements);
    PipeBarrier<PIPE_V>();

    // Sigmoid formula shared with the validated projected gate kernel.
    Abs(work, betaValues, Elements);
    Mins(other, betaValues, 0.0f, Elements);
    PipeBarrier<PIPE_V>();
    Muls(work, work, -1.0f, Elements);
    PipeBarrier<PIPE_V>();
    Exp(other, other, Elements);
    Exp(work, work, Elements);
    PipeBarrier<PIPE_V>();
    Adds(work, work, 1.0f, Elements);
    PipeBarrier<PIPE_V>();
    Div(betaValues, other, work, Elements);
    PipeBarrier<PIPE_V>();
    Cast(roundedBeta, betaValues, RoundMode::CAST_RINT, Elements);
    betaOut.EnQue(roundedBeta);

    // Stable softplus(a + dt_bias) scaled by the negative decay.
    const BinaryRepeatParams broadcastHead{1, 1, 1, RowBlocks, RowBlocks, 0};
    Add(logValues, logValues, constants, Heads, TileRows, broadcastHead);
    PipeBarrier<PIPE_V>();
    Abs(work, logValues, Elements);
    PipeBarrier<PIPE_V>();
    Add(other, logValues, work, Elements);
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
    Add(logValues, other, work, Elements);
    PipeBarrier<PIPE_V>();
    Mul(logValues, logValues, constants[Heads], Heads, TileRows, broadcastHead);
    logOut.EnQue(logValues);
    inputs.FreeTensor(input);

    roundedBeta = betaOut.DeQue<bfloat16_t>();
    DataCopy(betaGm[rowBase * Heads], roundedBeta, Elements);
    betaOut.FreeTensor(roundedBeta);
    logValues = logOut.DeQue<float>();
    DataCopy(logGm[rowBase * Heads], logValues, Elements);
    logOut.FreeTensor(logValues);
}
