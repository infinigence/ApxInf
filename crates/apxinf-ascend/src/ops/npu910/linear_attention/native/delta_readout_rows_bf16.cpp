#include "kernel_operator.h"

using namespace AscendC;

namespace {
constexpr uint32_t TokenHeads = 16;
constexpr uint32_t Width = 128;
constexpr uint32_t TokenElements = TokenHeads * Width;
// Two contiguous tokens are processed per tile when available, sharing each
// dependent vector barrier between twice as many rows.
constexpr uint32_t MaxHeads = 2 * TokenHeads;
constexpr uint32_t MaxElements = MaxHeads * Width;
constexpr uint32_t MaxSlotElements = 2 * MaxElements + Width;
constexpr uint32_t MaxScratchFloats =
    3 * MaxElements + MaxHeads * (1 + 8);
constexpr uint32_t VectorLanes = 64;
constexpr uint32_t FloatLanesPerBlock = 8;
constexpr uint8_t RowBlocks = Width / FloatLanesPerBlock;
constexpr uint8_t HalfRowBlocks = VectorLanes / FloatLanesPerBlock;

template <uint32_t Heads>
__aicore__ inline void LoadTokens(
    TQue<QuePosition::VECIN, 2>& queue, const GlobalTensor<bfloat16_t>& values,
    const GlobalTensor<bfloat16_t>& gate, const GlobalTensor<bfloat16_t>& weight,
    uint32_t token)
{
    constexpr uint32_t Elements = Heads * Width;
    auto local = queue.AllocTensor<bfloat16_t>();
    DataCopy(local, values[token * TokenElements], Elements);
    DataCopy(local[Elements], gate[token * TokenElements], Elements);
    DataCopy(local[2 * Elements], weight, Width);
    queue.EnQue(local);
}

template <uint32_t Heads>
__aicore__ inline void Process(
    const LocalTensor<bfloat16_t>& local, const LocalTensor<bfloat16_t>& out,
    const LocalTensor<float>& data, const LocalTensor<float>& work,
    const LocalTensor<float>& aux, const LocalTensor<float>& stats,
    const LocalTensor<float>& broadcast, const LocalTensor<bfloat16_t>& rounded,
    float eps)
{
    constexpr uint32_t Elements = Heads * Width;
    // The BF16 readout is widened for unweighted RMS normalization.
    Cast(data, local, RoundMode::CAST_NONE, Elements);
    PipeBarrier<PIPE_V>();
    Mul(work, data, data, Elements);
    PipeBarrier<PIPE_V>();
    Add(aux, work, work[VectorLanes], VectorLanes, Heads,
        {1, 1, 1, HalfRowBlocks, RowBlocks, RowBlocks});
    PipeBarrier<PIPE_V>();
    WholeReduceSum(stats, aux, VectorLanes, Heads, 1, 1, HalfRowBlocks);
    PipeBarrier<PIPE_V>();
    Muls(stats, stats, 1.0f / Width, Heads);
    PipeBarrier<PIPE_V>();
    Adds(stats, stats, eps, Heads);
    PipeBarrier<PIPE_V>();
    Rsqrt(stats, stats, Heads);
    PipeBarrier<PIPE_V>();
    Brcb(broadcast, stats, Heads / FloatLanesPerBlock, {1, FloatLanesPerBlock});
    PipeBarrier<PIPE_V>();
    const BinaryRepeatParams rowScale{1, 1, 0, RowBlocks, RowBlocks, 1};
    Mul(data, data, broadcast, VectorLanes, Heads, rowScale);
    Mul(data[VectorLanes], data[VectorLanes], broadcast, VectorLanes, Heads, rowScale);
    PipeBarrier<PIPE_V>();

    // The learned weight multiplication reads and produces BF16 values.
    Cast(rounded, data, RoundMode::CAST_RINT, Elements);
    Cast(aux, local[2 * Elements], RoundMode::CAST_NONE, Width);
    PipeBarrier<PIPE_V>();
    Cast(data, rounded, RoundMode::CAST_NONE, Elements);
    PipeBarrier<PIPE_V>();
    const BinaryRepeatParams weightScale{1, 1, 1, RowBlocks, RowBlocks, 0};
    Mul(data, data, aux, VectorLanes, Heads, weightScale);
    Mul(data[VectorLanes], data[VectorLanes], aux[VectorLanes], VectorLanes, Heads, weightScale);
    PipeBarrier<PIPE_V>();
    Cast(rounded, data, RoundMode::CAST_RINT, Elements);
    Cast(work, local[Elements], RoundMode::CAST_NONE, Elements);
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
}
} // namespace

extern "C" __global__ __aicore__ void apxinf_delta_readout_rows_bf16_910b(
    GM_ADDR values, GM_ADDR gate, GM_ADDR weight, GM_ADDR output,
    uint32_t rows, float eps)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const uint32_t block = GetBlockIdx();
    const uint32_t blocks = GetBlockNum();
    const uint32_t begin = block * rows / blocks;
    const uint32_t end = (block + 1) * rows / blocks;
    if (begin == end) return;

    GlobalTensor<bfloat16_t> valuesGm, gateGm, weightGm, outputGm;
    valuesGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(values));
    gateGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(gate));
    weightGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(weight));
    outputGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(output));

    TPipe pipe;
    TQue<QuePosition::VECIN, 2> inputs;
    TQue<QuePosition::VECOUT, 2> outputs;
    TBuf<TPosition::VECCALC> scratch, bf16Scratch;
    pipe.InitBuffer(inputs, 2, MaxSlotElements * sizeof(bfloat16_t));
    pipe.InitBuffer(outputs, 2, MaxElements * sizeof(bfloat16_t));
    pipe.InitBuffer(scratch, MaxScratchFloats * sizeof(float));
    pipe.InitBuffer(bf16Scratch, MaxElements * sizeof(bfloat16_t));
    auto data = scratch.Get<float>();
    auto work = data[MaxElements];
    auto aux = work[MaxElements];
    auto stats = aux[MaxElements];
    auto broadcast = stats[MaxHeads];
    auto rounded = bf16Scratch.Get<bfloat16_t>();

    uint32_t token = begin;
    if (token + 1 < end) {
        LoadTokens<MaxHeads>(inputs, valuesGm, gateGm, weightGm, token);
    } else {
        LoadTokens<TokenHeads>(inputs, valuesGm, gateGm, weightGm, token);
    }
    while (token < end) {
        const bool pair = token + 1 < end;
        const uint32_t count = pair ? 2 : 1;
        const uint32_t next = token + count;
        if (next < end) {
            if (next + 1 < end) {
                LoadTokens<MaxHeads>(inputs, valuesGm, gateGm, weightGm, next);
            } else {
                LoadTokens<TokenHeads>(inputs, valuesGm, gateGm, weightGm, next);
            }
        }
        auto local = inputs.DeQue<bfloat16_t>();
        auto out = outputs.AllocTensor<bfloat16_t>();
        if (pair) {
            Process<MaxHeads>(local, out, data, work, aux, stats, broadcast, rounded, eps);
        } else {
            Process<TokenHeads>(local, out, data, work, aux, stats, broadcast, rounded, eps);
        }
        inputs.FreeTensor(local);
        outputs.EnQue(out);

        out = outputs.DeQue<bfloat16_t>();
        DataCopy(outputGm[token * TokenElements], out, count * TokenElements);
        outputs.FreeTensor(out);
        token = next;
    }
}
