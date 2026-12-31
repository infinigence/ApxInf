#include "partial_rope_bf16.h"

using namespace AscendC;
using namespace apxinf::partial_rope_bf16;

namespace {
constexpr uint32_t GateOffset = QueryWidth;
constexpr uint32_t KeyOffset = GateOffset + QueryWidth;
constexpr uint32_t ValueOffset = KeyOffset + KeyWidth;
constexpr uint32_t PackedWidth = ValueOffset + KeyWidth;
constexpr uint32_t Bf16Lanes = 32 / sizeof(bfloat16_t);
constexpr uint32_t CopyLanes = 8 * Bf16Lanes;
constexpr uint32_t VectorLanes = 8 * FloatLanes;
constexpr uint32_t StatLanes = (Heads + FloatLanes - 1) / FloatLanes * FloatLanes;
constexpr uint8_t HeadStride = Width / FloatLanes;
constexpr uint8_t SegmentStride = VectorLanes / FloatLanes;

struct Inputs {
    GlobalTensor<bfloat16_t> packed;
    GlobalTensor<float> cos, sin;
};

__aicore__ inline void LoadTile(TQue<QuePosition::VECIN, 2>& queue,
                               const Inputs& inputs, uint32_t token, uint32_t rows)
{
    auto local = queue.AllocTensor<bfloat16_t>();
    auto tables = local[rows * PackedWidth].ReinterpretCast<float>();
    DataCopy(local, inputs.packed[token * PackedWidth], rows * PackedWidth);
    DataCopy(tables, inputs.cos[token * Rotary], rows * Rotary);
    DataCopy(tables[rows * Rotary], inputs.sin[token * Rotary], rows * Rotary);
    queue.EnQue(local);
}

__aicore__ inline void Normalize(LocalTensor<float> values, LocalTensor<float> squares,
                                LocalTensor<float> sums, LocalTensor<float> stats,
                                LocalTensor<float> factors, LocalTensor<float> weights, float eps)
{
    Mul(squares, values, values, RowWidth);
    PipeBarrier<PIPE_V>();
    // Combine four 64-lane segments for every head, then reduce all heads in one instruction.
    const BinaryRepeatParams firstPair{1, 1, 1, SegmentStride, HeadStride, HeadStride};
    const BinaryRepeatParams merge{1, 1, 1, SegmentStride, SegmentStride, SegmentStride};
    Add(sums, squares, squares[VectorLanes], VectorLanes, Heads, firstPair);
    Add(sums[Heads * VectorLanes], squares[2 * VectorLanes], squares[3 * VectorLanes],
        VectorLanes, Heads, firstPair);
    PipeBarrier<PIPE_V>();
    Add(sums, sums, sums[Heads * VectorLanes], VectorLanes, Heads, merge);
    PipeBarrier<PIPE_V>();
    WholeReduceSum(stats, sums, VectorLanes, Heads, 1, 1, SegmentStride);
    PipeBarrier<PIPE_V>();
    Muls(stats, stats, 1.0f / Width, Heads);
    PipeBarrier<PIPE_V>();
    Adds(stats, stats, eps, Heads);
    PipeBarrier<PIPE_V>();
    Rsqrt(stats, stats, Heads);
    PipeBarrier<PIPE_V>();
    Brcb(factors, stats, StatLanes / FloatLanes, {1, FloatLanes});
    PipeBarrier<PIPE_V>();

    const BinaryRepeatParams scale{1, 1, 0, HeadStride, HeadStride, 1};
    const BinaryRepeatParams weight{1, 1, 1, HeadStride, HeadStride, 0};
    for (uint32_t segment = 0; segment < Width; segment += VectorLanes) {
        Mul(values[segment], values[segment], factors, VectorLanes, Heads, scale);
    }
    PipeBarrier<PIPE_V>();
    for (uint32_t segment = 0; segment < Width; segment += VectorLanes) {
        auto q = values[segment];
        auto k = values[QueryWidth + segment];
        Mul(q, q, weights[segment], VectorLanes, QueryHeads, weight);
        Mul(k, k, weights[Width + segment], VectorLanes, KeyHeads, weight);
    }
}

__aicore__ inline void CopyBits(LocalTensor<bfloat16_t> output, LocalTensor<bfloat16_t> input,
                               uint32_t elements)
{
    Copy(output.ReinterpretCast<uint16_t>(), input.ReinterpretCast<uint16_t>(),
         uint64_t{CopyLanes}, elements / CopyLanes, CopyRepeatParams{1, 1, 8, 8});
}
} // namespace

extern "C" __global__ __aicore__ void apxinf_packed_qkv_rms_partial_rope_bf16_910b(
    GM_ADDR packed, GM_ADDR qWeight, GM_ADDR kWeight, GM_ADDR cos, GM_ADDR signedSin,
    GM_ADDR query, GM_ADDR gate, GM_ADDR key, GM_ADDR value, float eps, uint32_t tokens)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const uint16_t rows = tokens == 16 ? 1 : 2;
    const uint32_t tiles = tokens / rows;
    const uint32_t first = tiles * GetBlockIdx() / GetBlockNum();
    const uint32_t end = tiles * (GetBlockIdx() + 1) / GetBlockNum();
    if (first == end) {
        return;
    }

    Inputs inputs;
    inputs.packed.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(packed));
    inputs.cos.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(cos));
    inputs.sin.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(signedSin));
    GlobalTensor<float> qGamma, kGamma;
    qGamma.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(qWeight));
    kGamma.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(kWeight));
    GlobalTensor<bfloat16_t> qOut, gateOut, kOut, vOut;
    qOut.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(query));
    gateOut.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(gate));
    kOut.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(key));
    vOut.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(value));

    TPipe pipe;
    TQue<QuePosition::VECIN, 2> inputQueue;
    TQue<QuePosition::VECOUT, 2> outputQueue;
    TQue<QuePosition::VECIN, 1> weightQueue;
    TBuf<TPosition::VECCALC> work;
    pipe.InitBuffer(inputQueue, 2, rows * (PackedWidth * sizeof(bfloat16_t) + 2 * Rotary * sizeof(float)));
    pipe.InitBuffer(outputQueue, 2, rows * PackedWidth * sizeof(bfloat16_t));
    pipe.InitBuffer(weightQueue, 1, 2 * Width * sizeof(float));
    pipe.InitBuffer(work, (2 * RowWidth + 2 * Heads * VectorLanes
                           + StatLanes * (1 + FloatLanes)) * sizeof(float));
    auto values = work.Get<float>();
    auto squares = values[RowWidth];
    auto sums = squares[RowWidth];
    auto stats = sums[2 * Heads * VectorLanes];
    auto factors = stats[StatLanes];
    Duplicate(stats, 0.0f, StatLanes);
    auto weights = weightQueue.AllocTensor<float>();
    DataCopy(weights, qGamma, Width);
    DataCopy(weights[Width], kGamma, Width);
    weightQueue.EnQue(weights);
    weights = weightQueue.DeQue<float>();

    const DataCopyParams queryRows{rows, QueryWidth / Bf16Lanes,
                                   (PackedWidth - QueryWidth) / Bf16Lanes, 0};
    const DataCopyParams kvRows{rows, KeyWidth / Bf16Lanes,
                                (PackedWidth - KeyWidth) / Bf16Lanes, 0};
    LoadTile(inputQueue, inputs, first * rows, rows);
    for (uint32_t tile = first; tile < end; ++tile) {
        if (tile + 1 < end) {
            LoadTile(inputQueue, inputs, (tile + 1) * rows, rows);
        }
        auto local = inputQueue.DeQue<bfloat16_t>();
        auto out = outputQueue.AllocTensor<bfloat16_t>();
        auto tables = local[rows * PackedWidth].ReinterpretCast<float>();
        for (uint32_t row = 0; row < rows; ++row) {
            auto packedRow = local[row * PackedWidth];
            auto outRow = out[row * PackedWidth];
            Cast(values, packedRow, RoundMode::CAST_NONE, QueryWidth);
            Cast(values[QueryWidth], packedRow[KeyOffset], RoundMode::CAST_NONE, KeyWidth);
            PipeBarrier<PIPE_V>();
            Normalize(values, squares, sums, stats, factors, weights, eps);
            PipeBarrier<PIPE_V>();

            // The reference rounds normalized heads before the two rotary products.
            auto rounded = squares.ReinterpretCast<bfloat16_t>();
            Cast(rounded, values, RoundMode::CAST_RINT, RowWidth);
            PipeBarrier<PIPE_V>();
            Cast(values, rounded, RoundMode::CAST_NONE, RowWidth);
            PipeBarrier<PIPE_V>();
            Rotate(values, tables[row * Rotary], tables[(rows + row) * Rotary], squares);
            PipeBarrier<PIPE_V>();
            Cast(outRow, values, RoundMode::CAST_RINT, QueryWidth);
            Cast(outRow[KeyOffset], values[QueryWidth], RoundMode::CAST_RINT, KeyWidth);
            CopyBits(outRow[GateOffset], packedRow[GateOffset], QueryWidth);
            CopyBits(outRow[ValueOffset], packedRow[ValueOffset], KeyWidth);
            PipeBarrier<PIPE_V>();
        }
        inputQueue.FreeTensor(local);
        outputQueue.EnQue(out);
        out = outputQueue.DeQue<bfloat16_t>();
        const uint32_t token = tile * rows;
        DataCopy(qOut[token * QueryWidth], out, queryRows);
        DataCopy(gateOut[token * QueryWidth], out[GateOffset], queryRows);
        DataCopy(kOut[token * KeyWidth], out[KeyOffset], kvRows);
        DataCopy(vOut[token * KeyWidth], out[ValueOffset], kvRows);
        outputQueue.FreeTensor(out);
    }
    weightQueue.FreeTensor(weights);
}
