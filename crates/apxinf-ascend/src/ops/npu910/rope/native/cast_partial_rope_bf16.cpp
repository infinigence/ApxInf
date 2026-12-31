#include "partial_rope_bf16.h"

using namespace AscendC;
using namespace apxinf::partial_rope_bf16;

namespace {
constexpr uint32_t InputRow = RowWidth + 2 * Rotary;
constexpr uint32_t Bf16Lanes = 32 / sizeof(bfloat16_t);

struct Inputs {
    GlobalTensor<float> query, key, cos, signedSin;
};

__aicore__ inline void LoadTile(
    TQue<QuePosition::VECIN, 2>& queue, const Inputs& source, uint32_t first, uint16_t rows)
{
    auto local = queue.AllocTensor<float>();
    // Interleave Q and K in the UB for a single head-strided rotation per token.
    const DataCopyParams queryRows{rows, QueryWidth / FloatLanes, 0, KeyWidth / FloatLanes};
    const DataCopyParams keyRows{rows, KeyWidth / FloatLanes, 0, QueryWidth / FloatLanes};
    DataCopy(local, source.query[first * QueryWidth], queryRows);
    DataCopy(local[QueryWidth], source.key[first * KeyWidth], keyRows);
    const uint32_t tableOffset = rows * RowWidth;
    DataCopy(local[tableOffset], source.cos[first * Rotary], rows * Rotary);
    DataCopy(local[tableOffset + rows * Rotary], source.signedSin[first * Rotary], rows * Rotary);
    queue.EnQue(local);
}

} // namespace

extern "C" __global__ __aicore__ void apxinf_cast_partial_rope_bf16_910b(
    GM_ADDR query, GM_ADDR key, GM_ADDR cos, GM_ADDR signedSin,
    GM_ADDR queryOut, GM_ADDR keyOut, uint32_t tokens)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const uint16_t rows = tokens == 16 ? 1 : 4;
    const uint32_t tiles = tokens / rows;
    const uint32_t first = tiles * GetBlockIdx() / GetBlockNum();
    const uint32_t end = tiles * (GetBlockIdx() + 1) / GetBlockNum();
    if (first == end) {
        return;
    }

    Inputs source;
    source.query.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(query));
    source.key.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(key));
    source.cos.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(cos));
    source.signedSin.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(signedSin));
    GlobalTensor<bfloat16_t> qOut, kOut;
    qOut.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(queryOut));
    kOut.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(keyOut));

    TPipe pipe;
    TQue<QuePosition::VECIN, 2> inputs;
    TQue<QuePosition::VECOUT, 2> outputs;
    TBuf<TPosition::VECCALC> crossBuffer;
    pipe.InitBuffer(inputs, 2, rows * InputRow * sizeof(float));
    pipe.InitBuffer(outputs, 2, rows * RowWidth * sizeof(bfloat16_t));
    pipe.InitBuffer(crossBuffer, Heads * Rotary * sizeof(float));
    auto cross = crossBuffer.Get<float>();

    const uint32_t elements = rows * RowWidth;
    const DataCopyParams queryRows{rows, QueryWidth / Bf16Lanes, KeyWidth / Bf16Lanes, 0};
    const DataCopyParams keyRows{rows, KeyWidth / Bf16Lanes, QueryWidth / Bf16Lanes, 0};
    LoadTile(inputs, source, first * rows, rows);
    for (uint32_t tile = first; tile < end; ++tile) {
        if (tile + 1 < end) {
            LoadTile(inputs, source, (tile + 1) * rows, rows);
        }
        auto local = inputs.DeQue<float>();
        auto out = outputs.AllocTensor<bfloat16_t>();
        // The normalization output rounds to BF16 before either FP32 product.
        Cast(out, local, RoundMode::CAST_RINT, elements);
        PipeBarrier<PIPE_V>();
        Cast(local, out, RoundMode::CAST_NONE, elements);
        PipeBarrier<PIPE_V>();
        for (uint32_t row = 0; row < rows; ++row) {
            Rotate(local[row * RowWidth], local[elements + row * Rotary],
                   local[elements + (rows + row) * Rotary], cross);
            PipeBarrier<PIPE_V>();
        }
        Cast(out, local, RoundMode::CAST_RINT, elements);
        inputs.FreeTensor(local);
        outputs.EnQue(out);
        out = outputs.DeQue<bfloat16_t>();
        const uint32_t token = tile * rows;
        DataCopy(qOut[token * QueryWidth], out, queryRows);
        DataCopy(kOut[token * KeyWidth], out[QueryWidth], keyRows);
        outputs.FreeTensor(out);
    }
}
