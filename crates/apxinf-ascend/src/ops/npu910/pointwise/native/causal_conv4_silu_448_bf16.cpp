#include "causal_conv4_silu_bf16.h"

using namespace AscendC;

namespace {
constexpr uint32_t Rows = 448, Channels = 6144, Taps = 4;
constexpr uint16_t TileRows = 32, TileColumns = 128;
constexpr uint32_t Stripes = Channels / TileColumns;
constexpr uint32_t Tiles = (Rows / TileRows) * Stripes;
constexpr uint32_t InputElements = (TileRows + Taps - 1) * TileColumns;
constexpr uint32_t OutputElements = TileRows * TileColumns;
constexpr uint16_t CopyBlocks = TileColumns * sizeof(bfloat16_t) / 32;
constexpr uint16_t GapBlocks = (Channels - TileColumns) * sizeof(bfloat16_t) / 32;
constexpr uint16_t CoefficientsOffset = InputElements * sizeof(bfloat16_t) / sizeof(float);

struct Inputs {
    GlobalTensor<bfloat16_t> padded;
    GlobalTensor<float> taps[Taps];
};

__aicore__ inline void LoadTile(
    TQue<QuePosition::VECIN, 2>& queue, const Inputs& input, uint32_t tile)
{
    const uint32_t row = (tile / Stripes) * TileRows;
    const uint32_t column = (tile % Stripes) * TileColumns;
    auto local = queue.AllocTensor<bfloat16_t>();
    DataCopy(local, input.padded[row * Channels + column],
             DataCopyParams{TileRows + Taps - 1, CopyBlocks, GapBlocks, 0});
    auto coefficients = local.ReinterpretCast<float>()[CoefficientsOffset];
    for (uint32_t tap = 0; tap < Taps; ++tap) {
        DataCopy(coefficients[tap * TileColumns], input.taps[tap][column], TileColumns);
    }
    queue.EnQue(local);
}

} // namespace

extern "C" __global__ __aicore__ void apxinf_causal_conv4_silu_448_bf16_910b(
    GM_ADDR padded, GM_ADDR tap0, GM_ADDR tap1, GM_ADDR tap2, GM_ADDR tap3, GM_ADDR output)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    Inputs input;
    input.padded.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(padded));
    input.taps[0].SetGlobalBuffer(reinterpret_cast<__gm__ float*>(tap0));
    input.taps[1].SetGlobalBuffer(reinterpret_cast<__gm__ float*>(tap1));
    input.taps[2].SetGlobalBuffer(reinterpret_cast<__gm__ float*>(tap2));
    input.taps[3].SetGlobalBuffer(reinterpret_cast<__gm__ float*>(tap3));
    GlobalTensor<bfloat16_t> outputGm;
    outputGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(output));

    TPipe pipe;
    TQue<QuePosition::VECIN, 2> inputs;
    TQue<QuePosition::VECOUT, 2> outputs;
    TBuf<TPosition::VECCALC> scratch;
    pipe.InitBuffer(inputs, 2, InputElements * sizeof(bfloat16_t) + Taps * TileColumns * sizeof(float));
    pipe.InitBuffer(outputs, 2, OutputElements * sizeof(bfloat16_t));
    pipe.InitBuffer(scratch, (InputElements + 2 * OutputElements) * sizeof(float));
    auto x = scratch.Get<float>();
    auto sum = x[InputElements];
    auto work = sum[OutputElements];

    const uint32_t blocks = GetBlockNum();
    uint32_t tile = GetBlockIdx();
    if (tile >= Tiles) {
        return;
    }
    LoadTile(inputs, input, tile);
    for (; tile < Tiles; tile += blocks) {
        if (tile + blocks < Tiles) {
            LoadTile(inputs, input, tile + blocks);
        }
        auto local = inputs.DeQue<bfloat16_t>();
        auto coefficients = local.ReinterpretCast<float>()[CoefficientsOffset];
        auto out = outputs.AllocTensor<bfloat16_t>();
        Cast(x, local, RoundMode::CAST_NONE, InputElements);
        PipeBarrier<PIPE_V>();
        CausalConv4SiluBf16::Apply<TileRows, TileColumns>(out, x, coefficients, sum, work);
        inputs.FreeTensor(local);
        outputs.EnQue(out);

        const uint32_t row = (tile / Stripes) * TileRows;
        const uint32_t column = (tile % Stripes) * TileColumns;
        out = outputs.DeQue<bfloat16_t>();
        DataCopy(outputGm[row * Channels + column], out,
                 DataCopyParams{TileRows, CopyBlocks, 0, GapBlocks});
        outputs.FreeTensor(out);
    }
}
