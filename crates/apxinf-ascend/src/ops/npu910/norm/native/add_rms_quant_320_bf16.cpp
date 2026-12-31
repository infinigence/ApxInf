// Fused 320-row BF16 residual add, weighted RMSNorm and per-token dynamic INT8
// quantization. The normalized BF16 output is written only when the caller
// passes a non-null destination; the INT8 codes and per-row F32 scales match
// the standalone apxinf_dynamic_quant_2048_bf16_910b kernel exactly.

#include "kernel_operator.h"

using namespace AscendC;

namespace {
constexpr uint32_t Rows = 320;
constexpr uint32_t Width = 2048;
constexpr uint32_t TileRows = 4;
constexpr uint32_t Tiles = Rows / TileRows;
constexpr uint32_t Elements = TileRows * Width;
constexpr uint32_t Lanes = 64;
constexpr uint32_t PartialsPerRow = Width / Lanes;
constexpr uint32_t FloatBlock = 8;
constexpr uint32_t MaxTilesPerBlock = 3;
constexpr uint32_t MaxRowsPerBlock = MaxTilesPerBlock * TileRows;
static_assert(Rows % TileRows == 0 && Width % Lanes == 0);
static_assert(PartialsPerRow <= 64 && PartialsPerRow % FloatBlock == 0);
static_assert(Elements / Lanes <= 255);
static_assert(Tiles >= MaxTilesPerBlock * 8);

__aicore__ inline void LoadTile(
    TQue<QuePosition::VECIN, 2>& queue, const GlobalTensor<bfloat16_t>& residual,
    const GlobalTensor<bfloat16_t>& update, uint32_t offset)
{
    auto tile = queue.AllocTensor<bfloat16_t>();
    DataCopy(tile, residual[offset], Elements);
    DataCopy(tile[Elements], update[offset], Elements);
    queue.EnQue(tile);
}
} // namespace

extern "C" __global__ __aicore__ void apxinf_add_rms_quant_320_bf16_910b(
    GM_ADDR residual, GM_ADDR update, GM_ADDR weight, GM_ADDR hidden,
    GM_ADDR normalized, GM_ADDR codes, GM_ADDR scales, float eps)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const uint32_t begin = GetBlockIdx() * Tiles / GetBlockNum();
    const uint32_t end = (GetBlockIdx() + 1) * Tiles / GetBlockNum();
    if (begin == end) return;
    const uint32_t localRows = (end - begin) * TileRows;

    GlobalTensor<bfloat16_t> residualGm, updateGm, hiddenGm, normalizedGm;
    GlobalTensor<float> weightGm, scalesGm;
    GlobalTensor<int8_t> codesGm;
    residualGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(residual));
    updateGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(update));
    hiddenGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(hidden));
    normalizedGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(normalized));
    weightGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(weight));
    codesGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(codes));
    scalesGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(scales));
    const bool writeNormalized = normalized != nullptr;

    TPipe pipe;
    TQue<QuePosition::VECIN, 2> inputs;
    TQue<QuePosition::VECIN, 1> weights;
    TQue<QuePosition::VECOUT, 1> hiddenOut;
    TQue<QuePosition::VECOUT, 1> normOut;
    TQue<QuePosition::VECOUT, 1> codeOut;
    TQue<QuePosition::VECOUT, 1> scaleQueue;
    TBuf<TPosition::VECCALC> scratch, scaleTileBuffer, offsetBuffer;
    pipe.InitBuffer(inputs, 2, 2 * Elements * sizeof(bfloat16_t));
    pipe.InitBuffer(weights, 1, Width * sizeof(float));
    pipe.InitBuffer(hiddenOut, 1, Elements * sizeof(bfloat16_t));
    pipe.InitBuffer(normOut, 1, Elements * sizeof(bfloat16_t));
    pipe.InitBuffer(codeOut, 1, Elements * sizeof(int8_t));
    pipe.InitBuffer(scaleQueue, 1, (MaxRowsPerBlock * sizeof(float) + 31) / 32 * 32);
    pipe.InitBuffer(scaleTileBuffer, MaxTilesPerBlock * 32);
    pipe.InitBuffer(offsetBuffer, (MaxRowsPerBlock * sizeof(uint32_t) + 31) / 32 * 32);
    pipe.InitBuffer(scratch,
                    (2 * Elements + TileRows * PartialsPerRow + 3 * FloatBlock + Lanes)
                        * sizeof(float));
    auto data = scratch.Get<float>();
    auto work = data[Elements];
    auto partials = work[Elements];
    auto stats = partials[TileRows * PartialsPerRow];
    auto limit = stats[FloatBlock];
    auto factors = limit[FloatBlock];
    auto broadcast = factors[FloatBlock];
    auto scaleTiles = scaleTileBuffer.Get<float>();
    auto scaleOffsets = offsetBuffer.Get<uint32_t>();

    for (uint32_t i = 0; i < localRows; ++i) {
        scaleOffsets.SetValue(i, (i / TileRows * 8 + i % TileRows) * sizeof(float));
    }
    auto scalarReady = pipe.FetchEventID(HardEvent::S_V);
    SetFlag<HardEvent::S_V>(scalarReady);
    WaitFlag<HardEvent::S_V>(scalarReady);
    Duplicate(limit, 127.0f, FloatBlock);

    auto gamma = weights.AllocTensor<float>();
    DataCopy(gamma, weightGm, Width);
    weights.EnQue(gamma);
    LoadTile(inputs, residualGm, updateGm, begin * Elements);
    gamma = weights.DeQue<float>();

    for (uint32_t tile = begin; tile < end; ++tile) {
        if (tile + 1 < end) {
            LoadTile(inputs, residualGm, updateGm, (tile + 1) * Elements);
        }
        auto input = inputs.DeQue<bfloat16_t>();
        Cast(data, input, RoundMode::CAST_NONE, Elements);
        Cast(work, input[Elements], RoundMode::CAST_NONE, Elements);
        inputs.FreeTensor(input);
        PipeBarrier<PIPE_V>();
        Add(data, data, work, Elements);
        PipeBarrier<PIPE_V>();

        // Normalize the same BF16 residual that feeds the next residual add.
        auto sum = hiddenOut.AllocTensor<bfloat16_t>();
        Cast(sum, data, RoundMode::CAST_RINT, Elements);
        PipeBarrier<PIPE_V>();
        Cast(data, sum, RoundMode::CAST_NONE, Elements);
        hiddenOut.EnQue(sum);
        sum = hiddenOut.DeQue<bfloat16_t>();
        DataCopy(hiddenGm[tile * Elements], sum, Elements);
        hiddenOut.FreeTensor(sum);
        PipeBarrier<PIPE_V>();

        Mul(work, data, data, Elements);
        PipeBarrier<PIPE_V>();
        WholeReduceSum(partials, work, Lanes, Elements / Lanes, 1, 1, Lanes / FloatBlock);
        PipeBarrier<PIPE_V>();
        WholeReduceSum(stats, partials, PartialsPerRow, TileRows, 1, 1,
                       PartialsPerRow / FloatBlock);
        PipeBarrier<PIPE_V>();
        Muls(stats, stats, 1.0f / Width, TileRows);
        PipeBarrier<PIPE_V>();
        Adds(stats, stats, eps, TileRows);
        PipeBarrier<PIPE_V>();
        Rsqrt(stats, stats, TileRows);
        PipeBarrier<PIPE_V>();
        Brcb(broadcast, stats, 1, {1, FloatBlock});
        PipeBarrier<PIPE_V>();

        for (uint32_t row = 0; row < TileRows; ++row) {
            auto values = data[row * Width];
            Mul(values, values, broadcast[row * FloatBlock], Lanes, PartialsPerRow,
                {1, 1, 0, FloatBlock, FloatBlock, 0});
        }
        PipeBarrier<PIPE_V>();
        for (uint32_t row = 0; row < TileRows; ++row) {
            auto values = data[row * Width];
            Mul(values, values, gamma, Width);
        }
        PipeBarrier<PIPE_V>();
        auto output = normOut.AllocTensor<bfloat16_t>();
        Cast(output, data, RoundMode::CAST_RINT, Elements);
        PipeBarrier<PIPE_V>();
        // DynamicQuant consumes the BF16-rounded normalization.
        Cast(data, output, RoundMode::CAST_NONE, Elements);
        normOut.EnQue(output);
        output = normOut.DeQue<bfloat16_t>();
        if (writeNormalized) {
            DataCopy(normalizedGm[tile * Elements], output, Elements);
        }
        normOut.FreeTensor(output);
        PipeBarrier<PIPE_V>();

        Abs(work, data, Elements);
        PipeBarrier<PIPE_V>();
        WholeReduceMax(partials, work, Lanes, Elements / Lanes, 1, 1, 8,
                       ReduceOrder::ORDER_ONLY_VALUE);
        PipeBarrier<PIPE_V>();
        WholeReduceMax(stats, partials, PartialsPerRow, TileRows, 1, 1,
                       PartialsPerRow / FloatBlock, ReduceOrder::ORDER_ONLY_VALUE);
        PipeBarrier<PIPE_V>();
        Adds(stats, stats, 1e-30f, TileRows);
        PipeBarrier<PIPE_V>();
        Muls(scaleTiles[(tile - begin) * FloatBlock], stats, 1.0f / 127.0f, TileRows);
        Div(factors, limit, stats, TileRows);
        PipeBarrier<PIPE_V>();
        Brcb(broadcast, factors, 1, {1, FloatBlock});
        PipeBarrier<PIPE_V>();
        for (uint32_t row = 0; row < TileRows; ++row) {
            auto values = data[row * Width];
            Mul(values, values, broadcast[row * FloatBlock], Lanes, PartialsPerRow,
                {1, 1, 0, FloatBlock, FloatBlock, 0});
        }
        PipeBarrier<PIPE_V>();
        auto quantized = codeOut.AllocTensor<int8_t>();
        auto integers = work.ReinterpretCast<int16_t>();
        auto halves = data.ReinterpretCast<half>();
        Cast(integers, data, RoundMode::CAST_RINT, Elements);
        PipeBarrier<PIPE_V>();
        Cast(halves, integers, RoundMode::CAST_ROUND, Elements);
        PipeBarrier<PIPE_V>();
        Cast(quantized, halves, RoundMode::CAST_TRUNC, Elements);
        codeOut.EnQue(quantized);
        quantized = codeOut.DeQue<int8_t>();
        DataCopy(codesGm[tile * Elements], quantized, Elements);
        codeOut.FreeTensor(quantized);
        PipeBarrier<PIPE_V>();
    }
    weights.FreeTensor(gamma);

    auto localScales = scaleQueue.AllocTensor<float>();
    PipeBarrier<PIPE_V>();
    Gather(localScales, scaleTiles, scaleOffsets, 0, localRows);
    scaleQueue.EnQue(localScales);
    auto scaleOut = scaleQueue.DeQue<float>();
    DataCopyPad(scalesGm[begin * TileRows], scaleOut,
                DataCopyExtParams{1, localRows * uint32_t{sizeof(float)}, 0, 0, 0});
    scaleQueue.FreeTensor(scaleOut);
}
