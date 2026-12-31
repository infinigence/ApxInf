#include "kernel_operator.h"

using namespace AscendC;
#include "geglu_dynamic_quant.h"
#include "language_geglu_layout.h"

namespace {
// Reduce all column maxima for one Vector block's adjacent rows.
__aicore__ inline void LoadGegluRowMultipliers(
    GM_ADDR partial, uint32_t first, const LocalTensor<float>& multiplier,
    const LocalTensor<float>& numerator, const LocalTensor<bfloat16_t>& rounded,
    TQue<QuePosition::VECIN, 1>& queue) {
    using namespace LanguageGegluLayout;
    constexpr int tiles = GEGLU_QUANT_COLS / PartialColumns;
    static_assert((tiles & (tiles - 1)) == 0);
    constexpr uint32_t width = RowsPerQuantBlock;
    GlobalTensor<float> src;
    src.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(partial));
    auto local = queue.AllocTensor<float>();
    DataCopy(local, src[first * tiles], tiles * width);
    queue.EnQue(local);
    local = queue.DeQue<float>();
    for (uint32_t count = tiles / 2 * width; count >= width; count /= 2) {
        Max(local, local, local[count], count);
    }
    Cast(rounded, local, RoundMode::CAST_RINT, width);
    Cast(multiplier, rounded, RoundMode::CAST_NONE, width);
    queue.FreeTensor(local);
    Div(multiplier, numerator, multiplier, 8, width / 8, {1, 1, 1, 1, 0, 1});
    auto event = GetTPipePtr()->FetchEventID(HardEvent::V_S);
    SetFlag<HardEvent::V_S>(event);
    WaitFlag<HardEvent::V_S>(event);
}

__aicore__ inline void QuantizeRoundedRows(
    GM_ADDR x, GM_ADDR codes, GM_ADDR scales, uint32_t rows, GM_ADDR partial) {
    constexpr uint32_t cols = GEGLU_QUANT_COLS;
    // Partial maxima give the row scale before reading any activations.
    // Quantize one half-row while MTE2 fetches the next chunk.
    constexpr uint32_t chunk = cols / 2;
    constexpr uint32_t rowsPerBlock = LanguageGegluLayout::RowsPerQuantBlock;
    constexpr uint32_t tiles = cols / LanguageGegluLayout::PartialColumns;
    const uint32_t first = GetBlockIdx() * rowsPerBlock;
    if (first >= rows) return;
    const uint32_t count = rows - first < rowsPerBlock ? rows - first : rowsPerBlock;

    TPipe pipe;
    TQue<QuePosition::VECIN, 2> inputQueue;
    TQue<QuePosition::VECIN, 1> maxQueue;
    TQue<QuePosition::VECOUT, 2> codeQueue;
    TQue<QuePosition::VECOUT, 1> scaleQueue;
    TBuf<TPosition::VECCALC> values, castBuffer, stats;
    pipe.InitBuffer(inputQueue, 2, chunk * sizeof(bfloat16_t));
    pipe.InitBuffer(maxQueue, 1, tiles * rowsPerBlock * sizeof(float));
    pipe.InitBuffer(codeQueue, 2, cols * sizeof(int8_t));
    pipe.InitBuffer(scaleQueue, 1, rowsPerBlock * sizeof(float));
    pipe.InitBuffer(values, chunk * sizeof(float));
    pipe.InitBuffer(castBuffer, chunk * sizeof(half) + 256);
    pipe.InitBuffer(stats, (rowsPerBlock + 8) * sizeof(float));

    GlobalTensor<bfloat16_t> input;
    GlobalTensor<int8_t> output;
    GlobalTensor<float> rowScales;
    input.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(x) + first * cols);
    output.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(codes) + first * cols);
    rowScales.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(scales) + first);
    const auto f = values.Get<float>();
    // Reuse the FP32 tile for the initial BF16 row maxima.
    const auto roundedMaxima = f.ReinterpretCast<bfloat16_t>();
    const auto halves = castBuffer.Get<half>();
    const auto multiplier = stats.Get<float>();
    const auto numerator = multiplier[rowsPerBlock];
    auto localScales = scaleQueue.AllocTensor<float>();
    Duplicate(numerator, 127.0f, 8);
    LoadGegluRowMultipliers(partial, first, multiplier, numerator,
                            roundedMaxima, maxQueue);

    auto in = inputQueue.AllocTensor<bfloat16_t>();
    DataCopy(in, input, chunk);
    inputQueue.EnQue(in);
    for (uint32_t row = 0; row < count; ++row) {
        const float scale = multiplier.GetValue(row);
        localScales.SetValue(row, 1.0f / scale);
        auto quantized = codeQueue.AllocTensor<int8_t>();
        for (uint32_t col = 0; col < cols; col += chunk) {
            const uint32_t next = row * cols + col + chunk;
            if (next < count * cols) {
                auto ahead = inputQueue.AllocTensor<bfloat16_t>();
                DataCopy(ahead, input[next], chunk);
                inputQueue.EnQue(ahead);
            }
            in = inputQueue.DeQue<bfloat16_t>();
            Cast(f, in, RoundMode::CAST_NONE, chunk);
            inputQueue.FreeTensor(in);
            Muls(f, f, scale, chunk);
            // INT8 rounding thresholds are even FP16 encodings. Round-to-odd
            // preserves the FP32 rounding decision at the final INT8 cast.
            Cast(halves, f, RoundMode::CAST_ODD, chunk);
            Cast(quantized[col], halves, RoundMode::CAST_RINT, chunk);
        }
        codeQueue.EnQue(quantized);
        auto out = codeQueue.DeQue<int8_t>();
        DataCopy(output[row * cols], out, cols);
        codeQueue.FreeTensor(out);
    }
    const auto event = pipe.FetchEventID(HardEvent::S_MTE3);
    SetFlag<HardEvent::S_MTE3>(event);
    WaitFlag<HardEvent::S_MTE3>(event);
    scaleQueue.EnQue(localScales);
    auto out = scaleQueue.DeQue<float>();
    DataCopyPad(rowScales, out, DataCopyExtParams{1, count * uint32_t{sizeof(float)}, 0, 0, 0});
    scaleQueue.FreeTensor(out);
}
} // namespace

extern "C" __global__ __aicore__ void pi05_quantize_rounded_geglu(
    GM_ADDR x, GM_ADDR codes, GM_ADDR scales, uint32_t rows, GM_ADDR partial) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    QuantizeRoundedRows(x, codes, scales, rows, partial);
}
