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

extern "C" __global__ __aicore__ void apxinf_add_rms_320_bf16_910b(
    GM_ADDR residual, GM_ADDR update, GM_ADDR weight, GM_ADDR hidden,
    GM_ADDR normalized, float eps)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const uint32_t begin = GetBlockIdx() * Tiles / GetBlockNum();
    const uint32_t end = (GetBlockIdx() + 1) * Tiles / GetBlockNum();
    if (begin == end) return;

    GlobalTensor<bfloat16_t> residualGm, updateGm, hiddenGm, normalizedGm;
    GlobalTensor<float> weightGm;
    residualGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(residual));
    updateGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(update));
    hiddenGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(hidden));
    normalizedGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(normalized));
    weightGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(weight));

    TPipe pipe;
    TQue<QuePosition::VECIN, 2> inputs;
    TQue<QuePosition::VECIN, 1> weights;
    TQue<QuePosition::VECOUT, 1> hiddenOut;
    TQue<QuePosition::VECOUT, 2> normOut;
    TBuf<TPosition::VECCALC> scratch;
    pipe.InitBuffer(inputs, 2, 2 * Elements * sizeof(bfloat16_t));
    pipe.InitBuffer(weights, 1, Width * sizeof(float));
    pipe.InitBuffer(hiddenOut, 1, Elements * sizeof(bfloat16_t));
    pipe.InitBuffer(normOut, 2, Elements * sizeof(bfloat16_t));
    pipe.InitBuffer(scratch, (2 * Elements + TileRows * PartialsPerRow + FloatBlock + Lanes)
                                 * sizeof(float));
    auto data = scratch.Get<float>();
    auto work = data[Elements];
    auto partials = work[Elements];
    auto stats = partials[TileRows * PartialsPerRow];
    auto broadcast = stats[FloatBlock];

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
        normOut.EnQue(output);
        output = normOut.DeQue<bfloat16_t>();
        DataCopy(normalizedGm[tile * Elements], output, Elements);
        normOut.FreeTensor(output);
    }
    weights.FreeTensor(gamma);
}
