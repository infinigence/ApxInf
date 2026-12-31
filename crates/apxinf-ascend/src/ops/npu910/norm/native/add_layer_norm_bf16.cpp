#include "kernel_operator.h"

using namespace AscendC;

namespace {
constexpr uint32_t Rows = 868;
constexpr uint32_t Width = 1024;
constexpr uint32_t TileRows = 4;
constexpr uint32_t Tiles = Rows / TileRows;
constexpr uint32_t Elements = TileRows * Width;
constexpr uint32_t Lanes = 64;
constexpr uint32_t FloatBlock = 8;
constexpr uint32_t PartialsPerRow = Width / Lanes;
// Shift the second FP32 tile by one 256-byte vector to stagger UB bank access.
constexpr uint32_t TileStride = Elements + Lanes;
constexpr uint32_t PartialBlock = TileRows * PartialsPerRow;
constexpr uint32_t TileStats = PartialBlock + FloatBlock + Lanes;

__aicore__ inline void LoadTiles(
    TQue<QuePosition::VECIN, 2>& queue, const GlobalTensor<bfloat16_t>& residual,
    const GlobalTensor<bfloat16_t>& update, uint32_t tile, uint32_t count)
{
    auto tileData = queue.AllocTensor<bfloat16_t>();
    for (uint32_t i = 0; i < count; ++i) {
        const uint32_t offset = (tile + i) * Elements;
        DataCopy(tileData[i * 2 * Elements], residual[offset], Elements);
        DataCopy(tileData[i * 2 * Elements + Elements], update[offset], Elements);
    }
    queue.EnQue(tileData);
}

// Two independent tiles share every dependent vector barrier. Each tile keeps
// the retained per-element operation order and BF16 rounding points.
template <uint32_t Count>
__aicore__ inline void Process(
    const LocalTensor<bfloat16_t>& source,
    TQue<QuePosition::VECOUT, 1>& hiddenOut, TQue<QuePosition::VECOUT, 1>& normOut,
    const LocalTensor<float>& values0, const LocalTensor<float>& values1,
    const LocalTensor<float>& work0, const LocalTensor<float>& work1,
    const LocalTensor<float>& affine,
    const LocalTensor<float>& partials0, const LocalTensor<float>& partials1,
    const LocalTensor<float>& stats0, const LocalTensor<float>& stats1,
    const LocalTensor<float>& broadcast0, const LocalTensor<float>& broadcast1,
    const GlobalTensor<bfloat16_t>& hiddenGm,
    const GlobalTensor<bfloat16_t>& normalizedGm, uint32_t firstTile, float eps)
{
    LocalTensor<float> values[2] = {values0, values1};
    LocalTensor<float> work[2] = {work0, work1};
    LocalTensor<float> partials[2] = {partials0, partials1};
    LocalTensor<float> stats[2] = {stats0, stats1};
    LocalTensor<float> broadcast[2] = {broadcast0, broadcast1};

    for (uint32_t i = 0; i < Count; ++i) {
        Cast(values[i], source[i * 2 * Elements], RoundMode::CAST_NONE, Elements);
        Cast(work[i], source[i * 2 * Elements + Elements], RoundMode::CAST_NONE, Elements);
    }
    PipeBarrier<PIPE_V>();
    for (uint32_t i = 0; i < Count; ++i) {
        Add(values[i], values[i], work[i], Elements);
    }
    PipeBarrier<PIPE_V>();

    // The residual consumer and LayerNorm see the same BF16 sum.
    auto hidden = hiddenOut.AllocTensor<bfloat16_t>();
    for (uint32_t i = 0; i < Count; ++i) {
        Cast(hidden[i * Elements], values[i], RoundMode::CAST_RINT, Elements);
    }
    PipeBarrier<PIPE_V>();
    for (uint32_t i = 0; i < Count; ++i) {
        Cast(values[i], hidden[i * Elements], RoundMode::CAST_NONE, Elements);
    }
    hiddenOut.EnQue(hidden);
    hidden = hiddenOut.DeQue<bfloat16_t>();
    for (uint32_t i = 0; i < Count; ++i) {
        DataCopy(hiddenGm[(firstTile + i) * Elements], hidden[i * Elements], Elements);
    }
    hiddenOut.FreeTensor(hidden);
    PipeBarrier<PIPE_V>();

    for (uint32_t i = 0; i < Count; ++i) {
        WholeReduceSum(partials[i], values[i], Lanes, Elements / Lanes, 1, 1,
                       Lanes / FloatBlock);
    }
    PipeBarrier<PIPE_V>();
    for (uint32_t i = 0; i < Count; ++i) {
        WholeReduceSum(stats[i], partials[i], PartialsPerRow, TileRows, 1, 1,
                       PartialsPerRow / FloatBlock);
    }
    PipeBarrier<PIPE_V>();
    for (uint32_t i = 0; i < Count; ++i) {
        Muls(stats[i], stats[i], 1.0f / Width, TileRows);
    }
    PipeBarrier<PIPE_V>();
    for (uint32_t i = 0; i < Count; ++i) {
        Brcb(broadcast[i], stats[i], 1, {1, FloatBlock});
    }
    PipeBarrier<PIPE_V>();
    const BinaryRepeatParams rowScalar{1, 1, 0, FloatBlock, FloatBlock, 0};
    for (uint32_t i = 0; i < Count; ++i) {
        for (uint32_t row = 0; row < TileRows; ++row) {
            auto x = values[i][row * Width];
            Sub(x, x, broadcast[i][row * FloatBlock], Lanes, PartialsPerRow, rowScalar);
        }
    }
    PipeBarrier<PIPE_V>();

    for (uint32_t i = 0; i < Count; ++i) {
        Mul(work[i], values[i], values[i], Elements);
    }
    PipeBarrier<PIPE_V>();
    for (uint32_t i = 0; i < Count; ++i) {
        WholeReduceSum(partials[i], work[i], Lanes, Elements / Lanes, 1, 1,
                       Lanes / FloatBlock);
    }
    PipeBarrier<PIPE_V>();
    for (uint32_t i = 0; i < Count; ++i) {
        WholeReduceSum(stats[i], partials[i], PartialsPerRow, TileRows, 1, 1,
                       PartialsPerRow / FloatBlock);
    }
    PipeBarrier<PIPE_V>();
    for (uint32_t i = 0; i < Count; ++i) {
        Muls(stats[i], stats[i], 1.0f / Width, TileRows);
    }
    PipeBarrier<PIPE_V>();
    for (uint32_t i = 0; i < Count; ++i) {
        Adds(stats[i], stats[i], eps, TileRows);
    }
    PipeBarrier<PIPE_V>();
    for (uint32_t i = 0; i < Count; ++i) {
        Rsqrt(stats[i], stats[i], TileRows);
    }
    PipeBarrier<PIPE_V>();
    for (uint32_t i = 0; i < Count; ++i) {
        Brcb(broadcast[i], stats[i], 1, {1, FloatBlock});
    }
    PipeBarrier<PIPE_V>();
    for (uint32_t i = 0; i < Count; ++i) {
        for (uint32_t row = 0; row < TileRows; ++row) {
            auto x = values[i][row * Width];
            Mul(x, x, broadcast[i][row * FloatBlock], Lanes, PartialsPerRow, rowScalar);
        }
    }
    PipeBarrier<PIPE_V>();
    for (uint32_t i = 0; i < Count; ++i) {
        for (uint32_t row = 0; row < TileRows; ++row) {
            auto x = values[i][row * Width];
            Mul(x, x, affine, Width);
        }
    }
    PipeBarrier<PIPE_V>();
    for (uint32_t i = 0; i < Count; ++i) {
        for (uint32_t row = 0; row < TileRows; ++row) {
            auto x = values[i][row * Width];
            Add(x, x, affine[Width], Width);
        }
    }
    PipeBarrier<PIPE_V>();
    auto output = normOut.AllocTensor<bfloat16_t>();
    for (uint32_t i = 0; i < Count; ++i) {
        Cast(output[i * Elements], values[i], RoundMode::CAST_RINT, Elements);
    }
    normOut.EnQue(output);
    output = normOut.DeQue<bfloat16_t>();
    for (uint32_t i = 0; i < Count; ++i) {
        DataCopy(normalizedGm[(firstTile + i) * Elements], output[i * Elements], Elements);
    }
    normOut.FreeTensor(output);
}
} // namespace

extern "C" __global__ __aicore__ void apxinf_add_layer_norm_bf16_910b(
    GM_ADDR residual, GM_ADDR update, GM_ADDR weight, GM_ADDR bias, GM_ADDR hidden,
    GM_ADDR normalized, float eps)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const uint32_t begin = GetBlockIdx() * Tiles / GetBlockNum();
    const uint32_t end = (GetBlockIdx() + 1) * Tiles / GetBlockNum();
    if (begin == end) return;

    GlobalTensor<bfloat16_t> residualGm, updateGm, weightGm, biasGm, hiddenGm, normalizedGm;
    residualGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(residual));
    updateGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(update));
    weightGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(weight));
    biasGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(bias));
    hiddenGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(hidden));
    normalizedGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(normalized));

    TPipe pipe;
    TQue<QuePosition::VECIN, 2> inputs;
    TQue<QuePosition::VECIN, 1> affineInput;
    TQue<QuePosition::VECOUT, 1> hiddenOut, normOut;
    TBuf<TPosition::VECCALC> scratch;
    pipe.InitBuffer(inputs, 2, 4 * Elements * sizeof(bfloat16_t));
    pipe.InitBuffer(affineInput, 1, 2 * Width * sizeof(bfloat16_t));
    pipe.InitBuffer(hiddenOut, 1, 2 * Elements * sizeof(bfloat16_t));
    pipe.InitBuffer(normOut, 1, 2 * Elements * sizeof(bfloat16_t));
    pipe.InitBuffer(scratch, (2 * TileStride + 2 * Elements + 2 * Width + 2 * TileStats)
                                 * sizeof(float));
    auto values0 = scratch.Get<float>();
    auto values1 = values0[TileStride];
    auto work0 = values1[TileStride];
    auto work1 = work0[Elements];
    auto affine = work1[Elements];
    auto partials0 = affine[2 * Width];
    auto partials1 = partials0[PartialBlock];
    auto stats0 = partials1[PartialBlock];
    auto stats1 = stats0[FloatBlock];
    auto broadcast0 = stats1[FloatBlock];
    auto broadcast1 = broadcast0[Lanes];

    auto packedAffine = affineInput.AllocTensor<bfloat16_t>();
    DataCopy(packedAffine, weightGm, Width);
    DataCopy(packedAffine[Width], biasGm, Width);
    affineInput.EnQue(packedAffine);
    LoadTiles(inputs, residualGm, updateGm, begin, begin + 1 < end ? 2 : 1);
    packedAffine = affineInput.DeQue<bfloat16_t>();
    Cast(affine, packedAffine, RoundMode::CAST_NONE, 2 * Width);
    affineInput.FreeTensor(packedAffine);

    uint32_t tile = begin;
    while (tile < end) {
        const uint32_t count = tile + 1 < end ? 2 : 1;
        const uint32_t next = tile + count;
        if (next < end) {
            LoadTiles(inputs, residualGm, updateGm, next, next + 1 < end ? 2 : 1);
        }
        auto source = inputs.DeQue<bfloat16_t>();
        if (count == 2) {
            Process<2>(source, hiddenOut, normOut, values0, values1, work0, work1, affine,
                       partials0, partials1, stats0, stats1, broadcast0, broadcast1,
                       hiddenGm, normalizedGm, tile, eps);
        } else {
            Process<1>(source, hiddenOut, normOut, values0, values1, work0, work1, affine,
                       partials0, partials1, stats0, stats1, broadcast0, broadcast1,
                       hiddenGm, normalizedGm, tile, eps);
        }
        inputs.FreeTensor(source);
        tile = next;
    }
}
