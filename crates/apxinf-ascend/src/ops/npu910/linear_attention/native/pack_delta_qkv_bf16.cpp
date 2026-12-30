#include "delta_projection_convolution.h"
#if defined(__DAV_C220_CUBE__)
#include "catlass/arch/arch.hpp"
#include "catlass/gemm/dispatch_policy.hpp"
#include "catlass/gemm/block/block_mmad.hpp"
#endif

using namespace AscendC;

namespace {
constexpr uint32_t Tokens = 528;
constexpr uint32_t Rows = 48;
constexpr uint32_t Heads = 16;
constexpr uint32_t Width = 128;
constexpr uint32_t Planes = 3;
constexpr uint32_t Groups = Tokens / Rows * Heads;
constexpr uint32_t Elements = Rows * Width;
constexpr uint32_t HistoryRows = 3;
constexpr uint32_t Taps = 4;
constexpr uint32_t VectorLanes = 64;
constexpr uint32_t FloatLanesPerBlock = 8;
constexpr uint16_t RowBlocks = Width / FloatLanesPerBlock;
constexpr uint16_t HalfRowBlocks = VectorLanes / FloatLanesPerBlock;

struct Inputs {
    GlobalTensor<bfloat16_t> qkv;
    GlobalTensor<float> beta, boundary, expCumulative;
    GlobalTensor<float> taps[Taps];
};

template <bool Convolve>
__aicore__ inline void LoadTile(TQue<QuePosition::VECIN, 2>& queue,
                               const Inputs& source, uint32_t tile)
{
    const uint32_t group = tile / Planes;
    const uint32_t plane = tile % Planes;
    const uint32_t first = group / Heads * Rows;
    const uint32_t head = group % Heads;
    const uint32_t column = (plane * Heads + head) * Width;
    const uint32_t offset = first * Planes * Heads * Width + column;
    // For padded input, this offset starts at the first history row.
    constexpr uint16_t inputRows = Rows + (Convolve ? HistoryRows : 0);
    constexpr uint16_t copyBlocks = Width * sizeof(bfloat16_t) / 32;
    constexpr uint16_t gapBlocks = (Planes * Heads - 1) * copyBlocks;
    auto local = queue.AllocTensor<bfloat16_t>();
    DataCopy(local, source.qkv[offset], DataCopyParams{inputRows, copyBlocks, gapBlocks, 0});
    auto factors = local[inputRows * Width].ReinterpretCast<float>();
    const uint32_t rowOffset = group * Rows;
    if (plane != 0) {
        DataCopy(factors, source.beta[rowOffset], Rows);
    }
    if (plane != 2) {
        DataCopy(factors[Rows], source.expCumulative[rowOffset], Rows);
    }
    if (plane == 1) {
        DataCopy(factors[2 * Rows], source.boundary[rowOffset], Rows);
    }
    if constexpr (Convolve) {
        for (uint32_t tap = 0; tap < Taps; ++tap) {
            DataCopy(factors[3 * Rows + tap * Width], source.taps[tap][column], Width);
        }
    }
    queue.EnQue(local);
}

__aicore__ inline void ScaleRows(LocalTensor<float> out, LocalTensor<float> data,
                                LocalTensor<float> factor, LocalTensor<float> broadcast)
{
    Brcb(broadcast, factor, Rows / FloatLanesPerBlock, {1, FloatLanesPerBlock});
    PipeBarrier<PIPE_V>();
    const BinaryRepeatParams scaleRow{1, 1, 0, RowBlocks, RowBlocks, 1};
    Mul(out, data, broadcast, VectorLanes, Rows, scaleRow);
    Mul(out[VectorLanes], data[VectorLanes], broadcast, VectorLanes, Rows, scaleRow);
}

__aicore__ inline void StoreTile(TQue<QuePosition::VECOUT, 2>& queue, LocalTensor<float> local,
                                const GlobalTensor<float>& target, uint32_t offset)
{
    queue.EnQue(local);
    local = queue.DeQue<float>();
    DataCopy(target[offset], local, Elements);
    queue.FreeTensor(local);
}

__aicore__ inline void Normalize(LocalTensor<float> data, LocalTensor<float> work,
                                LocalTensor<float> halfSums, LocalTensor<float> stats,
                                LocalTensor<float> broadcast, LocalTensor<bfloat16_t> rounded,
                                float eps)
{
    // Match each observable BF16 boundary of the separate normalization.
    Mul(work, data, data, Elements);
    PipeBarrier<PIPE_V>();
    Cast(rounded, work, RoundMode::CAST_RINT, Elements);
    PipeBarrier<PIPE_V>();
    Cast(work, rounded, RoundMode::CAST_NONE, Elements);
    PipeBarrier<PIPE_V>();
    Add(halfSums, work, work[VectorLanes], VectorLanes, Rows,
        {1, 1, 1, HalfRowBlocks, RowBlocks, RowBlocks});
    PipeBarrier<PIPE_V>();
    WholeReduceSum(stats, halfSums, VectorLanes, Rows, 1, 1, HalfRowBlocks);
    PipeBarrier<PIPE_V>();
    Cast(rounded, stats, RoundMode::CAST_RINT, Rows);
    PipeBarrier<PIPE_V>();
    Cast(stats, rounded, RoundMode::CAST_NONE, Rows);
    PipeBarrier<PIPE_V>();
    Adds(stats, stats, eps, Rows);
    PipeBarrier<PIPE_V>();
    Cast(rounded, stats, RoundMode::CAST_RINT, Rows);
    PipeBarrier<PIPE_V>();
    Cast(stats, rounded, RoundMode::CAST_NONE, Rows);
    PipeBarrier<PIPE_V>();
    Rsqrt(stats, stats, Rows);
    PipeBarrier<PIPE_V>();
    Cast(rounded, stats, RoundMode::CAST_RINT, Rows);
    PipeBarrier<PIPE_V>();
    Cast(stats, rounded, RoundMode::CAST_NONE, Rows);
    PipeBarrier<PIPE_V>();
    ScaleRows(data, data, stats, broadcast);
    PipeBarrier<PIPE_V>();
    Cast(rounded, data, RoundMode::CAST_RINT, Elements);
    PipeBarrier<PIPE_V>();
}
template <bool Convolve>
__aicore__ inline void Pack(
    GM_ADDR qkv, GM_ADDR beta, GM_ADDR cumulative, GM_ADDR expCumulative, GM_ADDR outgoingDecay,
    GM_ADDR gramInput, GM_ADDR key, GM_ADDR weightedValue,
    GM_ADDR expWeightedKey, GM_ADDR incomingQuery, GM_ADDR outgoingKey,
    GM_ADDR tap0, GM_ADDR tap1, GM_ADDR tap2, GM_ADDR tap3, float eps, float queryScale)
{
    Inputs source;
    source.qkv.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(qkv));
    source.beta.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(beta));
    const bool precomputedBoundary = outgoingDecay != nullptr;
    source.boundary.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(
        precomputedBoundary ? outgoingDecay : cumulative));
    source.expCumulative.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(expCumulative));
    if constexpr (Convolve) {
        source.taps[0].SetGlobalBuffer(reinterpret_cast<__gm__ float*>(tap0));
        source.taps[1].SetGlobalBuffer(reinterpret_cast<__gm__ float*>(tap1));
        source.taps[2].SetGlobalBuffer(reinterpret_cast<__gm__ float*>(tap2));
        source.taps[3].SetGlobalBuffer(reinterpret_cast<__gm__ float*>(tap3));
    }
    GlobalTensor<float> gramInputGm, keyGm, weightedValueGm;
    GlobalTensor<float> expWeightedKeyGm, incomingQueryGm, outgoingKeyGm;
    gramInputGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(gramInput));
    keyGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(key));
    weightedValueGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(weightedValue));
    expWeightedKeyGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(expWeightedKey));
    incomingQueryGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(incomingQuery));
    outgoingKeyGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(outgoingKey));

    const uint32_t first = GetBlockIdx();
    // Launched as a 20-block MIX task, exposing 40 Vector blocks.
    const uint32_t stride = 40;
    if (first >= Planes * Groups) return;

    TPipe pipe;
    TQue<QuePosition::VECIN, 2> inputQueue;
    TQue<QuePosition::VECOUT, 2> outputQueue;
    TBuf<TPosition::VECCALC> f32Buffer, roundedBuffer;
    constexpr uint32_t inputElements = Elements + (Convolve ? HistoryRows * Width : 0);
    constexpr uint32_t inputBytes = inputElements * sizeof(bfloat16_t) +
        (3 * Rows + (Convolve ? Taps * Width : 0)) * sizeof(float);
    constexpr uint32_t outputBytes = Elements * sizeof(float);
    constexpr uint32_t scratchBytes =
        (inputElements + Elements + Rows + Rows * FloatLanesPerBlock) * sizeof(float);
    constexpr uint32_t roundedBytes = Elements * sizeof(bfloat16_t);
    static_assert(2 * inputBytes + 2 * outputBytes + scratchBytes + roundedBytes <= 192 * 1024);
    pipe.InitBuffer(inputQueue, 2, inputBytes);
    pipe.InitBuffer(outputQueue, 2, outputBytes);
    pipe.InitBuffer(f32Buffer, scratchBytes);
    pipe.InitBuffer(roundedBuffer, roundedBytes);
    auto data = f32Buffer.Get<float>();
    auto work = data[inputElements];
    auto stats = work[Elements];
    auto broadcast = stats[Rows];
    auto rounded = roundedBuffer.Get<bfloat16_t>();

    LoadTile<Convolve>(inputQueue, source, first);
    for (uint32_t tile = first; tile < Planes * Groups; tile += stride) {
        if (tile + stride < Planes * Groups) {
            LoadTile<Convolve>(inputQueue, source, tile + stride);
        }
        const uint32_t plane = tile % Planes;
        const uint32_t offset = tile / Planes * Elements;
        auto input = inputQueue.DeQue<bfloat16_t>();
        auto factors = input[inputElements].ReinterpretCast<float>();
        auto output = outputQueue.AllocTensor<float>();
        Cast(data, input, RoundMode::CAST_NONE, inputElements);
        if constexpr (Convolve) {
            PipeBarrier<PIPE_V>();
            DeltaProjectionConvolution::Apply<Rows, Width>(
                rounded, data, factors[3 * Rows], work, output);
            PipeBarrier<PIPE_V>();
            Cast(data, rounded, RoundMode::CAST_NONE, Elements);
        }
        PipeBarrier<PIPE_V>();
        if (plane == 2) {
            ScaleRows(output, data, factors, broadcast);
            StoreTile(outputQueue, output, weightedValueGm, offset);
        } else {
            Normalize(data, work, output, stats, broadcast, rounded, eps);
            Cast(data, rounded, RoundMode::CAST_NONE, Elements);
            PipeBarrier<PIPE_V>();
            auto scaled = outputQueue.AllocTensor<float>();
            if (plane == 0) {
                Muls(output, data, queryScale, Elements);
                PipeBarrier<PIPE_V>();
                ScaleRows(scaled, output, factors[Rows], broadcast);
                // Each group's Gram input stacks weighted key above scaled query.
                StoreTile(outputQueue, output, gramInputGm, 2 * offset + Elements);
                StoreTile(outputQueue, scaled, incomingQueryGm, offset);
            } else {
                // Keep the rounded key for the two Gram products. The two
                // weighting multiplies stay separate in FP32 for the solve.
                ScaleRows(output, data, factors, broadcast);
                PipeBarrier<PIPE_V>();
                ScaleRows(scaled, output, factors[Rows], broadcast);
                StoreTile(outputQueue, output, gramInputGm, 2 * offset);
                StoreTile(outputQueue, scaled, expWeightedKeyGm, offset);

                // Prepared gates supply prefixes. Projected gates supply
                // the corresponding last row of the causal decay matrix.
                auto boundary = factors[2 * Rows];
                PipeBarrier<PIPE_V>();
                if (!precomputedBoundary) {
                    Brcb(broadcast, boundary, Rows / FloatLanesPerBlock, {1, FloatLanesPerBlock});
                    PipeBarrier<PIPE_V>();
                    Sub(stats, broadcast[(Rows - 1) * FloatLanesPerBlock], boundary,
                        FloatLanesPerBlock, Rows / FloatLanesPerBlock, {1, 0, 1, 1, 0, 1});
                    PipeBarrier<PIPE_V>();
                    Exp(stats, stats, Rows);
                    PipeBarrier<PIPE_V>();
                    boundary = stats;
                }
                output = outputQueue.AllocTensor<float>();
                scaled = outputQueue.AllocTensor<float>();
                Cast(output, rounded, RoundMode::CAST_NONE, Elements);
                ScaleRows(scaled, data, boundary, broadcast);
                StoreTile(outputQueue, output, keyGm, offset);
                StoreTile(outputQueue, scaled, outgoingKeyGm, offset);
            }
        }
        inputQueue.FreeTensor(input);
    }
}

#if defined(__DAV_C220_CUBE__)
// Row-major BF16 input times a FRACTAL_NZ packed [Inner, Width] weight.
// Matches gemm/native/bf16_projection.h for the 528x2048x2048 gate projection.
template <uint32_t Rows_, uint32_t Inner_, uint32_t Width_, uint32_t CubeCores_,
          uint32_t TileRows_, uint32_t TileCols_, uint32_t L1K_ = 256, uint32_t L0K_ = 64>
struct GateProjectionGeometry {
    static constexpr uint32_t Rows = Rows_;
    static constexpr uint32_t Inner = Inner_;
    static constexpr uint32_t Width = Width_;
    static constexpr uint32_t CubeCores = CubeCores_;
    static constexpr uint32_t TileRows = TileRows_;
    static constexpr uint32_t TileCols = TileCols_;
    static constexpr uint32_t RowTiles = (Rows + TileRows - 1) / TileRows;
    static constexpr uint32_t ColGroups = CubeCores / RowTiles;
    static constexpr uint32_t GroupCols = Width / ColGroups;
    static constexpr uint32_t TilesPerCore = GroupCols / TileCols;
    static constexpr uint32_t L1K = L1K_;
    static constexpr uint32_t L0K = L0K_;
    static_assert(RowTiles > 0 && CubeCores % RowTiles == 0);
    static_assert(Width % ColGroups == 0 && GroupCols % TileCols == 0);
    static_assert(Inner % L1K == 0 && L1K % L0K == 0);
};

template <class G>
__aicore__ inline void GateProjectRows(GM_ADDR input, GM_ADDR weight, GM_ADDR output)
{
    using namespace Catlass;
    using Nd = Gemm::GemmType<bfloat16_t, layout::RowMajor>;
    using Nz = Gemm::GemmType<bfloat16_t, layout::zN>;
    using TileCopy = Gemm::Tile::TileCopy<Arch::AtlasA2, Nd, Nz, Nd>;
    using Pipeline = Gemm::Block::BlockMmad<
        Gemm::MmadAtlasA2Pingpong<true>,
        GemmShape<G::TileRows, G::TileCols, G::L1K>,
        GemmShape<G::TileRows, G::TileCols, G::L0K>,
        Nd, Nz, Nd, void, TileCopy>;

    GlobalTensor<bfloat16_t> a, b, out;
    a.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(input));
    b.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(weight));
    out.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(output));
    const auto aLayout = layout::RowMajor(G::Rows, G::Inner);
    const auto bLayout = layout::zN::MakeLayout<bfloat16_t>(G::Inner, G::Width);
    const auto cLayout = layout::RowMajor(G::Rows, G::Width);
    Arch::Resource<Arch::AtlasA2> resource;
    Pipeline matmul(resource);

    const uint32_t core = GetBlockIdx();
    const uint32_t row = (core % G::RowTiles) * G::TileRows;
    const uint32_t firstCol = (core / G::RowTiles) * G::GroupCols;
    const uint32_t validRows = G::Rows - row < G::TileRows ? G::Rows - row : G::TileRows;
    const GemmCoord shape{validRows, G::TileCols, G::Inner};
    const auto inputTile = a[row * G::Inner];
    for (uint32_t tile = 0; tile < G::TilesPerCore; ++tile) {
        const uint32_t column = firstCol + tile * G::TileCols;
        matmul(inputTile, aLayout, b[bLayout.GetOffset({0, column})], bLayout,
               out[cLayout.GetOffset({row, column})], cLayout, shape);
    }
}
#endif
} // namespace

extern "C" __global__ __aicore__ void apxinf_pack_delta_qkv_bf16_910b(
    GM_ADDR qkv, GM_ADDR beta, GM_ADDR cumulative, GM_ADDR expCumulative, GM_ADDR outgoingDecay,
    GM_ADDR gramInput, GM_ADDR key, GM_ADDR weightedValue,
    GM_ADDR expWeightedKey, GM_ADDR incomingQuery, GM_ADDR outgoingKey,
    GM_ADDR tap0, GM_ADDR tap1, GM_ADDR tap2, GM_ADDR tap3, float eps, float queryScale,
    GM_ADDR gateInput, GM_ADDR gateWeight, GM_ADDR gateOutput)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
#if defined(__DAV_C220_CUBE__)
    if (gateWeight != nullptr) {
        using G = GateProjectionGeometry<528, 2048, 2048, 20, 112, 256>;
        GateProjectRows<G>(gateInput, gateWeight, gateOutput);
    }
#elif defined(__DAV_C220_VEC__)
    if (tap0 != nullptr) {
        Pack<true>(qkv, beta, cumulative, expCumulative, outgoingDecay, gramInput, key,
                   weightedValue, expWeightedKey, incomingQuery, outgoingKey,
                   tap0, tap1, tap2, tap3, eps, queryScale);
    } else {
        Pack<false>(qkv, beta, cumulative, expCumulative, outgoingDecay, gramInput, key,
                    weightedValue, expWeightedKey, incomingQuery, outgoingKey,
                    tap0, tap1, tap2, tap3, eps, queryScale);
    }
#endif
}
