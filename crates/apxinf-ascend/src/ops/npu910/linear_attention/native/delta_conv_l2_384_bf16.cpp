#include "delta_projection_convolution.h"

using namespace AscendC;

namespace {
constexpr uint32_t Rows = 384;
constexpr uint32_t Channels = 6144;
constexpr uint32_t Width = 128;
constexpr uint32_t Heads = 16;
constexpr uint32_t Planes = 3;
constexpr uint32_t Stripes = Planes * Heads;
// 64-row tiles give 6 row tiles per stripe and 288 tiles over 40 blocks
// (7-8 tiles per block instead of 14-15), halving the serialized barrier
// chain while keeping every per-row operation order unchanged.
constexpr uint16_t TileRows = 64;
constexpr uint32_t RowTiles = Rows / TileRows;
constexpr uint32_t Tiles = Stripes * RowTiles;
constexpr uint32_t Taps = 4;
constexpr uint32_t InputElements = (TileRows + Taps - 1) * Width;
constexpr uint32_t Elements = TileRows * Width;
constexpr uint32_t VectorLanes = 64;
constexpr uint32_t FloatLanesPerBlock = 8;
constexpr uint16_t RowBlocks = Width / FloatLanesPerBlock;
constexpr uint16_t HalfRowBlocks = VectorLanes / FloatLanesPerBlock;
constexpr uint16_t CopyBlocks = Width * sizeof(bfloat16_t) / 32;
constexpr uint16_t GapBlocks = (Channels - Width) * sizeof(bfloat16_t) / 32;
constexpr uint16_t OutGapBlocks = (Heads * Width - Width) * sizeof(bfloat16_t) / 32;
constexpr uint16_t CoefficientsOffset = InputElements * sizeof(bfloat16_t) / sizeof(float);

struct Inputs {
    GlobalTensor<bfloat16_t> padded;
    GlobalTensor<float> taps[Taps];
};

__aicore__ inline void LoadTile(
    TQue<QuePosition::VECIN, 2>& queue, const Inputs& input, uint32_t tile)
{
    const uint32_t stripe = tile / RowTiles;
    const uint32_t row = (tile % RowTiles) * TileRows;
    const uint32_t column = stripe * Width;
    auto local = queue.AllocTensor<bfloat16_t>();
    DataCopy(local, input.padded[row * Channels + column],
             DataCopyParams{TileRows + Taps - 1, CopyBlocks, GapBlocks, 0});
    auto coefficients = local.ReinterpretCast<float>()[CoefficientsOffset];
    for (uint32_t tap = 0; tap < Taps; ++tap) {
        DataCopy(coefficients[tap * Width], input.taps[tap][column], Width);
    }
    queue.EnQue(local);
}
} // namespace

// Fused causal convolution + SiLU + FP32 L2 normalization for Q/K and split
// into contiguous TND Q, K, V buffers.
extern "C" __global__ __aicore__ void apxinf_delta_conv_l2_384_bf16_910b(
    GM_ADDR padded, GM_ADDR tap0, GM_ADDR tap1, GM_ADDR tap2, GM_ADDR tap3,
    GM_ADDR qOut, GM_ADDR kOut, GM_ADDR vOut, float eps)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const uint32_t block = GetBlockIdx();
    const uint32_t blocks = GetBlockNum();
    const uint32_t begin = block * Tiles / blocks;
    const uint32_t end = (block + 1) * Tiles / blocks;
    if (begin == end) return;

    Inputs input;
    input.padded.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(padded));
    input.taps[0].SetGlobalBuffer(reinterpret_cast<__gm__ float*>(tap0));
    input.taps[1].SetGlobalBuffer(reinterpret_cast<__gm__ float*>(tap1));
    input.taps[2].SetGlobalBuffer(reinterpret_cast<__gm__ float*>(tap2));
    input.taps[3].SetGlobalBuffer(reinterpret_cast<__gm__ float*>(tap3));
    GlobalTensor<bfloat16_t> qGm, kGm, vGm;
    qGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(qOut));
    kGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(kOut));
    vGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(vOut));

    TPipe pipe;
    TQue<QuePosition::VECIN, 2> inputs;
    TQue<QuePosition::VECOUT, 2> outputs;
    TBuf<TPosition::VECCALC> scratch;
    pipe.InitBuffer(inputs, 2, InputElements * sizeof(bfloat16_t) + Taps * Width * sizeof(float));
    pipe.InitBuffer(outputs, 2, Elements * sizeof(bfloat16_t));
    pipe.InitBuffer(scratch,
                    (InputElements + 2 * Elements + TileRows * VectorLanes +
                     TileRows * (1 + FloatLanesPerBlock)) * sizeof(float));
    auto x = scratch.Get<float>();
    auto sum = x[InputElements];
    auto work = sum[Elements];
    auto halfSums = work[Elements];
    auto stats = halfSums[TileRows * VectorLanes];
    auto broadcast = stats[TileRows];

    LoadTile(inputs, input, begin);
    for (uint32_t tile = begin; tile < end; ++tile) {
        if (tile + 1 < end) {
            LoadTile(inputs, input, tile + 1);
        }
        const uint32_t stripe = tile / RowTiles;
        const uint32_t plane = stripe / Heads;
        const uint32_t head = stripe % Heads;
        const uint32_t row = (tile % RowTiles) * TileRows;
        auto local = inputs.DeQue<bfloat16_t>();
        auto coefficients = local.ReinterpretCast<float>()[CoefficientsOffset];
        auto out = outputs.AllocTensor<bfloat16_t>();
        Cast(x, local, RoundMode::CAST_NONE, InputElements);
        PipeBarrier<PIPE_V>();
        DeltaProjectionConvolution::Apply<TileRows, Width>(out, x, coefficients, sum, work);
        if (plane != 2) {
            PipeBarrier<PIPE_V>();
            // Widen the BF16 convolution result and normalize each head row.
            Cast(x, out, RoundMode::CAST_NONE, Elements);
            PipeBarrier<PIPE_V>();
            Mul(work, x, x, Elements);
            PipeBarrier<PIPE_V>();
            const BinaryRepeatParams firstPair{1, 1, 1, HalfRowBlocks, RowBlocks, RowBlocks};
            Add(halfSums, work, work[VectorLanes], VectorLanes, TileRows, firstPair);
            PipeBarrier<PIPE_V>();
            WholeReduceSum(stats, halfSums, VectorLanes, TileRows, 1, 1, HalfRowBlocks);
            PipeBarrier<PIPE_V>();
            Adds(stats, stats, eps, TileRows);
            PipeBarrier<PIPE_V>();
            Rsqrt(stats, stats, TileRows);
            PipeBarrier<PIPE_V>();
            Brcb(broadcast, stats, TileRows / FloatLanesPerBlock, {1, FloatLanesPerBlock});
            PipeBarrier<PIPE_V>();
            const BinaryRepeatParams rowScale{1, 1, 0, RowBlocks, RowBlocks, 1};
            Mul(x, x, broadcast, VectorLanes, TileRows, rowScale);
            Mul(x[VectorLanes], x[VectorLanes], broadcast, VectorLanes, TileRows, rowScale);
            PipeBarrier<PIPE_V>();
            Cast(out, x, RoundMode::CAST_RINT, Elements);
        }
        inputs.FreeTensor(local);
        outputs.EnQue(out);

        out = outputs.DeQue<bfloat16_t>();
        const uint32_t offset = row * (Heads * Width) + head * Width;
        GlobalTensor<bfloat16_t>& destination = plane == 0 ? qGm : plane == 1 ? kGm : vGm;
        DataCopy(destination[offset], out,
                 DataCopyParams{TileRows, CopyBlocks, 0, OutGapBlocks});
        outputs.FreeTensor(out);
    }
}
