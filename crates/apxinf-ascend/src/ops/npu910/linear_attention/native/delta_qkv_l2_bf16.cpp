#include "kernel_operator.h"

using namespace AscendC;

namespace {
constexpr uint32_t Heads = 16;
constexpr uint32_t Width = 128;
constexpr uint32_t VectorLanes = 64;
constexpr uint32_t FloatLanesPerBlock = 8;
constexpr uint8_t RowBlocks = Width / FloatLanesPerBlock;
constexpr uint8_t HalfRowBlocks = VectorLanes / FloatLanesPerBlock;
constexpr uint32_t Elements = Heads * Width;
constexpr uint32_t PackedChannels = 3 * Elements;

__aicore__ inline void LoadToken(
    TQue<QuePosition::VECIN, 2>& queue, const GlobalTensor<bfloat16_t>& qkv, uint32_t token)
{
    auto local = queue.AllocTensor<bfloat16_t>();
    DataCopy(local, qkv[token * PackedChannels], PackedChannels);
    queue.EnQue(local);
}

__aicore__ inline void NormalizeToken(
    TQue<QuePosition::VECOUT, 2>& outputs, LocalTensor<bfloat16_t> source,
    const GlobalTensor<bfloat16_t>& destination, uint32_t token, LocalTensor<float> values,
    LocalTensor<float> squares, LocalTensor<float> sums, LocalTensor<float> stats,
    LocalTensor<float> broadcast, float eps)
{
    Cast(values, source, RoundMode::CAST_NONE, Elements);
    PipeBarrier<PIPE_V>();
    Mul(squares, values, values, Elements);
    PipeBarrier<PIPE_V>();
    const BinaryRepeatParams firstPair{1, 1, 1, HalfRowBlocks, RowBlocks, RowBlocks};
    Add(sums, squares, squares[VectorLanes], VectorLanes, Heads, firstPair);
    PipeBarrier<PIPE_V>();
    WholeReduceSum(stats, sums, VectorLanes, Heads, 1, 1, HalfRowBlocks);
    PipeBarrier<PIPE_V>();
    Adds(stats, stats, eps, Heads);
    PipeBarrier<PIPE_V>();
    Rsqrt(stats, stats, Heads);
    PipeBarrier<PIPE_V>();
    Brcb(broadcast, stats, Heads / FloatLanesPerBlock, {1, FloatLanesPerBlock});
    PipeBarrier<PIPE_V>();
    const BinaryRepeatParams rowScale{1, 1, 0, RowBlocks, RowBlocks, 1};
    Mul(values, values, broadcast, VectorLanes, Heads, rowScale);
    Mul(values[VectorLanes], values[VectorLanes], broadcast, VectorLanes, Heads, rowScale);
    PipeBarrier<PIPE_V>();
    auto out = outputs.AllocTensor<bfloat16_t>();
    Cast(out, values, RoundMode::CAST_RINT, Elements);
    outputs.EnQue(out);
    out = outputs.DeQue<bfloat16_t>();
    DataCopy(destination[token * Elements], out, Elements);
    outputs.FreeTensor(out);
}
} // namespace

extern "C" __global__ __aicore__ void apxinf_delta_qkv_l2_bf16_910b(
    GM_ADDR qkv, GM_ADDR qOut, GM_ADDR kOut, GM_ADDR vOut, uint32_t rows, float eps)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const uint32_t first = GetBlockIdx();
    const uint32_t stride = GetBlockNum();
    if (first >= rows) return;

    GlobalTensor<bfloat16_t> qkvGm, qGm, kGm, vGm;
    qkvGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(qkv));
    qGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(qOut));
    kGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(kOut));
    vGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(vOut));

    TPipe pipe;
    TQue<QuePosition::VECIN, 2> inputs;
    TQue<QuePosition::VECOUT, 2> outputs;
    TBuf<TPosition::VECCALC> scratch;
    pipe.InitBuffer(inputs, 2, PackedChannels * sizeof(bfloat16_t));
    pipe.InitBuffer(outputs, 2, Elements * sizeof(bfloat16_t));
    pipe.InitBuffer(scratch, (2 * Elements + Heads * VectorLanes +
                              Heads * (1 + FloatLanesPerBlock)) * sizeof(float));
    auto values = scratch.Get<float>();
    auto squares = values[Elements];
    auto sums = squares[Elements];
    auto stats = sums[Heads * VectorLanes];
    auto broadcast = stats[Heads];

    LoadToken(inputs, qkvGm, first);
    for (uint32_t token = first; token < rows; token += stride) {
        if (token + stride < rows) {
            LoadToken(inputs, qkvGm, token + stride);
        }
        auto local = inputs.DeQue<bfloat16_t>();
        NormalizeToken(outputs, local, qGm, token, values, squares, sums, stats, broadcast, eps);
        NormalizeToken(outputs, local[Elements], kGm, token, values, squares, sums, stats,
                       broadcast, eps);
        DataCopy(vGm[token * Elements], local[2 * Elements], Elements);
        inputs.FreeTensor(local);
    }
}
