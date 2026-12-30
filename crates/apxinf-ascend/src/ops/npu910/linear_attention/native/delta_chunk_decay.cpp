#include "kernel_operator.h"

using namespace AscendC;

namespace {
constexpr uint32_t Rows = 48;
constexpr uint32_t Groups = 11 * 16;
constexpr uint32_t Elements = Rows * Rows;
constexpr uint8_t LanesPerBlock = 8;
constexpr uint8_t RowBlocks = Rows / LanesPerBlock;
constexpr uint32_t BytesPerFloat = sizeof(float);
constexpr uint32_t PivotTile = 8;
static_assert(Rows % PivotTile == 0);

struct GramProducts {
    GlobalTensor<float> pair, cumulative;
};

__aicore__ inline void LoadGroup(
    TQue<QuePosition::VECIN, 2>& queue, const GramProducts& source, uint32_t group)
{
    auto local = queue.AllocTensor<float>();
    // The Gram batch stacks the key and query products within each group.
    DataCopy(local, source.pair[group * 2 * Elements], 2 * Elements);
    DataCopy(local[2 * Elements], source.cumulative[group * Rows], Rows);
    queue.EnQue(local);
}

__aicore__ inline void SolveInverse(
    const LocalTensor<float>& inverse, const LocalTensor<float>& power,
    const LocalTensor<uint32_t>& offsets, const LocalTensor<float>& transposed,
    const LocalTensor<float>& broadcast)
{
    Gather(transposed, power, offsets, 0, Elements);
    PipeBarrier<PIPE_V>();
    for (uint32_t first = 0; first < Rows; first += PivotTile) {
        Brcb(broadcast, transposed[first * Rows], PivotTile * RowBlocks, {1, LanesPerBlock});
        PipeBarrier<PIPE_V>();
        const uint32_t begin = first == 0 ? 1 : first;
        const uint32_t end = first + PivotTile == Rows ? Rows - 1 : first + PivotTile;
        for (uint32_t pivot = begin; pivot < end; ++pivot) {
            // X starts at I+A. Row k is final when pivot k is reached.
            // For i > k, add A[i,k] * X[k,:k] to row i. The coefficient
            // for the diagonal X[k,k] is already present in I+A.
            const uint32_t next = pivot + 1;
            auto rows = inverse[next * Rows];
            auto coefficients = broadcast[((pivot - first) * Rows + next) * LanesPerBlock];
            // Fuse the FP32 update. The next pivot reads a row updated here.
            MulAddDst(rows, inverse[pivot * Rows], coefficients, pivot, Rows - next,
                {1, 1, 0, RowBlocks, 0, 1});
            PipeBarrier<PIPE_V>();
        }
    }
}
} // namespace

extern "C" __global__ __aicore__ void apxinf_delta_chunk_decay_910b(
    GM_ADDR cumulative, GM_ADDR causal, GM_ADDR negativeStrictLower, GM_ADDR identity,
    GM_ADDR transposeOffsets, GM_ADDR gramProducts, GM_ADDR scores,
    GM_ADDR inverse)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const uint32_t first = GetBlockIdx();
    const uint32_t stride = GetBlockNum();
    if (first >= Groups) {
        return;
    }

    GramProducts source;
    source.pair.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(gramProducts));
    source.cumulative.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(cumulative));
    GlobalTensor<float> causalGm, lowerGm, identityGm, scoresGm, inverseGm;
    GlobalTensor<uint32_t> offsetsGm;
    causalGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(causal));
    lowerGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(negativeStrictLower));
    identityGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(identity));
    offsetsGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(transposeOffsets));
    scoresGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(scores));
    inverseGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(inverse));

    TPipe pipe;
    TQue<QuePosition::VECIN, 1> masks;
    TQue<QuePosition::VECIN, 2> inputs;
    TQue<QuePosition::VECOUT, 2> outputs;
    TBuf<TPosition::VECCALC> broadcast, transposed;
    pipe.InitBuffer(masks, 1, 4 * Elements * BytesPerFloat);
    pipe.InitBuffer(inputs, 2, (2 * Elements + Rows) * BytesPerFloat);
    pipe.InitBuffer(outputs, 2, 4 * Elements * BytesPerFloat);
    pipe.InitBuffer(broadcast, PivotTile * Rows * LanesPerBlock * BytesPerFloat);
    pipe.InitBuffer(transposed, Elements * BytesPerFloat);
    auto mask = masks.AllocTensor<float>();
    DataCopy(mask, causalGm, Elements);
    DataCopy(mask[Elements], lowerGm, Elements);
    DataCopy(mask[2 * Elements], identityGm, Elements);
    DataCopy(mask[3 * Elements].ReinterpretCast<uint32_t>(), offsetsGm, Elements);
    masks.EnQue(mask);
    LoadGroup(inputs, source, first);
    mask = masks.DeQue<float>();

    auto rowPrefix = broadcast.Get<float>();
    auto transposedPower = transposed.Get<float>();
    for (uint32_t group = first; group < Groups; group += stride) {
        if (group + stride < Groups) {
            LoadGroup(inputs, source, group + stride);
        }
        auto local = inputs.DeQue<float>();
        auto prefix = local[2 * Elements];
        auto out = outputs.AllocTensor<float>();
        auto power = out;
        auto scores = out[Elements];
        auto solved = out[2 * Elements];
        auto decay = out[3 * Elements];

        // Difference of the inclusive prefix at row i and column j.
        Brcb(rowPrefix, prefix, RowBlocks, {1, LanesPerBlock});
        PipeBarrier<PIPE_V>();
        Sub(decay, rowPrefix, prefix, Rows, Rows, {1, 0, 1, RowBlocks, 1, 0});
        PipeBarrier<PIPE_V>();
        // Clear the upper triangle before exp to keep its positive differences bounded.
        Mul(decay, decay, mask, Elements);
        PipeBarrier<PIPE_V>();
        Exp(decay, decay, Elements);
        PipeBarrier<PIPE_V>();
        Mul(decay, decay, mask, Elements);
        PipeBarrier<PIPE_V>();
        Mul(power, decay, mask[Elements], Elements);
        Mul(scores, local[Elements], decay, Elements);
        PipeBarrier<PIPE_V>();
        Mul(power, local, power, Elements);
        PipeBarrier<PIPE_V>();
        Add(solved, mask[2 * Elements], power, Elements);
        SolveInverse(solved, power, mask[3 * Elements].ReinterpretCast<uint32_t>(),
            transposedPower, rowPrefix);
        inputs.FreeTensor(local);
        outputs.EnQue(out);

        out = outputs.DeQue<float>();
        DataCopy(scoresGm[group * Elements], out[Elements], Elements);
        DataCopy(inverseGm[group * Elements], out[2 * Elements], Elements);
        outputs.FreeTensor(out);
    }
    masks.FreeTensor(mask);
}
