#include "qkv_rope_impl.h"

using namespace AscendC;
using namespace apxinf::qkv_rope;

namespace {
constexpr uint32_t kRows = 951;
constexpr uint32_t kTileRows = 4;
constexpr uint32_t kTiles = (kRows + kTileRows - 1) / kTileRows;
constexpr uint32_t kCosOffset = kTileRows * kQkvCols;
constexpr uint32_t kSinOffset = kCosOffset + kTileRows * kHeadDim;

__aicore__ inline uint16_t TileRowCount(uint32_t tile)
{
    return tile + 1 == kTiles ? kRows - tile * kTileRows : kTileRows;
}

__aicore__ inline void LoadTile(
    TQue<QuePosition::VECIN, 2> &queue, const GlobalTensor<bfloat16_t> &qkv,
    const GlobalTensor<bfloat16_t> &cos, const GlobalTensor<bfloat16_t> &sin, uint32_t tile)
{
    const uint32_t row = tile * kTileRows;
    const uint32_t count = TileRowCount(tile);
    auto local = queue.AllocTensor<bfloat16_t>();
    DataCopy(local, qkv[row * kQkvCols], count * kQkvCols);
    DataCopy(local[kCosOffset], cos[row * kHeadDim], count * kHeadDim);
    DataCopy(local[kSinOffset], sin[row * kHeadDim], count * kHeadDim);
    queue.EnQue(local);
}
} // namespace

extern "C" __global__ __aicore__ void apxinf_prefix_qkv_rope_910b(
    GM_ADDR qkv, GM_ADDR cos, GM_ADDR sin, GM_ADDR q, GM_ADDR k, GM_ADDR v)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);

    constexpr uint32_t inputElements = kSinOffset + kTileRows * kHeadDim;
    constexpr uint16_t qBlocks = kQueryCols * sizeof(bfloat16_t) / 32;
    constexpr uint16_t headBlocks = kHeadDim * sizeof(bfloat16_t) / 32;

    GlobalTensor<bfloat16_t> qkvGm, cosGm, sinGm, qGm, kGm, vGm;
    qkvGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(qkv), kRows * kQkvCols);
    cosGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(cos), kRows * kHeadDim);
    sinGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(sin), kRows * kHeadDim);
    qGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(q), kRows * kQueryCols);
    kGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(k), kRows * kHeadDim);
    vGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(v), kRows * kHeadDim);

    TPipe pipe;
    TQue<QuePosition::VECIN, 2> inputs;
    TQue<QuePosition::VECOUT, 2> outputs;
    TBuf<TPosition::VECCALC> work;
    pipe.InitBuffer(inputs, 2, inputElements * sizeof(bfloat16_t));
    pipe.InitBuffer(outputs, 2, kTileRows * kQkvCols * sizeof(bfloat16_t));
    pipe.InitBuffer(work, (3 * kRotaryCols + 2 * kHeadDim) * sizeof(float));
    auto input = work.Get<float>();
    auto output = input[kRotaryCols];
    auto cross = output[kRotaryCols];
    auto cosF32 = cross[kRotaryCols];
    auto sinF32 = cosF32[kHeadDim];

    const uint32_t first = kTiles * GetBlockIdx() / GetBlockNum();
    const uint32_t end = kTiles * (GetBlockIdx() + 1) / GetBlockNum();
    LoadTile(inputs, qkvGm, cosGm, sinGm, first);
    for (uint32_t tile = first; tile < end; ++tile) {
        if (tile + 1 < end) {
            LoadTile(inputs, qkvGm, cosGm, sinGm, tile + 1);
        }
        const uint32_t row = tile * kTileRows;
        const uint16_t count = TileRowCount(tile);
        auto source = inputs.DeQue<bfloat16_t>();
        auto dest = outputs.AllocTensor<bfloat16_t>();
        for (uint32_t r = 0; r < count; ++r) {
            auto sourceRow = source[r * kQkvCols];
            auto destRow = dest[r * kQkvCols];
            Cast(input, sourceRow, RoundMode::CAST_NONE, kRotaryCols);
            Cast(cosF32, source[kCosOffset + r * kHeadDim], RoundMode::CAST_NONE, kHeadDim);
            Cast(sinF32, source[kSinOffset + r * kHeadDim],
                RoundMode::CAST_NONE, kHeadDim);
            Copy(destRow[kRotaryCols].ReinterpretCast<uint16_t>(),
                sourceRow[kRotaryCols].ReinterpretCast<uint16_t>(),
                128, kHeadDim / 128, {1, 1, 8, 8});
            PipeBarrier<PIPE_V>();
            RotateQk(output, input, cosF32, sinF32, cross);
            PipeBarrier<PIPE_V>();
            Cast(destRow, output, RoundMode::CAST_RINT, kRotaryCols);
            PipeBarrier<PIPE_V>();
        }
        inputs.FreeTensor(source);
        outputs.EnQue(dest);
        dest = outputs.DeQue<bfloat16_t>();
        const DataCopyParams qRows{count, qBlocks, 2 * headBlocks, 0};
        const DataCopyParams kvRows{count, headBlocks, qBlocks + headBlocks, 0};
        DataCopy(qGm[row * kQueryCols], dest, qRows);
        DataCopy(kGm[row * kHeadDim], dest[kQueryCols], kvRows);
        DataCopy(vGm[row * kHeadDim], dest[kRotaryCols], kvRows);
        outputs.FreeTensor(dest);
    }
}
