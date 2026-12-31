#include "kernel_operator.h"

using namespace AscendC;

namespace {
constexpr uint32_t Tokens = 868;
constexpr uint32_t Heads = 16;
constexpr uint32_t Width = 64;
constexpr uint32_t Half = Width / 2;
constexpr uint32_t Hidden = Heads * Width;
constexpr uint32_t Packed = 3 * Hidden;
constexpr uint32_t Rows = 4;
constexpr uint32_t Elements = Rows * Packed;
constexpr uint32_t TableSize = Rows * Width;
constexpr uint32_t TableWords = 2 * TableSize * sizeof(float) / sizeof(bfloat16_t);
constexpr uint32_t Bf16Lanes = 32 / sizeof(bfloat16_t);
constexpr uint32_t FloatLanes = 32 / sizeof(float);
constexpr uint32_t CopyLanes = 8 * Bf16Lanes;
static_assert(Tokens % Rows == 0);

struct Inputs {
    GlobalTensor<bfloat16_t> qkv;
    GlobalTensor<float> cos, sin;
};

__aicore__ inline void LoadTile(TQue<QuePosition::VECIN, 2>& queue,
                               const Inputs& source, uint32_t token)
{
    auto local = queue.AllocTensor<bfloat16_t>();
    auto tables = local[Elements].ReinterpretCast<float>();
    DataCopy(local, source.qkv[token * Packed], Elements);
    DataCopy(tables, source.cos[token * Width], TableSize);
    DataCopy(tables[TableSize], source.sin[token * Width], TableSize);
    queue.EnQue(local);
}

// Rotate every row of a tile in lockstep so the four independent rows share
// each dependent vector pipeline barrier.
__aicore__ inline void RotateRows(LocalTensor<float> work,
                                  LocalTensor<float> tables)
{
    constexpr uint32_t RowFloats = 4 * Hidden;
    constexpr uint8_t stride = Width / FloatLanes;
    const BinaryRepeatParams broadcast{1, 1, 1, stride, stride, 0};
    const BinaryRepeatParams perHead{1, 1, 1, stride, stride, stride};
    for (uint32_t row = 0; row < Rows; ++row) {
        Mul(work[row * RowFloats + 2 * Hidden], work[row * RowFloats],
            tables[TableSize + row * Width], Width, 2 * Heads, broadcast);
    }
    PipeBarrier<PIPE_V>();
    for (uint32_t row = 0; row < Rows; ++row) {
        Mul(work[row * RowFloats], work[row * RowFloats],
            tables[row * Width], Width, 2 * Heads, broadcast);
    }
    PipeBarrier<PIPE_V>();
    for (uint32_t row = 0; row < Rows; ++row) {
        auto values = work[row * RowFloats];
        auto cross = work[row * RowFloats + 2 * Hidden];
        Sub(values, values, cross[Half], Half, 2 * Heads, perHead);
        Add(values[Half], values[Half], cross, Half, 2 * Heads, perHead);
    }
    PipeBarrier<PIPE_V>();
}
} // namespace

extern "C" __global__ __aicore__ void apxinf_split_qkv_rope_bf16_910b(
    GM_ADDR qkv, GM_ADDR cos, GM_ADDR sin, GM_ADDR query, GM_ADDR key, GM_ADDR value)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    constexpr uint32_t tiles = Tokens / Rows;
    const uint32_t first = tiles * GetBlockIdx() / GetBlockNum();
    const uint32_t end = tiles * (GetBlockIdx() + 1) / GetBlockNum();
    if (first == end) {
        return;
    }

    Inputs source;
    source.qkv.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(qkv));
    source.cos.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(cos));
    source.sin.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(sin));
    GlobalTensor<bfloat16_t> qOut, kOut, vOut;
    qOut.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(query));
    kOut.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(key));
    vOut.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(value));

    TPipe pipe;
    TQue<QuePosition::VECIN, 2> inputs;
    TQue<QuePosition::VECOUT, 2> outputs;
    TBuf<TPosition::VECCALC> work;
    pipe.InitBuffer(inputs, 2, (Elements + TableWords) * sizeof(bfloat16_t));
    pipe.InitBuffer(outputs, 2, Elements * sizeof(bfloat16_t));
    constexpr uint32_t RowFloats = 4 * Hidden;
    pipe.InitBuffer(work, Rows * RowFloats * sizeof(float));
    auto values = work.Get<float>();
    const DataCopyParams unpack{Rows, Hidden / Bf16Lanes, 2 * Hidden / Bf16Lanes, 0};

    LoadTile(inputs, source, first * Rows);
    for (uint32_t tile = first; tile < end; ++tile) {
        if (tile + 1 < end) {
            LoadTile(inputs, source, (tile + 1) * Rows);
        }
        auto local = inputs.DeQue<bfloat16_t>();
        auto tables = local[Elements].ReinterpretCast<float>();
        auto out = outputs.AllocTensor<bfloat16_t>();
        for (uint32_t row = 0; row < Rows; ++row) {
            Cast(values[row * RowFloats], local[row * Packed], RoundMode::CAST_NONE, 2 * Hidden);
        }
        PipeBarrier<PIPE_V>();
        RotateRows(values, tables);
        for (uint32_t row = 0; row < Rows; ++row) {
            Cast(out[row * Packed], values[row * RowFloats], RoundMode::CAST_RINT, 2 * Hidden);
            // Carry V through as bits, including its original BF16 rounding.
            const uint32_t valueOffset = row * Packed + 2 * Hidden;
            Copy(out[valueOffset].ReinterpretCast<uint16_t>(),
                 local[valueOffset].ReinterpretCast<uint16_t>(),
                 uint64_t{CopyLanes}, Hidden / CopyLanes, CopyRepeatParams{1, 1, 8, 8});
        }
        PipeBarrier<PIPE_V>();
        inputs.FreeTensor(local);
        outputs.EnQue(out);
        out = outputs.DeQue<bfloat16_t>();
        const uint32_t offset = tile * Rows * Hidden;
        DataCopy(qOut[offset], out, unpack);
        DataCopy(kOut[offset], out[Hidden], unpack);
        DataCopy(vOut[offset], out[2 * Hidden], unpack);
        outputs.FreeTensor(out);
    }
}
