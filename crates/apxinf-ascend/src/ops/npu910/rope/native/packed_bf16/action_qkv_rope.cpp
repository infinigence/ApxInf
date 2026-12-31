#include "qkv_rope_impl.h"

using namespace AscendC;
using namespace apxinf::qkv_rope;

namespace {
constexpr uint32_t kRows = 50;
constexpr uint32_t kRowsPerBlock = 2;
} // namespace

extern "C" __global__ __aicore__ void apxinf_action_qkv_rope_910b(
    GM_ADDR qkv, GM_ADDR cos, GM_ADDR sin, GM_ADDR q, GM_ADDR k, GM_ADDR v)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);

    GlobalTensor<bfloat16_t> qkvGm, cosGm, sinGm, qGm, kGm, vGm;
    qkvGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(qkv), kRows * kQkvCols);
    cosGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(cos), kRows * kHeadDim);
    sinGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(sin), kRows * kHeadDim);
    qGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(q), kRows * kQueryCols);
    kGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(k), kRows * kHeadDim);
    vGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(v), kRows * kHeadDim);

    TPipe pipe;
    TBuf<TPosition::VECCALC> inputBuf, tableBuf, outputBuf, workBuf;
    pipe.InitBuffer(inputBuf, kQkvCols * sizeof(bfloat16_t));
    pipe.InitBuffer(tableBuf, 2 * kHeadDim * sizeof(bfloat16_t));
    pipe.InitBuffer(outputBuf, kRotaryCols * sizeof(bfloat16_t));
    pipe.InitBuffer(workBuf, (3 * kRotaryCols + 2 * kHeadDim) * sizeof(float));
    auto inputBf16 = inputBuf.Get<bfloat16_t>();
    auto table = tableBuf.Get<bfloat16_t>();
    auto outputBf16 = outputBuf.Get<bfloat16_t>();
    auto input = workBuf.Get<float>();
    auto output = input[kRotaryCols];
    auto cross = output[kRotaryCols];
    auto cosF32 = cross[kRotaryCols];
    auto sinF32 = cosF32[kHeadDim];

    const uint32_t first = GetBlockIdx() * kRowsPerBlock;
    for (uint32_t row = first; row < first + kRowsPerBlock; ++row) {
        DataCopy(inputBf16, qkvGm[row * kQkvCols], kQkvCols);
        DataCopy(table, cosGm[row * kHeadDim], kHeadDim);
        DataCopy(table[kHeadDim], sinGm[row * kHeadDim], kHeadDim);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

        Cast(input, inputBf16, RoundMode::CAST_NONE, kRotaryCols);
        Cast(cosF32, table, RoundMode::CAST_NONE, kHeadDim);
        Cast(sinF32, table[kHeadDim], RoundMode::CAST_NONE, kHeadDim);
        PipeBarrier<PIPE_V>();
        RotateQk(output, input, cosF32, sinF32, cross);
        PipeBarrier<PIPE_V>();
        Cast(outputBf16, output, RoundMode::CAST_RINT, kRotaryCols);

        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopy(qGm[row * kQueryCols], outputBf16, kQueryCols);
        DataCopy(kGm[row * kHeadDim], outputBf16[kQueryCols], kHeadDim);
        DataCopy(vGm[row * kHeadDim], inputBf16[kRotaryCols], kHeadDim);
        // Complete writeback before reusing the input and output scratch.
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    }
}
