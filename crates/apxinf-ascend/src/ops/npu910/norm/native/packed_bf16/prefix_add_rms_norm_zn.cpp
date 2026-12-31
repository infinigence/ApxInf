#include "kernel_operator.h"
#include "prefix_gate_up_layout.h"

using namespace AscendC;

namespace {
using namespace PrefixGateUpLayout;
constexpr uint32_t Rows = 951;
constexpr uint32_t PaddedRows = 960;
constexpr uint32_t RowsPerTile = 8;
constexpr uint32_t Lanes = 16;
constexpr uint32_t Groups = Hidden / Lanes;
constexpr uint32_t Elements = RowsPerTile * Hidden;
constexpr uint32_t ScalarLanes = 8;
}

extern "C" __global__ __aicore__ void apxinf_prefix_add_rms_norm_zn_910b(
    GM_ADDR input, GM_ADDR residual, GM_ADDR scale, GM_ADDR hidden, GM_ADDR packed, float eps)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if defined(__DAV_C220_VEC__)
    GlobalTensor<bfloat16_t> xGm, residualGm, scaleGm, hiddenGm, packedGm;
    xGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(input), Rows * Hidden);
    residualGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(residual), Rows * Hidden);
    scaleGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(scale), Hidden);
    hiddenGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(hidden), Rows * Hidden);
    packedGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(packed), PaddedRows * Hidden);

    TPipe pipe;
    TBuf<TPosition::VECCALC> bf16Buf, fp32Buf;
    pipe.InitBuffer(bf16Buf, (3 * Elements + Hidden) * sizeof(bfloat16_t));
    pipe.InitBuffer(fp32Buf, (4 * Hidden + 2 * ScalarLanes) * sizeof(float));
    auto norm = bf16Buf.Get<bfloat16_t>();
    auto sum = norm[Elements];
    auto tiled = sum[Elements];
    auto scaleBf16 = tiled[Elements];
    auto x = fp32Buf.Get<float>();
    auto work = x[Hidden];
    auto scratch = work[Hidden];
    auto gamma = scratch[Hidden];
    auto rstd = gamma[Hidden];
    auto one = rstd[ScalarLanes];

    DataCopy(scaleBf16, scaleGm, Hidden);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    Cast(gamma, scaleBf16, RoundMode::CAST_NONE, Hidden);
    Duplicate(one, 1.0f, ScalarLanes);

    for (uint32_t tile = GetBlockIdx(); tile < PaddedRows / RowsPerTile; tile += GetBlockNum()) {
        const uint32_t row = tile * RowsPerTile;
        const uint32_t count = row >= Rows ? 0 :
            (Rows - row < RowsPerTile ? Rows - row : RowsPerTile);
        if (count != 0) {
            DataCopy(norm, xGm[row * Hidden], count * Hidden);
            DataCopy(sum, residualGm[row * Hidden], count * Hidden);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        }
        for (uint32_t i = 0; i < count; ++i) {
            const auto inputRow = norm[i * Hidden];
            const auto sumRow = sum[i * Hidden];
            Cast(x, inputRow, RoundMode::CAST_NONE, Hidden);
            Cast(work, sumRow, RoundMode::CAST_NONE, Hidden);
            PipeBarrier<PIPE_V>();
            Add(x, x, work, Hidden);
            PipeBarrier<PIPE_V>();
            Cast(sumRow, x, RoundMode::CAST_RINT, Hidden);
            PipeBarrier<PIPE_V>();

            // Match ACLNN's BF16 residual and normalized-value rounding points.
            Cast(x, sumRow, RoundMode::CAST_NONE, Hidden);
            PipeBarrier<PIPE_V>();
            Mul(work, x, x, Hidden);
            PipeBarrier<PIPE_V>();
            Muls(work, work, 1.0f / Hidden, Hidden);
            PipeBarrier<PIPE_V>();
            ReduceSum(rstd, work, scratch, Hidden);
            PipeBarrier<PIPE_V>();
            Adds(rstd, rstd, eps, 1);
            PipeBarrier<PIPE_V>();
            Sqrt(rstd, rstd, 1);
            PipeBarrier<PIPE_V>();
            Div(rstd, one, rstd, 1);
            SetFlag<HardEvent::V_S>(EVENT_ID0);
            WaitFlag<HardEvent::V_S>(EVENT_ID0);
            const float inverseRms = rstd.GetValue(0);
            SetFlag<HardEvent::S_V>(EVENT_ID0);
            WaitFlag<HardEvent::S_V>(EVENT_ID0);
            Muls(x, x, inverseRms, Hidden);
            PipeBarrier<PIPE_V>();
            Cast(inputRow, x, RoundMode::CAST_RINT, Hidden);
            PipeBarrier<PIPE_V>();
            Cast(x, inputRow, RoundMode::CAST_NONE, Hidden);
            PipeBarrier<PIPE_V>();
            Mul(x, x, gamma, Hidden);
            PipeBarrier<PIPE_V>();
            Cast(inputRow, x, RoundMode::CAST_RINT, Hidden);
            PipeBarrier<PIPE_V>();
        }
        if (count < RowsPerTile) {
            Duplicate(norm[count * Hidden].ReinterpretCast<uint16_t>(), uint16_t{0},
                      (RowsPerTile - count) * Hidden);
            PipeBarrier<PIPE_V>();
        }

        // Each vector repeat moves four 32-byte groups from ND into zN.
        constexpr uint32_t GroupsPerRepeat = 4;
        const CopyRepeatParams reorder{RowsPerTile, 1, GroupsPerRepeat * RowsPerTile, GroupsPerRepeat};
        for (uint32_t i = 0; i < RowsPerTile; ++i) {
            Copy(tiled[i * Lanes].ReinterpretCast<uint16_t>(),
                 norm[i * Hidden].ReinterpretCast<uint16_t>(),
                 GroupsPerRepeat * Lanes, Groups / GroupsPerRepeat, reorder);
        }
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        if (count != 0) {
            DataCopy(hiddenGm[row * Hidden], sum, count * Hidden);
        }
        const DataCopyParams store{Groups, RowsPerTile, 0, PaddedRows - RowsPerTile};
        DataCopy(packedGm[row * Lanes], tiled, store);

        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
    }
#endif
}
