#include "kernel_operator.h"

using namespace AscendC;

namespace {
constexpr uint32_t kRows = 50;
constexpr uint32_t kRowsPerBlock = 2;
constexpr uint32_t kCols = 1024;
constexpr uint32_t kBlockElems = kCols * kRowsPerBlock;
constexpr uint32_t kScalarLanes = 32 / sizeof(float);
} // namespace

extern "C" __global__ __aicore__ void apxinf_ada_gate_residual_rms_norm_910b(
    GM_ADDR input, GM_ADDR residual, GM_ADDR gate, GM_ADDR style, GM_ADDR hidden,
    GM_ADDR normalized, float eps)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);

    GlobalTensor<bfloat16_t> inputGm, residualGm, gateGm, styleGm, hiddenGm, normGm;
    inputGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(input), kRows * kCols);
    residualGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(residual), kRows * kCols);
    gateGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(gate), kCols);
    styleGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(style), 2 * kCols);
    hiddenGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(hidden), kRows * kCols);
    normGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(normalized), kRows * kCols);

    TPipe pipe;
    TBuf<TPosition::VECCALC> bf16Buf, fp32Buf;
    pipe.InitBuffer(bf16Buf, (4 * kBlockElems + 3 * kCols) * sizeof(bfloat16_t));
    pipe.InitBuffer(fp32Buf, (7 * kCols + kScalarLanes) * sizeof(float));
    auto inputBf16 = bf16Buf.Get<bfloat16_t>();
    auto residualBf16 = inputBf16[kBlockElems];
    auto hiddenBf16 = residualBf16[kBlockElems];
    auto normBf16 = hiddenBf16[kBlockElems];
    auto styleBf16 = normBf16[kBlockElems];

    auto gateF32 = fp32Buf.Get<float>();
    auto scaleF32 = gateF32[kCols];
    auto shiftF32 = scaleF32[kCols];
    auto x = shiftF32[kCols];
    auto work = x[kCols];
    auto residualF32 = work[kCols];
    auto reduceScratch = residualF32[kCols];
    auto mean = reduceScratch[kCols];

    const uint32_t offset = GetBlockIdx() * kBlockElems;
    DataCopy(inputBf16, inputGm[offset], kBlockElems);
    DataCopy(residualBf16, residualGm[offset], kBlockElems);
    DataCopy(styleBf16, gateGm, kCols);
    DataCopy(styleBf16[kCols], styleGm, 2 * kCols);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

    Cast(gateF32, styleBf16, RoundMode::CAST_NONE, 3 * kCols);
    Duplicate(mean, 0.0f, kScalarLanes);
    for (uint32_t row = 0; row < kBlockElems; row += kCols) {
        Cast(x, inputBf16[row], RoundMode::CAST_NONE, kCols);
        Cast(residualF32, residualBf16[row], RoundMode::CAST_NONE, kCols);
        PipeBarrier<PIPE_V>();
        Mul(work, x, gateF32, kCols);
        PipeBarrier<PIPE_V>();
        Add(x, work, residualF32, kCols);
        PipeBarrier<PIPE_V>();
        Cast(hiddenBf16[row], x, RoundMode::CAST_RINT, kCols);
        PipeBarrier<PIPE_V>();

        // The unfused operators consume rounded BF16 residual, RMS and scale results.
        Cast(x, hiddenBf16[row], RoundMode::CAST_NONE, kCols);
        PipeBarrier<PIPE_V>();
        Mul(work, x, x, kCols);
        PipeBarrier<PIPE_V>();
        ReduceSum(mean, work, reduceScratch, kCols);
        PipeBarrier<PIPE_V>();
        Muls(mean, mean, 1.0f / kCols, kScalarLanes);
        PipeBarrier<PIPE_V>();
        Adds(mean, mean, eps, kScalarLanes);
        PipeBarrier<PIPE_V>();
        auto invRms = reduceScratch;
        Rsqrt(invRms, mean, kScalarLanes);
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);
        // Refine the hardware estimate before rounding the normalized activations.
        const float estimate = invRms.GetValue(0);
        const float rstd = estimate == 0.0f
            ? estimate
            : estimate * (1.5f - (0.5f * mean.GetValue(0) * estimate) * estimate);
        Muls(work, x, rstd, kCols);
        PipeBarrier<PIPE_V>();
        Cast(normBf16[row], work, RoundMode::CAST_RINT, kCols);
        PipeBarrier<PIPE_V>();
        Cast(x, normBf16[row], RoundMode::CAST_NONE, kCols);
        PipeBarrier<PIPE_V>();
        Mul(work, x, scaleF32, kCols);
        PipeBarrier<PIPE_V>();
        Add(x, x, work, kCols);
        PipeBarrier<PIPE_V>();
        Cast(normBf16[row], x, RoundMode::CAST_RINT, kCols);
        PipeBarrier<PIPE_V>();
        Cast(x, normBf16[row], RoundMode::CAST_NONE, kCols);
        PipeBarrier<PIPE_V>();
        Add(work, x, shiftF32, kCols);
        PipeBarrier<PIPE_V>();
        Cast(normBf16[row], work, RoundMode::CAST_RINT, kCols);
        PipeBarrier<PIPE_V>();
        Duplicate(mean, 0.0f, kScalarLanes);
    }

    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    DataCopy(hiddenGm[offset], hiddenBf16, kBlockElems);
    DataCopy(normGm[offset], normBf16, kBlockElems);
}
