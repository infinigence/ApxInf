#include "kernel_operator.h"

using namespace AscendC;

namespace {
constexpr uint32_t Width = 1024;
constexpr uint32_t ScalarLanes = 8;
constexpr uint32_t VectorLanes = 64;
} // namespace

extern "C" __global__ __aicore__ void apxinf_gated_residual_adaptive_rms_bf16_910b(
    GM_ADDR residual, GM_ADDR update, GM_ADDR gate, GM_ADDR scale, GM_ADDR shift,
    GM_ADDR hidden, GM_ADDR normalized, float eps)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const uint32_t offset = GetBlockIdx() * Width;
    GlobalTensor<bfloat16_t> residualGm, updateGm, gateGm, hiddenGm, normalizedGm;
    GlobalTensor<float> scaleGm, shiftGm;
    residualGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(residual));
    updateGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(update));
    gateGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(gate));
    scaleGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(scale));
    shiftGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(shift));
    hiddenGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(hidden));
    normalizedGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(normalized));

    TPipe pipe;
    TBuf<TPosition::VECCALC> bf16Buffer, fp32Buffer;
    pipe.InitBuffer(bf16Buffer, 4 * Width * sizeof(bfloat16_t));
    pipe.InitBuffer(fp32Buffer, (6 * Width + 3 * ScalarLanes + VectorLanes) * sizeof(float));
    auto residualBf16 = bf16Buffer.Get<bfloat16_t>();
    auto updateBf16 = residualBf16[Width];
    auto gateBf16 = updateBf16[Width];
    auto hiddenBf16 = gateBf16[Width];
    auto x = fp32Buffer.Get<float>();
    auto work = x[Width];
    auto gateF32 = work[Width];
    auto scaleF32 = gateF32[Width];
    auto shiftF32 = scaleF32[Width];
    auto scratch = shiftF32[Width];
    auto mean = scratch[Width];
    auto one = mean[ScalarLanes];
    auto factor = one[ScalarLanes];
    auto broadcast = factor[ScalarLanes];

    DataCopy(residualBf16, residualGm[offset], Width);
    DataCopy(updateBf16, updateGm[offset], Width);
    DataCopy(gateBf16, gateGm, Width);
    DataCopy(scaleF32, scaleGm, Width);
    DataCopy(shiftF32, shiftGm, Width);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

    // The BF16 multiply and residual add each round before their next use.
    Cast(x, updateBf16, RoundMode::CAST_NONE, Width);
    Cast(gateF32, gateBf16, RoundMode::CAST_NONE, Width);
    PipeBarrier<PIPE_V>();
    Mul(x, x, gateF32, Width);
    PipeBarrier<PIPE_V>();
    Cast(updateBf16, x, RoundMode::CAST_RINT, Width);
    PipeBarrier<PIPE_V>();
    Cast(x, updateBf16, RoundMode::CAST_NONE, Width);
    Cast(work, residualBf16, RoundMode::CAST_NONE, Width);
    PipeBarrier<PIPE_V>();
    Add(x, work, x, Width);
    PipeBarrier<PIPE_V>();
    Cast(hiddenBf16, x, RoundMode::CAST_RINT, Width);
    PipeBarrier<PIPE_V>();
    Cast(x, hiddenBf16, RoundMode::CAST_NONE, Width);
    PipeBarrier<PIPE_V>();

    // RMS and both affine operations stay in FP32 until the final cast.
    Mul(work, x, x, Width);
    Duplicate(mean, 0.0f, ScalarLanes);
    Duplicate(one, 1.0f, ScalarLanes);
    PipeBarrier<PIPE_V>();
    ReduceSum(mean, work, scratch, Width);
    PipeBarrier<PIPE_V>();
    Muls(mean, mean, 1.0f / Width, ScalarLanes);
    PipeBarrier<PIPE_V>();
    Adds(mean, mean, eps, ScalarLanes);
    PipeBarrier<PIPE_V>();
    Sqrt(mean, mean, ScalarLanes);
    PipeBarrier<PIPE_V>();
    Div(factor, one, mean, ScalarLanes);
    PipeBarrier<PIPE_V>();
    Brcb(broadcast, factor, 1, {1, 8});
    PipeBarrier<PIPE_V>();
    Mul(x, x, broadcast, VectorLanes, Width / VectorLanes, {1, 1, 0, 8, 8, 0});
    PipeBarrier<PIPE_V>();
    Mul(x, x, scaleF32, Width);
    PipeBarrier<PIPE_V>();
    Add(x, x, shiftF32, Width);
    PipeBarrier<PIPE_V>();
    Cast(updateBf16, x, RoundMode::CAST_RINT, Width);

    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    DataCopy(hiddenGm[offset], hiddenBf16, Width);
    DataCopy(normalizedGm[offset], updateBf16, Width);
}
