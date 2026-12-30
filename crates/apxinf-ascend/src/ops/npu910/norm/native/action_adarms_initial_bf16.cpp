#include "kernel_operator.h"

using namespace AscendC;

namespace {
constexpr uint32_t Width = 1024;
constexpr uint32_t ScalarLanes = 8;
constexpr uint32_t VectorLanes = 64;
} // namespace

// Action input AdaRMS followed by layer 0's gated residual and post-RMS.
// The first stage is the FP32 RMS normalization that the generic path runs
// through CANN; both stages round to BF16 at the same observable points.
extern "C" __global__ __aicore__ void apxinf_action_adarms_initial_bf16_910b(
    GM_ADDR input, GM_ADDR gate,
    GM_ADDR scale0, GM_ADDR shift0, GM_ADDR scale1, GM_ADDR shift1,
    GM_ADDR hidden, GM_ADDR normalized, float eps)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const uint32_t offset = GetBlockIdx() * Width;
    GlobalTensor<bfloat16_t> inputGm, gateGm, hiddenGm, normalizedGm;
    GlobalTensor<float> scale0Gm, shift0Gm, scale1Gm, shift1Gm;
    inputGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(input));
    gateGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(gate));
    hiddenGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(hidden));
    normalizedGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(normalized));
    scale0Gm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(scale0));
    shift0Gm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(shift0));
    scale1Gm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(scale1));
    shift1Gm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(shift1));

    TPipe pipe;
    TBuf<TPosition::VECCALC> bf16Buffer, fp32Buffer;
    pipe.InitBuffer(bf16Buffer, 5 * Width * sizeof(bfloat16_t));
    pipe.InitBuffer(fp32Buffer, (8 * Width + 3 * ScalarLanes + VectorLanes) * sizeof(float));
    auto inputBf16 = bf16Buffer.Get<bfloat16_t>();
    auto gateBf16 = inputBf16[Width];
    auto normed0Bf16 = gateBf16[Width];
    auto hiddenBf16 = normed0Bf16[Width];
    auto normalizedBf16 = hiddenBf16[Width];
    auto x = fp32Buffer.Get<float>();
    auto work = x[Width];
    auto gateF32 = work[Width];
    auto scale0F32 = gateF32[Width];
    auto shift0F32 = scale0F32[Width];
    auto scale1F32 = shift0F32[Width];
    auto shift1F32 = scale1F32[Width];
    auto scratch = shift1F32[Width];
    auto mean = scratch[Width];
    auto one = mean[ScalarLanes];
    auto factor = one[ScalarLanes];
    auto broadcast = factor[ScalarLanes];

    DataCopy(inputBf16, inputGm[offset], Width);
    DataCopy(gateBf16, gateGm, Width);
    DataCopy(scale0F32, scale0Gm, Width);
    DataCopy(shift0F32, shift0Gm, Width);
    DataCopy(scale1F32, scale1Gm, Width);
    DataCopy(shift1F32, shift1Gm, Width);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

    Duplicate(one, 1.0f, ScalarLanes);

    // Stage 0: FP32 RMSNorm with the layer's input scale, then shift.
    Cast(x, inputBf16, RoundMode::CAST_NONE, Width);
    PipeBarrier<PIPE_V>();
    Mul(work, x, x, Width);
    Duplicate(mean, 0.0f, ScalarLanes);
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
    Mul(x, x, scale0F32, Width);
    PipeBarrier<PIPE_V>();
    Add(x, x, shift0F32, Width);
    PipeBarrier<PIPE_V>();
    Cast(normed0Bf16, x, RoundMode::CAST_RINT, Width);
    PipeBarrier<PIPE_V>();

    // Stage 1: layer 0's gated residual with the widened input norm.
    Cast(x, normed0Bf16, RoundMode::CAST_NONE, Width);
    Cast(gateF32, gateBf16, RoundMode::CAST_NONE, Width);
    PipeBarrier<PIPE_V>();
    Mul(x, x, gateF32, Width);
    PipeBarrier<PIPE_V>();
    Cast(normed0Bf16, x, RoundMode::CAST_RINT, Width);
    PipeBarrier<PIPE_V>();
    Cast(x, normed0Bf16, RoundMode::CAST_NONE, Width);
    Cast(work, inputBf16, RoundMode::CAST_NONE, Width);
    PipeBarrier<PIPE_V>();
    Add(x, work, x, Width);
    PipeBarrier<PIPE_V>();
    Cast(hiddenBf16, x, RoundMode::CAST_RINT, Width);
    PipeBarrier<PIPE_V>();
    Cast(x, hiddenBf16, RoundMode::CAST_NONE, Width);
    PipeBarrier<PIPE_V>();

    Mul(work, x, x, Width);
    Duplicate(mean, 0.0f, ScalarLanes);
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
    Mul(x, x, scale1F32, Width);
    PipeBarrier<PIPE_V>();
    Add(x, x, shift1F32, Width);
    PipeBarrier<PIPE_V>();
    Cast(normalizedBf16, x, RoundMode::CAST_RINT, Width);

    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    DataCopy(hiddenGm[offset], hiddenBf16, Width);
    DataCopy(normalizedGm[offset], normalizedBf16, Width);
}
