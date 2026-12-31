#include "kernel_operator.h"

using namespace AscendC;

namespace {
constexpr uint32_t Width = 1024;
constexpr uint32_t ScalarLanes = 8;
constexpr uint32_t VectorLanes = 64;
} // namespace

// Two consecutive gated-residual adaptive-RMS stages for one Action row.
// Stage 0 matches apxinf_gated_residual_adaptive_rms_bf16_910b for the
// post-MLP residual of layer i. Its BF16 outputs feed stage 1 directly in UB,
// matching the separate kernel write/read for layer i+1's first residual.
extern "C" __global__ __aicore__ void apxinf_action_adarms_pair_bf16_910b(
    GM_ADDR residual, GM_ADDR update,
    GM_ADDR gate0, GM_ADDR scale0, GM_ADDR shift0,
    GM_ADDR gate1, GM_ADDR scale1, GM_ADDR shift1,
    GM_ADDR hidden, GM_ADDR normalized, float eps)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const uint32_t offset = GetBlockIdx() * Width;
    GlobalTensor<bfloat16_t> residualGm, updateGm, gate0Gm, gate1Gm, hiddenGm, normalizedGm;
    GlobalTensor<float> scale0Gm, shift0Gm, scale1Gm, shift1Gm;
    residualGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(residual));
    updateGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(update));
    gate0Gm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(gate0));
    gate1Gm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(gate1));
    hiddenGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(hidden));
    normalizedGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(normalized));
    scale0Gm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(scale0));
    shift0Gm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(shift0));
    scale1Gm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(scale1));
    shift1Gm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(shift1));

    TPipe pipe;
    TBuf<TPosition::VECCALC> bf16Buffer, fp32Buffer;
    pipe.InitBuffer(bf16Buffer, 8 * Width * sizeof(bfloat16_t));
    pipe.InitBuffer(fp32Buffer, (8 * Width + 3 * ScalarLanes + VectorLanes) * sizeof(float));
    auto residualBf16 = bf16Buffer.Get<bfloat16_t>();
    auto updateBf16 = residualBf16[Width];
    auto gate0Bf16 = updateBf16[Width];
    auto gate1Bf16 = gate0Bf16[Width];
    auto hiddenABf16 = gate1Bf16[Width];
    auto normedABf16 = hiddenABf16[Width];
    auto hiddenBf16 = normedABf16[Width];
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

    DataCopy(residualBf16, residualGm[offset], Width);
    DataCopy(updateBf16, updateGm[offset], Width);
    DataCopy(gate0Bf16, gate0Gm, Width);
    DataCopy(gate1Bf16, gate1Gm, Width);
    DataCopy(scale0F32, scale0Gm, Width);
    DataCopy(shift0F32, shift0Gm, Width);
    DataCopy(scale1F32, scale1Gm, Width);
    DataCopy(shift1F32, shift1Gm, Width);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

    Duplicate(one, 1.0f, ScalarLanes);

    // Stage 0: post-MLP gated residual and the next layer's input RMSNorm.
    Cast(x, updateBf16, RoundMode::CAST_NONE, Width);
    Cast(gateF32, gate0Bf16, RoundMode::CAST_NONE, Width);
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
    Cast(hiddenABf16, x, RoundMode::CAST_RINT, Width);
    PipeBarrier<PIPE_V>();
    Cast(x, hiddenABf16, RoundMode::CAST_NONE, Width);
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
    Cast(normedABf16, x, RoundMode::CAST_RINT, Width);
    PipeBarrier<PIPE_V>();

    // Stage 1: next layer's first gated residual and post-attention RMSNorm.
    Cast(x, normedABf16, RoundMode::CAST_NONE, Width);
    Cast(gateF32, gate1Bf16, RoundMode::CAST_NONE, Width);
    PipeBarrier<PIPE_V>();
    Mul(x, x, gateF32, Width);
    PipeBarrier<PIPE_V>();
    Cast(normedABf16, x, RoundMode::CAST_RINT, Width);
    PipeBarrier<PIPE_V>();
    Cast(x, normedABf16, RoundMode::CAST_NONE, Width);
    Cast(work, hiddenABf16, RoundMode::CAST_NONE, Width);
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
