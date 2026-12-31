#include "kernel_operator.h"

using namespace AscendC;

namespace {
constexpr int kRows = 50;
constexpr int kPaddedRows = 64;
constexpr int kInner = 2048;
constexpr int kWidth = 1024;
constexpr int kFractalElements = 16 * 16;
constexpr int kBankElements = 32 * 1024 / sizeof(bfloat16_t);
constexpr int kL0EventBase = 6;
constexpr int kPanelEventBase = 3;
constexpr int kColumns = 64;
constexpr int kPanelK = 512;
constexpr int kStep = 256;
constexpr int kSlots = 3;
constexpr int kPrefetch = kSlots - 1;
static_assert(kColumns * kStep <= kBankElements);
static_assert(kPaddedRows * kStep <= kBankElements);
static_assert(kInner % kPanelK == 0 && kPanelK % kStep == 0);

__aicore__ inline void Project(GM_ADDR activation, GM_ADDR weight, GM_ADDR output) {
    constexpr int kPanelElements = kColumns * kPanelK;
    constexpr int kActivationPanelElements = kPaddedRows * kPanelK;
    constexpr int kPanelCount = kInner / kPanelK;
    const int column = GetBlockIdx() * kColumns;

    GlobalTensor<bfloat16_t> a, b, c;
    a.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(activation));
    b.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(weight) +
                      column * kInner);
    c.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(output) + column);

    constexpr int kActivationElements = kSlots * kActivationPanelElements;
    constexpr int kWeightElements = kSlots * kPanelElements;
    constexpr int kL0Elements = 2 * kBankElements;
    constexpr int kActivationBytes = kActivationElements * sizeof(bfloat16_t);
    static_assert(kActivationBytes + kWeightElements * sizeof(bfloat16_t) <= 512 * 1024);
    InitSocState();
    // The A1 and B1 panels share L1; the L0 operands have separate banks.
    const LocalTensor<bfloat16_t> a1(TPosition::A1, 0, kActivationElements);
    const LocalTensor<bfloat16_t> b1(TPosition::B1, kActivationBytes, kWeightElements);
    const LocalTensor<bfloat16_t> a2(TPosition::A2, 0, kL0Elements);
    const LocalTensor<bfloat16_t> b2(TPosition::B2, 0, kL0Elements);
    const LocalTensor<float> accumulator(TPosition::CO1, 0, kPaddedRows * kColumns);

    const Nd2NzParams copyA{1, kRows, kPanelK, 0, kInner, kPaddedRows, 1, 0};
    for (int slot = 0; slot < kSlots; ++slot) {
        SetFlag<HardEvent::MTE1_MTE2>(kPanelEventBase + slot);
    }
    for (int slot = 0; slot < 2; ++slot) {
        SetFlag<HardEvent::M_MTE1>(kL0EventBase + slot);
    }
    LoadData3DParamsV2<bfloat16_t> loadA;
    loadA.l1H = 1;
    loadA.l1W = kPaddedRows;
    loadA.channelSize = kPanelK;
    loadA.kExtension = kStep;
    loadA.mExtension = kPaddedRows;
    // The prepared weight stores each BF16 fractal in L0B order.
    const LoadData2DParams loadB{0, kColumns * kStep / kFractalElements, 1, 0, 0, false, 0};
    // Keep two panels queued while Cube consumes the current L1 panel.
    for (int tick = 0; tick < kPanelCount + kPrefetch; ++tick) {
        if (tick < kPanelCount) {
            const int slot = tick % kSlots;
            WaitFlag<HardEvent::MTE1_MTE2>(kPanelEventBase + slot);
            // Start the larger contiguous weight transfer before the strided activation copy.
            DataCopy(b1[slot * kPanelElements], b[tick * kPanelElements], kPanelElements);
            DataCopy(a1[slot * kActivationPanelElements], a[tick * kPanelK], copyA);
            SetFlag<HardEvent::MTE2_MTE1>(kPanelEventBase + slot);
        }
        if (tick < kPrefetch) continue;
        const int panel = tick - kPrefetch;
        const int bank = panel % kSlots;
        WaitFlag<HardEvent::MTE2_MTE1>(kPanelEventBase + bank);
        for (int offset = 0; offset < kPanelK; offset += kStep) {
            const int k = panel * kPanelK + offset;
            const int slot = k / kStep % 2;
            const auto aTile = a2[slot * kBankElements];
            const auto bTile = b2[slot * kBankElements];
            WaitFlag<HardEvent::M_MTE1>(kL0EventBase + slot);
            loadA.kStartPt = offset;
            LoadData(aTile, a1[bank * kActivationPanelElements], loadA);
            LoadData(bTile, b1[bank * kPanelElements + offset * kColumns], loadB);
            SetFlag<HardEvent::MTE1_M>(kL0EventBase + slot);
            WaitFlag<HardEvent::MTE1_M>(kL0EventBase + slot);
            // Fixpipe can consume each accumulator fractal after the last K step.
            const uint8_t flag = k + kStep == kInner ? 3 : 2;
            Mmad(accumulator, aTile, bTile, MmadParams{kRows, kColumns, kStep, flag, false, k == 0});
            SetFlag<HardEvent::M_MTE1>(kL0EventBase + slot);
        }
        SetFlag<HardEvent::MTE1_MTE2>(kPanelEventBase + bank);
    }
    // Write the complete projection with BF16 rounding.
    Fixpipe(c, accumulator, FixpipeParamsV220{kColumns, kRows, kPaddedRows, kWidth,
                                             false, QuantMode_t::F322BF16, 0, 1, 0, 0, 3});
    for (int slot = 0; slot < kSlots; ++slot) {
        WaitFlag<HardEvent::MTE1_MTE2>(kPanelEventBase + slot);
    }
    for (int slot = 0; slot < 2; ++slot) {
        WaitFlag<HardEvent::M_MTE1>(kL0EventBase + slot);
    }
}
} // namespace

extern "C" __global__ __aicore__ void pi05_action_attention_output(
    GM_ADDR activation, GM_ADDR weight, GM_ADDR output) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    Project(activation, weight, output);
}
