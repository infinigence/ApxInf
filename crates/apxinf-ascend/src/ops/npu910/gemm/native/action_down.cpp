#include "kernel_operator.h"

using namespace AscendC;
namespace {
constexpr int kRows = 50;
constexpr int kPaddedRows = 64;
constexpr int kInner = 4096;
constexpr int kWidth = 1024;
constexpr int kColumns = 128;
constexpr int kKPerCore = kInner / 2;
constexpr int kNParts = kWidth / kColumns;
constexpr int kFractalElements = 16 * 16;
constexpr int kBankElements = 32 * 1024 / sizeof(bfloat16_t);
constexpr int kEventBase = 6;
constexpr int kPanelK = 256;
constexpr int kPanelSlots = 4;
constexpr int kPanelEventBase = 4;
constexpr int kInnerStep = 128;

__aicore__ inline void Project(GM_ADDR activation, GM_ADDR weight, GM_ADDR partials) {
    constexpr int kPanelElements = kColumns * kPanelK;
    constexpr int kActivationPanelElements = kPaddedRows * kPanelK;
    constexpr int kPanelCount = kKPerCore / kPanelK;
    const int block = GetBlockIdx();
    const int column = block % kNParts * kColumns;
    const int split = block / kNParts;

    GlobalTensor<bfloat16_t> a, b;
    GlobalTensor<float> c;
    a.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(activation) + split * kKPerCore);
    b.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(weight) +
                      column * kInner + split * kKPerCore * kColumns);
    c.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(partials) + split * kWidth + column);

    constexpr int kActivationElements = kPanelSlots * kActivationPanelElements;
    constexpr int kWeightElements = kPanelSlots * kPanelElements;
    constexpr int kActivationBytes = kActivationElements * sizeof(bfloat16_t);
    static_assert(kActivationBytes + kWeightElements * sizeof(bfloat16_t) <= 512 * 1024);
    InitSocState();
    // A1 and B1 share L1. A2, B2 and CO1 are separate buffers.
    const LocalTensor<bfloat16_t> a1(TPosition::A1, 0, kActivationElements);
    const LocalTensor<bfloat16_t> b1(TPosition::B1, kActivationBytes, kWeightElements);
    const LocalTensor<bfloat16_t> a2(TPosition::A2, 0, 2 * kBankElements);
    const LocalTensor<bfloat16_t> b2(TPosition::B2, 0, 2 * kBankElements);
    const LocalTensor<float> accumulator(TPosition::CO1, 0, kPaddedRows * kColumns);

    const Nd2NzParams copyA{1, kRows, kPanelK, 0, kInner, kPaddedRows, 1, 0};
    for (int slot = 0; slot < kPanelSlots; ++slot) {
        SetFlag<HardEvent::MTE1_MTE2>(kPanelEventBase + slot);
    }
    for (int slot = 0; slot < 2; ++slot) {
        SetFlag<HardEvent::M_MTE1>(kEventBase + slot);
    }
    LoadData3DParamsV2<bfloat16_t> loadA;
    loadA.l1H = 1;
    loadA.l1W = kPaddedRows;
    loadA.channelSize = kPanelK;
    loadA.kExtension = kInnerStep;
    loadA.mExtension = kPaddedRows;
    // The prepared weight stores each BF16 fractal in L0B order.
    const LoadData2DParams loadB{0, kColumns * kInnerStep / kFractalElements, 1, 0, 0, false, 0};
    // Queue weight and activation DMA ahead of the current Cube panel.
    constexpr int kPrefetch = kPanelSlots - 1;
    for (int tick = 0; tick < kPanelCount + kPrefetch; ++tick) {
        if (tick < kPanelCount) {
            const int slot = tick % kPanelSlots;
            WaitFlag<HardEvent::MTE1_MTE2>(kPanelEventBase + slot);
            // Start the larger contiguous weight transfer before the strided activation copy.
            DataCopy(b1[slot * kPanelElements], b[tick * kPanelElements], kPanelElements);
            DataCopy(a1[slot * kActivationPanelElements], a[tick * kPanelK], copyA);
            SetFlag<HardEvent::MTE2_MTE1>(kPanelEventBase + slot);
        }
        if (tick < kPrefetch) continue;
        const int panel = tick - kPrefetch;
        const int bank = panel % kPanelSlots;
        WaitFlag<HardEvent::MTE2_MTE1>(kPanelEventBase + bank);
        for (int offset = 0; offset < kPanelK; offset += kInnerStep) {
            const int k = panel * kPanelK + offset;
            const int slot = k / kInnerStep % 2;
            const auto aTile = a2[slot * kBankElements];
            const auto bTile = b2[slot * kBankElements];
            WaitFlag<HardEvent::M_MTE1>(kEventBase + slot);
            loadA.kStartPt = offset;
            LoadData(aTile, a1[bank * kActivationPanelElements], loadA);
            LoadData(bTile, b1[bank * kPanelElements + offset * kColumns], loadB);
            SetFlag<HardEvent::MTE1_M>(kEventBase + slot);
            WaitFlag<HardEvent::MTE1_M>(kEventBase + slot);
            // Publish each accumulator fractal to Fixpipe on the final K step.
            const uint8_t unitFlag = k + kInnerStep == kKPerCore ? 3 : 2;
            Mmad(accumulator, aTile, bTile,
                 MmadParams{kRows, kColumns, kInnerStep, unitFlag, false, k == 0});
            SetFlag<HardEvent::M_MTE1>(kEventBase + slot);
        }
        SetFlag<HardEvent::MTE1_MTE2>(kPanelEventBase + bank);
    }
    // Both FP32 partials of a row remain adjacent for the Vector merge.
    Fixpipe(c, accumulator, FixpipeParamsV220{kColumns, kRows, kPaddedRows, 2 * kWidth,
                                             false, QuantMode_t::NoQuant, 0, 1, 0, 0, 3});
    for (int slot = 0; slot < kPanelSlots; ++slot) {
        WaitFlag<HardEvent::MTE1_MTE2>(kPanelEventBase + slot);
    }
    for (int slot = 0; slot < 2; ++slot) {
        WaitFlag<HardEvent::M_MTE1>(kEventBase + slot);
    }
}
} // namespace

extern "C" __global__ __aicore__ void pi05_action_down_split_k(
    GM_ADDR activation, GM_ADDR weight, GM_ADDR partials) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    Project(activation, weight, partials);
}

#ifndef ASCENDC_CPU_DEBUG
extern "C" void launch_pi05_action_down_split_k(
    void* stream, void* activation, void* weight, void* partials) {
    pi05_action_down_split_k<<<2 * kNParts, nullptr, stream>>>(activation, weight, partials);
}
#endif
