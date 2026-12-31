#include "kernel_operator.h"

using namespace AscendC;
namespace {
constexpr int kRows = 50;
constexpr int kPaddedRows = 64;
constexpr int kInner = 1024;
constexpr int kWidth = 8192;
constexpr int kColumnsPerCore = 512;
constexpr int kFractal = 16;
constexpr int kFractalElements = kFractal * kFractal;
constexpr int kL0BankElements = 32 * 1024 / sizeof(bfloat16_t);
constexpr int kEventBase = 6;
constexpr int kTileColumns = 256;
constexpr int kInnerStep = 64;
constexpr int kWeightPanelK = 256;

__aicore__ inline void ProjectPanels(GM_ADDR activation, GM_ADDR weight, GM_ADDR output,
                                    bool tileMajor) {
    constexpr int kPanelSlots = 3;
    constexpr int kLookahead = kPanelSlots - 1;
    constexpr int kPanelElements = kTileColumns * kWeightPanelK;
    constexpr int kPanelsPerTile = kInner / kWeightPanelK;
    constexpr int kTilesPerCore = kColumnsPerCore / kTileColumns;
    constexpr int kPanelCount = kTilesPerCore * kPanelsPerTile;
    constexpr int kAccumulatorElements = kPaddedRows * kTileColumns;
    static_assert((kPaddedRows * kInner + kPanelSlots * kPanelElements) * sizeof(bfloat16_t)
                  <= 512 * 1024);
    const int blockColumn = GetBlockIdx() * kColumnsPerCore;

    GlobalTensor<bfloat16_t> a, b, c;
    a.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(activation));
    b.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(weight) + blockColumn * kInner);
    c.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(output) +
                      (tileMajor ? blockColumn * kRows : blockColumn));
    const int outputStride = tileMajor ? kColumnsPerCore : kWidth;

    constexpr int kActivationElements = kPaddedRows * kInner;
    constexpr int kActivationBytes = kActivationElements * sizeof(bfloat16_t);
    InitSocState();
    // A1 and B1 share L1. The A2, B2 and CO1 positions each have a separate buffer.
    const LocalTensor<bfloat16_t> a1(TPosition::A1, 0, kActivationElements);
    const LocalTensor<bfloat16_t> b1(TPosition::B1, kActivationBytes, kPanelSlots * kPanelElements);
    const LocalTensor<bfloat16_t> a2(TPosition::A2, 0, 2 * kL0BankElements);
    const LocalTensor<bfloat16_t> b2(TPosition::B2, 0, 2 * kL0BankElements);
    const LocalTensor<float> accumulators(TPosition::CO1, 0, kTilesPerCore * kAccumulatorElements);

    const Nd2NzParams copyA{1, kRows, kInner, 0, kInner, kPaddedRows, 1, 0};
    for (int slot = 0; slot < 2; ++slot) {
        SetFlag<HardEvent::M_MTE1>(kEventBase + slot);
    }
    for (int slot = 0; slot < kPanelSlots; ++slot) {
        SetFlag<HardEvent::MTE1_MTE2>(slot);
    }
    LoadData3DParamsV2<bfloat16_t> loadA;
    loadA.l1H = 1;
    loadA.l1W = kPaddedRows;
    loadA.channelSize = kInner;
    loadA.kExtension = kInnerStep;
    loadA.mExtension = kPaddedRows;
    // The prepared BF16 weights use the L0B order within each column tile.
    const LoadData2DParams loadB{0, kTileColumns * kInnerStep / kFractalElements, 1, 0, 0, false, 0};
    for (int tick = 0; tick < kPanelCount + kLookahead; ++tick) {
        if (tick < kPanelCount) {
            const int bank = tick % kPanelSlots;
            WaitFlag<HardEvent::MTE1_MTE2>(bank);
            DataCopy(b1[bank * kPanelElements], b[tick * kPanelElements], kPanelElements);
            // Start the weight stream before converting the shared activation to NZ.
            // The first panel's ready event covers both copies.
            if (tick == 0) {
                DataCopy(a1, a, copyA);
            }
            SetFlag<HardEvent::MTE2_MTE1>(bank);
        }
        if (tick < kLookahead) continue;
        const int panel = tick - kLookahead;
        const int bank = panel % kPanelSlots;
        const int colTile = panel / kPanelsPerTile;
        const int panelStart = panel % kPanelsPerTile * kWeightPanelK;
        const auto cTile = accumulators[colTile * kAccumulatorElements];
        WaitFlag<HardEvent::MTE2_MTE1>(bank);
        for (int offset = 0; offset < kWeightPanelK; offset += kInnerStep) {
            const int k = panelStart + offset;
            const int slot = k / kInnerStep % 2;
            auto aTile = a2[slot * kL0BankElements];
            auto bTile = b2[slot * kL0BankElements];
            WaitFlag<HardEvent::M_MTE1>(kEventBase + slot);
            loadA.kStartPt = k;
            LoadData(aTile, a1, loadA);
            LoadData(bTile, b1[bank * kPanelElements + offset * kTileColumns], loadB);
            SetFlag<HardEvent::MTE1_M>(kEventBase + slot);
            WaitFlag<HardEvent::MTE1_M>(kEventBase + slot);
            // Publish each accumulator fractal on the final K step.
            const uint8_t unitFlag = k + kInnerStep == kInner ? 3 : 2;
            Mmad(cTile, aTile, bTile,
                 MmadParams{kRows, kTileColumns, kInnerStep, unitFlag, false, k == 0});
            SetFlag<HardEvent::M_MTE1>(kEventBase + slot);
        }
        SetFlag<HardEvent::MTE1_MTE2>(bank);
        if (panelStart + kWeightPanelK == kInner) {
            Fixpipe(c[colTile * kTileColumns], cTile,
                    FixpipeParamsV220{kTileColumns, kRows, kPaddedRows,
                                     static_cast<uint32_t>(outputStride), false,
                                     QuantMode_t::F322BF16, 0, 1, 0, 0, 3});
        }
    }
    // Both stores have been issued and neither accumulator is reused.
    SetFlag<HardEvent::FIX_M>(kEventBase);
    WaitFlag<HardEvent::FIX_M>(kEventBase);
    for (int slot = 0; slot < kPanelSlots; ++slot) {
        WaitFlag<HardEvent::MTE1_MTE2>(slot);
    }
    for (int slot = 0; slot < 2; ++slot) {
        WaitFlag<HardEvent::M_MTE1>(kEventBase + slot);
    }
}
} // namespace

extern "C" __global__ __aicore__ void action_gate_up_bf16(
    GM_ADDR activation, GM_ADDR weight, GM_ADDR output, bool tileMajor) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    ProjectPanels(activation, weight, output, tileMajor);
}

#ifndef ASCENDC_CPU_DEBUG
extern "C" void launch_action_gate_up_bf16(
    void* stream, void* activation, void* weight, void* output, bool tileMajor) {
    action_gate_up_bf16<<<kWidth / kColumnsPerCore, nullptr, stream>>>(activation, weight, output, tileMajor);
}
#endif
