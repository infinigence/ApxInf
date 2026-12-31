#include "kernel_operator.h"

using namespace AscendC;
namespace {
constexpr int kQueryRows = 400;
constexpr int kCacheRows = 1024;
constexpr int kHeadDim = 256;
constexpr int kStep = 128;
constexpr int kPanel = 256;
constexpr int kL0BankElements = 32 * 1024 / sizeof(bfloat16_t);
constexpr int kEventBase = 6;
static_assert(kCacheRows % kPanel == 0 && kPanel == 2 * kStep);
template<int kTileRows, int kTileCols>
__aicore__ inline void Project(
    GM_ADDR probabilities, GM_ADDR values, GM_ADDR output) {
    static_assert(kTileRows * kStep <= kL0BankElements);
    static_assert(kTileCols * kStep <= kL0BankElements);
    constexpr int kColParts = kHeadDim / kTileCols;
    const int row = GetBlockIdx() / kColParts * kTileRows;
    const int col = GetBlockIdx() % kColParts * kTileCols;
    // Both full and final row groups are multiples of the Cube alignment.
    const uint16_t rows = kQueryRows - row < kTileRows ? kQueryRows - row : kTileRows;

    GlobalTensor<bfloat16_t> p, v, out;
    p.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(probabilities) + row * kCacheRows);
    v.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(values) + col * kCacheRows);
    out.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(output) + row * kHeadDim + col);

    constexpr int kProbabilityElements = 2 * kTileRows * kPanel;
    constexpr int kValueElements = 2 * kTileCols * kPanel;
    constexpr int kValueOffset = kProbabilityElements * sizeof(bfloat16_t);
    static_assert(kValueOffset + kValueElements * sizeof(bfloat16_t) <= 512 * 1024);
    InitSocState();
    const LocalTensor<bfloat16_t> a1(TPosition::A1, 0, kProbabilityElements);
    const LocalTensor<bfloat16_t> b1(TPosition::B1, kValueOffset, kValueElements);
    const LocalTensor<bfloat16_t> a2(TPosition::A2, 0, 2 * kL0BankElements);
    const LocalTensor<bfloat16_t> b2(TPosition::B2, 0, 2 * kL0BankElements);
    const LocalTensor<float> accumulator(TPosition::CO1, 0, kTileRows * kTileCols);

    const Nd2NzParams copyA{1, rows, kPanel, 0, kCacheRows, rows, 1, 0};
    // Each BF16 NZ plane occupies one 32-byte block per cache row.
    const DataCopyParams copyB{kTileCols / 16, kPanel, kCacheRows - kPanel, 0};
    for (int bank = 0; bank < 2; ++bank) {
        SetFlag<HardEvent::MTE1_MTE2>(kEventBase + bank);
        SetFlag<HardEvent::M_MTE1>(kEventBase + bank);
    }

    LoadData3DParamsV2<bfloat16_t> loadA;
    loadA.l1H = 1;
    loadA.l1W = rows;
    loadA.channelSize = kPanel;
    loadA.kExtension = kStep;
    loadA.mExtension = rows;

    // Prime the right-hand feature-map register for the contiguous NZ planes.
    const uint8_t noPadding[4] = {};
    SetFmatrix(1, kPanel, noPadding, FmatrixMode::FMATRIX_RIGHT);
    LoadData3DParamsV2<bfloat16_t> loadB;
    loadB.l1H = 1;
    loadB.l1W = kPanel;
    loadB.fMatrixCtrl = true;
    loadB.channelSize = kTileCols;
    loadB.kExtension = kTileCols;
    loadB.mExtension = kStep;

    // Stage the next panel before consuming the previous one. L1 banks
    // become reusable after MTE1 finishes reading them.
    constexpr int panelCount = kCacheRows / kPanel;
#pragma unroll
    for (int tick = 0; tick <= panelCount; ++tick) {
        if (tick < panelCount) {
            const int bank = tick % 2;
            WaitFlag<HardEvent::MTE1_MTE2>(kEventBase + bank);
            DataCopy(a1[bank * rows * kPanel], p[tick * kPanel], copyA);
            DataCopy(b1[bank * kTileCols * kPanel], v[tick * kPanel * 16], copyB);
            SetFlag<HardEvent::MTE2_MTE1>(kEventBase + bank);
        }
        if (tick == 0) continue;
        const int panel = tick - 1;
        const int bank = panel % 2;
        WaitFlag<HardEvent::MTE2_MTE1>(kEventBase + bank);
#pragma unroll
        for (int offset = 0; offset < kPanel; offset += kStep) {
            const int slot = offset / kStep;
            const auto aTile = a2[slot * kL0BankElements];
            const auto bTile = b2[slot * kL0BankElements];
            WaitFlag<HardEvent::M_MTE1>(kEventBase + slot);
            loadA.kStartPt = offset;
            loadB.mStartPt = offset;
            LoadData(aTile, a1[bank * rows * kPanel], loadA);
            LoadData(bTile, b1[bank * kTileCols * kPanel], loadB);
            SetFlag<HardEvent::MTE1_M>(kEventBase + slot);
            WaitFlag<HardEvent::MTE1_M>(kEventBase + slot);
            // Let Fixpipe consume each completed accumulator fractal.
            const uint8_t unitFlag = panel + 1 == panelCount && offset + kStep == kPanel ? 3 : 2;
            Mmad(accumulator, aTile, bTile,
                 MmadParams{rows, kTileCols, kStep, unitFlag, false, panel == 0 && offset == 0});
            SetFlag<HardEvent::M_MTE1>(kEventBase + slot);
        }
        SetFlag<HardEvent::MTE1_MTE2>(kEventBase + bank);
    }

    Fixpipe(out, accumulator,
            FixpipeParamsV220{kTileCols, rows, rows, kHeadDim,
                             false, QuantMode_t::F322BF16, 0, 1, 0, 0, 3});
    for (int bank = 0; bank < 2; ++bank) {
        WaitFlag<HardEvent::MTE1_MTE2>(kEventBase + bank);
        WaitFlag<HardEvent::M_MTE1>(kEventBase + bank);
    }
}
} // namespace

extern "C" __global__ __aicore__ void pi05_padded_small_mqa_pv(
    GM_ADDR probabilities, GM_ADDR values, GM_ADDR output) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    if (GetBlockNum() == 10) {
        Project<80, 128>(probabilities, values, output);
    } else {
        Project<112, 64>(probabilities, values, output);
    }
}
