#include "kernel_operator.h"

using namespace AscendC;
#include "geglu_pipelined.h"

namespace {
constexpr uint32_t kRows = 50;
constexpr uint32_t kWidth = 4096;
constexpr uint32_t kTile = 512;
constexpr uint32_t kRowSlices = 3;
constexpr uint32_t kDmaTile = kTile * sizeof(bfloat16_t) / 32;
constexpr uint32_t kFloatBufferPadding = 256;

// Each Vector block owns a contiguous row slice of one tile.
__aicore__ inline void RunTiledGeglu(GM_ADDR input, GM_ADDR output) {
    const uint32_t tile = GetBlockIdx() / kRowSlices;
    const uint32_t slice = GetBlockIdx() % kRowSlices;
    const uint32_t start = slice * kRows / kRowSlices;
    const uint32_t rows = (slice + 1) * kRows / kRowSlices - start;
    const uint32_t count = rows * kTile;
    const uint32_t upOffset = (tile * kRows + start) * kTile;
    constexpr uint32_t kGateDelta = kWidth * kRows;

    constexpr uint32_t kMaxCount = ((kRows + kRowSlices - 1) / kRowSlices) * kTile;
    constexpr uint32_t kInputBytes = 2 * kMaxCount * sizeof(bfloat16_t);
    constexpr uint32_t kOperandBytes = 2 * kMaxCount * sizeof(float) + kFloatBufferPadding;
    static_assert(kInputBytes + kOperandBytes + kMaxCount * sizeof(float) <= 192 * 1024);
    InitSocState();
    const LocalTensor<bfloat16_t> inputPair(TPosition::VECIN, 0, 2 * kMaxCount);
    // The BF16 input is dead after the paired cast. Reuse its UB for writeback.
    const LocalTensor<bfloat16_t> result(TPosition::VECOUT, 0, kMaxCount);
    const LocalTensor<float> operandPair(TPosition::VECCALC, kInputBytes, 2 * kMaxCount);
    LocalTensor<float> scratch(TPosition::VECCALC, kInputBytes + kOperandBytes, kMaxCount);
    GlobalTensor<bfloat16_t> projected, activated;
    projected.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(input));
    activated.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(output));

    const uint16_t burst = rows * kDmaTile;
    constexpr uint16_t kGateDeltaBlocks = kGateDelta * sizeof(bfloat16_t) / 32;
    // Each burst reads a complete row slice from one of the two projection planes.
    DataCopy(inputPair, projected[upOffset],
             {2, burst, static_cast<uint16_t>(kGateDeltaBlocks - burst), 0});
    SetFlag<HardEvent::MTE2_V>(0);
    WaitFlag<HardEvent::MTE2_V>(0);
    auto up = operandPair;
    auto gate = up[count];
    Cast(up, inputPair, RoundMode::CAST_NONE, 2 * count);

    ApplyGeglu(up, gate, scratch, count);

    auto rounded = result;
    Cast(rounded, up, RoundMode::CAST_RINT, count);
    SetFlag<HardEvent::V_MTE3>(0);
    WaitFlag<HardEvent::V_MTE3>(0);
    constexpr uint16_t kOutGap = (kWidth / kTile - 1) * kDmaTile;
    DataCopy(activated[start * kWidth + tile * kTile], rounded,
             {static_cast<uint16_t>(rows), kDmaTile, 0, kOutGap});
}
}

extern "C" __global__ __aicore__ void geglu_narrow_vector(
    GM_ADDR x, GM_ADDR out, uint32_t rows, uint32_t cols) {
    RunPipelinedGeglu(x, out, rows, cols);
}

extern "C" __global__ __aicore__ void action_geglu_tiled(GM_ADDR x, GM_ADDR out) {
    RunTiledGeglu(x, out);
}

#ifndef ASCENDC_CPU_DEBUG
extern "C" void launch_action_geglu_tiled(void* stream, void* x, void* out) {
    action_geglu_tiled<<<kWidth / kTile * kRowSlices, nullptr, stream>>>(x, out);
}

extern "C" int launch_geglu_vector(
    void* stream, void* x, void* out, uint32_t rows, uint32_t cols, uint32_t blocks) {
    geglu_narrow_vector<<<blocks, nullptr, stream>>>(x, out, rows, cols);
    return 0;
}
#endif
