#pragma once

#include "kernel_operator.h"
#include "lib/activation/softmax.h"
#include "action_padding_mask.h"

using namespace AscendC;

namespace {
constexpr uint32_t kRows = 400;
constexpr uint16_t kRowsPerBlock = 16;
constexpr uint32_t kKeys = 1001;
constexpr uint32_t kReduceLanes = 32 / sizeof(float);
constexpr uint32_t kScratchBytes = 8192;

template <uint32_t Pitch>
__aicore__ inline SoftMaxTiling SoftmaxTile()
{
    SoftMaxTiling tile{};
    tile.srcM = kRowsPerBlock;
    tile.srcK = Pitch;
    tile.srcSize = kRowsPerBlock * Pitch;
    tile.outMaxM = kRowsPerBlock;
    tile.outMaxK = kReduceLanes;
    tile.outMaxSize = kRowsPerBlock * kReduceLanes;
    tile.splitM = kRowsPerBlock;
    tile.splitK = Pitch;
    tile.splitSize = tile.srcSize;
    tile.reduceM = kRowsPerBlock;
    tile.reduceK = kReduceLanes;
    tile.reduceSize = tile.outMaxSize;
    tile.rangeM = 1;
    return tile;
}
template <uint32_t GmPitch, uint32_t Pitch, bool DynamicPadding = false>
__aicore__ inline void ScaledSoftmax(GM_ADDR scores, GM_ADDR probabilities, GM_ADDR length = nullptr)
{
    constexpr uint32_t kTile = kRowsPerBlock * Pitch;

    GlobalTensor<bfloat16_t> scoresGm, probabilitiesGm;
    scoresGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(scores), kRows * GmPitch);
    probabilitiesGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(probabilities), kRows * GmPitch);
    TPipe pipe;
    TBuf<TPosition::VECCALC> bf16Buffer, fp32Buffer, scratch;
    pipe.InitBuffer(bf16Buffer, kTile * sizeof(bfloat16_t));
    pipe.InitBuffer(fp32Buffer, 2 * kTile * sizeof(float));
    pipe.InitBuffer(scratch, kScratchBytes);
    auto bf16 = bf16Buffer.Get<bfloat16_t>();
    auto scaled = fp32Buffer.Get<float>();
    auto probs = scaled[kTile];

    const DataCopyExtParams rowsCopy(kRowsPerBlock, kKeys * sizeof(bfloat16_t), 0, 0, 0);
    const uint32_t offset = GetBlockIdx() * kRowsPerBlock * GmPitch;
    if constexpr (GmPitch == kKeys) {
        DataCopyPad(bf16, scoresGm[offset], rowsCopy, {false, 0, 0, bfloat16_t{}});
    } else {
        DataCopy(bf16, scoresGm[offset], kTile);
    }
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    Cast(scaled, bf16, RoundMode::CAST_NONE, kTile);
    PipeBarrier<PIPE_V>();
    Muls(scaled, scaled, 0.0625f, kTile);
    PipeBarrier<PIPE_V>();
    // The physical stride includes DMA padding. The softmax reductions use
    // exactly the 1001 keys supplied by the QK projection.
    if constexpr (DynamicPadding) {
        static_assert(GmPitch == ACTION_KV_PITCH && Pitch == ACTION_KV_PITCH);
        MaskActionPadding(scaled, kRowsPerBlock, ReadActionPrefixLength(length));
    }
    SoftMax<float>(probs, scaled, scratch.Get<uint8_t>(), SoftmaxTile<Pitch>(),
                   {kRowsPerBlock, Pitch, kRowsPerBlock, DynamicPadding ? Pitch : kKeys});
    PipeBarrier<PIPE_V>();
    if constexpr (GmPitch != kKeys && !DynamicPadding) {
        // Start at column 1000 (a datablock boundary) and preserve lane 0.
        // SoftMax only defines the valid columns, so explicitly clear the PV tail.
        constexpr uint32_t lastValid = kKeys - 1;
        uint64_t tailMask[2] = {((uint64_t{1} << (Pitch - lastValid)) - 1) & ~uint64_t{1}, 0};
        Duplicate(probs[lastValid], 0.0f, tailMask, kRowsPerBlock, 1, Pitch / kReduceLanes);
        PipeBarrier<PIPE_V>();
    }
    Cast(bf16, probs, RoundMode::CAST_RINT, kTile);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    if constexpr (GmPitch == kKeys) {
        DataCopyPad(probabilitiesGm[offset], bf16, rowsCopy);
    } else {
        DataCopy(probabilitiesGm[offset], bf16, kTile);
    }
}
} // namespace
