#pragma once

// The prefix occupies slots 0..950 and the 50 action keys occupy 951..1000.
constexpr uint32_t ACTION_PREFIX_SLOTS = 951;
constexpr uint32_t ACTION_KEY_SLOTS = 1001;
constexpr uint32_t ACTION_KV_PITCH = 1024;

__aicore__ inline uint32_t ReadActionPrefixLength(GM_ADDR validPrefix) {
    AscendC::GlobalTensor<uint32_t> length;
    length.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(validPrefix), 1);
    return length.GetValue(0);
}

__aicore__ inline void MaskActionPadding(
    const AscendC::LocalTensor<float>& logits, uint32_t rows, uint32_t validPrefix) {
    using namespace AscendC;
    constexpr uint32_t lanes = 64;
    constexpr uint32_t rowStride = ACTION_KV_PITCH * sizeof(float) / 32;
    constexpr float maskedLogit = -3.402823466e+38f;
    // Use the same bit mask across all rows in this softmax tile.
    uint32_t column = validPrefix / lanes * lanes;
    while (column < ACTION_PREFIX_SLOTS) {
        const uint32_t first = validPrefix > column ? validPrefix - column : 0;
        const uint32_t end = ACTION_PREFIX_SLOTS - column < lanes ? ACTION_PREFIX_SLOTS - column : lanes;
        const uint64_t belowEnd = end == lanes ? ~uint64_t(0) : (uint64_t(1) << end) - 1;
        uint64_t mask[2] = {belowEnd & (~uint64_t(0) << first), 0};
        if (mask[0] != 0) {
            Duplicate(logits[column], maskedLogit, mask, rows, 1, rowStride);
        }
        column += lanes;
    }
    constexpr uint32_t tailColumn = ACTION_KV_PITCH - lanes;
    uint64_t tail[2] = {~uint64_t(0) << (ACTION_KEY_SLOTS - tailColumn), 0};
    Duplicate(logits[tailColumn], maskedLogit, tail, rows, 1, rowStride);
    PipeBarrier<PIPE_V>();
}
