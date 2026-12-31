#include "kernel_operator.h"

using namespace AscendC;
#include "rope_strided.h"
#include "action_rope_batch.h"

extern "C" __global__ __aicore__ void fused_qkv_rope_vector(
    GM_ADDR x, GM_ADDR cos, GM_ADDR sin, GM_ADDR q, GM_ADDR k, GM_ADDR v, uint32_t rows) {
    RunStridedRope(x, cos, sin, q, k, v, rows);
}

extern "C" __global__ __aicore__ void pi05_action_rope_packed_value(
    GM_ADDR x, GM_ADDR cos, GM_ADDR sin, GM_ADDR q, GM_ADDR k, GM_ADDR v,
    GM_ADDR packedValue) {
    RunStridedRope<true>(x, cos, sin, q, k, v, 50, packedValue);
}

extern "C" __global__ __aicore__ void pi05_action_rope_nz_value(
    GM_ADDR x, GM_ADDR cos, GM_ADDR sin, GM_ADDR q, GM_ADDR k, GM_ADDR packedValue) {
    constexpr uint32_t blocks = 20;
    constexpr uint32_t tripleRows = 50 - 2 * blocks;
    if (GetBlockNum() != blocks) {
        RunStridedRope<true, false>(x, cos, sin, q, k, nullptr, 50, packedValue);
        return;
    }
    const uint32_t block = GetBlockIdx();
    if (block < tripleRows) {
        RunBatchedActionRope<3>(x, cos, sin, q, k, packedValue, block * 3);
    } else {
        RunBatchedActionRope<2>(x, cos, sin, q, k, packedValue, block * 2 + tripleRows);
    }
}

extern "C" __global__ __aicore__ void pi05_prefix_rope_packed_value(
    GM_ADDR x, GM_ADDR cos, GM_ADDR sin, GM_ADDR q, GM_ADDR k, GM_ADDR v,
    GM_ADDR packedValue, bool clearDenseTail) {
    RunStridedRope<true, true, true>(x, cos, sin, q, k, v, 951, packedValue, clearDenseTail);
}

extern "C" __global__ __aicore__ void pi05_pack_prefix_value(
    GM_ADDR value, GM_ADDR packedValue) {
    constexpr uint32_t columns = 256;
    constexpr uint32_t rows = 1024;
    constexpr uint32_t prefixRows = 951;
    constexpr uint32_t group = 16;
    constexpr uint32_t tileRows = rows / 2;
    const uint32_t block = GetBlockIdx();
    const uint32_t first = block % 2 * tileRows;
    const uint32_t plane = block / 2;
    const uint16_t count = first == 0 ? tileRows : prefixRows - tileRows;

    GlobalTensor<bfloat16_t> input, output;
    input.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(value));
    output.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(packedValue));
    TPipe pipe;
    TBuf<TPosition::VECCALC> buffer;
    pipe.InitBuffer(buffer, tileRows * group * sizeof(bfloat16_t));
    auto local = buffer.Get<bfloat16_t>();
    DataCopy(local, input[first * columns + plane * group],
             DataCopyParams{count, 1, columns / group - 1, 0});
    if (first != 0) {
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        Duplicate(local[count * group].ReinterpretCast<uint16_t>(), uint16_t{0},
                  (tileRows - count) * group);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    } else {
        SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
    }
    DataCopy(output[(plane * rows + first) * group], local, tileRows * group);
}

#ifndef ASCENDC_CPU_DEBUG
extern "C" int launch_rope_vector(
    void* stream, void* x, void* cos, void* sin, void* q, void* k, void* v,
    uint32_t rows, uint32_t blocks) {
    fused_qkv_rope_vector<<<blocks, nullptr, stream>>>(x, cos, sin, q, k, v, rows);
    return 0;
}

extern "C" int launch_pi05_action_rope_packed_value(
    void* stream, void* x, void* cos, void* sin, void* q, void* k, void* v,
    void* packedValue, uint32_t blocks) {
    if (v != nullptr) {
        pi05_action_rope_packed_value<<<blocks, nullptr, stream>>>(x, cos, sin, q, k, v, packedValue);
    } else {
        pi05_action_rope_nz_value<<<blocks, nullptr, stream>>>(x, cos, sin, q, k, packedValue);
    }
    return 0;
}

extern "C" int launch_pi05_pack_prefix_value(void* stream, void* value, void* packedValue) {
    pi05_pack_prefix_value<<<32, nullptr, stream>>>(value, packedValue);
    return 0;
}

extern "C" int launch_pi05_prefix_rope_packed_value(
    void* stream, void* x, void* cos, void* sin, void* q, void* k, void* v,
    void* packedValue, bool clearDenseTail, uint32_t blocks) {
    pi05_prefix_rope_packed_value<<<blocks, nullptr, stream>>>(
        x, cos, sin, q, k, v, packedValue, clearDenseTail);
    return 0;
}
#endif
