#include "kernel_operator.h"

using namespace AscendC;

namespace {
constexpr uint32_t kCacheRows = 1024;
constexpr uint32_t kPrefixRows = 951;
constexpr uint32_t kHeadDim = 256;
constexpr uint32_t kCacheRowsPerBlock = 32;
} // namespace

extern "C" __global__ __aicore__ void apxinf_action_reserve_aligned_kv_910b(
    GM_ADDR prefixK, GM_ADDR prefixV, GM_ADDR cacheK, GM_ADDR cacheV)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);

    // Use half for DMA and zero-fill. The BF16 prefix bits are copied verbatim.
    GlobalTensor<half> prefixKey, prefixValue, key, value;
    prefixKey.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(prefixK), kPrefixRows * kHeadDim);
    prefixValue.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(prefixV), kPrefixRows * kHeadDim);
    key.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(cacheK), kCacheRows * kHeadDim);
    value.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(cacheV), kCacheRows * kHeadDim);

    constexpr uint32_t tile = kCacheRowsPerBlock * kHeadDim;
    const uint32_t row = GetBlockIdx() * kCacheRowsPerBlock;
    const uint32_t offset = row * kHeadDim;
    const uint32_t validRows = row >= kPrefixRows ? 0 :
        ((kPrefixRows - row < kCacheRowsPerBlock) ? kPrefixRows - row : kCacheRowsPerBlock);
    const uint32_t valid = validRows * kHeadDim;
    TPipe pipe;
    TBuf<TPosition::VECCALC> buffer;
    pipe.InitBuffer(buffer, 2 * tile * sizeof(half));
    auto keyLocal = buffer.Get<half>();
    auto valueLocal = keyLocal[tile];

    if (valid != 0) {
        DataCopy(keyLocal, prefixKey[offset], valid);
        DataCopy(valueLocal, prefixValue[offset], valid);
    }
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    if (valid != tile) {
        Duplicate(keyLocal[valid], half(0), tile - valid);
        Duplicate(valueLocal[valid], half(0), tile - valid);
    }
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    DataCopy(key[offset], keyLocal, tile);
    DataCopy(value[offset], valueLocal, tile);
}
