#include "kernel_operator.h"

using namespace AscendC;

namespace {
constexpr uint32_t KvHeads = 2;
constexpr uint32_t HeadDim = 256;
constexpr uint32_t CacheRowStride = KvHeads * HeadDim;
constexpr uint32_t ColBlocks = HeadDim / 16;
constexpr uint32_t ChunkRows = 64;
// Two tensors (key, value) times two KV heads.
constexpr uint32_t Matrices = 4;
constexpr uint32_t Bf16Block = 32 / sizeof(bfloat16_t);
constexpr uint32_t TileElements = ChunkRows * HeadDim;
constexpr uint32_t OffsetCount = ColBlocks * ChunkRows;
constexpr uint32_t GatherBlocks = 8;
static_assert(Bf16Block == 16 && ColBlocks == 16);
static_assert(ColBlocks * ChunkRows % GatherBlocks == 0);
static_assert((2 * TileElements * sizeof(bfloat16_t) +
               OffsetCount * sizeof(uint32_t)) <= 192 * 1024);

template <uint32_t PackedRows>
__aicore__ inline void Pack(GM_ADDR key, GM_ADDR value, GM_ADDR keyPacked, GM_ADDR valuePacked)
{
    constexpr uint32_t Chunks = PackedRows / ChunkRows;
    constexpr uint32_t Tiles = Matrices * Chunks;
    static_assert(PackedRows % ChunkRows == 0);
    const uint32_t tile = GetBlockIdx();
    if (tile >= Tiles) return;

    const uint32_t chunk = tile % Chunks;
    const uint32_t matrix = tile / Chunks;
    const uint32_t head = matrix % KvHeads;
    const bool isValue = matrix >= KvHeads;
    const uint32_t rowStart = chunk * ChunkRows;

    GlobalTensor<bfloat16_t> input, output;
    input.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(isValue ? value : key));
    output.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(
        isValue ? valuePacked : keyPacked));

    TPipe pipe;
    TQue<QuePosition::VECIN, 1> inputQueue;
    TQue<QuePosition::VECOUT, 1> outputQueue;
    TBuf<TPosition::VECCALC> offsetBuf;
    pipe.InitBuffer(inputQueue, 1, TileElements * sizeof(bfloat16_t));
    pipe.InitBuffer(outputQueue, 1, TileElements * sizeof(bfloat16_t));
    pipe.InitBuffer(offsetBuf, OffsetCount * sizeof(uint32_t));
    auto offsets = offsetBuf.Get<uint32_t>();
    // offsets[colBlock * ChunkRows + row] is the byte offset of that 32-byte
    // source block in the row-major [ChunkRows, HeadDim] UB tile.
    for (uint32_t row = 0; row < ChunkRows; ++row) {
        offsets.SetValue(row, static_cast<uint32_t>(row * HeadDim * sizeof(bfloat16_t)));
    }
    const auto scalarToVector = pipe.FetchEventID(HardEvent::S_V);
    SetFlag<HardEvent::S_V>(scalarToVector);
    WaitFlag<HardEvent::S_V>(scalarToVector);
    auto signedOffsets = offsets.ReinterpretCast<int32_t>();
    for (uint32_t groups = 1; groups < ColBlocks; groups *= 2) {
        Adds(signedOffsets[groups * ChunkRows], signedOffsets,
             static_cast<int32_t>(groups * 32),
             static_cast<int32_t>(groups * ChunkRows));
        PipeBarrier<PIPE_V>();
    }

    auto source = inputQueue.AllocTensor<bfloat16_t>();
    // One 512-byte slice per row for this KV head; skip the other head.
    DataCopy(source, input[rowStart * CacheRowStride + head * HeadDim],
             DataCopyParams{static_cast<uint16_t>(ChunkRows), static_cast<uint16_t>(ColBlocks),
                            static_cast<uint16_t>(CacheRowStride / Bf16Block - ColBlocks), 0});
    inputQueue.EnQue(source);
    source = inputQueue.DeQue<bfloat16_t>();
    auto result = outputQueue.AllocTensor<bfloat16_t>();
    Gatherb(result.ReinterpretCast<uint16_t>(), source.ReinterpretCast<uint16_t>(),
            offsets, OffsetCount / GatherBlocks, GatherRepeatParams{1, GatherBlocks});
    inputQueue.FreeTensor(source);
    outputQueue.EnQue(result);
    result = outputQueue.DeQue<bfloat16_t>();
    DataCopy(output[(head * ColBlocks) * PackedRows * 16 + rowStart * 16], result,
             DataCopyParams{static_cast<uint16_t>(ColBlocks), static_cast<uint16_t>(ChunkRows),
                            0, static_cast<uint16_t>(PackedRows - ChunkRows)});
    outputQueue.FreeTensor(result);
}

// One launch packs every full-attention layer's prompt KV cache. `tables`
// holds, per layer, eight little-endian int32 words: the 64-bit addresses of
// (key, value, keyPacked, valuePacked). Every block builds the Gatherb offset
// table once and then walks its share of the per-layer tiles, so the fixed
// prologue and launch cost is paid once per forward instead of once per layer.
template <uint32_t PackedRows>
__aicore__ inline void PackTable(GM_ADDR tables, uint32_t layers)
{
    constexpr uint32_t Chunks = PackedRows / ChunkRows;
    constexpr uint32_t TilesPerLayer = Matrices * Chunks;
    const uint32_t total = layers * TilesPerLayer;
    const uint32_t block = GetBlockIdx();
    if (block >= total) return;

    TPipe pipe;
    TQue<QuePosition::VECIN, 1> inputQueue;
    TQue<QuePosition::VECOUT, 1> outputQueue;
    TBuf<TPosition::VECCALC> offsetBuf;
    pipe.InitBuffer(inputQueue, 1, TileElements * sizeof(bfloat16_t));
    pipe.InitBuffer(outputQueue, 1, TileElements * sizeof(bfloat16_t));
    pipe.InitBuffer(offsetBuf, OffsetCount * sizeof(uint32_t));
    auto offsets = offsetBuf.Get<uint32_t>();
    for (uint32_t row = 0; row < ChunkRows; ++row) {
        offsets.SetValue(row, static_cast<uint32_t>(row * HeadDim * sizeof(bfloat16_t)));
    }
    const auto scalarToVector = pipe.FetchEventID(HardEvent::S_V);
    SetFlag<HardEvent::S_V>(scalarToVector);
    WaitFlag<HardEvent::S_V>(scalarToVector);
    auto signedOffsets = offsets.ReinterpretCast<int32_t>();
    for (uint32_t groups = 1; groups < ColBlocks; groups *= 2) {
        Adds(signedOffsets[groups * ChunkRows], signedOffsets,
             static_cast<int32_t>(groups * 32),
             static_cast<int32_t>(groups * ChunkRows));
        PipeBarrier<PIPE_V>();
    }

    GlobalTensor<int32_t> table;
    table.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(tables));
    for (uint32_t tile = block; tile < total; tile += GetBlockNum()) {
        const uint32_t layer = tile / TilesPerLayer;
        const uint32_t local = tile - layer * TilesPerLayer;
        const uint32_t chunk = local % Chunks;
        const uint32_t matrix = local / Chunks;
        const uint32_t head = matrix % KvHeads;
        const bool isValue = matrix >= KvHeads;
        const uint32_t rowStart = chunk * ChunkRows;
        const uint32_t base = layer * 8;
        const uint32_t inputIndex = base + (isValue ? 2 : 0);
        const uint32_t outputIndex = base + (isValue ? 6 : 4);
        const uint64_t inputAddress =
            static_cast<uint64_t>(static_cast<uint32_t>(table.GetValue(inputIndex))) |
            (static_cast<uint64_t>(static_cast<uint32_t>(table.GetValue(inputIndex + 1))) << 32);
        const uint64_t outputAddress =
            static_cast<uint64_t>(static_cast<uint32_t>(table.GetValue(outputIndex))) |
            (static_cast<uint64_t>(static_cast<uint32_t>(table.GetValue(outputIndex + 1))) << 32);

        GlobalTensor<bfloat16_t> input, output;
        input.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(inputAddress));
        output.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(outputAddress));

        auto source = inputQueue.AllocTensor<bfloat16_t>();
        DataCopy(source, input[rowStart * CacheRowStride + head * HeadDim],
                 DataCopyParams{static_cast<uint16_t>(ChunkRows), static_cast<uint16_t>(ColBlocks),
                                static_cast<uint16_t>(CacheRowStride / Bf16Block - ColBlocks), 0});
        inputQueue.EnQue(source);
        source = inputQueue.DeQue<bfloat16_t>();
        auto result = outputQueue.AllocTensor<bfloat16_t>();
        Gatherb(result.ReinterpretCast<uint16_t>(), source.ReinterpretCast<uint16_t>(),
                offsets, OffsetCount / GatherBlocks, GatherRepeatParams{1, GatherBlocks});
        inputQueue.FreeTensor(source);
        outputQueue.EnQue(result);
        result = outputQueue.DeQue<bfloat16_t>();
        DataCopy(output[(head * ColBlocks) * PackedRows * 16 + rowStart * 16], result,
                 DataCopyParams{static_cast<uint16_t>(ColBlocks), static_cast<uint16_t>(ChunkRows),
                                0, static_cast<uint16_t>(PackedRows - ChunkRows)});
        outputQueue.FreeTensor(result);
    }
}
} // namespace

// Pack prompt rows of the dense [prompt + 16, 2, 256] K and V caches
// into the FRACTAL_NZ panel layout consumed by the short Action GQA kernel:
// per tensor [KvHead][ColBlock][PackedRows][16].
extern "C" __global__ __aicore__ void apxinf_pack_attention_kv_bf16_910b(
    GM_ADDR key, GM_ADDR value, GM_ADDR keyPacked, GM_ADDR valuePacked)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    Pack<512>(key, value, keyPacked, valuePacked);
}

extern "C" __global__ __aicore__ void apxinf_pack_attention_kv_448_bf16_910b(
    GM_ADDR key, GM_ADDR value, GM_ADDR keyPacked, GM_ADDR valuePacked)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    Pack<384>(key, value, keyPacked, valuePacked);
}

extern "C" __global__ __aicore__ void apxinf_pack_attention_kv_448_table_bf16_910b(
    GM_ADDR tables, uint32_t layers)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    PackTable<384>(tables, layers);
}
