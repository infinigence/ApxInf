#pragma once

namespace {
constexpr uint32_t VisionQkvRows = 768;
constexpr uint32_t VisionQkvChannels = 1152;
constexpr uint32_t VisionQkvWidth = 3 * VisionQkvChannels;

template<uint32_t TileRows>
__aicore__ inline void LoadVisionQkvTile(
    TQue<QuePosition::VECIN, 2>& queue, const GlobalTensor<bfloat16_t>& packed, uint32_t row) {
    auto tile = queue.AllocTensor<bfloat16_t>();
    DataCopy(tile, packed[row * VisionQkvWidth], TileRows * VisionQkvWidth);
    queue.EnQue(tile);
}
}

// Load contiguous rows, then scatter Q, K and V with one strided DMA each.
template<uint32_t TileRows, bool Contiguous>
__aicore__ inline void SplitVisionQkvBias(
    GM_ADDR x, GM_ADDR bias, GM_ADDR q, GM_ADDR k, GM_ADDR v) {
    constexpr uint32_t channels = VisionQkvChannels;
    constexpr uint32_t width = VisionQkvWidth;
    constexpr uint32_t tileElements = TileRows * width;
    constexpr uint16_t channelBlocks = channels * sizeof(bfloat16_t) / 32;
    static_assert(VisionQkvRows % TileRows == 0);

    uint32_t row = GetBlockIdx() * TileRows;
    uint32_t end = VisionQkvRows;
    uint32_t stride = GetBlockNum() * TileRows;
    if constexpr (Contiguous) {
        constexpr uint32_t tiles = VisionQkvRows / TileRows;
        row = tiles * GetBlockIdx() / GetBlockNum() * TileRows;
        end = tiles * (GetBlockIdx() + 1) / GetBlockNum() * TileRows;
        stride = TileRows;
    }
    if (row >= end) return;

    TPipe pipe;
    TQue<QuePosition::VECIN, 2> inputQueue;
    TQue<QuePosition::VECOUT, 2> outputQueue;
    TBuf<TPosition::VECCALC> biasBuffer, valuesBuffer;
    pipe.InitBuffer(inputQueue, 2, tileElements * sizeof(bfloat16_t));
    pipe.InitBuffer(outputQueue, 2, tileElements * sizeof(bfloat16_t));
    pipe.InitBuffer(biasBuffer, width * sizeof(float));
    pipe.InitBuffer(valuesBuffer, tileElements * sizeof(float));
    auto widenedBias = biasBuffer.Get<float>();
    auto values = valuesBuffer.Get<float>();

    GlobalTensor<bfloat16_t> packed, biases, query, key, value;
    packed.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(x));
    biases.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(bias));
    query.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(q));
    key.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(k));
    value.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(v));

    auto biasInput = inputQueue.AllocTensor<bfloat16_t>();
    DataCopy(biasInput, biases, width);
    inputQueue.EnQue(biasInput);
    biasInput = inputQueue.DeQue<bfloat16_t>();
    Cast(widenedBias, biasInput, RoundMode::CAST_NONE, width);
    inputQueue.FreeTensor(biasInput);

    LoadVisionQkvTile<TileRows>(inputQueue, packed, row);
    const DataCopyParams split{TileRows, channelBlocks, 2 * channelBlocks, 0};
    for (; row < end; row += stride) {
        auto input = inputQueue.DeQue<bfloat16_t>();
        Cast(values, input, RoundMode::CAST_NONE, tileElements);
        inputQueue.FreeTensor(input);
        if (row + stride < end) LoadVisionQkvTile<TileRows>(inputQueue, packed, row + stride);

        for (uint32_t i = 0; i < TileRows; ++i) {
            auto current = values[i * width];
            Add(current, current, widenedBias, width);
        }
        auto output = outputQueue.AllocTensor<bfloat16_t>();
        Cast(output, values, RoundMode::CAST_RINT, tileElements);
        outputQueue.EnQue(output);
        output = outputQueue.DeQue<bfloat16_t>();
        DataCopy(query[row * channels], output, split);
        DataCopy(key[row * channels], output[channels], split);
        DataCopy(value[row * channels], output[2 * channels], split);
        outputQueue.FreeTensor(output);
    }
}
