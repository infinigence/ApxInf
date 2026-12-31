#pragma once

constexpr uint32_t GEGLU_QUANT_COLS = 16384;
constexpr uint32_t GEGLU_QUANT_TILE = 4096;

template<bool KeepFp32Row, uint32_t PairWidth>
__aicore__ inline void enqueue_geglu_quant_input(
    TQue<QuePosition::VECIN, 2>& queue, const GlobalTensor<bfloat16_t>& input, uint32_t chunk) {
    constexpr uint32_t chunks = GEGLU_QUANT_COLS / GEGLU_QUANT_TILE;
    uint32_t base = chunk / chunks * 2 * GEGLU_QUANT_COLS + chunk % chunks * GEGLU_QUANT_TILE;
    auto local = queue.AllocTensor<bfloat16_t>();
    if constexpr (PairWidth != 0) {
        constexpr uint32_t groupBlocks = PairWidth * sizeof(bfloat16_t) / 32;
        const DataCopyParams gather{GEGLU_QUANT_TILE / PairWidth, groupBlocks, groupBlocks, 0};
        base = chunk * 2 * GEGLU_QUANT_TILE;
        DataCopy(local, input[base], gather);
        DataCopy(local[GEGLU_QUANT_TILE], input[base + PairWidth], gather);
    } else if constexpr (KeepFp32Row) {
        constexpr uint32_t tileBytes = GEGLU_QUANT_TILE * sizeof(bfloat16_t);
        constexpr uint32_t gapBytes = (GEGLU_QUANT_COLS - GEGLU_QUANT_TILE) * sizeof(bfloat16_t);
        DataCopy(local, input[base], DataCopyParams{2, tileBytes / 32, gapBytes / 32, 0});
    } else {
        DataCopy(local, input[base], GEGLU_QUANT_TILE);
        DataCopy(local[GEGLU_QUANT_TILE], input[base + GEGLU_QUANT_COLS], GEGLU_QUANT_TILE);
    }
    queue.EnQue(local);
}

// Keep each rounded GeGLU row in UB until its dynamic quantization is complete.
template<bool KeepFp32Row = false, uint32_t PairWidth = 0>
__aicore__ inline void GegluDynamicQuant(
    GM_ADDR x, GM_ADDR codes, GM_ADDR scales, uint32_t rows) {
    constexpr uint32_t cols = GEGLU_QUANT_COLS;
    constexpr uint32_t tile = GEGLU_QUANT_TILE;
    constexpr uint32_t chunks = cols / tile;
    constexpr uint32_t quantTile = KeepFp32Row ? 2 * tile : tile;
    // Offset the Vector scratch allocations to reduce UB bank conflicts.
    constexpr uint32_t scratchPadding = KeepFp32Row ? 256 : 0;
    // Shift the scratch buffers relative to the retained row in the paired path.
    constexpr uint32_t rowPadding = PairWidth != 0 ? 512 : 0;
    const uint32_t blocks = GetBlockNum();
    const uint32_t block = GetBlockIdx();
    uint32_t rowsPerBlock = (rows + blocks - 1) / blocks;
    uint32_t first = block * rowsPerBlock;
    if constexpr (PairWidth != 0) {
        // Spread remainder rows across blocks while keeping each GM range contiguous.
        const uint32_t baseRows = rows / blocks;
        const uint32_t extra = rows % blocks;
        rowsPerBlock = baseRows + (block < extra);
        first = block * baseRows + (block < extra ? block : extra);
    }
    uint32_t end = first + rowsPerBlock < rows ? first + rowsPerBlock : rows;
    if (first >= end) return;

    TPipe pipe;
    TQue<QuePosition::VECIN, 2> inputQueue;
    TQue<QuePosition::VECOUT, 2> codeQueue;
    TQue<QuePosition::VECOUT, 1> scaleQueue;
    TBuf<TPosition::VECCALC> rowBuffer, tileBuffer, gBuffer, hBuffer, maxBuffer, reduceBuffer;
    pipe.InitBuffer(inputQueue, 2, 2 * tile * sizeof(bfloat16_t));
    pipe.InitBuffer(codeQueue, 2, cols * sizeof(int8_t));
    pipe.InitBuffer(scaleQueue, 1, (rowsPerBlock + 7) / 8 * 32);
    pipe.InitBuffer(rowBuffer, cols * (KeepFp32Row ? sizeof(float) : sizeof(bfloat16_t)) + rowPadding);
    pipe.InitBuffer(tileBuffer, tile * (KeepFp32Row ? sizeof(bfloat16_t) : sizeof(float)) + scratchPadding);
    pipe.InitBuffer(gBuffer, tile * sizeof(float) + scratchPadding);
    pipe.InitBuffer(hBuffer, tile * sizeof(float) + scratchPadding);
    pipe.InitBuffer(maxBuffer, tile * sizeof(float) + scratchPadding);
    pipe.InitBuffer(reduceBuffer, 3 * 32);

    auto fp32Row = (KeepFp32Row ? rowBuffer : tileBuffer).Get<float>();
    auto bf16Row = (KeepFp32Row ? tileBuffer : rowBuffer).Get<bfloat16_t>();
    auto g = gBuffer.Get<float>();
    auto h = hBuffer.Get<float>();
    auto maxima = maxBuffer.Get<float>();
    auto reduced = reduceBuffer.Get<float>();
    auto localScales = scaleQueue.AllocTensor<float>();
    GlobalTensor<bfloat16_t> gx;
    GlobalTensor<int8_t> gc;
    GlobalTensor<float> gs;
    gx.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(x));
    gc.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(codes));
    gs.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(scales));

    auto numerator = reduced[8];
    auto inverse = reduced[16];
    Duplicate(numerator, 127.0f, 8);
    enqueue_geglu_quant_input<KeepFp32Row, PairWidth>(inputQueue, gx, first * chunks);
    for (uint32_t row = first; row < end; ++row) {
        for (uint32_t col = 0; col < chunks; ++col) {
            auto f = fp32Row[KeepFp32Row ? col * tile : 0];
            auto in = inputQueue.DeQue<bfloat16_t>();
            Cast(f, in, RoundMode::CAST_NONE, tile);
            Cast(g, in[tile], RoundMode::CAST_NONE, tile);
            inputQueue.FreeTensor(in);
            uint32_t ahead = row * chunks + col + 1;
            if (ahead < end * chunks) {
                enqueue_geglu_quant_input<KeepFp32Row, PairWidth>(inputQueue, gx, ahead);
            }
            Mul(h, g, g, tile);
            constexpr float exponentScale = -1.5957691216057308f;
            if constexpr (PairWidth != 0) {
                // Factor the cubic exponent as g * (a * g^2 + b).
                Muls(h, h, exponentScale * 0.044715f, tile);
                Adds(h, h, exponentScale, tile);
                Mul(h, h, g, tile);
            } else {
                Mul(h, h, g, tile);
                Muls(h, h, 0.044715f, tile);
                Add(h, h, g, tile);
                Muls(h, h, exponentScale, tile);
            }
            Exp(h, h, tile);
            Adds(h, h, 1.0f, tile);
            Div(g, g, h, tile);
            Mul(f, f, g, tile);

            // Preserve the BF16 rounding point before computing the row maximum.
            auto result = bf16Row[KeepFp32Row ? 0 : col * tile];
            Cast(result, f, RoundMode::CAST_RINT, tile);
            Cast(f, result, RoundMode::CAST_NONE, tile);
            if (col == 0) Abs(maxima, f, tile);
            else {
                Abs(g, f, tile);
                Max(maxima, maxima, g, tile);
            }
        }
        if constexpr (PairWidth != 0) {
            // Each FP32 repeat reduces 64 elements. The 64 partial maxima
            // from this tile fit in one more repeat.
            constexpr uint32_t repeatElements = 64;
            static_assert(tile == repeatElements * repeatElements);
            WholeReduceMax(g, maxima, repeatElements, tile / repeatElements,
                           1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
            WholeReduceMax(reduced, g, repeatElements, 1,
                           1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
        } else {
            ReduceMax(reduced, maxima, g, tile, false);
        }
        // CANN DynamicQuant uses vector division for the multiplier and
        // stores its scalar reciprocal as the row scale.
        Div(inverse, numerator, reduced, 1);
        auto event = GetTPipePtr()->FetchEventID(HardEvent::V_S);
        SetFlag<HardEvent::V_S>(event);
        WaitFlag<HardEvent::V_S>(event);
        const float multiplier = inverse.GetValue(0);
        localScales.SetValue(row - first, 1.0f / multiplier);

        auto quantized = codeQueue.AllocTensor<int8_t>();
        for (uint32_t col = 0; col < cols; col += quantTile) {
            auto f = fp32Row[KeepFp32Row ? col : 0];
            if constexpr (!KeepFp32Row) {
                Cast(f, bf16Row[col], RoundMode::CAST_NONE, tile);
            }
            Muls(f, f, multiplier, quantTile);
            auto halves = h.ReinterpretCast<half>();
            if constexpr (KeepFp32Row) {
                // Row scaling maps finite nonzero rows to [-127, 127].
                // INT16 scratch fits two activation tiles with the same rounding.
                auto integers = g.ReinterpretCast<int16_t>();
                Cast(integers, f, RoundMode::CAST_RINT, quantTile);
                Cast(halves, integers, RoundMode::CAST_ROUND, quantTile);
            } else {
                auto integers = g.ReinterpretCast<int32_t>();
                Cast(integers, f, RoundMode::CAST_RINT, quantTile);
                SetDeqScale(static_cast<half>(1.0));
                Cast(halves, integers, RoundMode::CAST_ROUND, quantTile);
            }
            Cast(quantized[col], halves, RoundMode::CAST_TRUNC, quantTile);
        }
        codeQueue.EnQue(quantized);
        auto out = codeQueue.DeQue<int8_t>();
        DataCopy(gc[row * cols], out, cols);
        codeQueue.FreeTensor(out);
    }
    auto event = GetTPipePtr()->FetchEventID(HardEvent::S_MTE3);
    SetFlag<HardEvent::S_MTE3>(event);
    WaitFlag<HardEvent::S_MTE3>(event);
    scaleQueue.EnQue(localScales);
    auto out = scaleQueue.DeQue<float>();
    DataCopyPad(gs[first], out, DataCopyExtParams{1, (end - first) * uint32_t{sizeof(float)}, 0, 0, 0});
    scaleQueue.FreeTensor(out);
}
