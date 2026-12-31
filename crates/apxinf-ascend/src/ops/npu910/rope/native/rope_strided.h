#pragma once

__aicore__ inline void LoadRopeStridedRow(
    TQue<QuePosition::VECIN, 2>& input, const GlobalTensor<bfloat16_t>& x,
    const GlobalTensor<bfloat16_t>& cos, const GlobalTensor<bfloat16_t>& sin,
    uint32_t row, uint32_t width, uint32_t dim) {
    auto local = input.AllocTensor<bfloat16_t>();
    DataCopy(local, x[row * width], width);
    DataCopy(local[width], cos[row * dim], dim);
    DataCopy(local[width + dim], sin[row * dim], dim);
    input.EnQue(local);
}
// One queued input holds the QKV row and both RoPE tables. A zero table
// repeat stride broadcasts each 64-lane FP32 segment across the Q/K heads.
template <bool PackValue = false, bool StoreDenseValue = true, bool ClearPackedTail = false>
__aicore__ inline void RunStridedRope(
    GM_ADDR x, GM_ADDR cos, GM_ADDR sin, GM_ADDR q, GM_ADDR k, GM_ADDR v, uint32_t rows,
    GM_ADDR packedValue = nullptr, bool clearDenseTail = false) {
    constexpr uint32_t dim = 256, half = dim / 2;
    constexpr uint32_t qHeads = 8, qkHeads = qHeads + 1;
    constexpr uint32_t qDim = qHeads * dim, qkDim = qkHeads * dim, width = qkDim + dim;
    constexpr uint32_t lanes = 64, headStride = dim * sizeof(float) / 32;
    constexpr uint32_t packedRows = 1024, group = 16, tileRows = 8;
    constexpr uint32_t planes = dim / group;
    constexpr bool copyValueBits = PackValue && !StoreDenseValue;
    constexpr uint32_t castWidth = copyValueBits ? qkDim : width;
    const BinaryRepeatParams broadcast{1, 1, 1, headStride, headStride, 0};
    const BinaryRepeatParams perHead{1, 1, 1, headStride, headStride, headStride};
    TPipe pipe;
    TQue<QuePosition::VECIN, 2> input;
    TQue<QuePosition::VECOUT, 2> output;
    TQue<QuePosition::VECOUT, 2> packedOutput;
    TBuf<TPosition::VECCALC> xBuf, tablesBuf, cosProductBuf, sinProductBuf;
    pipe.InitBuffer(input, 2, (width + 2 * dim) * sizeof(bfloat16_t));
    pipe.InitBuffer(output, 2, width * sizeof(bfloat16_t));
    if constexpr (ClearPackedTail) {
        pipe.InitBuffer(packedOutput, 2, tileRows * dim * sizeof(bfloat16_t));
    }
    pipe.InitBuffer(xBuf, castWidth * sizeof(float));
    pipe.InitBuffer(tablesBuf, 2 * dim * sizeof(float));
    pipe.InitBuffer(cosProductBuf, qkDim * sizeof(float));
    pipe.InitBuffer(sinProductBuf, qkDim * sizeof(float));
    auto xf = xBuf.Get<float>();
    auto tables = tablesBuf.Get<float>();
    auto xc = cosProductBuf.Get<float>();
    auto xs = sinProductBuf.Get<float>();
    GlobalTensor<bfloat16_t> gx, gc, gs, gq, gk, gv, packed;
    gx.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(x));
    gc.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(cos));
    gs.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(sin));
    gq.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(q));
    gk.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(k));
    if constexpr (StoreDenseValue) {
        gv.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(v));
    }
    if constexpr (PackValue) {
        packed.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(packedValue));
    }
    const uint32_t block = GetBlockIdx(), blocks = GetBlockNum();
    uint32_t row = ClearPackedTail ? block * tileRows : block;
    if (row >= rows) return;
    LocalTensor<uint16_t> tile;
    LoadRopeStridedRow(input, gx, gc, gs, row, width, dim);
    for (; row < rows;) {
        const uint32_t rowInTile = row % tileRows;
        const uint32_t next = ClearPackedTail
            ? (rowInTile + 1 == tileRows ? row + 1 + (blocks - 1) * tileRows : row + 1)
            : row + blocks;
        if (next < rows) {
            LoadRopeStridedRow(input, gx, gc, gs, next, width, dim);
        }
        auto in = input.DeQue<bfloat16_t>();
        Cast(xf, in, RoundMode::CAST_NONE, castWidth);
        Cast(tables, in[width], RoundMode::CAST_NONE, 2 * dim);
        if constexpr (!copyValueBits) input.FreeTensor(in);
        PipeBarrier<PIPE_V>();
        for (uint32_t i = 0; i < dim; i += lanes) {
            Mul(xc[i], xf[i], tables[i], lanes, qkHeads, broadcast);
            Mul(xs[i], xf[i], tables[dim + i], lanes, qkHeads, broadcast);
        }
        PipeBarrier<PIPE_V>();
        for (uint32_t i = 0; i < half; i += lanes) {
            Sub(xc[i], xc[i], xs[half + i], lanes, qkHeads, perHead);
            Add(xc[half + i], xc[half + i], xs[i], lanes, qkHeads, perHead);
        }
        PipeBarrier<PIPE_V>();
        auto out = output.AllocTensor<bfloat16_t>();
        Cast(out, xc, RoundMode::CAST_RINT, qkDim);
        if constexpr (copyValueBits) {
            // The value suffix goes to NZ without any RoPE arithmetic.
            Copy(out[qkDim].ReinterpretCast<uint16_t>(), in[qkDim].ReinterpretCast<uint16_t>(),
                 uint64_t{128}, 2, CopyRepeatParams{1, 1, 8, 8});
            input.FreeTensor(in);
        } else {
            Cast(out[qkDim], xf[qkDim], RoundMode::CAST_RINT, dim);
        }
        if constexpr (ClearPackedTail) {
            if (rowInTile == 0) tile = packedOutput.AllocTensor<uint16_t>();
            PipeBarrier<PIPE_V>();
            // Each repeat moves eight 32-byte channel groups into distinct planes.
            Copy(tile[rowInTile * group], out[qkDim].ReinterpretCast<uint16_t>(),
                 uint64_t{128}, 2, CopyRepeatParams{tileRows, 1, 8 * tileRows, 8});
            if (rowInTile + 1 == tileRows || row + 1 == rows) {
                packedOutput.EnQue(tile);
                auto packedTile = packedOutput.DeQue<bfloat16_t>();
                const uint16_t count = rowInTile + 1;
                DataCopy(packed[(row - rowInTile) * group], packedTile,
                         DataCopyParams{planes, count, uint16_t(tileRows - count),
                                        uint16_t(packedRows - count)});
                packedOutput.FreeTensor(packedTile);
            }
        }
        output.EnQue(out);
        auto ready = output.DeQue<bfloat16_t>();
        DataCopy(gq[row * qDim], ready, qDim);
        DataCopy(gk[row * dim], ready[qDim], dim);
        if constexpr (StoreDenseValue) {
            DataCopy(gv[row * dim], ready[qkDim], dim);
        }
        if constexpr (PackValue && !ClearPackedTail) {
            // Each 32-byte channel group goes to a separate NZ plane.
            DataCopy(packed[row * 16], ready[qkDim], DataCopyParams{16, 1, 0, 1023});
        }
        output.FreeTensor(ready);
        row = next;
    }
    if constexpr (ClearPackedTail) {
        // Use the output queue after all live rows have been issued.
        for (uint32_t plane = block; plane < planes; plane += blocks) {
            const uint32_t tailElements = (packedRows - rows) * group;
            auto zeros = output.AllocTensor<bfloat16_t>();
            Duplicate(zeros.ReinterpretCast<uint16_t>(), uint16_t{0}, tailElements);
            output.EnQue(zeros);
            auto ready = output.DeQue<bfloat16_t>();
            DataCopy(packed[(plane * packedRows + rows) * group], ready, tailElements);
            // Reuse these zeros for two dense padding rows per plane. Action
            // RoPE writes rows 951–1000, so leave those rows for the suffix.
            constexpr uint32_t liveRows = 1001;
            constexpr uint32_t denseRowsPerPlane = 2;
            const uint32_t first = liveRows + plane * denseRowsPerPlane;
            if (clearDenseTail && first < packedRows) {
                const uint32_t count = (first + denseRowsPerPlane <= packedRows
                    ? denseRowsPerPlane : packedRows - first) * dim;
                DataCopy(gk[first * dim], ready, count);
                DataCopy(gv[first * dim], ready, count);
            }
            output.FreeTensor(ready);
        }
    }
}
