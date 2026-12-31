#pragma once

// A block owns at most three adjacent action rows. Keep the QKV inputs together
// for DMA and collect the unchanged value bits in their final NZ plane order.
template <uint16_t Rows>
__aicore__ inline void RunBatchedActionRope(
    GM_ADDR x, GM_ADDR cos, GM_ADDR sin, GM_ADDR q, GM_ADDR k, GM_ADDR packedValue,
    uint32_t first) {
    constexpr uint32_t dim = 256, half = dim / 2, qHeads = 8, qkHeads = qHeads + 1;
    constexpr uint32_t qDim = qHeads * dim, qkDim = qkHeads * dim, width = qkDim + dim;
    constexpr uint32_t lanes = 64, headStride = dim * sizeof(float) / 32;
    constexpr uint32_t group = 16, planes = dim / group, packedRows = 1024;
    constexpr uint32_t xBytes = Rows * width * sizeof(bfloat16_t);
    constexpr uint32_t tableBytes = Rows * dim * sizeof(bfloat16_t);
    constexpr uint32_t tableFloatBytes = Rows * dim * sizeof(float);
    constexpr uint32_t operandBytes = Rows * qkDim * sizeof(float);
    constexpr uint32_t work = xBytes + 3 * tableBytes;
    static_assert(work + 2 * tableFloatBytes + 3 * operandBytes <= 192 * 1024);

    InitSocState();
    // The input region is free by the time the rounded Q/K output is written.
    const LocalTensor<bfloat16_t> input(TPosition::VECIN, 0, Rows * width);
    const LocalTensor<bfloat16_t> output(TPosition::VECOUT, 0, Rows * qkDim);
    const LocalTensor<bfloat16_t> cosInput(TPosition::VECIN, xBytes, Rows * dim);
    const LocalTensor<bfloat16_t> sinInput(TPosition::VECIN, xBytes + tableBytes, Rows * dim);
    const LocalTensor<bfloat16_t> valueOutput(
        TPosition::VECOUT, xBytes + 2 * tableBytes, Rows * dim);
    const LocalTensor<float> cosTable(TPosition::VECCALC, work, Rows * dim);
    const LocalTensor<float> sinTable(TPosition::VECCALC, work + tableFloatBytes, Rows * dim);
    const LocalTensor<float> operand(
        TPosition::VECCALC, work + 2 * tableFloatBytes, Rows * qkDim);
    const LocalTensor<float> cosProduct(TPosition::VECCALC,
        work + 2 * tableFloatBytes + operandBytes, Rows * qkDim);
    const LocalTensor<float> sinProduct(TPosition::VECCALC,
        work + 2 * tableFloatBytes + 2 * operandBytes, Rows * qkDim);

    GlobalTensor<bfloat16_t> gx, gc, gs, gq, gk, packed;
    gx.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(x));
    gc.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(cos));
    gs.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(sin));
    gq.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(q));
    gk.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(k));
    packed.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(packedValue));

    DataCopy(input, gx[first * width], Rows * width);
    DataCopy(cosInput, gc[first * dim], Rows * dim);
    DataCopy(sinInput, gs[first * dim], Rows * dim);
    SetFlag<HardEvent::MTE2_V>(0);
    WaitFlag<HardEvent::MTE2_V>(0);

    Cast(cosTable, cosInput, RoundMode::CAST_NONE, Rows * dim);
    Cast(sinTable, sinInput, RoundMode::CAST_NONE, Rows * dim);
#pragma unroll
    for (uint32_t row = 0; row < Rows; ++row) {
        Cast(operand[row * qkDim], input[row * width], RoundMode::CAST_NONE, qkDim);
        Copy(valueOutput[row * group].ReinterpretCast<uint16_t>(),
            input[row * width + qkDim].ReinterpretCast<uint16_t>(), uint64_t{128}, 2,
            CopyRepeatParams{Rows, 1, 8 * Rows, 8});
    }
    PipeBarrier<PIPE_V>();
    // Negate the upper-half sine before multiplication, then store both
    // products in the opposite half. A single contiguous add finishes RoPE.
#pragma unroll
    for (uint32_t row = 0; row < Rows; ++row) {
        auto highSine = sinTable[row * dim + half];
        Muls(highSine, highSine, -1.0f, half);
    }
    PipeBarrier<PIPE_V>();
    const BinaryRepeatParams broadcast{1, 1, 1, headStride, headStride, 0};
#pragma unroll
    for (uint32_t row = 0; row < Rows; ++row) {
        const uint32_t base = row * qkDim;
    #pragma unroll
        for (uint32_t i = 0; i < dim; i += lanes) {
            Mul(cosProduct[base + i], operand[base + i], cosTable[row * dim + i],
                lanes, qkHeads, broadcast);
            Mul(sinProduct[base + (i ^ half)], operand[base + i],
                sinTable[row * dim + i], lanes, qkHeads, broadcast);
        }
    }
    PipeBarrier<PIPE_V>();
    Add(cosProduct, cosProduct, sinProduct, Rows * qkDim);
    PipeBarrier<PIPE_V>();
    Cast(output, cosProduct, RoundMode::CAST_RINT, Rows * qkDim);
    SetFlag<HardEvent::V_MTE3>(0);
    WaitFlag<HardEvent::V_MTE3>(0);
    DataCopy(gq[first * qDim], output, DataCopyParams{Rows, qDim / group, dim / group, 0});
    DataCopy(gk[first * dim], output[qDim], DataCopyParams{Rows, dim / group, qDim / group, 0});
    DataCopy(packed[first * group], valueOutput,
        DataCopyParams{planes, Rows, 0, uint16_t(packedRows - Rows)});
}
