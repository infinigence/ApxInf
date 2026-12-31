// Dual shared-A GEMM epilogue for the PI0.5 action gate/up projection.
// The two GEMMs produce the gate and up halves in one kernel; GeGLU is
// applied before the [M,N] result is written back, so the separate
// geglu_small_output launch and its [M,2N] intermediate disappear.

#ifndef APXINF_DUAL_GELU_EPILOGUE_HPP
#define APXINF_DUAL_GELU_EPILOGUE_HPP

#include "catlass/catlass.hpp"
#include "catlass/epilogue/tile/tile_silu_mul.h"

namespace ApxInf::Epilogue {

template <class ElementOutput>
struct TileGeluMul {
    template <class TensorOutput, class TensorD0, class TensorD1, class TensorCast, class TensorBias>
    CATLASS_DEVICE void operator()(
        TensorOutput& output, TensorD0& d0, TensorD1& d1, TensorCast& castOutput, TensorBias& bias0,
        TensorBias& bias1, uint32_t localM, uint32_t cols, uint32_t strideN, uint32_t elementCount)
    {
        // Row-broadcast the per-column gate/up bias over the M rows.
        constexpr uint32_t elemsPerRepeat = Catlass::BYTE_PER_VECTOR_FRACTAL / sizeof(float);
        constexpr uint32_t elemsPerBlock = Catlass::BYTE_PER_C0 / sizeof(float);
        AscendC::BinaryRepeatParams repeatParams;
        repeatParams.dstBlkStride = 1;
        repeatParams.src0BlkStride = 1;
        repeatParams.src1BlkStride = 1;
        repeatParams.dstRepStride = strideN / elemsPerBlock;
        repeatParams.src0RepStride = strideN / elemsPerBlock;
        repeatParams.src1RepStride = 0;
        for (uint32_t colOffset = 0; colOffset < cols; colOffset += elemsPerRepeat) {
            uint32_t residue = cols - colOffset;
            uint64_t mask = (residue > elemsPerRepeat) ? elemsPerRepeat : residue;
            AscendC::Add(
                d0[colOffset], d0[colOffset], bias0[colOffset], mask, localM, repeatParams);
            AscendC::Add(
                d1[colOffset], d1[colOffset], bias1[colOffset], mask, localM, repeatParams);
        }
        AscendC::PipeBarrier<PIPE_V>();
        // gelu(x) = x / (1 + exp(-1.5957691216057308 * (x + 0.044715 x^3)))
        AscendC::Mul(output, d1, d1, elementCount);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mul(output, output, d1, elementCount);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Muls(output, output, 0.044715f, elementCount);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Add(output, output, d1, elementCount);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Muls(output, output, -1.5957691216057308f, elementCount);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Exp(output, output, elementCount);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Adds(output, output, 1.0f, elementCount);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Div(output, d1, output, elementCount);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mul(output, output, d0, elementCount);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(castOutput, output, AscendC::RoundMode::CAST_RINT, elementCount);
        AscendC::PipeBarrier<PIPE_V>();
    }
};

namespace Block {

template <
    class ElementOutput, class ElementInput, uint32_t BufferElements, int32_t V_MTE3_EVENT_ID = 0,
    int32_t MTE3_V_EVENT_ID = 1>
struct BlockEpilogueDualGeluMul {
    static constexpr uint32_t BUFFER_ELEMENTS = BufferElements;
    static constexpr int32_t V_MTE3_EVENT_ID_VALUE = V_MTE3_EVENT_ID;
    static constexpr int32_t MTE3_V_EVENT_ID_VALUE = MTE3_V_EVENT_ID;

    CATLASS_DEVICE static auto MakeInputTensor(uint32_t bufferIndex)
    {
        return AscendC::LocalTensor<ElementInput>(
            AscendC::TPosition::VECCALC, bufferIndex * BufferElements * sizeof(ElementInput), BufferElements);
    }

    CATLASS_DEVICE static auto MakeOutputTensor()
    {
        return MakeInputTensor(2);
    }

    CATLASS_DEVICE static auto MakeCastTensor()
    {
        return AscendC::LocalTensor<ElementOutput>(
            AscendC::TPosition::VECCALC, 3 * BufferElements * sizeof(ElementInput), BufferElements);
    }

    template <class TensorOutput, class TensorD0, class TensorD1, class TensorCast, class GlobalTensor, class GlobalBias>
    CATLASS_DEVICE void operator()(
        TensorOutput& output, TensorD0& d0, TensorD1& d1, TensorCast& castOutput, GlobalTensor& gmD, uint64_t dstOffset,
        uint32_t localM, uint32_t actualN, uint32_t strideN, uint64_t dstStride, uint32_t elementCount,
        GlobalBias& gmBias, uint64_t biasOffset, uint64_t biasHalfN)
    {
        auto ubRawBias = AscendC::LocalTensor<bfloat16_t>(
            AscendC::TPosition::VECCALC, 4 * BufferElements * sizeof(ElementInput), 512);
        auto ubBias = AscendC::LocalTensor<float>(
            AscendC::TPosition::VECCALC,
            4 * BufferElements * sizeof(ElementInput) + 512 * sizeof(bfloat16_t), 512);
        AscendC::DataCopyExtParams biasParams(1, actualN * sizeof(bfloat16_t), 0, 0, 0);
        AscendC::DataCopy(ubRawBias, gmBias[biasOffset], actualN);
        AscendC::DataCopy(ubRawBias[actualN], gmBias[biasOffset + biasHalfN], actualN);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(2);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(2);
        AscendC::Cast(ubBias, ubRawBias, AscendC::RoundMode::CAST_NONE, actualN * 2);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::DataCopyExtParams copyParams(
            localM, actualN * sizeof(ElementOutput),
            (strideN - actualN) / (Catlass::BYTE_PER_C0 / sizeof(ElementOutput)),
            (dstStride - actualN) * sizeof(ElementOutput), 0);
        auto bias0 = ubBias;
        auto bias1 = ubBias[actualN];
        TileGeluMul<ElementOutput>{}(
            output, d0, d1, castOutput, bias0, bias1, localM, actualN, strideN, elementCount);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(V_MTE3_EVENT_ID);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(V_MTE3_EVENT_ID);
        AscendC::DataCopyPad(gmD[dstOffset], castOutput, copyParams);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(MTE3_V_EVENT_ID);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(MTE3_V_EVENT_ID);
    }
};

} // namespace Block
} // namespace ApxInf::Epilogue

#endif // APXINF_DUAL_GELU_EPILOGUE_HPP
