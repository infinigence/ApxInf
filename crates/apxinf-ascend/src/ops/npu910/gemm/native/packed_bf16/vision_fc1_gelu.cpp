#include "kernel_operator.h"
#include "lib/activation/gelu.h"
#include "catlass/arch/arch.hpp"
#include "catlass/gemm/dispatch_policy.hpp"
#include "catlass/gemm/block/block_mmad.hpp"

namespace {
using namespace AscendC;

constexpr uint32_t Rows = 768;
constexpr uint32_t Cores = 20;
constexpr uint32_t Width = 4304;
constexpr uint32_t K = 1152;
constexpr uint32_t TileRows = 128;
constexpr uint32_t TileCols = 256;
constexpr uint32_t RowTiles = Rows / TileRows;
constexpr uint32_t Tiles = RowTiles * ((Width + TileCols - 1) / TileCols);
constexpr uint32_t SlotSize = TileRows * TileCols;
constexpr uint32_t Fractal = 16;
constexpr uint16_t Ready = 4;
constexpr uint16_t Released = 6;
constexpr uint8_t IntraCore = 2;

__aicore__ inline uint32_t Column(uint32_t tile)
{
    return tile / RowTiles * TileCols;
}

__aicore__ inline uint32_t Row(uint32_t tile)
{
    return tile % RowTiles * TileRows;
}

__aicore__ inline uint32_t WidthAt(uint32_t column)
{
    return Width - column < TileCols ? Width - column : TileCols;
}

__aicore__ inline uint32_t SlotOffset(uint32_t core, uint32_t slot)
{
    return (2 * core + slot) * SlotSize;
}

#if defined(__DAV_C220_CUBE__)
__aicore__ inline void Project(GM_ADDR input, GM_ADDR weight, GM_ADDR scratch)
{
    using namespace Catlass;
    using Nd = Gemm::GemmType<bfloat16_t, layout::RowMajor>;
    using Nz = Gemm::GemmType<bfloat16_t, layout::zN>;
    using Pipeline = Gemm::Block::BlockMmad<
        Gemm::MmadAtlasA2Pingpong<true>, GemmShape<TileRows, TileCols, 256>,
        GemmShape<TileRows, TileCols, 64>, Nd, Nz, Nd>;

    GlobalTensor<bfloat16_t> a, b, staging;
    a.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(input));
    b.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(weight));
    staging.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(scratch));

    const uint32_t core = GetBlockIdx();
    Arch::Resource<Arch::AtlasA2> resource;
    Pipeline matmul(resource);
    for (uint32_t tile = core, wave = 0; tile < Tiles; tile += Cores, ++wave) {
        const uint16_t slot = wave % 2;
        if (wave >= 2) {
            CrossCoreWaitFlag(Released + slot);
        }
        const uint32_t column = Column(tile);
        matmul(a[Row(tile) * K], layout::RowMajor(Rows, K),
               b[column * K], layout::zN::MakeLayout<bfloat16_t>(K, Width),
               staging[SlotOffset(core, slot)], layout::RowMajor(TileRows, TileCols),
               {TileRows, WidthAt(column), K});
        CrossCoreSetFlag<IntraCore, PIPE_FIX>(Ready + slot);
    }
}
#endif

#if defined(__DAV_C220_VEC__)
constexpr uint16_t Batch = 8;
constexpr uint32_t Elements = Batch * TileCols;

__aicore__ inline void Prefetch(TQue<QuePosition::VECIN, 2> &queue,
                               const GlobalTensor<bfloat16_t> &staging, uint32_t offset)
{
    auto source = queue.AllocTensor<bfloat16_t>();
    // The padded tail stays inside the staging slot and is discarded on store.
    DataCopy(source, staging[offset], Elements);
    queue.EnQue(source);
}

__aicore__ inline void Activate(GM_ADDR bias, GM_ADDR scratch, GM_ADDR output)
{
    constexpr uint32_t LaneRows = TileRows / 2;
    constexpr uint32_t Mask = 256 / sizeof(float);
    constexpr uint8_t RepeatStride = TileCols * sizeof(float) / 32;

    GlobalTensor<bfloat16_t> biasGm, staging, out;
    biasGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(bias));
    staging.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(scratch));
    out.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(output));

    TPipe pipe;
    TQue<QuePosition::VECIN, 2> inputQueue;
    TQue<QuePosition::VECOUT, 1> outputQueue;
    TBuf<TPosition::VECCALC> fp32, geluScratch, rounded, gatherOffsets;
    pipe.InitBuffer(inputQueue, 2, Elements * sizeof(bfloat16_t));
    pipe.InitBuffer(outputQueue, 2, Elements * sizeof(bfloat16_t));
    pipe.InitBuffer(fp32, (TileCols + 2 * Elements) * sizeof(float));
    pipe.InitBuffer(geluScratch, 2 * Elements * sizeof(float));
    pipe.InitBuffer(rounded, Elements * sizeof(bfloat16_t));
    pipe.InitBuffer(gatherOffsets, TileCols / Fractal * Batch * sizeof(uint32_t));
    auto biasFp32 = fp32.Get<float>();
    auto x = biasFp32[TileCols];
    auto y = x[Elements];
    auto bf16 = rounded.Get<bfloat16_t>();
    auto offsets = gatherOffsets.Get<uint32_t>();
    // Gather one 32-byte column block from each of the eight ND rows.
    for (uint32_t row = 0; row < Batch; ++row) {
        offsets.SetValue(row, row * TileCols * sizeof(bfloat16_t));
    }
    const auto scalarToVector = pipe.FetchEventID(HardEvent::S_V);
    SetFlag<HardEvent::S_V>(scalarToVector);
    WaitFlag<HardEvent::S_V>(scalarToVector);
    auto signedOffsets = offsets.ReinterpretCast<int32_t>();
    for (uint32_t groups = 1; groups < TileCols / Fractal; groups *= 2) {
        Adds(signedOffsets[groups * Batch], signedOffsets, static_cast<int32_t>(groups * 32),
             groups * Batch);
        PipeBarrier<PIPE_V>();
    }

    const uint32_t core = GetBlockIdx() / 2;
    const uint32_t laneStart = GetSubBlockIdx() * LaneRows;
    for (uint32_t tile = core, wave = 0; tile < Tiles; tile += Cores, ++wave) {
        const uint32_t column = Column(tile);
        const uint32_t width = WidthAt(column);
        const uint16_t slot = wave % 2;
        const auto slotOffset = SlotOffset(core, slot);

        auto biasTile = inputQueue.AllocTensor<bfloat16_t>();
        DataCopy(biasTile, biasGm[column], width);
        inputQueue.EnQue(biasTile);
        biasTile = inputQueue.DeQue<bfloat16_t>();
        Duplicate(biasFp32, 0.0f, TileCols);
        PipeBarrier<PIPE_V>();
        Cast(biasFp32, biasTile, RoundMode::CAST_NONE, width);
        inputQueue.FreeTensor(biasTile);

        CrossCoreWaitFlag(Ready + slot);
        const auto groups = static_cast<uint16_t>(width / Fractal);
        const DataCopyParams store{groups, Batch, 0, Rows - Batch};
        Prefetch(inputQueue, staging, slotOffset + laneStart * TileCols);
        for (uint32_t row = laneStart; row < laneStart + LaneRows; row += Batch) {
            if (row + Batch < laneStart + LaneRows) {
                Prefetch(inputQueue, staging, slotOffset + (row + Batch) * TileCols);
            }
            auto source = inputQueue.DeQue<bfloat16_t>();
            auto result = outputQueue.AllocTensor<bfloat16_t>();
            Cast(x, source, RoundMode::CAST_NONE, Elements);
            inputQueue.FreeTensor(source);
            PipeBarrier<PIPE_V>();
            for (uint32_t col = 0; col < TileCols; col += Mask) {
                Add(x[col], x[col], biasFp32[col], Mask, Batch,
                    {1, 1, 1, RepeatStride, RepeatStride, 0});
            }
            PipeBarrier<PIPE_V>();
            // Match the separate BF16 bias add before applying GELU.
            Cast(bf16, x, RoundMode::CAST_RINT, Elements);
            PipeBarrier<PIPE_V>();
            Cast(x, bf16, RoundMode::CAST_NONE, Elements);
            PipeBarrier<PIPE_V>();
            Gelu(y, x, geluScratch.Get<uint8_t>(), Elements);
            PipeBarrier<PIPE_V>();
            Cast(bf16, y, RoundMode::CAST_RINT, Elements);
            PipeBarrier<PIPE_V>();
            Gatherb(result.ReinterpretCast<uint16_t>(), bf16.ReinterpretCast<uint16_t>(),
                    offsets, groups, GatherRepeatParams{1, Batch});
            outputQueue.EnQue(result);
            result = outputQueue.DeQue<bfloat16_t>();
            DataCopy(out[column * Rows + (Row(tile) + row) * Fractal], result, store);
            outputQueue.FreeTensor(result);
        }
        if (tile + 2 * Cores < Tiles) {
            CrossCoreSetFlag<IntraCore, PIPE_MTE3>(Released + slot);
        }
    }
}
#endif
} // namespace

extern "C" __global__ __aicore__ void apxinf_vision_fc1_gelu_910b(
    GM_ADDR input, GM_ADDR weight, GM_ADDR bias, GM_ADDR scratch, GM_ADDR output)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
#if defined(__DAV_C220_CUBE__)
    Project(input, weight, scratch);
#elif defined(__DAV_C220_VEC__)
    Activate(bias, scratch, output);
#endif
}
