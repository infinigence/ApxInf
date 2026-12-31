#include "geglu_impl.h"
#include "prefix_gate_up_layout.h"
#include "catlass/arch/arch.hpp"
#include "catlass/gemm/dispatch_policy.hpp"
#include "catlass/gemm/block/block_mmad.hpp"
#include "catlass/gemm/block/block_swizzle.hpp"

namespace {
using namespace Catlass;
using namespace PrefixGateUpLayout;
using Nd = Gemm::GemmType<bfloat16_t, layout::RowMajor>;
using Nz = Gemm::GemmType<bfloat16_t, layout::zN>;

constexpr uint32_t Rows = 951;
constexpr uint32_t PaddedRows = 960;
constexpr uint32_t SlotSize = TileRows * TileCols;
constexpr uint32_t Cores = 20;
constexpr uint32_t Slots = 2;
constexpr uint16_t Ready = 4;
constexpr uint16_t Released = 6;
constexpr uint8_t IntraCore = 2;
using Schedule = Gemm::Block::GemmIdentityBlockSwizzle<8, 0>;

__aicore__ inline uint32_t SlotOffset(uint32_t core, uint32_t slot)
{
    return (Slots * core + slot) * SlotSize;
}

#if defined(__DAV_C220_CUBE__)
struct PackedTileCopy : Gemm::Tile::TileCopy<Arch::AtlasA2, Nd, Nz, Nd> {
    using CopyGmToL1A = Gemm::Tile::CopyGmToL1<Arch::AtlasA2, Nz>;

    struct CopyL1ToL0A {
        using LayoutSrc = layout::zN;
        using LayoutDst = layout::zZ;

        CATLASS_DEVICE
        void operator()(const LocalTensor<bfloat16_t> &dst,
            const LocalTensor<bfloat16_t> &src, const LayoutDst &l0a, const LayoutSrc &)
        {
            constexpr uint32_t MExtensionShift = 16;
            const uint32_t m = l0a.shape(0) * l0a.shape(1);
            const uint32_t k = l0a.shape(2) * l0a.shape(3);
            // CATLASS has already advanced src to the first K fractal of this slice.
            LoadData3DParamsV2Pro load;
            load.channelSize = k;
            load.extConfig = (uint64_t{m} << MExtensionShift) | k;
            LoadData(dst, src, load);
        }
    };

    struct CopyL0CToGm {
        CATLASS_DEVICE
        void operator()(const GlobalTensor<bfloat16_t> &dst,
            const LocalTensor<float> &src, const layout::RowMajor &tile,
            const layout::zN &l0c, uint8_t unitFlag = 0)
        {
            const auto staging = layout::zN::MakeLayout<bfloat16_t>(TileRows, TileCols);
            const auto extent = staging.GetTileLayout({tile.shape(0), tile.shape(1)});
            Gemm::Tile::CopyL0CToGm<Arch::AtlasA2, float, Nz>{}(dst, src, extent, l0c, unitFlag);
        }
    };
};

__aicore__ inline void Project(GM_ADDR input, GM_ADDR weight, GM_ADDR scratch)
{
    using Pipeline = Gemm::Block::BlockMmad<
        Gemm::MmadAtlasA2Pingpong<true>, GemmShape<TileRows, TileCols, 256>,
        GemmShape<TileRows, TileCols, 64>, Nz, Nz, Nd, void, PackedTileCopy>;
    Schedule schedule({Rows, 2 * Width, Hidden}, MakeCoord(TileRows, TileCols));
    GlobalTensor<bfloat16_t> a, b, staging;
    a.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(input));
    b.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(weight));
    staging.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(scratch));
    const auto aLayout = layout::zN::MakeLayout<bfloat16_t>(Rows, Hidden);
    const auto bLayout = layout::zN::MakeLayout<bfloat16_t>(Hidden, 2 * Width);
    const auto stagingExtent = layout::RowMajor(TileRows, TileCols);

    const uint32_t core = GetBlockIdx();
    Arch::Resource<Arch::AtlasA2> resource;
    Pipeline matmul(resource);
    // Read the L1 zN tile as a 1-by-TileRows feature map with a 1-by-1 filter.
    const uint8_t padding[4] = {};
    SetFmatrix(1, TileRows, padding, FmatrixMode::FMATRIX_LEFT);
    for (uint32_t tile = core, wave = 0; tile < schedule.GetCoreLoops(); tile += Cores, ++wave) {
        const uint16_t slot = wave % Slots;
        if (wave >= Slots) {
            CrossCoreWaitFlag(Released + slot);
        }
        const auto coord = schedule.GetBlockCoord(tile);
        matmul(a[aLayout.GetOffset({coord.m() * TileRows, 0})], aLayout,
               b[bLayout.GetOffset({0, coord.n() * TileCols})], bLayout,
               staging[SlotOffset(core, slot)], stagingExtent, schedule.GetActualBlockShape(coord));
        CrossCoreSetFlag<IntraCore, PIPE_FIX>(Ready + slot);
    }
}
#endif

#if defined(__DAV_C220_VEC__)
constexpr uint32_t LaneRows = TileRows / 2;
constexpr uint32_t Lanes = 16;
constexpr uint32_t Padding = PaddedRows - Rows;
constexpr uint32_t ValidTail = Rows % LaneRows;
static_assert(TailHalfCols % Lanes == 0 && TailHalfCols != 0);
static_assert(ValidTail + Padding == LaneRows);

template <uint32_t Columns>
__aicore__ inline void ActivateTile(
    GlobalTensor<bfloat16_t> &staging, GlobalTensor<bfloat16_t> &out,
    TQue<QuePosition::VECIN, 1> &inputQueue, TQue<QuePosition::VECOUT, 1> &outputQueue,
    LocalTensor<float> fp32, uint32_t offset, uint32_t row, uint32_t column)
{
    constexpr uint32_t Elements = LaneRows * Columns;
    auto source = inputQueue.AllocTensor<bfloat16_t>();
    const DataCopyParams load{Columns / Lanes, LaneRows, TileRows - LaneRows, 0};
    DataCopy(source, staging[offset], load);
    DataCopy(source[Elements], staging[offset + TileRows * Columns], load);
    inputQueue.EnQue(source);
    source = inputQueue.DeQue<bfloat16_t>();
    auto result = outputQueue.AllocTensor<bfloat16_t>();
    EvaluateGeGlu<Elements>(result, source, fp32, fp32[Elements], fp32[2 * Elements]);
    inputQueue.FreeTensor(source);
    if (row + LaneRows > Rows) {
        PipeBarrier<PIPE_V>();
        for (uint32_t fractal = 0; fractal < Columns / Lanes; ++fractal) {
            Duplicate(result[(fractal * LaneRows + ValidTail) * Lanes].ReinterpretCast<uint16_t>(),
                      uint16_t{0}, Padding * Lanes);
        }
    }
    outputQueue.EnQue(result);
    result = outputQueue.DeQue<bfloat16_t>();
    const DataCopyParams store{Columns / Lanes, LaneRows, 0, PaddedRows - LaneRows};
    DataCopy(out[column * PaddedRows + row * Lanes], result, store);
    outputQueue.FreeTensor(result);
}

__aicore__ inline void Activate(GM_ADDR scratch, GM_ADDR output)
{
    constexpr uint32_t Elements = LaneRows * HalfCols;
    const uint32_t core = GetBlockIdx() / 2;
    const uint32_t laneRow = GetSubBlockIdx() * LaneRows;
    Schedule schedule({Rows, 2 * Width, Hidden}, MakeCoord(TileRows, TileCols));
    GlobalTensor<bfloat16_t> staging, out;
    staging.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(scratch));
    out.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(output));

    TPipe pipe;
    TQue<QuePosition::VECIN, 1> inputQueue;
    TQue<QuePosition::VECOUT, 1> outputQueue;
    TBuf<TPosition::VECCALC> work;
    pipe.InitBuffer(inputQueue, 1, 2 * Elements * sizeof(bfloat16_t));
    pipe.InitBuffer(outputQueue, 1, Elements * sizeof(bfloat16_t));
    pipe.InitBuffer(work, 3 * Elements * sizeof(float));

    for (uint32_t tile = core, wave = 0; tile < schedule.GetCoreLoops(); tile += Cores, ++wave) {
        const auto coord = schedule.GetBlockCoord(tile);
        const uint32_t row = coord.m() * TileRows + laneRow;
        const uint32_t column = coord.n() * HalfCols;
        const uint16_t slot = wave % Slots;
        CrossCoreWaitFlag(Ready + slot);
        if (row < Rows) {
            const uint32_t offset = SlotOffset(core, slot) + laneRow * Lanes;
            if (column + HalfCols <= Width) {
                ActivateTile<HalfCols>(staging, out, inputQueue, outputQueue,
                                      work.Get<float>(), offset, row, column);
            } else {
                ActivateTile<TailHalfCols>(staging, out, inputQueue, outputQueue,
                                          work.Get<float>(), offset, row, column);
            }
        }
        // Both lanes consume and release each slot, including the inactive tail lane.
        if (tile + Slots * Cores < schedule.GetCoreLoops()) {
            CrossCoreSetFlag<IntraCore, PIPE_MTE3>(Released + slot);
        }
    }
}
#endif
} // namespace

extern "C" __global__ __aicore__ void apxinf_prefix_gate_up_geglu_910b(
    GM_ADDR input, GM_ADDR weight, GM_ADDR scratch, GM_ADDR output)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
#if defined(__DAV_C220_CUBE__)
    Project(input, weight, scratch);
#elif defined(__DAV_C220_VEC__)
    Activate(scratch, output);
#endif
}
