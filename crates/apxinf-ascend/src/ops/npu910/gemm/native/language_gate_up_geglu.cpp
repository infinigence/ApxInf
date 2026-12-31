#include "kernel_operator.h"
#include "adv_api/matmul/matmul_intf.h"
#include "adv_api/matmul/constant_tiling.h"
#include "language_geglu_layout.h"
using namespace AscendC;
namespace {
constexpr int M = 951, K = 2048, H = 16384;
constexpr int TM = 192, TN = 128, Half = TN / 2, Blocks = 20;
static_assert(Half == LanguageGegluLayout::PartialColumns);
constexpr int RowTiles = (M + TM - 1) / TM;
static_assert(M - (RowTiles - 1) * TM > TM / 2);
constexpr int ColTiles = H / Half;
constexpr int ColGroups = Blocks / RowTiles;
static_assert(Blocks % RowTiles == 0 && ColTiles % ColGroups == 0);
constexpr int TilesPerBlock = ColTiles / ColGroups;
constexpr int ColumnsPerBlock = TilesPerBlock * TN;
constexpr int SlotSize = TM * TN;
// The host reserves 256 rows per slot. Four slots let the Cube advance
// while both Vector sub-blocks read earlier tiles.
constexpr int SlotCount = 4;
static_assert(TilesPerBlock >= SlotCount);
constexpr int ReadyFlag = 4;
constexpr int ReuseFlag = ReadyFlag + SlotCount;
struct Tile {
    int row, col, rows;
    __aicore__ Tile(int block, int index)
        : row(block % RowTiles * TM),
          col((block / RowTiles * TilesPerBlock + index) * TN),
          rows(M - row < TM ? M - row : TM) {}
};
using A = MatmulType<TPosition::GM, CubeFormat::ND, int8_t>;
using B = MatmulType<TPosition::GM, CubeFormat::NZ, int8_t, true>;
using C = MatmulType<TPosition::GM, CubeFormat::ND, int32_t>;

__aicore__ constexpr auto MakeTiling() {
    auto cfg = GetMDLConfig();
    cfg.enUnitFlag = true;
    cfg.singleCoreM = TM;
    cfg.singleCoreN = ColumnsPerBlock;
    cfg.singleCoreK = K;
    cfg.basicM = TM;
    cfg.basicN = TN;
    cfg.basicK = 128;
    using TileM = Std::integral_constant<int, TM>;
    using TileN = Std::integral_constant<int, TN>;
    using Base = Std::tuple<TileM, TileN, Std::integral_constant<int, 128>>;
    using Single = Std::tuple<TileM,
        Std::integral_constant<int, ColumnsPerBlock>, Std::integral_constant<int, K>>;
    using APanel = Std::integral_constant<int, K>;
    using BPanel = Std::integral_constant<int, 512>;
    using L1 = Std::tuple<TileM, TileN, APanel, BPanel>;
    auto tiling = GetMatmulApiTiling<A, B, C, C, Single, L1, Base>(cfg);
    // One full activation slab and two 512-deep weight panels fill 512 KiB.
    tiling.depthA1 = tiling.stepM * tiling.stepKa;
    tiling.shareL1Size = GetL1UsedSize<A, B, C, C>(cfg, tiling.depthA1, tiling.depthB1);
    return tiling;
}
constexpr auto Tiling = MakeTiling();

__aicore__ inline void Produce(GM_ADDR input, GM_ADDR weight,
                               const GlobalTensor<int32_t>& slots, int block) {
    GlobalTensor<int8_t> a, b;
    a.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(input));
    b.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(weight));
    TPipe pipe;
    MatmulImpl<A, B, C, C, Tiling> mm;
    mm.SetSubBlockIdx(0);
    mm.Init(static_cast<const TCubeTiling*>(nullptr), &pipe);
    // Each block reuses its activation slab across consecutive column tiles.
    const Tile first(block, 0);
    // Each column group has its own transposed NZ stride in the packed weight.
    mm.SetOrgShape(M, ColumnsPerBlock, K);
    mm.SetSingleShape(first.rows, ColumnsPerBlock, K);
    mm.SetTensorA(a[first.row * K]);
    mm.SetTensorB(b[first.col * K], true);
    for (int count = 0; count < TilesPerBlock; ++count) {
        const int slot = count % SlotCount;
        if (count >= SlotCount) CrossCoreWaitFlag(ReuseFlag + slot);
        mm.Iterate();
        mm.GetTensorC(slots[slot * SlotSize], 0, true);
        NotifyEvent<PIPE_FIX>(ReadyFlag + slot);
    }
    for (int slot = 0; slot < SlotCount; ++slot) CrossCoreWaitFlag(ReuseFlag + slot);
    mm.End();
}

__aicore__ inline void Consume(GM_ADDR rowScale, GM_ADDR channel, GM_ADDR output, GM_ADDR partial,
                                const GlobalTensor<int32_t>& slots, int block, int lane) {
    // Process one quantizer row group per stripe to keep the Vector
    // accumulator and GeGLU buffers small.
    constexpr int Stripe = LanguageGegluLayout::RowsPerQuantBlock;
    constexpr int E = Stripe * Half;
    GlobalTensor<float> rows, channels, maxima;
    GlobalTensor<bfloat16_t> dst;
    rows.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(rowScale));
    channels.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(channel));
    maxima.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(partial));
    dst.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(output));
    TPipe pipe;
    TQue<QuePosition::VECIN, 2> accQ;
    TQue<QuePosition::VECIN, 1> channelQ, rowQ;
    TQue<QuePosition::VECOUT, 2> outQ;
    TQue<QuePosition::VECOUT, 2> maxQ;
    TBuf<TPosition::VECCALC> values, gates, scratch, rounded, broadcast;
    pipe.InitBuffer(maxQ, 2, (TM / 2) * sizeof(float));
    pipe.InitBuffer(accQ, 2, 2 * E * sizeof(int32_t));
    pipe.InitBuffer(channelQ, 1, ColumnsPerBlock * sizeof(float));
    pipe.InitBuffer(outQ, 2, Stripe * Half * sizeof(bfloat16_t));
    pipe.InitBuffer(values, E * sizeof(float));
    pipe.InitBuffer(gates, E * sizeof(float));
    pipe.InitBuffer(scratch, E * sizeof(float));
    pipe.InitBuffer(rounded, E * sizeof(bfloat16_t));
    pipe.InitBuffer(broadcast, (TM / 2) * 8 * sizeof(float));
    pipe.InitBuffer(rowQ, 1, (TM / 2) * sizeof(float));
    auto up = values.Get<float>();
    auto gate = gates.Get<float>();
    auto work = scratch.Get<float>();
    auto bf = rounded.Get<bfloat16_t>();
    auto scales = broadcast.Get<float>();
    const Tile first(block, 0);
    const int rowStart = lane * (TM / 2);
    const int rowCount = lane == 0 ? TM / 2 : first.rows - TM / 2;
    // Every column tile uses the same rows. Broadcast their scales once.
    auto rowScaleTile = rowQ.AllocTensor<float>();
    DataCopyPad(rowScaleTile, rows[first.row + rowStart],
                DataCopyExtParams{1, uint32_t(rowCount * sizeof(float)), 0, 0, 0},
                DataCopyPadExtParams<float>{false, 0, 0, 0});
    rowQ.EnQue(rowScaleTile);
    rowScaleTile = rowQ.DeQue<float>();
    Brcb(scales, rowScaleTile, (rowCount + 7) / 8, {1, 8});
    rowQ.FreeTensor(rowScaleTile);
    // Each block traverses a contiguous group of channel-scale tiles.
    auto channelTile = channelQ.AllocTensor<float>();
    DataCopy(channelTile, channels[first.col], ColumnsPerBlock);
    channelQ.EnQue(channelTile);
    channelTile = channelQ.DeQue<float>();
    for (int count = 0; count < TilesPerBlock; ++count) {
        const Tile tile(block, count);
        const auto s = channelTile[count * TN];
        const int slot = count % SlotCount;
        auto src = slots[slot * SlotSize + rowStart * TN];
        CrossCoreWaitFlag(ReadyFlag + slot);
        auto laneMax = maxQ.AllocTensor<float>();
        if (rowCount != TM / 2) {
            // Zero the aligned tail before the reduction fills its live rows.
            constexpr int TailStart = (M % (TM / 2)) / 8 * 8;
            Duplicate(laneMax[TailStart], 0.0f, TM / 2 - TailStart);
        }
        for (int row = 0; row < rowCount; row += Stripe) {
            const int len = rowCount - row < Stripe ? rowCount - row : Stripe;
            auto acc = accQ.AllocTensor<int32_t>();
            // Pack each projection half into contiguous UB rows for the casts.
            const DataCopyParams gather{uint16_t(len), Half / 8, Half / 8, 0};
            DataCopy(acc, src[row * TN], gather);
            DataCopy(acc[E], src[row * TN + Half], gather);
            if (row + len == rowCount) NotifyEvent<PIPE_MTE2>(ReuseFlag + slot);
            accQ.EnQue(acc);
            acc = accQ.DeQue<int32_t>();
            const int elements = len * Half;
            Cast(up, acc, RoundMode::CAST_NONE, elements);
            Cast(gate, acc[E], RoundMode::CAST_NONE, elements);
            accQ.FreeTensor(acc);
            Mul(up, up, s, Half, len, {1, 1, 1, 8, 8, 0});
            Mul(gate, gate, s[Half], Half, len, {1, 1, 1, 8, 8, 0});
            const auto rowScales = scales[row * 8];
            Mul(up, up, rowScales, Half, len, {1, 1, 0, 8, 8, 1});
            Mul(gate, gate, rowScales, Half, len, {1, 1, 0, 8, 8, 1});
            auto out = outQ.AllocTensor<bfloat16_t>();
            // Preserve the CANN projection rounding before applying GeGLU.
            Cast(bf, up, RoundMode::CAST_RINT, elements);
            Cast(up, bf, RoundMode::CAST_NONE, elements);
            Cast(bf, gate, RoundMode::CAST_RINT, elements);
            Cast(gate, bf, RoundMode::CAST_NONE, elements);
            constexpr float exponentScale = -1.5957691216057308f;
            Mul(work, gate, gate, elements);
            Muls(work, work, exponentScale * 0.044715f, elements);
            Adds(work, work, exponentScale, elements);
            Mul(work, work, gate, elements);
            Exp(work, work, elements);
            Adds(work, work, 1.0f, elements);
            Div(gate, gate, work, elements);
            Mul(up, up, gate, elements);
            Cast(out, up, RoundMode::CAST_RINT, elements);
            outQ.EnQue(out);
            out = outQ.DeQue<bfloat16_t>();
            const int col = tile.col / 2;
            auto target = dst[(tile.row + rowStart + row) * H + col];
            const DataCopyParams store{uint16_t(len), Half / 16, 0, (H - Half) / 16};
            DataCopy(target, out, store);
            outQ.FreeTensor(out);

            // The quantizer rounds the final row maximum once, after
            // combining the FP32 maxima from all column tiles.
            Abs(work, up, elements);
            WholeReduceMax(laneMax[row], work, Half, len, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
        }
        // Keep all column maxima for one quantizer block contiguous.
        using namespace LanguageGegluLayout;
        constexpr int Rows = RowsPerQuantBlock;
        constexpr int Columns = H / Half;
        static_assert((TM / 2) % Rows == 0);
        const int rowGroup = (tile.row + rowStart) / Rows;
        const int column = tile.col / TN;
        const int groups = (rowCount + Rows - 1) / Rows;
        maxQ.EnQue(laneMax);
        laneMax = maxQ.DeQue<float>();
        DataCopy(maxima[(rowGroup * Columns + column) * Rows], laneMax,
                 DataCopyParams{uint16_t(groups), Rows / 8, 0, (Columns - 1) * Rows / 8});
        maxQ.FreeTensor(laneMax);
    }
    channelQ.FreeTensor(channelTile);
}
}

extern "C" __global__ __aicore__ void pi05_language_gate_up_geglu(
    GM_ADDR input, GM_ADDR weight, GM_ADDR rows, GM_ADDR channels, GM_ADDR workspace,
    GM_ADDR output, GM_ADDR partial) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    const int block = GetBlockIdx() / GetTaskRation();
    GlobalTensor<int32_t> slots;
    slots.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(workspace) + block * SlotCount * SlotSize);
    if ASCEND_IS_AIC {
        Produce(input, weight, slots, block);
    }
    if ASCEND_IS_AIV {
        Consume(rows, channels, output, partial, slots, block, GetSubBlockIdx());
    }
}
