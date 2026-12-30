#include "kernel_operator.h"
#if defined(__DAV_C220_CUBE__)
#include "adv_api/matmul/matmul_intf.h"
#include "adv_api/matmul/constant_tiling.h"
#endif

namespace {
using namespace AscendC;

constexpr int Rows = 868;
constexpr int Fractal = 16;
constexpr int PackedRows = (Rows + Fractal - 1) / Fractal * Fractal;
constexpr int Inner = 1024;
constexpr int Width = 4096;
constexpr int TileRows = 192;
constexpr int TileCols = 128;
constexpr int RowSlabs = (Rows + TileRows - 1) / TileRows;
constexpr int ColGroups = 4;
constexpr int GroupCols = Width / ColGroups;
constexpr int TilesPerCore = GroupCols / TileCols;
constexpr int Slots = 2;
constexpr int SlotElements = TileRows * TileCols;
constexpr int Ready = 4;
constexpr int Released = Ready + Slots;
constexpr uint8_t IntraCore = 2;
// Spread the 880 padded rows evenly over the five row slabs (176/176/176/176/164)
// instead of 192/192/192/192/100, so the critical core processes 176 rows while
// the matmul tiling and slot layout stay unchanged.
constexpr int StepRows = 11 * Fractal;
static_assert(Width % ColGroups == 0 && GroupCols % TileCols == 0);
static_assert(StepRows <= TileRows && StepRows % Fractal == 0);
static_assert(RowSlabs * StepRows >= Rows && (RowSlabs - 1) * StepRows < Rows);

struct Slab {
    int row, col, rows;

    __aicore__ explicit Slab(int core)
        : row(core % RowSlabs * StepRows), col(core / RowSlabs * GroupCols),
          rows(Rows - row < StepRows ? Rows - row : StepRows) {}
};

#if defined(__DAV_C220_CUBE__)
using A = MatmulType<TPosition::GM, CubeFormat::ND, bfloat16_t>;
using B = MatmulType<TPosition::GM, CubeFormat::NZ, bfloat16_t>;
using C = MatmulType<TPosition::GM, CubeFormat::ND, bfloat16_t>;
using Bias = MatmulType<TPosition::GM, CubeFormat::ND, float>;

__aicore__ constexpr auto MakeTiling()
{
    constexpr int CubeK = 64;
    auto config = GetMDLConfig();
    config.enUnitFlag = true;
    config.singleCoreM = TileRows;
    config.singleCoreN = GroupCols;
    config.singleCoreK = Inner;
    config.basicM = TileRows;
    config.basicN = TileCols;
    config.basicK = CubeK;
    using M = Std::integral_constant<int, TileRows>;
    using N = Std::integral_constant<int, TileCols>;
    using K = Std::integral_constant<int, CubeK>;
    using FullK = Std::integral_constant<int, Inner>;
    using Single = Std::tuple<M, Std::integral_constant<int, GroupCols>, FullK>;
    using L1 = Std::tuple<M, N, FullK, K>;
    using Base = Std::tuple<M, N, K>;
    auto tiling = GetMatmulApiTiling<A, B, C, Bias, Single, L1, Base>(config);
    // Reuse the activation slab over eight column tiles. It occupies 384 KiB
    // of L1, with two 16 KiB panels for the weights.
    tiling.depthA1 = tiling.stepM * tiling.stepKa;
    tiling.shareL1Size = GetL1UsedSize<A, B, C, Bias>(config, tiling.depthA1, tiling.depthB1);
    return tiling;
}

constexpr auto Tiling = MakeTiling();

__aicore__ inline void Project(GM_ADDR input, GM_ADDR weight, GM_ADDR bias,
                               const GlobalTensor<bfloat16_t> &scratch, const Slab &slab)
{
    GlobalTensor<bfloat16_t> a, b;
    GlobalTensor<float> d;
    a.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(input) + slab.row * Inner);
    b.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(weight) + slab.col * Inner);
    d.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(bias) + slab.col);
    TPipe pipe;
    MatmulImpl<A, B, C, Bias, Tiling> matmul;
    matmul.SetSubBlockIdx(0);
    matmul.Init(static_cast<const TCubeTiling *>(nullptr), &pipe);
    matmul.SetOrgShape(Rows, GroupCols, Inner);
    matmul.SetSingleShape(slab.rows, GroupCols, Inner);
    matmul.SetTensorA(a);
    matmul.SetTensorB(b);
    // Bias participates in FP32 accumulation before the BF16 tile is stored.
    matmul.SetBias(d);
    for (int tile = 0; tile < TilesPerCore; ++tile) {
        const int slot = tile % Slots;
        if (tile >= Slots) {
            CrossCoreWaitFlag(Released + slot);
        }
        matmul.Iterate();
        matmul.GetTensorC(scratch[slot * SlotElements], 0, true);
        CrossCoreSetFlag<IntraCore, PIPE_FIX>(Ready + slot);
    }
    matmul.End();
}
#endif

#if defined(__DAV_C220_VEC__)
constexpr int BatchRows = 32;
constexpr int BatchElements = BatchRows * TileCols;
static_assert(TileRows / 2 % BatchRows == 0 && BatchRows % Fractal == 0);

__aicore__ inline void Prefetch(TQue<QuePosition::VECIN, 2> &inputs,
                               const GlobalTensor<bfloat16_t> &scratch, int offset, int count)
{
    auto source = inputs.AllocTensor<bfloat16_t>();
    DataCopy(source, scratch[offset], count * TileCols);
    inputs.EnQue(source);
}

__aicore__ inline void Activate(const GlobalTensor<bfloat16_t> &scratch, GM_ADDR output,
                                const Slab &slab, int lane)
{
    constexpr int RowsPerLane = TileRows / 2;
    constexpr int Bf16Block = 32 / sizeof(bfloat16_t);
    constexpr int ColumnBlocks = TileCols / Bf16Block;
    constexpr int GatherBlocks = 8;
    GlobalTensor<bfloat16_t> out;
    out.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(output));

    TPipe pipe;
    TQue<QuePosition::VECIN, 2> inputs;
    TQue<QuePosition::VECOUT, 2> outputs;
    TBuf<TPosition::VECCALC> work, rounded, gatherOffsets;
    pipe.InitBuffer(inputs, 2, BatchElements * sizeof(bfloat16_t));
    pipe.InitBuffer(outputs, 2, BatchElements * sizeof(bfloat16_t));
    pipe.InitBuffer(work, 2 * BatchElements * sizeof(float));
    pipe.InitBuffer(rounded, BatchElements * sizeof(bfloat16_t));
    pipe.InitBuffer(gatherOffsets, ColumnBlocks * BatchRows * sizeof(uint32_t));
    auto value = work.Get<float>();
    auto denominator = value[BatchElements];
    auto bf16 = rounded.Get<bfloat16_t>();
    auto offsets = gatherOffsets.Get<uint32_t>();
    // Gatherb takes one byte offset per 32-byte block, in column-block order.
    for (int row = 0; row < BatchRows; ++row) {
        offsets.SetValue(row, row * TileCols * sizeof(bfloat16_t));
    }
    const auto scalarToVector = pipe.FetchEventID(HardEvent::S_V);
    SetFlag<HardEvent::S_V>(scalarToVector);
    WaitFlag<HardEvent::S_V>(scalarToVector);
    auto signedOffsets = offsets.ReinterpretCast<int32_t>();
    for (int groups = 1; groups < ColumnBlocks; groups *= 2) {
        Adds(signedOffsets[groups * BatchRows], signedOffsets, groups * 32, groups * BatchRows);
        PipeBarrier<PIPE_V>();
    }

    const int first = lane * RowsPerLane;
    const int end = slab.rows < first + RowsPerLane ? slab.rows : first + RowsPerLane;
    for (int tile = 0; tile < TilesPerCore; ++tile) {
        const int slot = tile % Slots;
        const int offset = slot * SlotElements;
        CrossCoreWaitFlag(Ready + slot);
        Prefetch(inputs, scratch, offset + first * TileCols,
                 end - first < BatchRows ? end - first : BatchRows);
        for (int row = first; row < end; row += BatchRows) {
            const int count = end - row < BatchRows ? end - row : BatchRows;
            const int elements = count * TileCols;
            const int next = row + count;
            if (next < end) {
                Prefetch(inputs, scratch, offset + next * TileCols,
                         end - next < BatchRows ? end - next : BatchRows);
            }
            auto source = inputs.DeQue<bfloat16_t>();
            auto result = outputs.AllocTensor<bfloat16_t>();
            Cast(value, source, RoundMode::CAST_NONE, elements);
            inputs.FreeTensor(source);
            PipeBarrier<PIPE_V>();
            // GELU tanh approximation on the rounded biased projection.
            Mul(denominator, value, value, elements);
            Mul(denominator, denominator, value, elements);
            Muls(denominator, denominator, 0.044715f, elements);
            Add(denominator, denominator, value, elements);
            Muls(denominator, denominator, -1.5957691f, elements);
            Exp(denominator, denominator, elements);
            Adds(denominator, denominator, 1.0f, elements);
            Div(value, value, denominator, elements);
            Cast(bf16, value, RoundMode::CAST_RINT, elements);
            if (count < BatchRows) {
                Duplicate(bf16[elements].ReinterpretCast<uint16_t>(), uint16_t{0},
                          BatchElements - elements);
            }
            PipeBarrier<PIPE_V>();
            Gatherb(result.ReinterpretCast<uint16_t>(), bf16.ReinterpretCast<uint16_t>(),
                    offsets, ColumnBlocks * BatchRows / GatherBlocks,
                    GatherRepeatParams{1, GatherBlocks});
            outputs.EnQue(result);
            result = outputs.DeQue<bfloat16_t>();
            const auto packedCount =
                static_cast<uint16_t>((count + Fractal - 1) / Fractal * Fractal);
            const DataCopyParams store{ColumnBlocks, packedCount,
                                       static_cast<uint16_t>(BatchRows - packedCount),
                                       static_cast<uint16_t>(PackedRows - packedCount)};
            const int column = slab.col + tile * TileCols;
            DataCopy(out[column * PackedRows + (slab.row + row) * Bf16Block], result, store);
            outputs.FreeTensor(result);
        }
        if (tile + Slots < TilesPerCore) {
            CrossCoreSetFlag<IntraCore, PIPE_MTE2>(Released + slot);
        }
    }
}
#endif
} // namespace

extern "C" __global__ __aicore__ void apxinf_gemm_bias_gelu_bf16_910b(
    GM_ADDR input, GM_ADDR weight, GM_ADDR bias, GM_ADDR staging, GM_ADDR output)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
#if defined(__DAV_C220_CUBE__) || defined(__DAV_C220_VEC__)
    const int core = GetBlockIdx() / GetTaskRation();
    const Slab slab(core);
    GlobalTensor<bfloat16_t> scratch;
    scratch.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(staging)
                            + core * Slots * SlotElements);
#if defined(__DAV_C220_CUBE__)
    Project(input, weight, bias, scratch, slab);
#else
    Activate(scratch, output, slab, GetSubBlockIdx());
#endif
#endif
}
