#include "kernel_operator.h"
#include "delta_projection_convolution.h"
#if defined(__DAV_C220_CUBE__)
#include <type_traits>
#include "catlass/arch/arch.hpp"
#include "catlass/gemm/dispatch_policy.hpp"
#include "catlass/gemm/block/block_mmad.hpp"
#endif

// One mixed kernel per 384-row DeltaNet layer: the cube half projects the
// normalized input through in_proj_z and in_proj_ab while the vector half runs
// the fused causal convolution + SiLU + L2 normalization of in_proj_qkv. Both
// halves read independent inputs and write disjoint outputs, so no cross-core
// handshake is needed and the vector conv_l2 work hides the two projections.
namespace {
using namespace AscendC;

constexpr uint32_t Rows = 384;
constexpr uint32_t Channels = 6144;
constexpr uint32_t Width = 128;
constexpr uint32_t Heads = 16;
constexpr uint32_t Planes = 3;
constexpr uint32_t Stripes = Planes * Heads;
constexpr uint16_t TileRows = 64;
constexpr uint32_t RowTiles = Rows / TileRows;
constexpr uint32_t Tiles = Stripes * RowTiles;
constexpr uint32_t Taps = 4;
constexpr uint32_t Blocks = 40;
constexpr uint32_t InputElements = (TileRows + Taps - 1) * Width;
constexpr uint32_t Elements = TileRows * Width;
constexpr uint32_t VectorLanes = 64;
constexpr uint32_t FloatLanesPerBlock = 8;
constexpr uint16_t RowBlocks = Width / FloatLanesPerBlock;
constexpr uint16_t HalfRowBlocks = VectorLanes / FloatLanesPerBlock;
constexpr uint16_t CopyBlocks = Width * sizeof(bfloat16_t) / 32;
constexpr uint16_t GapBlocks = (Channels - Width) * sizeof(bfloat16_t) / 32;
constexpr uint16_t OutGapBlocks = (Heads * Width - Width) * sizeof(bfloat16_t) / 32;
constexpr uint16_t CoefficientsOffset = InputElements * sizeof(bfloat16_t) / sizeof(float);

#if defined(__DAV_C220_CUBE__)
// Same row-major BF16 times FRACTAL_NZ BF16 projection used by the standalone
// 384-row projection kernels, kept file-local because native includes must
// stay inside the operator directory.
template <uint32_t Rows_, uint32_t Inner_, uint32_t Width_, uint32_t CubeCores_,
          uint32_t TileRows_, uint32_t TileCols_, uint32_t L1K_ = 256, uint32_t L0K_ = 64>
struct ProjectionGeometry {
    static constexpr uint32_t Rows = Rows_;
    static constexpr uint32_t Inner = Inner_;
    static constexpr uint32_t Width = Width_;
    static constexpr uint32_t CubeCores = CubeCores_;
    static constexpr uint32_t TileRows = TileRows_;
    static constexpr uint32_t TileCols = TileCols_;
    static constexpr uint32_t RowTiles = (Rows + TileRows - 1) / TileRows;
    static constexpr uint32_t ColGroups = CubeCores / RowTiles;
    static constexpr uint32_t GroupCols = Width / ColGroups;
    static constexpr uint32_t TilesPerCore = GroupCols / TileCols;
    static constexpr uint32_t L1K = L1K_;
    static constexpr uint32_t L0K = L0K_;
    static_assert(RowTiles > 0 && CubeCores % RowTiles == 0);
    static_assert(Width % ColGroups == 0 && GroupCols % TileCols == 0);
    static_assert(Inner % L1K == 0 && L1K % L0K == 0);
};

template <class G>
__aicore__ inline void ProjectRows(GM_ADDR input, GM_ADDR weight, GM_ADDR output)
{
    using namespace Catlass;
    using Nd = Gemm::GemmType<bfloat16_t, layout::RowMajor>;
    using Nz = Gemm::GemmType<bfloat16_t, layout::zN>;
    using TileCopy = Gemm::Tile::TileCopy<Arch::AtlasA2, Nd, Nz, Nd>;
    using Pipeline = Gemm::Block::BlockMmad<
        Gemm::MmadAtlasA2Pingpong<true>,
        GemmShape<G::TileRows, G::TileCols, G::L1K>,
        GemmShape<G::TileRows, G::TileCols, G::L0K>,
        Nd, Nz, Nd, void, TileCopy>;

    GlobalTensor<bfloat16_t> a, b, out;
    a.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(input));
    b.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(weight));
    out.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(output));
    const auto aLayout = layout::RowMajor(G::Rows, G::Inner);
    const auto bLayout = layout::zN::MakeLayout<bfloat16_t>(G::Inner, G::Width);
    const auto cLayout = layout::RowMajor(G::Rows, G::Width);
    Arch::Resource<Arch::AtlasA2> resource;
    Pipeline matmul(resource);

    const uint32_t core = GetBlockIdx();
    const uint32_t row = (core % G::RowTiles) * G::TileRows;
    const uint32_t firstCol = (core / G::RowTiles) * G::GroupCols;
    const uint32_t validRows = G::Rows - row < G::TileRows ? G::Rows - row : G::TileRows;
    const GemmCoord shape{validRows, G::TileCols, G::Inner};
    const auto inputTile = a[row * G::Inner];
    for (uint32_t tile = 0; tile < G::TilesPerCore; ++tile) {
        const uint32_t column = firstCol + tile * G::TileCols;
        matmul(inputTile, aLayout, b[bLayout.GetOffset({0, column})], bLayout,
               out[cLayout.GetOffset({row, column})], cLayout, shape);
    }
}
#endif

#if defined(__DAV_C220_VEC__)
struct ConvInputs {
    GlobalTensor<bfloat16_t> padded;
    GlobalTensor<float> taps[Taps];
};

__aicore__ inline void LoadTile(
    TQue<QuePosition::VECIN, 2>& queue, const ConvInputs& input, uint32_t tile)
{
    const uint32_t stripe = tile / RowTiles;
    const uint32_t row = (tile % RowTiles) * TileRows;
    const uint32_t column = stripe * Width;
    auto local = queue.AllocTensor<bfloat16_t>();
    DataCopy(local, input.padded[row * Channels + column],
             DataCopyParams{TileRows + Taps - 1, CopyBlocks, GapBlocks, 0});
    auto coefficients = local.ReinterpretCast<float>()[CoefficientsOffset];
    for (uint32_t tap = 0; tap < Taps; ++tap) {
        DataCopy(coefficients[tap * Width], input.taps[tap][column], Width);
    }
    queue.EnQue(local);
}

__aicore__ inline void ConvL2(
    GM_ADDR padded, GM_ADDR tap0, GM_ADDR tap1, GM_ADDR tap2, GM_ADDR tap3,
    GM_ADDR qOut, GM_ADDR kOut, GM_ADDR vOut, float eps)
{
    const uint32_t block = GetBlockIdx();
    const uint32_t begin = block * Tiles / Blocks;
    const uint32_t end = (block + 1) * Tiles / Blocks;
    if (begin == end) return;

    ConvInputs input;
    input.padded.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(padded));
    input.taps[0].SetGlobalBuffer(reinterpret_cast<__gm__ float*>(tap0));
    input.taps[1].SetGlobalBuffer(reinterpret_cast<__gm__ float*>(tap1));
    input.taps[2].SetGlobalBuffer(reinterpret_cast<__gm__ float*>(tap2));
    input.taps[3].SetGlobalBuffer(reinterpret_cast<__gm__ float*>(tap3));
    GlobalTensor<bfloat16_t> qGm, kGm, vGm;
    qGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(qOut));
    kGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(kOut));
    vGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(vOut));

    TPipe pipe;
    TQue<QuePosition::VECIN, 2> inputs;
    TQue<QuePosition::VECOUT, 2> outputs;
    TBuf<TPosition::VECCALC> scratch;
    pipe.InitBuffer(inputs, 2, InputElements * sizeof(bfloat16_t) + Taps * Width * sizeof(float));
    pipe.InitBuffer(outputs, 2, Elements * sizeof(bfloat16_t));
    pipe.InitBuffer(scratch,
                    (InputElements + 2 * Elements + TileRows * VectorLanes +
                     TileRows * (1 + FloatLanesPerBlock)) * sizeof(float));
    auto x = scratch.Get<float>();
    auto sum = x[InputElements];
    auto work = sum[Elements];
    auto halfSums = work[Elements];
    auto stats = halfSums[TileRows * VectorLanes];
    auto broadcast = stats[TileRows];

    LoadTile(inputs, input, begin);
    for (uint32_t tile = begin; tile < end; ++tile) {
        if (tile + 1 < end) {
            LoadTile(inputs, input, tile + 1);
        }
        const uint32_t stripe = tile / RowTiles;
        const uint32_t plane = stripe / Heads;
        const uint32_t head = stripe % Heads;
        const uint32_t row = (tile % RowTiles) * TileRows;
        auto local = inputs.DeQue<bfloat16_t>();
        auto coefficients = local.ReinterpretCast<float>()[CoefficientsOffset];
        auto out = outputs.AllocTensor<bfloat16_t>();
        Cast(x, local, RoundMode::CAST_NONE, InputElements);
        PipeBarrier<PIPE_V>();
        DeltaProjectionConvolution::Apply<TileRows, Width>(out, x, coefficients, sum, work);
        if (plane != 2) {
            PipeBarrier<PIPE_V>();
            // Widen the BF16 convolution result and normalize each head row.
            Cast(x, out, RoundMode::CAST_NONE, Elements);
            PipeBarrier<PIPE_V>();
            Mul(work, x, x, Elements);
            PipeBarrier<PIPE_V>();
            const BinaryRepeatParams firstPair{1, 1, 1, HalfRowBlocks, RowBlocks, RowBlocks};
            Add(halfSums, work, work[VectorLanes], VectorLanes, TileRows, firstPair);
            PipeBarrier<PIPE_V>();
            WholeReduceSum(stats, halfSums, VectorLanes, TileRows, 1, 1, HalfRowBlocks);
            PipeBarrier<PIPE_V>();
            Adds(stats, stats, eps, TileRows);
            PipeBarrier<PIPE_V>();
            Rsqrt(stats, stats, TileRows);
            PipeBarrier<PIPE_V>();
            Brcb(broadcast, stats, TileRows / FloatLanesPerBlock, {1, FloatLanesPerBlock});
            PipeBarrier<PIPE_V>();
            const BinaryRepeatParams rowScale{1, 1, 0, RowBlocks, RowBlocks, 1};
            Mul(x, x, broadcast, VectorLanes, TileRows, rowScale);
            Mul(x[VectorLanes], x[VectorLanes], broadcast, VectorLanes, TileRows, rowScale);
            PipeBarrier<PIPE_V>();
            Cast(out, x, RoundMode::CAST_RINT, Elements);
        }
        inputs.FreeTensor(local);
        outputs.EnQue(out);

        out = outputs.DeQue<bfloat16_t>();
        const uint32_t offset = row * (Heads * Width) + head * Width;
        GlobalTensor<bfloat16_t>& destination = plane == 0 ? qGm : plane == 1 ? kGm : vGm;
        DataCopy(destination[offset], out,
                 DataCopyParams{TileRows, CopyBlocks, 0, OutGapBlocks});
        outputs.FreeTensor(out);
    }
}
#endif
} // namespace

extern "C" __global__ __aicore__ void apxinf_delta_proj_conv_384_bf16_910b(
    GM_ADDR input, GM_ADDR padded,
    GM_ADDR tap0, GM_ADDR tap1, GM_ADDR tap2, GM_ADDR tap3,
    GM_ADDR z_weight, GM_ADDR ab_weight, GM_ADDR gate_out, GM_ADDR ab_out,
    GM_ADDR q_out, GM_ADDR k_out, GM_ADDR v_out, float eps)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    using namespace AscendC;
#if defined(__DAV_C220_CUBE__)
    ProjectRows<ProjectionGeometry<384, 2048, 2048, 20, 80, 256>>(
        input, z_weight, gate_out);
    PipeBarrier<PIPE_ALL>();
    if (GetBlockIdx() < 5) {
        ProjectRows<ProjectionGeometry<384, 2048, 32, 5, 80, 32, 512, 128>>(
            input, ab_weight, ab_out);
    }
#elif defined(__DAV_C220_VEC__)
    ConvL2(padded, tap0, tap1, tap2, tap3, q_out, k_out, v_out, eps);
#endif
}

// The W8A8 DeltaNet path projects in_proj_z with the INT8 cube kernel; this
// mixed kernel hides the BF16 in_proj_ab projection on five cube cores under
// the same vector causal convolution + SiLU + L2 normalization.
extern "C" __global__ __aicore__ void apxinf_delta_ab_conv_384_bf16_910b(
    GM_ADDR input, GM_ADDR ab_weight, GM_ADDR ab_out,
    GM_ADDR padded,
    GM_ADDR tap0, GM_ADDR tap1, GM_ADDR tap2, GM_ADDR tap3,
    GM_ADDR q_out, GM_ADDR k_out, GM_ADDR v_out, float eps)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    using namespace AscendC;
#if defined(__DAV_C220_CUBE__)
    if (GetBlockIdx() < 5) {
        ProjectRows<ProjectionGeometry<384, 2048, 32, 5, 80, 32, 512, 128>>(
            input, ab_weight, ab_out);
    }
#elif defined(__DAV_C220_VEC__)
    ConvL2(padded, tap0, tap1, tap2, tap3, q_out, k_out, v_out, eps);
#endif
}
