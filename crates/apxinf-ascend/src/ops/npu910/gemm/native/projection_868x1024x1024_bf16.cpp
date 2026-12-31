#include "kernel_operator.h"
#include "adv_api/matmul/matmul_intf.h"
#include "adv_api/matmul/constant_tiling.h"

namespace {
using namespace AscendC;

constexpr int Rows = 868;
constexpr int Inner = 1024;
constexpr int Width = 1024;
constexpr int TileRows = 176;
constexpr int TileCols = 128;
constexpr int CubeK = 64;
constexpr int PanelK = 256;
constexpr int RowSlabs = (Rows + TileRows - 1) / TileRows;
constexpr int ColGroups = 4;
constexpr int GroupCols = Width / ColGroups;
static_assert(RowSlabs == 5);
static_assert(Width % ColGroups == 0 && GroupCols % TileCols == 0);
static_assert(Inner % PanelK == 0 && PanelK % CubeK == 0);
static_assert(Rows > (RowSlabs - 1) * TileRows);

using A = MatmulType<TPosition::GM, CubeFormat::ND, bfloat16_t>;
using B = MatmulType<TPosition::GM, CubeFormat::NZ, bfloat16_t>;
using C = MatmulType<TPosition::GM, CubeFormat::ND, bfloat16_t>;

__aicore__ constexpr auto MakeTiling()
{
    auto config = GetMDLConfig();
    config.enUnitFlag = true;
    config.enableSetBias = false;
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
    using Panel = Std::integral_constant<int, PanelK>;
    using Single = Std::tuple<M, Std::integral_constant<int, GroupCols>, FullK>;
    // Reuse the full 176-row activation slab across the two column tiles:
    // 352 KiB activation panel plus two 64 KiB weight panels fit in L1.
    using L1 = Std::tuple<M, N, FullK, Panel>;
    using Base = Std::tuple<M, N, K>;
    auto tiling = GetMatmulApiTiling<A, B, C, C, Single, L1, Base>(config);
    tiling.depthA1 = tiling.stepM * tiling.stepKa;
    tiling.shareL1Size = GetL1UsedSize<A, B, C, C>(config, tiling.depthA1, tiling.depthB1);
    return tiling;
}

constexpr auto Tiling = MakeTiling();
} // namespace

extern "C" __global__ __aicore__ void apxinf_gemm_projection_868x1024x1024_bf16_910b(
    GM_ADDR input, GM_ADDR weight, GM_ADDR output)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    const int core = GetBlockIdx();
    const int row = core % RowSlabs * TileRows;
    const int col = core / RowSlabs * GroupCols;
    const int validRows = Rows - row < TileRows ? Rows - row : TileRows;
    GlobalTensor<bfloat16_t> a, b, c;
    a.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(input) + row * Inner);
    b.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(weight) + col * Inner);
    c.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(output) + row * Width + col);
    TPipe pipe;
    MatmulImpl<A, B, C, C, Tiling> matmul;
    matmul.SetSubBlockIdx(0);
    matmul.Init(static_cast<const TCubeTiling*>(nullptr), &pipe);
    matmul.SetOrgShape(Rows, Width, Inner);
    matmul.SetSingleShape(validRows, GroupCols, Inner);
    matmul.SetTensorA(a);
    matmul.SetTensorB(b);
    matmul.IterateAll(c);
    matmul.End();
}
