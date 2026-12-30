#include "kernel_operator.h"
#include "adv_api/matmul/matmul_intf.h"
#include "adv_api/matmul/constant_tiling.h"

namespace {
using namespace AscendC;

constexpr int Rows = 868;
constexpr int Fractal = 16;
constexpr int PackedRows = (Rows + Fractal - 1) / Fractal * Fractal;
constexpr int Inner = 4096;
constexpr int Width = 1024;
constexpr int CoreRows = 176;
constexpr int CoreCols = 256;
constexpr int RowGroups = (Rows + CoreRows - 1) / CoreRows;
static_assert(RowGroups == 5 && Width / CoreCols == 4 && Width % CoreCols == 0);

using A = MatmulType<TPosition::GM, CubeFormat::NZ, bfloat16_t>;
using B = MatmulType<TPosition::GM, CubeFormat::NZ, bfloat16_t>;
using C = MatmulType<TPosition::GM, CubeFormat::ND, bfloat16_t>;
using Bias = MatmulType<TPosition::GM, CubeFormat::ND, float>;

__aicore__ constexpr auto MakeTiling()
{
    constexpr int TileCols = 128;
    constexpr int CubeK = 64;
    constexpr int PanelK = 256;
    auto config = GetMDLConfig();
    config.enUnitFlag = true;
    config.singleCoreM = CoreRows;
    config.singleCoreN = CoreCols;
    config.singleCoreK = Inner;
    config.basicM = CoreRows;
    config.basicN = TileCols;
    config.basicK = CubeK;
    using M = Std::integral_constant<int, CoreRows>;
    using N = Std::integral_constant<int, TileCols>;
    using K = Std::integral_constant<int, CubeK>;
    using Panel = Std::integral_constant<int, PanelK>;
    using Single = Std::tuple<M, Std::integral_constant<int, CoreCols>,
                              Std::integral_constant<int, Inner>>;
    using L1 = Std::tuple<M, N, Panel, Panel>;
    using Base = Std::tuple<M, N, K>;
    return GetMatmulApiTiling<A, B, C, Bias, Single, L1, Base>(config);
}

constexpr auto Tiling = MakeTiling();
} // namespace

extern "C" __global__ __aicore__ void apxinf_gemm_bias_from_nz_bf16_910b(
    GM_ADDR input, GM_ADDR weight, GM_ADDR bias, GM_ADDR output)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    const int row = GetBlockIdx() % RowGroups * CoreRows;
    const int col = GetBlockIdx() / RowGroups * CoreCols;
    const int validRows = Rows - row < CoreRows ? Rows - row : CoreRows;
    GlobalTensor<bfloat16_t> a, b, out;
    GlobalTensor<float> d;
    a.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(input) + row * Fractal);
    b.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(weight) + col * Inner);
    d.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(bias) + col);
    out.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(output) + row * Width + col);

    TPipe pipe;
    MatmulImpl<A, B, C, Bias, Tiling> matmul;
    matmul.SetSubBlockIdx(0);
    matmul.Init(static_cast<const TCubeTiling *>(nullptr), &pipe);
    // NZ input uses the padded row stride. The ND output has only valid rows.
    matmul.SetOrgShape(PackedRows, Width, Inner, Inner, Width);
    matmul.SetSingleShape(validRows, CoreCols, Inner);
    matmul.SetTensorA(a);
    matmul.SetTensorB(b);
    matmul.SetBias(d);
    matmul.IterateAll(out);
    matmul.End();
}
