#include "kernel_operator.h"
#include "adv_api/matmul/matmul_intf.h"
#include "adv_api/matmul/constant_tiling.h"

using namespace AscendC;
namespace {
constexpr int kRows = 768;
constexpr int kWidth = 1152;
constexpr int kCoreM = 128;
constexpr int kCoreN = 384;
constexpr int kTile = 128;
constexpr int kPanelK = 384;
constexpr int kColGroups = kWidth / kCoreN;
static_assert(kRows % kCoreM == 0 && kWidth % kCoreN == 0);
using A = MatmulType<TPosition::GM, CubeFormat::ND, bfloat16_t>;
using B = MatmulType<TPosition::GM, CubeFormat::NZ, bfloat16_t>;
using C = MatmulType<TPosition::GM, CubeFormat::ND, bfloat16_t>;
using Bias = MatmulType<TPosition::GM, CubeFormat::ND, float>;

__aicore__ constexpr auto MakeTiling() {
    auto config = GetMDLConfig();
    config.enUnitFlag = true;
    config.singleCoreM = kCoreM;
    config.singleCoreN = kCoreN;
    config.singleCoreK = kWidth;
    config.basicM = kTile;
    config.basicN = kTile;
    config.basicK = kTile;
    using Tile = Std::integral_constant<int, kTile>;
    using Width = Std::integral_constant<int, kWidth>;
    using Panel = Std::integral_constant<int, kPanelK>;
    using Single = Std::tuple<Std::integral_constant<int, kCoreM>,
                            Std::integral_constant<int, kCoreN>, Width>;
    using L1 = Std::tuple<Tile, Tile, Width, Panel>;
    using Base = Std::tuple<Tile, Tile, Tile>;
    auto tiling = GetMatmulApiTiling<A, B, C, Bias, Single, L1, Base>(config);
    // Reuse the full activation panel across the three column tiles.
    tiling.depthA1 = tiling.stepKa;
    tiling.shareL1Size = GetL1UsedSize<A, B, C, Bias>(config, tiling.depthA1, tiling.depthB1);
    return tiling;
}
constexpr auto kTiling = MakeTiling();
}

extern "C" __global__ __aicore__ void pi05_vision_out_cube(
    GM_ADDR input, GM_ADDR weight, GM_ADDR output) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    const int row = GetBlockIdx() / kColGroups * kCoreM;
    const int col = GetBlockIdx() % kColGroups * kCoreN;
    GlobalTensor<bfloat16_t> a, b, c;
    a.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(input) + row * kWidth);
    b.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(weight) + col * kWidth);
    c.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(output) + row * kWidth + col);
    TPipe pipe;
    MatmulImpl<A, B, C, Bias, kTiling> matmul;
    matmul.SetSubBlockIdx(0);
    matmul.Init(static_cast<const TCubeTiling*>(nullptr), &pipe);
    matmul.SetOrgShape(kRows, kWidth, kWidth);
    matmul.SetSingleShape(kCoreM, kCoreN, kWidth);
    matmul.SetTensorA(a);
    matmul.SetTensorB(b);
    matmul.IterateAll(c);
    matmul.End();
}
