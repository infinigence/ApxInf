#include "kernel_operator.h"
#include "adv_api/matmul/matmul_intf.h"
#include "adv_api/matmul/constant_tiling.h"

using namespace AscendC;
namespace {
constexpr int kRows = 768;
constexpr int kWidth = 1152;
constexpr int kCols = 4352;
constexpr int kRowsPerCore = 128;
constexpr int kColsPerCore = 1536;
constexpr int kTileM = 128;
constexpr int kTileN = 256;
constexpr int kTileK = 64;
constexpr int kWeightPanelK = 128;
constexpr int kRowParts = kRows / kRowsPerCore;
constexpr int kOtherColsPerCore = (kCols - kColsPerCore) / 2;
static_assert(kColsPerCore + 2 * kOtherColsPerCore == kCols);
static_assert(kColsPerCore % kTileN == 0 && kOtherColsPerCore % kTileN == kTileN / 2);
static_assert(kWidth % kWeightPanelK == 0 && kWeightPanelK % kTileK == 0);
using A = MatmulType<TPosition::GM, CubeFormat::ND, bfloat16_t>;
using B = MatmulType<TPosition::GM, CubeFormat::NZ, bfloat16_t>;
using C = MatmulType<TPosition::GM, CubeFormat::ND, bfloat16_t>;
using Bias = MatmulType<TPosition::GM, CubeFormat::ND, float>;
__aicore__ constexpr auto MakeTiling() {
    auto config = GetMDLConfig();
    config.enUnitFlag = true;
    config.singleCoreM = kRowsPerCore;
    config.singleCoreN = kColsPerCore;
    config.singleCoreK = kWidth;
    config.basicM = kTileM;
    config.basicN = kTileN;
    config.basicK = kTileK;
    using TileM = Std::integral_constant<int, kTileM>;
    using TileN = Std::integral_constant<int, kTileN>;
    using Single = Std::tuple<Std::integral_constant<int, kRowsPerCore>,
        Std::integral_constant<int, kColsPerCore>, Std::integral_constant<int, kWidth>>;
    using L1 = Std::tuple<TileM, TileN, Std::integral_constant<int, kWidth>,
        Std::integral_constant<int, kWeightPanelK>>;
    using Base = Std::tuple<TileM, TileN, Std::integral_constant<int, kTileK>>;
    auto tiling = GetMatmulApiTiling<A, B, C, Bias, Single, L1, Base>(config);
    // Keep the full activation panel resident across the column tiles.
    // One A panel and two B panels use 416 KiB before bias.
    tiling.depthA1 = tiling.stepKa;
    tiling.shareL1Size = GetL1UsedSize<A, B, C, Bias>(config, tiling.depthA1, tiling.depthB1);
    return tiling;
}
constexpr auto kTiling = MakeTiling();
}

extern "C" __global__ __aicore__ void pi05_vision_fc1_cube(
    GM_ADDR input, GM_ADDR weight, GM_ADDR bias, GM_ADDR output) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    // Adjacent blocks use the same weights for six disjoint row slabs.
    // The two shorter column groups end in a 128-column tile.
    const int colGroup = GetBlockIdx() / kRowParts;
    const int row = GetBlockIdx() % kRowParts * kRowsPerCore;
    const int col = colGroup == 0 ? 0 : kColsPerCore + (colGroup - 1) * kOtherColsPerCore;
    const int cols = colGroup == 0 ? kColsPerCore : kOtherColsPerCore;

    GlobalTensor<bfloat16_t> a, b, c;
    GlobalTensor<float> d;
    a.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(input) + row * kWidth);
    b.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(weight) + col * kWidth);
    c.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(output) + row * kCols + col);
    d.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(bias) + col);
    TPipe pipe;
    MatmulImpl<A, B, C, Bias, kTiling> matmul;
    matmul.SetSubBlockIdx(0);
    matmul.Init(static_cast<const TCubeTiling*>(nullptr), &pipe);
    matmul.SetOrgShape(kRows, kCols, kWidth);
    matmul.SetSingleShape(kRowsPerCore, cols, kWidth);
    matmul.SetTensorA(a);
    matmul.SetTensorB(b);
    matmul.SetBias(d);
    matmul.IterateAll(c);
    matmul.End();
}
