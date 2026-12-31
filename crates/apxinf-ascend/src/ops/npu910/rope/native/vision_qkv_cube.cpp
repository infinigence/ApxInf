#include "kernel_operator.h"
#include "adv_api/matmul/matmul_intf.h"
#include "adv_api/matmul/constant_tiling.h"

using namespace AscendC;
namespace {
constexpr int kRows = 768;
constexpr int kWidth = 1152;
constexpr int kRowsPerCore = 128;
constexpr int kRowSlabs = kRows / kRowsPerCore;
constexpr int kTile = 128;
constexpr int kWeightPanelK = 384;
using A = MatmulType<TPosition::GM, CubeFormat::ND, bfloat16_t>;
using B = MatmulType<TPosition::GM, CubeFormat::NZ, bfloat16_t>;
using C = MatmulType<TPosition::GM, CubeFormat::ND, bfloat16_t>;
using Bias = MatmulType<TPosition::GM, CubeFormat::ND, float>;
__aicore__ constexpr auto MakeTiling() {
    auto config = GetMDLConfig();
    config.enUnitFlag = true;
    config.singleCoreM = kRowsPerCore;
    config.singleCoreN = kWidth;
    config.singleCoreK = kWidth;
    config.basicM = kTile;
    config.basicN = kTile;
    config.basicK = kTile;
    using Tile = Std::integral_constant<int, kTile>;
    using Width = Std::integral_constant<int, kWidth>;
    using Single = Std::tuple<Tile, Width, Width>;
    using L1 = Std::tuple<Tile, Tile, Width, Std::integral_constant<int, kWeightPanelK>>;
    using Base = Std::tuple<Tile, Tile, Tile>;
    auto tiling = GetMatmulApiTiling<A, B, C, Bias, Single, L1, Base>(config);
    // Reuse the full activation panel across the nine column tiles.
    // One A panel and two B panels use 480 KiB before bias.
    tiling.depthA1 = tiling.stepKa;
    tiling.shareL1Size = GetL1UsedSize<A, B, C, Bias>(config, tiling.depthA1, tiling.depthB1);
    return tiling;
}
constexpr auto kTiling = MakeTiling();
}

extern "C" __global__ __aicore__ void pi05_vision_qkv_cube(
    GM_ADDR input, GM_ADDR weight, GM_ADDR bias, GM_ADDR query, GM_ADDR key, GM_ADDR value) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    // Adjacent blocks read the same projection weights for disjoint BSND row slabs.
    const int projection = GetBlockIdx() / kRowSlabs;
    const int row = GetBlockIdx() % kRowSlabs * kRowsPerCore;
    const int weightCol = projection * kWidth;
    GM_ADDR output = projection == 0 ? query : (projection == 1 ? key : value);
    GlobalTensor<bfloat16_t> a, b, c;
    GlobalTensor<float> d;
    a.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(input) + row * kWidth);
    b.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(weight) + weightCol * kWidth);
    c.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(output) + row * kWidth);
    d.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(bias) + weightCol);
    TPipe pipe;
    MatmulImpl<A, B, C, Bias, kTiling> matmul;
    matmul.SetSubBlockIdx(0);
    matmul.Init(static_cast<const TCubeTiling*>(nullptr), &pipe);
    matmul.SetOrgShape(kRows, kWidth, kWidth);
    matmul.SetSingleShape(kRowsPerCore, kWidth, kWidth);
    matmul.SetTensorA(a);
    matmul.SetTensorB(b);
    matmul.SetBias(d);
    matmul.IterateAll(c);
    matmul.End();
}
