#include "kernel_operator.h"
#include "adv_api/matmul/matmul_intf.h"
#include "adv_api/matmul/constant_tiling.h"

using namespace AscendC;
namespace {
constexpr int kRows = 50;
constexpr int kWidth = 2560;
constexpr int kInner = 1024;
constexpr int kTileM = 64;
constexpr int kColumnsPerCore = 256;
constexpr int kWeightPanelK = 256;
constexpr int kTileK = 64;
static_assert(kWidth % kColumnsPerCore == 0);
using A = MatmulType<TPosition::GM, CubeFormat::ND, bfloat16_t>;
using B = MatmulType<TPosition::GM, CubeFormat::NZ, bfloat16_t>;
using C = MatmulType<TPosition::GM, CubeFormat::ND, bfloat16_t>;

__aicore__ constexpr auto MakeTiling() {
    auto config = GetMDLConfig();
    config.enUnitFlag = true;
    config.singleCoreM = kRows;
    config.singleCoreN = kColumnsPerCore;
    config.singleCoreK = kInner;
    config.basicM = kTileM;
    config.basicN = kColumnsPerCore;
    config.basicK = kTileK;
    config.enableSetBias = false;
    using M = Std::integral_constant<int, kTileM>;
    using N = Std::integral_constant<int, kColumnsPerCore>;
    using K = Std::integral_constant<int, kInner>;
    using Single = Std::tuple<Std::integral_constant<int, kRows>, N, K>;
    using L1 = Std::tuple<M, N, K, Std::integral_constant<int, kWeightPanelK>>;
    using Base = Std::tuple<M, N, Std::integral_constant<int, kTileK>>;
    auto tiling = GetMatmulApiTiling<A, B, C, C, Single, L1, Base>(config);
    tiling.depthA1 = tiling.stepKa;
    return tiling;
}

constexpr auto kTiling = MakeTiling();
}

extern "C" __global__ __aicore__ void pi05_overlap_qkv(
    GM_ADDR activation, GM_ADDR weight, GM_ADDR output) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    // A smaller launch grid lets this projection share Cube cores with the prefix.
    const int n = GetBlockIdx() * kColumnsPerCore;
    GlobalTensor<bfloat16_t> a, b, c;
    a.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(activation));
    b.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(weight) + n * kInner);
    c.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(output) + n);
    TPipe pipe;
    MatmulImpl<A, B, C, C, kTiling> matmul;
    matmul.SetSubBlockIdx(0);
    matmul.Init(static_cast<const TCubeTiling*>(nullptr), &pipe);
    matmul.SetOrgShape(kRows, kWidth, kInner);
    matmul.SetSingleShape(kRows, kColumnsPerCore, kInner);
    matmul.SetTensorA(a);
    matmul.SetTensorB(b);
    matmul.IterateAll(c);
    matmul.End();
}
