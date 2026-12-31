#include "kernel_operator.h"
#include "catlass/arch/arch.hpp"
#include "catlass/gemm/dispatch_policy.hpp"
#include "catlass/gemm/block/block_mmad.hpp"

extern "C" __global__ __aicore__ void apxinf_action_qkv_910b(
    GM_ADDR input, GM_ADDR weight, GM_ADDR output)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    using namespace AscendC;
    using namespace Catlass;

    constexpr uint32_t Rows = 50;
    constexpr uint32_t TileRows = 64;
    constexpr uint32_t Hidden = 1024;
    constexpr uint32_t Width = 2560;
    constexpr uint32_t TileCols = 128;
    const uint32_t column = GetBlockIdx() * TileCols;

    using Nd = Gemm::GemmType<bfloat16_t, layout::RowMajor>;
    using Nz = Gemm::GemmType<bfloat16_t, layout::zN>;
    using Pipeline = Gemm::Block::BlockMmad<
        Gemm::MmadAtlasA2Pingpong<true>, GemmShape<TileRows, TileCols, 512>,
        GemmShape<TileRows, TileCols, 128>, Nd, Nz, Nd>;

    GlobalTensor<bfloat16_t> a, b, out;
    a.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(input));
    b.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(weight));
    out.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(output));
    const auto aLayout = layout::RowMajor(Rows, Hidden);
    const auto bLayout = layout::zN::MakeLayout<bfloat16_t>(Hidden, Width);
    const auto cLayout = layout::RowMajor(Rows, Width);

    Arch::Resource<Arch::AtlasA2> resource;
    Pipeline matmul(resource);
    matmul(a, aLayout, b[bLayout.GetOffset({0, column})], bLayout,
           out[cLayout.GetOffset({0, column})], cLayout, {Rows, TileCols, Hidden});
}
