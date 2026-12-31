#include "kernel_operator.h"
#include "catlass/arch/arch.hpp"
#include "catlass/gemm/dispatch_policy.hpp"
#include "catlass/gemm/block/block_mmad.hpp"

extern "C" __global__ __aicore__ void apxinf_action_down_nz_910b(
    GM_ADDR input, GM_ADDR weight, GM_ADDR output)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    using namespace AscendC;
    using namespace Catlass;

    constexpr uint32_t Rows = 50;
    constexpr uint32_t PackedRows = 64;
    constexpr uint32_t InputWidth = 4096;
    constexpr uint32_t OutputWidth = 1024;
    constexpr uint32_t TileCols = 64;
    const uint32_t column = GetBlockIdx() * TileCols;
    using Nd = Gemm::GemmType<bfloat16_t, layout::RowMajor>;
    using Nz = Gemm::GemmType<bfloat16_t, layout::zN>;
    using TileCopy = Gemm::Tile::TileCopy<Arch::AtlasA2, Nd, Nz, Nd>;
    struct PackedTileCopy : TileCopy {
        using CopyGmToL1A = Gemm::Tile::CopyGmToL1<Arch::AtlasA2, Nz>;
    };
    using Pipeline = Gemm::Block::BlockMmad<
        Gemm::MmadAtlasA2Pingpong<true>, GemmShape<PackedRows, TileCols, 512>,
        GemmShape<PackedRows, TileCols, 128>, Nz, Nz, Nd, void, PackedTileCopy>;

    GlobalTensor<bfloat16_t> a, b, out;
    a.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(input));
    b.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(weight));
    out.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(output));
    const auto aLayout = layout::zN::MakeLayout<bfloat16_t>(PackedRows, InputWidth);
    const auto bLayout = layout::zN::MakeLayout<bfloat16_t>(InputWidth, OutputWidth);
    const auto cLayout = layout::RowMajor(Rows, OutputWidth);
    Arch::Resource<Arch::AtlasA2> resource;
    Pipeline matmul(resource);
    matmul(a, aLayout, b[bLayout.GetOffset({0, column})], bLayout,
           out[cLayout.GetOffset({0, column})], cLayout, {Rows, TileCols, InputWidth});
}
