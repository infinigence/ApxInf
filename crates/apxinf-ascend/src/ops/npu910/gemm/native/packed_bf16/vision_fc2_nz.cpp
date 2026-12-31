#include "kernel_operator.h"
#include "catlass/arch/arch.hpp"
#include "catlass/gemm/dispatch_policy.hpp"
#include "catlass/gemm/block/block_mmad.hpp"

namespace {
using namespace AscendC;

constexpr uint32_t Rows = 768;
constexpr uint32_t Cores = 20;
constexpr uint32_t Width = 4304;
constexpr uint32_t K = 1152;

__aicore__ inline void ProjectDown(GM_ADDR input, GM_ADDR weight, GM_ADDR output)
{
    using namespace Catlass;
    constexpr uint32_t DownRows = 96;
    constexpr uint32_t DownCols = 240;
    constexpr uint32_t DownRowTiles = Rows / DownRows;
    constexpr uint32_t DownTiles = DownRowTiles * ((K + DownCols - 1) / DownCols);
    using Nd = Gemm::GemmType<bfloat16_t, layout::RowMajor>;
    using Nz = Gemm::GemmType<bfloat16_t, layout::zN>;
    using TileCopy = Gemm::Tile::TileCopy<Arch::AtlasA2, Nd, Nz, Nd>;
    struct PackedTileCopy : TileCopy {
        using CopyGmToL1A = Gemm::Tile::CopyGmToL1<Arch::AtlasA2, Nz>;
    };
    using Pipeline = Gemm::Block::BlockMmad<
        Gemm::MmadAtlasA2Pingpong<true>, GemmShape<DownRows, DownCols, 256>,
        GemmShape<DownRows, DownCols, 64>, Nz, Nz, Nd, void, PackedTileCopy>;

    GlobalTensor<bfloat16_t> a, b, out;
    a.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(input));
    b.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(weight));
    out.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(output));
    const auto aLayout = layout::zN::MakeLayout<bfloat16_t>(Rows, Width);
    const auto bLayout = layout::zN::MakeLayout<bfloat16_t>(Width, K);
    const auto cLayout = layout::RowMajor(Rows, K);
    Arch::Resource<Arch::AtlasA2> resource;
    Pipeline matmul(resource);
    for (uint32_t tile = GetBlockIdx(); tile < DownTiles; tile += Cores) {
        const uint32_t row = tile % DownRowTiles * DownRows;
        const uint32_t column = tile / DownRowTiles * DownCols;
        const uint32_t cols = K - column < DownCols ? K - column : DownCols;
        matmul(a[aLayout.GetOffset({row, 0})], aLayout,
               b[bLayout.GetOffset({0, column})], bLayout,
               out[cLayout.GetOffset({row, column})], cLayout,
               {DownRows, cols, Width});
    }
}

} // namespace

extern "C" __global__ __aicore__ void apxinf_vision_fc2_nz_910b(
    GM_ADDR input, GM_ADDR weight, GM_ADDR output)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    ProjectDown(input, weight, output);
}
