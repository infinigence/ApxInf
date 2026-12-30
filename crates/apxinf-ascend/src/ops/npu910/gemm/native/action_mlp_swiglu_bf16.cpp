// Fused 16-row Action MLP: interleaved gate/up projection, rounded BF16
// SwiGLU, then the down projection, all in one MIX launch.
//
// The 24 sequential Action layers each execute this MLP 5 times (once per
// Euler step). Previously the gate/up SwiGLU kernel and the down projection
// were two separate launches separated by a dispatch gap on the strictly
// sequential critical path. The two phases need a global barrier because
// every core's down projection reads all 2048 product columns written by all
// 16 gate/up cores, so both AIC and AIV sides call SyncAll<false>() once
// between the phases (the same AIC+AIV global barrier pattern used by the
// arch22 ops-blas mixed batched GEMM kernels). No arithmetic or rounding
// point changes: the gate/up projection, SwiGLU and down projection use the
// same CATLASS arithmetic as the separate kernels.

#include "gate_up_swiglu_bf16.h"

using namespace AscendC;

namespace {
#if defined(__DAV_C220_CUBE__)
__aicore__ inline void ActionDown(GM_ADDR product, GM_ADDR weight, GM_ADDR output)
{
    using namespace AscendC;
    using namespace Catlass;
    using Nd = Gemm::GemmType<bfloat16_t, layout::RowMajor>;
    using Nz = Gemm::GemmType<bfloat16_t, layout::zN>;
    using TileCopy = Gemm::Tile::TileCopy<Arch::AtlasA2, Nd, Nz, Nd>;
    using Pipeline = Gemm::Block::BlockMmad<
        Gemm::MmadAtlasA2Pingpong<true>,
        GemmShape<16, 64, 512>,
        GemmShape<16, 64, 128>,
        Nd, Nz, Nd, void, TileCopy>;

    GlobalTensor<bfloat16_t> a, b, out;
    a.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(product));
    b.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(weight));
    out.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(output));
    const auto aLayout = layout::RowMajor(16, 2048);
    const auto bLayout = layout::zN::MakeLayout<bfloat16_t>(2048, 1024);
    const auto cLayout = layout::RowMajor(16, 1024);
    Arch::Resource<Arch::AtlasA2> resource;
    Pipeline matmul(resource);
    const uint32_t column = GetBlockIdx() * 64;
    matmul(a, aLayout, b[bLayout.GetOffset({0, column})], bLayout,
           out[cLayout.GetOffset({0, column})], cLayout, {16, 64, 2048});
}
#endif
} // namespace

extern "C" __global__ __aicore__ void apxinf_action_mlp_swiglu_bf16_910b(
    GM_ADDR input, GM_ADDR gateUpWeight, GM_ADDR downWeight,
    GM_ADDR scratch, GM_ADDR product, GM_ADDR output)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
#if defined(__DAV_C220_CUBE__)
    Project<Action>(input, gateUpWeight, scratch);
    // Publish the completed Fixpipe handoffs before the global barrier.
    PipeBarrier<PIPE_ALL>();
#elif defined(__DAV_C220_VEC__)
    Activate<Action>(scratch, product);
    // Make the BF16 SwiGLU product writes visible to every core.
    PipeBarrier<PIPE_ALL>();
#endif
    // All 16 AIC cores and 32 AIV subcores meet here: phase 1 product complete.
    AscendC::SyncAll<false>();
#if defined(__DAV_C220_CUBE__)
    ActionDown(product, downWeight, output);
#endif
}
