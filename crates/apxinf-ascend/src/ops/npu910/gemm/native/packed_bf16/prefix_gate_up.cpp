#include "kernel_operator.h"
#include "catlass/arch/arch.hpp"
#include "catlass/gemm/dispatch_policy.hpp"
#include "catlass/gemm/block/block_mmad.hpp"
#include "catlass/gemm/block/block_swizzle.hpp"
#include "catlass/gemm/kernel/basic_matmul.hpp"

extern "C" __global__ __aicore__ void apxinf_prefix_gate_up_910b(
    GM_ADDR a, GM_ADDR b, GM_ADDR c)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    using namespace Catlass;

    constexpr uint32_t M = 951;
    constexpr uint32_t N = 32768;
    constexpr uint32_t K = 2048;
    using Nd = Gemm::GemmType<bfloat16_t, layout::RowMajor>;
    using Nz = Gemm::GemmType<bfloat16_t, layout::zN>;
    // Each L1 stage uses 192 KiB. The 256-column B tile uses half of L0B.
    using L1Tile = GemmShape<128, 256, 256>;
    using L0Tile = GemmShape<128, 256, 64>;
    using Pipeline = Gemm::Block::BlockMmad<
        Gemm::MmadAtlasA2Pingpong<true>, L1Tile, L0Tile, Nd, Nz, Nd>;
    using Scheduler = Gemm::Block::GemmIdentityBlockSwizzle<8, 0>;
    using Matmul = Gemm::Kernel::BasicMatmul<Pipeline, void, Scheduler>;
    Matmul matmul;
    matmul(Matmul::Params(
        {M, N, K}, a, layout::RowMajor(M, K),
        b, layout::zN::MakeLayout<bfloat16_t>(K, N),
        c, layout::RowMajor(M, N)));
}
