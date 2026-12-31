//! Basic BF16 GEMM with fused bias for the PI0.5 action-expert gate/up
//! projection ([50,1024] @ [1024,8192]).  Catlass is faster than the vendor
//! fused matmul on this weight-bandwidth-bound ascent-950 shape.

#ifndef K_MAX_SHAPE_DIM
#define K_MAX_SHAPE_DIM 0
#endif

#include "catlass/gemm/kernel/basic_matmul_tla.hpp"

#include "dual_gelu_epilogue.hpp"
#include "dual_matmul_gelu_tla.hpp"
#include "vision_qkv_split_matmul_tla.hpp"
#include "mx_geglu_quant_matmul.hpp"
#include "action_attention_pv.hpp"
#include "mx_gemm_norm_quant.hpp"
#include "mx_gemm_add_rmsnorm_quant.hpp"
#include "mx_gemm_action_gateup_geglu.hpp"
#include "mx_gemm_layernorm_quant.hpp"
#include "mx_gemm_gelu_quant.hpp"
#include "language_qkv_mx_split_rope.hpp"
#include "vision_qkv_mx_split.hpp"
#include "catlass/gemm/kernel/mx_matmul_tla.hpp"
#include "catlass/gemm/kernel/batched_matmul_tla.hpp"
#include "qk_softmax.hpp"
#include "action_attn_fused.hpp"
#include "action_qkv_mx_split_rope.hpp"

#include "catlass/gemm/block/block_mmad_dual_shared_a.h"
#include "splitk_matmul_mul.hpp"

#include "catlass/arch/arch.hpp"
#include "catlass/catlass.hpp"
#include "catlass/gemm/block/block_mmad.hpp"
#include "catlass/gemm/block/block_swizzle.hpp"
#include "catlass/gemm/device/device_gemm.hpp"
#include "catlass/gemm/dispatch_policy.hpp"
#include "catlass/gemm/gemm_type.hpp"
#include "catlass/layout/layout.hpp"
#include "catlass/status.hpp"
#include "tla/layout.hpp"

#include <acl/acl.h>
#include <platform/platform_ascendc.h>

#include <mutex>
#include <type_traits>

using namespace Catlass;
using namespace tla;

// ─── Profiling-friendly named kernel entries ────────────────────────────────
// The generic Catlass::KernelAdapter<...> template shows up in the msprof
// op_summary as a long mangled symbol that names neither the model layer nor
// the optimization.  Every instantiation that this file launches gets an
// extern "C" device entry named "<layer>_<op>_<optimization>" instead, so a
// profile is self-describing.  The aliases below mirror the tile/policy
// selections of the Run* helpers in this file; keep both sides in sync.
namespace apxinf_named {

using BF = bfloat16_t;
using ArchTag = Arch::Ascend950;
using Policy = Gemm::MmadPingpong<ArchTag, true, false, 1, false, 2, 2, 2, 2>;
using PolicyDual =
    Gemm::MmadDualSharedA<Gemm::MmadPingpong<ArchTag, true, false, 1, false, 2, 3, 2, 2>>;
using Swz3 = Gemm::Block::GemmIdentityBlockSwizzle<3, 0>;
using Swz1 = Gemm::Block::GemmIdentityBlockSwizzle<1, 0>;

// Action-expert QKV projection: [50,1024]@[1024,2560], deep K=256 L1 tile so
// the 20 N tiles x 2 K... (40 tasks) fill every cube core (RunQkvGemm).
template <class EB>
using QkvTileCopy = Gemm::Tile::PackedTileCopyTla<
    ArchTag, BF, layout::RowMajor, BF, layout::RowMajor, BF, layout::RowMajor, EB>;
template <class EB>
using QkvBlockMmad = Gemm::Block::BlockMmadTla<
    Policy, Shape<Int<128>, Int<128>, Int<256>>, Shape<Int<128>, Int<128>, Int<64>>,
    BF, BF, BF, EB, QkvTileCopy<EB>>;
using QkvKernel = Gemm::Kernel::BasicMatmulTla<QkvBlockMmad<BF>, void, Swz3>;
using QkvKernelNobias = Gemm::Kernel::BasicMatmulTla<QkvBlockMmad<void>, void, Swz3>;

// Action-expert gate/up projection GEMM, plain 256x256x128 tiles (RunGemm).
using GateupTileCopy = Gemm::Tile::PackedTileCopyTla<
    ArchTag, BF, layout::RowMajor, BF, layout::RowMajor, BF, layout::RowMajor, BF>;
using GateupBlockMmad = Gemm::Block::BlockMmadTla<
    Policy, Shape<Int<256>, Int<256>, Int<128>>, Shape<Int<256>, Int<256>, Int<64>>,
    BF, BF, BF, BF, GateupTileCopy>;
using GateupKernel = Gemm::Kernel::BasicMatmulTla<GateupBlockMmad, void, Swz3>;

// Vision-encoder QKV projection: N axis [Q|K|V] written straight into the
// three destination buffers (RunVisionQkvSplitGemm).
template <class EB>
using VisionTileCopy = Gemm::Tile::PackedTileCopyTla<
    ArchTag, BF, layout::RowMajor, BF, layout::RowMajor, BF, layout::RowMajor, EB>;
template <class EB>
using VisionBlockMmad = Gemm::Block::BlockMmadTla<
    Policy, Shape<Int<256>, Int<128>, Int<256>>, Shape<Int<256>, Int<128>, Int<64>>,
    BF, BF, BF, EB, VisionTileCopy<EB>>;
using VisionKernel = ApxInf::Gemm::Kernel::VisionQkvSplitMatmulTla<VisionBlockMmad<BF>, Swz3>;
using VisionKernelNobias =
    ApxInf::Gemm::Kernel::VisionQkvSplitMatmulTla<VisionBlockMmad<void>, Swz3>;

// Action-expert (DiT) gated projections -- attention o-proj and fc2/down --
// share this split-K kernel with the gate multiply (or the residual-add +
// RMSNorm epilogue) folded into the reduce (RunSplitkGemm); the launch picks
// the profiling name per shape.
template <class EB>
using SplitkTileCopy = Gemm::Tile::PackedTileCopyTla<
    ArchTag, BF, layout::RowMajor, BF, layout::RowMajor, BF, layout::RowMajor, EB>;
template <class EB>
using SplitkBlockMmad = Gemm::Block::BlockMmadTla<
    Policy, Shape<Int<256>, Int<64>, Int<256>>, Shape<Int<256>, Int<64>, Int<64>>,
    BF, BF, BF, EB, SplitkTileCopy<EB>>;
using SplitkSwz = Gemm::Block::SplitkGemmIdentityBlockSwizzle<3, 0>;
using SplitkKernel = ApxInf::Gemm::Kernel::SplitkMatmulMul<SplitkBlockMmad<void>, SplitkSwz>;
using SplitkKernelBias = ApxInf::Gemm::Kernel::SplitkMatmulMul<SplitkBlockMmad<BF>, SplitkSwz>;

// The attention o-projection (n = 1024, k = 2048) keeps the wider 128-wide N
// tile: only 8 base tiles exist across N, so at the split flag factor 3 this
// gives 24 tasks with 256-byte contiguous B-column slices, while the shared
// 64-wide tile used by fc2/down (n = 16384) would halve every B-row DMA burst
// to 128 bytes for no occupancy benefit.  Same split-K template, same FP32
// partial reduce, same numerics.
template <class EB>
using SplitkWideBlockMmad = Gemm::Block::BlockMmadTla<
    Policy, Shape<Int<256>, Int<128>, Int<256>>, Shape<Int<256>, Int<128>, Int<64>>,
    BF, BF, BF, EB, SplitkTileCopy<EB>>;
using SplitkWideKernel =
    ApxInf::Gemm::Kernel::SplitkMatmulMul<SplitkWideBlockMmad<void>, SplitkSwz>;
using SplitkWideKernelBias =
    ApxInf::Gemm::Kernel::SplitkMatmulMul<SplitkWideBlockMmad<BF>, SplitkSwz>;

// Action-expert dual gate/up GEMM sharing one A tile, GeGLU epilogue
// (RunGateupGelu): gate = A@B0, up = A@B1, out = gate * gelu(up).
using DualTileCopy = Gemm::Tile::PackedTileCopyTlaToUB<
    ArchTag, BF, layout::RowMajor, BF, layout::RowMajor, float, layout::RowMajor, void,
    Gemm::Tile::CopyL0CToUBMode::SPLIT_M>;
using DualBlockMmad = Gemm::Block::BlockMmadTla<
    PolicyDual, Shape<Int<128>, Int<128>, Int<128>>, Shape<Int<128>, Int<128>, Int<64>>,
    BF, BF, float, void, DualTileCopy>;
using DualEpilogue = ApxInf::Epilogue::Block::BlockEpilogueDualGeluMul<BF, float, 8192>;
using DualKernel = ApxInf::Gemm::Kernel::DualMatmulGeluTla<
    DualBlockMmad, DualEpilogue, Swz1, BF,
    decltype(MakeLayout<BF, layout::RowMajor>(1U, 1U))>;

// A half-width (128x64) dual variant was tried for 28-core parts (twice the
// tasks, shorter tail wave) and REVERTED: the kernel is weight-bandwidth
// bound, so the extra task overhead (0.70x per half task vs the 0.67x
// break-even) made it 5% slower end to end, and the smaller tiles also
// showed run-to-run value instability.  Do not retry without a bandwidth
// model that beats 0.67x.


// Fused MXFP4 W4A4 gate/up GEMM + GeGLU + activation MX quant.
using MxElementA = float4_e2m1x2_t;
using MxElementB = float4_e2m1x2_t;
using MxElementScale = float8_e8m0_t;
using MxScaleLayoutA = decltype(tla::MakeMxScaleLayout<MxElementScale, layout::RowMajor, false>(1u, 1u));
using MxScaleLayoutB = decltype(tla::MakeMxScaleLayout<MxElementScale, layout::ColumnMajor, true>(1u, 1u));
using MxProductionPolicy = Gemm::MmadMx<ArchTag, true, 1, 1, false, 2, 2, 2, 2>;
using MxResidentPolicy = Gemm::MmadMx<ArchTag, true, 1, 1, true, 2, 2, 2, 2>;
template <class L1T, class L0T, bool HAS_BIAS, uint32_t TILE_M, uint32_t TILE_N, bool ALIAS,
          class DispatchPolicy = MxProductionPolicy,
          class BlockSwizzle = Gemm::Block::GemmIdentityBlockSwizzle<3, 0>>
using MxGeGluKernel = ApxInf::Gemm::Kernel::MxGeGluQuantMatmulTla<
    Gemm::Block::BlockMmadTla<
        DispatchPolicy, L1T, L0T, MxElementA, MxElementB, float, void,
        Gemm::Tile::PackedMxTileCopyTlaToUB<
            ArchTag, MxElementA, layout::RowMajor, MxElementB, layout::ColumnMajor,
            MxElementScale, MxScaleLayoutA, MxElementScale, MxScaleLayoutB,
            float, layout::RowMajor, void, Gemm::Tile::CopyL0CToUBMode::SPLIT_M>>,
    ApxInf::Epilogue::BlockEpilogueMxGeGluQuant<
        ArchTag, float, float, bfloat16_t, int8_t, uint8_t, HAS_BIAS, TILE_M, TILE_N, 2, ALIAS>,
    BlockSwizzle>;
// Action gate_up: M64 x N192 keeps the 4096-wide GeGLU half on one wave of
// 22 cube tasks (one task per core) with a 2-slot UB pipeline.
using MxGeGluKernelSmall =
    MxGeGluKernel<Shape<Int<64>, Int<192>, Int<512>>, Shape<Int<64>, Int<192>, Int<128>>,
                  true, 64, 192, false>;
// Language gate_up: M240 x N128 gives 4 M passes over the 33 MB weight set
// (same as the plain 256x256 GEMM) and fits two 64 KiB result slots in UB by
// aliasing the GeGLU/quant scratch buffers onto the current slot.
using MxGeGluKernelLarge =
    MxGeGluKernel<Shape<Int<240>, Int<128>, Int<1024>>, Shape<Int<240>, Int<128>, Int<256>>,
                  false, 240, 128, true, MxResidentPolicy,
                  Gemm::Block::GemmIdentityBlockSwizzle<4, 0>>;

// Fused action QKV MX GEMM + F32 bias + split + RoPE: 32x256x512 tile,
// one 256-wide head per task, L0C->UB SPLIT_M epilogue.
using ActionQkvPolicy = Gemm::MmadMx<ArchTag, true, 1, 1, false, 1, 1, 2, 2>;
using ActionQkvMxSplitRopeKernel = ApxInf::Gemm::Kernel::ActionQkvMxSplitRopeTla<
    Gemm::Block::BlockMmadTla<
        ActionQkvPolicy, Shape<Int<32>, Int<256>, Int<1024>>,
        Shape<Int<32>, Int<256>, Int<256>>,
        MxElementA, MxElementB, float, float,
        Gemm::Tile::PackedMxTileCopyTlaToUB<
            ArchTag, MxElementA, layout::RowMajor, MxElementB, layout::ColumnMajor,
            MxElementScale, MxScaleLayoutA, MxElementScale, MxScaleLayoutB,
            float, layout::RowMajor, float, Gemm::Tile::CopyL0CToUBMode::SPLIT_M>>,
    Gemm::Block::GemmIdentityBlockSwizzle<3, 0>>;
} // namespace apxinf_named

// Device-kernel naming scheme: <stage>_<layer>_<feature>, where stage is the
// PI0.5 model phase the kernel serves -- vit (SigLIP vision tower), llm
// (Gemma language prefix), dit (flow-matching action expert) -- or pi05_ for
// kernels one symbol of which serves more than one stage.  The feature tail
// names the fused epilogue or tiling specialization.  These names exist for
// profiling readability (msprof op_summary); host launch_* ABI is unchanged.
extern "C" __global__ __aicore__ void dit_qkv_proj_k256(
    apxinf_named::QkvKernel::Params params)
{
    apxinf_named::QkvKernel op;
    op(params);
}

extern "C" __global__ __aicore__ void dit_qkv_proj_k256_nobias(
    apxinf_named::QkvKernelNobias::Params params)
{
    apxinf_named::QkvKernelNobias op;
    op(params);
}

extern "C" __global__ __aicore__ void dit_gate_up_matmul(
    apxinf_named::GateupKernel::Params params)
{
    apxinf_named::GateupKernel op;
    op(params);
}

// SigLIP vision MLP fc1 projection ([768,1152] @ [1152,4304]) reuses the same
// Catlass basic GEMM template as the action gate/up path, but gets its own
// profiling entry so the vision kernel family is visible in op_summary.
extern "C" __global__ __aicore__ void vit_fc1_matmul(
    apxinf_named::GateupKernel::Params params)
{
    apxinf_named::GateupKernel op;
    op(params);
}

extern "C" __global__ __aicore__ void dit_gate_up_dual_geglu(
    apxinf_named::DualKernel::Params params)
{
    apxinf_named::DualKernel op;
    op(params);
}

extern "C" __global__ __aicore__ void dit_gate_up_mx_geglu_quant(
    apxinf_named::MxGeGluKernelSmall::Params params)
{
    apxinf_named::MxGeGluKernelSmall op;
    op(params);
}

extern "C" __global__ __aicore__ void llm_gate_up_mx_geglu_quant(
    apxinf_named::MxGeGluKernelLarge::Params params)
{
    apxinf_named::MxGeGluKernelLarge op;
    op(params);
}

extern "C" __global__ __aicore__ void dit_qkv_mx_split_rope(
    apxinf_named::ActionQkvMxSplitRopeKernel::Params params)
{
    apxinf_named::ActionQkvMxSplitRopeKernel op;
    op(params);
}

// One SplitkMatmulMul template serves the two gated projections of the DiT
// block; the launch selects the profiling name by the fixed shape (guarded
// in try_action_splitk_norm): k=2048 is the attention o-projection, k=4096
// is the fc2/down projection.
extern "C" __global__ __aicore__ void dit_o_proj_splitk_mul(
    apxinf_named::SplitkKernel::Params params)
{
    apxinf_named::SplitkKernel op;
    op(params);
}

extern "C" __global__ __aicore__ void dit_o_proj_splitk_mul_bias(
    apxinf_named::SplitkKernelBias::Params params)
{
    apxinf_named::SplitkKernelBias op;
    op(params);
}

extern "C" __global__ __aicore__ void dit_down_proj_splitk_mul(
    apxinf_named::SplitkKernel::Params params)
{
    apxinf_named::SplitkKernel op;
    op(params);
}

extern "C" __global__ __aicore__ void dit_down_proj_splitk_mul_bias(
    apxinf_named::SplitkKernelBias::Params params)
{
    apxinf_named::SplitkKernelBias op;
    op(params);
}

// Wide-N-tile variant of the attention o-projection (see SplitkWideBlockMmad).
extern "C" __global__ __aicore__ void dit_o_proj_wide_splitk_mul(
    apxinf_named::SplitkWideKernel::Params params)
{
    apxinf_named::SplitkWideKernel op;
    op(params);
}

extern "C" __global__ __aicore__ void dit_o_proj_wide_splitk_mul_bias(
    apxinf_named::SplitkWideKernelBias::Params params)
{
    apxinf_named::SplitkWideKernelBias op;
    op(params);
}

extern "C" __global__ __aicore__ void dit_down_proj_wide_splitk_mul(
    apxinf_named::SplitkWideKernel::Params params)
{
    apxinf_named::SplitkWideKernel op;
    op(params);
}

extern "C" __global__ __aicore__ void dit_down_proj_wide_splitk_mul_bias(
    apxinf_named::SplitkWideKernelBias::Params params)
{
    apxinf_named::SplitkWideKernelBias op;
    op(params);
}

// SigLIP ViT qkv projection always carries a bias; the Gemma language qkv
// never does, so the bias/nobias variants map 1:1 to vit/llm in this model
// family and are named accordingly.
extern "C" __global__ __aicore__ void vit_qkv_proj_split(
    apxinf_named::VisionKernel::Params params)
{
    apxinf_named::VisionKernel op;
    op(params);
}

extern "C" __global__ __aicore__ void llm_qkv_proj_split(
    apxinf_named::VisionKernelNobias::Params params)
{
    apxinf_named::VisionKernelNobias op;
    op(params);
}

namespace {

template <class ElementA, class ElementB, class ElementC, class ElementBias, bool VisionGeometry = false>
int RunGemm(
    aclrtStream stream,
    uint8_t* deviceA,
    uint8_t* deviceB,
    uint8_t* deviceBias,
    uint8_t* deviceC,
    uint32_t m,
    uint32_t n,
    uint32_t k,
    uint32_t gateN = 0)
{
    using ArchTag = Arch::Ascend950;
    constexpr bool enableUnitFlag = true;
    constexpr bool useHF32 = false;
    constexpr bool enableL1Resident = false;
    constexpr uint32_t l0CStages = 1;
    constexpr uint32_t l1AStages = 2;
    constexpr uint32_t l1BStages = 2;
    constexpr uint32_t l0AStages = 2;
    constexpr uint32_t l0BStages = 2;
    using DispatchPolicy = Gemm::MmadPingpong<
        ArchTag, enableUnitFlag, useHF32, l0CStages, enableL1Resident,
        l1AStages, l1BStages, l0AStages, l0BStages>;
    using L1TileShape = Shape<Int<256>, Int<256>, Int<128>>;
    using L0TileShape = Shape<Int<256>, Int<256>, Int<64>>;

    using LayoutTagA = layout::RowMajor;
    using LayoutTagB = layout::RowMajor;
    using LayoutTagC = layout::RowMajor;
    auto layoutA = MakeLayout<ElementA, LayoutTagA>(m, k);
    auto layoutB = MakeLayout<ElementB, LayoutTagB>(k, n);
    auto layoutC = MakeLayout<ElementC, LayoutTagC>(m, n);

    using TileCopy = Gemm::Tile::PackedTileCopyTla<
        ArchTag, ElementA, LayoutTagA, ElementB, LayoutTagB, ElementC, LayoutTagC,
        ElementBias>;
    using BlockMmad = Gemm::Block::BlockMmadTla<
        DispatchPolicy, L1TileShape, L0TileShape, ElementA, ElementB, ElementC,
        ElementBias, TileCopy>;
    using BlockEpilogue = void;

    uint32_t taskNum =
        CeilDiv(m, get<0>(L1TileShape{})) * CeilDiv(n, get<1>(L1TileShape{}));
    auto coreNum = platform_ascendc::PlatformAscendCManager::GetInstance()->GetCoreNumAic();
    uint32_t blockDim = taskNum < coreNum ? taskNum : coreNum;

    using BlockScheduler = typename Gemm::Block::GemmIdentityBlockSwizzle<3, 0>;
    using MatmulKernel = Gemm::Kernel::BasicMatmulTla<BlockMmad, BlockEpilogue, BlockScheduler>;
    using MatmulAdapter = Gemm::Device::DeviceGemm<MatmulKernel>;

    typename MatmulKernel::Arguments arguments{
        GemmCoord{m, n, k}, deviceA, layoutA, deviceB, layoutB, deviceC, layoutC, deviceBias};
    MatmulAdapter matmulOp;
    (void)matmulOp.CanImplement(arguments);
    auto workspace = matmulOp.GetWorkspaceSize(arguments);
    if (workspace != 0) {
        return -3;
    }
    if (matmulOp.Initialize(arguments, nullptr) != Status::kSuccess) {
        return -4;
    }
    if constexpr (std::is_same_v<ElementA, bfloat16_t> && std::is_same_v<ElementB, bfloat16_t> &&
                  std::is_same_v<ElementC, bfloat16_t> && std::is_same_v<ElementBias, bfloat16_t>) {
        if constexpr (VisionGeometry) {
            vit_fc1_matmul<<<blockDim, dynUBufSize, stream>>>(matmulOp.params());
        } else {
            dit_gate_up_matmul<<<blockDim, dynUBufSize, stream>>>(matmulOp.params());
        }
    } else {
        if (matmulOp(stream, blockDim) != Status::kSuccess) {
            return -5;
        }
    }
    return 0;
}

// Basic BF16 GEMM for the action QKV projection ([50,1024] @ [1024,2560]).
// The vendor fused matmul only exposes 10 tasks with a 256x256 L1 tile, i.e.
// 10 of 40 cube cores stream the immutable 5.2 MB weight per call.  A 64x64
// L1 tile yields exactly 40 tasks (one M tile, 40 N tiles), so every cube core
// streams a disjoint 128 KB weight slice with no split-K reduction overhead.
template <class ElementA, class ElementB, class ElementC, class ElementBias>
int RunQkvGemm(
    aclrtStream stream,
    uint8_t* deviceA,
    uint8_t* deviceB,
    uint8_t* deviceBias,
    uint8_t* deviceC,
    uint32_t m,
    uint32_t n,
    uint32_t k)
{
    using ArchTag = Arch::Ascend950;
    constexpr bool enableUnitFlag = true;
    constexpr bool useHF32 = false;
    constexpr bool enableL1Resident = false;
    constexpr uint32_t l0CStages = 1;
    constexpr uint32_t l1AStages = 2;
    constexpr uint32_t l1BStages = 2;
    constexpr uint32_t l0AStages = 2;
    constexpr uint32_t l0BStages = 2;
    using DispatchPolicy = Gemm::MmadPingpong<
        ArchTag, enableUnitFlag, useHF32, l0CStages, enableL1Resident,
        l1AStages, l1BStages, l0AStages, l0BStages>;
    // QKV projection: deepen the L1 K tile 128 -> 256 (the same knob that won
    // on the split-K down/output projections in round-0054) so each task runs
    // 4 K iterations instead of 8 and issues half as many MTE1->L0 syncs
    // while streaming the immutable 5.2 MB QKV weight.  L1 footprint:
    // 2x128x256 A (128 KB) + 2x128x256 B (128 KB) = 256 KB < 512 KB.
    using L1TileShape = Shape<Int<128>, Int<128>, Int<256>>;
    using L0TileShape = Shape<Int<128>, Int<128>, Int<64>>;

    using LayoutTagA = layout::RowMajor;
    using LayoutTagB = layout::RowMajor;
    using LayoutTagC = layout::RowMajor;
    auto layoutA = MakeLayout<ElementA, LayoutTagA>(m, k);
    auto layoutB = MakeLayout<ElementB, LayoutTagB>(k, n);
    auto layoutC = MakeLayout<ElementC, LayoutTagC>(m, n);

    using TileCopy = Gemm::Tile::PackedTileCopyTla<
        ArchTag, ElementA, LayoutTagA, ElementB, LayoutTagB, ElementC, LayoutTagC,
        ElementBias>;
    using BlockMmad = Gemm::Block::BlockMmadTla<
        DispatchPolicy, L1TileShape, L0TileShape, ElementA, ElementB, ElementC,
        ElementBias, TileCopy>;
    using BlockEpilogue = void;

    uint32_t taskNum =
        CeilDiv(m, get<0>(L1TileShape{})) * CeilDiv(n, get<1>(L1TileShape{}));
    auto coreNum = platform_ascendc::PlatformAscendCManager::GetInstance()->GetCoreNumAic();
    uint32_t blockDim = taskNum < coreNum ? taskNum : coreNum;

    using BlockScheduler = typename Gemm::Block::GemmIdentityBlockSwizzle<3, 0>;
    using MatmulKernel = Gemm::Kernel::BasicMatmulTla<BlockMmad, BlockEpilogue, BlockScheduler>;
    using MatmulAdapter = Gemm::Device::DeviceGemm<MatmulKernel>;

    typename MatmulKernel::Arguments arguments{
        GemmCoord{m, n, k}, deviceA, layoutA, deviceB, layoutB, deviceC, layoutC, deviceBias};
    MatmulAdapter matmulOp;
    (void)matmulOp.CanImplement(arguments);
    auto workspace = matmulOp.GetWorkspaceSize(arguments);
    if (workspace != 0) {
        return -3;
    }
    if (matmulOp.Initialize(arguments, nullptr) != Status::kSuccess) {
        return -4;
    }
    if constexpr (std::is_same_v<ElementBias, bfloat16_t>) {
        dit_qkv_proj_k256<<<blockDim, dynUBufSize, stream>>>(matmulOp.params());
    } else {
        dit_qkv_proj_k256_nobias<<<blockDim, dynUBufSize, stream>>>(matmulOp.params());
    }
    return 0;
}

// Basic BF16 GEMM whose N axis is [Q | K | V]: every N tile is written straight
// into the matching Q/K/V buffer, so the vision encoder no longer needs the
// standalone SplitV launch or its [M, 3N] intermediate.  The split width is a
// multiple of the 128-wide L1 N tile, so no tile straddles a boundary.
template <class ElementA, class ElementB, class ElementC, class ElementBias>
int RunVisionQkvSplitGemm(
    aclrtStream stream,
    uint8_t* deviceA,
    uint8_t* deviceB,
    uint8_t* deviceBias,
    uint8_t* deviceQ,
    uint8_t* deviceK,
    uint8_t* deviceV,
    uint32_t m,
    uint32_t n,
    uint32_t k,
    uint32_t splitQ,
    uint32_t splitKV)
{
    using ArchTag = Arch::Ascend950;
    constexpr bool enableUnitFlag = true;
    constexpr bool useHF32 = false;
    constexpr bool enableL1Resident = false;
    constexpr uint32_t l0CStages = 1;
    constexpr uint32_t l1AStages = 2;
    constexpr uint32_t l1BStages = 2;
    constexpr uint32_t l0AStages = 2;
    constexpr uint32_t l0BStages = 2;
    using DispatchPolicy = Gemm::MmadPingpong<
        ArchTag, enableUnitFlag, useHF32, l0CStages, enableL1Resident,
        l1AStages, l1BStages, l0AStages, l0BStages>;
    // Same 256x128x256 tile family as the tuned action QKV kernel.
    using L1TileShape = Shape<Int<256>, Int<128>, Int<256>>;
    using L0TileShape = Shape<Int<256>, Int<128>, Int<64>>;

    using LayoutTagA = layout::RowMajor;
    using LayoutTagB = layout::RowMajor;
    using LayoutTagC = layout::RowMajor;
    auto layoutA = MakeLayout<ElementA, LayoutTagA>(m, k);
    auto layoutB = MakeLayout<ElementB, LayoutTagB>(k, n);
    auto layoutQ = MakeLayout<ElementC, LayoutTagC>(m, splitQ);
    auto layoutK = MakeLayout<ElementC, LayoutTagC>(m, splitKV);
    auto layoutV = MakeLayout<ElementC, LayoutTagC>(m, splitKV);

    using TileCopy = Gemm::Tile::PackedTileCopyTla<
        ArchTag, ElementA, LayoutTagA, ElementB, LayoutTagB, ElementC, LayoutTagC,
        ElementBias>;
    using BlockMmad = Gemm::Block::BlockMmadTla<
        DispatchPolicy, L1TileShape, L0TileShape, ElementA, ElementB, ElementC,
        ElementBias, TileCopy>;

    uint32_t taskNum =
        CeilDiv(m, get<0>(L1TileShape{})) * CeilDiv(n, get<1>(L1TileShape{}));
    auto coreNum = platform_ascendc::PlatformAscendCManager::GetInstance()->GetCoreNumAic();
    uint32_t blockDim = taskNum < coreNum ? taskNum : coreNum;

    using BlockScheduler = typename Gemm::Block::GemmIdentityBlockSwizzle<3, 0>;
    using MatmulKernel = ApxInf::Gemm::Kernel::VisionQkvSplitMatmulTla<BlockMmad, BlockScheduler>;
    using MatmulAdapter = Gemm::Device::DeviceGemm<MatmulKernel>;

    typename MatmulKernel::Arguments arguments{
        GemmCoord{m, n, k}, deviceA, layoutA, deviceB, layoutB, deviceQ, deviceK, deviceV,
        layoutQ, layoutK, layoutV, deviceBias, splitQ, splitKV};
    MatmulAdapter matmulOp;
    if (!MatmulKernel::CanImplement(arguments)) {
        return -2;
    }
    auto workspace = matmulOp.GetWorkspaceSize(arguments);
    if (workspace != 0) {
        return -3;
    }
    if (matmulOp.Initialize(arguments, nullptr) != Status::kSuccess) {
        return -4;
    }
    if constexpr (std::is_same_v<ElementBias, bfloat16_t>) {
        vit_qkv_proj_split<<<blockDim, dynUBufSize, stream>>>(matmulOp.params());
    } else {
        llm_qkv_proj_split<<<blockDim, dynUBufSize, stream>>>(matmulOp.params());
    }
    return 0;
}

} // namespace

namespace {

uint8_t* SplitkWorkspace()
{
    static uint8_t* workspace = nullptr;
    static std::once_flag once;
    std::call_once(once, []() {
        constexpr size_t kWorkspaceBytes = 32u * 1024u * 1024u;
        if (aclrtMalloc(reinterpret_cast<void**>(&workspace), kWorkspaceBytes,
                        ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS) {
            workspace = nullptr;
        }
    });
    return workspace;
}

// Wide-N-tile attention o-projection: identical split-K reduction and
// numerics as RunSplitkGemm, only the L1/L0 N tile differs (128 vs 64) so the
// immutable B weight is streamed in 256-byte instead of 128-byte slices.
template <class ElementBias>
int RunOprojWideGemm(
    aclrtStream stream,
    uint8_t* deviceA,
    uint8_t* deviceB,
    uint8_t* deviceBias,
    uint8_t* deviceGate,
    uint8_t* deviceC,
    uint32_t m,
    uint32_t n,
    uint32_t k,
    uint32_t gateN = 0,
    uint8_t* deviceResidual = nullptr,
    uint8_t* deviceNormWeight = nullptr,
    uint32_t normN = 0,
    float normEps = 0.0f)
{
    using ArchTag = Arch::Ascend950;
    using ElementA = bfloat16_t;
    using ElementB = bfloat16_t;
    using ElementC = bfloat16_t;
    constexpr bool enableUnitFlag = true;
    constexpr bool useHF32 = false;
    constexpr bool enableL1Resident = false;
    constexpr uint32_t l0CStages = 1;
    constexpr uint32_t l1AStages = 2;
    constexpr uint32_t l1BStages = 2;
    constexpr uint32_t l0AStages = 2;
    constexpr uint32_t l0BStages = 2;
    using DispatchPolicy = Gemm::MmadPingpong<
        ArchTag, enableUnitFlag, useHF32, l0CStages, enableL1Resident,
        l1AStages, l1BStages, l0AStages, l0BStages>;
    using L1TileShape = Shape<Int<256>, Int<128>, Int<256>>;
    using L0TileShape = Shape<Int<256>, Int<128>, Int<64>>;

    using LayoutTagA = layout::RowMajor;
    using LayoutTagB = layout::RowMajor;
    using LayoutTagC = layout::RowMajor;
    auto layoutA = MakeLayout<ElementA, LayoutTagA>(m, k);
    auto layoutB = MakeLayout<ElementB, LayoutTagB>(k, n);
    auto layoutC = MakeLayout<ElementC, LayoutTagC>(m, n);

    using TileCopy = Gemm::Tile::PackedTileCopyTla<
        ArchTag, ElementA, LayoutTagA, ElementB, LayoutTagB, ElementC, LayoutTagC,
        ElementBias>;
    using BlockMmad = Gemm::Block::BlockMmadTla<
        DispatchPolicy, L1TileShape, L0TileShape, ElementA, ElementB, ElementC,
        ElementBias, TileCopy>;

    auto coreNum = platform_ascendc::PlatformAscendCManager::GetInstance()->GetCoreNumAic();
    using BlockScheduler = typename Gemm::Block::SplitkGemmIdentityBlockSwizzle<3, 0>;
    using MatmulKernel = ApxInf::Gemm::Kernel::SplitkMatmulMul<BlockMmad, BlockScheduler>;
    using MatmulAdapter = Gemm::Device::DeviceGemm<MatmulKernel>;

    typename MatmulKernel::Arguments arguments{
        GemmCoord{m, n, k}, deviceA, layoutA, deviceB, layoutB, deviceC, layoutC,
        coreNum, deviceBias, deviceGate, gateN, deviceResidual, deviceNormWeight, normN,
        normEps};
    auto workspace = SplitkWorkspace();
    MatmulAdapter matmulOp;
    auto ws = matmulOp.GetWorkspaceSize(arguments);
    if (workspace == nullptr || ws > 32u * 1024u * 1024u) {
        return -3;
    }
    if (matmulOp.Initialize(arguments, workspace) != Status::kSuccess) {
        return -4;
    }
    bool isOProj = (k == 2048);
    if constexpr (std::is_same_v<ElementBias, bfloat16_t>) {
        if (isOProj) {
            dit_o_proj_wide_splitk_mul_bias<<<coreNum, dynUBufSize, stream>>>(matmulOp.params());
        } else {
            dit_down_proj_wide_splitk_mul_bias<<<coreNum, dynUBufSize, stream>>>(matmulOp.params());
        }
    } else {
        if (isOProj) {
            dit_o_proj_wide_splitk_mul<<<coreNum, dynUBufSize, stream>>>(matmulOp.params());
        } else {
            dit_down_proj_wide_splitk_mul<<<coreNum, dynUBufSize, stream>>>(matmulOp.params());
        }
    }
    return 0;
}

template <class ElementBias>
int RunSplitkGemm(
    aclrtStream stream,
    uint8_t* deviceA,
    uint8_t* deviceB,
    uint8_t* deviceBias,
    uint8_t* deviceGate,
    uint8_t* deviceC,
    uint32_t m,
    uint32_t n,
    uint32_t k,
    uint32_t gateN = 0,
    uint8_t* deviceResidual = nullptr,
    uint8_t* deviceNormWeight = nullptr,
    uint32_t normN = 0,
    float normEps = 0.0f)
{
    // Both action split-K projections (attention o-projection k = 2048 and
    // downstream fc2/down k = 4096) use the wide-N tile kernel: N = 1024 gives
    // 8 base tiles, and the automatic split-K factor (3 at 28 AIC cores) keeps
    // 24 tasks streaming 256-byte contiguous B-row slices instead of the
    // 64-wide tile's 128-byte slices.  Same narrow tiles are no longer used by
    // any shape.  Both launches are the same split-K kernel with the fused
    // gate/residual/RMSNorm epilogue preserved.
    if (k == 2048 || k == 4096) {
        return RunOprojWideGemm<ElementBias>(
            stream, deviceA, deviceB, deviceBias, deviceGate, deviceC, m, n, k, gateN,
            deviceResidual, deviceNormWeight, normN, normEps);
    }
    using ArchTag = Arch::Ascend950;
    using ElementA = bfloat16_t;
    using ElementB = bfloat16_t;
    using ElementC = bfloat16_t;
    constexpr bool enableUnitFlag = true;
    constexpr bool useHF32 = false;
    constexpr bool enableL1Resident = false;
    constexpr uint32_t l0CStages = 1;
    constexpr uint32_t l1AStages = 2;
    constexpr uint32_t l1BStages = 2;
    constexpr uint32_t l0AStages = 2;
    constexpr uint32_t l0BStages = 2;
    using DispatchPolicy = Gemm::MmadPingpong<
        ArchTag, enableUnitFlag, useHF32, l0CStages, enableL1Resident,
        l1AStages, l1BStages, l0AStages, l0BStages>;
    // Split-K action output/down projections: narrow the N tile to 64 so each
    // task streams a shorter contiguous B slice.  At the fixed split-K factor
    // 2 this doubles the task count (64 -> 128) and raises the cube-core
    // occupancy of the 28-core part from ~76% to ~91%, trading per-task
    // startup for more concurrent HBM streams on these bandwidth-bound
    // projections.
    using L1TileShape = Shape<Int<256>, Int<64>, Int<256>>;
    using L0TileShape = Shape<Int<256>, Int<64>, Int<64>>;

    using LayoutTagA = layout::RowMajor;
    using LayoutTagB = layout::RowMajor;
    using LayoutTagC = layout::RowMajor;
    auto layoutA = MakeLayout<ElementA, LayoutTagA>(m, k);
    auto layoutB = MakeLayout<ElementB, LayoutTagB>(k, n);
    auto layoutC = MakeLayout<ElementC, LayoutTagC>(m, n);

    using TileCopy = Gemm::Tile::PackedTileCopyTla<
        ArchTag, ElementA, LayoutTagA, ElementB, LayoutTagB, ElementC, LayoutTagC,
        ElementBias>;
    using BlockMmad = Gemm::Block::BlockMmadTla<
        DispatchPolicy, L1TileShape, L0TileShape, ElementA, ElementB, ElementC,
        ElementBias, TileCopy>;

    auto coreNum = platform_ascendc::PlatformAscendCManager::GetInstance()->GetCoreNumAic();
    using BlockScheduler = typename Gemm::Block::SplitkGemmIdentityBlockSwizzle<3, 0>;
    using MatmulKernel = ApxInf::Gemm::Kernel::SplitkMatmulMul<BlockMmad, BlockScheduler>;
    using MatmulAdapter = Gemm::Device::DeviceGemm<MatmulKernel>;

    typename MatmulKernel::Arguments arguments{
        GemmCoord{m, n, k}, deviceA, layoutA, deviceB, layoutB, deviceC, layoutC,
        coreNum, deviceBias, deviceGate, gateN, deviceResidual, deviceNormWeight,
        normN, normEps};
    auto workspace = SplitkWorkspace();
    MatmulAdapter matmulOp;
    auto ws = matmulOp.GetWorkspaceSize(arguments);
    if (workspace == nullptr || ws > 32u * 1024u * 1024u) {
        return -3;
    }
    if (matmulOp.Initialize(arguments, workspace) != Status::kSuccess) {
        return -4;
    }
    // Profiling name by fixed shape (see try_action_splitk_norm): k=2048 is
    // the attention o-projection, k=4096 the fc2/down projection.
    bool isOProj = (k == 2048);
    if constexpr (std::is_same_v<ElementBias, bfloat16_t>) {
        if (isOProj) {
            dit_o_proj_splitk_mul_bias<<<coreNum, dynUBufSize, stream>>>(matmulOp.params());
        } else {
            dit_down_proj_splitk_mul_bias<<<coreNum, dynUBufSize, stream>>>(matmulOp.params());
        }
    } else {
        if (isOProj) {
            dit_o_proj_splitk_mul<<<coreNum, dynUBufSize, stream>>>(matmulOp.params());
        } else {
            dit_down_proj_splitk_mul<<<coreNum, dynUBufSize, stream>>>(matmulOp.params());
        }
    }
    return 0;
}

} // namespace

extern "C" int launch_action_splitk_gemm(
    void* stream,
    void* a,
    void* b,
    void* bias,
    void* gate,
    void* c,
    uint32_t m,
    uint32_t n,
    uint32_t k,
    uint32_t gateN)
{
    if (bias != nullptr) {
        return RunSplitkGemm<bfloat16_t>(
            reinterpret_cast<aclrtStream>(stream),
            reinterpret_cast<uint8_t*>(a),
            reinterpret_cast<uint8_t*>(b),
            reinterpret_cast<uint8_t*>(bias),
            reinterpret_cast<uint8_t*>(gate),
            reinterpret_cast<uint8_t*>(c),
            m, n, k, gateN);
    }
    return RunSplitkGemm<void>(
        reinterpret_cast<aclrtStream>(stream),
        reinterpret_cast<uint8_t*>(a),
        reinterpret_cast<uint8_t*>(b),
        nullptr,
        reinterpret_cast<uint8_t*>(gate),
        reinterpret_cast<uint8_t*>(c),
        m, n, k, gateN);
}

// Down projection with fused residual add + RMSNorm.  `residual` is updated
// in place with the BF16 residual sum; `c` receives the normalised BF16 rows.
extern "C" int launch_action_splitk_norm_gemm(
    void* stream,
    void* a,
    void* b,
    void* gate,
    void* residual,
    void* norm_weight,
    void* c,
    uint32_t m,
    uint32_t n,
    uint32_t k,
    uint32_t gateN,
    float eps)
{
    return RunSplitkGemm<void>(
        reinterpret_cast<aclrtStream>(stream),
        reinterpret_cast<uint8_t*>(a),
        reinterpret_cast<uint8_t*>(b),
        nullptr,
        reinterpret_cast<uint8_t*>(gate),
        reinterpret_cast<uint8_t*>(c),
        m, n, k, gateN,
        reinterpret_cast<uint8_t*>(residual),
        reinterpret_cast<uint8_t*>(norm_weight),
        n,
        eps);
}

extern "C" int launch_vision_fc_gemm(
    void* stream,
    void* a,
    void* b,
    void* bias,
    void* c,
    uint32_t m,
    uint32_t n,
    uint32_t k)
{
    return RunGemm<bfloat16_t, bfloat16_t, bfloat16_t, bfloat16_t, true>(
        reinterpret_cast<aclrtStream>(stream),
        reinterpret_cast<uint8_t*>(a),
        reinterpret_cast<uint8_t*>(b),
        reinterpret_cast<uint8_t*>(bias),
        reinterpret_cast<uint8_t*>(c),
        m, n, k);
}

extern "C" int launch_action_gateup_gemm(
    void* stream,
    void* a,
    void* b,
    void* bias,
    void* c,
    uint32_t m,
    uint32_t n,
    uint32_t k)
{
    return RunGemm<bfloat16_t, bfloat16_t, bfloat16_t, bfloat16_t>(
        reinterpret_cast<aclrtStream>(stream),
        reinterpret_cast<uint8_t*>(a),
        reinterpret_cast<uint8_t*>(b),
        reinterpret_cast<uint8_t*>(bias),
        reinterpret_cast<uint8_t*>(c),
        m, n, k);
}

extern "C" int launch_action_qkv_gemm(
    void* stream,
    void* a,
    void* b,
    void* bias,
    void* c,
    uint32_t m,
    uint32_t n,
    uint32_t k)
{
    if (bias != nullptr) {
        return RunQkvGemm<bfloat16_t, bfloat16_t, bfloat16_t, bfloat16_t>(
            reinterpret_cast<aclrtStream>(stream),
            reinterpret_cast<uint8_t*>(a),
            reinterpret_cast<uint8_t*>(b),
            reinterpret_cast<uint8_t*>(bias),
            reinterpret_cast<uint8_t*>(c),
            m, n, k);
    }
    return RunQkvGemm<bfloat16_t, bfloat16_t, bfloat16_t, void>(
        reinterpret_cast<aclrtStream>(stream),
        reinterpret_cast<uint8_t*>(a),
        reinterpret_cast<uint8_t*>(b),
        nullptr,
        reinterpret_cast<uint8_t*>(c),
        m, n, k);
}

extern "C" int launch_vision_qkv_split_gemm(
    void* stream,
    void* a,
    void* b,
    void* bias,
    void* q,
    void* k,
    void* v,
    uint32_t m,
    uint32_t n,
    uint32_t kdim,
    uint32_t splitQ,
    uint32_t splitKV)
{
    if (bias != nullptr) {
        return RunVisionQkvSplitGemm<bfloat16_t, bfloat16_t, bfloat16_t, bfloat16_t>(
            reinterpret_cast<aclrtStream>(stream),
            reinterpret_cast<uint8_t*>(a),
            reinterpret_cast<uint8_t*>(b),
            reinterpret_cast<uint8_t*>(bias),
            reinterpret_cast<uint8_t*>(q),
            reinterpret_cast<uint8_t*>(k),
            reinterpret_cast<uint8_t*>(v),
            m, n, kdim, splitQ, splitKV);
    }
    return RunVisionQkvSplitGemm<bfloat16_t, bfloat16_t, bfloat16_t, void>(
        reinterpret_cast<aclrtStream>(stream),
        reinterpret_cast<uint8_t*>(a),
        reinterpret_cast<uint8_t*>(b),
        nullptr,
        reinterpret_cast<uint8_t*>(q),
        reinterpret_cast<uint8_t*>(k),
        reinterpret_cast<uint8_t*>(v),
        m, n, kdim, splitQ, splitKV);
}

namespace {

// One dual shared-A kernel computes gate = A @ B0 and up = A @ B1 while
// loading A once, then writes gate * gelu(up) directly.  B0/B1 are the two
// column halves of the canonical [K,2N] gate/up weight.
int RunGateupGelu(
    aclrtStream stream,
    uint8_t* deviceA,
    uint8_t* deviceB,
    uint8_t* deviceBias,
    uint8_t* deviceC,
    uint32_t m,
    uint32_t n,
    uint32_t k,
    uint32_t gateN = 0)
{
    using ArchTag = Arch::Ascend950;
    using ElementA = bfloat16_t;
    using ElementB = bfloat16_t;
    using ElementC = float;
    using ElementD = bfloat16_t;
    using LayoutTagA = layout::RowMajor;
    using LayoutTagB = layout::RowMajor;
    using LayoutTagC = layout::RowMajor;
    using LayoutTagD = layout::RowMajor;
    using BaseDispatchPolicy = Gemm::MmadPingpong<ArchTag, true, false, 1, false, 2, 3, 2, 2>;
    using DispatchPolicy = Gemm::MmadDualSharedA<BaseDispatchPolicy>;
    using L1TileShape = Shape<Int<128>, Int<128>, Int<128>>;
    using L0TileShape = Shape<Int<128>, Int<128>, Int<64>>;
    constexpr auto copyMode = Gemm::Tile::CopyL0CToUBMode::SPLIT_M;
    using TileCopy = Gemm::Tile::PackedTileCopyTlaToUB<
        ArchTag, ElementA, LayoutTagA, ElementB, LayoutTagB, ElementC, LayoutTagC, void, copyMode>;
    using BlockMmad = Gemm::Block::BlockMmadTla<
        DispatchPolicy, L1TileShape, L0TileShape, ElementA, ElementB, ElementC, void, TileCopy>;
    using BlockEpilogue = ApxInf::Epilogue::Block::BlockEpilogueDualGeluMul<ElementD, ElementC, 8192>;
    using BlockScheduler = Gemm::Block::GemmIdentityBlockSwizzle<1, 0>;
    using MatmulKernel = ApxInf::Gemm::Kernel::DualMatmulGeluTla<
        BlockMmad, BlockEpilogue, BlockScheduler, ElementD,
        decltype(MakeLayout<ElementD, LayoutTagD>(1U, 1U))>;
    using MatmulAdapter = Gemm::Device::DeviceGemm<MatmulKernel>;

    auto layoutA = MakeLayout<ElementA, LayoutTagA>(m, k);
    // Both halves share the canonical [K, 2N] row pitch; B1 starts one half
    // (n elements) into the same allocation.
    auto layoutB = tla::MakeLayout(
        tla::MakeShape(k, n), tla::MakeStride(static_cast<int64_t>(2 * n), tla::Int<1>{}),
        tla::MakeShape(k, n));
    auto layoutD = MakeLayout<ElementD, LayoutTagD>(m, n);

    typename MatmulKernel::Arguments arguments{
        GemmCoord{m, n, k}, deviceA, layoutA, deviceB,
        deviceB + static_cast<size_t>(n) * sizeof(ElementB), deviceBias, layoutB, deviceC, layoutD};
    MatmulAdapter matmulOp;
    (void)matmulOp.CanImplement(arguments);
    auto workspace = matmulOp.GetWorkspaceSize(arguments);
    if (workspace != 0) {
        return -3;
    }
    if (matmulOp.Initialize(arguments, nullptr) != Status::kSuccess) {
        return -4;
    }
    uint32_t taskNum =
        CeilDiv(m, get<0>(L1TileShape{})) * CeilDiv(n, get<1>(L1TileShape{}));
    auto coreNum = platform_ascendc::PlatformAscendCManager::GetInstance()->GetCoreNumAic();
    uint32_t blockDim = taskNum < coreNum ? taskNum : coreNum;
    dit_gate_up_dual_geglu<<<blockDim, dynUBufSize, stream>>>(matmulOp.params());
    return 0;
}

} // namespace

extern "C" int launch_action_gateup_geglu(
    void* stream,
    void* a,
    void* b,
    void* bias,
    void* c,
    uint32_t m,
    uint32_t n,
    uint32_t k)
{
    return RunGateupGelu(
        reinterpret_cast<aclrtStream>(stream),
        reinterpret_cast<uint8_t*>(a),
        reinterpret_cast<uint8_t*>(b),
        reinterpret_cast<uint8_t*>(bias),
        reinterpret_cast<uint8_t*>(c),
        m, n, k);
}


namespace {
template <class Kernel>
int RunMxGeGluQuant(
    aclrtStream stream,
    void* aCodes, void* aScales, void* bCodes, void* bScales,
    void* outCodes, void* outScales, void* bias,
    uint32_t m, uint32_t n, uint32_t k, uint32_t tileN)
{
    using EA = float4_e2m1x2_t;
    using EB = float4_e2m1x2_t;
    using ES = float8_e8m0_t;
    using LayoutA = typename Kernel::LayoutA;
    using LayoutB = typename Kernel::LayoutB;
    using LayoutSA = typename Kernel::LayoutMxScaleA;
    using LayoutSB = typename Kernel::LayoutMxScaleB;
    LayoutA layoutA = MakeLayout<EA, layout::RowMajor>(m, k);
    LayoutB layoutB = MakeLayout<EB, layout::ColumnMajor>(k, n);
    LayoutSA layoutSA = MakeMxScaleLayout<ES, layout::RowMajor, false>(m, k / 32);
    LayoutSB layoutSB = MakeMxScaleLayout<ES, layout::ColumnMajor, true>(k / 32, n);
    typename Kernel::Arguments args{};
    args.problemShape = GemmCoord{m, n, k};
    args.ptrA = reinterpret_cast<uint8_t*>(aCodes);
    args.layoutA = layoutA;
    args.ptrB = reinterpret_cast<uint8_t*>(bCodes);
    args.layoutB = layoutB;
    args.ptrMxScaleA = reinterpret_cast<uint8_t*>(aScales);
    args.layoutMxScaleA = layoutSA;
    args.ptrMxScaleB = reinterpret_cast<uint8_t*>(bScales);
    args.layoutMxScaleB = layoutSB;
    args.epilogueParams.quantOutGmAddr = reinterpret_cast<uint8_t*>(outCodes);
    args.epilogueParams.quantScaleGmAddr = reinterpret_cast<uint8_t*>(outScales);
    args.epilogueParams.baseM = m;
    args.epilogueParams.baseN = n / 2;
    args.epilogueParams.baseK = k;
    args.epilogueParams.biasGmAddr = reinterpret_cast<uint8_t*>(bias);
    auto params = Kernel::ToUnderlyingArguments(args, nullptr);
    constexpr uint32_t taskTileM =
        std::is_same_v<Kernel, apxinf_named::MxGeGluKernelSmall> ? 64u : 240u;
    uint32_t taskNum = ::CeilDiv(m, taskTileM) * ::CeilDiv(n / 2, tileN);
    auto coreNum = platform_ascendc::PlatformAscendCManager::GetInstance()->GetCoreNumAic();
    uint32_t blockDim = taskNum < coreNum ? taskNum : coreNum;
    if constexpr (std::is_same_v<Kernel, apxinf_named::MxGeGluKernelSmall>) {
        dit_gate_up_mx_geglu_quant<<<blockDim, dynUBufSize, stream>>>(params);
    } else {
        llm_gate_up_mx_geglu_quant<<<blockDim, dynUBufSize, stream>>>(params);
    }
    return 0;
}
} // namespace

// Fused MXFP4 W4A4 gate/up GEMM + GeGLU + MX quant. `n` is the full gate_up
// output width (2 * GeGLU cols); `outCodes`/`outScales` receive rows x n/4
// code bytes and rows x n/64 scale bytes. Small-M shapes use a 64x192 tile
// (bias enabled); large-M shapes use a 240x128 tile with bias disabled and
// two-slot UB pipelining (language gate_up has no bias, action carries one).
extern "C" int launch_mx_geglu_quant(
    void* stream,
    void* aCodes, void* aScales, void* bCodes, void* bScales,
    void* outCodes, void* outScales, void* bias,
    uint32_t m, uint32_t n, uint32_t k)
{
    if (stream == nullptr || aCodes == nullptr || aScales == nullptr ||
        bCodes == nullptr || bScales == nullptr || outCodes == nullptr ||
        outScales == nullptr || m == 0u || n == 0u || k == 0u) {
        return 1;
    }
    if (m <= 128u) {
        if (bias == nullptr) {
            return 2;
        }
        return RunMxGeGluQuant<apxinf_named::MxGeGluKernelSmall>(
            reinterpret_cast<aclrtStream>(stream), aCodes, aScales, bCodes, bScales,
            outCodes, outScales, bias, m, n, k, 192u);
    }
    return RunMxGeGluQuant<apxinf_named::MxGeGluKernelLarge>(
        reinterpret_cast<aclrtStream>(stream), aCodes, aScales, bCodes, bScales,
        outCodes, outScales, nullptr, m, n, k, 128u);
}

// ─── Fused action MXFP4 QKV GEMM + bias + split + RoPE ─────────────────────
extern "C" int launch_action_qkv_mx_split_rope(
    void* stream,
    void* aCodes, void* aScales, void* bCodes, void* bScales,
    void* bias, void* cos, void* sin,
    void* q, void* k, void* v,
    uint32_t m, uint32_t n, uint32_t kdim)
{
    if (stream == nullptr || aCodes == nullptr || aScales == nullptr ||
        bCodes == nullptr || bScales == nullptr || bias == nullptr ||
        cos == nullptr || sin == nullptr || q == nullptr || k == nullptr ||
        v == nullptr || m != 50u || n != 2560u || kdim != 1024u) {
        return 1;
    }
    using namespace apxinf_named;
    using Kernel = ActionQkvMxSplitRopeKernel;
    using EA = MxElementA;
    using EB = MxElementB;
    using ES = MxElementScale;
    Kernel::Arguments args{};
    args.problemShape = GemmCoord{m, n, kdim};
    args.ptrA = reinterpret_cast<uint8_t*>(aCodes);
    args.layoutA = MakeLayout<EA, layout::RowMajor>(m, kdim);
    args.ptrB = reinterpret_cast<uint8_t*>(bCodes);
    args.layoutB = MakeLayout<EB, layout::ColumnMajor>(kdim, n);
    args.ptrMxScaleA = reinterpret_cast<uint8_t*>(aScales);
    args.layoutMxScaleA = MakeMxScaleLayout<ES, layout::RowMajor, false>(m, kdim / 32u);
    args.ptrMxScaleB = reinterpret_cast<uint8_t*>(bScales);
    args.layoutMxScaleB = MakeMxScaleLayout<ES, layout::ColumnMajor, true>(kdim / 32u, n);
    args.ptrBias = reinterpret_cast<uint8_t*>(bias);
    args.ptrCos = reinterpret_cast<uint8_t*>(cos);
    args.ptrSin = reinterpret_cast<uint8_t*>(sin);
    args.ptrQ = reinterpret_cast<uint8_t*>(q);
    args.ptrK = reinterpret_cast<uint8_t*>(k);
    args.ptrV = reinterpret_cast<uint8_t*>(v);
    auto p = Kernel::ToUnderlyingArguments(args, nullptr);
    auto coreNum = platform_ascendc::PlatformAscendCManager::GetInstance()->GetCoreNumAic();
    uint32_t taskNum = ::CeilDiv(m, 32u) * 10u;
    uint32_t blockDim = taskNum < coreNum ? taskNum : coreNum;
    if (blockDim == 0u) blockDim = 1u;
    dit_qkv_mx_split_rope<<<blockDim, dynUBufSize,
        reinterpret_cast<aclrtStream>(stream)>>>(p);
    return 0;
}

// ─── Plain MXFP4 W4A4 GEMM (CatLASS) ────────────────────────────────────────
// Same MX hardware datapath as the fused language gate_up kernel, but writing
// the BF16 GEMM result directly to GM. Used in place of aclnnQuantMatmulV5 for
// the mid-sized ViT/LLM/DiT projections where the vendor tiling is well below
// cube utilization. Bias is optional F32 [n] (same contract as QMM V5).
namespace apxinf_mx_plain {
using ArchTag = Arch::Ascend950;
using EA = float4_e2m1x2_t;
using EB = float4_e2m1x2_t;
using ES = float8_e8m0_t;
using LayoutA = decltype(tla::MakeLayout<EA, layout::RowMajor>(1u, 1u));
using LayoutB = decltype(tla::MakeLayout<EB, layout::ColumnMajor>(1u, 1u));
using LayoutSA = decltype(tla::MakeMxScaleLayout<ES, layout::RowMajor, false>(1u, 1u));
using LayoutSB = decltype(tla::MakeMxScaleLayout<ES, layout::ColumnMajor, true>(1u, 1u));
using Policy = Gemm::MmadMx<ArchTag, true, 1, 1, false, 2, 2, 2, 2>;
using ResidentPolicy = Gemm::MmadMx<ArchTag, true, 1, 1, true, 2, 2, 2, 2>;

template <class L1T, class L0T, class BType, class DispatchPolicy = Policy>
using KernelOf = Gemm::Kernel::MxMatmulTla<
    Gemm::Block::BlockMmadTla<
        DispatchPolicy, L1T, L0T, EA, EB, bfloat16_t, BType,
        Gemm::Tile::PackedMxTileCopyTla<
            ArchTag, EA, layout::RowMajor, EB, layout::ColumnMajor,
            ES, LayoutSA, ES, LayoutSB, bfloat16_t, layout::RowMajor, BType>>,
    void, Gemm::Block::GemmIdentityBlockSwizzle<3, 0>>;

using T4L1 = Shape<Int<256>, Int<128>, Int<512>>;
using T4L0 = Shape<Int<256>, Int<128>, Int<256>>;
using T1L1 = Shape<Int<256>, Int<128>, Int<1024>>;
using T1L0 = Shape<Int<256>, Int<128>, Int<256>>;
using T2L1 = Shape<Int<256>, Int<256>, Int<512>>;
using T2L0 = Shape<Int<256>, Int<256>, Int<256>>;
using T8L1 = Shape<Int<128>, Int<64>, Int<1024>>;
using T8L0 = Shape<Int<128>, Int<64>, Int<256>>;
using T16L1 = Shape<Int<256>, Int<160>, Int<512>>;
using T16L0 = Shape<Int<256>, Int<160>, Int<256>>;
using T17L1 = Shape<Int<256>, Int<160>, Int<1024>>;
using T17L0 = Shape<Int<256>, Int<160>, Int<256>>;

using V4  = KernelOf<T4L1, T4L0, void>;
using V4B = KernelOf<T4L1, T4L0, float>;
using V1  = KernelOf<T1L1, T1L0, void>;
using V1B = KernelOf<T1L1, T1L0, float>;
using V2  = KernelOf<T2L1, T2L0, void>;
using V2B = KernelOf<T2L1, T2L0, float>;
using V8  = KernelOf<T8L1, T8L0, void>;
using V8B = KernelOf<T8L1, T8L0, float>;
using V16  = KernelOf<T16L1, T16L0, void>;
using V16B = KernelOf<T16L1, T16L0, float, ResidentPolicy>;
using V17  = KernelOf<T17L1, T17L0, void>;
using V17B = KernelOf<T17L1, T17L0, float>;

template <class Kernel>
typename Kernel::Params MakeParams(void* a, void* aScale, void* b, void* bScale,
                                   void* c, void* bias, uint32_t m, uint32_t n, uint32_t k)
{
    typename Kernel::Arguments args{};
    args.problemShape = GemmCoord{m, n, k};
    args.ptrA = reinterpret_cast<uint8_t*>(a);
    args.layoutA = tla::MakeLayout<EA, layout::RowMajor>(m, k);
    args.ptrB = reinterpret_cast<uint8_t*>(b);
    args.layoutB = tla::MakeLayout<EB, layout::ColumnMajor>(k, n);
    args.ptrMxScaleA = reinterpret_cast<uint8_t*>(aScale);
    args.layoutMxScaleA = tla::MakeMxScaleLayout<ES, layout::RowMajor, false>(m, k / 32);
    args.ptrMxScaleB = reinterpret_cast<uint8_t*>(bScale);
    args.layoutMxScaleB = tla::MakeMxScaleLayout<ES, layout::ColumnMajor, true>(k / 32, n);
    args.ptrC = reinterpret_cast<uint8_t*>(c);
    args.layoutC = tla::MakeLayout<bfloat16_t, layout::RowMajor>(m, n);
    args.ptrBias = reinterpret_cast<uint8_t*>(bias);
    return Kernel::ToUnderlyingArguments(args, nullptr);
}

inline uint32_t PlainBlockDim(uint32_t m, uint32_t n, uint32_t k, uint32_t tm, uint32_t tn)
{
    (void)k;
    auto coreNum = platform_ascendc::PlatformAscendCManager::GetInstance()->GetCoreNumAic();
    uint32_t taskNum = ::CeilDiv(m, tm) * ::CeilDiv(n, tn);
    return taskNum < coreNum ? taskNum : coreNum;
}
} // namespace apxinf_mx_plain

extern "C" __global__ __aicore__ void mx_gemm_v4(apxinf_mx_plain::V4::Params p){apxinf_mx_plain::V4 o;o(p);}
extern "C" __global__ __aicore__ void mx_gemm_v4_b(apxinf_mx_plain::V4B::Params p){apxinf_mx_plain::V4B o;o(p);}
extern "C" __global__ __aicore__ void mx_gemm_v1(apxinf_mx_plain::V1::Params p){apxinf_mx_plain::V1 o;o(p);}
extern "C" __global__ __aicore__ void mx_gemm_v1_b(apxinf_mx_plain::V1B::Params p){apxinf_mx_plain::V1B o;o(p);}
extern "C" __global__ __aicore__ void mx_gemm_v2(apxinf_mx_plain::V2::Params p){apxinf_mx_plain::V2 o;o(p);}
extern "C" __global__ __aicore__ void mx_gemm_v2_b(apxinf_mx_plain::V2B::Params p){apxinf_mx_plain::V2B o;o(p);}
extern "C" __global__ __aicore__ void mx_gemm_v8(apxinf_mx_plain::V8::Params p){apxinf_mx_plain::V8 o;o(p);}
extern "C" __global__ __aicore__ void mx_gemm_v8_b(apxinf_mx_plain::V8B::Params p){apxinf_mx_plain::V8B o;o(p);}
extern "C" __global__ __aicore__ void mx_gemm_v16(apxinf_mx_plain::V16::Params p){apxinf_mx_plain::V16 o;o(p);}
extern "C" __global__ __aicore__ void mx_gemm_v16_b(apxinf_mx_plain::V16B::Params p){apxinf_mx_plain::V16B o;o(p);}
extern "C" __global__ __aicore__ void mx_gemm_v17(apxinf_mx_plain::V17::Params p){apxinf_mx_plain::V17 o;o(p);}
extern "C" __global__ __aicore__ void mx_gemm_v17_b(apxinf_mx_plain::V17B::Params p){apxinf_mx_plain::V17B o;o(p);}

extern "C" int launch_mx_gemm_plain(
    void* stream,
    void* aCodes, void* aScales, void* bCodes, void* bScales,
    void* c, void* bias,
    uint32_t m, uint32_t n, uint32_t k)
{
    if (stream == nullptr || aCodes == nullptr || aScales == nullptr ||
        bCodes == nullptr || bScales == nullptr || c == nullptr ||
        m == 0u || n == 0u || k == 0u) {
        return 1;
    }
    using namespace apxinf_mx_plain;
    // Tile selection per measured shape class on Ascend 950PR:
    //   k >= 8192 (LLM down)                  -> V1 256x128x1024
    //   m >= 512, n >= 4000 (ViT fc1)         -> V2 256x256x512
    //   m >= 512, k >= 4096 (ViT fc2)         -> V1
    //   small M with large K (DiT down)       -> V1
    //   everything else                       -> V4 256x128x512
    bool smallM = m < 128u;
    bool useV8 = smallM && n == 1024u && k >= 2048u;
    bool useV16 = smallM && n >= 4096u;
    bool useV17 = !smallM && n == 2048u && k >= 8192u;
    bool useV16n = !smallM && n == 2048u && k < 8192u;
    bool useV1 = !smallM && !useV17 && !useV16n &&
                 ((k >= 8192u) || (m >= 512u && k >= 4096u));
    bool useV2 = !smallM && !useV17 && !useV16n && !useV1 && m >= 512u && n >= 4000u;
    auto s = reinterpret_cast<aclrtStream>(stream);
    if (bias != nullptr) {
        if (useV8) { auto p=MakeParams<V8B>(aCodes,aScales,bCodes,bScales,c,bias,m,n,k); mx_gemm_v8_b<<<PlainBlockDim(m,n,k,128,64),dynUBufSize,s>>>(p); return 0; }
        if (useV16) { auto p=MakeParams<V16B>(aCodes,aScales,bCodes,bScales,c,bias,m,n,k); mx_gemm_v16_b<<<PlainBlockDim(m,n,k,256,160),dynUBufSize,s>>>(p); return 0; }
        if (useV1) { auto p=MakeParams<V1B>(aCodes,aScales,bCodes,bScales,c,bias,m,n,k); mx_gemm_v1_b<<<PlainBlockDim(m,n,k,256,128),dynUBufSize,s>>>(p); return 0; }
        if (useV2) { auto p=MakeParams<V2B>(aCodes,aScales,bCodes,bScales,c,bias,m,n,k); mx_gemm_v2_b<<<PlainBlockDim(m,n,k,256,256),dynUBufSize,s>>>(p); return 0; }
        auto p=MakeParams<V4B>(aCodes,aScales,bCodes,bScales,c,bias,m,n,k); mx_gemm_v4_b<<<PlainBlockDim(m,n,k,256,128),dynUBufSize,s>>>(p); return 0;
    }
    if (useV17) { auto p=MakeParams<V17>(aCodes,aScales,bCodes,bScales,c,bias,m,n,k); mx_gemm_v17<<<PlainBlockDim(m,n,k,256,160),dynUBufSize,s>>>(p); return 0; }
    if (useV16n) { auto p=MakeParams<V16>(aCodes,aScales,bCodes,bScales,c,bias,m,n,k); mx_gemm_v16<<<PlainBlockDim(m,n,k,256,160),dynUBufSize,s>>>(p); return 0; }
    if (useV8) { auto p=MakeParams<V8>(aCodes,aScales,bCodes,bScales,c,bias,m,n,k); mx_gemm_v8<<<PlainBlockDim(m,n,k,128,64),dynUBufSize,s>>>(p); return 0; }
    if (useV1) { auto p=MakeParams<V1>(aCodes,aScales,bCodes,bScales,c,bias,m,n,k); mx_gemm_v1<<<PlainBlockDim(m,n,k,256,128),dynUBufSize,s>>>(p); return 0; }
    if (useV2) { auto p=MakeParams<V2>(aCodes,aScales,bCodes,bScales,c,bias,m,n,k); mx_gemm_v2<<<PlainBlockDim(m,n,k,256,256),dynUBufSize,s>>>(p); return 0; }
    auto p=MakeParams<V4>(aCodes,aScales,bCodes,bScales,c,bias,m,n,k); mx_gemm_v4<<<PlainBlockDim(m,n,k,256,128),dynUBufSize,s>>>(p); return 0;
}




// ─── Fused Vision MXFP4 QKV GEMM + bias + SplitV ───────────────────────────
namespace apxinf_mx_qkv {
using ArchTag = Arch::Ascend950;
using EA = float4_e2m1x2_t;
using EB = float4_e2m1x2_t;
using ES = float8_e8m0_t;
using LayoutSA = decltype(tla::MakeMxScaleLayout<ES, layout::RowMajor, false>(1u, 1u));
using LayoutSB = decltype(tla::MakeMxScaleLayout<ES, layout::ColumnMajor, true>(1u, 1u));
using Policy = Gemm::MmadMx<ArchTag, true, 4, 1, false, 2, 2, 2, 2>;
using L1T = Shape<Int<256>, Int<128>, Int<512>>;
using L0T = Shape<Int<256>, Int<128>, Int<256>>;
using Kernel = ApxInf::Gemm::Kernel::MxGemmQkvSplitTla<
    Gemm::Block::BlockMmadTla<
        Policy, L1T, L0T, EA, EB, float, void,
        Gemm::Tile::PackedMxTileCopyTlaToUB<
            ArchTag, EA, layout::RowMajor, EB, layout::ColumnMajor,
            ES, LayoutSA, ES, LayoutSB, float, layout::RowMajor, void,
            Gemm::Tile::CopyL0CToUBMode::SPLIT_M>>,
    Gemm::Block::GemmIdentityBlockSwizzle<3, 0>>;
} // namespace apxinf_mx_qkv

extern "C" __global__ __aicore__ void vit_mx_qkv_split(apxinf_mx_qkv::Kernel::Params p)
{
    apxinf_mx_qkv::Kernel op;
    op(p);
}

extern "C" int launch_vision_qkv_split_mx(
    void* stream,
    void* aCodes, void* aScales, void* bCodes, void* bScales,
    void* bias, void* q, void* k, void* v,
    uint32_t m, uint32_t n, uint32_t kdim, uint32_t qCols, uint32_t kvCols)
{
    if (stream == nullptr || aCodes == nullptr || aScales == nullptr ||
        bCodes == nullptr || bScales == nullptr || bias == nullptr ||
        q == nullptr || k == nullptr || v == nullptr ||
        m == 0u || n != 3456u || kdim % 64u != 0u || qCols != 1152u || kvCols != 1152u) {
        return 1;
    }
    using namespace apxinf_mx_qkv;
    using KernelArgs = Kernel::Arguments;
    KernelArgs args{};
    args.problemShape = GemmCoord{m, n, kdim};
    args.ptrA = reinterpret_cast<uint8_t*>(aCodes);
    args.layoutA = tla::MakeLayout<EA, layout::RowMajor>(m, kdim);
    args.ptrB = reinterpret_cast<uint8_t*>(bCodes);
    args.layoutB = tla::MakeLayout<EB, layout::ColumnMajor>(kdim, n);
    args.ptrMxScaleA = reinterpret_cast<uint8_t*>(aScales);
    args.layoutMxScaleA = tla::MakeMxScaleLayout<ES, layout::RowMajor, false>(m, kdim / 32u);
    args.ptrMxScaleB = reinterpret_cast<uint8_t*>(bScales);
    args.layoutMxScaleB = tla::MakeMxScaleLayout<ES, layout::ColumnMajor, true>(kdim / 32u, n);
    args.ptrQ = reinterpret_cast<uint8_t*>(q);
    args.ptrK = reinterpret_cast<uint8_t*>(k);
    args.ptrV = reinterpret_cast<uint8_t*>(v);
    args.ptrBias = reinterpret_cast<uint8_t*>(bias);
    args.qCols = qCols;
    args.kvCols = kvCols;
    auto p = Kernel::ToUnderlyingArguments(args, nullptr);
    auto coreNum = platform_ascendc::PlatformAscendCManager::GetInstance()->GetCoreNumAic();
    uint32_t taskNum = ((m + 255u) / 256u) * ((n + 127u) / 128u);
    uint32_t blockDim = taskNum < coreNum ? taskNum : coreNum;
    if (blockDim == 0u) blockDim = 1u;
    vit_mx_qkv_split<<<blockDim, dynUBufSize,
        reinterpret_cast<aclrtStream>(stream)>>>(p);
    return 0;
}

// ─── Fused vision MXFP4 fc1 GEMM + bias + GELU + pad + MX quant ───────────
namespace apxinf_vit_fc1 {
using ArchTag = Arch::Ascend950;
using EA = float4_e2m1x2_t;
using EB = float4_e2m1x2_t;
using ES = float8_e8m0_t;
using LayoutSA = decltype(tla::MakeMxScaleLayout<ES, layout::RowMajor, false>(1u, 1u));
using LayoutSB = decltype(tla::MakeMxScaleLayout<ES, layout::ColumnMajor, true>(1u, 1u));
using Policy = Gemm::MmadMx<ArchTag, true, 4, 1, false, 2, 2, 2, 2>;
using L1T = Shape<Int<256>, Int<128>, Int<512>>;
using L0T = Shape<Int<256>, Int<128>, Int<256>>;
using Kernel = ApxInf::Gemm::Kernel::MxGemmGeluQuantTla<
    Gemm::Block::BlockMmadTla<
        Policy, L1T, L0T, EA, EB, float, float,
        Gemm::Tile::PackedMxTileCopyTlaToUB<
            ArchTag, EA, layout::RowMajor, EB, layout::ColumnMajor,
            ES, LayoutSA, ES, LayoutSB, float, layout::RowMajor, float,
            Gemm::Tile::CopyL0CToUBMode::SPLIT_M>>,
    Gemm::Block::GemmIdentityBlockSwizzle<3, 0>>;
} // namespace apxinf_vit_fc1

extern "C" __global__ __aicore__ void vit_fc1_gemm_gelu_quant_mx(
    apxinf_vit_fc1::Kernel::Params p)
{
    apxinf_vit_fc1::Kernel op;
    op(p);
}

extern "C" int launch_vit_fc1_gemm_gelu_mx(
    void* stream,
    void* aCodes, void* aScales, void* bCodes, void* bScales,
    void* bias, void* codes, void* scales,
    uint32_t m, uint32_t n, uint32_t k)
{
    if (stream == nullptr || aCodes == nullptr || aScales == nullptr ||
        bCodes == nullptr || bScales == nullptr || bias == nullptr ||
        codes == nullptr || scales == nullptr ||
        m == 0u || m > 768u || m % 256u != 0u ||
        n != 4304u || k == 0u || k % 64u != 0u) {
        return 1;
    }
    using namespace apxinf_vit_fc1;
    typename Kernel::Arguments args{};
    args.problemShape = GemmCoord{m, n, k};
    args.ptrA = reinterpret_cast<uint8_t*>(aCodes);
    args.layoutA = MakeLayout<EA, layout::RowMajor>(m, k);
    args.ptrB = reinterpret_cast<uint8_t*>(bCodes);
    args.layoutB = MakeLayout<EB, layout::ColumnMajor>(k, n);
    args.ptrMxScaleA = reinterpret_cast<uint8_t*>(aScales);
    args.layoutMxScaleA = MakeMxScaleLayout<ES, layout::RowMajor, false>(m, k / 32u);
    args.ptrMxScaleB = reinterpret_cast<uint8_t*>(bScales);
    args.layoutMxScaleB = MakeMxScaleLayout<ES, layout::ColumnMajor, true>(k / 32u, n);
    args.ptrBias = reinterpret_cast<uint8_t*>(bias);
    args.ptrCodes = reinterpret_cast<uint8_t*>(codes);
    args.ptrScales = reinterpret_cast<uint8_t*>(scales);
    auto p = Kernel::ToUnderlyingArguments(args, nullptr);
    auto coreNum = platform_ascendc::PlatformAscendCManager::GetInstance()->GetCoreNumAic();
    uint32_t taskNum = ((m + 255u) / 256u) * ((n + 127u) / 128u);
    uint32_t blockDim = taskNum < coreNum ? taskNum : coreNum;
    if (blockDim == 0u) blockDim = 1u;
    vit_fc1_gemm_gelu_quant_mx<<<blockDim, dynUBufSize,
        reinterpret_cast<aclrtStream>(stream)>>>(p);
    return 0;
}

// ─── Fused action MXFP4 gate_up GEMM + GeGLU + activation MX quant ────────
namespace apxinf_action_gateup_geglu {
using ArchTag = Arch::Ascend950;
using EA = float4_e2m1x2_t;
using EB = float4_e2m1x2_t;
using ES = float8_e8m0_t;
using LayoutS = decltype(tla::MakeMxScaleLayout<ES, layout::RowMajor, false>(1u, 1u));
using LayoutSB = decltype(tla::MakeMxScaleLayout<ES, layout::ColumnMajor, true>(1u, 1u));
using Policy = Gemm::MmadMx<ArchTag, true, 4, 1, true, 2, 2, 2, 2>;
using L1T = Shape<Int<192>, Int<320>, Int<512>>;
using L0T = Shape<Int<192>, Int<320>, Int<128>>;
using Kernel = ApxInf::Gemm::Kernel::MxGateUpGeGluQuantTla<
    Gemm::Block::BlockMmadTla<
        Policy, L1T, L0T, EA, EB, bfloat16_t, float,
        Gemm::Tile::PackedMxTileCopyTla<
            ArchTag, EA, layout::RowMajor, EB, layout::ColumnMajor,
            ES, LayoutS, ES, LayoutSB, bfloat16_t, layout::RowMajor, float>>,
    Gemm::Block::GemmIdentityBlockSwizzle<3, 0>>;
} // namespace apxinf_action_gateup_geglu

extern "C" __global__ __aicore__ void dit_gate_up_mx_geglu_quant_fast(
    apxinf_action_gateup_geglu::Kernel::Params p)
{
    apxinf_action_gateup_geglu::Kernel op;
    op(p);
}

extern "C" int launch_action_gateup_geglu_quant(
    void* stream,
    void* aCodes, void* aScales, void* bCodes, void* bScales,
    void* bias, void* scratch, void* outCodes, void* outScales,
    uint32_t m, uint32_t n, uint32_t k)
{
    if (stream == nullptr || aCodes == nullptr || aScales == nullptr ||
        bCodes == nullptr || bScales == nullptr || bias == nullptr ||
        scratch == nullptr || outCodes == nullptr || outScales == nullptr ||
        m == 0u || m > 56u || n != 8192u || k != 1024u) {
        return 1;
    }
    using namespace apxinf_action_gateup_geglu;
    typename Kernel::Arguments args{};
    args.problemShape = GemmCoord{m, n, k};
    args.ptrA = reinterpret_cast<uint8_t*>(aCodes);
    args.layoutA = MakeLayout<EA, layout::RowMajor>(m, k);
    args.ptrB = reinterpret_cast<uint8_t*>(bCodes);
    args.layoutB = MakeLayout<EB, layout::ColumnMajor>(k, n);
    args.ptrMxScaleA = reinterpret_cast<uint8_t*>(aScales);
    args.layoutMxScaleA = MakeMxScaleLayout<ES, layout::RowMajor, false>(m, k / 32u);
    args.ptrMxScaleB = reinterpret_cast<uint8_t*>(bScales);
    args.layoutMxScaleB = MakeMxScaleLayout<ES, layout::ColumnMajor, true>(k / 32u, n);
    args.ptrScratch = reinterpret_cast<uint8_t*>(scratch);
    args.ptrBias = reinterpret_cast<uint8_t*>(bias);
    args.ptrCodes = reinterpret_cast<uint8_t*>(outCodes);
    args.ptrScales = reinterpret_cast<uint8_t*>(outScales);
    auto p = Kernel::ToUnderlyingArguments(args, nullptr);
    auto coreNum = platform_ascendc::PlatformAscendCManager::GetInstance()->GetCoreNumAic();
    uint32_t taskNum = ((m + 191u) / 192u) * ((n + 319u) / 320u);
    uint32_t blockDim = taskNum < coreNum ? taskNum : coreNum;
    if (blockDim == 0u) blockDim = 1u;
    dit_gate_up_mx_geglu_quant_fast<<<blockDim, dynUBufSize,
        reinterpret_cast<aclrtStream>(stream)>>>(p);
    return 0;
}

// ─── Fused BF16 action QK GEMM + row softmax ───────────────────────────────
namespace apxinf_qk_softmax {
using ArchTag = Arch::Ascend950;
using ElementA = bfloat16_t;
using ElementB = bfloat16_t;
using ElementC = bfloat16_t;
using Policy = Gemm::MmadPingpong<ArchTag, true, false, 1, false, 2, 2, 2, 2>;
using L1T = Shape<Int<64>, Int<128>, Int<256>>;
using L0T = Shape<Int<64>, Int<128>, Int<64>>;
using TileCopy = Gemm::Tile::PackedTileCopyTla<
    ArchTag, ElementA, layout::RowMajor, ElementB, layout::ColumnMajor,
    ElementC, layout::RowMajor>;
using BlockMmad = Gemm::Block::BlockMmadTla<
    Policy, L1T, L0T, ElementA, ElementB, ElementC, void, TileCopy>;
using MatmulKernel = Gemm::Kernel::BatchedMatmulTla<
    BlockMmad, void, Gemm::Block::GemmIdentityBlockSwizzle<2, 0>>;
using Kernel = ApxInf::Gemm::Kernel::QkSoftmaxTla<
    MatmulKernel, layout::RowMajor, layout::ColumnMajor, layout::RowMajor>;
} // namespace apxinf_qk_softmax

extern "C" __global__ __aicore__ void action_qk_softmax(
    apxinf_qk_softmax::Kernel::Params p)
{
    apxinf_qk_softmax::Kernel op;
    op(p);
}

extern "C" int launch_action_qk_softmax(
    void* stream, void* q, void* k, void* out)
{
    if (stream == nullptr || q == nullptr || k == nullptr || out == nullptr) {
        return 1;
    }
    using namespace apxinf_qk_softmax;
    Kernel::Arguments args{};
    args.batch = 1u;
    args.problemShape = GemmCoord{400u, 1001u, 256u};
    args.ptrA = reinterpret_cast<uint8_t*>(q);
    args.ptrB = reinterpret_cast<uint8_t*>(k);
    args.ptrC = reinterpret_cast<uint8_t*>(out);
    auto p = Kernel::ToUnderlyingArguments(args, nullptr);
    auto coreNum = platform_ascendc::PlatformAscendCManager::GetInstance()->GetCoreNumAic();
    if (coreNum == 0u) coreNum = 1u;
    action_qk_softmax<<<coreNum, dynUBufSize,
        reinterpret_cast<aclrtStream>(stream)>>>(p);
    return 0;
}

// ─── Fused MXFP4 action o/down GEMM + gate-add-RMSNorm + MX quant ──────────
namespace apxinf_mx_norm {
using ArchTag = Arch::Ascend950;
using EA = float4_e2m1x2_t;
using EB = float4_e2m1x2_t;
using ES = float8_e8m0_t;
using LayoutA = decltype(tla::MakeLayout<EA, layout::RowMajor>(1u, 1u));
using LayoutB = decltype(tla::MakeLayout<EB, layout::ColumnMajor>(1u, 1u));
using LayoutSA = decltype(tla::MakeMxScaleLayout<ES, layout::RowMajor, false>(1u, 1u));
using LayoutSB = decltype(tla::MakeMxScaleLayout<ES, layout::ColumnMajor, true>(1u, 1u));
using Policy = Gemm::MmadMx<ArchTag, true, 1, 1, false, 2, 2, 2, 2>;
template <uint32_t SCALE_K>
using KernelOf = ApxInf::Gemm::Kernel::MxGemmGateNormQuantTla<
    Gemm::Block::BlockMmadTla<
        Gemm::MmadMx<ArchTag, true, SCALE_K, 1, false, 2, 2, 2, 2>,
        Shape<Int<128>, Int<48>, Int<1024>>, Shape<Int<128>, Int<48>, Int<256>>,
        EA, EB, bfloat16_t, void,
        Gemm::Tile::PackedMxTileCopyTla<
            ArchTag, EA, layout::RowMajor, EB, layout::ColumnMajor,
            ES, LayoutSA, ES, LayoutSB, bfloat16_t, layout::RowMajor, void>>,
    Gemm::Block::GemmIdentityBlockSwizzle<3, 0>>;
using L1T = Shape<Int<128>, Int<48>, Int<1024>>;
using L0T = Shape<Int<128>, Int<48>, Int<256>>;
using Kernel = KernelOf<1>;
using OProjKernel = KernelOf<2>;
using DownKernel = KernelOf<4>;
} // namespace apxinf_mx_norm

extern "C" __global__ __aicore__ void dit_mx_gemm_gate_norm_quant(
    apxinf_mx_norm::Kernel::Params p)
{
    apxinf_mx_norm::Kernel op;
    op(p);
}

extern "C" int launch_mx_gemm_gate_norm_quant(
    void* stream,
    void* aCodes, void* aScales, void* bCodes, void* bScales,
    void* proj, void* gate, void* residual, void* gamma,
    void* hiddenOut, void* outCodes, void* outScales,
    uint32_t m, uint32_t n, uint32_t k, float eps)
{
    if (stream == nullptr || aCodes == nullptr || aScales == nullptr ||
        bCodes == nullptr || bScales == nullptr || proj == nullptr ||
        gate == nullptr || residual == nullptr || gamma == nullptr ||
        hiddenOut == nullptr || outCodes == nullptr || outScales == nullptr ||
        m == 0u || n != 1024u || k == 0u) {
        return 1;
    }
    using namespace apxinf_mx_norm;
    auto layoutA = MakeLayout<EA, layout::RowMajor>(m, k);
    auto layoutB = MakeLayout<EB, layout::ColumnMajor>(k, n);
    auto layoutSA = MakeMxScaleLayout<ES, layout::RowMajor, false>(m, k / 32);
    auto layoutSB = MakeMxScaleLayout<ES, layout::ColumnMajor, true>(k / 32, n);
    typename Kernel::Arguments args{};
    args.problemShape = GemmCoord{m, n, k};
    args.ptrA = reinterpret_cast<uint8_t*>(aCodes);
    args.layoutA = layoutA;
    args.ptrB = reinterpret_cast<uint8_t*>(bCodes);
    args.layoutB = layoutB;
    args.ptrMxScaleA = reinterpret_cast<uint8_t*>(aScales);
    args.layoutMxScaleA = layoutSA;
    args.ptrMxScaleB = reinterpret_cast<uint8_t*>(bScales);
    args.layoutMxScaleB = layoutSB;
    args.ptrProj = reinterpret_cast<uint8_t*>(proj);
    args.ptrGate = reinterpret_cast<uint8_t*>(gate);
    args.ptrResidual = reinterpret_cast<uint8_t*>(residual);
    args.ptrGamma = reinterpret_cast<uint8_t*>(gamma);
    args.ptrHiddenOut = reinterpret_cast<uint8_t*>(hiddenOut);
    args.ptrCodes = reinterpret_cast<uint8_t*>(outCodes);
    args.ptrScales = reinterpret_cast<uint8_t*>(outScales);
    args.ptrNormOut = nullptr;
    args.eps = eps;
    auto p = Kernel::ToUnderlyingArguments(args, nullptr);
    auto coreNum = platform_ascendc::PlatformAscendCManager::GetInstance()->GetCoreNumAic();
    uint32_t taskNum = ::CeilDiv(m, 128u) * ::CeilDiv(n, 48u);
    uint32_t blockDim = taskNum < coreNum ? taskNum : coreNum;
    if (blockDim == 0u) blockDim = 1u;
    dit_mx_gemm_gate_norm_quant<<<blockDim, dynUBufSize,
        reinterpret_cast<aclrtStream>(stream)>>>(p);
    return 0;
}

extern "C" int launch_mx_gemm_gate_norm_quant_norm(
    void* stream,
    void* aCodes, void* aScales, void* bCodes, void* bScales,
    void* proj, void* gate, void* residual, void* gamma,
    void* hiddenOut, void* outCodes, void* outScales, void* normOut,
    uint32_t m, uint32_t n, uint32_t k, float eps)
{
    if (stream == nullptr || aCodes == nullptr || aScales == nullptr ||
        bCodes == nullptr || bScales == nullptr || proj == nullptr ||
        gate == nullptr || residual == nullptr || gamma == nullptr ||
        hiddenOut == nullptr || outCodes == nullptr || outScales == nullptr ||
        normOut == nullptr || m == 0u || n != 1024u || k == 0u) {
        return 1;
    }
    using namespace apxinf_mx_norm;
    auto layoutA = MakeLayout<EA, layout::RowMajor>(m, k);
    auto layoutB = MakeLayout<EB, layout::ColumnMajor>(k, n);
    auto layoutSA = MakeMxScaleLayout<ES, layout::RowMajor, false>(m, k / 32);
    auto layoutSB = MakeMxScaleLayout<ES, layout::ColumnMajor, true>(k / 32, n);
    typename Kernel::Arguments args{};
    args.problemShape = GemmCoord{m, n, k};
    args.ptrA = reinterpret_cast<uint8_t*>(aCodes);
    args.layoutA = layoutA;
    args.ptrB = reinterpret_cast<uint8_t*>(bCodes);
    args.layoutB = layoutB;
    args.ptrMxScaleA = reinterpret_cast<uint8_t*>(aScales);
    args.layoutMxScaleA = layoutSA;
    args.ptrMxScaleB = reinterpret_cast<uint8_t*>(bScales);
    args.layoutMxScaleB = layoutSB;
    args.ptrProj = reinterpret_cast<uint8_t*>(proj);
    args.ptrGate = reinterpret_cast<uint8_t*>(gate);
    args.ptrResidual = reinterpret_cast<uint8_t*>(residual);
    args.ptrGamma = reinterpret_cast<uint8_t*>(gamma);
    args.ptrHiddenOut = reinterpret_cast<uint8_t*>(hiddenOut);
    args.ptrCodes = reinterpret_cast<uint8_t*>(outCodes);
    args.ptrScales = reinterpret_cast<uint8_t*>(outScales);
    args.ptrNormOut = reinterpret_cast<uint8_t*>(normOut);
    args.eps = eps;
    auto p = Kernel::ToUnderlyingArguments(args, nullptr);
    auto coreNum = platform_ascendc::PlatformAscendCManager::GetInstance()->GetCoreNumAic();
    uint32_t taskNum = ::CeilDiv(m, 128u) * ::CeilDiv(n, 48u);
    uint32_t blockDim = taskNum < coreNum ? taskNum : coreNum;
    if (blockDim == 0u) blockDim = 1u;
    dit_mx_gemm_gate_norm_quant<<<blockDim, dynUBufSize,
        reinterpret_cast<aclrtStream>(stream)>>>(p);
    return 0;
}

// ─── Fused language MXFP4 GEMM + residual-add + RMSNorm + MX quant ────────
namespace apxinf_llm_norm {
using ArchTag = Arch::Ascend950;
using EA = float4_e2m1x2_t;
using EB = float4_e2m1x2_t;
using ES = float8_e8m0_t;
using LayoutSA = decltype(tla::MakeMxScaleLayout<ES, layout::RowMajor, false>(1u, 1u));
using LayoutSB = decltype(tla::MakeMxScaleLayout<ES, layout::ColumnMajor, true>(1u, 1u));
using Policy = Gemm::MmadMx<ArchTag, true, 4, 1, false, 2, 2, 2, 2>;
template <class L1T, class L0T>
using KernelOf = ApxInf::Gemm::Kernel::MxGemmAddRmsNormQuantTla<
    Gemm::Block::BlockMmadTla<
        Policy, L1T, L0T, EA, EB, bfloat16_t, void,
        Gemm::Tile::PackedMxTileCopyTla<
            ArchTag, EA, layout::RowMajor, EB, layout::ColumnMajor,
            ES, LayoutSA, ES, LayoutSB, bfloat16_t, layout::RowMajor, void>>,
    Gemm::Block::GemmIdentityBlockSwizzle<3, 0>>;
using OProjKernel = KernelOf<
    Shape<Int<192>, Int<192>, Int<512>>, Shape<Int<192>, Int<192>, Int<256>>>;
using DownKernel = KernelOf<
    Shape<Int<192>, Int<192>, Int<1024>>, Shape<Int<192>, Int<192>, Int<256>>>;
} // namespace apxinf_llm_norm

extern "C" __global__ __aicore__ void llm_o_proj_gemm_add_norm_mx_quant(
    apxinf_llm_norm::OProjKernel::Params p)
{
    apxinf_llm_norm::OProjKernel op;
    op(p);
}

extern "C" __global__ __aicore__ void llm_down_gemm_add_norm_mx_quant(
    apxinf_llm_norm::DownKernel::Params p)
{
    apxinf_llm_norm::DownKernel op;
    op(p);
}

extern "C" int launch_mx_gemm_add_rmsnorm_quant(
    void* stream,
    void* aCodes, void* aScales, void* bCodes, void* bScales,
    void* residual, void* gamma, void* hiddenOut,
    void* outCodes, void* outScales,
    uint32_t m, uint32_t n, uint32_t k, float eps)
{
    if (stream == nullptr || aCodes == nullptr || aScales == nullptr ||
        bCodes == nullptr || bScales == nullptr || residual == nullptr ||
        gamma == nullptr || hiddenOut == nullptr ||
        outCodes == nullptr || outScales == nullptr ||
        m == 0u || n != 2048u || (k != 2048u && k < 8192u)) {
        return 1;
    }
    using namespace apxinf_llm_norm;
    auto layoutA = MakeLayout<EA, layout::RowMajor>(m, k);
    auto layoutB = MakeLayout<EB, layout::ColumnMajor>(k, n);
    auto layoutSA = MakeMxScaleLayout<ES, layout::RowMajor, false>(m, k / 32);
    auto layoutSB = MakeMxScaleLayout<ES, layout::ColumnMajor, true>(k / 32, n);
    auto coreNum = platform_ascendc::PlatformAscendCManager::GetInstance()->GetCoreNumAic();
    uint32_t taskNum = ((m + 191u) / 192u) * ((n + 191u) / 192u);
    uint32_t blockDim = taskNum < coreNum ? taskNum : coreNum;
    if (blockDim == 0u) blockDim = 1u;
    auto s = reinterpret_cast<aclrtStream>(stream);
    if (k == 2048u) {
        if (m > 18u * blockDim * 2u) return 1;
        typename OProjKernel::Arguments args{};
        args.problemShape = GemmCoord{m, n, k};
        args.ptrA = reinterpret_cast<uint8_t*>(aCodes);
        args.layoutA = layoutA;
        args.ptrB = reinterpret_cast<uint8_t*>(bCodes);
        args.layoutB = layoutB;
        args.ptrMxScaleA = reinterpret_cast<uint8_t*>(aScales);
        args.layoutMxScaleA = layoutSA;
        args.ptrMxScaleB = reinterpret_cast<uint8_t*>(bScales);
        args.layoutMxScaleB = layoutSB;
        args.ptrResidual = reinterpret_cast<uint8_t*>(residual);
        args.ptrGamma = reinterpret_cast<uint8_t*>(gamma);
        args.ptrHiddenOut = reinterpret_cast<uint8_t*>(hiddenOut);
        args.ptrCodes = reinterpret_cast<uint8_t*>(outCodes);
        args.ptrScales = reinterpret_cast<uint8_t*>(outScales);
        args.eps = eps;
        auto p = OProjKernel::ToUnderlyingArguments(args, nullptr);
        llm_o_proj_gemm_add_norm_mx_quant<<<blockDim, dynUBufSize, s>>>(p);
    } else {
        if (m > 18u * blockDim * 2u) return 1;
        typename DownKernel::Arguments args{};
        args.problemShape = GemmCoord{m, n, k};
        args.ptrA = reinterpret_cast<uint8_t*>(aCodes);
        args.layoutA = layoutA;
        args.ptrB = reinterpret_cast<uint8_t*>(bCodes);
        args.layoutB = layoutB;
        args.ptrMxScaleA = reinterpret_cast<uint8_t*>(aScales);
        args.layoutMxScaleA = layoutSA;
        args.ptrMxScaleB = reinterpret_cast<uint8_t*>(bScales);
        args.layoutMxScaleB = layoutSB;
        args.ptrResidual = reinterpret_cast<uint8_t*>(residual);
        args.ptrGamma = reinterpret_cast<uint8_t*>(gamma);
        args.ptrHiddenOut = reinterpret_cast<uint8_t*>(hiddenOut);
        args.ptrCodes = reinterpret_cast<uint8_t*>(outCodes);
        args.ptrScales = reinterpret_cast<uint8_t*>(outScales);
        args.eps = eps;
        auto p = DownKernel::ToUnderlyingArguments(args, nullptr);
        llm_down_gemm_add_norm_mx_quant<<<blockDim, dynUBufSize, s>>>(p);
    }
    return 0;
}

// ─── Fused Vision MXFP4 GEMM + residual-add + LayerNorm + MX quant ─────────
namespace apxinf_vit_ln {
using ArchTag = Arch::Ascend950;
using EA = float4_e2m1x2_t;
using EB = float4_e2m1x2_t;
using ES = float8_e8m0_t;
using LayoutSA = decltype(tla::MakeMxScaleLayout<ES, layout::RowMajor, false>(1u, 1u));
using LayoutSB = decltype(tla::MakeMxScaleLayout<ES, layout::ColumnMajor, true>(1u, 1u));
using Policy = Gemm::MmadMx<ArchTag, true, 4, 1, false, 2, 2, 2, 2>;
template <class L1T, class L0T, class BType>
using KernelOf = ApxInf::Gemm::Kernel::MxGemmLayerNormQuantTla<
    Gemm::Block::BlockMmadTla<
        Policy, L1T, L0T, EA, EB, bfloat16_t, BType,
        Gemm::Tile::PackedMxTileCopyTla<
            ArchTag, EA, layout::RowMajor, EB, layout::ColumnMajor,
            ES, LayoutSA, ES, LayoutSB, bfloat16_t, layout::RowMajor, BType>>,
    Gemm::Block::GemmIdentityBlockSwizzle<3, 0>>;
using Fc2Kernel = KernelOf<
    Shape<Int<256>, Int<128>, Int<1024>>, Shape<Int<256>, Int<128>, Int<256>>, float>;
using OutKernel = KernelOf<
    Shape<Int<256>, Int<128>, Int<512>>, Shape<Int<256>, Int<128>, Int<256>>, void>;
} // namespace apxinf_vit_ln

extern "C" __global__ __aicore__ void vit_fc2_gemm_add_norm_mx_quant(
    apxinf_vit_ln::Fc2Kernel::Params p)
{
    apxinf_vit_ln::Fc2Kernel op;
    op(p);
}

extern "C" __global__ __aicore__ void vit_outproj_gemm_norm_mx_quant(
    apxinf_vit_ln::OutKernel::Params p)
{
    apxinf_vit_ln::OutKernel op;
    op(p);
}

extern "C" int launch_vit_gemm_layernorm_mx_quant(
    void* stream, int variant,
    void* aCodes, void* aScales, void* bCodes, void* bScales,
    void* bias, void* residual, void* pbias, void* gamma, void* beta,
    void* projHidden, void* codes, void* scales,
    uint32_t m, uint32_t n, uint32_t k, float eps)
{
    if (stream == nullptr || aCodes == nullptr || aScales == nullptr ||
        bCodes == nullptr || bScales == nullptr || residual == nullptr ||
        gamma == nullptr || beta == nullptr || projHidden == nullptr ||
        codes == nullptr || scales == nullptr ||
        m == 0u || m > 768u || (m & 1u) != 0u || n != 1152u || k == 0u ||
        (variant != 0 && variant != 1)) {
        return 1;
    }
    using namespace apxinf_vit_ln;
    auto layoutA = MakeLayout<EA, layout::RowMajor>(m, k);
    auto layoutB = MakeLayout<EB, layout::ColumnMajor>(k, n);
    auto layoutSA = MakeMxScaleLayout<ES, layout::RowMajor, false>(m, k / 32);
    auto layoutSB = MakeMxScaleLayout<ES, layout::ColumnMajor, true>(k / 32, n);
    auto coreNum = platform_ascendc::PlatformAscendCManager::GetInstance()->GetCoreNumAic();
    uint32_t taskNum = ((m + 255u) / 256u) * ((n + 127u) / 128u);
    uint32_t blockDim = taskNum < coreNum ? taskNum : coreNum;
    if (blockDim == 0u) blockDim = 1u;
    auto s = reinterpret_cast<aclrtStream>(stream);
    if (variant == 0) {
        if (bias == nullptr) return 1;
        typename Fc2Kernel::Arguments args{};
        args.problemShape = GemmCoord{m, n, k};
        args.ptrA = reinterpret_cast<uint8_t*>(aCodes);
        args.layoutA = layoutA;
        args.ptrB = reinterpret_cast<uint8_t*>(bCodes);
        args.layoutB = layoutB;
        args.ptrMxScaleA = reinterpret_cast<uint8_t*>(aScales);
        args.layoutMxScaleA = layoutSA;
        args.ptrMxScaleB = reinterpret_cast<uint8_t*>(bScales);
        args.layoutMxScaleB = layoutSB;
        args.ptrBias = reinterpret_cast<uint8_t*>(bias);
        args.ptrResidual = reinterpret_cast<uint8_t*>(residual);
        args.ptrPbias = reinterpret_cast<uint8_t*>(pbias);
        args.ptrGamma = reinterpret_cast<uint8_t*>(gamma);
        args.ptrBeta = reinterpret_cast<uint8_t*>(beta);
        args.ptrHiddenOut = reinterpret_cast<uint8_t*>(projHidden);
        args.ptrCodes = reinterpret_cast<uint8_t*>(codes);
        args.ptrScales = reinterpret_cast<uint8_t*>(scales);
        args.eps = eps;
        auto p = Fc2Kernel::ToUnderlyingArguments(args, nullptr);
        vit_fc2_gemm_add_norm_mx_quant<<<blockDim, dynUBufSize, s>>>(p);
    } else {
        typename OutKernel::Arguments args{};
        args.problemShape = GemmCoord{m, n, k};
        args.ptrA = reinterpret_cast<uint8_t*>(aCodes);
        args.layoutA = layoutA;
        args.ptrB = reinterpret_cast<uint8_t*>(bCodes);
        args.layoutB = layoutB;
        args.ptrMxScaleA = reinterpret_cast<uint8_t*>(aScales);
        args.layoutMxScaleA = layoutSA;
        args.ptrMxScaleB = reinterpret_cast<uint8_t*>(bScales);
        args.layoutMxScaleB = layoutSB;
        args.ptrBias = reinterpret_cast<uint8_t*>(bias);
        args.ptrResidual = reinterpret_cast<uint8_t*>(residual);
        args.ptrPbias = reinterpret_cast<uint8_t*>(pbias);
        args.ptrGamma = reinterpret_cast<uint8_t*>(gamma);
        args.ptrBeta = reinterpret_cast<uint8_t*>(beta);
        args.ptrHiddenOut = reinterpret_cast<uint8_t*>(projHidden);
        args.ptrCodes = reinterpret_cast<uint8_t*>(codes);
        args.ptrScales = reinterpret_cast<uint8_t*>(scales);
        args.eps = eps;
        auto p = OutKernel::ToUnderlyingArguments(args, nullptr);
        vit_outproj_gemm_norm_mx_quant<<<blockDim, dynUBufSize, s>>>(p);
    }
    return 0;
}

// ─── Fused language-prefix MXFP4 QKV GEMM + split + RoPE ──────────────────
namespace apxinf_llm_qkv {
using ArchTag = Arch::Ascend950;
using EA = float4_e2m1x2_t;
using EB = float4_e2m1x2_t;
using ES = float8_e8m0_t;
using LayoutSA = decltype(tla::MakeMxScaleLayout<ES, layout::RowMajor, false>(1u, 1u));
using LayoutSB = decltype(tla::MakeMxScaleLayout<ES, layout::ColumnMajor, true>(1u, 1u));
using Policy = Gemm::MmadMx<ArchTag, true, 4, 1, false, 2, 2, 2, 2>;
using L1T = Shape<Int<128>, Int<256>, Int<1024>>;
using L0T = Shape<Int<128>, Int<256>, Int<256>>;
using Kernel = ApxInf::Gemm::Kernel::LanguageQkvMxSplitRopeTla<
    Gemm::Block::BlockMmadTla<
        Policy, L1T, L0T, EA, EB, float, void,
        Gemm::Tile::PackedMxTileCopyTlaToUB<
            ArchTag, EA, layout::RowMajor, EB, layout::ColumnMajor,
            ES, LayoutSA, ES, LayoutSB, float, layout::RowMajor, void,
            Gemm::Tile::CopyL0CToUBMode::SPLIT_M>>,
    Gemm::Block::GemmIdentityBlockSwizzle<3, 0>>;
} // namespace apxinf_llm_qkv

extern "C" __global__ __aicore__ void llm_qkv_mx_split_rope(
    apxinf_llm_qkv::Kernel::Params p)
{
    apxinf_llm_qkv::Kernel op;
    op(p);
}

extern "C" int launch_language_qkv_mx_split_rope(
    void* stream,
    void* aCodes, void* aScales, void* bCodes, void* bScales,
    void* cos, void* sin, void* q, void* k, void* v,
    uint32_t m, uint32_t n, uint32_t kdim)
{
    if (stream == nullptr || aCodes == nullptr || aScales == nullptr ||
        bCodes == nullptr || bScales == nullptr || cos == nullptr ||
        sin == nullptr || q == nullptr || k == nullptr || v == nullptr ||
        m == 0u || n != 2560u || kdim != 2048u) {
        return 1;
    }
    using namespace apxinf_llm_qkv;
    typename Kernel::Arguments args{};
    args.problemShape = GemmCoord{m, n, kdim};
    args.ptrA = reinterpret_cast<uint8_t*>(aCodes);
    args.layoutA = MakeLayout<EA, layout::RowMajor>(m, kdim);
    args.ptrB = reinterpret_cast<uint8_t*>(bCodes);
    args.layoutB = MakeLayout<EB, layout::ColumnMajor>(kdim, n);
    args.ptrMxScaleA = reinterpret_cast<uint8_t*>(aScales);
    args.layoutMxScaleA = MakeMxScaleLayout<ES, layout::RowMajor, false>(m, kdim / 32u);
    args.layoutMxScaleB = MakeMxScaleLayout<ES, layout::ColumnMajor, true>(kdim / 32u, n);
    args.ptrMxScaleB = reinterpret_cast<uint8_t*>(bScales);
    args.ptrCos = reinterpret_cast<uint8_t*>(cos);
    args.ptrSin = reinterpret_cast<uint8_t*>(sin);
    args.ptrQ = reinterpret_cast<uint8_t*>(q);
    args.ptrK = reinterpret_cast<uint8_t*>(k);
    args.ptrV = reinterpret_cast<uint8_t*>(v);
    auto p = Kernel::ToUnderlyingArguments(args, nullptr);
    auto coreNum = platform_ascendc::PlatformAscendCManager::GetInstance()->GetCoreNumAic();
    uint32_t taskNum = ((m + 127u) / 128u) * 10u;
    uint32_t blockDim = taskNum < coreNum ? taskNum : coreNum;
    if (blockDim == 0u) blockDim = 1u;
    llm_qkv_mx_split_rope<<<blockDim, dynUBufSize, reinterpret_cast<aclrtStream>(stream)>>>(p);
    return 0;
}

// ─── Fused BF16 action-attention PV GEMM + MXFP4 quant ─────────────────────
namespace apxinf_attn_pv {
using ArchTag = Arch::Ascend950;
using EA = bfloat16_t;
using EB = bfloat16_t;
using EC = float;
using LayoutTagA = layout::RowMajor;
using LayoutTagB = layout::RowMajor;
using LayoutTagC = layout::RowMajor;
using Policy = Gemm::MmadPingpong<ArchTag, true, false, 1, false, 2, 2, 2, 2>;
using L1TileShape = Shape<Int<32>, Int<256>, Int<256>>;
using L0TileShape = Shape<Int<32>, Int<256>, Int<64>>;
using TileCopy = Gemm::Tile::PackedTileCopyTlaToUB<
    ArchTag, EA, LayoutTagA, EB, LayoutTagB, EC, LayoutTagC, void,
    Gemm::Tile::CopyL0CToUBMode::SPLIT_M>;
using BlockMmad = Gemm::Block::BlockMmadTla<
    Policy, L1TileShape, L0TileShape, EA, EB, EC, void, TileCopy>;
using Kernel = ApxInf::Gemm::Kernel::ActionAttnPvQuantTla<
    BlockMmad, Gemm::Block::GemmIdentityBlockSwizzle<3, 0>>;
} // namespace apxinf_attn_pv

extern "C" __global__ __aicore__ void action_attn_pv_quant(
    apxinf_attn_pv::Kernel::Params p)
{
    apxinf_attn_pv::Kernel op;
    op(p);
}

extern "C" int launch_action_attn_pv_quant(
    void* stream,
    void* probs, void* v,
    void* attnOut, void* codes, void* scales)
{
    if (stream == nullptr || probs == nullptr || v == nullptr ||
        attnOut == nullptr || codes == nullptr || scales == nullptr) {
        return 1;
    }
    using namespace apxinf_attn_pv;
    auto layoutA = MakeLayout<EA, LayoutTagA>(400u, 1001u);
    auto layoutB = MakeLayout<EB, LayoutTagB>(1001u, 256u);
    typename Kernel::Arguments args{
        GemmCoord{400u, 256u, 1001u},
        reinterpret_cast<uint8_t*>(probs), layoutA,
        reinterpret_cast<uint8_t*>(v), layoutB,
        reinterpret_cast<uint8_t*>(attnOut),
        reinterpret_cast<uint8_t*>(codes),
        reinterpret_cast<uint8_t*>(scales)};
    auto params = Kernel::ToUnderlyingArguments(args, nullptr);
    uint32_t taskNum = ::CeilDiv(400u, 32u);
    auto coreNum = platform_ascendc::PlatformAscendCManager::GetInstance()->GetCoreNumAic();
    uint32_t blockDim = taskNum < coreNum ? taskNum : coreNum;
    action_attn_pv_quant<<<blockDim, dynUBufSize, reinterpret_cast<aclrtStream>(stream)>>>(params);
    return 0;
}

// ─── Fully fused action MQA: QK GEMM + softmax + split-K PV GEMM + MX quant ─
namespace apxinf_pv_gm {
using Policy = Gemm::MmadPingpong<Arch::Ascend950, true, false, 1, false, 2, 2, 2, 2>;
using L1TileShape = Shape<Int<64>, Int<128>, Int<256>>;
using L0TileShape = Shape<Int<64>, Int<128>, Int<64>>;
using TileCopy = Gemm::Tile::PackedTileCopyTla<
    Arch::Ascend950, bfloat16_t, layout::RowMajor, bfloat16_t, layout::RowMajor,
    float, layout::RowMajor>;
using BlockMmad = Gemm::Block::BlockMmadTla<
    Policy, L1TileShape, L0TileShape, bfloat16_t, bfloat16_t, float, void, TileCopy>;
} // namespace apxinf_pv_gm

namespace apxinf_attn_fused {
using Kernel = ApxInf::Gemm::Kernel::ActionAttnFusedTla<
    apxinf_qk_softmax::Kernel::MatmulKernel,
    apxinf_pv_gm::BlockMmad,
    Gemm::Block::GemmIdentityBlockSwizzle<3, 0>>;
} // namespace apxinf_attn_fused

extern "C" __global__ __aicore__ void action_attn_fused(
    apxinf_attn_fused::Kernel::Params p)
{
    apxinf_attn_fused::Kernel op;
    op(p);
}

extern "C" int launch_action_attn_fused(
    void* stream,
    void* q, void* k, void* probs, void* v,
    void* attnOut, void* codes, void* scales, void* partial)
{
    if (stream == nullptr || q == nullptr || k == nullptr ||
        probs == nullptr || v == nullptr || codes == nullptr || scales == nullptr ||
        partial == nullptr) {
        return 1;
    }
    using namespace apxinf_attn_fused;
    typename Kernel::Arguments args{};
    args.q = reinterpret_cast<uint8_t*>(q);
    args.k = reinterpret_cast<uint8_t*>(k);
    args.probs = reinterpret_cast<uint8_t*>(probs);
    args.v = reinterpret_cast<uint8_t*>(v);
    args.attnOut = reinterpret_cast<uint8_t*>(attnOut);
    args.codes = reinterpret_cast<uint8_t*>(codes);
    args.scales = reinterpret_cast<uint8_t*>(scales);
    args.partial = reinterpret_cast<uint8_t*>(partial);
    auto params = Kernel::ToUnderlyingArguments(args, nullptr);
    auto coreNum = platform_ascendc::PlatformAscendCManager::GetInstance()->GetCoreNumAic();
    if (coreNum == 0u) coreNum = 1u;
    action_attn_fused<<<coreNum, dynUBufSize, reinterpret_cast<aclrtStream>(stream)>>>(params);
    return 0;
}

// ─── Fully fused action-expert layer (QKV+RoPE → MQA → output norm →
//     gate_up GeGLU → down norm) in one mixed AIC/AIV kernel ───────────────
//
// All five stages use the exact arithmetic and per-stage kernels already
// validated individually; fusing them only removes four kernel launches and
// their device-side setup/teardown cost.  Every stage boundary runs a full
// global AIV→AIC barrier plus an AIC→AIV release before the next stage reads
// the previous stage's GM outputs.
struct ActionLayerFusedParams {
    GM_ADDR inCodes;
    GM_ADDR inScales;
    GM_ADDR qkvB;
    GM_ADDR qkvBs;
    GM_ADDR qkvBias;
    GM_ADDR cos;
    GM_ADDR sin;
    GM_ADDR qOut;
    GM_ADDR kWrite;
    GM_ADDR vWrite;
    GM_ADDR kBase;
    GM_ADDR vBase;
    GM_ADDR probs;
    GM_ADDR partial;
    GM_ADDR attnCodes;
    GM_ADDR attnScales;
    GM_ADDR outputB;
    GM_ADDR outputBs;
    GM_ADDR attentionGate;
    GM_ADDR residual;
    GM_ADDR postGamma;
    GM_ADDR hidden1;
    GM_ADDR outCodes;
    GM_ADDR outScales;
    GM_ADDR gateupB;
    GM_ADDR gateupBs;
    GM_ADDR gateupBias;
    GM_ADDR gateupScratch;
    GM_ADDR gateupOutCodes;
    GM_ADDR gateupOutScales;
    GM_ADDR downB;
    GM_ADDR downBs;
    GM_ADDR mlpGate;
    GM_ADDR nextGamma;
    GM_ADDR hidden2;
    GM_ADDR downOutCodes;
    GM_ADDR downOutScales;
    GM_ADDR normOut;
    float eps;
};

__aicore__ inline void action_layer_boundary()
{
    constexpr uint8_t MODE = 4;
    constexpr uint16_t AIV_DONE = 10;
    if ASCEND_IS_AIC {
        AscendC::CrossCoreWaitFlag<MODE, PIPE_S>(AIV_DONE);
        AscendC::CrossCoreWaitFlag<MODE, PIPE_S>(AIV_DONE + 16);
    }
    if ASCEND_IS_AIV {
        Catlass::Arch::CrossCoreBarrier<0x0, PIPE_MTE3>();
        uint16_t subOff = AscendC::GetSubBlockIdx() == 1 ? 16 : 0;
        AscendC::CrossCoreSetFlag<MODE, PIPE_MTE3>(AIV_DONE + subOff);
    }
}

extern "C" __global__ __aicore__ void dit_action_layer_fused(
    ActionLayerFusedParams p)
{
    using EA = float4_e2m1x2_t;
    using EB = float4_e2m1x2_t;
    using ES = float8_e8m0_t;

    // Stage 1: QKV MX GEMM + bias + split + RoPE + Q pre-scale.
    {
        using Kernel = apxinf_named::ActionQkvMxSplitRopeKernel;
        typename Kernel::Params sp{};
        sp.problemShape = GemmCoord{50u, 2560u, 1024u};
        sp.ptrA = p.inCodes;
        sp.layoutA = MakeLayout<EA, layout::RowMajor>(50u, 1024u);
        sp.ptrB = p.qkvB;
        sp.layoutB = MakeLayout<EB, layout::ColumnMajor>(1024u, 2560u);
        sp.ptrMxScaleA = p.inScales;
        sp.layoutMxScaleA = MakeMxScaleLayout<ES, layout::RowMajor, false>(50u, 32u);
        sp.ptrMxScaleB = p.qkvBs;
        sp.layoutMxScaleB = MakeMxScaleLayout<ES, layout::ColumnMajor, true>(32u, 2560u);
        sp.ptrBias = p.qkvBias;
        sp.ptrCos = p.cos;
        sp.ptrSin = p.sin;
        sp.ptrQ = p.qOut;
        sp.ptrK = p.kWrite;
        sp.ptrV = p.vWrite;
        Kernel op;
        op(sp);
    }
    action_layer_boundary();

    // Stage 2: fused action MQA (QK GEMM + softmax + split-K PV + MX quant).
    {
        using Kernel = apxinf_attn_fused::Kernel;
        typename Kernel::Params sp{};
        sp.q = p.qOut;
        sp.k = p.kBase;
        sp.probs = p.probs;
        sp.v = p.vBase;
        sp.attnOut = nullptr;
        sp.codes = p.attnCodes;
        sp.scales = p.attnScales;
        sp.partial = p.partial;
        Kernel op;
        op(sp);
    }
    action_layer_boundary();

    // Stage 3: output projection MX GEMM + gate mul + residual add + RMSNorm
    // + MX quant (attention hidden -> mlp input activation).
    {
        using Kernel = apxinf_mx_norm::OProjKernel;
        typename Kernel::Params sp{};
        sp.problemShape = GemmCoord{50u, 1024u, 2048u};
        sp.ptrA = p.attnCodes;
        sp.layoutA = MakeLayout<EA, layout::RowMajor>(50u, 2048u);
        sp.ptrB = p.outputB;
        sp.layoutB = MakeLayout<EB, layout::ColumnMajor>(2048u, 1024u);
        sp.ptrMxScaleA = p.attnScales;
        sp.layoutMxScaleA = MakeMxScaleLayout<ES, layout::RowMajor, false>(50u, 64u);
        sp.ptrMxScaleB = p.outputBs;
        sp.layoutMxScaleB = MakeMxScaleLayout<ES, layout::ColumnMajor, true>(64u, 1024u);
        sp.ptrProj = p.hidden1;
        sp.ptrGate = p.attentionGate;
        sp.ptrResidual = p.residual;
        sp.ptrGamma = p.postGamma;
        sp.ptrHiddenOut = p.hidden1;
        sp.ptrCodes = p.outCodes;
        sp.ptrScales = p.outScales;
        sp.ptrNormOut = nullptr;
        sp.eps = p.eps;
        Kernel op;
        op(sp);
    }
    action_layer_boundary();

    // Stage 4: action gate_up MX GEMM + bias + GeGLU + MX quant.
    {
        using Kernel = apxinf_action_gateup_geglu::Kernel;
        typename Kernel::Params sp{};
        sp.problemShape = GemmCoord{50u, 8192u, 1024u};
        sp.ptrA = p.outCodes;
        sp.layoutA = MakeLayout<EA, layout::RowMajor>(50u, 1024u);
        sp.ptrB = p.gateupB;
        sp.layoutB = MakeLayout<EB, layout::ColumnMajor>(1024u, 8192u);
        sp.ptrMxScaleA = p.outScales;
        sp.layoutMxScaleA = MakeMxScaleLayout<ES, layout::RowMajor, false>(50u, 32u);
        sp.ptrMxScaleB = p.gateupBs;
        sp.layoutMxScaleB = MakeMxScaleLayout<ES, layout::ColumnMajor, true>(32u, 8192u);
        sp.ptrScratch = p.gateupScratch;
        sp.ptrBias = p.gateupBias;
        sp.ptrCodes = p.gateupOutCodes;
        sp.ptrScales = p.gateupOutScales;
        Kernel op;
        op(sp);
    }
    action_layer_boundary();

    // Stage 5: down MX GEMM + gate mul + residual add + RMSNorm + MX quant
    // (optional BF16 normalized output for the final layer).
    {
        using Kernel = apxinf_mx_norm::DownKernel;
        typename Kernel::Params sp{};
        sp.problemShape = GemmCoord{50u, 1024u, 4096u};
        sp.ptrA = p.gateupOutCodes;
        sp.layoutA = MakeLayout<EA, layout::RowMajor>(50u, 4096u);
        sp.ptrB = p.downB;
        sp.layoutB = MakeLayout<EB, layout::ColumnMajor>(4096u, 1024u);
        sp.ptrMxScaleA = p.gateupOutScales;
        sp.layoutMxScaleA = MakeMxScaleLayout<ES, layout::RowMajor, false>(50u, 128u);
        sp.ptrMxScaleB = p.downBs;
        sp.layoutMxScaleB = MakeMxScaleLayout<ES, layout::ColumnMajor, true>(128u, 1024u);
        sp.ptrProj = p.hidden2;
        sp.ptrGate = p.mlpGate;
        sp.ptrResidual = p.hidden1;
        sp.ptrGamma = p.nextGamma;
        sp.ptrHiddenOut = p.hidden2;
        sp.ptrCodes = p.downOutCodes;
        sp.ptrScales = p.downOutScales;
        sp.ptrNormOut = p.normOut;
        sp.eps = p.eps;
        Kernel op;
        op(sp);
    }
    AscendC::PipeBarrier<PIPE_ALL>();
}

extern "C" int launch_action_layer_fused(void* stream, const void* hostArgs)
{
    if (stream == nullptr || hostArgs == nullptr) {
        return 1;
    }
    auto const* a = reinterpret_cast<const ActionLayerFusedParams*>(hostArgs);
    if (a->inCodes == nullptr || a->inScales == nullptr || a->qkvB == nullptr ||
        a->qkvBs == nullptr || a->qkvBias == nullptr || a->cos == nullptr ||
        a->sin == nullptr || a->qOut == nullptr || a->kWrite == nullptr ||
        a->vWrite == nullptr || a->kBase == nullptr || a->vBase == nullptr ||
        a->probs == nullptr || a->partial == nullptr || a->attnCodes == nullptr ||
        a->attnScales == nullptr || a->outputB == nullptr || a->outputBs == nullptr ||
        a->attentionGate == nullptr || a->residual == nullptr || a->postGamma == nullptr ||
        a->hidden1 == nullptr || a->outCodes == nullptr || a->outScales == nullptr ||
        a->gateupB == nullptr || a->gateupBs == nullptr || a->gateupBias == nullptr ||
        a->gateupScratch == nullptr || a->gateupOutCodes == nullptr ||
        a->gateupOutScales == nullptr || a->downB == nullptr || a->downBs == nullptr ||
        a->mlpGate == nullptr || a->nextGamma == nullptr || a->hidden2 == nullptr ||
        a->downOutCodes == nullptr || a->downOutScales == nullptr) {
        return 1;
    }
    auto coreNum = platform_ascendc::PlatformAscendCManager::GetInstance()->GetCoreNumAic();
    if (coreNum == 0u) coreNum = 1u;
    dit_action_layer_fused<<<coreNum, dynUBufSize,
        reinterpret_cast<aclrtStream>(stream)>>>(*a);
    return 0;
}
