/*
 * Split-K BF16 GEMM for Ascend 950PR with an optional fused elementwise
 * multiply epilogue.  Derived from Catlass
 * gemm/kernel/multi_core_splitk_matmul_tla.hpp (CANN Open Software License
 * Agreement Version 1.0); adapted locally for the PI0.5 action expert:
 *  - optional bias (folded into the k==0 slice by the fixpipe epilogue),
 *  - optional `out = (A @ B + bias) * gate` multiply fused into the AIV
 *    split-K reduction so no separate Mul launch is needed.
 */

#ifndef APXINF_SPLITK_MATMUL_MUL_HPP
#define APXINF_SPLITK_MATMUL_MUL_HPP

#include <limits>
#include <type_traits>

#include "catlass/catlass.hpp"
#include "catlass/arch/resource.hpp"
#include "catlass/arch/cross_core_sync.hpp"
#include "catlass/layout/layout.hpp"
#include "catlass/gemm_coord.hpp"
#include "catlass/matrix_coord.hpp"
#include "tla/tensor.hpp"
#include "tla/layout.hpp"

using namespace Catlass;
using namespace tla;

namespace ApxInf::Gemm::Kernel {

// Reduction stage: sums `splitkFactor` float partial tiles and writes BF16.
// When a gate pointer is supplied the result is multiplied elementwise.
template <class ArchTag_, class ElementAccumulator_, class ElementOut_, uint32_t COMPUTE_LENGTH>
struct SplitkReduceAddMul {
    using ArchTag = ArchTag_;
    using ElementAccumulator = ElementAccumulator_;
    using ElementOut = ElementOut_;

    CATLASS_DEVICE
    SplitkReduceAddMul(Arch::Resource<ArchTag>& resource)
    {
        accumulatorBuffer = resource.ubBuf.template GetBufferByByte<ElementAccumulator>(0);
        outputBuffer = resource.ubBuf.template GetBufferByByte<ElementOut>(0);
        gateBuffer = resource.ubBuf.template GetBufferByByte<ElementOut>(
            COMPUTE_LENGTH * sizeof(ElementAccumulator));
        // Scratch layout used only by the fused residual+RMSNorm row path
        // (normN == 1024): gate[0,2K) residualIn[2K,4K) residualOut[4K,6K)
        // weightF[6K,10K) tmpF[10K,14K) sq[14K,14K+32) projF[14K+32,18K+32)
        // dstOut[18K+32,18K+32+2K) avoids overwriting the residual staging
        // buffer while its GM store may still be in flight.
        residualInBuffer = resource.ubBuf.template GetBufferByByte<ElementOut>(
            COMPUTE_LENGTH * sizeof(ElementAccumulator) + 2048);
        residualOutBuffer = resource.ubBuf.template GetBufferByByte<ElementOut>(
            COMPUTE_LENGTH * sizeof(ElementAccumulator) + 4096);
        weightFloatBuffer = resource.ubBuf.template GetBufferByByte<ElementAccumulator>(
            COMPUTE_LENGTH * sizeof(ElementAccumulator) + 6144);
        tmpFloatBuffer = resource.ubBuf.template GetBufferByByte<ElementAccumulator>(
            COMPUTE_LENGTH * sizeof(ElementAccumulator) + 10240);
        sqBuffer = resource.ubBuf.template GetBufferByByte<ElementAccumulator>(
            COMPUTE_LENGTH * sizeof(ElementAccumulator) + 14336);
        projFloatBuffer = resource.ubBuf.template GetBufferByByte<ElementAccumulator>(
            COMPUTE_LENGTH * sizeof(ElementAccumulator) + 14368);
        dstOutBuffer = resource.ubBuf.template GetBufferByByte<ElementOut>(
            COMPUTE_LENGTH * sizeof(ElementAccumulator) + 18464);
        eventId = 0;
    }

    CATLASS_DEVICE
    void operator()(
        AscendC::GlobalTensor<ElementOut> const& dst,
        AscendC::GlobalTensor<ElementAccumulator> const& src,
        AscendC::GlobalTensor<ElementOut> const& gate,
        AscendC::GlobalTensor<ElementOut> const& residual,
        AscendC::GlobalTensor<ElementOut> const& normWeight,
        AscendC::GlobalTensor<ElementOut> const& residualOut,
        uint64_t elementCount,
        uint32_t splitkFactor,
        bool useGate,
        uint32_t gateN = 0,
        uint32_t normN = 0,
        float eps = 0.0f)
    {
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(eventId);

        constexpr uint32_t ELE_NUM_ALIGN = BYTE_PER_BLK / sizeof(ElementOut);
        constexpr uint32_t ELE_PER_VECTOR_BLOCK = 256 / sizeof(ElementAccumulator);
        uint32_t aivNum = AscendC::GetBlockNum() * AscendC::GetSubBlockNum();
        uint32_t aivId = AscendC::GetBlockIdx();

        if (normN != 0) {
            ReduceRowsNorm(dst, src, gate, residual, normWeight, residualOut,
                           elementCount, splitkFactor, useGate, gateN, normN, eps,
                           aivNum, aivId);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(eventId);
            return;
        }

        uint64_t taskPerAiv =
            (elementCount / aivNum + ELE_PER_VECTOR_BLOCK - 1) / ELE_PER_VECTOR_BLOCK * ELE_PER_VECTOR_BLOCK;
        if (taskPerAiv == 0) {
            taskPerAiv = ELE_PER_VECTOR_BLOCK;
        }
        uint32_t taskPerAivMax = COMPUTE_LENGTH / splitkFactor / ELE_PER_VECTOR_BLOCK * ELE_PER_VECTOR_BLOCK;
        if (taskPerAiv > taskPerAivMax) {
            taskPerAiv = taskPerAivMax;
        }

        if (gateN != 0 && taskPerAiv > gateN) {
            taskPerAiv = gateN;
        }
        bool gateBroadcast = gateN != 0 && gateN % taskPerAiv == 0;
        uint32_t loops = (elementCount + taskPerAiv - 1) / taskPerAiv;
        for (uint32_t loopIdx = aivId; loopIdx < loops; loopIdx += aivNum) {
            uint32_t actualTileLen = static_cast<uint32_t>(taskPerAiv);
            if (loopIdx == loops - 1) {
                actualTileLen = static_cast<uint32_t>(elementCount - static_cast<uint64_t>(loopIdx) * taskPerAiv);
            }

            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(eventId);
            uint64_t srcOffset = static_cast<uint64_t>(loopIdx) * taskPerAiv;
            AscendC::DataCopyPadExtParams<ElementAccumulator> padParams(false, 0, 0, 0);
            AscendC::DataCopyExtParams dataCopyParams(
                splitkFactor, actualTileLen * sizeof(ElementAccumulator),
                (elementCount - actualTileLen) * sizeof(ElementAccumulator),
                (RoundUp(actualTileLen, ELE_NUM_ALIGN) - actualTileLen) * sizeof(ElementAccumulator) / BYTE_PER_BLK,
                0);
            AscendC::DataCopyPad(accumulatorBuffer, src[srcOffset], dataCopyParams, padParams);

            AscendC::DataCopyPadExtParams<ElementOut> gatePad(false, 0, 0, 0);
            AscendC::DataCopyExtParams gateCopy(1, actualTileLen * sizeof(ElementOut), 0, 0, 0);
            if (useGate) {
                uint64_t gateOffset = gateBroadcast ? (srcOffset % gateN) : srcOffset;
                AscendC::DataCopyPad(gateBuffer, gate[gateOffset], gateCopy, gatePad);
            }

            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(eventId);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(eventId);

            for (uint32_t sliceIdx = 1; sliceIdx < splitkFactor; ++sliceIdx) {
                uint64_t offset = RoundUp(actualTileLen, ELE_NUM_ALIGN) * sliceIdx;
                AscendC::Add(
                    accumulatorBuffer, accumulatorBuffer, accumulatorBuffer[offset], actualTileLen);
                AscendC::PipeBarrier<PIPE_V>();
            }

            if constexpr (!std::is_same_v<ElementAccumulator, ElementOut>) {
                AscendC::Cast(
                    outputBuffer, accumulatorBuffer, AscendC::RoundMode::CAST_RINT, actualTileLen);
                AscendC::PipeBarrier<PIPE_V>();
            }

            if (useGate) {
                AscendC::Mul(outputBuffer, outputBuffer, gateBuffer, actualTileLen);
                AscendC::PipeBarrier<PIPE_V>();
            }

            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(eventId);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(eventId);

            uint64_t dstOffset = static_cast<uint64_t>(loopIdx) * taskPerAiv;
            AscendC::DataCopyExtParams outCopy(1, actualTileLen * sizeof(ElementOut), 0, 0, 0);
            AscendC::DataCopyPad(dst[dstOffset], outputBuffer, outCopy);

            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(eventId);
        }

        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(eventId);
    }

private:
    // Row-aligned split-K reduction that also materialises `projection + gate`,
    // adds the residual, writes the BF16 residual sum back in place, and
    // produces the RMS-normalised BF16 row.  Matches the semantics of the
    // standalone add_rmsnorm_1024 kernel (norm statistics use the exact FP32
    // sum of the BF16 projection and BF16 residual).
    CATLASS_DEVICE
    void ReduceRowsNorm(
        AscendC::GlobalTensor<ElementOut> const& dst,
        AscendC::GlobalTensor<ElementAccumulator> const& src,
        AscendC::GlobalTensor<ElementOut> const& gate,
        AscendC::GlobalTensor<ElementOut> const& residual,
        AscendC::GlobalTensor<ElementOut> const& normWeight,
        AscendC::GlobalTensor<ElementOut> const& residualOut,
        uint64_t elementCount,
        uint32_t splitkFactor,
        bool useGate,
        uint32_t gateN,
        uint32_t normN,
        float eps,
        uint32_t aivNum,
        uint32_t aivId)
    {
        constexpr uint32_t ELE_NUM_ALIGN = BYTE_PER_BLK / sizeof(ElementAccumulator);
        uint32_t rowBytes = normN * sizeof(ElementOut);
        uint64_t rows = elementCount / normN;
        bool gateBroadcast = useGate && gateN == normN;

        AscendC::DataCopyPadExtParams<ElementOut> padParams(false, 0, 0, 0);
        AscendC::DataCopyExtParams weightCopy(1, rowBytes, 0, 0, 0);
        AscendC::DataCopyPad(residualOutBuffer, normWeight[0], weightCopy, padParams);
        if (gateBroadcast) {
            AscendC::DataCopyPad(gateBuffer, gate[0], weightCopy, padParams);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(eventId);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(eventId);
        AscendC::Cast(weightFloatBuffer, residualOutBuffer, AscendC::RoundMode::CAST_NONE, normN);
        if (gateBroadcast) {
            AscendC::Cast(tmpFloatBuffer, gateBuffer, AscendC::RoundMode::CAST_NONE, normN);
        }

        for (uint64_t rowIdx = aivId; rowIdx < rows; rowIdx += aivNum) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(eventId);
            uint64_t rowOffset = rowIdx * normN;

            AscendC::DataCopyPadExtParams<ElementAccumulator> accPad(false, 0, 0, 0);
            AscendC::DataCopyExtParams accCopy(
                splitkFactor, normN * sizeof(ElementAccumulator),
                (elementCount - normN) * sizeof(ElementAccumulator), 0, 0);
            AscendC::DataCopyPad(accumulatorBuffer, src[rowOffset], accCopy, accPad);

            AscendC::DataCopyPad(residualInBuffer, residual[rowOffset], weightCopy, padParams);
            if (useGate && !gateBroadcast) {
                AscendC::DataCopyPad(gateBuffer, gate[rowOffset], weightCopy, padParams);
            }

            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(eventId);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(eventId);

            for (uint32_t sliceIdx = 1; sliceIdx < splitkFactor; ++sliceIdx) {
                uint64_t offset = RoundUp(normN, ELE_NUM_ALIGN) * sliceIdx;
                AscendC::Add(accumulatorBuffer, accumulatorBuffer,
                             accumulatorBuffer[offset], normN);
                AscendC::PipeBarrier<PIPE_V>();
            }

            // Round the GEMM projection to BF16 then apply the gate, matching
            // the standalone gemm_mul output.
            AscendC::Cast(outputBuffer, accumulatorBuffer, AscendC::RoundMode::CAST_RINT, normN);
            AscendC::PipeBarrier<PIPE_V>();
            if (useGate) {
                if (gateBroadcast) {
                    AscendC::Mul(outputBuffer, outputBuffer, gateBuffer, normN);
                } else {
                    AscendC::Mul(outputBuffer, outputBuffer, gateBuffer, normN);
                }
                AscendC::PipeBarrier<PIPE_V>();
            }

            AscendC::Cast(projFloatBuffer, outputBuffer, AscendC::RoundMode::CAST_NONE, normN);
            AscendC::Cast(tmpFloatBuffer, residualInBuffer, AscendC::RoundMode::CAST_NONE, normN);
            AscendC::Add(projFloatBuffer, projFloatBuffer, tmpFloatBuffer, normN);

            // BF16 residual sum, written back to x2 in place.
            AscendC::Cast(residualOutBuffer, projFloatBuffer, AscendC::RoundMode::CAST_RINT, normN);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(eventId);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(eventId);
            AscendC::DataCopyPad(residualOut[rowOffset], residualOutBuffer, weightCopy);

            AscendC::Mul(tmpFloatBuffer, projFloatBuffer, projFloatBuffer, normN);
            AscendC::ReduceSum(sqBuffer, tmpFloatBuffer, tmpFloatBuffer, normN);
            AscendC::SetFlag<AscendC::HardEvent::V_S>(5);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(5);
            float inv = 1.0f / sqrt(sqBuffer.GetValue(0) / normN + eps);
            AscendC::SetFlag<AscendC::HardEvent::S_V>(6);
            AscendC::WaitFlag<AscendC::HardEvent::S_V>(6);
            AscendC::Muls(projFloatBuffer, projFloatBuffer, inv, normN);
            AscendC::Mul(projFloatBuffer, projFloatBuffer, weightFloatBuffer, normN);
            AscendC::Cast(dstOutBuffer, projFloatBuffer, AscendC::RoundMode::CAST_RINT, normN);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(eventId);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(eventId);
            AscendC::DataCopyPad(dst[rowOffset], dstOutBuffer, weightCopy);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(eventId);
        }
    }

    AscendC::LocalTensor<ElementAccumulator> accumulatorBuffer;
    AscendC::LocalTensor<ElementOut> outputBuffer;
    AscendC::LocalTensor<ElementOut> gateBuffer;
    AscendC::LocalTensor<ElementOut> residualInBuffer;
    AscendC::LocalTensor<ElementOut> residualOutBuffer;
    AscendC::LocalTensor<ElementAccumulator> weightFloatBuffer;
    AscendC::LocalTensor<ElementAccumulator> tmpFloatBuffer;
    AscendC::LocalTensor<ElementAccumulator> sqBuffer;
    AscendC::LocalTensor<ElementAccumulator> projFloatBuffer;
    AscendC::LocalTensor<ElementOut> dstOutBuffer;
    AscendC::TEventID eventId;
};

template <class BlockMmad_, class BlockScheduler_>
class SplitkMatmulMul {
public:
    using BlockMmad = BlockMmad_;
    using ArchTag = typename BlockMmad::ArchTag;
    using L1TileShape = typename BlockMmad::L1TileShape;
    using ElementA = typename BlockMmad::ElementA;
    using ElementB = typename BlockMmad::ElementB;
    using LayoutA = typename BlockMmad::LayoutA;
    using LayoutB = typename BlockMmad::LayoutB;
    using ElementC = typename BlockMmad::ElementC;
    using LayoutC = typename BlockMmad::LayoutC;
    using ElementAccumulator = typename BlockMmad::ElementAccumulator;
    using ElementBias = typename BlockMmad::ElementBias;
    using BlockScheduler = BlockScheduler_;

    static constexpr uint32_t computeLength = 128 * 1024 / sizeof(ElementAccumulator);
    using ReduceAdd = SplitkReduceAddMul<ArchTag, ElementAccumulator, ElementC, computeLength>;

    static constexpr uint32_t L1_TILE_M = tla::get<0>(L1TileShape{});
    static constexpr uint32_t L1_TILE_N = tla::get<1>(L1TileShape{});
    static constexpr uint32_t L1_TILE_K = tla::get<2>(L1TileShape{});

    struct Params {
        GemmCoord problemShape;
        GM_ADDR ptrA;
        LayoutA layoutA;
        GM_ADDR ptrB;
        LayoutB layoutB;
        GM_ADDR ptrC;
        LayoutC layoutC;
        GM_ADDR ptrWorkspace;
        uint32_t splitkFactor = 1;
        GM_ADDR ptrBias = nullptr;
        GM_ADDR ptrGate = nullptr;
        uint32_t gateN = 0;
        GM_ADDR ptrResidual = nullptr;
        GM_ADDR ptrNormWeight = nullptr;
        uint32_t normN = 0;
        float normEps = 0.0f;

        CATLASS_HOST_DEVICE
        Params() {}

        CATLASS_HOST_DEVICE
        Params(
            GemmCoord const& problemShape_, GM_ADDR ptrA_, LayoutA layoutA_, GM_ADDR ptrB_,
            LayoutB layoutB_, GM_ADDR ptrC_, LayoutC layoutC_, GM_ADDR ptrWorkspace_,
            uint32_t splitkFactor_, GM_ADDR ptrBias_ = nullptr, GM_ADDR ptrGate_ = nullptr,
            uint32_t gateN_ = 0, GM_ADDR ptrResidual_ = nullptr,
            GM_ADDR ptrNormWeight_ = nullptr, uint32_t normN_ = 0,
            float normEps_ = 0.0f)
            : problemShape(problemShape_), ptrA(ptrA_), layoutA(layoutA_), ptrB(ptrB_),
              layoutB(layoutB_), ptrC(ptrC_), layoutC(layoutC_), ptrWorkspace(ptrWorkspace_),
              splitkFactor(splitkFactor_), ptrBias(ptrBias_), ptrGate(ptrGate_), gateN(gateN_),
              ptrResidual(ptrResidual_), ptrNormWeight(ptrNormWeight_), normN(normN_),
              normEps(normEps_)
        {}
    };

    struct Arguments {
        GemmCoord problemShape;
        GM_ADDR ptrA;
        LayoutA layoutA;
        GM_ADDR ptrB;
        LayoutB layoutB;
        GM_ADDR ptrC;
        LayoutC layoutC;
        uint32_t aicCoreNum;
        GM_ADDR ptrBias{nullptr};
        GM_ADDR ptrGate{nullptr};
        uint32_t gateN{0};
        GM_ADDR ptrResidual{nullptr};
        GM_ADDR ptrNormWeight{nullptr};
        uint32_t normN{0};
        float normEps{0.0f};
    };

    static uint32_t GetSplitkFactor(uint32_t m, uint32_t n, uint32_t k, uint32_t aicCoreNum)
    {
        uint32_t blockNum = CeilDiv(m, L1_TILE_M) * CeilDiv(n, L1_TILE_N);
        uint32_t kTileNum = CeilDiv(k, L1_TILE_K);
        uint32_t splitkFactor = aicCoreNum / blockNum;
        if (splitkFactor < 2) {
            splitkFactor = 2;
        }
        uint32_t cap = splitkFactor < kTileNum ? splitkFactor : kTileNum;
        if (cap < 2) {
            return cap;
        }
        // Choose the factor with the shortest K-slice critical path
        // (ceil(kTileNum / d)); ties go to factors that divide kTileNum
        // evenly (balanced slices, less FP32 partial-reduce traffic).
        // 32 AIC cores, 8 N tiles, 16 K tiles: still picks 4 (path 4,
        // even), and K = 2048 keeps 4, so the 32-core binary is
        // unchanged.  28 AIC cores (cap 3) now picks 3 -- slices of
        // 6/5/5 K tiles, 24 of 28 cores busy -- instead of the old
        // even-divisor fallback 2, which left 12 of 28 cores idle and
        // doubled the per-slice critical path.
        uint32_t best = 2;
        for (uint32_t d = 2; d <= cap; ++d) {
            uint32_t pathBest = CeilDiv(kTileNum, best);
            uint32_t pathD = CeilDiv(kTileNum, d);
            if (pathD < pathBest || (pathD == pathBest && kTileNum % d == 0 && kTileNum % best != 0)) {
                best = d;
            }
        }
        return best;
    }

    static bool CanImplement(const Arguments& args)
    {
        return args.problemShape.m() != 0 && args.problemShape.n() != 0 &&
               args.problemShape.k() != 0 && args.aicCoreNum != 0;
    }

    static size_t GetWorkspaceSize(const Arguments& args)
    {
        uint32_t splitkFactor = GetSplitkFactor(
            args.problemShape.m(), args.problemShape.n(), args.problemShape.k(), args.aicCoreNum);
        size_t minSpaceSize = 2 * 1024 * 1024;
        size_t workspaceSize =
            static_cast<size_t>(args.problemShape.m()) * args.problemShape.n() *
            sizeof(ElementAccumulator) * splitkFactor;
        return minSpaceSize > workspaceSize ? minSpaceSize : workspaceSize;
    }

    static Params ToUnderlyingArguments(const Arguments& args, uint8_t* workspace)
    {
        uint32_t splitkFactor = GetSplitkFactor(
            args.problemShape.m(), args.problemShape.n(), args.problemShape.k(), args.aicCoreNum);
        return Params{args.problemShape, args.ptrA, args.layoutA, args.ptrB, args.layoutB,
                      args.ptrC, args.layoutC, workspace, splitkFactor, args.ptrBias,
                      args.ptrGate, args.gateN, args.ptrResidual, args.ptrNormWeight,
                      args.normN, args.normEps};
    }

    CATLASS_DEVICE
    SplitkMatmulMul() {}

    template <int32_t CORE_TYPE = g_coreType>
    CATLASS_DEVICE void operator()(Params const& params);

    template <>
    CATLASS_DEVICE void operator()<AscendC::AIC>(Params const& params)
    {
        BlockScheduler matmulBlockScheduler(
            params.problemShape, GemmCoord(L1_TILE_M, L1_TILE_N, L1_TILE_K), params.splitkFactor);
        uint32_t coreLoops = matmulBlockScheduler.GetCoreLoops();

        BlockMmad blockMmad(resource);

        AscendC::GlobalTensor<ElementA> gmA;
        gmA.SetGlobalBuffer((__gm__ ElementA*)params.ptrA);
        AscendC::GlobalTensor<ElementB> gmB;
        gmB.SetGlobalBuffer((__gm__ ElementB*)params.ptrB);
        AscendC::GlobalTensor<ElementAccumulator> gmW;
        gmW.SetGlobalBuffer((__gm__ ElementAccumulator*)params.ptrWorkspace);

        using GlobalTensorBiasType = std::conditional_t<std::is_void_v<ElementBias>, uint8_t, ElementBias>;
        AscendC::GlobalTensor<GlobalTensorBiasType> gmBias;
        if constexpr (!std::is_void_v<ElementBias>) {
            gmBias.SetGlobalBuffer((__gm__ ElementBias*)params.ptrBias);
        }

        if (CeilDiv(params.problemShape.m(), L1_TILE_M) == 1) {
            gmB.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        }
        if (CeilDiv(params.problemShape.n(), L1_TILE_N) == 1) {
            gmA.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        }

        auto layoutC =
            tla::MakeLayout<ElementAccumulator, layout::RowMajor>(params.problemShape.m(), params.problemShape.n());
        auto layoutBias = tla::MakeLayout(params.problemShape.n());

        auto tensorA = tla::MakeTensor(gmA, params.layoutA, Arch::PositionGM{});
        auto tensorB = tla::MakeTensor(gmB, params.layoutB, Arch::PositionGM{});
        auto tensorBias = tla::MakeTensor(gmBias, layoutBias, Arch::PositionGM{});

        size_t lenC = static_cast<size_t>(params.problemShape.m()) * params.problemShape.n();

        for (uint32_t loopIdx = AscendC::GetBlockIdx(); loopIdx < coreLoops; loopIdx += AscendC::GetBlockNum()) {
            GemmCoord blockCoord = matmulBlockScheduler.GetBlockCoord(loopIdx);
            GemmCoord actualBlockShape =
                matmulBlockScheduler.GetActualBlockShape(blockCoord, matmulBlockScheduler.GetSplitkSliceIdx(loopIdx));

            auto tensorBlockA = GetTile(
                tensorA, tla::MakeCoord(blockCoord.m() * L1_TILE_M, blockCoord.k() * L1_TILE_K),
                tla::MakeShape(actualBlockShape.m(), actualBlockShape.k()));
            auto tensorBlockB = GetTile(
                tensorB, tla::MakeCoord(blockCoord.k() * L1_TILE_K, blockCoord.n() * L1_TILE_N),
                tla::MakeShape(actualBlockShape.k(), actualBlockShape.n()));

            auto tensorC = tla::MakeTensor(
                gmW[lenC * matmulBlockScheduler.GetSplitkSliceIdx(loopIdx)], layoutC, Arch::PositionGM{});
            auto tensorBlockC = GetTile(
                tensorC, tla::MakeCoord(blockCoord.m() * L1_TILE_M, blockCoord.n() * L1_TILE_N),
                tla::MakeShape(actualBlockShape.m(), actualBlockShape.n()));

            if constexpr (std::is_void_v<ElementBias>) {
                blockMmad(tensorBlockA, tensorBlockB, tensorBlockC, actualBlockShape);
            } else {
                if (blockCoord.k() == 0) {
                    auto tensorBlockBias = GetTile(
                        tensorBias, tla::MakeCoord(blockCoord.n() * L1_TILE_N), tla::MakeShape(actualBlockShape.n()));
                    blockMmad(tensorBlockA, tensorBlockB, tensorBlockC, actualBlockShape, tensorBlockBias);
                } else {
                    blockMmad(tensorBlockA, tensorBlockB, tensorBlockC, actualBlockShape);
                }
            }
        }

        Catlass::Arch::CrossCoreSetFlag<0x2, PIPE_FIX>(flagAicFinish);
        AscendC::PipeBarrier<PIPE_ALL>();
    }

    template <>
    CATLASS_DEVICE void operator()<AscendC::AIV>(Params const& params)
    {
        Catlass::Arch::CrossCoreWaitFlag<0x2, PIPE_MTE2>(flagAicFinish);
        Catlass::Arch::CrossCoreBarrier<0x0, PIPE_MTE2>();

        AscendC::GlobalTensor<ElementC> gmC;
        AscendC::GlobalTensor<ElementAccumulator> gmWorkspace;
        AscendC::GlobalTensor<ElementC> gmGate;
        AscendC::GlobalTensor<ElementC> gmResidual;
        AscendC::GlobalTensor<ElementC> gmNormWeight;
        AscendC::GlobalTensor<ElementC> gmResidualOut;
        gmC.SetGlobalBuffer(reinterpret_cast<__gm__ ElementC*>(params.ptrC));
        gmWorkspace.SetGlobalBuffer(reinterpret_cast<__gm__ ElementAccumulator*>(params.ptrWorkspace));
        bool useGate = params.ptrGate != nullptr;
        if (useGate) {
            gmGate.SetGlobalBuffer(reinterpret_cast<__gm__ ElementC*>(params.ptrGate));
        }
        bool useNorm = params.normN != 0;
        if (useNorm) {
            gmResidual.SetGlobalBuffer(reinterpret_cast<__gm__ ElementC*>(params.ptrResidual));
            gmNormWeight.SetGlobalBuffer(reinterpret_cast<__gm__ ElementC*>(params.ptrNormWeight));
            gmResidualOut.SetGlobalBuffer(reinterpret_cast<__gm__ ElementC*>(params.ptrResidual));
        }
        ReduceAdd reduceAdd(resource);
        reduceAdd(
            gmC, gmWorkspace, gmGate, gmResidual, gmNormWeight, gmResidualOut,
            static_cast<uint64_t>(params.problemShape.m()) * static_cast<uint64_t>(params.problemShape.n()),
            params.splitkFactor, useGate, params.gateN, params.normN, params.normEps);

        AscendC::PipeBarrier<PIPE_ALL>();
    }

private:
    static constexpr Arch::FlagID FLAG_AIC_FINISH = 0;
    Arch::CrossCoreFlag flagAicFinish{FLAG_AIC_FINISH};
    Arch::Resource<ArchTag> resource;
};

} // namespace ApxInf::Gemm::Kernel

#endif
