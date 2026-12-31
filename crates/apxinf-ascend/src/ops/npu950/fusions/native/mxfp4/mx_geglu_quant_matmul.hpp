// Fused MXFP4 W4A4 gate/up GEMM + GeGLU + activation MX quant for PI0.5.
// Cube computes act and gate halves of the gate_up projection into UB;
// AIV applies GeGLU (act * gelu(gate)) and writes packed E2M1 codes +
// E8M0 scales directly for the down projection, avoiding the [M,2N] BF16
// intermediate and all standalone GeGLU / DynamicMxQuant launches.
#ifndef APXINF_MX_GEGLU_QUANT_MATMUL_HPP
#define APXINF_MX_GEGLU_QUANT_MATMUL_HPP

#include "catlass/catlass.hpp"
#include "catlass/arch/resource.hpp"
#include "catlass/coord.hpp"
#include "catlass/gemm_coord.hpp"
#include "catlass/matrix_coord.hpp"
#include "catlass/epilogue/block/block_epilogue.hpp"
#include "catlass/gemm/block/block_mmad.hpp"
#include "catlass/gemm/block/block_swizzle.hpp"
#include "catlass/gemm/dispatch_policy.hpp"
#include "catlass/gemm/gemm_type.hpp"
#include "catlass/layout/layout.hpp"
#include "tla/layout.hpp"
#include "tla/tensor.hpp"
#include "kernel_operator.h"
#include "mx_quant_regbase.h"

using namespace Catlass;
using namespace tla;

namespace ApxInf::Epilogue {

using Catlass::BYTE_PER_C0;
using Catlass::BYTE_PER_VECTOR_FRACTAL;

// AIV epilogue: UB holds act (ping) and gate (pong) as float [mVec, N];
// writes E2M1 codes [mVec, N/2] and E8M0 scales [mVec, N/32] to GM.
template <class ArchTag_, class ActType_, class GateType_, class GluResType_,
          class QuantOutType_, class QuantScaleType_, bool HAS_BIAS_ = false,
          uint32_t TILE_M_ = 128, uint32_t TILE_N_ = 256, uint32_t UB_STAGES_ = 2,
          bool ALIAS_ = false>
struct BlockEpilogueMxGeGluQuant {
    static constexpr bool HAS_BIAS = HAS_BIAS_;
    using ArchTag = ArchTag_;
    using ActType = ActType_;
    using GateType = GateType_;
    using GluResType = GluResType_;
    using QuantOutType = QuantOutType_;
    using QuantScaleType = QuantScaleType_;
    static constexpr uint32_t MX_BLOCK_SIZE = 32;
    static constexpr uint32_t UB_ALIGN_SIZE = 32;
    static constexpr uint32_t UB_SUB_BANK_NUM = 2;
    static constexpr uint32_t UB_TWO_BANK_ELEMS_B32 = 128;
    static constexpr int64_t PER_BLOCK_SIZE = 128LL;
    static constexpr uint32_t PAD_N = TILE_N_;
    static constexpr uint32_t ELEMS_SLOT = (TILE_M_ / 2) * TILE_N_;
    static constexpr uint32_t TOTAL_RES_BYTES =
        ELEMS_SLOT * UB_STAGES_ * UB_SUB_BANK_NUM * sizeof(ActType);
    static constexpr uint32_t TMP_CHUNK_FLOATS =
        (((ArchTag_::UB_SIZE > TOTAL_RES_BYTES + 256 ? ArchTag_::UB_SIZE - TOTAL_RES_BYTES - 256 : 0)
          / sizeof(float)) / 64u) * 64u;

    struct Arguments {
        GM_ADDR quantOutGmAddr{nullptr};
        GM_ADDR quantScaleGmAddr{nullptr};
        uint32_t baseM{0};
        uint32_t baseN{0};   // GeGLU output cols (N_half of gate_up)
        uint32_t baseK{0};
        GM_ADDR biasGmAddr{nullptr};
    };
    using Params = Arguments;

    CATLASS_DEVICE BlockEpilogueMxGeGluQuant() {}
    CATLASS_DEVICE ~BlockEpilogueMxGeGluQuant() {}

    CATLASS_DEVICE void Init(const Params* params)
    {
        params_ = params;
        subBlockIdx_ = AscendC::GetSubBlockIdx();
        constexpr uint32_t elems = ELEMS_SLOT;
        constexpr uint32_t scaleElems = elems / MX_BLOCK_SIZE;
        uint32_t mmResSize = TOTAL_RES_BYTES;
        uint32_t offset = mmResSize;
        if constexpr (ALIAS_) {
            static_assert(!HAS_BIAS, "ALIAS path only supports bias-free epilogue");
            tmpChunkUb_ = AscendC::LocalTensor<float>(
                AscendC::TPosition::VECCALC, mmResSize, TMP_CHUNK_FLOATS);
        } else {
            quantOutputUb_ = AscendC::LocalTensor<int8_t>(
                AscendC::TPosition::VECCALC, offset, elems);
            offset += elems;
            quantScaleOutputUb_ = AscendC::LocalTensor<uint8_t>(
                AscendC::TPosition::VECCALC, offset, 1024);
            offset += 1024;
            gluResUb_ = AscendC::LocalTensor<GluResType>(
                AscendC::TPosition::VECCALC, offset, elems);
            offset += elems * sizeof(GluResType);
            maxExpUb_ = AscendC::LocalTensor<uint16_t>(
                AscendC::TPosition::VECCALC, offset, scaleElems);
            offset += scaleElems * sizeof(uint16_t);
            halfScaleUb_ = AscendC::LocalTensor<uint16_t>(
                AscendC::TPosition::VECCALC, offset, scaleElems);
            offset += scaleElems * sizeof(uint16_t);
            constexpr uint32_t scaleBlockBytes = (TILE_M_ / 2 + 1) * UB_ALIGN_SIZE;
            quantScaleBlockOutputUb_ = AscendC::LocalTensor<uint8_t>(
                AscendC::TPosition::VECCALC, offset, scaleBlockBytes);
            offset += scaleBlockBytes;
            if constexpr (HAS_BIAS) {
                biasActUb_ = AscendC::LocalTensor<float>(
                    AscendC::TPosition::VECCALC, offset, 256);
                offset += 256 * sizeof(float);
                biasGateUb_ = AscendC::LocalTensor<float>(
                    AscendC::TPosition::VECCALC, offset, 256);
                offset += 256 * sizeof(float);
                tmpBfUb_ = AscendC::LocalTensor<bfloat16_t>(
                    AscendC::TPosition::VECCALC, offset, elems);
                offset += elems * sizeof(bfloat16_t);
            }
            AscendC::Duplicate(gluResUb_.template ReinterpretCast<uint16_t>(),
                               static_cast<uint16_t>(0), elems);
        }
        AscendC::PipeBarrier<PIPE_ALL>();
    }

    template <class TensorUbPing, class TensorUbPong>
    CATLASS_DEVICE void operator()(
        const Catlass::GemmCoord& resShape, int64_t totalMOffset,
        const Catlass::GemmCoord& blockCoord,
        const TensorUbPing& mmResPing, const TensorUbPong& mmResPong,
        uint32_t l1TileM, uint32_t l1TileN)
    {
        uint32_t singleM = resShape.m();
        uint32_t singleN = resShape.n();
        uint32_t halfSingleM = ::CeilDiv(singleM, AscendC::GetTaskRation());
        uint32_t singleMInVec = subBlockIdx_ == 1 ? singleM - halfSingleM : halfSingleM;
        if (singleMInVec == 0) {
            return;
        }
        uint32_t mOffset = subBlockIdx_ * halfSingleM;
        if constexpr (ALIAS_) {
            // Fast legacy count-form GeGLU over the two result buffers.  The
            // gate result buffer is reused after GeGLU for the quant outputs
            // (codes at offset 0, then maxExp/halfScale/scale/scaleBlock).
            auto actLt = mmResPing;
            auto gateLt = mmResPong;
            auto dstLt = actLt.template ReinterpretCast<bfloat16_t>();
            uint32_t totalElems = singleMInVec * PAD_N;
            constexpr uint32_t CH = TMP_CHUNK_FLOATS;
            for (uint32_t off = 0; off < totalElems; off += CH) {
                uint32_t n = (totalElems - off < CH) ? (totalElems - off) : CH;
                AscendC::Mul(tmpChunkUb_, gateLt[off], gateLt[off], n);
                AscendC::Mul(tmpChunkUb_, tmpChunkUb_, gateLt[off], n);
                AscendC::Muls(tmpChunkUb_, tmpChunkUb_, 0.044715f, n);
                AscendC::Add(tmpChunkUb_, tmpChunkUb_, gateLt[off], n);
                AscendC::Muls(tmpChunkUb_, tmpChunkUb_, -1.5957691216057308f, n);
                AscendC::Exp(tmpChunkUb_, tmpChunkUb_, n);
                AscendC::Adds(tmpChunkUb_, tmpChunkUb_, 1.0f, n);
                AscendC::Mul(actLt[off], actLt[off], gateLt[off], n);
                AscendC::Div(actLt[off], actLt[off], tmpChunkUb_, n);
                AscendC::Cast(dstLt[off], actLt[off], AscendC::RoundMode::CAST_RINT, n);
            }
            AscendC::PipeBarrier<PIPE_V>();

            __ubuf__ bfloat16_t* gluRes = reinterpret_cast<__ubuf__ bfloat16_t*>(mmResPing.GetPhyAddr());
            __ubuf__ uint8_t* gateBytes = reinterpret_cast<__ubuf__ uint8_t*>(mmResPong.GetPhyAddr());
            constexpr uint32_t align32 = 32;
            uint32_t maxExpOff = ((ELEMS_SLOT / 2 + align32 - 1) / align32) * align32;
            uint32_t marginBytes = ((ELEMS_SLOT / 16) + align32 - 1) / align32 * align32;
            uint32_t halfOff = maxExpOff + marginBytes;
            uint32_t scaleOff = halfOff + marginBytes;
            uint32_t blockOff = scaleOff + 1024;
            __ubuf__ uint16_t* maxExp = reinterpret_cast<__ubuf__ uint16_t*>(gateBytes + maxExpOff);
            __ubuf__ uint16_t* halfScale = reinterpret_cast<__ubuf__ uint16_t*>(gateBytes + halfOff);
            __ubuf__ uint8_t* quantScale = gateBytes + scaleOff;
            __ubuf__ uint8_t* quantOut = gateBytes;
            ApxMxQuant::MxQuantRowBF16(
                gluRes, totalElems, maxExp, halfScale, quantScale, quantOut);
            AscendC::PipeBarrier<PIPE_V>();
            uint32_t blockScaleN = singleN / MX_BLOCK_SIZE;
            uint32_t rowScaleStride = PAD_N / MX_BLOCK_SIZE;
            TransMxScaleLayout(quantScale, gateBytes + blockOff,
                               static_cast<uint16_t>(singleMInVec), blockScaleN, rowScaleStride);
            uint32_t baseN = params_->baseN;
            int64_t codeOffset =
                (static_cast<int64_t>(blockCoord.m()) * l1TileM + mOffset) *
                    static_cast<int64_t>(baseN / 2) +
                static_cast<int64_t>(blockCoord.n()) * (l1TileN / 2);
            int64_t scaleOffset =
                (static_cast<int64_t>(blockCoord.m()) * l1TileM + mOffset) *
                    static_cast<int64_t>(baseN / 32) +
                static_cast<int64_t>(blockCoord.n()) * (l1TileN / 32);
            uint32_t codeBytes = singleN / 2;
            uint32_t codeSrcGapBlocks = (PAD_N / 2 - codeBytes) / 32;
            uint32_t codeDstGap = (baseN - singleN) / 2;
            uint32_t scaleDstGap = (baseN - singleN) / 32;
            AscendC::GlobalTensor<int8_t> gmQ;
            AscendC::GlobalTensor<uint8_t> gmQS;
            gmQ.SetGlobalBuffer((__gm__ int8_t*)params_->quantOutGmAddr);
            gmQS.SetGlobalBuffer((__gm__ uint8_t*)params_->quantScaleGmAddr);
            auto gateBytesLt = gateLt.template ReinterpretCast<uint8_t>();
            auto gateCodeLt = gateLt.template ReinterpretCast<int8_t>();
            auto scaleBlockLt = gateBytesLt[blockOff];
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
            AscendC::DataCopyPad(gmQ[codeOffset], gateCodeLt,
                                 AscendC::DataCopyExtParams{
                                     static_cast<uint16_t>(singleMInVec), codeBytes,
                                     static_cast<int64_t>(codeSrcGapBlocks),
                                     static_cast<int64_t>(codeDstGap), 0});
            AscendC::DataCopyPad(gmQS[scaleOffset], scaleBlockLt,
                                 AscendC::DataCopyExtParams{
                                     static_cast<uint16_t>(singleMInVec), blockScaleN, 0,
                                     static_cast<int64_t>(scaleDstGap), 0});
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(0);
            return;
        }
        __ubuf__ float* actData = reinterpret_cast<__ubuf__ float*>(mmResPing.GetPhyAddr());
        __ubuf__ float* gateData = reinterpret_cast<__ubuf__ float*>(mmResPong.GetPhyAddr());
        __ubuf__ bfloat16_t* gluRes;
        __ubuf__ uint8_t* quantOut;
        if constexpr (ALIAS_) {
            gluRes = reinterpret_cast<__ubuf__ bfloat16_t*>(mmResPing.GetPhyAddr());
            quantOut = reinterpret_cast<__ubuf__ uint8_t*>(mmResPong.GetPhyAddr());
        } else {
            gluRes = reinterpret_cast<__ubuf__ bfloat16_t*>(gluResUb_.GetPhyAddr());
            quantOut = reinterpret_cast<__ubuf__ uint8_t*>(quantOutputUb_.GetPhyAddr());
        }
        __ubuf__ uint16_t* maxExp = reinterpret_cast<__ubuf__ uint16_t*>(maxExpUb_.GetPhyAddr());
        __ubuf__ uint16_t* halfScale = reinterpret_cast<__ubuf__ uint16_t*>(halfScaleUb_.GetPhyAddr());
        __ubuf__ uint8_t* quantScale = reinterpret_cast<__ubuf__ uint8_t*>(quantScaleOutputUb_.GetPhyAddr());

        auto actUb = mmResPing;
        auto gateUb = mmResPong;
        if constexpr (HAS_BIAS) {
            uint32_t baseN = params_->baseN;
            uint32_t nOff = blockCoord.n() * l1TileN;
            AscendC::GlobalTensor<float> gmBias;
            gmBias.SetGlobalBuffer((__gm__ float*)params_->biasGmAddr);
            AscendC::DataCopy(biasActUb_, gmBias[nOff], singleN);
            AscendC::DataCopy(biasGateUb_, gmBias[baseN + nOff], singleN);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
            constexpr uint32_t elemsPerRepeat = 64;
            constexpr uint32_t elemsPerBlock = 8;
            AscendC::BinaryRepeatParams repeatParams;
            repeatParams.dstBlkStride = 1;
            repeatParams.src0BlkStride = 1;
            repeatParams.src1BlkStride = 1;
            repeatParams.dstRepStride = singleN / elemsPerBlock;
            repeatParams.src0RepStride = singleN / elemsPerBlock;
            repeatParams.src1RepStride = 0;
            for (uint32_t col = 0; col < singleN; col += elemsPerRepeat) {
                uint32_t resid = singleN - col;
                uint64_t mask = (resid > elemsPerRepeat) ? elemsPerRepeat : resid;
                AscendC::Add(actUb[col], actUb[col], biasActUb_[col], mask,
                             singleMInVec, repeatParams);
                AscendC::Add(gateUb[col], gateUb[col], biasGateUb_[col], mask,
                             singleMInVec, repeatParams);
            }
            AscendC::PipeBarrier<PIPE_V>();
        }
        if constexpr (HAS_BIAS) {
            // Match the retained path's BF16 QMM output rounding point.
            uint32_t totalCount = singleMInVec * singleN;
            AscendC::Cast(tmpBfUb_, actUb, AscendC::RoundMode::CAST_RINT, totalCount);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(actUb, tmpBfUb_, AscendC::RoundMode::CAST_NONE, totalCount);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(tmpBfUb_, gateUb, AscendC::RoundMode::CAST_RINT, totalCount);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(gateUb, tmpBfUb_, AscendC::RoundMode::CAST_NONE, totalCount);
            AscendC::PipeBarrier<PIPE_V>();
        }
        // GeGLU: act * gelu(gate), rounded once to BF16, stored in padded rows (stride 256).
        geluMulRows(gluRes, actData, gateData, singleMInVec, singleN);
        AscendC::PipeBarrier<PIPE_V>();

        uint32_t totalElems = singleMInVec * PAD_N;
        ApxMxQuant::MxQuantRowBF16(
            gluRes, totalElems, maxExp, halfScale, quantScale, quantOut);
        AscendC::PipeBarrier<PIPE_V>();

        uint32_t blockScaleN = singleN / MX_BLOCK_SIZE;
        uint32_t rowScaleStride = PAD_N / MX_BLOCK_SIZE;
        TransMxScaleLayout(quantScale, reinterpret_cast<__ubuf__ uint8_t*>(quantScaleBlockOutputUb_.GetPhyAddr()),
                           static_cast<uint16_t>(singleMInVec), blockScaleN, rowScaleStride);

        uint32_t baseN = params_->baseN;
        int64_t yOffset = (totalMOffset + mOffset +
                           static_cast<int64_t>(blockCoord.m()) * l1TileM) *
                              static_cast<int64_t>(baseN) +
                          static_cast<int64_t>(blockCoord.n()) * l1TileN;
        uint32_t row = static_cast<uint32_t>(mOffset + blockCoord.m() * l1TileM);
        int64_t codeOffset = (static_cast<int64_t>(blockCoord.m()) * l1TileM + mOffset) *
                                 static_cast<int64_t>(baseN / 2) +
                             static_cast<int64_t>(blockCoord.n()) * (l1TileN / 2);
        int64_t scaleOffset = (static_cast<int64_t>(blockCoord.m()) * l1TileM + mOffset) *
                                  static_cast<int64_t>(baseN / 32) +
                              static_cast<int64_t>(blockCoord.n()) * (l1TileN / 32);
        (void)yOffset;
        (void)row;

        // codes: padded UB row stride 128 bytes
        uint32_t codeBytes = singleN / 2;
        uint32_t codeSrcGapBlocks = (PAD_N / 2 - codeBytes) / 32;
        uint32_t codeDstGap = (baseN - singleN) / 2;
        AscendC::DataCopyExtParams codeParams{
            static_cast<uint16_t>(singleMInVec), codeBytes,
            static_cast<int64_t>(codeSrcGapBlocks), static_cast<int64_t>(codeDstGap), 0};
        uint32_t scaleDstGap = (baseN - singleN) / 32;

        AscendC::GlobalTensor<int8_t> gmQ;
        AscendC::GlobalTensor<uint8_t> gmQS;
        gmQ.SetGlobalBuffer((__gm__ int8_t*)params_->quantOutGmAddr);
        gmQS.SetGlobalBuffer((__gm__ uint8_t*)params_->quantScaleGmAddr);

        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
        if constexpr (ALIAS_) {
            auto qOutT = mmResPong.template ReinterpretCast<int8_t>();
            AscendC::DataCopyPad(gmQ[codeOffset], qOutT,
                                 AscendC::DataCopyExtParams{
                                     static_cast<uint16_t>(singleMInVec), codeBytes,
                                     static_cast<int64_t>(codeSrcGapBlocks), static_cast<int64_t>(codeDstGap), 0});
        } else {
            AscendC::DataCopyPad(gmQ[codeOffset], quantOutputUb_,
                                 AscendC::DataCopyExtParams{
                                     static_cast<uint16_t>(singleMInVec), codeBytes,
                                     static_cast<int64_t>(codeSrcGapBlocks), static_cast<int64_t>(codeDstGap), 0});
        }
        AscendC::DataCopyPad(gmQS[scaleOffset], quantScaleBlockOutputUb_,
                             AscendC::DataCopyExtParams{
                                 static_cast<uint16_t>(singleMInVec), blockScaleN,
                                 0, static_cast<int64_t>(scaleDstGap), 0});
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(0);
    }

private:
    static constexpr uint32_t VL_F32 = 64; // floats per vector register on dav3510

    CATLASS_DEVICE void geluMulRows(
        __ubuf__ bfloat16_t* dst, __ubuf__ float* act, __ubuf__ float* gate,
        uint16_t mSize, uint32_t nSize)
    {
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
        uint16_t nBlocks = static_cast<uint16_t>(::CeilDiv(nSize, VL_F32));
        __VEC_SCOPE__
        {
            using namespace AscendC::Reg;
            static constexpr CastTrait castTrait = {
                RegLayout::ZERO, SatMode::NO_SAT, MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
            static constexpr DivSpecificMode DIV_MODE = {MaskMergeMode::ZEROING, true};
            MaskReg maskN;
            for (uint16_t mIdx = 0; mIdx < mSize; ++mIdx) {
                for (uint16_t b = 0; b < nBlocks; ++b) {
                    uint32_t col = b * VL_F32;
                    uint32_t elems = (nSize - col > VL_F32) ? VL_F32 : (nSize - col);
                    uint32_t tmp = elems;
                    maskN = UpdateMask<float>(tmp);
                    __ubuf__ float* aPtr = act + mIdx * nSize + col;
                    __ubuf__ float* gPtr = gate + mIdx * nSize + col;
                    __ubuf__ bfloat16_t* dPtr = dst + mIdx * PAD_N + col;
                    RegTensor<float> aReg, gReg, hReg, rReg;
                    RegTensor<bfloat16_t> bfReg;
                    LoadAlign(aReg, aPtr);
                    LoadAlign(gReg, gPtr);
                    Mul(hReg, gReg, gReg, maskN);
                    Mul(hReg, hReg, gReg, maskN);
                    Muls(hReg, hReg, 0.044715f, maskN);
                    Add(hReg, hReg, gReg, maskN);
                    Muls(hReg, hReg, -1.5957691216057308f, maskN);
                    Exp(hReg, hReg, maskN);
                    Adds(hReg, hReg, 1.0f, maskN);
                    Div<float, &DIV_MODE>(rReg, gReg, hReg, maskN);
                    Mul(rReg, rReg, aReg, maskN);
                    Cast<bfloat16_t, float, castTrait>(bfReg, rReg, maskN);
                    StoreAlign<bfloat16_t, StoreDist::DIST_PACK_B32>(dPtr, bfReg, maskN);
                }
            }
        }
#else
        (void)dst; (void)act; (void)gate; (void)mSize; (void)nSize;
#endif
    }

    CATLASS_DEVICE void TransMxScaleLayout(
        __ubuf__ uint8_t* src, __ubuf__ uint8_t* dst, uint16_t mSize, uint32_t blockScaleN,
        uint32_t rowSrcStride)
    {
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
        __VEC_SCOPE__
        {
            using namespace AscendC::Reg;
            MaskReg mask;
            for (uint16_t mIdx = 0; mIdx < mSize; ++mIdx) {
                uint32_t elemNum = blockScaleN;
                mask = UpdateMask<uint8_t>(elemNum);
                RegTensor<uint8_t> vreg;
                UnalignReg u0;
                __ubuf__ uint8_t* rowSrc = src + mIdx * rowSrcStride;
                LoadUnAlignPre(u0, rowSrc);
                LoadUnAlign(vreg, u0, rowSrc);
                __ubuf__ uint8_t* rowDst = dst + mIdx * UB_ALIGN_SIZE;
                StoreAlign<uint8_t, StoreDist::DIST_NORM_B8>(rowDst, vreg, mask);
            }
        }
#else
        (void)src; (void)dst; (void)mSize; (void)blockScaleN; (void)rowSrcStride;
#endif
    }

    const Params* params_{nullptr};
    uint32_t subBlockIdx_{0};
    AscendC::LocalTensor<int8_t> quantOutputUb_;
    AscendC::LocalTensor<uint8_t> quantScaleOutputUb_;
    AscendC::LocalTensor<GluResType> gluResUb_;
    AscendC::LocalTensor<uint16_t> maxExpUb_;
    AscendC::LocalTensor<uint16_t> halfScaleUb_;
    AscendC::LocalTensor<uint8_t> quantScaleBlockOutputUb_;
    AscendC::LocalTensor<float> biasActUb_;
    AscendC::LocalTensor<float> biasGateUb_;
    AscendC::LocalTensor<bfloat16_t> tmpBfUb_;
    AscendC::LocalTensor<float> tmpChunkUb_;
};

} // namespace ApxInf::Epilogue

namespace ApxInf::Gemm::Kernel {

template <class BlockMmad_, class BlockEpilogue_, class BlockScheduler_>
class MxGeGluQuantMatmulTla {
public:
    using BlockMmad = BlockMmad_;
    using ArchTag = typename BlockMmad::ArchTag;
    using L1TileShape = typename BlockMmad::L1TileShape;
    using ElementA = typename BlockMmad::ElementA;
    using LayoutA = typename BlockMmad::LayoutA;
    using ElementB = typename BlockMmad::ElementB;
    using LayoutB = typename BlockMmad::LayoutB;
    using ElementMxScaleA = typename BlockMmad::TileCopy::ElementMxScaleA;
    using LayoutMxScaleA = typename BlockMmad::TileCopy::LayoutMxScaleA;
    using ElementMxScaleB = typename BlockMmad::TileCopy::ElementMxScaleB;
    using LayoutMxScaleB = typename BlockMmad::TileCopy::LayoutMxScaleB;
    using ElementC = typename BlockMmad::ElementC;
    using ElementAccumulator = typename BlockMmad::ElementAccumulator;
    using BlockEpilogue = BlockEpilogue_;
    using BlockScheduler = BlockScheduler_;

    static constexpr uint32_t L1_TILE_M = tla::get<0>(L1TileShape{});
    static constexpr uint32_t L1_TILE_N = tla::get<1>(L1TileShape{});
    static constexpr uint32_t L1_TILE_K = tla::get<2>(L1TileShape{});
    static constexpr uint32_t UB_STAGES = 2;
    static constexpr uint32_t ELEMS = (L1_TILE_M / 2) * L1_TILE_N;
    static constexpr uint32_t SLOT_BYTES = ELEMS * 2 * sizeof(ElementC);
    static constexpr uint8_t AIC_SYNC_AIV_MODE = 4;
    static constexpr uint16_t AIV_FINISH_FLAG = 6;
    static constexpr uint16_t AIC_FINISH_FLAG = 8;
    static constexpr uint16_t AIV1_OFFSET = 16;

    struct Params {
        GemmCoord problemShape;
        GM_ADDR ptrA;
        LayoutA layoutA;
        GM_ADDR ptrB;
        LayoutB layoutB;
        GM_ADDR ptrMxScaleA;
        LayoutMxScaleA layoutMxScaleA;
        GM_ADDR ptrMxScaleB;
        LayoutMxScaleB layoutMxScaleB;
        typename BlockEpilogue::Params epilogueParams;

        CATLASS_HOST_DEVICE Params() {}
        CATLASS_HOST_DEVICE Params(
            GemmCoord const& problemShape_, GM_ADDR ptrA_, LayoutA const& layoutA_,
            GM_ADDR ptrB_, LayoutB const& layoutB_, GM_ADDR ptrMxScaleA_,
            LayoutMxScaleA const& layoutMxScaleA_, GM_ADDR ptrMxScaleB_,
            LayoutMxScaleB const& layoutMxScaleB_,
            typename BlockEpilogue::Params const& epilogueParams_)
            : problemShape(problemShape_), ptrA(ptrA_), layoutA(layoutA_), ptrB(ptrB_),
              layoutB(layoutB_), ptrMxScaleA(ptrMxScaleA_), layoutMxScaleA(layoutMxScaleA_),
              ptrMxScaleB(ptrMxScaleB_), layoutMxScaleB(layoutMxScaleB_),
              epilogueParams(epilogueParams_) {}
    };

    struct Arguments {
        GemmCoord problemShape;
        uint8_t* ptrA;
        LayoutA layoutA;
        uint8_t* ptrB;
        LayoutB layoutB;
        uint8_t* ptrMxScaleA;
        LayoutMxScaleA layoutMxScaleA;
        uint8_t* ptrMxScaleB;
        LayoutMxScaleB layoutMxScaleB;
        typename BlockEpilogue::Params epilogueParams;
    };

    static bool CanImplement(const Arguments&) { return true; }
    static size_t GetWorkspaceSize(const Arguments&) { return 0; }
    static Params ToUnderlyingArguments(const Arguments& args, uint8_t*)
    {
        Params p{};
        p.problemShape = args.problemShape;
        p.ptrA = args.ptrA;
        p.layoutA = args.layoutA;
        p.ptrB = args.ptrB;
        p.layoutB = args.layoutB;
        p.ptrMxScaleA = args.ptrMxScaleA;
        p.layoutMxScaleA = args.layoutMxScaleA;
        p.ptrMxScaleB = args.ptrMxScaleB;
        p.layoutMxScaleB = args.layoutMxScaleB;
        p.epilogueParams = args.epilogueParams;
        return p;
    }

    CATLASS_DEVICE MxGeGluQuantMatmulTla() {}
    CATLASS_DEVICE ~MxGeGluQuantMatmulTla() {}

    template <int32_t CORE_TYPE = g_coreType>
    CATLASS_DEVICE void operator()(Params const& params);

    template <>
    CATLASS_DEVICE void operator()<AscendC::AIC>(Params const& params)
    {
        BlockMmad blockMmad(resource);
        uint32_t coreIdx = AscendC::GetBlockIdx();
        uint32_t coreNum = AscendC::GetBlockNum();
        uint32_t M = params.problemShape.m();
        uint32_t N = params.problemShape.n();
        uint32_t N_half = N / 2;
        uint32_t K = params.problemShape.k();
        GemmCoord schedShape{M, N_half, K};
        BlockScheduler matmulBlockScheduler(schedShape, MakeCoord(L1_TILE_M, L1_TILE_N));
        uint32_t coreLoops = matmulBlockScheduler.GetCoreLoops();

        AscendC::GlobalTensor<ElementA> gmA;
        gmA.SetGlobalBuffer((__gm__ ElementA*)params.ptrA);
        AscendC::GlobalTensor<ElementB> gmB;
        gmB.SetGlobalBuffer((__gm__ ElementB*)params.ptrB);
        AscendC::GlobalTensor<ElementMxScaleA> gmScaleA;
        gmScaleA.SetGlobalBuffer((__gm__ ElementMxScaleA*)params.ptrMxScaleA);
        AscendC::GlobalTensor<ElementMxScaleB> gmScaleB;
        gmScaleB.SetGlobalBuffer((__gm__ ElementMxScaleB*)params.ptrMxScaleB);
        if (CeilDiv<MX_SCALE_GROUP_NUM>(N_half) >= 1 && CeilDiv(M, L1_TILE_M) == 1) {
            gmB.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        }
        auto tensorA = tla::MakeTensor(gmA, params.layoutA, Arch::PositionGM{});
        auto tensorB = tla::MakeTensor(gmB, params.layoutB, Arch::PositionGM{});
        auto tensorScaleA = tla::MakeTensor(gmScaleA, params.layoutMxScaleA, Arch::PositionGM{});
        auto tensorScaleB = tla::MakeTensor(gmScaleB, params.layoutMxScaleB, Arch::PositionGM{});

        uint16_t stage = 0;
        for (uint32_t loopIdx = coreIdx; loopIdx < coreLoops; loopIdx += coreNum) {
            GemmCoord blockCoord = matmulBlockScheduler.GetBlockCoord(loopIdx);
            GemmCoord actual = matmulBlockScheduler.GetActualBlockShape(blockCoord);
            uint32_t actualN = actual.n();
            auto tensorBlockA = GetTile(
                tensorA, tla::MakeCoord(blockCoord.m() * L1_TILE_M, 0),
                tla::MakeShape(actual.m(), actual.k()));
            auto tensorBlockMxScaleA = GetTile(
                tensorScaleA, tla::MakeCoord(blockCoord.m() * L1_TILE_M, 0),
                tla::MakeShape(actual.m(), CeilDiv<MX_SCALE_GROUP_NUM>(actual.k())));

            auto tensorBlockB_act = GetTile(
                tensorB, tla::MakeCoord(0, blockCoord.n() * L1_TILE_N),
                tla::MakeShape(actual.k(), actualN));
            auto tensorBlockMxScaleB_act = GetTile(
                tensorScaleB, tla::MakeCoord(0, blockCoord.n() * L1_TILE_N),
                tla::MakeShape(CeilDiv<MX_SCALE_GROUP_NUM>(actual.k()), actualN));

            AscendC::CrossCoreWaitFlag<AIC_SYNC_AIV_MODE, PIPE_FIX>(AIV_FINISH_FLAG + stage);
            AscendC::CrossCoreWaitFlag<AIC_SYNC_AIV_MODE, PIPE_FIX>(
                AIV_FINISH_FLAG + AIV1_OFFSET + stage);

            uint32_t actOff = stage * SLOT_BYTES;
            uint32_t gateOff = actOff + ELEMS * sizeof(ElementC);
            AscendC::LocalTensor<ElementC> mmResAct =
                AscendC::LocalTensor<ElementC>(AscendC::TPosition::VECCALC, actOff, ELEMS);
            AscendC::LocalTensor<ElementC> mmResGate =
                AscendC::LocalTensor<ElementC>(AscendC::TPosition::VECCALC, gateOff, ELEMS);

            auto ubLayoutAct = tla::MakeLayout(
                tla::MakeShape(actual.m(), actualN),
                tla::MakeStride(static_cast<int64_t>(actualN), tla::Int<1>{}));
            auto tensorBlockC_act =
                tla::MakeTensor(mmResAct, ubLayoutAct, Arch::PositionUB{});
            blockMmad(tensorBlockA, tensorBlockB_act, tensorBlockC_act,
                      GemmCoord{actual.m(), actualN, actual.k()},
                      tensorBlockMxScaleA, tensorBlockMxScaleB_act);

            auto tensorBlockB_gate = GetTile(
                tensorB, tla::MakeCoord(0, N_half + blockCoord.n() * L1_TILE_N),
                tla::MakeShape(actual.k(), actualN));
            auto tensorBlockMxScaleB_gate = GetTile(
                tensorScaleB, tla::MakeCoord(0, N_half + blockCoord.n() * L1_TILE_N),
                tla::MakeShape(CeilDiv<MX_SCALE_GROUP_NUM>(actual.k()), actualN));
            auto ubLayoutGate = tla::MakeLayout(
                tla::MakeShape(actual.m(), actualN),
                tla::MakeStride(static_cast<int64_t>(actualN), tla::Int<1>{}));
            auto tensorBlockC_gate =
                tla::MakeTensor(mmResGate, ubLayoutGate, Arch::PositionUB{});
            blockMmad(tensorBlockA, tensorBlockB_gate, tensorBlockC_gate,
                      GemmCoord{actual.m(), actualN, actual.k()},
                      tensorBlockMxScaleA, tensorBlockMxScaleB_gate);

            AscendC::CrossCoreSetFlag<AIC_SYNC_AIV_MODE, PIPE_FIX>(AIC_FINISH_FLAG + stage);
            AscendC::CrossCoreSetFlag<AIC_SYNC_AIV_MODE, PIPE_FIX>(
                AIC_FINISH_FLAG + AIV1_OFFSET + stage);
            stage ^= 1u;
        }
        AscendC::CrossCoreWaitFlag<AIC_SYNC_AIV_MODE, PIPE_FIX>(AIV_FINISH_FLAG);
        AscendC::CrossCoreWaitFlag<AIC_SYNC_AIV_MODE, PIPE_FIX>(
            AIV_FINISH_FLAG + AIV1_OFFSET);
        AscendC::CrossCoreWaitFlag<AIC_SYNC_AIV_MODE, PIPE_FIX>(AIV_FINISH_FLAG + 1);
        AscendC::CrossCoreWaitFlag<AIC_SYNC_AIV_MODE, PIPE_FIX>(
            AIV_FINISH_FLAG + AIV1_OFFSET + 1);
        AscendC::PipeBarrier<PIPE_ALL>();
    }

    template <>
    CATLASS_DEVICE void operator()<AscendC::AIV>(Params const& params)
    {
        BlockEpilogue blockEpilogue;
        blockEpilogue.Init(&params.epilogueParams);
        uint32_t aicoreIndex = AscendC::GetBlockIdx() / AscendC::GetTaskRation();
        uint32_t aicoreNum = AscendC::GetBlockNum();
        uint32_t subBlockIdx = AscendC::GetSubBlockIdx();
        uint32_t M = params.problemShape.m();
        uint32_t N = params.problemShape.n();
        uint32_t N_half = N / 2;
        uint32_t K = params.problemShape.k();
        GemmCoord schedShape{M, N_half, K};
        BlockScheduler matmulBlockScheduler(schedShape, MakeCoord(L1_TILE_M, L1_TILE_N));
        uint32_t coreLoops = matmulBlockScheduler.GetCoreLoops();

        uint16_t subOff = subBlockIdx == 1 ? AIV1_OFFSET : 0;
        AscendC::CrossCoreSetFlag<AIC_SYNC_AIV_MODE, PIPE_MTE3>(AIV_FINISH_FLAG + subOff);
        AscendC::CrossCoreSetFlag<AIC_SYNC_AIV_MODE, PIPE_MTE3>(AIV_FINISH_FLAG + subOff + 1);
        uint16_t stage = 0;
        for (uint32_t loopIdx = aicoreIndex; loopIdx < coreLoops; loopIdx += aicoreNum) {
            GemmCoord blockCoord = matmulBlockScheduler.GetBlockCoord(loopIdx);
            GemmCoord actual = matmulBlockScheduler.GetActualBlockShape(blockCoord);
            AscendC::CrossCoreWaitFlag<AIC_SYNC_AIV_MODE, PIPE_V>(AIC_FINISH_FLAG + subOff + stage);
            uint32_t actOff = stage * SLOT_BYTES;
            uint32_t gateOff = actOff + ELEMS * sizeof(ElementC);
            AscendC::LocalTensor<ElementC> mmResAct =
                AscendC::LocalTensor<ElementC>(AscendC::TPosition::VECCALC, actOff, ELEMS);
            AscendC::LocalTensor<ElementC> mmResGate =
                AscendC::LocalTensor<ElementC>(AscendC::TPosition::VECCALC, gateOff, ELEMS);
            GemmCoord resShape{actual.m(), actual.n(), actual.k()};
            blockEpilogue(resShape, 0, blockCoord, mmResAct, mmResGate, L1_TILE_M, L1_TILE_N);
            AscendC::CrossCoreSetFlag<AIC_SYNC_AIV_MODE, PIPE_MTE3>(AIV_FINISH_FLAG + subOff + stage);
            stage ^= 1u;
        }
        AscendC::PipeBarrier<PIPE_ALL>();
    }

private:
    Arch::Resource<ArchTag> resource;
};

} // namespace ApxInf::Gemm::Kernel
#endif
