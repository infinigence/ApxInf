//! RegBase helpers for OCP MXFP4 (E2M1 + E8M0 block-32) activation
//! quantization, matching the CANN 9.1.0 `DynamicMxQuant` round mode
//! (`round`, midpoints away from zero). Derived from the fused
//! AddRmsNormDynamicMxQuant kernel's BF16->FP4 path.
#ifndef APXINF_MX_QUANT_REGBASE_H
#define APXINF_MX_QUANT_REGBASE_H

#include "kernel_operator.h"

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
namespace ApxMxQuant {
using namespace AscendC;
using namespace AscendC::MicroAPI;

constexpr int64_t DIGIT_TWO = 2;
constexpr uint16_t MAX_EXP_FOR_BF16 = 0x7f80;
constexpr uint16_t MAX_EXP_FOR_FP8 = 0x00ff;
constexpr uint16_t NAN_CUSTOMIZATION = 0x7f81;
constexpr uint16_t SPECIAL_EXP_THRESHOLD = 0x0040;
constexpr int16_t SHR_NUM_FOR_BF16 = 7;
constexpr uint16_t BF16_EXP_BIAS = 0x7f00;
constexpr uint16_t FP4_E2M1_BF16_MAX_EXP = 0x0100;
constexpr uint16_t FP4_E1M2_MAX_EXP = 0x0000;

constexpr uint32_t VL_F32 = 64;
constexpr uint32_t VL_B16 = 128;
constexpr uint16_t ELEMENT_AFTER_REDUCE = 8;
constexpr uint32_t OUT_ELE_NUM_ONE_BLK = 64;

template <typename T_X>
__aicore__ inline void MxQuantComputeMaxExpOCP(
    __ubuf__ T_X* srcAddr, __ubuf__ uint16_t* maxExpAddr, uint16_t loopNum)
{
    __VEC_SCOPE__
    {
        RegTensor<T_X> vdExp0;
        RegTensor<T_X> vdExp1;
        RegTensor<uint16_t> vdExpExtract0;
        RegTensor<uint16_t> vdExpExtract1;
        RegTensor<uint16_t> expMaskBF16;
        Duplicate(expMaskBF16, MAX_EXP_FOR_BF16);
        RegTensor<uint16_t> vdMaxExp;
        MaskReg Mask = CreateMask<uint16_t, MaskPattern::ALL>();
        UnalignReg u1;
        for (uint16_t i = 0; i < loopNum; i++) {
            LoadAlign<T_X, PostLiteral::POST_MODE_UPDATE, LoadDist::DIST_DINTLV_B16>(
                vdExp0, vdExp1, srcAddr, VL_B16 * DIGIT_TWO);
            And(vdExpExtract0, (RegTensor<uint16_t>&)vdExp0, expMaskBF16, Mask);
            And(vdExpExtract1, (RegTensor<uint16_t>&)vdExp1, expMaskBF16, Mask);
            Max(vdMaxExp, vdExpExtract0, vdExpExtract1, Mask);
            ReduceMaxWithDataBlock(vdMaxExp, vdMaxExp, Mask);
            StoreUnAlign<uint16_t, PostLiteral::POST_MODE_UPDATE>(
                maxExpAddr, vdMaxExp, u1, ELEMENT_AFTER_REDUCE);
        }
        StoreUnAlignPost(maxExpAddr, u1, 0);
    }
}

__aicore__ inline void MxQuantComputeScaleOCP_FP4(
    __ubuf__ uint16_t* maxExpAddr, __ubuf__ uint16_t* mxScaleLocalAddr,
    __ubuf__ uint16_t* halfScaleLocalAddr, uint32_t totalScaleInUB,
    uint16_t loopNumScale)
{
    __VEC_SCOPE__
    {
        RegTensor<uint16_t> expMask;
        Duplicate(expMask, MAX_EXP_FOR_BF16);
        RegTensor<uint16_t> vdMaxExp;
        MaskReg cmpResult;
        MaskReg zeroMask;
        MaskReg preMaskScale;
        RegTensor<uint16_t> maxExpValue;
        Duplicate(maxExpValue, FP4_E2M1_BF16_MAX_EXP);
        RegTensor<uint16_t> sharedExp;
        RegTensor<uint16_t> scaleValue;
        RegTensor<uint16_t> scaleBias;
        Duplicate(scaleBias, BF16_EXP_BIAS);
        RegTensor<uint16_t> halfScale;
        RegTensor<uint16_t> fp8NanRegTensor;
        Duplicate(fp8NanRegTensor, MAX_EXP_FOR_FP8);
        RegTensor<uint16_t> zeroRegTensor;
        Duplicate(zeroRegTensor, 0);
        RegTensor<uint16_t> nanRegTensor;
        Duplicate(nanRegTensor, NAN_CUSTOMIZATION);
        MaskReg specialDataMask;
        RegTensor<uint16_t> specialExpRegTensor;
        Duplicate(specialExpRegTensor, SPECIAL_EXP_THRESHOLD);
        for (uint16_t i = 0; i < loopNumScale; i++) {
            preMaskScale = UpdateMask<uint16_t>(totalScaleInUB);
            LoadAlign<uint16_t, PostLiteral::POST_MODE_UPDATE>(vdMaxExp, maxExpAddr, VL_B16);
            Compare<uint16_t, CMPMODE::NE>(cmpResult, vdMaxExp, expMask, preMaskScale);
            Compare<uint16_t, CMPMODE::NE>(zeroMask, vdMaxExp, zeroRegTensor, preMaskScale);
            MaskReg invalidDataMask;
            Compare<uint16_t, CMPMODE::LE>(invalidDataMask, vdMaxExp, maxExpValue, preMaskScale);
            Select<uint16_t>(vdMaxExp, maxExpValue, vdMaxExp, invalidDataMask);
            Sub(sharedExp, vdMaxExp, maxExpValue, preMaskScale);
            ShiftRights(scaleValue, sharedExp, SHR_NUM_FOR_BF16, preMaskScale);
            Select<uint16_t>(scaleValue, scaleValue, fp8NanRegTensor, cmpResult);
            Select<uint16_t>(scaleValue, scaleValue, zeroRegTensor, zeroMask);
            StoreAlign<uint16_t, PostLiteral::POST_MODE_UPDATE, StoreDist::DIST_PACK_B16>(
                mxScaleLocalAddr, scaleValue, VL_F32, preMaskScale);
            Compare<uint16_t, CMPMODE::EQ>(specialDataMask, sharedExp, scaleBias, preMaskScale);
            Sub(halfScale, scaleBias, sharedExp, preMaskScale);
            Select<uint16_t>(halfScale, halfScale, nanRegTensor, cmpResult);
            Select<uint16_t>(halfScale, halfScale, zeroRegTensor, zeroMask);
            Select<uint16_t>(halfScale, specialExpRegTensor, halfScale, specialDataMask);
            StoreAlign<uint16_t, PostLiteral::POST_MODE_UPDATE>(
                halfScaleLocalAddr, halfScale, VL_B16, preMaskScale);
        }
    }
}

__aicore__ inline void MxQuantComputeDataFP4_BF16(
    __ubuf__ bfloat16_t* srcAddr, __ubuf__ uint16_t* halfScaleLocalAddr,
    __ubuf__ int8_t* outLocalAddr, uint32_t totalCountInUB, uint16_t loopNum)
{
    __VEC_SCOPE__
    {
        MaskReg dataMask1;
        RegTensor<uint16_t> halfScaleForMul;
        RegTensor<bfloat16_t> vdExp0;
        RegTensor<bfloat16_t> vdExp1;
        RegTensor<fp4x2_e2m1_t> vdExp0FP4;
        RegTensor<fp4x2_e2m1_t> vdExp1FP4;
        static constexpr CastTrait castTrait = {
            RegLayout::ZERO, SatMode::UNKNOWN, MaskMergeMode::ZEROING, RoundMode::CAST_ROUND};
        for (uint16_t i = 0; i < loopNum; i++) {
            dataMask1 = UpdateMask<bfloat16_t>(totalCountInUB);
            LoadAlign<bfloat16_t, PostLiteral::POST_MODE_UPDATE, LoadDist::DIST_DINTLV_B16>(
                vdExp0, vdExp1, srcAddr, VL_B16 * DIGIT_TWO);
            LoadAlign<uint16_t, PostLiteral::POST_MODE_UPDATE, LoadDist::DIST_E2B_B16>(
                halfScaleForMul, halfScaleLocalAddr, ELEMENT_AFTER_REDUCE);
            Mul(vdExp0, vdExp0, (RegTensor<bfloat16_t>&)halfScaleForMul, dataMask1);
            Mul(vdExp1, vdExp1, (RegTensor<bfloat16_t>&)halfScaleForMul, dataMask1);
            Interleave(vdExp0, vdExp1, vdExp0, vdExp1);
            Cast<fp4x2_e2m1_t, bfloat16_t, castTrait>(vdExp0FP4, vdExp0, dataMask1);
            Cast<fp4x2_e2m1_t, bfloat16_t, castTrait>(vdExp1FP4, vdExp1, dataMask1);
            StoreAlign<int8_t, PostLiteral::POST_MODE_UPDATE, StoreDist::DIST_PACK4_B32>(
                outLocalAddr, (RegTensor<int8_t>&)vdExp0FP4, OUT_ELE_NUM_ONE_BLK, dataMask1);
            StoreAlign<int8_t, PostLiteral::POST_MODE_UPDATE, StoreDist::DIST_PACK4_B32>(
                outLocalAddr, (RegTensor<int8_t>&)vdExp1FP4, OUT_ELE_NUM_ONE_BLK, dataMask1);
        }
    }
}

/// Quantize `count` BF16 values in UB (count must be a multiple of 256) into
/// packed E2M1 codes (`count/2` bytes) and E8M0 scales (`count/32` bytes).
__aicore__ inline void MxQuantRowBF16(
    __ubuf__ bfloat16_t* srcAddr, uint32_t count,
    __ubuf__ uint16_t* maxExpAddr, __ubuf__ uint16_t* halfScaleAddr,
    __ubuf__ uint8_t* mxScaleAddr, __ubuf__ uint8_t* outCodesAddr)
{
    uint32_t totalScale = count / 32;
    uint16_t loopNum = (count + VL_B16 * DIGIT_TWO - 1) / (VL_B16 * DIGIT_TWO);
    uint16_t loopNumScale = (totalScale + VL_B16 - 1) / VL_B16;
    MxQuantComputeMaxExpOCP<bfloat16_t>(srcAddr, maxExpAddr, loopNum);
    MxQuantComputeScaleOCP_FP4(
        maxExpAddr, (__ubuf__ uint16_t*)mxScaleAddr, halfScaleAddr, totalScale, loopNumScale);
    MxQuantComputeDataFP4_BF16(
        srcAddr, halfScaleAddr, (__ubuf__ int8_t*)outCodesAddr, count, loopNum);
}
} // namespace ApxMxQuant
#endif

#endif
