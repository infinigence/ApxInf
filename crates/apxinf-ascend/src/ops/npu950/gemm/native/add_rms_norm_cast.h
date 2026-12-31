#pragma once
#include "kernel_operator.h"

// Shared language Add+RMSNorm+cast-only F8 codes epilogue (identical
// arithmetic to the standalone RegBase `add_rms_norm_cast_codes` kernel)
// used as an inline prologue of the fused language gate/up kernel.
namespace vrn_fused {
using namespace AscendC;
using namespace AscendC::Reg;
constexpr CastTrait castBf16ToF32 = {
    RegLayout::ZERO, SatMode::UNKNOWN, MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
constexpr CastTrait castF32ToBf16 = {
    RegLayout::ZERO, SatMode::NO_SAT, MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
constexpr CastTrait castF32ToFp8 = {
    RegLayout::ZERO, SatMode::SAT, MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
constexpr uint32_t kVL = 64;
constexpr int kCols = 2048;
constexpr uint16_t kChunks = kCols / kVL; // 32

__aicore__ inline void RunRows(
    TPipe& pipe,
    GM_ADDR x1, GM_ADDR x2, GM_ADDR gamma, GM_ADDR hidden, GM_ADDR codes,
    uint32_t rows, uint32_t lane, uint32_t lanes, float eps) {
    constexpr int DEPTH = 2;
    TQue<QuePosition::VECIN, DEPTH> xQ, yQ;
    TQue<QuePosition::VECOUT, DEPTH> hQ, cQ;
    TBuf<TPosition::VECCALC> bg16, bgf, bhf, bsum;
    pipe.InitBuffer(xQ, DEPTH, kCols * sizeof(bfloat16_t));
    pipe.InitBuffer(yQ, DEPTH, kCols * sizeof(bfloat16_t));
    pipe.InitBuffer(hQ, DEPTH, kCols * sizeof(bfloat16_t));
    pipe.InitBuffer(cQ, DEPTH, kCols * sizeof(float8_e4m3_t));
    pipe.InitBuffer(bg16, kCols * sizeof(bfloat16_t));
    pipe.InitBuffer(bgf, kCols * sizeof(float));
    pipe.InitBuffer(bhf, kCols * sizeof(float));
    pipe.InitBuffer(bsum, 256);
    auto lg16 = bg16.Get<bfloat16_t>();
    auto lgf = bgf.Get<float>();
    auto lhf = bhf.Get<float>();
    auto lsum = bsum.Get<float>();
    GlobalTensor<bfloat16_t> GX, GY, GG, GH;
    GlobalTensor<float8_e4m3_t> GC;
    GX.SetGlobalBuffer((__gm__ bfloat16_t*)x1);
    GY.SetGlobalBuffer((__gm__ bfloat16_t*)x2);
    GG.SetGlobalBuffer((__gm__ bfloat16_t*)gamma);
    GH.SetGlobalBuffer((__gm__ bfloat16_t*)hidden);
    GC.SetGlobalBuffer((__gm__ float8_e4m3_t*)codes);
    DataCopy(lg16, GG, kCols);
    PipeBarrier<PIPE_ALL>();
    __local_mem__ bfloat16_t* g16p = (__local_mem__ bfloat16_t*)lg16.GetPhyAddr();
    __local_mem__ float* gfp = (__local_mem__ float*)lgf.GetPhyAddr();
    __local_mem__ float* hfp = (__local_mem__ float*)lhf.GetPhyAddr();
    __local_mem__ float* sump = (__local_mem__ float*)lsum.GetPhyAddr();
    __VEC_SCOPE__ {
        RegTensor<bfloat16_t> t16g;
        RegTensor<float> tg;
        MaskReg p = CreateMask<float>();
        for (uint16_t i = 0; i < kChunks; ++i) {
            uint32_t off = i * kVL;
            DataCopy<bfloat16_t, LoadDist::DIST_UNPACK_B16>(t16g, g16p + off);
            Cast<float, bfloat16_t, castBf16ToF32>(tg, t16g, p);
            DataCopy<float, StoreDist::DIST_NORM_B32>(gfp + off, tg, p);
        }
    }
    PipeBarrier<PIPE_V>();
    uint32_t row = lane;
    if (row >= rows) return;
    {
        auto x0 = xQ.AllocTensor<bfloat16_t>();
        auto y0 = yQ.AllocTensor<bfloat16_t>();
        DataCopy(x0, GX[row * kCols], kCols);
        DataCopy(y0, GY[row * kCols], kCols);
        xQ.EnQue(x0); yQ.EnQue(y0);
    }
    for (; row < rows; row += lanes) {
        auto xi = xQ.DeQue<bfloat16_t>();
        auto yi = yQ.DeQue<bfloat16_t>();
        uint32_t next = row + lanes;
        if (next < rows) {
            auto xn = xQ.AllocTensor<bfloat16_t>();
            auto yn = yQ.AllocTensor<bfloat16_t>();
            DataCopy(xn, GX[next * kCols], kCols);
            DataCopy(yn, GY[next * kCols], kCols);
            xQ.EnQue(xn); yQ.EnQue(yn);
        }
        auto ho = hQ.AllocTensor<bfloat16_t>();
        auto co = cQ.AllocTensor<float8_e4m3_t>();
        __local_mem__ bfloat16_t* xp = (__local_mem__ bfloat16_t*)xi.GetPhyAddr();
        __local_mem__ bfloat16_t* yp = (__local_mem__ bfloat16_t*)yi.GetPhyAddr();
        __local_mem__ bfloat16_t* hp = (__local_mem__ bfloat16_t*)ho.GetPhyAddr();
        __local_mem__ fp8_e4m3fn_t* cp = (__local_mem__ fp8_e4m3fn_t*)co.GetPhyAddr();
        __VEC_SCOPE__ {
            RegTensor<bfloat16_t> b16, r16, h16;
            RegTensor<float> xf, rf, gf, hf, sq, acc, sum, var, rstd, one, nrm;
            RegTensor<fp8_e4m3fn_t> f8;
            MaskReg p = CreateMask<float>();
            uint32_t oneCount = 1;
            MaskReg pOne = UpdateMask<float>(oneCount);
            Duplicate(acc, 0.0f, p);
            for (uint16_t i = 0; i < kChunks; ++i) {
                uint32_t cof = i * kVL;
                DataCopy<bfloat16_t, LoadDist::DIST_UNPACK_B16>(b16, xp + cof);
                Cast<float, bfloat16_t, castBf16ToF32>(xf, b16, p);
                DataCopy<bfloat16_t, LoadDist::DIST_UNPACK_B16>(r16, yp + cof);
                Cast<float, bfloat16_t, castBf16ToF32>(rf, r16, p);
                Add(hf, xf, rf, p);
                Cast<bfloat16_t, float, castF32ToBf16>(h16, hf, p);
                DataCopy<bfloat16_t, StoreDist::DIST_PACK_B32>(hp + cof, h16, p);
                DataCopy<float, StoreDist::DIST_NORM_B32>(hfp + cof, hf, p);
                Mul(sq, hf, hf, p);
                Add(acc, acc, sq, p);
            }
            ReduceSum(sum, acc, p);
            DataCopy<float, StoreDist::DIST_NORM_B32>(sump, sum, pOne);
            LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
            DataCopy<float, LoadDist::DIST_BRC_B32>(var, sump);
            Muls(var, var, 1.0f / (float)kCols, p);
            Adds(var, var, eps, p);
            Duplicate(one, 1.0f, p);
            Sqrt(sq, var, p);
            Div(rstd, one, sq, p);
            for (uint16_t i = 0; i < kChunks; ++i) {
                uint32_t cof = i * kVL;
                DataCopy<float, LoadDist::DIST_NORM>(hf, hfp + cof);
                DataCopy<float, LoadDist::DIST_NORM>(gf, gfp + cof);
                Mul(nrm, hf, rstd, p);
                Mul(nrm, nrm, gf, p);
                Cast<fp8_e4m3fn_t, float, castF32ToFp8>(f8, nrm, p);
                DataCopy<fp8_e4m3fn_t, StoreDist::DIST_PACK4_B32>(cp + cof, f8, p);
            }
        }
        xQ.FreeTensor(xi);
        yQ.FreeTensor(yi);
        hQ.EnQue(ho);
        cQ.EnQue(co);
        auto hoo = hQ.DeQue<bfloat16_t>();
        auto coo = cQ.DeQue<float8_e4m3_t>();
        DataCopy(GH[row * kCols], hoo, kCols);
        DataCopy(GC[row * kCols], coo, kCols);
        hQ.FreeTensor(hoo);
        cQ.FreeTensor(coo);
    }
    PipeBarrier<PIPE_ALL>();
}
} // namespace vrn_fused
