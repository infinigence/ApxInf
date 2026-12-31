#pragma once
#include "kernel_operator.h"

// Shared action-expert AdaRMS epilogue (identical arithmetic to the standalone
// fused_adarms_gate_cast_codes_v2 RegBase kernel) used as an inline phase of
// the fused expert GEMM kernels.
namespace adarms_fused {
using namespace AscendC;
using namespace AscendC::Reg;
constexpr CastTrait castBf16ToF32 = {
    RegLayout::ZERO, SatMode::UNKNOWN, MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
constexpr CastTrait castF32ToBf16 = {
    RegLayout::ZERO, SatMode::NO_SAT, MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
constexpr CastTrait castF32ToFp8 = {
    RegLayout::ZERO, SatMode::SAT, MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
constexpr int kCols = 1024;
constexpr int kVL = 64;
constexpr uint16_t kChunks = kCols / kVL;

struct Ub {
    TQue<QuePosition::VECIN, 2> xQ, yQ;
    TQue<QuePosition::VECOUT, 2> hQ, cQ;
    TBuf<TPosition::VECCALC> bg16, bsc16, bsh16, bgf, bscf, bshf, bhf, bsum;
};

__aicore__ inline void InitUb(TPipe& pipe, Ub& u) {
    constexpr int DEPTH = 2;
    pipe.InitBuffer(u.xQ, DEPTH, kCols * sizeof(bfloat16_t));
    pipe.InitBuffer(u.yQ, DEPTH, kCols * sizeof(bfloat16_t));
    pipe.InitBuffer(u.hQ, DEPTH, kCols * sizeof(bfloat16_t));
    pipe.InitBuffer(u.cQ, DEPTH, kCols * sizeof(float8_e4m3_t));
    pipe.InitBuffer(u.bg16, kCols * sizeof(bfloat16_t));
    pipe.InitBuffer(u.bsc16, kCols * sizeof(bfloat16_t));
    pipe.InitBuffer(u.bsh16, kCols * sizeof(bfloat16_t));
    pipe.InitBuffer(u.bgf, kCols * sizeof(float));
    pipe.InitBuffer(u.bscf, kCols * sizeof(float));
    pipe.InitBuffer(u.bshf, kCols * sizeof(float));
    pipe.InitBuffer(u.bhf, kCols * sizeof(float));
    pipe.InitBuffer(u.bsum, 256);
}

// Computes rows `row = lane; row < rows; row += lanes`.
// gate_style is the 3072-wide modulation (gate at segment 2); style is the
// 2048-wide norm modulation (scale/shift in segments 0 and 1).
__aicore__ inline void RunRows(
    Ub& u, TPipe&,
    GM_ADDR proj, GM_ADDR residual, GM_ADDR gate_style, GM_ADDR style,
    GM_ADDR hidden_out, GM_ADDR codes_out,
    uint32_t rows, uint32_t lane, uint32_t lanes, float eps) {
    auto lg16 = u.bg16.Get<bfloat16_t>();
    auto lsc16 = u.bsc16.Get<bfloat16_t>();
    auto lsh16 = u.bsh16.Get<bfloat16_t>();
    auto lgf = u.bgf.Get<float>();
    auto lscf = u.bscf.Get<float>();
    auto lshf = u.bshf.Get<float>();
    auto lhf = u.bhf.Get<float>();
    auto lsum = u.bsum.Get<float>();
    GlobalTensor<bfloat16_t> GX, GY, GG, GS, GH;
    GlobalTensor<float8_e4m3_t> GC;
    GX.SetGlobalBuffer((__gm__ bfloat16_t*)proj);
    GY.SetGlobalBuffer((__gm__ bfloat16_t*)residual);
    GG.SetGlobalBuffer((__gm__ bfloat16_t*)gate_style);
    GS.SetGlobalBuffer((__gm__ bfloat16_t*)style);
    GH.SetGlobalBuffer((__gm__ bfloat16_t*)hidden_out);
    GC.SetGlobalBuffer((__gm__ float8_e4m3_t*)codes_out);

    DataCopy(lg16, GG[2 * kCols], kCols);
    DataCopy(lsc16, GS, kCols);
    DataCopy(lsh16, GS[kCols], kCols);
    PipeBarrier<PIPE_ALL>();
    __local_mem__ bfloat16_t* g16p = (__local_mem__ bfloat16_t*)lg16.GetPhyAddr();
    __local_mem__ bfloat16_t* sc16p = (__local_mem__ bfloat16_t*)lsc16.GetPhyAddr();
    __local_mem__ bfloat16_t* sh16p = (__local_mem__ bfloat16_t*)lsh16.GetPhyAddr();
    __local_mem__ float* gfp = (__local_mem__ float*)lgf.GetPhyAddr();
    __local_mem__ float* scfp = (__local_mem__ float*)lscf.GetPhyAddr();
    __local_mem__ float* shfp = (__local_mem__ float*)lshf.GetPhyAddr();
    __local_mem__ float* hfp = (__local_mem__ float*)lhf.GetPhyAddr();
    __local_mem__ float* sump = (__local_mem__ float*)lsum.GetPhyAddr();
    __VEC_SCOPE__ {
        RegTensor<bfloat16_t> t16g, t16s, t16h;
        RegTensor<float> tg, ts, th;
        MaskReg p = CreateMask<float>();
        for (uint16_t i = 0; i < kChunks; ++i) {
            uint32_t off = i * kVL;
            DataCopy<bfloat16_t, LoadDist::DIST_UNPACK_B16>(t16g, g16p + off);
            Cast<float, bfloat16_t, castBf16ToF32>(tg, t16g, p);
            DataCopy<float, StoreDist::DIST_NORM_B32>(gfp + off, tg, p);
            DataCopy<bfloat16_t, LoadDist::DIST_UNPACK_B16>(t16s, sc16p + off);
            Cast<float, bfloat16_t, castBf16ToF32>(ts, t16s, p);
            Adds(ts, ts, 1.0f, p);
            DataCopy<float, StoreDist::DIST_NORM_B32>(scfp + off, ts, p);
            DataCopy<bfloat16_t, LoadDist::DIST_UNPACK_B16>(t16h, sh16p + off);
            Cast<float, bfloat16_t, castBf16ToF32>(th, t16h, p);
            DataCopy<float, StoreDist::DIST_NORM_B32>(shfp + off, th, p);
        }
    }
    PipeBarrier<PIPE_V>();

    uint32_t row = lane;
    if (row >= rows) return;
    {
        auto x0 = u.xQ.AllocTensor<bfloat16_t>();
        auto y0 = u.yQ.AllocTensor<bfloat16_t>();
        DataCopy(x0, GX[row * kCols], kCols);
        DataCopy(y0, GY[row * kCols], kCols);
        u.xQ.EnQue(x0); u.yQ.EnQue(y0);
    }
    for (; row < rows; row += lanes) {
        auto xi = u.xQ.DeQue<bfloat16_t>();
        auto yi = u.yQ.DeQue<bfloat16_t>();
        uint32_t next = row + lanes;
        if (next < rows) {
            auto xn = u.xQ.AllocTensor<bfloat16_t>();
            auto yn = u.yQ.AllocTensor<bfloat16_t>();
            DataCopy(xn, GX[next * kCols], kCols);
            DataCopy(yn, GY[next * kCols], kCols);
            u.xQ.EnQue(xn); u.yQ.EnQue(yn);
        }
        auto ho = u.hQ.AllocTensor<bfloat16_t>();
        auto co = u.cQ.AllocTensor<float8_e4m3_t>();
        __local_mem__ bfloat16_t* xp = (__local_mem__ bfloat16_t*)xi.GetPhyAddr();
        __local_mem__ bfloat16_t* yp = (__local_mem__ bfloat16_t*)yi.GetPhyAddr();
        __local_mem__ bfloat16_t* hp = (__local_mem__ bfloat16_t*)ho.GetPhyAddr();
        __local_mem__ fp8_e4m3fn_t* cp = (__local_mem__ fp8_e4m3fn_t*)co.GetPhyAddr();
        __VEC_SCOPE__ {
            RegTensor<bfloat16_t> b16, r16, h16;
            RegTensor<float> xf, rf, gf, hf, sq, acc, sum, var, rstd, one, scv, shv, nrm;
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
                DataCopy<float, LoadDist::DIST_NORM>(gf, gfp + cof);
                MulAddDst(rf, xf, gf, p);
                Cast<bfloat16_t, float, castF32ToBf16>(h16, rf, p);
                DataCopy<bfloat16_t, StoreDist::DIST_PACK_B32>(hp + cof, h16, p);
                DataCopy<float, StoreDist::DIST_NORM_B32>(hfp + cof, rf, p);
                MulAddDst(acc, rf, rf, p);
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
                DataCopy<float, LoadDist::DIST_NORM>(scv, scfp + cof);
                DataCopy<float, LoadDist::DIST_NORM>(shv, shfp + cof);
                Mul(nrm, scv, rstd, p);
                MulAddDst(shv, hf, nrm, p);
                Cast<fp8_e4m3fn_t, float, castF32ToFp8>(f8, shv, p);
                DataCopy<fp8_e4m3fn_t, StoreDist::DIST_PACK4_B32>(cp + cof, f8, p);
            }
        }
        u.xQ.FreeTensor(xi);
        u.yQ.FreeTensor(yi);
        u.hQ.EnQue(ho);
        u.cQ.EnQue(co);
        auto hoo = u.hQ.DeQue<bfloat16_t>();
        auto coo = u.cQ.DeQue<float8_e4m3_t>();
        DataCopy(GH[row * kCols], hoo, kCols);
        DataCopy(GC[row * kCols], coo, kCols);
        u.hQ.FreeTensor(hoo);
        u.cQ.FreeTensor(coo);
    }
    PipeBarrier<PIPE_ALL>();
}
} // namespace adarms_fused
