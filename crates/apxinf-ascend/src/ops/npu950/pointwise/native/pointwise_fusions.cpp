#include "kernel_operator.h"
using namespace AscendC;

extern "C" __global__ __aicore__ void fused_pointwise(GM_ADDR x,GM_ADDR style,GM_ADDR y,GM_ADDR out,uint32_t rows,uint32_t cols,uint32_t mode) {
    // NOTE (iter_2): hoisting the row-invariant `style` segment out of this loop was tried and
    // REVERTED. It removed 2 KB of per-row traffic but cost +0.06 us/launch (median 5.562 ->
    // 5.622 over 1080 launches): the style load used to overlap the x/y DataCopy batch, while a
    // hoisted variant needs a serialising Cast pass before the loop. Kept as-is.
    TPipe pipe;TBuf<TPosition::VECCALC> bx,bs,by,bout,bf,bg,bh;
    pipe.InitBuffer(bx,8192);pipe.InitBuffer(bs,8192);pipe.InitBuffer(by,8192);pipe.InitBuffer(bout,8192);
    pipe.InitBuffer(bf,16384);pipe.InitBuffer(bg,16384);pipe.InitBuffer(bh,16384);
    auto lx=bx.Get<bfloat16_t>();auto ls=bs.Get<bfloat16_t>();auto ly=by.Get<bfloat16_t>();auto lo=bout.Get<bfloat16_t>();
    auto f=bf.Get<float>();auto g=bg.Get<float>();auto h=bh.Get<float>();
    GlobalTensor<bfloat16_t> gx,gs,gy,go;gx.SetGlobalBuffer((__gm__ bfloat16_t*)x);gs.SetGlobalBuffer((__gm__ bfloat16_t*)style);gy.SetGlobalBuffer((__gm__ bfloat16_t*)y);go.SetGlobalBuffer((__gm__ bfloat16_t*)out);
    for(uint32_t row=GetBlockIdx();row<rows;row+=GetBlockNum()) {
        uint32_t off=row*cols;
        DataCopy(lx,gx[off],cols);DataCopy(ls,gs[2*cols],cols);DataCopy(ly,gy[off],cols);
        PipeBarrier<PIPE_ALL>();Cast(f,lx,RoundMode::CAST_NONE,cols);Cast(g,ls,RoundMode::CAST_NONE,cols);
        PipeBarrier<PIPE_V>();Mul(h,f,g,cols);PipeBarrier<PIPE_V>();Cast(lo,h,RoundMode::CAST_RINT,cols);
        PipeBarrier<PIPE_V>();Cast(h,lo,RoundMode::CAST_NONE,cols);Cast(g,ly,RoundMode::CAST_NONE,cols);
        PipeBarrier<PIPE_V>();Add(f,h,g,cols);PipeBarrier<PIPE_V>();Cast(lo,f,RoundMode::CAST_RINT,cols);
        PipeBarrier<PIPE_ALL>();DataCopy(go[off],lo,cols);PipeBarrier<PIPE_ALL>();
    }
}
#ifndef ASCENDC_CPU_DEBUG
// NOTE (iter_2): deriving this block count from the row count (50 rows -> 50 blocks) was tried
// and REVERTED. It made the kernel 27.3% SLOWER (5.57 -> 7.08 us/launch over 1080 launches)
// because the loop is serialised by PipeBarrier<PIPE_ALL> (offered-load-factor ~1.0): more
// blocks add launch and UB contention without shortening any critical path. 24 blocks already
// spread 50 rows as 2-3 rows each, which is enough. The bottleneck is the PIPE_ALL
// serialisation, not occupancy.
extern "C" int launch_pointwise(void* stream,void* x,void* style,void* y,void* out,uint32_t rows,uint32_t cols,uint32_t mode) {fused_pointwise<<<24,nullptr,stream>>>(x,style,y,out,rows,cols,mode);return 0;}
#endif
extern "C" __global__ __aicore__ void geglu_small_output(GM_ADDR x,GM_ADDR out,uint32_t rows,uint32_t cols) {
    constexpr uint32_t tile=4096;
    TPipe pipe;TBuf<TPosition::VECCALC> ba,bb,bo,bf,bg,bh;
    pipe.InitBuffer(ba,tile*2);pipe.InitBuffer(bb,tile*2);pipe.InitBuffer(bo,tile*2);
    pipe.InitBuffer(bf,tile*4);pipe.InitBuffer(bg,tile*4);pipe.InitBuffer(bh,tile*4);
    auto a=ba.Get<bfloat16_t>();auto b=bb.Get<bfloat16_t>();auto o=bo.Get<bfloat16_t>();
    auto f=bf.Get<float>();auto g=bg.Get<float>();auto h=bh.Get<float>();
    GlobalTensor<bfloat16_t> gx,go;gx.SetGlobalBuffer((__gm__ bfloat16_t*)x);go.SetGlobalBuffer((__gm__ bfloat16_t*)out);
    uint32_t chunks=cols/tile;
    for(uint32_t chunk=GetBlockIdx();chunk<rows*chunks;chunk+=GetBlockNum()) {
        uint32_t row=chunk/chunks,col=(chunk%chunks)*tile;
        DataCopy(a,gx[row*2*cols+col],tile);DataCopy(b,gx[row*2*cols+cols+col],tile);PipeBarrier<PIPE_ALL>();
        Cast(f,a,RoundMode::CAST_NONE,tile);Cast(g,b,RoundMode::CAST_NONE,tile);PipeBarrier<PIPE_V>();
        Mul(h,g,g,tile);PipeBarrier<PIPE_V>();Mul(h,h,g,tile);PipeBarrier<PIPE_V>();Muls(h,h,0.044715f,tile);PipeBarrier<PIPE_V>();Add(h,h,g,tile);PipeBarrier<PIPE_V>();Muls(h,h,-1.5957691216057308f,tile);PipeBarrier<PIPE_V>();Exp(h,h,tile);PipeBarrier<PIPE_V>();Adds(h,h,1.0f,tile);PipeBarrier<PIPE_V>();Div(g,g,h,tile);PipeBarrier<PIPE_V>();Mul(f,f,g,tile);PipeBarrier<PIPE_V>();Cast(o,f,RoundMode::CAST_RINT,tile);PipeBarrier<PIPE_ALL>();DataCopy(go[row*cols+col],o,tile);PipeBarrier<PIPE_ALL>();
    }
}
extern "C" __global__ __aicore__ void geglu_single_output(GM_ADDR x,GM_ADDR out,uint32_t rows,uint32_t cols) {
    constexpr uint32_t tile=8192;
    TPipe pipe;TBuf<TPosition::VECCALC> ba,bb,bo,bf,bg,bh;
    pipe.InitBuffer(ba,tile*2);pipe.InitBuffer(bb,tile*2);pipe.InitBuffer(bo,tile*2);
    pipe.InitBuffer(bf,tile*4);pipe.InitBuffer(bg,tile*4);pipe.InitBuffer(bh,tile*4);
    auto a=ba.Get<bfloat16_t>();auto b=bb.Get<bfloat16_t>();auto o=bo.Get<bfloat16_t>();
    auto f=bf.Get<float>();auto g=bg.Get<float>();auto h=bh.Get<float>();
    GlobalTensor<bfloat16_t> gx,go;gx.SetGlobalBuffer((__gm__ bfloat16_t*)x);go.SetGlobalBuffer((__gm__ bfloat16_t*)out);
    uint32_t chunks=cols/tile;
    for(uint32_t chunk=GetBlockIdx();chunk<rows*chunks;chunk+=GetBlockNum()) {
        uint32_t row=chunk/chunks,col=(chunk%chunks)*tile;
        DataCopy(a,gx[row*2*cols+col],tile);DataCopy(b,gx[row*2*cols+cols+col],tile);PipeBarrier<PIPE_ALL>();
        Cast(f,a,RoundMode::CAST_NONE,tile);Cast(g,b,RoundMode::CAST_NONE,tile);PipeBarrier<PIPE_V>();
        Mul(h,g,g,tile);PipeBarrier<PIPE_V>();Mul(h,h,g,tile);PipeBarrier<PIPE_V>();Muls(h,h,0.044715f,tile);PipeBarrier<PIPE_V>();Add(h,h,g,tile);PipeBarrier<PIPE_V>();Muls(h,h,-1.5957691216057308f,tile);PipeBarrier<PIPE_V>();Exp(h,h,tile);PipeBarrier<PIPE_V>();Adds(h,h,1.0f,tile);PipeBarrier<PIPE_V>();Div(g,g,h,tile);PipeBarrier<PIPE_V>();Mul(f,f,g,tile);PipeBarrier<PIPE_V>();Cast(o,f,RoundMode::CAST_RINT,tile);PipeBarrier<PIPE_ALL>();DataCopy(go[row*cols+col],o,tile);
        // iter_14: the trailing PIPE_ALL is redundant -- the next chunk opens with its own
        // PIPE_ALL after the input DataCopy, and `o` is not read again before then. Only the
        // final chunk needs the drain, so it lives after the loop.
    }
    PipeBarrier<PIPE_ALL>();
}
// Vision FC1 bias + GELU, preserving the baseline's two BF16 round points:
// bf16(x + bias) first, then the CANN gelu_compute_v2 formula on that BF16
// value, rounded once more to BF16. One 8K tile per row; bias widened once.
#define NGF_ENQ_BG(ck) do { \
    uint32_t rr=(ck)/chunks,cc=((ck)%chunks)*tile; \
    uint32_t nn=(cc+tile<=cols)?tile:(cols-cc); \
    auto ga=aQ.AllocTensor<bfloat16_t>();DataCopy(ga,gx[rr*cols+cc],nn);aQ.EnQue(ga); \
} while(0)
extern "C" __global__ __aicore__ void fused_bias_gelu(GM_ADDR x,GM_ADDR bias,GM_ADDR out,uint32_t rows,uint32_t cols) {
    constexpr uint32_t tile=8192;
    constexpr int32_t DEPTH=2;
    uint32_t chunks=(cols+tile-1)/tile,total=rows*chunks,stride=GetBlockNum();
    TPipe pipe;
    TQue<QuePosition::VECIN,DEPTH> aQ;
    TQue<QuePosition::VECOUT,DEPTH> oQ;
    TBuf<TPosition::VECCALC> bbBuf,bAllBuf,fBuf,gBuf,hBuf;
    pipe.InitBuffer(aQ,DEPTH,tile*sizeof(bfloat16_t));
    pipe.InitBuffer(oQ,DEPTH,tile*sizeof(bfloat16_t));
    pipe.InitBuffer(bbBuf,tile*sizeof(bfloat16_t));
    pipe.InitBuffer(bAllBuf,cols*sizeof(float));
    pipe.InitBuffer(fBuf,tile*sizeof(float));
    pipe.InitBuffer(gBuf,tile*sizeof(float));
    pipe.InitBuffer(hBuf,tile*sizeof(float));
    auto bb=bbBuf.Get<bfloat16_t>();auto bAll=bAllBuf.Get<float>();
    auto f=fBuf.Get<float>();auto g=gBuf.Get<float>();auto h=hBuf.Get<float>();
    GlobalTensor<bfloat16_t> gx,gb,go;gx.SetGlobalBuffer((__gm__ bfloat16_t*)x);gb.SetGlobalBuffer((__gm__ bfloat16_t*)bias);go.SetGlobalBuffer((__gm__ bfloat16_t*)out);
    DataCopy(bb,gb[0],cols);PipeBarrier<PIPE_ALL>();Cast(bAll,bb,RoundMode::CAST_NONE,cols);PipeBarrier<PIPE_V>();
    uint32_t ck=GetBlockIdx();
    if(ck>=total) return;
    NGF_ENQ_BG(ck);
    for(;ck<total;ck+=stride) {
        auto a=aQ.DeQue<bfloat16_t>();
        uint32_t rr=ck/chunks,cc=((ck)%chunks)*tile,nn=(cc+tile<=cols)?tile:(cols-cc);
        Cast(f,a,RoundMode::CAST_NONE,nn);
        aQ.FreeTensor(a);
        uint32_t ahead=ck+stride;if(ahead<total) NGF_ENQ_BG(ahead);
        Add(f,f,bAll[cc],nn);
        Cast(bb,f,RoundMode::CAST_RINT,nn);
        Cast(f,bb,RoundMode::CAST_NONE,nn);
        Mul(g,f,f,nn);
        Mul(h,g,f,nn);
        Muls(h,h,0.044715f,nn);
        Add(h,h,f,nn);
        Muls(h,h,-1.5957691f,nn);
        Exp(h,h,nn);
        Adds(h,h,1.0f,nn);
        Div(g,f,h,nn);
        auto o=oQ.AllocTensor<bfloat16_t>();
        Cast(o,g,RoundMode::CAST_RINT,nn);oQ.EnQue(o);
        auto oo=oQ.DeQue<bfloat16_t>();
        DataCopy(go[rr*cols+cc],oo,nn);
        oQ.FreeTensor(oo);
    }
}
#undef NGF_ENQ_BG
// Pipelined single-output GeGLU: same tanh formula and BF16 rounding as
// geglu_single_output, with two-deep queues and one-chunk-ahead prefetch.
#define NGF_ENQ_GG(ck) do { \
    uint32_t rr=(ck)/chunks,cc=((ck)%chunks)*tile,nn=(cc+tile<=cols)?tile:(cols-cc); \
    auto ga=aQ.AllocTensor<bfloat16_t>();DataCopy(ga,gx[rr*2*cols+cc],nn);aQ.EnQue(ga); \
    auto gb=bQ.AllocTensor<bfloat16_t>();DataCopy(gb,gx[rr*2*cols+cols+cc],nn);bQ.EnQue(gb); \
} while(0)
extern "C" __global__ __aicore__ void geglu_single_v2(GM_ADDR x,GM_ADDR out,uint32_t rows,uint32_t cols) {
    constexpr uint32_t tile=4096;
    constexpr int32_t DEPTH=2;
    uint32_t chunks=(cols+tile-1)/tile,total=rows*chunks,stride=GetBlockNum();
    TPipe pipe;
    TQue<QuePosition::VECIN,DEPTH> aQ,bQ;
    TQue<QuePosition::VECOUT,DEPTH> oQ;
    TBuf<TPosition::VECCALC> fBuf,gBuf,hBuf;
    pipe.InitBuffer(aQ,DEPTH,tile*sizeof(bfloat16_t));
    pipe.InitBuffer(bQ,DEPTH,tile*sizeof(bfloat16_t));
    pipe.InitBuffer(oQ,DEPTH,tile*sizeof(bfloat16_t));
    pipe.InitBuffer(fBuf,tile*sizeof(float));
    pipe.InitBuffer(gBuf,tile*sizeof(float));
    pipe.InitBuffer(hBuf,tile*sizeof(float));
    auto f=fBuf.Get<float>();auto g=gBuf.Get<float>();auto h=hBuf.Get<float>();
    GlobalTensor<bfloat16_t> gx,go;gx.SetGlobalBuffer((__gm__ bfloat16_t*)x);go.SetGlobalBuffer((__gm__ bfloat16_t*)out);
    uint32_t ck=GetBlockIdx();
    if(ck>=total) return;
    NGF_ENQ_GG(ck);
    for(;ck<total;ck+=stride) {
        auto a=aQ.DeQue<bfloat16_t>();auto b=bQ.DeQue<bfloat16_t>();
        uint32_t rr=ck/chunks,cc=((ck)%chunks)*tile,nn=(cc+tile<=cols)?tile:(cols-cc);
        Cast(f,a,RoundMode::CAST_NONE,nn);Cast(g,b,RoundMode::CAST_NONE,nn);
        aQ.FreeTensor(a);bQ.FreeTensor(b);
        uint32_t ahead=ck+stride;if(ahead<total) NGF_ENQ_GG(ahead);
        Mul(h,g,g,nn);Mul(h,h,g,nn);Muls(h,h,0.044715f,nn);Add(h,h,g,nn);
        Muls(h,h,-1.5957691216057308f,nn);Exp(h,h,nn);Adds(h,h,1.0f,nn);
        Div(g,g,h,nn);Mul(f,f,g,nn);
        auto o=oQ.AllocTensor<bfloat16_t>();Cast(o,f,RoundMode::CAST_RINT,nn);oQ.EnQue(o);
        auto oo=oQ.DeQue<bfloat16_t>();DataCopy(go[rr*cols+cc],oo,nn);oQ.FreeTensor(oo);
    }
}
#define NGF_ENQ_GG_F8(ck) do { \
    uint32_t rr=(ck)/chunks,cc=((ck)%chunks)*tile,nn=(cc+tile<=cols)?tile:(cols-cc); \
    auto ga=aQ.AllocTensor<bfloat16_t>();DataCopy(ga,gx[rr*2*cols+cc],nn);aQ.EnQue(ga); \
    auto gb=bQ.AllocTensor<bfloat16_t>();DataCopy(gb,gx[rr*2*cols+cols+cc],nn);bQ.EnQue(gb); \
} while(0)
// Same GeGLU as geglu_single_v2, but narrows straight to F8_E4M3 codes:
// out = cast(value). Removes the separate BF16 write + runtime cast /
// dynamic-quant of the MLP down-projection input.
extern "C" __global__ __aicore__ void geglu_single_out_f8_v2(
    GM_ADDR x,GM_ADDR out,uint32_t rows,uint32_t cols) {
    constexpr uint32_t tile=8192;
    constexpr int32_t DEPTH=2;
    uint32_t chunks=(cols+tile-1)/tile,total=rows*chunks,stride=GetBlockNum();
    TPipe pipe;
    TQue<QuePosition::VECIN,DEPTH> aQ,bQ;
    TQue<QuePosition::VECOUT,DEPTH> oQ;
    TBuf<TPosition::VECCALC> fBuf,gBuf,hBuf;
    pipe.InitBuffer(aQ,DEPTH,tile*sizeof(bfloat16_t));
    pipe.InitBuffer(bQ,DEPTH,tile*sizeof(bfloat16_t));
    pipe.InitBuffer(oQ,DEPTH,tile*sizeof(float8_e4m3_t));
    pipe.InitBuffer(fBuf,tile*sizeof(float));
    pipe.InitBuffer(gBuf,tile*sizeof(float));
    pipe.InitBuffer(hBuf,tile*sizeof(float));
    auto f=fBuf.Get<float>();auto g=gBuf.Get<float>();auto h=hBuf.Get<float>();
    GlobalTensor<bfloat16_t> gx;GlobalTensor<float8_e4m3_t> go;
    gx.SetGlobalBuffer((__gm__ bfloat16_t*)x);
    go.SetGlobalBuffer((__gm__ float8_e4m3_t*)out);
    uint32_t ck=GetBlockIdx();
    if(ck>=total) return;
    NGF_ENQ_GG_F8(ck);
    for(;ck<total;ck+=stride) {
        auto a=aQ.DeQue<bfloat16_t>();auto b=bQ.DeQue<bfloat16_t>();
        uint32_t rr=ck/chunks,cc=((ck)%chunks)*tile,nn=(cc+tile<=cols)?tile:(cols-cc);
        Cast(f,a,RoundMode::CAST_NONE,nn);Cast(g,b,RoundMode::CAST_NONE,nn);
        aQ.FreeTensor(a);bQ.FreeTensor(b);
        uint32_t ahead=ck+stride;if(ahead<total) NGF_ENQ_GG_F8(ahead);
        Mul(h,g,g,nn);Mul(h,h,g,nn);Muls(h,h,0.044715f,nn);Add(h,h,g,nn);
        Muls(h,h,-1.5957691216057308f,nn);Exp(h,h,nn);Adds(h,h,1.0f,nn);
        Div(g,g,h,nn);Mul(f,f,g,nn);
        // E4M3 has no inf: clamp before the narrowing cast so a rare outlier
        // saturates instead of turning into NaN.
        Mins(f,f,448.0f,nn);Maxs(f,f,-448.0f,nn);
        auto o=oQ.AllocTensor<float8_e4m3_t>();Cast(o,f,RoundMode::CAST_RINT,nn);oQ.EnQue(o);
        auto oo=oQ.DeQue<float8_e4m3_t>();DataCopy(go[rr*cols+cc],oo,nn);oQ.FreeTensor(oo);
    }
}
#undef NGF_ENQ_GG_F8
#undef NGF_ENQ_GG
#ifndef ASCENDC_CPU_DEBUG
extern "C" int launch_geglu(void* stream,void* x,void* out,uint32_t rows,uint32_t cols,uint32_t blocks) {if(cols==16384) {geglu_single_output<<<blocks,nullptr,stream>>>(x,out,rows,cols);} else {geglu_small_output<<<blocks,nullptr,stream>>>(x,out,rows,cols);} return 0;}
extern "C" int launch_geglu_v2_b(void* stream,void* x,void* out,uint32_t rows,uint32_t cols,uint32_t blocks) {geglu_single_v2<<<blocks,nullptr,stream>>>(x,out,rows,cols);return 0;}
extern "C" int launch_geglu_f8(void* stream,void* x,void* out,uint32_t rows,uint32_t cols,uint32_t blocks) {geglu_single_out_f8_v2<<<blocks,nullptr,stream>>>(x,out,rows,cols);return 0;}
extern "C" int launch_fused_bias_gelu(void* stream,void* x,void* bias,void* out,uint32_t rows,uint32_t cols,uint32_t blocks) {fused_bias_gelu<<<blocks,nullptr,stream>>>(x,bias,out,rows,cols);return 0;}
#endif

// RegBase fused vision FC1 bias + GELU + cast-only F8 epilogue.
// Replaces CANN Add(bf16) -> Gelu(bf16) -> Cast(F8) with one pass.
namespace vision_reg {
using namespace AscendC::Reg;
constexpr CastTrait castBf16ToF32 = {
    RegLayout::ZERO, SatMode::UNKNOWN, MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
constexpr CastTrait castF32ToBf16 = {
    RegLayout::ZERO, SatMode::NO_SAT, MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
constexpr CastTrait castF32ToFp8 = {
    RegLayout::ZERO, SatMode::NO_SAT, MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
constexpr uint32_t kVL = 64;
} // namespace vision_reg

extern "C" __global__ __aicore__ void vision_bias_gelu_f8_reg(
    GM_ADDR x,GM_ADDR bias,GM_ADDR out,uint32_t rows,uint32_t cols) {
    using namespace AscendC::Reg;
    using namespace vision_reg;
    TPipe pipe;
    constexpr int32_t DEPTH = 2;
    const uint32_t rowBytes = cols * sizeof(bfloat16_t);
    const uint32_t outBytes = cols * sizeof(float8_e4m3_t);
    const uint32_t outBufBytes = ((outBytes + 31u) / 32u) * 32u;
    TQue<QuePosition::VECIN, DEPTH> xQ;
    TQue<QuePosition::VECOUT, DEPTH> oQ;
    TBuf<TPosition::VECCALC> bb,bf;
    pipe.InitBuffer(xQ, DEPTH, rowBytes);
    pipe.InitBuffer(oQ, DEPTH, outBufBytes);
    pipe.InitBuffer(bb, 8608);
    pipe.InitBuffer(bf, 17216);
    auto lb = bb.Get<bfloat16_t>();
    auto lbf = bf.Get<float>();
    GlobalTensor<bfloat16_t> GX, GB;
    GlobalTensor<float8_e4m3_t> GO;
    GX.SetGlobalBuffer((__gm__ bfloat16_t*)x);
    GB.SetGlobalBuffer((__gm__ bfloat16_t*)bias);
    GO.SetGlobalBuffer((__gm__ float8_e4m3_t*)out);
    DataCopyPadExtParams<bfloat16_t> pad16{false, 0, 0, 0};
    DataCopyExtParams biasParams{1, (uint32_t)(cols * sizeof(bfloat16_t)), 0, 0, 0};
    DataCopyExtParams xParams{1, (uint32_t)rowBytes, 0, 0, 0};
    DataCopyExtParams oParams{1, (uint32_t)outBytes, 0, 0, 0};
    DataCopyPad(lb, GB, biasParams, pad16);
    PipeBarrier<PIPE_ALL>();
    __local_mem__ bfloat16_t* bp16 = (__local_mem__ bfloat16_t*)lb.GetPhyAddr();
    __local_mem__ float* bfp = (__local_mem__ float*)lbf.GetPhyAddr();
    const uint16_t nCh = (uint16_t)((cols + kVL - 1) / kVL);
    __VEC_SCOPE__ {
        RegTensor<bfloat16_t> b16;
        RegTensor<float> f;
        MaskReg p;
        uint32_t sreg = cols;
        for (uint16_t i = 0; i < nCh; ++i) {
            uint32_t off = (uint32_t)i * kVL;
            p = UpdateMask<float>(sreg);
            DataCopy<bfloat16_t, LoadDist::DIST_UNPACK_B16>(b16, bp16 + off);
            Cast<float, bfloat16_t, castBf16ToF32>(f, b16, p);
            DataCopy<float, StoreDist::DIST_NORM_B32>(bfp + off, f, p);
        }
    }
    PipeBarrier<PIPE_V>();
    uint32_t row = GetBlockIdx();
    if (row >= rows) return;
    {
        auto x0 = xQ.AllocTensor<bfloat16_t>();
        DataCopyPad(x0, GX[row * cols], xParams, pad16);
        xQ.EnQue(x0);
    }
    const uint32_t stride = GetBlockNum();
    for (; row < rows; row += stride) {
        auto xin = xQ.DeQue<bfloat16_t>();
        __local_mem__ bfloat16_t* xp = (__local_mem__ bfloat16_t*)xin.GetPhyAddr();
        uint32_t next = row + stride;
        if (next < rows) {
            auto xn = xQ.AllocTensor<bfloat16_t>();
            DataCopyPad(xn, GX[next * cols], xParams, pad16);
            xQ.EnQue(xn);
        }
        auto lo = oQ.AllocTensor<float8_e4m3_t>();
        __local_mem__ fp8_e4m3fn_t* op = (__local_mem__ fp8_e4m3fn_t*)lo.GetPhyAddr();
        __VEC_SCOPE__ {
            RegTensor<bfloat16_t> x16, t16;
            RegTensor<float> xf, bfv, h, g;
            RegTensor<fp8_e4m3fn_t> f8;
            MaskReg p;
            uint32_t sreg = cols;
            for (uint16_t i = 0; i < nCh; ++i) {
                uint32_t off = (uint32_t)i * kVL;
                p = UpdateMask<float>(sreg);
                DataCopy<bfloat16_t, LoadDist::DIST_UNPACK_B16>(x16, xp + off);
                Cast<float, bfloat16_t, castBf16ToF32>(xf, x16, p);
                DataCopy<float, LoadDist::DIST_NORM>(bfv, bfp + off);
                Add(g, xf, bfv, p);
                Mul(h, g, g, p);
                Mul(h, h, g, p);
                Muls(h, h, 0.044715f, p);
                Add(h, h, g, p);
                Muls(h, h, -1.5957691216057308f, p);
                Exp(h, h, p);
                Adds(h, h, 1.0f, p);
                Div(g, g, h, p);
                Mins(g, g, 448.0f, p);
                Maxs(g, g, -448.0f, p);
                Cast<fp8_e4m3fn_t, float, castF32ToFp8>(f8, g, p);
                DataCopy<fp8_e4m3fn_t, StoreDist::DIST_PACK4_B32>(op + off, f8, p);
            }
        }
        xQ.FreeTensor(xin);
        oQ.EnQue(lo);
        auto oo = oQ.DeQue<float8_e4m3_t>();
        DataCopyPad(GO[row * cols], oo, oParams);
        oQ.FreeTensor(oo);
    }
}
namespace r30 {
using namespace AscendC::Reg;
constexpr CastTrait castBf16ToF32 = {
    RegLayout::ZERO, SatMode::UNKNOWN, MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
constexpr CastTrait castF32ToBf16 = {
    RegLayout::ZERO, SatMode::NO_SAT, MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
constexpr CastTrait castF32ToFp8 = {
    RegLayout::ZERO, SatMode::SAT, MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
constexpr uint32_t kVL = 64;
constexpr int kAcolm = 1024;
} // namespace r30

// ---------------- RegBase double-buffered GeGLU -> F8 codes ----------------
#define R30_ENQ_GG(ck) do { \
    uint32_t rr=(ck)/chunks,cc=((ck)%chunks)*tile; \
    uint32_t nn=(cc+tile<=cols)?tile:(cols-cc); \
    auto ga=aQ.AllocTensor<bfloat16_t>();DataCopy(ga,gx[rr*2*cols+cc],nn);aQ.EnQue(ga); \
    auto gb=bQ.AllocTensor<bfloat16_t>();DataCopy(gb,gx[rr*2*cols+cols+cc],nn);bQ.EnQue(gb); \
} while(0)

extern "C" __global__ __aicore__ void geglu_f8_reg(
    GM_ADDR x, GM_ADDR out, uint32_t rows, uint32_t cols, uint32_t tile) {
    using namespace AscendC::Reg;
    using namespace r30;
    constexpr uint32_t kMaxTile = 16384;
    constexpr int32_t DEPTH = 2;
    uint32_t chunks = (cols + tile - 1) / tile;
    uint32_t total = rows * chunks;
    uint32_t stride = GetBlockNum();
    TPipe pipe;
    TQue<QuePosition::VECIN, DEPTH> aQ, bQ;
    TQue<QuePosition::VECOUT, DEPTH> oQ;
    pipe.InitBuffer(aQ, DEPTH, kMaxTile * sizeof(bfloat16_t));
    pipe.InitBuffer(bQ, DEPTH, kMaxTile * sizeof(bfloat16_t));
    pipe.InitBuffer(oQ, DEPTH, kMaxTile * sizeof(float8_e4m3_t));
    GlobalTensor<bfloat16_t> gx;
    GlobalTensor<float8_e4m3_t> go;
    gx.SetGlobalBuffer((__gm__ bfloat16_t*)x);
    go.SetGlobalBuffer((__gm__ float8_e4m3_t*)out);
    uint32_t ck = GetBlockIdx();
    if (ck >= total) return;
    R30_ENQ_GG(ck);
    for (; ck < total; ck += stride) {
        auto a = aQ.DeQue<bfloat16_t>();
        auto b = bQ.DeQue<bfloat16_t>();
        uint32_t rr = ck / chunks, cc = (ck % chunks) * tile;
        uint32_t nn = (cc + tile <= cols) ? tile : (cols - cc);
        __local_mem__ bfloat16_t* ap = (__local_mem__ bfloat16_t*)a.GetPhyAddr();
        __local_mem__ bfloat16_t* bp = (__local_mem__ bfloat16_t*)b.GetPhyAddr();
        auto o = oQ.AllocTensor<float8_e4m3_t>();
        __local_mem__ fp8_e4m3fn_t* op = (__local_mem__ fp8_e4m3fn_t*)o.GetPhyAddr();
        uint32_t ahead = ck + stride;
        __VEC_SCOPE__ {
            RegTensor<bfloat16_t> x16, y16;
            RegTensor<float> xf, yg, h;
            RegTensor<fp8_e4m3fn_t> f8;
            MaskReg p;
            uint32_t sreg = nn;
            uint32_t nch = (nn + kVL - 1) / kVL;
            for (uint16_t i = 0; i < (uint16_t)nch; ++i) {
                uint32_t off = (uint32_t)i * kVL;
                p = UpdateMask<float>(sreg);
                DataCopy<bfloat16_t, LoadDist::DIST_UNPACK_B16>(x16, ap + off);
                Cast<float, bfloat16_t, castBf16ToF32>(xf, x16, p);
                DataCopy<bfloat16_t, LoadDist::DIST_UNPACK_B16>(y16, bp + off);
                Cast<float, bfloat16_t, castBf16ToF32>(yg, y16, p);
                Mul(h, yg, yg, p);
                Mul(h, h, yg, p);
                Muls(h, h, 0.044715f, p);
                Add(h, h, yg, p);
                Muls(h, h, -1.5957691216057308f, p);
                Exp(h, h, p);
                Adds(h, h, 1.0f, p);
                Div(yg, yg, h, p);
                Mul(xf, xf, yg, p);
                Mins(xf, xf, 448.0f, p);
                Maxs(xf, xf, -448.0f, p);
                Cast<fp8_e4m3fn_t, float, castF32ToFp8>(f8, xf, p);
                DataCopy<fp8_e4m3fn_t, StoreDist::DIST_PACK4_B32>(op + off, f8, p);
            }
        }
        aQ.FreeTensor(a);
        bQ.FreeTensor(b);
        if (ahead < total) R30_ENQ_GG(ahead);
        oQ.EnQue(o);
        auto oo = oQ.DeQue<float8_e4m3_t>();
        DataCopy(go[rr * cols + cc], oo, nn);
        oQ.FreeTensor(oo);
    }
}
#undef R30_ENQ_GG


// Round-0032: single-launch BF16 Euler update (`out = bf16(bf16(state) + bf16(bf16(velocity) * dt))`).
// One block owns the tiny [50,32] action state; the two ACLNN launches it
// replaces (Muls then Add) cost ~5.3 us/step in graph replay, while this
// single AIV launch is ~1-2 us/step.
extern "C" __global__ __aicore__ void euler_update_bf16(GM_ADDR state, GM_ADDR velocity, GM_ADDR out, float dt) {
    constexpr uint32_t count = 50 * 32;
    TPipe pipe;
    TBuf<TPosition::VECCALC> bv, bs, bo, bfv, bfs;
    pipe.InitBuffer(bv, count * sizeof(bfloat16_t));
    pipe.InitBuffer(bs, count * sizeof(bfloat16_t));
    pipe.InitBuffer(bo, count * sizeof(bfloat16_t));
    pipe.InitBuffer(bfv, count * sizeof(float));
    pipe.InitBuffer(bfs, count * sizeof(float));
    auto v16 = bv.Get<bfloat16_t>();
    auto s16 = bs.Get<bfloat16_t>();
    auto o16 = bo.Get<bfloat16_t>();
    auto vf = bfv.Get<float>();
    auto sf = bfs.Get<float>();
    GlobalTensor<bfloat16_t> GV, GS, GO;
    GV.SetGlobalBuffer((__gm__ bfloat16_t*)velocity);
    GS.SetGlobalBuffer((__gm__ bfloat16_t*)state);
    GO.SetGlobalBuffer((__gm__ bfloat16_t*)out);
    DataCopy(v16, GV, count);
    DataCopy(s16, GS, count);
    PipeBarrier<PIPE_ALL>();
    Cast(vf, v16, RoundMode::CAST_NONE, count);
    Muls(vf, vf, dt, count);
    Cast(v16, vf, RoundMode::CAST_RINT, count);
    Cast(vf, v16, RoundMode::CAST_NONE, count);
    Cast(sf, s16, RoundMode::CAST_NONE, count);
    Add(vf, sf, vf, count);
    Cast(o16, vf, RoundMode::CAST_RINT, count);
    PipeBarrier<PIPE_ALL>();
    DataCopy(GO, o16, count);
    PipeBarrier<PIPE_ALL>();
}

#ifndef ASCENDC_CPU_DEBUG
extern "C" int launch_vision_bias_gelu_f8_reg(void* stream,void* x,void* bias,void* out,uint32_t rows,uint32_t cols,uint32_t blocks) {
    vision_bias_gelu_f8_reg<<<blocks,nullptr,stream>>>(x,bias,out,rows,cols);return 0;}
extern "C" int launch_geglu_f8_reg(void* stream, void* x, void* out, uint32_t rows, uint32_t cols, uint32_t tile, uint32_t blocks) {
    geglu_f8_reg<<<blocks, nullptr, stream>>>(x, out, rows, cols, tile); return 0; }
extern "C" int launch_euler_update_bf16(void* stream, void* state, void* velocity, void* out, float dt) {
    euler_update_bf16<<<1, nullptr, stream>>>((GM_ADDR)state, (GM_ADDR)velocity, (GM_ADDR)out, dt); return 0; }
#endif
