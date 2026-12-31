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
#undef NGF_ENQ_GG
#ifndef ASCENDC_CPU_DEBUG
extern "C" int launch_geglu(void* stream,void* x,void* out,uint32_t rows,uint32_t cols,uint32_t blocks) {if(cols==16384) {geglu_single_output<<<blocks,nullptr,stream>>>(x,out,rows,cols);} else {geglu_small_output<<<blocks,nullptr,stream>>>(x,out,rows,cols);} return 0;}
extern "C" int launch_geglu_v2_b(void* stream,void* x,void* out,uint32_t rows,uint32_t cols,uint32_t blocks) {geglu_single_v2<<<blocks,nullptr,stream>>>(x,out,rows,cols);return 0;}
extern "C" int launch_fused_bias_gelu(void* stream,void* x,void* bias,void* out,uint32_t rows,uint32_t cols,uint32_t blocks) {fused_bias_gelu<<<blocks,nullptr,stream>>>(x,bias,out,rows,cols);return 0;}
#endif
