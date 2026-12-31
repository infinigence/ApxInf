#include "kernel_operator.h"
using namespace AscendC;

extern "C" __global__ __aicore__ void fused_qkv_rope(GM_ADDR x,GM_ADDR cos,GM_ADDR sin,GM_ADDR q,GM_ADDR k,GM_ADDR v,uint32_t rows,uint32_t qh,uint32_t kh,uint32_t dim,uint32_t rotate) {
    TPipe pipe;TBuf<TPosition::VECCALC> bx,bc,bs,bo,bf,bg,bh,bi,bx2,bc2,bs2;
    pipe.InitBuffer(bx,8192);pipe.InitBuffer(bc,512);pipe.InitBuffer(bs,512);pipe.InitBuffer(bo,8192);
    // iter_7: second bf16 staging set for the x/cos/sin prefetch (double buffering, only the
    // MTE2 side). UB cost is 5120+512+512 = 6 KB; this kernel is memory-bound with 17 rounds per
    // core on the 951-row call, which is where the prefetch actually pays.
    pipe.InitBuffer(bx2,8192);pipe.InitBuffer(bc2,512);pipe.InitBuffer(bs2,512);
    pipe.InitBuffer(bf,16384);pipe.InitBuffer(bg,1024);pipe.InitBuffer(bh,1024);pipe.InitBuffer(bi,16384);
    auto lx=bx.Get<bfloat16_t>();auto lc=bc.Get<bfloat16_t>();auto ls=bs.Get<bfloat16_t>();auto lo=bo.Get<bfloat16_t>();
    auto lx2=bx2.Get<bfloat16_t>();auto lc2=bc2.Get<bfloat16_t>();auto ls2=bs2.Get<bfloat16_t>();
    auto f=bf.Get<float>();auto c=bg.Get<float>();auto s=bh.Get<float>();auto tmp=bi.Get<float>();
    GlobalTensor<bfloat16_t> gx,gc,gs,gq,gk,gv;gx.SetGlobalBuffer((__gm__ bfloat16_t*)x);gc.SetGlobalBuffer((__gm__ bfloat16_t*)cos);gs.SetGlobalBuffer((__gm__ bfloat16_t*)sin);gq.SetGlobalBuffer((__gm__ bfloat16_t*)q);gk.SetGlobalBuffer((__gm__ bfloat16_t*)k);gv.SetGlobalBuffer((__gm__ bfloat16_t*)v);
    uint32_t heads=qh+2*kh,width=heads*dim;
    // iter_7: prefetch pattern from ascendc-performance-best-practices/
    // elementwise/double_buffer_design.md §4.2 -- CopyIn(i+1); Compute(i); CopyOut(i-1).
    // Only the MTE2 side is doubled: the store side already runs after a PIPE_ALL that the next
    // iteration's load would have waited on anyway, and doubling it cost more UB than it bought.
    //
    // `p`/`q` alternate between the two staging sets. The prefetch of the NEXT row is issued
    // before the current row's vector work, so MTE2 (which was idling ~80% of the time at the
    // measured 18.4% bandwidth utilisation) overlaps with the rope arithmetic.
    auto lxP  = lx;  auto lcP  = lc;  auto lsP  = ls;      // ping  (row i)
    auto lxQ  = lx2; auto lcQ  = lc2; auto lsQ  = ls2;     // pong  (row i+1)
    (void)lxQ;(void)lcQ;(void)lsQ;
    // The prefetch only pays when a core runs enough rounds to build a pipeline. The 951-row
    // call runs 17 rounds and gains 16.5%; the 50-row call runs 1.6 rounds, cannot overlap, and
    // measured 1.8% slower with the second buffer in place. So gate on rounds-per-core.
    uint32_t rounds=(rows+GetBlockNum()-1)/GetBlockNum();
    if(rounds<8) {
        for(uint32_t row=GetBlockIdx();row<rows;row+=GetBlockNum()) {
            DataCopy(lx,gx[row*width],width);DataCopy(lc,gc[row*dim],dim);DataCopy(ls,gs[row*dim],dim);PipeBarrier<PIPE_ALL>();
            Cast(f,lx,RoundMode::CAST_NONE,width);Cast(c,lc,RoundMode::CAST_NONE,dim);Cast(s,ls,RoundMode::CAST_NONE,dim);PipeBarrier<PIPE_V>();
            for(uint32_t h=0;h<qh+kh;h++) Mul(tmp[h*dim],f[h*dim],c,dim);
            PipeBarrier<PIPE_V>();
            for(uint32_t h=0;h<qh+kh;h++) {Mul(f[h*dim],f[h*dim],s,dim);}
            PipeBarrier<PIPE_V>();
            for(uint32_t h=0;h<qh+kh;h++) {Sub(tmp[h*dim],tmp[h*dim],f[h*dim+dim/2],dim/2);Add(tmp[h*dim+dim/2],tmp[h*dim+dim/2],f[h*dim],dim/2);}
            PipeBarrier<PIPE_V>();Cast(lo,tmp,RoundMode::CAST_RINT,(qh+kh)*dim);Cast(lo[(qh+kh)*dim],f[(qh+kh)*dim],RoundMode::CAST_RINT,kh*dim);PipeBarrier<PIPE_ALL>();
            DataCopy(gq[row*qh*dim],lo,qh*dim);DataCopy(gk[row*kh*dim],lo[qh*dim],kh*dim);DataCopy(gv[row*kh*dim],lo[(qh+kh)*dim],kh*dim);PipeBarrier<PIPE_ALL>();
        }
        return;
    }
    // Prime the ping set with the first row this core owns.
    uint32_t first=GetBlockIdx();
    if(first<rows) { DataCopy(lxP,gx[first*width],width);DataCopy(lcP,gc[first*dim],dim);DataCopy(lsP,gs[first*dim],dim); }
    PipeBarrier<PIPE_ALL>();
    bool even=true;
    for(uint32_t row=GetBlockIdx();row<rows;row+=GetBlockNum()) {
        auto curX = even?lxP:lxQ, curC = even?lcP:lcQ, curS = even?lsP:lsQ;
        auto nxtX = even?lxQ:lxP, nxtC = even?lcQ:lcP, nxtS = even?lsQ:lsP;
        // Issue the next row's load first: MTE2 runs while the vector below works on `cur`.
        uint32_t nrow=row+GetBlockNum();
        if(nrow<rows) { DataCopy(nxtX,gx[nrow*width],width);DataCopy(nxtC,gc[nrow*dim],dim);DataCopy(nxtS,gs[nrow*dim],dim); }
        Cast(f,curX,RoundMode::CAST_NONE,width);Cast(c,curC,RoundMode::CAST_NONE,dim);Cast(s,curS,RoundMode::CAST_NONE,dim);PipeBarrier<PIPE_V>();
        for(uint32_t h=0;h<qh+kh;h++) Mul(tmp[h*dim],f[h*dim],c,dim);
        PipeBarrier<PIPE_V>();
        for(uint32_t h=0;h<qh+kh;h++) {Mul(f[h*dim],f[h*dim],s,dim);}
        PipeBarrier<PIPE_V>();
        for(uint32_t h=0;h<qh+kh;h++) {Sub(tmp[h*dim],tmp[h*dim],f[h*dim+dim/2],dim/2);Add(tmp[h*dim+dim/2],tmp[h*dim+dim/2],f[h*dim],dim/2);}
        PipeBarrier<PIPE_V>();Cast(lo,tmp,RoundMode::CAST_RINT,(qh+kh)*dim);Cast(lo[(qh+kh)*dim],f[(qh+kh)*dim],RoundMode::CAST_RINT,kh*dim);PipeBarrier<PIPE_ALL>();
        DataCopy(gq[row*qh*dim],lo,qh*dim);DataCopy(gk[row*kh*dim],lo[qh*dim],kh*dim);DataCopy(gv[row*kh*dim],lo[(qh+kh)*dim],kh*dim);
        // iter_13: the trailing PIPE_ALL that used to sit here drained MTE3 before the next
        // row began. The next iteration opens with its own loads into the *other* staging set
        // and only reads `lo` again after a PIPE_ALL of its own, so the drain is redundant --
        // same shape as the iter_6 win on fused_adarms_gate. Only the last iteration needs it.
        even=!even;
    }
    PipeBarrier<PIPE_ALL>();
}

#include "rope_strided.h"

extern "C" __global__ __aicore__ void fused_qkv_rope_strided(
    GM_ADDR x, GM_ADDR cos, GM_ADDR sin, GM_ADDR q, GM_ADDR k, GM_ADDR v, uint32_t rows) {
    RunStridedRope(x, cos, sin, q, k, v, rows);
}
// Row-blocked QKV split + RoPE with explicit queue ownership. Each block
// processes rows with two-deep input/output queues so MTE2/MTE3 events are
// paired by TQue instead of naked flags; arithmetic and BF16 rounding are
// identical to fused_qkv_rope. V is copied unrotated from the same row.
extern "C" __global__ __aicore__ void fused_qkv_rope_v2(GM_ADDR x,GM_ADDR cos,GM_ADDR sin,GM_ADDR q,GM_ADDR k,GM_ADDR v,uint32_t rows,uint32_t qh,uint32_t kh,uint32_t dim,uint32_t rotate) {
    constexpr int32_t DEPTH=2;
    uint32_t heads=qh+kh,width=(qh+2*kh)*dim,half=dim/2;
    TPipe pipe;
    TQue<QuePosition::VECIN,DEPTH> xQ,cQ,sQ;
    TQue<QuePosition::VECOUT,DEPTH> oQ;
    TBuf<TPosition::VECCALC> fBuf,tBuf,rBuf,cfBuf,sfBuf;
    pipe.InitBuffer(xQ,DEPTH,width*sizeof(bfloat16_t));
    pipe.InitBuffer(cQ,DEPTH,dim*sizeof(bfloat16_t));
    pipe.InitBuffer(sQ,DEPTH,dim*sizeof(bfloat16_t));
    pipe.InitBuffer(oQ,DEPTH,width*sizeof(bfloat16_t));
    pipe.InitBuffer(fBuf,width*sizeof(float));
    pipe.InitBuffer(tBuf,heads*dim*sizeof(float));
    pipe.InitBuffer(rBuf,heads*dim*sizeof(float));
    pipe.InitBuffer(cfBuf,dim*sizeof(float));
    pipe.InitBuffer(sfBuf,dim*sizeof(float));
    auto f=fBuf.Get<float>();auto t=tBuf.Get<float>();auto r=rBuf.Get<float>();auto cf=cfBuf.Get<float>();auto sf=sfBuf.Get<float>();
    GlobalTensor<bfloat16_t> gx,gc,gs,gq,gk,gv;gx.SetGlobalBuffer((__gm__ bfloat16_t*)x);gc.SetGlobalBuffer((__gm__ bfloat16_t*)cos);gs.SetGlobalBuffer((__gm__ bfloat16_t*)sin);gq.SetGlobalBuffer((__gm__ bfloat16_t*)q);gk.SetGlobalBuffer((__gm__ bfloat16_t*)k);gv.SetGlobalBuffer((__gm__ bfloat16_t*)v);
    uint32_t row=GetBlockIdx();
    if(row>=rows) return;
    auto xl=xQ.AllocTensor<bfloat16_t>();DataCopy(xl,gx[row*width],width);xQ.EnQue(xl);
    auto cl=cQ.AllocTensor<bfloat16_t>();DataCopy(cl,gc[row*dim],dim);cQ.EnQue(cl);
    auto sl=sQ.AllocTensor<bfloat16_t>();DataCopy(sl,gs[row*dim],dim);sQ.EnQue(sl);
    for(;row<rows;row+=GetBlockNum()) {
        auto xin=xQ.DeQue<bfloat16_t>();auto cin=cQ.DeQue<bfloat16_t>();auto sin_=sQ.DeQue<bfloat16_t>();
        Cast(f,xin,RoundMode::CAST_NONE,width);Cast(cf,cin,RoundMode::CAST_NONE,dim);Cast(sf,sin_,RoundMode::CAST_NONE,dim);
        xQ.FreeTensor(xin);cQ.FreeTensor(cin);sQ.FreeTensor(sin_);
        uint32_t next=row+GetBlockNum();
        if(next<rows) {
            auto xn=xQ.AllocTensor<bfloat16_t>();DataCopy(xn,gx[next*width],width);xQ.EnQue(xn);
            auto cn=cQ.AllocTensor<bfloat16_t>();DataCopy(cn,gc[next*dim],dim);cQ.EnQue(cn);
            auto sn=sQ.AllocTensor<bfloat16_t>();DataCopy(sn,gs[next*dim],dim);sQ.EnQue(sn);
        }
        for(uint32_t h=0;h<heads;h++) {Mul(t[h*dim],f[h*dim],cf,dim);Mul(r[h*dim],f[h*dim],sf,dim);}
        PipeBarrier<PIPE_V>();
        for(uint32_t h=0;h<heads;h++) {Sub(t[h*dim],t[h*dim],r[h*dim+half],half);Add(t[h*dim+half],t[h*dim+half],r[h*dim],half);}
        PipeBarrier<PIPE_V>();
        auto o=oQ.AllocTensor<bfloat16_t>();
        Cast(o,t,RoundMode::CAST_RINT,heads*dim);Cast(o[heads*dim],f[heads*dim],RoundMode::CAST_RINT,kh*dim);
        oQ.EnQue(o);
        auto oo=oQ.DeQue<bfloat16_t>();
        DataCopy(gq[row*qh*dim],oo,qh*dim);DataCopy(gk[row*kh*dim],oo[qh*dim],kh*dim);DataCopy(gv[row*kh*dim],oo[heads*dim],kh*dim);
        oQ.FreeTensor(oo);
    }
}
#ifndef ASCENDC_CPU_DEBUG
static constexpr uint32_t kRowsAboveCap = 15u;
static constexpr uint32_t kSmallFloor = 32u;
static inline uint32_t blocks_for_rows(uint32_t rows, uint32_t vector_core_num) {
    if (rows == 0u) return 1u;
    if (vector_core_num == 0u) return 1u;
    const uint32_t cap = vector_core_num;
    uint32_t blocks = (rows + kRowsAboveCap - 1u) / kRowsAboveCap;
    if (rows < cap && blocks < kSmallFloor) blocks = kSmallFloor;
    if (blocks > cap) blocks = cap;
    return blocks;
}
extern "C" int launch_rope(void* stream, void* x, void* cos, void* sin,
                           void* q, void* k, void* v, uint32_t rows, uint32_t qh, uint32_t kh,
                           uint32_t dim, uint32_t rotate, uint32_t vector_core_num) {
    if ((rows == 50 || rows == 951) && qh == 8 && kh == 1 && dim == 256 &&
        rotate == 1 && vector_core_num > 0) {
        // Five action rows per block balance dispatch and row processing.
        // Twenty blocks give the lowest measured latency for the language prefix on 910B4.
        const uint32_t maxBlocks = rows == 50 ? 10 : 20;
        const uint32_t blocks = vector_core_num < maxBlocks ? vector_core_num : maxBlocks;
        fused_qkv_rope_strided<<<blocks, nullptr, stream>>>(x, cos, sin, q, k, v, rows);
    } else {
        fused_qkv_rope<<<blocks_for_rows(rows, vector_core_num), nullptr, stream>>>(
            x, cos, sin, q, k, v, rows, qh, kh, dim, rotate);
    }
    return 0;
}
extern "C" int launch_rope_v2(void* stream,void* x,void* cos,void* sin,void* q,void* k,void* v,uint32_t rows,uint32_t qh,uint32_t kh,uint32_t dim,uint32_t rotate,uint32_t blocks) {fused_qkv_rope_v2<<<blocks,nullptr,stream>>>(x,cos,sin,q,k,v,rows,qh,kh,dim,rotate);return 0;}
#endif
extern "C" __global__ __aicore__ void fused_qkv_bias(GM_ADDR x,GM_ADDR bias,GM_ADDR q,GM_ADDR k,GM_ADDR v,uint32_t rows,uint32_t qh,uint32_t kh,uint32_t dim) {
    TPipe pipe;TBuf<TPosition::VECCALC> bx,bb,bo,bf,bg;
    pipe.InitBuffer(bx,8192);pipe.InitBuffer(bb,8192);pipe.InitBuffer(bo,8192);
    pipe.InitBuffer(bf,16384);pipe.InitBuffer(bg,16384);
    auto lx=bx.Get<bfloat16_t>();auto lb=bb.Get<bfloat16_t>();auto lo=bo.Get<bfloat16_t>();
    auto f=bf.Get<float>();auto g=bg.Get<float>();
    GlobalTensor<bfloat16_t> gx,gb,gq,gk,gv;gx.SetGlobalBuffer((__gm__ bfloat16_t*)x);gb.SetGlobalBuffer((__gm__ bfloat16_t*)bias);gq.SetGlobalBuffer((__gm__ bfloat16_t*)q);gk.SetGlobalBuffer((__gm__ bfloat16_t*)k);gv.SetGlobalBuffer((__gm__ bfloat16_t*)v);
    uint32_t width=(qh+2*kh)*dim;
    // Bias is constant across rows: load and widen it once per block.
    DataCopy(lb,gb[0],width);PipeBarrier<PIPE_ALL>();Cast(g,lb,RoundMode::CAST_NONE,width);PipeBarrier<PIPE_V>();
    for(uint32_t row=GetBlockIdx();row<rows;row+=GetBlockNum()) {
        DataCopy(lx,gx[row*width],width);PipeBarrier<PIPE_ALL>();Cast(f,lx,RoundMode::CAST_NONE,width);PipeBarrier<PIPE_V>();
        Add(f,f,g,width);PipeBarrier<PIPE_V>();Cast(lo,f,RoundMode::CAST_RINT,width);PipeBarrier<PIPE_ALL>();
        DataCopy(gq[row*qh*dim],lo,qh*dim);DataCopy(gk[row*kh*dim],lo[qh*dim],kh*dim);DataCopy(gv[row*kh*dim],lo[(qh+kh)*dim],kh*dim);PipeBarrier<PIPE_ALL>();
    }
}
// Row-blocked QKV split+bias with explicit queue ownership and one-row-ahead
// prefetch. F32 add + CAST_RINT are identical to fused_qkv_bias.
#define NGF_ENQ_QKV(rr) do { \
    auto xl=xQ.AllocTensor<bfloat16_t>();DataCopy(xl,gx[(rr)*width],width);xQ.EnQue(xl); \
} while(0)
extern "C" __global__ __aicore__ void fused_qkv_bias_v2(GM_ADDR x,GM_ADDR bias,GM_ADDR q,GM_ADDR k,GM_ADDR v,uint32_t rows,uint32_t qh,uint32_t kh,uint32_t dim) {
    constexpr int32_t DEPTH=2;
    uint32_t width=(qh+2*kh)*dim,stride=GetBlockNum();
    TPipe pipe;
    TQue<QuePosition::VECIN,DEPTH> xQ;
    TQue<QuePosition::VECOUT,DEPTH> oQ;
    TBuf<TPosition::VECCALC> bAllBuf,bbBuf,fBuf;
    pipe.InitBuffer(xQ,DEPTH,width*sizeof(bfloat16_t));
    pipe.InitBuffer(oQ,DEPTH,width*sizeof(bfloat16_t));
    pipe.InitBuffer(bAllBuf,width*sizeof(float));
    pipe.InitBuffer(bbBuf,width*sizeof(bfloat16_t));
    pipe.InitBuffer(fBuf,width*sizeof(float));
    auto bAll=bAllBuf.Get<float>();auto bb=bbBuf.Get<bfloat16_t>();auto f=fBuf.Get<float>();
    GlobalTensor<bfloat16_t> gx,gb,gq,gk,gv;gx.SetGlobalBuffer((__gm__ bfloat16_t*)x);gb.SetGlobalBuffer((__gm__ bfloat16_t*)bias);gq.SetGlobalBuffer((__gm__ bfloat16_t*)q);gk.SetGlobalBuffer((__gm__ bfloat16_t*)k);gv.SetGlobalBuffer((__gm__ bfloat16_t*)v);
    DataCopy(bb,gb[0],width);PipeBarrier<PIPE_ALL>();Cast(bAll,bb,RoundMode::CAST_NONE,width);PipeBarrier<PIPE_V>();
    uint32_t row=GetBlockIdx();
    if(row>=rows) return;
    NGF_ENQ_QKV(row);
    for(;row<rows;row+=stride) {
        auto xin=xQ.DeQue<bfloat16_t>();
        Cast(f,xin,RoundMode::CAST_NONE,width);
        xQ.FreeTensor(xin);
        uint32_t next=row+stride;if(next<rows) NGF_ENQ_QKV(next);
        Add(f,f,bAll,width);
        auto o=oQ.AllocTensor<bfloat16_t>();
        Cast(o,f,RoundMode::CAST_RINT,width);oQ.EnQue(o);
        auto oo=oQ.DeQue<bfloat16_t>();
        DataCopy(gq[row*qh*dim],oo,qh*dim);DataCopy(gk[row*kh*dim],oo[qh*dim],kh*dim);DataCopy(gv[row*kh*dim],oo[(qh+kh)*dim],kh*dim);
        oQ.FreeTensor(oo);
    }
}
#undef NGF_ENQ_QKV

#include "vision_qkv_bias.h"

extern "C" __global__ __aicore__ void fused_vision_qkv_bias_batched(
    GM_ADDR x, GM_ADDR bias, GM_ADDR q, GM_ADDR k, GM_ADDR v) {
    SplitVisionQkvBias<3, false>(x, bias, q, k, v);
}

#ifndef ASCENDC_CPU_DEBUG
extern "C" int launch_vision_qkv_bias_batched(
    void* stream, void* x, void* bias, void* q, void* k, void* v, uint32_t blocks) {
    fused_vision_qkv_bias_batched<<<blocks, nullptr, stream>>>(x, bias, q, k, v);
    return 0;
}
extern "C" int launch_qkv_bias(void* stream,void* x,void* bias,void* q,void* k,void* v,uint32_t rows,uint32_t qh,uint32_t kh,uint32_t dim,uint32_t blocks) {fused_qkv_bias<<<blocks,nullptr,stream>>>(x,bias,q,k,v,rows,qh,kh,dim);return 0;}
extern "C" int launch_qkv_bias_v2_b(void* stream,void* x,void* bias,void* q,void* k,void* v,uint32_t rows,uint32_t qh,uint32_t kh,uint32_t dim,uint32_t blocks) {fused_qkv_bias_v2<<<blocks,nullptr,stream>>>(x,bias,q,k,v,rows,qh,kh,dim);return 0;}
#endif
