#pragma once

__aicore__ inline void ApplyGeglu(
    LocalTensor<float>& up, LocalTensor<float>& gate, LocalTensor<float>& tmp, uint32_t count) {
    Mul(tmp, gate, gate, count);
    Mul(tmp, tmp, gate, count);
    Muls(tmp, tmp, 0.044715f, count);
    Add(tmp, tmp, gate, count);
    Muls(tmp, tmp, -1.5957691216057308f, count);
    Exp(tmp, tmp, count);
    Adds(tmp, tmp, 1.0f, count);
    Div(gate, gate, tmp, count);
    Mul(up, up, gate, count);
}

#define NGF_ENQ_GG(ck) do { \
    uint32_t rr=(ck)/chunks,cc=((ck)%chunks)*tile,nn=(cc+tile<=cols)?tile:(cols-cc); \
    auto ga=aQ.AllocTensor<bfloat16_t>();DataCopy(ga,gx[rr*2*cols+cc],nn);aQ.EnQue(ga); \
    auto gb=bQ.AllocTensor<bfloat16_t>();DataCopy(gb,gx[rr*2*cols+cols+cc],nn);bQ.EnQue(gb); \
} while(0)
__aicore__ inline void RunPipelinedGeglu(GM_ADDR x,GM_ADDR out,uint32_t rows,uint32_t cols) {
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
        ApplyGeglu(f,g,h,nn);
        auto o=oQ.AllocTensor<bfloat16_t>();Cast(o,f,RoundMode::CAST_RINT,nn);oQ.EnQue(o);
        auto oo=oQ.DeQue<bfloat16_t>();DataCopy(go[rr*cols+cc],oo,nn);oQ.FreeTensor(oo);
    }
}
#undef NGF_ENQ_GG
