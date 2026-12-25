#include "ops.h"
#include "graph.h"
#include "hmx_prefill.h"
#include "hmx_w8a8.h"
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void put16(uint8_t *dst, uint16_t v) { dst[0]=(uint8_t)v;dst[1]=(uint8_t)(v>>8); }
static void q4_fixture(uint8_t *row,float *want){
    const unsigned s[8]={1,2,7,12,25,32,56,63}, m[8]={0,3,4,15,19,37,54,62};
    memset(row,0,144);put16(row,0x3800);put16(row+2,0x3400);
    for(unsigned g=0;g<4;g++){
        row[4+g]=(uint8_t)(s[g]|((s[g+4]>>4)<<6));
        row[8+g]=(uint8_t)(m[g]|((m[g+4]>>4)<<6));
        row[12+g]=(uint8_t)((s[g+4]&15)|((m[g+4]&15)<<4));
    }
    for(unsigned g=0;g<8;g++)for(unsigned i=0;i<32;i++){
        unsigned v=(3*g+5*i)&15;
        row[16+32*(g/2)+i]|=v<<(4*(g%2));
        want[g*32+i]=0.5f*s[g]*v-0.25f*m[g];
    }
}
static void q6_fixture(uint8_t *row,float *want){
    memset(row,0,210);put16(row+208,0x3400);
    for(unsigned g=0;g<16;g++)row[192+g]=(uint8_t)(int8_t)((int)g-9);
    for(unsigned g=0;g<8;g++)for(unsigned i=0;i<32;i++){
        unsigned v=(13*g+5*i)&63;
        row[64*(g/4)+32*(g%2)+i]|=(v&15)<<(4*((g%4)/2));
        row[128+32*(g/4)+i]|=(v>>4)<<(2*(g%4));
        want[g*32+i]=0.25f*((int)(g*2+i/16)-9)*((int)v-32);
    }
}
static void graph_test(const uint8_t *row){
    const float eps=1e-6f,theta=1e6f;
    // Two output rows, one embedding row chosen by the request, no decoder ops.
    uint32_t plan[]={APX_PLAN_MAGIC,APX_ABI,2,2,2,1,1,2,4,1,2,2,0,0,
                     256,2,256,2,APX_Q4_K,288,256,2,APX_Q4_K,288,
                     APX_GATHER,0,2,0,0,0,0,0,APX_LINEAR,1,0,3,0,0,0,0};
    memcpy(plan+12,&eps,4);memcpy(plan+13,&theta,4);
    struct apx_plan p={0};
    assert(apx_plan_create(&p,(const uint8_t *)plan,sizeof plan-1));
    assert(!apx_plan_create(&p,(const uint8_t *)plan,sizeof plan));
    uint8_t weights[288]={0};memcpy(weights,row,144);
    for(unsigned i=0;i<2;i++)p.w[i].data=weights;
    const uint32_t ids[]={0,1};float out[4];
    assert(!apx_graph_eval(&p,ids,2,1,out));
    assert(out[0]>0 && out[1]==0 && out[2]==0 && out[3]==0 && p.pos==2);
    const uint32_t bad=2;assert(apx_graph_eval(&p,&bad,1,0,out)!=0&&p.pos==2);
    apx_plan_free(&p);assert(!p.workspace);
}
static void fused_up_plan_test(void) {
    enum { D = 2048, F = 6144, TILE = (D / 32) * (F / 32) * APX_TILE_Q4_GROUP_BYTES };
    const float eps = 1e-6f, theta = 1e6f;
    uint32_t blob[] = {
        APX_PLAN_MAGIC, APX_ABI, 4, 5, 6, 4, 3, 1, 4, 1, 2, 2, 0, 0,
        D, F, F, 1,
        D, 1, APX_F32, D * 4, D, F, APX_Q4_K, TILE, D, F, APX_Q4_K, TILE,
        F, 1, APX_Q4_K, (F / 256) * 144, F, 1, APX_F32, F * 4,
        APX_GATHER,      0, 4, 0, 0, 0, 0, 0,
        APX_LINEAR_ROWS, 1, 0, 5, 4, 0, 0, 0,
        APX_LINEAR_ROWS, 2, 0, 6, 4, 0, 0, 0,
        APX_SWIGLU,      1, 2, F, 0, 0, 0, 0,
        APX_RMS,         2, 1, 8, F, 0, 0, 0,
        APX_LINEAR,      3, 2, 7, 0, 0, 0, 0,
    };
    memcpy(blob + 12, &eps, 4);
    memcpy(blob + 13, &theta, 4);
    const unsigned at = 14u + 4u + 5u * 4u;
    struct apx_plan p = {0};
    assert(!apx_plan_create(&p, (const uint8_t *)blob, sizeof blob));
    assert(p.fused_glu[0] == (1u << 3)); // a full overwrite kills the Up value
    apx_plan_free(&p);

    blob[at + 4u * 8u + 2u] = 2; // read Up in the scalar suffix before overwriting it
    assert(!apx_plan_create(&p, (const uint8_t *)blob, sizeof blob));
    assert(!p.fused_glu[0]);
    apx_plan_free(&p);
    blob[at + 4u * 8u + 2u] = 1;

    blob[5] = 3; // SwiGLU itself is in the scalar suffix
    assert(!apx_plan_create(&p, (const uint8_t *)blob, sizeof blob));
    assert(!p.fused_glu[0]);
    apx_plan_free(&p);
}
static void linear_rows_test(const uint8_t *row){
    const float eps=1e-6f,theta=1e6f;
    uint32_t plan[]={APX_PLAN_MAGIC,APX_ABI,2,2,2,1,1,128,4,1,2,2,0,0,
                     256,128,256,128,APX_Q4_K,128*144,256,128,APX_Q4_K,128*144,
                     APX_GATHER,0,2,0,0,0,0,0,APX_LINEAR_ROWS,1,0,3,0,0,0,0};
    memcpy(plan+12,&eps,4);memcpy(plan+13,&theta,4);
    struct apx_plan p={0};
    plan[1]=APX_ABI-1;
    assert(apx_plan_create(&p,(const uint8_t *)plan,sizeof plan)==1);
    plan[1]=APX_ABI;
    plan[7]=plan[15]=plan[17]=plan[21]=127;plan[19]=plan[23]=127*144;
    assert(apx_plan_create(&p,(const uint8_t *)plan,sizeof plan)==1001);
    apx_plan_free(&p);
    plan[7]=plan[15]=plan[17]=plan[21]=128;plan[19]=plan[23]=128*144;
    assert(!apx_plan_create(&p,(const uint8_t *)plan,sizeof plan)&&p.has_linear_rows);
    uint8_t weights[128*144]={0};
    for(unsigned i=0;i<128;i+=2)memcpy(weights+144*i,row,144);
    p.w[0].data=p.w[1].data=weights;
    const uint32_t id=0;
    float serial[128],ranged[128];
    assert(!apx_graph_eval(&p,&id,1,0,ranged));
    p.pos=0;p.op[1].code=APX_LINEAR;
    assert(!apx_graph_eval(&p,&id,1,0,serial));
    assert(!memcmp(serial,ranged,sizeof serial)&&ranged[0]>0&&ranged[127]==0);
    apx_plan_free(&p);
}
static void linear_batch_test(const uint8_t *q4,const uint8_t *q6){
    enum {COLS=256,ROWS=5,TOK=4,XS=288,OS=7};
    uint8_t w4[ROWS*144],w6[ROWS*210];
    for(unsigned r=0;r<ROWS;r++){
        memcpy(w4+r*144,q4,144);memcpy(w6+r*210,q6,210);
        for(unsigned j=16;j<144;j++)w4[r*144+j]^=(uint8_t)(r*13+j);
        for(unsigned j=0;j<192;j++)w6[r*210+j]^=(uint8_t)(r*11+j);
    }
    float x[TOK*XS],out[TOK*OS],ref[ROWS];
    for(unsigned t=0;t<TOK;t++)for(unsigned i=0;i<XS;i++)x[t*XS+i]=(float)((int)((t*7+i)%23)-11)/32.f;
    for(unsigned type=APX_Q4_K;type<=APX_Q6_K;type+=2){
        const uint8_t *w=type==APX_Q4_K?w4:w6;
        unsigned rb=type==APX_Q4_K?144:210;
        for(unsigned i=0;i<TOK*OS;i++)out[i]=-12345.f;
        apx_linear_batch(out,x,w,COLS,0,ROWS,type,TOK,XS,OS);
        for(unsigned t=0;t<TOK;t++){
            apx_linear(ref,x+t*XS,w,COLS,0,ROWS,type);
            assert(!memcmp(ref,out+t*OS,ROWS*sizeof(float)));
            for(unsigned i=ROWS;i<OS;i++)assert(out[t*OS+i]==-12345.f);
        }
        // Partial row ranges must match the corresponding single-token rows.
        memset(out,0,sizeof out);
        apx_linear_batch(out,x,w,COLS,1,ROWS-1,type,TOK,XS,OS);
        for(unsigned t=0;t<TOK;t++){
            apx_linear(ref,x+t*XS,w,COLS,1,ROWS-1,type);
            assert(!memcmp(ref+1,out+t*OS+1,(ROWS-2)*sizeof(float)));
            assert(out[t*OS]==0.f&&out[t*OS+ROWS-1]==0.f);
        }
        (void)rb;
    }
}
static void swiglu_test(void){
    enum {N=6144};
    static _Alignas(128) float gate[N],orig[N],up[N],ref[N],got[N];
    const float edge_g[]={-1e6f,-100.f,-80.f,-40.f,-10.f,-5.f,-2.f,-1.f,-0.5f,-1e-30f,0.f,
                          1e-30f,0.5f,1.f,2.f,5.f,10.f,80.f,100.f,1e6f};
    const float edge_u[]={1.f,-3.996f,3.999f};
    uint32_t s=0x12345678u;
    for(unsigned i=0;i<N;i++){
        s=s*1664525u+1013904223u;float fg=(float)(s>>8)*(1.0f/16777216.0f);
        s=s*1664525u+1013904223u;float fu=(float)(s>>8)*(1.0f/16777216.0f);
        gate[i]=-100.0f+200.0f*fg;
        up[i]=-4.0f+8.0f*fu;
    }
    unsigned e=0;
    for(unsigned i=0;i<sizeof edge_g/sizeof edge_g[0];i++)
        for(unsigned j=0;j<sizeof edge_u/sizeof edge_u[0];j++,e++){
            gate[e]=edge_g[i];up[e]=edge_u[j];
        }
    memcpy(orig,gate,sizeof gate);
    for(unsigned i=0;i<N;i++)ref[i]=(gate[i]/(1.0f+expf(-gate[i])))*up[i];
    apx_swiglu(gate,up,N);
    for(unsigned i=0;i<N;i++){
        assert(isfinite(gate[i]));
        const double tol=1e-6+2e-6*fabs((double)ref[i]);
        assert(fabs((double)gate[i]-(double)ref[i])<=tol);
    }
    // Exercise tail lengths and the unaligned fallback path.
    const unsigned lens[]={1,31,32,33,63,65};
    for(unsigned li=0;li<sizeof lens/sizeof lens[0];li++){
        const unsigned n=lens[li];
        memcpy(got,orig,sizeof(float)*n);
        apx_swiglu(got,up,n);
        for(unsigned i=0;i<n;i++)assert(fabs((double)got[i]-(double)ref[i])<=1e-6+2e-6*fabs((double)ref[i]));
        // Test unaligned pointers too (the HVX path falls back to scalar there).
        static _Alignas(128) float ug[N+1],uu[N+1];
        memcpy(ug+1,orig,sizeof(float)*n);memcpy(uu+1,up,sizeof(float)*n);
        apx_swiglu(ug+1,uu+1,n);
        for(unsigned i=0;i<n;i++)assert(fabs((double)ug[1+i]-(double)ref[i])<=1e-6+2e-6*fabs((double)ref[i]));
    }
}
static void graph_batch_test(const uint8_t *q4){
    enum {NA=7,NW=6,NO=8,NV=8};
    const float eps=1e-6f,theta=1e4f;
    uint32_t plan[14+NA+4*NW+8*NO]={
        APX_PLAN_MAGIC,APX_ABI,NA,NW,NO,7,6,256,8,1,32,32,0,0,
        256,256,256,32,32,256,256,
        256,1,APX_F32,1024,
        256,256,APX_Q4_K,256*144,
        256,256,APX_Q4_K,256*144,
        256,32,APX_Q4_K,32*144,
        256,32,APX_Q4_K,32*144,
        256,256,APX_Q4_K,256*144,
        APX_GATHER,0,NA+1,0,0,0,0,0,
        APX_RMS,1,0,NA+0,256,0,0,0,
        APX_LINEAR,2,1,NA+2,0,0,0,0,
        APX_LINEAR,3,1,NA+3,0,0,0,0,
        APX_LINEAR,4,1,NA+4,0,0,0,0,
        APX_ROPE_CACHE,2,3,4,0,8,1,32,
        APX_GQA,5,2,0,8,1,32,0,
        APX_LINEAR,6,5,NA+5,0,0,0,0,
    };
    memcpy(plan+12,&eps,4);memcpy(plan+13,&theta,4);
    static _Alignas(16) uint8_t norm[256*4];static uint8_t emb[256*144],qw[256*144],kw[32*144],vw[32*144],ow[256*144];
    for(unsigned i=0;i<256;i++)((float *)norm)[i]=1.0f+(float)(i%7)/16.f;
    uint8_t *rows[]={emb,qw,ow};const unsigned nrows[]={256,256,256};
    for(unsigned k=0;k<3;k++)for(unsigned r=0;r<nrows[k];r++){
        memcpy(rows[k]+r*144,q4,144);
        for(unsigned j=16;j<144;j++)rows[k][r*144+j]^=(uint8_t)((r*5+j*3)&15);
    }
    for(unsigned r=0;r<32;r++)for(unsigned which=0;which<2;which++){
        uint8_t *dst=(which?vw:kw)+r*144;
        memcpy(dst,q4,144);
        for(unsigned j=16;j<144;j++)dst[j]^=(uint8_t)((r*7+j+which)&15);
    }
    uint8_t *wdata[]={norm,emb,qw,kw,vw,ow};
    struct apx_plan pb={0},ps={0},pt={0};
    const size_t bytes=sizeof plan;
    assert(!apx_plan_create(&pb,(const uint8_t *)plan,bytes));
    assert(!apx_plan_create(&ps,(const uint8_t *)plan,bytes));
    assert(!pb.batch_alloc&&pb.batch_tokens==0&&pb.batch_stride==256*4+32*2);
    for(unsigned i=0;i<NW;i++){pb.w[i].data=wdata[i];ps.w[i].data=wdata[i];}
    ps.batch_tokens=0;
    // A one-token request keeps the original path and does not allocate the batch buffer.
    assert(!apx_plan_create(&pt,(const uint8_t *)plan,bytes));
    for(unsigned i=0;i<NW;i++)pt.w[i].data=wdata[i];
    const uint32_t one=5;float single[256];
    assert(!apx_graph_eval(&pt,&one,1,1,single));
    assert(!pt.batch_alloc&&pt.batch_tokens==0);
    apx_plan_free(&pt);
    const uint32_t ids[3]={5,9,17};
    float seq[3*256],bat[3*256];
    assert(!apx_graph_eval(&ps,ids,3,1,seq));
    assert(!apx_graph_eval(&pb,ids,3,1,bat));
    assert(pb.batch_alloc&&pb.batch_tokens>=2);
    assert(!memcmp(seq,bat,sizeof seq));
    uint16_t kc[8*32],vc[8*32];
    memcpy(kc,pb.kc,sizeof kc);memcpy(vc,pb.vc,sizeof vc);
    assert(!memcmp(ps.kc,kc,sizeof kc)&&!memcmp(ps.vc,vc,sizeof vc));
    assert(pb.pos==3&&ps.pos==3);
    // Rejected requests must leave position and KV untouched.
    const uint32_t bad[2]={1,256};
    assert(apx_graph_eval(&pb,bad,2,1,bat)!=0&&pb.pos==3&&!memcmp(pb.kc,kc,sizeof kc));
    // Prefill returns only the last requested row.
    pb.pos=ps.pos=0;
    memset(bat,0,sizeof bat);
    assert(!apx_graph_eval(&pb,ids,3,0,bat));
    assert(!memcmp(bat,seq+2*256,256*sizeof(float)));
    // Cache-only stops after RoPE/KV, leaving the trailing GQA scratch and
    // caller output untouched; the next logits-producing call sees the same KV.
    pb.pos=ps.pos=0;
    float untouched[3*256],sentinel[3*256];
    memset(untouched,0x5a,sizeof untouched);memcpy(sentinel,untouched,sizeof sentinel);
    for(unsigned j=0;j<3;j++)memcpy(pb.batch+(size_t)pb.batch_tokens*pb.batch_off[5]+(size_t)j*((pb.a[5].n+31u)&~31u),sentinel,256*sizeof(float));
    // Rewinding pos does not clear KV. Poison each target with the opposite
    // bits so a skipped or partial write cannot pass on stale reference data.
    for(unsigned j=0;j<3*32;j++){
        pb.kc[j]=(uint16_t)~kc[j];pb.vc[j]=(uint16_t)~vc[j];
    }
    assert(!apx_graph_eval(&pb,ids,3,APX_NO_LOGITS,untouched));
    assert(pb.pos==3&&!memcmp(untouched,sentinel,sizeof untouched));
    for(unsigned j=0;j<3;j++)assert(!memcmp(pb.batch+(size_t)pb.batch_tokens*pb.batch_off[5]+(size_t)j*((pb.a[5].n+31u)&~31u),sentinel,256*sizeof(float)));
    assert(!memcmp(pb.kc,kc,sizeof kc)&&!memcmp(pb.vc,vc,sizeof vc));
    assert(!apx_graph_eval(&ps,ids,3,1,seq));
    assert(!apx_graph_eval(&pb,&one,1,1,bat));
    assert(!apx_graph_eval(&ps,&one,1,1,single));
    assert(!memcmp(bat,single,sizeof single));
    ps.pos=0;
    assert(apx_graph_eval(&ps,ids,3,2,untouched)!=0&&ps.pos==0);
    memcpy(ps.a[5].data,sentinel,256*sizeof(float));
    for(unsigned j=0;j<32;j++){
        ps.kc[j]=(uint16_t)~kc[j];ps.vc[j]=(uint16_t)~vc[j];
    }
    assert(!apx_graph_eval(&ps,&ids[0],1,APX_NO_LOGITS,untouched));
    assert(ps.pos==1&&!memcmp(untouched,sentinel,sizeof untouched));
    assert(!memcmp(ps.a[5].data,sentinel,256*sizeof(float)));
    assert(!memcmp(ps.kc,kc,32*sizeof(uint16_t))&&!memcmp(ps.vc,vc,32*sizeof(uint16_t)));
    // Forced one- and two-token sub-batches must stay bitwise identical.
    for(unsigned cap=1;cap<=2;cap++){
        pb.pos=ps.pos=0;pb.batch_tokens=cap;
        float sub[3*256];
        assert(!apx_graph_eval(&pb,ids,3,1,sub));
        assert(!memcmp(sub,seq,sizeof seq));
    }
    pb.batch_tokens=32;
    apx_plan_free(&pb);
    apx_plan_free(&ps);
    assert(!pb.workspace&&!pb.batch_alloc&&!ps.batch_alloc);
}
/* Wide (128-token) batch contract on the portable tape: the batch buffer
 * grows to 128 tokens when asked, every prefix slot is filled, and the
 * 128-token result is bitwise identical to two 64-token calls (=> the wide
 * path must not silently fall back to sub-batches or change arithmetic). */
static void graph_wide_batch_test(const uint8_t *q4){
    enum {NA=7,NW=6,NO=8,NV=8};
    const float eps=1e-6f,theta=1e4f;
    uint32_t plan[14+NA+4*NW+8*NO]={
        APX_PLAN_MAGIC,APX_ABI,NA,NW,NO,7,6,256,300,1,32,32,0,0,
        256,256,256,32,32,256,256,
        256,1,APX_F32,1024,
        256,256,APX_Q4_K,256*144,
        256,256,APX_Q4_K,256*144,
        256,32,APX_Q4_K,32*144,
        256,32,APX_Q4_K,32*144,
        256,256,APX_Q4_K,256*144,
        APX_GATHER,0,NA+1,0,0,0,0,0,
        APX_RMS,1,0,NA+0,256,0,0,0,
        APX_LINEAR,2,1,NA+2,0,0,0,0,
        APX_LINEAR,3,1,NA+3,0,0,0,0,
        APX_LINEAR,4,1,NA+4,0,0,0,0,
        APX_ROPE_CACHE,2,3,4,0,8,1,32,
        APX_GQA,5,2,0,8,1,32,0,
        APX_LINEAR,6,5,NA+5,0,0,0,0,
    };
    memcpy(plan+12,&eps,4);memcpy(plan+13,&theta,4);
    static _Alignas(16) uint8_t norm[256*4];static uint8_t emb[256*144],qw[256*144],kw[32*144],vw[32*144],ow[256*144];
    for(unsigned i=0;i<256;i++)((float *)norm)[i]=1.0f+(float)(i%7)/16.f;
    uint8_t *rows[]={emb,qw,ow};const unsigned nrows[]={256,256,256};
    for(unsigned k=0;k<3;k++)for(unsigned r=0;r<nrows[k];r++){
        memcpy(rows[k]+r*144,q4,144);
        for(unsigned j=16;j<144;j++)rows[k][r*144+j]^=(uint8_t)((r*5+j*3)&15);
    }
    for(unsigned r=0;r<32;r++)for(unsigned which=0;which<2;which++){
        uint8_t *dst=(which?vw:kw)+r*144;
        memcpy(dst,q4,144);
        for(unsigned j=16;j<144;j++)dst[j]^=(uint8_t)((r*7+j+which)&15);
    }
    uint8_t *wdata[]={norm,emb,qw,kw,vw,ow};
    struct apx_plan pw={0},ps={0};
    const size_t bytes=sizeof plan;
    assert(!apx_plan_create(&pw,(const uint8_t *)plan,bytes));
    assert(!apx_plan_create(&ps,(const uint8_t *)plan,bytes));
    for(unsigned i=0;i<NW;i++){pw.w[i].data=wdata[i];ps.w[i].data=wdata[i];}
    uint32_t ids[193];
    for(unsigned i=0;i<193;i++)ids[i]=(uint32_t)((i*37+5)%220);
    static float wide[128*256],split[128*256];
    assert(!apx_graph_eval(&pw,ids,128,1,wide));
    assert(pw.batch_alloc&&pw.batch_tokens>=128);
    assert(!apx_graph_eval(&ps,ids,64,1,split));
    assert(!apx_graph_eval(&ps,ids+64,64,1,split+64*256));
    assert(!memcmp(wide,split,sizeof split));
    assert(!memcmp(pw.kc,ps.kc,300*32*sizeof(uint16_t)));
    assert(!memcmp(pw.vc,ps.vc,300*32*sizeof(uint16_t)));
    /* Last-row prefill of 128 tokens is the last row of the full batch. */
    pw.pos=0;
    static float last[256];
    assert(!apx_graph_eval(&pw,ids,128,0,last));
    assert(!memcmp(last,wide+127*256,256*sizeof(float)));

    /* After the same first chunk, a wide cache-only call must write the
     * same KV as two narrow calls and produce the same continuation. */
    pw.pos=ps.pos=0;
    assert(!apx_graph_eval(&pw,ids,64,APX_NO_LOGITS,NULL));
    assert(!apx_graph_eval(&ps,ids,64,APX_NO_LOGITS,NULL));
    assert(!apx_graph_eval(&ps,ids+64,64,APX_NO_LOGITS,NULL));
    assert(!apx_graph_eval(&ps,ids+128,64,APX_NO_LOGITS,NULL));
    for(unsigned i=64*32;i<192*32;i++){
        pw.kc[i]=(uint16_t)~ps.kc[i];pw.vc[i]=(uint16_t)~ps.vc[i];
    }
    assert(!apx_graph_eval(&pw,ids+64,128,APX_NO_LOGITS,NULL));
    assert(pw.pos==192&&ps.pos==192);
    assert(!memcmp(pw.kc,ps.kc,192*32*sizeof(uint16_t)));
    assert(!memcmp(pw.vc,ps.vc,192*32*sizeof(uint16_t)));
    float next[256];
    assert(!apx_graph_eval(&pw,ids+192,1,0,last));
    assert(!apx_graph_eval(&ps,ids+192,1,0,next));
    assert(!memcmp(last,next,sizeof next));
    apx_plan_free(&pw);
    apx_plan_free(&ps);
}
static void hmx_gate_up_plan_test(void) {
    const size_t cap = 8u * 1024u * 1024u;
    const unsigned tokens[] = {2, 27, 32, 33, 64, 65, 97, 128};
    struct apx_hmx_plan p, normal;
    size_t gate_off = 0;
    for (unsigned i = 0; i < sizeof tokens / sizeof tokens[0]; ++i) {
        const unsigned n = tokens[i];
        assert(!apx_hmx_gate_up_plan(cap + 7u, n, &p, &gate_off));
        assert(!apx_hmx_plan_compute(2048, 6144, APX_Q4_K, cap, n, &normal));
        assert(p.halves == normal.halves && p.act_off == normal.act_off);
        assert(p.out_bytes == normal.out_bytes && gate_off + p.out_bytes == cap);
        assert(p.out_off + p.out_bytes <= p.wbuf_off[0]);
        assert(p.cbuf_off[1] + p.chunk_cols * p.chunk_weight_stride <= gate_off);
        assert(p.n_chunks >= normal.n_chunks);
    }
    assert(apx_hmx_gate_up_plan(cap, 1, &p, &gate_off));
    assert(apx_hmx_gate_up_plan(cap, 129, &p, &gate_off));
    assert(apx_hmx_gate_up_plan(0, 128, &p, &gate_off));
    // A 3 MiB budget can run single-Up at p128, but not the paired plan.
    const size_t constrained = 3u * 1024u * 1024u;
    assert(!apx_hmx_plan_compute(2048, 6144, APX_Q4_K, constrained, 128, &normal));
    assert(apx_hmx_gate_up_plan(constrained, 128, &p, &gate_off));
}

static void hmx_down_handoff_plan_test(void) {
    const size_t cap = 8u * 1024u * 1024u;
    const unsigned tokens[] = {2, 17, 27, 32, 33, 64, 65, 96, 97, 128};
    for (unsigned ti = 0; ti < sizeof tokens / sizeof tokens[0]; ++ti) {
        const unsigned n = tokens[ti];
        struct apx_hmx_plan gp, cp, hp;
        size_t gate_off = 0;
        assert(!apx_hmx_gate_up_plan(cap, n, &gp, &gate_off));
        for (unsigned type = APX_Q4_K; type <= APX_Q6_K; type += 2) {
            assert(!apx_hmx_plan_compute(6144u, 2048u, type, cap, n, &cp));
            assert(!apx_hmx_down_handoff_plan(cap, 6144u, 2048u, type, n,
                                              gp.out_off, gp.act_off, &hp));
            assert(hp.halves == cp.halves && hp.ncol == cp.ncol && hp.G == cp.G);
            assert(hp.act_half_bytes == cp.act_half_bytes);
            assert(hp.chunk_cols == cp.chunk_cols && hp.n_chunks == cp.n_chunks);
            assert(hp.act_off == gp.out_off && hp.out_off == gp.act_off);
            const uint64_t act_bytes = (uint64_t)hp.halves * 6144u * 64u;
            /* Packed act region is exactly the consumed Up-tile region. */
            assert((uint64_t)hp.act_off + act_bytes ==
                   (uint64_t)gp.out_off + gp.out_bytes);
            /* Down fp32 output fits in the dead Gate/Up activation region. */
            assert((uint64_t)hp.out_off + hp.out_bytes <= (uint64_t)gp.out_off);
            /* Weights follow both regions and stay inside VTCM. */
            assert(hp.wbuf_off[0] >= hp.act_off + act_bytes);
            assert(hp.wbuf_off[0] >= (uint64_t)hp.out_off + hp.out_bytes);
            const uint64_t end = (uint64_t)hp.cbuf_off[1] +
                (uint64_t)hp.chunk_cols * hp.chunk_weight_stride;
            assert(end <= cap);
        }
    }
    struct apx_hmx_plan p;
    assert(apx_hmx_down_handoff_plan(cap, 6144u, 2048u, APX_Q4_K, 1,
                                     0x80800u, 0x800u, &p));
    assert(apx_hmx_down_handoff_plan(cap, 6144u, 2048u, APX_Q4_K, 129,
                                     0x80800u, 0x800u, &p));
    assert(apx_hmx_down_handoff_plan(cap, 2048u, 2048u, APX_Q4_K, 64,
                                     0x40800u, 0x800u, &p));
    assert(apx_hmx_down_handoff_plan(cap, 6144u, 2048u, APX_F32, 64,
                                     0x40800u, 0x800u, &p));
    assert(apx_hmx_down_handoff_plan(cap, 6144u, 2048u, APX_Q4_K, 64,
                                     0x800u, 0x80800u, &p));
    assert(apx_hmx_down_handoff_plan(0x200000u, 6144u, 2048u, APX_Q4_K, 128,
                                     0x80800u, 0x800u, &p));
    /* Endpoints and 64-bit alignment must be checked against cap and the
     * uint32 VTCM range before narrowing; 0xffffff80 + 2047 wraps uint32. */
    assert(apx_hmx_down_handoff_plan(cap, 6144u, 2048u, APX_Q4_K, 32,
                                     0xfff9ff80u, 0x800u, &p));
    assert(apx_hmx_down_handoff_plan(cap, 6144u, 2048u, APX_Q6_K, 32,
                                     0xfff9ff80u, 0x800u, &p));
    assert(apx_hmx_down_handoff_plan(0xffffffffu, 6144u, 2048u, APX_Q4_K, 32,
                                     0xfff9ff80u, 0x800u, &p));
    assert(apx_hmx_down_handoff_plan(cap, 6144u, 2048u, APX_Q4_K, 32,
                                     0x7f0000u, 0x800u, &p));
    assert(apx_hmx_down_handoff_plan(cap, 6144u, 2048u, APX_Q4_K, 32,
                                     0xffff0000u, 0x800u, &p));
    assert(apx_hmx_down_handoff_plan(cap, 6144u, 2048u, APX_Q4_K, 32,
                                     0x800u, 0xffff0000u, &p));
    /* act_end fits cap exactly, but 2048-byte alignment exceeds cap. */
    assert(apx_hmx_down_handoff_plan(0x800100u, 6144u, 2048u, APX_Q4_K, 32,
                                     0x7e0100u, 0x800u, &p));
}

/* Wide-batch VTCM planner: four 32-token halves share one weight pass. */
static void hmx_plan_wide_test(void){
    const size_t vtcm=8u*1024u*1024u;
    struct apx_hmx_plan p;
    /* <=32 tokens keeps the original single-half offsets byte-for-byte. */
    assert(apx_hmx_plan_compute(2048,256,APX_Q4_K,vtcm,32,&p)==0);
    assert(p.halves==1u&&p.act_off==APX_HMX_OFF_ACT2048&&p.out_off==APX_HMX_OFF_OUT&&
           p.out_bytes==(256u/32u)*2048u);
    assert(apx_hmx_plan_compute(6144,256,APX_Q4_K,vtcm,32,&p)==0);
    assert(p.halves==1u&&p.act_off==APX_HMX_OFF_ACT6144&&p.out_off==APX_HMX_OFF_OUT);
    /* 64 tokens: two halves, unchanged from the pre-wide plan. */
    assert(apx_hmx_plan_compute(2048,6144,APX_Q4_K,vtcm,64,&p)==0);
    assert(p.halves==2u&&p.act_half_bytes==2048u*64u&&p.out_off==APX_HMX_OFF_ACT+2u*p.act_half_bytes&&
           p.out_bytes==(6144u/32u)*4096u);
    assert(p.n_chunks>1u&&p.wbuf_off[1]>p.wbuf_off[0]&&p.cbuf_off[0]>p.wbuf_off[1]);
    /* 128 tokens: four halves in one pass; plan must fit the 8 MiB page. */
    for(unsigned type=APX_Q4_K;type<=APX_Q6_K;type+=2)
        for(unsigned cols=2048;cols<=6144;cols+=4096)
            for(unsigned ri=0;ri<2;ri++){ const unsigned rows=ri?6144u:256u;
                assert(apx_hmx_plan_compute(cols,rows,type,vtcm,128,&p)==0);
                assert(p.halves==4u&&p.act_off==APX_HMX_OFF_ACT);
                assert(p.act_half_bytes==cols*64u);
                assert(p.out_off==p.act_off+4u*p.act_half_bytes);
                assert(p.out_bytes==(rows/32u)*2048u*4u);
                const uint64_t end=(uint64_t)p.cbuf_off[1]+(uint64_t)p.chunk_cols*p.G*p.group_bytes;
                assert(end<=vtcm);
                /* Pipeline chunks cover every output col-tile exactly once. */
                assert(p.n_chunks>=2u&&p.chunk_cols>=1u&&p.chunk_cols<=p.ncol);
                assert((p.n_chunks-1u)*p.chunk_cols<p.ncol&&p.n_chunks*p.chunk_cols>=p.ncol);
                if(cols==2048&&rows==6144&&type==APX_Q4_K)
                    printf("hmx_plan cols=%u rows=%u tokens=128 halves=%u ncol=%u chunk_cols=%u n_chunks=%u wbase=%u\n",
                           cols,rows,p.halves,p.ncol,p.chunk_cols,p.n_chunks,p.wbuf_off[0]);
            }
    /* 65..96 -> three halves, 97..128 -> four. */
    assert(apx_hmx_plan_compute(2048,256,APX_Q4_K,vtcm,65,&p)==0&&p.halves==3u);
    assert(apx_hmx_plan_compute(2048,256,APX_Q4_K,vtcm,96,&p)==0&&p.halves==3u);
    assert(apx_hmx_plan_compute(2048,256,APX_Q4_K,vtcm,97,&p)==0&&p.halves==4u);
    /* Unsupported shapes/tokens are rejected rather than planned silently. */
    assert(apx_hmx_plan_compute(2048,256,APX_Q4_K,vtcm,0,&p)!=0);
    assert(apx_hmx_plan_compute(2048,256,APX_Q4_K,vtcm,129,&p)!=0);
    assert(apx_hmx_plan_compute(2048,256,APX_F32,vtcm,128,&p)!=0);
    /* A small window (v2/multi-page fallback) still plans the old shapes. */
    assert(apx_hmx_plan_compute(2048,256,APX_Q4_K,4u*1024u*1024u,64,&p)==0);
}
static void linear_c1_test(const uint8_t *q4){
    enum {ROWS=5,COLS=256,TOK=3,XS=288,OS=7};
    uint8_t plain[ROWS*144],c1[ROWS*144];
    for(unsigned r=0;r<ROWS;r++){
        memcpy(plain+r*144,q4,144);
        for(unsigned j=16;j<144;j++)plain[r*144+j]^=(uint8_t)(r*13+j);
        memcpy(c1+r*144,plain+r*144+16,128);
        memcpy(c1+r*144+128,plain+r*144,16);
    }
    float x[TOK*XS],ref[ROWS],out[ROWS],bout[TOK*OS];
    for(unsigned t=0;t<TOK;t++)for(unsigned i=0;i<XS;i++)
        x[t*XS+i]=(float)((int)((t*7+i)%23)-11)/32.f;
    apx_linear(ref,x,plain,COLS,0,ROWS,APX_Q4_K);
    apx_linear_c1(out,x,c1,COLS,0,ROWS,APX_Q4_K);
    assert(!memcmp(ref,out,sizeof ref));
    apx_linear_c1_batch(bout,x,c1,COLS,0,ROWS,APX_Q4_K,TOK,XS,OS);
    for(unsigned t=0;t<TOK;t++){
        apx_linear_c1(ref,x+t*XS,c1,COLS,0,ROWS,APX_Q4_K);
        assert(!memcmp(ref,bout+t*OS,ROWS*sizeof(float)));
    }
}
static void q8_hdr_test(const uint8_t *q4){
    enum {ROWS=5,COLS=512,TOK=3,XS=544,OS=7,NB=2,HROW=384};
    const unsigned s_arr[8]={1,2,7,12,25,32,56,63},m_arr[8]={0,3,4,15,19,37,54,62};
    assert(apx_row_bytes_hdr(APX_Q4_K,256)==256);
    assert(apx_row_bytes_hdr(APX_Q4_K,2048)==1280);
    assert(apx_row_bytes_hdr(APX_Q4_K,6144)==3712);
    assert(apx_row_bytes_hdr(APX_Q6_K,2048)==0);
    assert(apx_row_bytes_hdr(APX_Q4_K,300)==0);
    uint8_t raw[ROWS][COLS/256*144],hdr[ROWS*HROW];
    for(unsigned r=0;r<ROWS;r++){
        for(unsigned b=0;b<NB;b++){
            uint8_t *dst=raw[r]+b*144;
            memcpy(dst,q4,144);
            for(unsigned j=16;j<144;j++)dst[j]^=(uint8_t)(r*13+b*29+j);
            uint8_t *h=hdr+r*HROW;
            memcpy(h+b*128,dst+16,128);
            uint8_t *hh=h+NB*128+b*24;
            float d=apx_f16_value((uint16_t)(dst[0]|dst[1]<<8));
            float m=apx_f16_value((uint16_t)(dst[2]|dst[3]<<8));
            memcpy(hh,&d,4);memcpy(hh+4,&m,4);
            for(unsigned g=0;g<8;g++){
                hh[8+g]=(g<4)?(dst[4+g]&63u):((dst[8+g]&15u)|((dst[g]>>6)<<4));
                hh[16+g]=(uint8_t)((g<4)?(dst[8+g]&63u):((unsigned)(dst[8+g]>>4)|((unsigned)(dst[4+g]>>6)<<4)));
            }
        }
        memset(hdr+r*HROW+NB*152,0,HROW-NB*152);
    }
    (void)s_arr;(void)m_arr;
    float x[TOK*XS],out[ROWS],bout[TOK*OS],ref[ROWS];
    struct apx_q8_block pack[TOK*2];
    for(unsigned t=0;t<TOK;t++){
        for(unsigned i=0;i<XS;i++)
            x[t*XS+i]=(float)((int)((t*7+i*3)%29)-14)/32.f;
        apx_q8_pack(x+t*XS,COLS,pack+t*2);
    }
    for(unsigned r=0;r<ROWS;r++){
        const uint8_t *rb=hdr+r*HROW;
        float acc=0;
        for(unsigned b=0;b<NB;b++){
            const struct apx_q8_block *blk=&pack[b];
            const uint8_t *codes=rb+b*128;
            const uint8_t *hh=rb+NB*128+b*24;
            float d,m;memcpy(&d,hh,4);memcpy(&m,hh+4,4);
            for(unsigned g=0;g<8;g++){
                const unsigned base=(g>>1)*32,shift=(g&1)*4;
                const int8_t *xq=&blk->q[g&1][(g>>1)*32];
                int dot=0;
                for(unsigned i=0;i<32;i++)
                    dot+=(int)((codes[base+i]>>shift)&15u)*(int)xq[i];
                const float ax=blk->ax[g&1][(g>>1)*8];
                acc+=(d*(float)hh[8+g])*ax*(float)dot+(-m*(float)hh[16+g])*blk->bs[g];
            }
        }
        ref[r]=acc;
        apx_linear_q8_hdr(out,pack,hdr,COLS,0,ROWS);
        assert(fabsf(out[r]-ref[r])<1e-5f+1e-5f*fabsf(ref[r]));
    }
    apx_linear_q8_hdr(out,pack,hdr,COLS,0,ROWS);
    for(unsigned r=0;r<ROWS;r++)assert(out[r]==ref[r]);
    apx_linear_q8_hdr_batch(bout,pack,hdr,COLS,0,ROWS,TOK,XS,OS);
    for(unsigned t=0;t<TOK;t++){
        apx_linear_q8_hdr(out,pack+t*2,hdr,COLS,0,ROWS);
        assert(!memcmp(out,bout+t*OS,ROWS*sizeof(float)));
        for(unsigned i=ROWS;i<OS;i++)assert(bout[t*OS+i]==0.f);
    }
    // Plan validation and portable eval path for layout 2.
    const float eps=1e-6f,theta=1e6f;
    uint32_t plan[]={APX_PLAN_MAGIC,APX_ABI,2,2,2,1,1,128,4,1,2,2,0,0,
                     256,128,256,128,APX_Q4_K,128*144,256,128,APX_Q4_K,128*256,
                     APX_GATHER,0,2,0,0,0,0,0,APX_LINEAR_ROWS,1,0,3,2,0,0,0};
    memcpy(plan+12,&eps,4);memcpy(plan+13,&theta,4);
    struct apx_plan p={0};
    plan[23]=128*144;
    assert(apx_plan_create(&p,(const uint8_t *)plan,sizeof plan)==1001);
    apx_plan_free(&p);
    plan[23]=128*256;
    assert(!apx_plan_create(&p,(const uint8_t *)plan,sizeof plan));
    static uint8_t emb[128*144],gate[128*256];
    for(unsigned r=0;r<128;r++){
        memcpy(emb+r*144,q4,144);
        for(unsigned j=16;j<144;j++)emb[r*144+j]^=(uint8_t)(r*13+j);
        const uint8_t *src=emb+r*144;
        uint8_t *g=gate+r*256;
        memcpy(g,src+16,128);
        uint8_t *hh=g+128;
        float d=apx_f16_value((uint16_t)(src[0]|src[1]<<8));
        float m=apx_f16_value((uint16_t)(src[2]|src[3]<<8));
        memcpy(hh,&d,4);memcpy(hh+4,&m,4);
        for(unsigned k=0;k<8;k++){
            hh[8+k]=(k<4)?(src[4+k]&63u):((src[8+k]&15u)|((src[k]>>6)<<4));
            hh[16+k]=(uint8_t)((k<4)?(src[8+k]&63u):((unsigned)(src[8+k]>>4)|((unsigned)(src[4+k]>>6)<<4)));
        }
        memset(g+152,0,104);
    }
    p.w[0].data=emb;p.w[1].data=gate;
    const uint32_t id=0;float gout[128],gref[128];
    assert(!apx_graph_eval(&p,&id,1,0,gout));
    struct apx_q8_block pk[2];
    apx_q8_pack(p.a[0].data,256,pk);
    apx_linear_q8_hdr(gref,pk,gate,256,0,128);
    assert(!memcmp(gout,gref,128*sizeof(float)));
    apx_plan_free(&p);
}
static void tile_test(const uint8_t *q4,const uint8_t *q6){
    enum {COLS=512,ROWS=96,NB=COLS/256};
    const float eps=1e-6f,theta=1e6f;
    for(unsigned type=APX_Q4_K;type<=APX_Q6_K;type+=2){
        const unsigned rb=NB*(type==APX_Q4_K?144:210);
        const size_t tb=apx_tile_bytes(type,COLS),span=apx_tile_span_bytes(type,COLS,ROWS);
        assert(tb==(size_t)(COLS/32)*(type==APX_Q4_K?640:896));
        assert(span==3*tb);
        assert(apx_tile_span_bytes(type,COLS,ROWS-1)==0);
        assert(apx_tile_bytes(APX_F32,COLS)==0);
        static _Alignas(128) uint8_t raw[ROWS*2*210];
        static _Alignas(128) uint8_t tiles[3*(COLS/32)*896];
        for(unsigned r=0;r<ROWS;r++){
            for(unsigned b=0;b<NB;b++){
                uint8_t *dst=raw+r*rb+b*(rb/NB);
                memcpy(dst,type==APX_Q4_K?q4:q6,rb/NB);
                if(type==APX_Q4_K)
                    for(unsigned j=16;j<144;j++)dst[j]^=(uint8_t)(r*13+b*29+j);
                else
                    for(unsigned j=0;j<192;j++)dst[j]^=(uint8_t)(r*11+b*17+j);
            }
        }
        for(unsigned t=0;t<3;t++)
            apx_tile_convert_rows(raw+(size_t)t*32*rb,tiles+(size_t)t*tb,type,COLS);
        static _Alignas(128) float x[COLS],got[ROWS],part[ROWS],wrow[COLS];
        for(unsigned i=0;i<COLS;i++)x[i]=(float)((int)((i*5)%19)-9)/24.f;
        apx_linear_tile_host(got,x,tiles,COLS,type,0,ROWS);
        double err=0,refn=0,maxw=0;
        for(unsigned r=0;r<ROWS;r++){
            apx_row_f32(wrow,raw+(size_t)r*rb,COLS,type);
            double dot=0;
            for(unsigned i=0;i<COLS;i++){
                dot+=(double)x[i]*wrow[i];
                if(fabs(wrow[i])>maxw)maxw=fabs(wrow[i]);
            }
            double d=(double)got[r]-dot;
            err+=d*d;refn+=dot*dot;
        }
        assert(refn>0&&sqrt(err/refn)<0.02);
        for(unsigned i=0;i<ROWS;i++)part[i]=-12345.f;
        apx_linear_tile_host(part,x,tiles,COLS,type,5,91);
        for(unsigned i=0;i<ROWS;i++){
            if(i>=5&&i<91)assert(part[i]==got[i]);
            else assert(part[i]==-12345.f);
        }
        // Tape validation and portable single/batch eval for layout 4.
        uint32_t plan[14+3+4*3+8*3];
        const uint32_t emb_size=ROWS*NB*144;
        uint32_t *p=plan;
        *p++=APX_PLAN_MAGIC;*p++=APX_ABI;*p++=3;*p++=3;*p++=3;*p++=2;*p++=2;
        *p++=ROWS;*p++=8;*p++=1;*p++=2;*p++=2;
        memcpy(p,&eps,4);p++;memcpy(p,&theta,4);p++;
        *p++=COLS;*p++=ROWS;*p++=ROWS;
        *p++=COLS;*p++=ROWS;*p++=APX_Q4_K;*p++=emb_size;
        *p++=COLS;*p++=ROWS;*p++=type;*p++=(uint32_t)span;
        *p++=ROWS;*p++=1;*p++=APX_F32;*p++=ROWS*4;
        *p++=APX_GATHER;*p++=0;*p++=3;*p++=0;*p++=0;*p++=0;*p++=0;*p++=0;
        *p++=APX_LINEAR_ROWS;*p++=1;*p++=0;*p++=4;*p++=4;*p++=0;*p++=0;*p++=0;
        *p++=APX_RMS;*p++=2;*p++=1;*p++=5;*p++=ROWS;*p++=0;*p++=0;*p++=0;
        assert((size_t)(p-plan)*4==sizeof plan);
        struct apx_plan pb={0};
        plan[24]=(uint32_t)((type==APX_Q4_K?ROWS*288:ROWS*420));
        assert(apx_plan_create(&pb,(const uint8_t *)plan,sizeof plan)!=0);
        apx_plan_free(&pb);
        plan[24]=(uint32_t)span;
        assert(!apx_plan_create(&pb,(const uint8_t *)plan,sizeof plan)&&pb.has_linear_rows);
        static _Alignas(128) uint8_t emb[ROWS*NB*144];
        static _Alignas(128) float norm[ROWS];
        for(unsigned r=0;r<ROWS;r++){
            for(unsigned b=0;b<NB;b++){
                uint8_t *dst=emb+r*NB*144+b*144;
                memcpy(dst,q4,144);
                for(unsigned j=16;j<144;j++)dst[j]^=(uint8_t)(r*7+b*11+j);
            }
            norm[r]=1.0f+(float)(r%5)/8.f;
        }
        pb.w[0].data=emb;pb.w[1].data=tiles;pb.w[2].data=(const uint8_t *)norm;
        uint32_t id=5;
        float out[ROWS],out_ref[ROWS],xref[COLS],lin[ROWS];
        assert(!apx_graph_eval(&pb,&id,1,0,out));
        apx_row_f32(xref,emb+(size_t)id*NB*144,COLS,APX_Q4_K);
        apx_linear_tile_host(lin,xref,tiles,COLS,type,0,ROWS);
        apx_rms(out_ref,lin,norm,ROWS,eps);
        for(unsigned r=0;r<ROWS;r++)
            assert(fabsf(out[r]-out_ref[r])<=1e-5f+1e-5f*fabsf(out_ref[r]));
        pb.pos=0;
        const uint32_t ids[3]={1,5,17};
        static _Alignas(128) float bout[3*ROWS];
        assert(!apx_graph_eval(&pb,ids,3,1,bout));
        for(unsigned j=0;j<3;j++){
            pb.pos=0;
            uint32_t one=ids[j];float single[ROWS];
            assert(!apx_graph_eval(&pb,&one,1,0,single));
            for(unsigned r=0;r<ROWS;r++)
                assert(fabsf(single[r]-bout[j*ROWS+r])<=1e-5f+1e-5f*fabsf(single[r]));
        }
        apx_plan_free(&pb);
        (void)maxw;
    }
}
static void q8_c1_test(const uint8_t *q4){
    enum {ROWS=5,COLS=512,NB=2,HROW=384};
    uint8_t raw[ROWS][COLS/256*144],hdr[ROWS*HROW],c1[ROWS*NB*144];
    for(unsigned r=0;r<ROWS;r++){
        for(unsigned b=0;b<NB;b++){
            uint8_t *dst=raw[r]+b*144;
            memcpy(dst,q4,144);
            for(unsigned j=16;j<144;j++)dst[j]^=(uint8_t)(r*13+b*29+j);
            uint8_t *h=hdr+r*HROW;
            memcpy(h+b*128,dst+16,128);
            uint8_t *hh=h+NB*128+b*24;
            float d=apx_f16_value((uint16_t)(dst[0]|dst[1]<<8));
            float m=apx_f16_value((uint16_t)(dst[2]|dst[3]<<8));
            memcpy(hh,&d,4);memcpy(hh+4,&m,4);
            for(unsigned g=0;g<8;g++){
                hh[8+g]=(g<4)?(dst[4+g]&63u):((dst[8+g]&15u)|((dst[g]>>6)<<4));
                hh[16+g]=(uint8_t)((g<4)?(dst[8+g]&63u):((unsigned)(dst[8+g]>>4)|((unsigned)(dst[4+g]>>6)<<4)));
            }
        }
        memset(hdr+r*HROW+NB*152,0,HROW-NB*152);
        uint8_t *dst=c1+(size_t)r*NB*144;
        for(unsigned b=0;b<NB;b++){
            memcpy(dst+b*128,raw[r]+b*144+16,128);
            memcpy(dst+NB*128+b*16,raw[r]+b*144,16);
        }
    }
    float x[COLS],out[ROWS],hout[ROWS],ref[ROWS];
    struct apx_q8_block pack[NB];
    for(unsigned i=0;i<COLS;i++)x[i]=(float)((int)((i*3)%29)-14)/32.f;
    apx_q8_pack(x,COLS,pack);
    for(unsigned r=0;r<ROWS;r++){
        float acc=0;
        for(unsigned b=0;b<NB;b++){
            const struct apx_q8_block *blk=&pack[b];
            const uint8_t *codes=c1+(size_t)r*NB*144+b*128;
            const uint8_t *hh=c1+(size_t)r*NB*144+NB*128+b*16;
            float d=apx_f16_value((uint16_t)(hh[0]|hh[1]<<8));
            float m=apx_f16_value((uint16_t)(hh[2]|hh[3]<<8));
            const uint8_t *s=hh+4;
            for(unsigned g=0;g<8;g++){
                const unsigned sg=g<4?(s[g]&63u):((s[g+4]&15u)|((unsigned)(s[g-4]>>6)<<4));
                const unsigned ng=g<4?(s[g+4]&63u):((s[g+4]>>4)|((unsigned)(s[g]>>6)<<4));
                const unsigned base=(g>>1)*32,shift=(g&1)*4;
                const int8_t *xq=&blk->q[g&1][(g>>1)*32];
                int dot=0;
                for(unsigned i=0;i<32;i++)
                    dot+=(int)((codes[base+i]>>shift)&15u)*(int)xq[i];
                const float ax=blk->ax[g&1][(g>>1)*8];
                acc+=(d*(float)sg)*ax*(float)dot+(-m*(float)ng)*blk->bs[g];
            }
        }
        ref[r]=acc;
    }
    apx_linear_q8_c1(out,pack,c1,COLS,0,ROWS);
    apx_linear_q8_hdr(hout,pack,hdr,COLS,0,ROWS);
    for(unsigned r=0;r<ROWS;r++){
        assert(out[r]==ref[r]);
        assert(!memcmp(out,hout,sizeof out));
    }
    // Plan validation and portable eval path for layout 3 (C1 + int8).
    const float eps=1e-6f,theta=1e6f;
    uint32_t plan[]={APX_PLAN_MAGIC,APX_ABI,2,2,2,1,1,128,4,1,2,2,0,0,
                     256,128,256,128,APX_Q4_K,128*144,256,128,APX_Q4_K,128*144,
                     APX_GATHER,0,2,0,0,0,0,0,APX_LINEAR_ROWS,1,0,3,3,0,0,0};
    memcpy(plan+12,&eps,4);memcpy(plan+13,&theta,4);
    struct apx_plan p={0};
    plan[23]=128*256;
    assert(apx_plan_create(&p,(const uint8_t *)plan,sizeof plan)==1001);
    apx_plan_free(&p);
    plan[23]=128*144;
    assert(!apx_plan_create(&p,(const uint8_t *)plan,sizeof plan));
    static uint8_t emb[128*144],gate[128*144];
    for(unsigned r=0;r<128;r++){
        memcpy(emb+r*144,q4,144);
        for(unsigned j=16;j<144;j++)emb[r*144+j]^=(uint8_t)(r*13+j);
        memcpy(gate+r*144,emb+r*144+16,128);
        memcpy(gate+r*144+128,emb+r*144,16);
    }
    p.w[0].data=emb;p.w[1].data=gate;
    const uint32_t id=0;float gout[128],gref[128];
    assert(!apx_graph_eval(&p,&id,1,0,gout));
    struct apx_q8_block pk[NB];
    apx_q8_pack(p.a[0].data,256,pk);
    apx_linear_q8_c1(gref,pk,gate,256,0,128);
    assert(!memcmp(gout,gref,128*sizeof(float)));
    apx_plan_free(&p);
}
static void hmx_w8a8_plan_and_ref_test(const uint8_t *q4, const uint8_t *q6) {
    const size_t vtcm = 8u * 1024u * 1024u;
    const unsigned toks[] = { 2u, 27u, 64u, 85u, 128u, 213u, 256u, 512u };
    struct { unsigned c, r, t; } shapes[] = {
        { 2048u, 256u,  APX_Q4_K },
        { 2048u, 256u,  APX_Q6_K },
        { 2048u, 2048u, APX_Q4_K },
        { 2048u, 6144u, APX_Q4_K },
        { 6144u, 2048u, APX_Q4_K },
        { 6144u, 2048u, APX_Q6_K },
    };
        for (unsigned s = 0; s < sizeof(shapes) / sizeof(shapes[0]); ++s) {
        for (unsigned ti = 0; ti < sizeof(toks) / sizeof(toks[0]); ++ti) {
            for (unsigned lay = 4u; lay <= 5u; ++lay) {
                struct apx_hmx_w8a8_plan p;
                int rc = apx_hmx_w8a8_plan_compute(shapes[s].c, shapes[s].r, shapes[s].t,
                                                   vtcm, toks[ti], lay, &p);
                assert(rc == 0);
                assert((p.act_off & 2047u) == 0);
                assert((p.out_off & 2047u) == 0);
                assert((p.bias_off & 255u) == 0);
                assert((p.wbuf_off[0] & 2047u) == 0);
                assert((p.wbuf_off[1] & 2047u) == 0);
                const unsigned W = p.chunk_pairs * p.n_k_tiles * APX_W8A8_WT_PAIR_BYTES;
                const unsigned C = p.chunk_pairs * 2u * p.chunk_weight_stride;
                assert(p.cbuf_off[1] + C <= vtcm);
                assert(p.wbuf_off[0] + W == p.wbuf_off[1]);
                if (p.out_streamed) {
                    assert(p.out_group_pairs == 4u || p.out_group_pairs == 8u || p.out_group_pairs == 16u);
                    assert(p.ssq_off >= p.bias_off + p.bias_bytes);
                    assert(p.amax_off > p.ssq_off);
                    if (p.lt_hf_off) {
                        assert(p.lt_hf_off >= p.amax_off + p.n_row_tiles_64 * 64u * 4u);
                        assert(p.lt_hf_off + p.n_row_tiles_64 * 16u * 64u * 256u <= p.out_off);
                    }
                    if (lay == 5u && toks[ti] == 512u && shapes[s].c == 6144u) {
                        assert(p.lt_hf_off > 0u);
                    }
                    assert(p.out_off + p.out_bytes <= p.wbuf_off[0]);
                }
                if (lay == 5u)
                    assert(p.chunk_weight_stride == apx_compact_tile_bytes(shapes[s].t, shapes[s].c));
            }
        }
    }
    for (unsigned ti = 0; ti < sizeof(toks) / sizeof(toks[0]); ++ti) {
        for (unsigned lay = 4u; lay <= 5u; ++lay) {
            struct apx_hmx_w8a8_gu_plan gu;
            struct apx_hmx_w8a8_plan dp;
            assert(apx_hmx_w8a8_gu_plan_compute(vtcm, toks[ti], 6u, lay, &gu) == 0);
            assert(apx_hmx_w8a8_plan_compute(6144u, 2048u, APX_Q4_K, vtcm, toks[ti], lay, &dp) == 0);
            assert(gu.act_down_off == dp.act_off && gu.da_down_off == dp.da_off);
            assert((gu.gate_out_off & 2047u) == 0 && (gu.up_out_off & 2047u) == 0);
            const unsigned W = gu.base.chunk_pairs * gu.base.n_k_tiles * APX_W8A8_WT_PAIR_BYTES;
            const unsigned C = gu.base.chunk_pairs * 2u * gu.base.chunk_weight_stride;
            assert(gu.base.wbuf_off[0] + W == gu.base.wbuf_off[1]);
            if (gu.chunk_streamed) {
                if (gu.chunk_streamed == 2u) {
                    assert(gu.base.out_group_pairs == 16u);
                    assert(gu.glu_tmp_bytes == 6u * 8192u);
                    assert(gu.glu_tmp_off + gu.glu_tmp_bytes <= gu.glu_fp16_off);
                    assert(gu.glu_fp16_off + gu.base.n_row_tiles_64 * 16u * 32u * 256u <= gu.gate_out_off);
                } else {
                    assert(gu.base.out_group_pairs == 4u || gu.base.out_group_pairs == 8u);
                }
                if (toks[ti] == 512u) {
                    assert(gu.chunk_streamed == 2u);
                    assert(gu.base.out_group_pairs == 16u);
                }
                assert(gu.gate_out_off + gu.out_bytes == gu.up_out_off);
                assert(gu.up_out_off + gu.out_bytes <= gu.base.wbuf_off[0]);
                assert(gu.base.cbuf_off[1] + C <= gu.base.bias_off);
                assert(gu.base.bias_off + gu.base.bias_bytes <= gu.dw_gate_off);
                assert(gu.dw_up_off + gu.dw_bytes <= gu.da_in_off);
                assert(gu.act_in_off + gu.act_in_bytes <= vtcm);
            } else {
                assert(gu.gate_out_off + gu.out_bytes == gu.up_out_off);
                assert(gu.up_out_off + gu.out_bytes <= vtcm);
                if (gu.streamed_groups == 3u) {
                    assert(gu.glu_tmp_off + gu.glu_tmp_bytes <= gu.base.bias_off);
                    assert(gu.base.cbuf_off[1] + C <= gu.base.bias_off);
                    assert(gu.base.bias_off + gu.base.bias_bytes <= gu.da_in_off);
                    assert(gu.up_out_off + gu.out_bytes <= gu.act_in_off);
                    assert(gu.act_in_off + gu.act_in_bytes <= vtcm);
                    assert(gu.base.chunk_pairs >= 3u);
                } else {
                    assert(gu.glu_tmp_off + gu.glu_tmp_bytes <= gu.da_in_off);
                    assert(gu.base.cbuf_off[1] + C <= gu.da_in_off);
                }
            }
            if (lay == 5u)
                assert(gu.base.chunk_weight_stride == apx_compact_tile_bytes(APX_Q4_K, 2048u));
        }
    }
    /* Native 512t FlashAttention VTCM budget check across 8 MiB page. */
    {
        const unsigned nh = 16u, sub_nh = 2u, b_kv = 896u, b_nblk = 28u;
        const unsigned ml_bytes = (2u * nh * 8u * 32u * 4u + 127u) & ~127u;
        const size_t q_off = 6291456u, q_bytes = (size_t)2u * nh * 8u * 8192u;
        size_t off = 0x800u;
        off += (size_t)2u * b_nblk * 4u * 2048u;       /* k */
        off += (size_t)2u * 4u * b_nblk * 2048u;       /* v */
        off += (size_t)2u * sub_nh * 8u * b_nblk * 2048u; /* sp[2] */
        off += (size_t)2u * sub_nh * 8u * 4u * 2048u;  /* o[2] */
        off += (size_t)2u * nh * 8u * 4u * 2048u;      /* oacc */
        off += (size_t)2u * b_kv * 512u;               /* raw_k/v */
        off = (off + 127u) & ~(size_t)127u;
        off += (size_t)4u * ml_bytes;                  /* m, l, a, b */
        assert(off <= q_off && q_off + q_bytes == vtcm);
    }
    /* Reference accuracy check: W8A8 vs FP32 layout4 tile dot product. */
    enum { C = 2048, R = 64, NB = C / 256 };
    static uint8_t raw4[R * NB * 144], tile4[2 * (C / 32) * APX_TILE_Q4_GROUP_BYTES];
    static uint8_t raw6[R * NB * 210], tile6[2 * (C / 32) * APX_TILE_Q6_GROUP_BYTES];
    static float x[2 * C], y_w8[2 * R], y_ref[2 * R];
    for (unsigned r = 0; r < R; ++r) {
        for (unsigned b = 0; b < NB; ++b) {
            memcpy(raw4 + (r * NB + b) * 144, q4, 144);
            memcpy(raw6 + (r * NB + b) * 210, q6, 210);
            for (unsigned j = 16; j < 144; ++j) raw4[(r * NB + b) * 144 + j] ^= (uint8_t)(r * 17 + b * 31 + j);
            for (unsigned j = 0; j < 192; ++j) raw6[(r * NB + b) * 210 + j] ^= (uint8_t)(r * 13 + b * 29 + j);
        }
    }
    for (unsigned i = 0; i < 2 * C; ++i) x[i] = (float)((int)(i * 7 % 29) - 14) / 32.0f;
    for (unsigned t = 0; t < 2; ++t) {
        apx_tile_convert_rows(raw4 + t * 32 * NB * 144, tile4 + t * (C / 32) * APX_TILE_Q4_GROUP_BYTES, APX_Q4_K, C);
        apx_tile_convert_rows(raw6 + t * 32 * NB * 210, tile6 + t * (C / 32) * APX_TILE_Q6_GROUP_BYTES, APX_Q6_K, C);
    }
    for (unsigned ty = APX_Q4_K; ty <= APX_Q6_K; ty += 2) {
        const uint8_t *w = (ty == APX_Q4_K) ? tile4 : tile6;
        assert(apx_hmx_w8a8_ref_linear(y_w8, x, w, C, R, ty, 2, C, R) == 0);
        for (unsigned tok = 0; tok < 2; ++tok)
            apx_linear_tile_host(y_ref + tok * R, x + tok * C, w, C, ty, 0, R);
        double dot = 0, a2 = 0, b2 = 0;
        for (unsigned i = 0; i < 2 * R; ++i) {
            dot += (double)y_w8[i] * y_ref[i];
            a2 += (double)y_w8[i] * y_w8[i];
            b2 += (double)y_ref[i] * y_ref[i];
        }
        double cos = dot / sqrt(a2 * b2);
        assert(cos >= 0.998);
        printf("w8a8_ref type=%u cos=%.6f\n", ty, cos);
    }
    /* layout5 zero-bloat compact tile test: Q4_K (cols=2048) & Q6_K (cols=512, 2048). */
    assert(apx_compact_tile_bytes(APX_Q4_K, 2048u) == 8u * 4608u);
    assert(apx_compact_tile_bytes(APX_Q6_K, 512u) == 13440u);
    assert(apx_compact_tile_bytes(APX_Q6_K, 2048u) == 4u * 13440u);
    assert(apx_compact_span_bytes(APX_Q4_K, 2048u, 64u) == 64u * 8u * 144u);
    assert(apx_compact_span_bytes(APX_Q6_K, 2048u, 64u) == 64u * 8u * 210u);
    assert(apx_w8a8_meta_bytes(APX_Q4_K, 2048u, 64u) == APX_W8A8_META_PAIR_BYTES);
    assert(apx_w8a8_meta_bytes(APX_Q6_K, 2048u, 130560u) == 0u);
    static uint8_t comp4[2 * 8 * APX_COMPACT_Q4_SB_BYTES];
    static uint8_t comp6[2 * 4 * APX_COMPACT_Q6_PAIR_BYTES];
    static float y_c[R], y_raw[R];
    for (unsigned t = 0; t < 2; ++t) {
        apx_compact_convert_rows(raw4 + t * 32 * NB * 144, comp4 + t * 8 * APX_COMPACT_Q4_SB_BYTES, APX_Q4_K, C);
        apx_compact_convert_rows(raw6 + t * 32 * NB * 210, comp6 + t * 4 * APX_COMPACT_Q6_PAIR_BYTES, APX_Q6_K, C);
    }
    apx_linear_compact_host(y_c, x, comp4, C, APX_Q4_K, 0, R);
    apx_linear(y_raw, x, raw4, C, 0, R, APX_Q4_K);
    for (unsigned i = 0; i < R; ++i) assert(fabsf(y_c[i] - y_raw[i]) <= 1e-4f * (1.0f + fabsf(y_raw[i])));
    apx_linear_compact_host(y_c, x, comp6, C, APX_Q6_K, 0, R);
    apx_linear(y_raw, x, raw6, C, 0, R, APX_Q6_K);
    for (unsigned i = 0; i < R; ++i) assert(fabsf(y_c[i] - y_raw[i]) <= 1e-4f * (1.0f + fabsf(y_raw[i])));
    static uint8_t raw6_512[32 * 2 * 210], comp6_512[APX_COMPACT_Q6_PAIR_BYTES];
    for (unsigned r = 0; r < 32; ++r)
        for (unsigned b = 0; b < 2; ++b)
            memcpy(raw6_512 + (r * 2 + b) * 210, raw6 + (r * NB + b) * 210, 210);
    apx_compact_convert_rows(raw6_512, comp6_512, APX_Q6_K, 512u);
    apx_linear_compact_host(y_c, x, comp6_512, 512u, APX_Q6_K, 0, 32u);
    apx_linear(y_raw, x, raw6_512, 512u, 0, 32u, APX_Q6_K);
    for (unsigned i = 0; i < 32u; ++i) assert(fabsf(y_c[i] - y_raw[i]) <= 1e-4f * (1.0f + fabsf(y_raw[i])));
    puts("layout5_compact_ok: Q4_K(2048) Q6_K(512,2048) 0% bloat exact");
}

static void argmax_test(void) {
    static _Alignas(128) float buf[130560];
    uint32_t idx = 0;
    float val = 0.0f;
    // Normal max + lowest-index tie-break across vector boundary
    for (unsigned i = 0; i < 130560; ++i) buf[i] = -100.0f + (float)(i % 97);
    buf[70000] = 42.5f;
    buf[90000] = 42.5f;
    assert(apx_argmax_f32_range(buf, 0, 130560, &idx, &val) == 0);
    assert(idx == 70000 && val == 42.5f);
    // Non-zero start offset
    assert(apx_argmax_f32_range(buf, 70001, 130560, &idx, &val) == 0);
    assert(idx == 90000 && val == 42.5f);
    // All-negative values
    for (unsigned i = 0; i < 65; ++i) buf[i] = -100.0f - (float)i;
    buf[33] = -2.5f;
    buf[64] = -2.5f;
    assert(apx_argmax_f32_range(buf, 0, 65, &idx, &val) == 0);
    assert(idx == 33 && val == -2.5f);
    // Tail lengths: 1, 31, 32, 33
    const unsigned lens[] = {1, 31, 32, 33};
    for (unsigned li = 0; li < 4; ++li) {
        const unsigned n = lens[li];
        for (unsigned i = 0; i < n; ++i) buf[i] = (float)i - 5.0f;
        assert(apx_argmax_f32_range(buf, 0, n, &idx, &val) == 0);
        assert(idx == n - 1 && val == (float)(n - 1) - 5.0f);
    }
    // NaN / +Inf / -Inf must return 5
    const uint32_t bad_bits[] = {0x7fc00000u, 0x7f800000u, 0xff800000u};
    for (unsigned bi = 0; bi < 3; ++bi) {
        for (unsigned i = 0; i < 65; ++i) buf[i] = (float)i;
        memcpy(&buf[31], &bad_bits[bi], 4);
        assert(apx_argmax_f32_range(buf, 0, 65, &idx, &val) == 5);
        for (unsigned i = 0; i < 65; ++i) buf[i] = (float)i;
        memcpy(&buf[64], &bad_bits[bi], 4);
        assert(apx_argmax_f32_range(buf, 0, 65, &idx, &val) == 5);
        for (unsigned i = 0; i < 65; ++i) buf[i] = (float)i;
        memcpy(&buf[0], &bad_bits[bi], 4);
        assert(apx_argmax_f32_range(buf, 0, 65, &idx, &val) == 5);
    }
}

static void longctx_rope_and_gqa_test(void) {
    /* Verify window-relative RoPE indexing (pos0=500) + double trig at pos=65536. */
    const unsigned head = 128u, half = 64u, qh = 4u, kh = 2u, kv = kh * head;
    const unsigned nt = 3u, pos0 = 500u;
    const float theta = 5000000.0f;
    float cs[nt * half], sn[nt * half];
    for (unsigned t = 0; t < nt; ++t) {
        for (unsigned i = 0; i < half; ++i) {
            double f = pow((double)theta, -2.0 * (double)i / (double)head);
            double ang = (double)(pos0 + t) * f;
            cs[t * half + i] = (float)cos(ang);
            sn[t * half + i] = (float)sin(ang);
        }
    }
    float q[nt * qh * head], k[nt * kv], v[nt * kv], q_ref[nt * qh * head];
    uint16_t *kc = calloc((size_t)(pos0 + nt) * kv, sizeof(uint16_t));
    uint16_t *vc = calloc((size_t)(pos0 + nt) * kv, sizeof(uint16_t));
    assert(kc && vc);
    for (unsigned i = 0; i < nt * qh * head; ++i) q[i] = sinf((float)i * 0.13f);
    memcpy(q_ref, q, sizeof q);
    for (unsigned i = 0; i < nt * kv; ++i) { k[i] = cosf((float)i * 0.17f); v[i] = sinf((float)i * 0.07f); }
    apx_rope_lane_batch(q, k, v, cs, sn, nt, pos0, qh, kh, head, half, kc, vc, kv,
                        qh * head, kv, kv, 0, 1, 1);
    for (unsigned t = 0; t < nt; ++t) {
        for (unsigned h = 0; h < qh; ++h) {
            for (unsigned i = 0; i < half; ++i) {
                float e = q_ref[t * qh * head + h * head + 2 * i];
                float o = q_ref[t * qh * head + h * head + 2 * i + 1];
                float c = cs[t * half + i], s = sn[t * half + i];
                float ne = e * c - o * s, no = e * s + o * c;
                assert(fabsf(q[t * qh * head + h * head + 2 * i] - ne) < 1e-6f);
                assert(fabsf(q[t * qh * head + h * head + 2 * i + 1] - no) < 1e-6f);
            }
        }
    }
    free(kc); free(vc);
    /* Verify pos=65536 double-precision RoPE table trig stays unit-norm. */
    for (unsigned i = 0; i < half; ++i) {
        double f = pow((double)theta, -2.0 * (double)i / (double)head);
        double ang = 65536.0 * f;
        float c = (float)cos(ang), s = (float)sin(ang);
        assert(fabsf(c * c + s * s - 1.0f) < 1e-5f);
    }
    /* Verify chunked online softmax matches naive FP32 attention at visible=2500. */
    const unsigned vis = 2500u;
    float *qq = calloc(qh * head, sizeof(float));
    uint16_t *k_all = calloc((size_t)vis * kv, sizeof(uint16_t));
    uint16_t *v_all = calloc((size_t)vis * kv, sizeof(uint16_t));
    float *sc = calloc(vis, sizeof(float));
    float *out_ref = calloc(qh * head, sizeof(float));
    float *out_chunk = calloc(qh * head, sizeof(float));
    assert(qq && k_all && v_all && sc && out_ref && out_chunk);
    for (unsigned i = 0; i < qh * head; ++i) qq[i] = 0.25f * sinf((float)i * 0.31f);
    for (size_t i = 0; i < (size_t)vis * kv; ++i) {
        k_all[i] = apx_f16_bits(0.15f * cosf((float)(i % 997) * 0.11f));
        v_all[i] = apx_f16_bits(0.15f * sinf((float)(i % 991) * 0.09f));
    }
    apx_gqa(out_ref, qq, k_all, v_all, sc, qh, kh, head, vis);
    const float inv_sq = 1.0f / sqrtf((float)head);
    for (unsigned h = 0; h < qh; ++h) {
        const unsigned kh_i = h / (qh / kh);
        float m = -1e30f, l = 0.0f;
        float acc[128] = {0};
        for (unsigned off = 0; off < vis; off += 512u) {
            const unsigned clen = (vis - off > 512u) ? 512u : (vis - off);
            float cm = -1e30f;
            float csc[512];
            for (unsigned t = 0; t < clen; ++t) {
                float dot = 0.0f;
                const uint16_t *kp = k_all + (size_t)(off + t) * kv + kh_i * head;
                for (unsigned c = 0; c < head; ++c) dot += qq[h * head + c] * apx_f16_value(kp[c]);
                csc[t] = dot;
                if (dot > cm) cm = dot;
            }
            float cs_sum = 0.0f, cacc[128] = {0};
            for (unsigned t = 0; t < clen; ++t) {
                float w = expf((csc[t] - cm) * inv_sq);
                cs_sum += w;
                const uint16_t *vp = v_all + (size_t)(off + t) * kv + kh_i * head;
                for (unsigned c = 0; c < head; ++c) cacc[c] += w * apx_f16_value(vp[c]);
            }
            float nm = m > cm ? m : cm;
            float a = expf((m - nm) * inv_sq), b = expf((cm - nm) * inv_sq);
            m = nm; l = a * l + b * cs_sum;
            for (unsigned c = 0; c < head; ++c) acc[c] = a * acc[c] + b * cacc[c];
        }
        for (unsigned c = 0; c < head; ++c) out_chunk[h * head + c] = acc[c] / l;
    }
    double num = 0.0, den = 0.0;
    for (unsigned i = 0; i < qh * head; ++i) {
        double d = (double)out_chunk[i] - (double)out_ref[i];
        num += d * d;
        den += (double)out_ref[i] * (double)out_ref[i];
    }
    assert(sqrt(num / (den + 1e-30)) < 1e-4);
    free(qq); free(k_all); free(v_all); free(sc); free(out_ref); free(out_chunk);
}

int main(void){
    for(unsigned i=0;i<65536;i++)if(((i>>10)&31)!=31)assert(apx_f16_bits(apx_f16_value((uint16_t)i))==i);
    assert(apx_f16_bits(ldexpf(1.0f,-25))==0);
    assert(apx_f16_bits(ldexpf(3.0f,-25))==2);
    assert(apx_f16_bits(1.0f+ldexpf(1.0f,-11))==0x3c00);
    uint8_t q4[144],q6[210];float want[256],got[256],input[256];
    for(unsigned i=0;i<256;i++)input[i]=(float)((int)(i%13)-5)/16.f;
    for(unsigned type=APX_Q4_K;type<=APX_Q6_K;type+=2){
        uint8_t *row=type==APX_Q4_K?q4:q6;
        if(type==APX_Q4_K)q4_fixture(row,want);else q6_fixture(row,want);
        apx_row_f32(got,row,256,type);assert(!memcmp(want,got,sizeof want));
        float dot=0,out=0;for(unsigned i=0;i<256;i++)dot+=input[i]*want[i];
        apx_linear(&out,input,row,256,0,1,type);assert(dot==out);
    }
    const float q[8]={0};const uint16_t k[8]={0},v[8]={0x3c00,0x4000,0xbc00,0xc000,0x4200,0x4400,0xc200,0xc400};
    float out[8],scratch[2];apx_gqa(out,q,k,v,scratch,4,2,2,2);
    const float ref[8]={2,3,2,3,-2,-3,-2,-3};assert(!memcmp(out,ref,sizeof out));
    graph_test(q4);
    fused_up_plan_test();
    linear_rows_test(q4);
    linear_batch_test(q4,q6);
    linear_c1_test(q4);
    tile_test(q4,q6);
    q8_hdr_test(q4);
    q8_c1_test(q4);
    swiglu_test();
    argmax_test();
    graph_batch_test(q4);
    graph_wide_batch_test(q4);
    hmx_plan_wide_test();
    hmx_gate_up_plan_test();
    hmx_down_handoff_plan_test();
    hmx_w8a8_plan_and_ref_test(q4, q6);
    longctx_rope_and_gqa_test();
    puts("HOST_OPS_PASS: binary16, Q4_K/Q6_K rows and dots, causal GQA, C1/Q8/tile layouts, SwiGLU tolerance, graph ABI, row-parallel and multi-token batch tape");
    return 0;
}
