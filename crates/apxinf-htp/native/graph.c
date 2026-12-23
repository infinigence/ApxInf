#include "graph.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>
#ifdef __hexagon__
#include "hvx_pool.h"
#include <HAP_perf.h>
uint64_t apx_prof[18];
#endif

static uint32_t word(const uint8_t *q,unsigned i){ uint32_t x;memcpy(&x,q+4*i,4);return x; }
static float real(uint32_t x){float f;memcpy(&f,&x,4);return f;}
static int act(const struct apx_plan *p,unsigned a,unsigned n){return a<p->na&&p->a[a].n==n;}
static const struct apx_weight *wt(const struct apx_plan *p,unsigned i){return i>=p->na&&i-p->na<p->nw?&p->w[i-p->na]:NULL;}
static int heads(const struct apx_plan *p,unsigned q,unsigned k,unsigned d){return q>0&&q<=32&&k>0&&k<=q&&q%k==0&&d==p->head&&k*d==p->kv;}
static int weight_size(const struct apx_weight *w,size_t row){
    return row&&w->rows<=UINT32_MAX/row&&row*w->rows==w->size;
}
static int tile_weight_size(const struct apx_weight *w){
    const size_t bytes=apx_tile_span_bytes(w->type,w->cols,w->rows);
    return bytes&&bytes==w->size;
}
static int compact_weight_size(const struct apx_weight *w){
    const size_t span=apx_compact_span_bytes(w->type,w->cols,w->rows);
    const size_t tot=apx_compact_total_bytes(w->type,w->cols,w->rows);
    return (span&&span==w->size)||(tot&&tot==w->size);
}
static int is_tile_layout(unsigned d){return d==4u||d==5u;}
static int validate(const struct apx_plan *p,const struct apx_inst *i){
    const struct apx_weight *w=wt(p,i->c);
    switch(i->code){
    case APX_GATHER: w=wt(p,i->b);return w&&act(p,i->a,w->cols)&&w->rows==p->vocab;
    case APX_RMS:return w&&w->type==APX_F32&&w->cols==i->d&&w->rows==1&&act(p,i->a,i->d)&&act(p,i->b,i->d);
    case APX_LINEAR:
        return w&&w->type!=APX_F32&&act(p,i->a,w->rows)&&act(p,i->b,w->cols)&&i->a!=i->b&&
               weight_size(w,apx_row_bytes(w->type,w->cols));
    case APX_LINEAR_ROWS:
        if(!(w&&w->type!=APX_F32&&act(p,i->a,w->rows)&&act(p,i->b,w->cols)&&i->a!=i->b&&
             w->rows>=32u&&w->rows%32u==0))return 0;
        if(i->d==0)return weight_size(w,apx_row_bytes(w->type,w->cols));
        if(i->d==1)return w->type==APX_Q4_K&&weight_size(w,apx_row_bytes(w->type,w->cols));
        if(i->d==2)return w->type==APX_Q4_K&&w->cols<=2048&&w->cols%256==0&&
                         weight_size(w,apx_row_bytes_hdr(w->type,w->cols));
        if(i->d==3)return w->type==APX_Q4_K&&weight_size(w,apx_row_bytes(w->type,w->cols));
        if(i->d==4)return (w->type==APX_Q4_K||w->type==APX_Q6_K)&&w->cols<=6144u&&
                         w->cols%256u==0&&tile_weight_size(w);
        if(i->d==5)return (w->type==APX_Q4_K||w->type==APX_Q6_K)&&w->cols<=6144u&&
                         compact_weight_size(w);
        return 0;
    case APX_ROPE_CACHE:return heads(p,i->e,i->f,i->g)&&act(p,i->a,i->e*i->g)&&act(p,i->b,p->kv)&&act(p,i->c,p->kv)&&i->d<p->caches;
    case APX_GQA:return heads(p,i->d,i->e,i->f)&&act(p,i->a,i->d*i->f)&&act(p,i->b,i->d*i->f)&&i->c<p->caches&&i->a!=i->b;
    case APX_ADD:case APX_SWIGLU:return act(p,i->a,i->c)&&act(p,i->b,i->c);
    default:return 0;
    }
}
/* Match only a range the existing FP16 epilogue can consume. Walk the
 * validated tape backward so even a read in the scalar suffix keeps Up live. */
static void plan_fused_glu(struct apx_plan *p) {
    _Static_assert(APX_MAX_ACT <= 32 && APX_MAX_OP % 32 == 0, "fusion mask bounds");
    uint32_t live = UINT32_C(1) << p->output;
    memset(p->fused_glu, 0, sizeof p->fused_glu);
    for (unsigned j = p->no; j-- > 0;) {
        const struct apx_inst *op = &p->op[j];
        if (op->code == APX_SWIGLU && j >= 2u && j < p->suffix &&
            op->a != op->b && op->c == 6144u && !(live & (UINT32_C(1) << op->b))) {
            const struct apx_inst *gate = op - 2, *up = op - 1;
            if (gate->code == APX_LINEAR_ROWS && is_tile_layout(gate->d) && gate->a == op->a &&
                up->code == APX_LINEAR_ROWS && up->d == gate->d && up->a == op->b &&
                gate->b == up->b) {
                const struct apx_weight *gw = wt(p, gate->c), *uw = wt(p, up->c);
                if (gw->type == APX_Q4_K && uw->type == APX_Q4_K &&
                    gw->cols == 2048u && uw->cols == 2048u)
                    p->fused_glu[j / 32u] |= UINT32_C(1) << (j % 32u);
            }
        }
        live &= ~(UINT32_C(1) << op->a);
        switch (op->code) {
        case APX_GATHER: break;
        case APX_ROPE_CACHE:
            live |= (UINT32_C(1) << op->a) | (UINT32_C(1) << op->b) |
                    (UINT32_C(1) << op->c);
            break;
        case APX_ADD: case APX_SWIGLU:
            live |= (UINT32_C(1) << op->a) | (UINT32_C(1) << op->b);
            break;
        case APX_RMS: case APX_LINEAR: case APX_LINEAR_ROWS: case APX_GQA:
            live |= UINT32_C(1) << op->b;
            break;
        }
    }
}
static void batch_prepare(struct apx_plan *p,unsigned need);
void apx_plan_free(struct apx_plan *p){
    free(p->workspace);free(p->kc_alloc);free(p->vc_alloc);free(p->batch_alloc);memset(p,0,sizeof *p);
}
int apx_plan_create(struct apx_plan *p,const uint8_t *b,size_t len){
    if(!p||!b||len<56||word(b,0)!=APX_PLAN_MAGIC||word(b,1)!=APX_ABI||p->workspace)return 1;
    p->na=word(b,2);p->nw=word(b,3);p->no=word(b,4);p->suffix=word(b,5);
    p->output=word(b,6);p->vocab=word(b,7);p->capacity=word(b,8);p->caches=word(b,9);
    p->kv=word(b,10);p->head=word(b,11);p->eps=real(word(b,12));float theta=real(word(b,13));
    if(!p->na||p->na>APX_MAX_ACT||!p->nw||p->nw>APX_MAX_WEIGHT||!p->no||p->no>APX_MAX_OP||p->suffix>=p->no||
       !p->vocab||p->vocab>262144||!p->capacity||p->capacity>2048||!p->caches||p->caches>64||
       !p->head||p->head>256||p->head%2||!p->kv||p->kv>1024||
       !isfinite(p->eps)||p->eps<=0||!isfinite(theta)||theta<1||len!=4u*(14u+p->na+4u*p->nw+8u*p->no))return 2;
    b+=56;size_t activations=0;
    for(unsigned i=0;i<p->na;i++){
        unsigned n=word(b,i);if(!n||n>262144)return 3;
        p->a[i].n=n;activations+=(n+31u)&~31u;
    }
    if(!act(p,p->output,p->vocab)||activations>524288)return 4;
    b+=4*p->na;
    for(unsigned i=0;i<p->nw;i++,b+=16){
        struct apx_weight *w=&p->w[i];
        w->cols=word(b,0);w->rows=word(b,1);w->type=word(b,2);w->size=word(b,3);
        if(!w->cols||w->cols>32768||!w->rows||w->rows>262144)return 5;
        size_t r=apx_row_bytes(w->type,w->cols);
        if(!r)return 6;
        int size_ok=weight_size(w,r);
        if(!size_ok&&w->type==APX_Q4_K)
            size_ok=weight_size(w,apx_row_bytes_hdr(w->type,w->cols));
        if(!size_ok&&(w->type==APX_Q4_K||w->type==APX_Q6_K))
            size_ok=tile_weight_size(w)||compact_weight_size(w);
        if(!size_ok)return 6;
    }
    // Validate per-token initialization. Even when the output suffix is
    // skipped, each cache used by attention must have its current position.
    uint8_t initialized[APX_MAX_ACT]={0}, cached[64]={0};
    for(unsigned i=0;i<p->no;i++,b+=32){
        struct apx_inst *op=&p->op[i];
        memcpy(op,b,32);
        if(!validate(p,op))return 1000+(int)i;
        switch(op->code){
        case APX_GATHER: break;
        case APX_RMS:case APX_LINEAR:case APX_LINEAR_ROWS:
            if(!initialized[op->b])return 2000+(int)i;
            if(op->code==APX_LINEAR_ROWS)p->has_linear_rows=1;
            break;
        case APX_ROPE_CACHE:
            if(i>=p->suffix||cached[op->d]||!initialized[op->a]||
               !initialized[op->b]||!initialized[op->c]||
               op->a==op->b||op->a==op->c||op->b==op->c)return 2000+(int)i;
            cached[op->d]=1;break;
        case APX_GQA:
            if(!initialized[op->b]||!cached[op->c])return 2000+(int)i;
            break;
        case APX_ADD:case APX_SWIGLU:
            if(!initialized[op->a]||!initialized[op->b])return 2000+(int)i;
            break;
        }
        initialized[op->a]=1;
    }
    if(!initialized[p->output])return 9;
    plan_fused_glu(p);
    size_t ncache=(size_t)p->capacity*p->kv*p->caches;
    if(ncache>16u*1024u*1024u)return 7;
    const unsigned table=p->capacity*(p->head/2);
    const unsigned table_stride=(table+31u)&~31u;
    const unsigned score_floats=2u*((p->capacity+31u)&~31u);
    p->workspace=calloc(activations+score_floats+2u*table_stride+32u,sizeof(float));
    p->kc_alloc=calloc(ncache+64u,sizeof(uint16_t));
    p->vc_alloc=calloc(ncache+64u,sizeof(uint16_t));
    if(!p->workspace||!p->kc_alloc||!p->vc_alloc){apx_plan_free(p);return 8;}
    p->kc=(uint16_t *)(((uintptr_t)p->kc_alloc+127u)&~(uintptr_t)127u);
    p->vc=(uint16_t *)(((uintptr_t)p->vc_alloc+127u)&~(uintptr_t)127u);
    // Multi-token prefill keeps one copy of each prefix activation slot per
    // token so projections can decode each packed weight block once. The
    // single-token decode path keeps using the original slots and kernels.
    uint8_t used[APX_MAX_ACT]={0};
    for(unsigned i=0;i<p->suffix;i++){
        const struct apx_inst *op=&p->op[i];
        switch(op->code){
        case APX_GATHER: used[op->a]=1;break;
        case APX_RMS:case APX_LINEAR:case APX_LINEAR_ROWS:
            used[op->a]=1;used[op->b]=1;break;
        case APX_ROPE_CACHE:
            used[op->a]=1;used[op->b]=1;used[op->c]=1;break;
        case APX_GQA:case APX_ADD:case APX_SWIGLU:
            used[op->a]=1;used[op->b]=1;break;
        }
    }
    uint32_t off=0;
    for(unsigned i=0;i<p->na;i++){
        if(!used[i]){p->batch_off[i]=0xffffffffu;continue;}
        p->batch_off[i]=off;off+=(p->a[i].n+31u)&~31u;
    }
    p->batch_stride=off;
    float *x=(float *)(((uintptr_t)p->workspace+127u)&~(uintptr_t)127u);
    for(unsigned i=0;i<p->na;i++){p->a[i].data=x;x+=(p->a[i].n+31u)&~31u;}
    p->scores=x;p->cs=x+score_floats;p->sn=p->cs+table_stride;
    for(unsigned i=0;i<p->head/2;i++){
        const float f=powf(theta,-(float)(2*i)/(float)p->head);
        for(unsigned j=0;j<p->capacity;j++){
            size_t off=j*(p->head/2)+i;
            p->cs[off]=cosf(j*f);p->sn[off]=sinf(j*f);
        }
    }
#ifdef __hexagon__
    if(p->suffix&&p->batch_stride&&p->capacity>=2u){
        const unsigned pre=p->capacity<APX_MAX_WIDE_BATCH
                               ?p->capacity
                               :APX_MAX_WIDE_BATCH;
        batch_prepare(p,pre);
        if(p->batch){
            const size_t nbytes=(size_t)p->batch_tokens*p->batch_stride*sizeof(float);
            volatile uint8_t *bp=(volatile uint8_t *)p->batch;
            for(size_t off=0;off<nbytes;off+=4096u) bp[off]=0u;
        }
    }
#endif
    return 0;
}

static inline __attribute__((always_inline)) void eval(struct apx_plan *p,const struct apx_inst *i,unsigned id,unsigned pos){
    float *a=p->a[i->a].data;
    const struct apx_weight *w;
#ifdef __hexagon__
    if(i->code!=APX_LINEAR_ROWS)apx_hvx_pool_pack_reset();
#endif
    switch(i->code){
    case APX_GATHER:
        w=wt(p,i->b);apx_row_f32(a,w->data+id*apx_row_bytes(w->type,w->cols),w->cols,w->type);break;
    case APX_RMS:
        w=wt(p,i->c);apx_rms(a,p->a[i->b].data,(const float *)w->data,i->d,p->eps);break;
    case APX_LINEAR:
        w=wt(p,i->c);
#ifdef __hexagon__
        // Row-parallelize only Q6_K projections (e.g. attn_v); Q4_K decode
        // keeps its existing single-thread dispatch.
        if(w->type==APX_Q6_K&&p->has_linear_rows&&
           w->rows>=32u*APX_MAX_HVX_WORKERS&&w->rows%32u==0){
            apx_hvx_linear_rows(a,p->a[i->b].data,w->data,w->cols,w->rows,w->type,0);
            break;
        }
#endif
        apx_linear(a,p->a[i->b].data,w->data,w->cols,0,w->rows,w->type);break;
    case APX_LINEAR_ROWS:
        w=wt(p,i->c);
#ifdef __hexagon__
        apx_hvx_linear_rows(a,p->a[i->b].data,w->data,w->cols,w->rows,w->type,i->d);
#else
        // Portable operator tests exercise the same tape and row math.
        if(i->d==2){
            struct apx_q8_block pk[8];
            apx_q8_pack(p->a[i->b].data,w->cols,pk);
            apx_linear_q8_hdr(a,pk,w->data,w->cols,0,w->rows);
        }else if(i->d==3){
            struct apx_q8_block pk[APX_Q8_MAX_BLOCKS];
            apx_q8_pack(p->a[i->b].data,w->cols,pk);
            apx_linear_q8_c1(a,pk,w->data,w->cols,0,w->rows);
        }else if(i->d==1)
            apx_linear_c1(a,p->a[i->b].data,w->data,w->cols,0,w->rows,w->type);
        else if(i->d==4)
            apx_linear_tile_host(a,p->a[i->b].data,w->data,w->cols,w->type,0,w->rows);
        else if(i->d==5)
            apx_linear_compact_host(a,p->a[i->b].data,w->data,w->cols,w->type,0,w->rows);
        else apx_linear(a,p->a[i->b].data,w->data,w->cols,0,w->rows,w->type);
#endif
        break;
    case APX_ROPE_CACHE:{
        float *k=p->a[i->b].data,*v=p->a[i->c].data;
        const unsigned r=pos*(p->head/2);
        const unsigned j=(i->d*p->capacity+pos)*p->kv;
        apx_rope_kv(a,k,v,p->cs+r,p->sn+r,i->e,i->f,i->g,p->kc+j,p->vc+j);
        break;
    }
    case APX_GQA:{
        const unsigned j=i->c*p->capacity*p->kv;
#ifdef __hexagon__
        apx_hvx_gqa_decode(a,p->a[i->b].data,p->kc+j,p->vc+j,i->d,i->e,i->f,pos+1);
#else
        apx_gqa(a,p->a[i->b].data,p->kc+j,p->vc+j,p->scores,i->d,i->e,i->f,pos+1);
#endif
        break;
    }
    case APX_ADD:apx_add(a,p->a[i->b].data,i->c);break;
    case APX_SWIGLU:apx_swiglu(a,p->a[i->b].data,i->c);break;
    }
}
static inline unsigned bstride(const struct apx_plan *p,unsigned s){
    return (p->a[s].n+31u)&~31u;
}
static float *bslot(const struct apx_plan *p,unsigned s,unsigned t){
    return p->batch+(size_t)p->batch_tokens*p->batch_off[s]+(size_t)t*bstride(p,s);
}
static void eval_batch(struct apx_plan *p,const struct apx_inst *i,const uint32_t *ids,
                       unsigned nt,unsigned pos0){
    const struct apx_weight *w;
#ifdef __hexagon__
    if(i->code!=APX_LINEAR_ROWS)apx_hvx_pool_pack_reset();
    const uint64_t _pt0=HAP_perf_get_time_us();
    const uint64_t _w8b=apx_prof[2]+apx_prof[3]+apx_prof[4];
    const uint64_t _w8c=apx_prof[11];
#endif
    switch(i->code){
    case APX_GATHER:
        w=wt(p,i->b);
#ifdef __hexagon__
        if(nt>1){
            apx_hvx_gather_batch(bslot(p,i->a,0),w->data,w->cols,w->type,ids,nt,bstride(p,i->a));
            break;
        }
#endif
        for(unsigned j=0;j<nt;j++)
            apx_row_f32(bslot(p,i->a,j),w->data+(size_t)ids[j]*apx_row_bytes(w->type,w->cols),w->cols,w->type);
        break;
    case APX_RMS:
        w=wt(p,i->c);
#ifdef __hexagon__
        if(nt>1){
            apx_hvx_rms_batch(bslot(p,i->a,0),bslot(p,i->b,0),(const float *)w->data,i->d,p->eps,
                              nt,bstride(p,i->b),bstride(p,i->a));
            break;
        }
#endif
        for(unsigned j=0;j<nt;j++)
            apx_rms(bslot(p,i->a,j),bslot(p,i->b,j),(const float *)w->data,i->d,p->eps);
        break;
    case APX_LINEAR:
        w=wt(p,i->c);
#ifdef __hexagon__
        if(p->has_linear_rows&&w->rows>=32u*APX_MAX_HVX_WORKERS&&w->rows%32u==0){
            apx_hvx_linear_rows_batch(bslot(p,i->a,0),bslot(p,i->b,0),w->data,w->cols,w->rows,w->type,
                                      nt,bstride(p,i->b),bstride(p,i->a),0);
            break;
        }
#endif
        apx_linear_batch(bslot(p,i->a,0),bslot(p,i->b,0),w->data,w->cols,0,w->rows,w->type,
                         nt,bstride(p,i->b),bstride(p,i->a));
        break;
    case APX_LINEAR_ROWS:
        w=wt(p,i->c);
#ifdef __hexagon__
        apx_hvx_linear_rows_batch(bslot(p,i->a,0),bslot(p,i->b,0),w->data,w->cols,w->rows,w->type,
                                  nt,bstride(p,i->b),bstride(p,i->a),i->d);
#else
        if(i->d==2){
            for(unsigned j=0;j<nt;j++){
                struct apx_q8_block pk[8];
                apx_q8_pack(bslot(p,i->b,j),w->cols,pk);
                apx_linear_q8_hdr(bslot(p,i->a,j),pk,w->data,w->cols,0,w->rows);
            }
        }else if(i->d==3){
            struct apx_q8_block pk[APX_Q8_MAX_BLOCKS];
            for(unsigned j=0;j<nt;j++){
                apx_q8_pack(bslot(p,i->b,j),w->cols,pk);
                apx_linear_q8_c1(bslot(p,i->a,j),pk,w->data,w->cols,0,w->rows);
            }
        }else if(i->d==1) apx_linear_c1_batch(bslot(p,i->a,0),bslot(p,i->b,0),w->data,w->cols,0,w->rows,w->type,
                                     nt,bstride(p,i->b),bstride(p,i->a));
        else if(i->d==4){
            for(unsigned j=0;j<nt;j++)
                apx_linear_tile_host(bslot(p,i->a,j),bslot(p,i->b,j),w->data,w->cols,w->type,0,w->rows);
        }else if(i->d==5){
            for(unsigned j=0;j<nt;j++)
                apx_linear_compact_host(bslot(p,i->a,j),bslot(p,i->b,j),w->data,w->cols,w->type,0,w->rows);
        }
        else apx_linear_batch(bslot(p,i->a,0),bslot(p,i->b,0),w->data,w->cols,0,w->rows,w->type,
                              nt,bstride(p,i->b),bstride(p,i->a));
#endif
        break;
    case APX_ROPE_CACHE:
#ifdef __hexagon__
        if(nt>1){
            const unsigned layeroff=i->d*p->capacity*p->kv;
            apx_hvx_rope_batch(bslot(p,i->a,0),bslot(p,i->b,0),bslot(p,i->c,0),
                               p->cs,p->sn,nt,pos0,i->e,i->f,i->g,p->head/2,
                               p->kc+layeroff,p->vc+layeroff,p->kv,
                               bstride(p,i->a),bstride(p,i->b),bstride(p,i->c));
            break;
        }
#endif
        for(unsigned j=0;j<nt;j++){
            const unsigned pos=pos0+j;
            float *q=bslot(p,i->a,j),*k=bslot(p,i->b,j),*v=bslot(p,i->c,j);
            const unsigned r=pos*(p->head/2);
            const unsigned off=(i->d*p->capacity+pos)*p->kv;
            apx_rope_kv(q,k,v,p->cs+r,p->sn+r,i->e,i->f,i->g,p->kc+off,p->vc+off);
        }
        break;
    case APX_GQA:{
        const unsigned off=i->c*p->capacity*p->kv;
#ifdef __hexagon__
        if(nt==1)
            apx_hvx_gqa_decode(bslot(p,i->a,0),bslot(p,i->b,0),p->kc+off,p->vc+off,
                               i->d,i->e,i->f,pos0+1);
        else{
            apx_hvx_gqa_batch(bslot(p,i->a,0),bslot(p,i->b,0),p->kc+off,p->vc+off,
                              i->d,i->e,i->f,pos0,nt,bstride(p,i->b),bstride(p,i->a));
        }
#else
        for(unsigned j=0;j<nt;j++)
            apx_gqa(bslot(p,i->a,j),bslot(p,i->b,j),p->kc+off,p->vc+off,p->scores,
                    i->d,i->e,i->f,pos0+j+1);
#endif
        break;
    }
    case APX_ADD:
#ifdef __hexagon__
        if(nt>1){
            apx_hvx_add_batch(bslot(p,i->a,0),bslot(p,i->b,0),i->c,nt,bstride(p,i->a));
            break;
        }
#endif
        for(unsigned j=0;j<nt;j++)apx_add(bslot(p,i->a,j),bslot(p,i->b,j),i->c);
        break;
    case APX_SWIGLU:
#ifdef __hexagon__
        if(nt>1){
            apx_hvx_swiglu_batch(bslot(p,i->a,0),bslot(p,i->b,0),i->c,nt,bstride(p,i->a));
            break;
        }
#endif
        for(unsigned j=0;j<nt;j++)apx_swiglu(bslot(p,i->a,j),bslot(p,i->b,j),i->c);
        break;
    }
#ifdef __hexagon__
    {
        const uint64_t _dt=HAP_perf_get_time_us()-_pt0;
        switch(i->code){
        case APX_GATHER: apx_prof[0]+=_dt; break;
        case APX_RMS: apx_prof[1]+=_dt; break;
        case APX_LINEAR: apx_prof[5]+=_dt; break;
        case APX_LINEAR_ROWS:
            if(apx_prof[11]>_w8c){
                const uint64_t _w8d=(apx_prof[2]+apx_prof[3]+apx_prof[4])-_w8b;
                if(_dt>_w8d)apx_prof[5]+=_dt-_w8d;
            }else{
                apx_prof[5]+=_dt;
            }
            break;
        case APX_ROPE_CACHE: apx_prof[6]+=_dt; break;
        case APX_GQA: apx_prof[7]+=_dt; break;
        case APX_SWIGLU: apx_prof[8]+=_dt; break;
        case APX_ADD: apx_prof[9]+=_dt; break;
        default: break;
        }
    }
#endif
}
static void batch_load_token(struct apx_plan *p,unsigned t){
    for(unsigned s=0;s<p->na;s++)
        if(p->batch_off[s]!=0xffffffffu)
            memcpy(p->a[s].data,bslot(p,s,t),(size_t)p->a[s].n*sizeof(float));
}
static void batch_prepare(struct apx_plan *p,unsigned need){
    if(!p->suffix||!p->batch_stride)return;
    if(p->batch_tokens>=need&&p->batch_tokens>=2u)return;
    if(p->batch_failed)return;
    const size_t per=(size_t)p->batch_stride*sizeof(float);
    // Bounded heap growth for a 128-token batch (12.25 MiB of prefix slots)
    // so a wide prefill performs one weight pass instead of re-reading all
    // weights in two 64-token sub-batches. Full-logits requests stay <=64.
    const size_t limit=28u*1024u*1024u;
    size_t cap=limit/per;
    if(cap>APX_MAX_WIDE_BATCH)cap=APX_MAX_WIDE_BATCH;
    if(cap<2u)return;
    unsigned tokens=need<(unsigned)cap?need:(unsigned)cap;
    if(tokens<2u)tokens=2u;
    float *raw=calloc((size_t)tokens*p->batch_stride+32u,sizeof(float));
    if(!raw){
        // Keep a smaller live batch buffer usable when growing it fails; only
        // give up once no buffer (or no two-token request) is available.
        if(!p->batch_tokens||need<=2u)p->batch_failed=1;
        return;
    }
    free(p->batch_alloc);
    p->batch_alloc=raw;
    p->batch=(float *)(((uintptr_t)raw+127u)&~(uintptr_t)127u);
    p->batch_tokens=tokens;
}
#if defined(__hexagon__) || defined(APX_R16_MATCH_TEST)
static int slot_dead_after(const struct apx_plan *p, unsigned after_idx, unsigned slot) {
    for (unsigned j=after_idx+1u;j<p->no;++j) {
        const struct apx_inst *op=&p->op[j];
        switch (op->code) {
        case APX_GATHER: break;
        case APX_ROPE_CACHE:
            if (slot==op->a || slot==op->b || slot==op->c) return 0;
            break;
        case APX_ADD: case APX_SWIGLU:
            if (slot==op->a) return 0;
            /* fall through */
        case APX_GQA: case APX_RMS: case APX_LINEAR: case APX_LINEAR_ROWS:
            if (slot==op->b) return 0;
            break;
        default: return 0;
        }
        if (slot==op->a) return 1;
    }
    return slot!=p->output;
}
#ifdef APX_R16_MATCH_TEST
/* The prospective O consumes the only live version of GQA's FP32 result.
 * Scan its uses through scalar suffix and exported output until a full write. */
static int r16_match(const struct apx_plan *p, unsigned i) {
    if (i+1u>=p->suffix || i+1u>=p->no) return 0;
    const struct apx_inst *g=&p->op[i], *o=g+1;
    if (g->code!=APX_GQA || g->d!=16u || g->e!=2u || g->f!=128u ||
        p->head!=128u || p->kv!=256u || o->code!=APX_LINEAR_ROWS ||
        o->d!=4u || o->b!=g->a || o->a==g->a)
        return 0;
    const struct apx_weight *ow=wt(p,o->c);
    if (!ow || !ow->data || ow->type!=APX_Q4_K || ow->cols!=2048u ||
        ow->rows!=2048u || !tile_weight_size(ow))
        return 0;
    return slot_dead_after(p, i+1u, g->a);
}
int r16_match_test(const struct apx_plan *p, unsigned i) { return r16_match(p,i); }
#endif
#endif

/* Only RoPE/cache instructions modify KV. The tape validator requires
 * every such instruction to be in the prefix; activation slots are scratch
 * and are initialized before use on the next token/chunk. */
static unsigned cache_prefix_end(const struct apx_plan *p){
    for(unsigned i=p->suffix;i>0;i--)
        if(p->op[i-1].code==APX_ROPE_CACHE)return i;
    return p->suffix;
}

static __attribute__((noinline)) int graph_eval_batch(struct apx_plan *p,const uint32_t *ids,
                                                      unsigned n,unsigned all,void *out){
#ifdef __hexagon__
    memset(apx_prof,0,sizeof apx_prof);
#endif
    const unsigned prefix=all==APX_NO_LOGITS?cache_prefix_end(p):p->suffix;
    const unsigned start=p->pos;
    uint8_t *dst=out;
    for(unsigned off=0;off<n;){
        unsigned b=n-off;
        if(b>p->batch_tokens)b=p->batch_tokens;
        if(!p->allow_w8a8&&b>128u)b=128u;
        for(unsigned i=0;i<prefix;i++){
#ifdef __hexagon__
            if (p->allow_w8a8 && b > 1u && i + 1u < prefix &&
                p->op[i].code == APX_RMS && p->op[i].d == 2048u) {
                const struct apx_inst *rms = &p->op[i];
                unsigned last_lin = i;
                while (last_lin + 1u < prefix) {
                    const struct apx_inst *op = &p->op[last_lin + 1u];
                    if (op->code != APX_LINEAR_ROWS || !is_tile_layout(op->d) ||
                        op->b != rms->a || op->a == rms->a) break;
                    const struct apx_weight *lw = wt(p, op->c);
                    if (!lw || lw->cols != 2048u || !lw->rows ||
                        (lw->rows % 64u) || lw->rows > 6144u ||
                        (lw->type != APX_Q4_K && lw->type != APX_Q6_K)) break;
                    ++last_lin;
                }
                if (last_lin > i && slot_dead_after(p, last_lin, rms->a)) {
                    if (!apx_hmx_w8a8_rms_pack(bslot(p, rms->a, 0),
                                               bslot(p, rms->b, 0),
                                               (const float *)wt(p, rms->c)->data,
                                               2048u, p->eps, b,
                                               bstride(p, rms->b),
                                               bstride(p, rms->a))) {
                        continue;
                    }
                }
            }
            if (p->allow_w8a8 && b > 1u && i + 1u < prefix &&
                p->op[i].code == APX_LINEAR_ROWS && is_tile_layout(p->op[i].d) &&
                p->op[i + 1u].code == APX_ADD) {
                const struct apx_inst *lin = &p->op[i], *add = &p->op[i + 1u];
                const struct apx_weight *lw = wt(p, lin->c);
                if (lw && add->b == lin->a && add->a != lin->a &&
                    add->c == lw->rows && slot_dead_after(p, i + 1u, lin->a)) {
                    if (!apx_hmx_w8a8_linear_add(bslot(p, add->a, 0),
                                                 bslot(p, lin->b, 0),
                                                 lw->data, lw->cols, lw->rows,
                                                 lw->type, b,
                                                 bstride(p, lin->b),
                                                 bstride(p, add->a), lin->d)) {
                        apx_hvx_pool_pack_reset();
                        ++i;
                        continue;
                    }
                }
            }
            if (p->allow_w8a8 && p->allow_fused_gate_up && b > 1u && i + 2u < prefix &&
                (p->fused_glu[(i + 2u) / 32u] & (UINT32_C(1) << ((i + 2u) % 32u)))) {
                const struct apx_inst *gate = &p->op[i], *up = gate + 1;
                int handoff = 0;
                if (i + 3u < prefix) {
                    const struct apx_inst *down = &p->op[i + 3u];
                    const struct apx_weight *dw = wt(p, down->c);
                    if (down->code == APX_LINEAR_ROWS && is_tile_layout(down->d) &&
                        down->b == gate->a && down->a != gate->a && dw &&
                        (dw->type == APX_Q4_K || dw->type == APX_Q6_K) &&
                        dw->cols == 6144u && dw->rows == 2048u)
                        handoff = 1;
                }
                const int write_fp32 = !(handoff && slot_dead_after(p, i + 3u, gate->a));
                if (!apx_hmx_w8a8_gate_up_swiglu(bslot(p, gate->a, 0), bslot(p, gate->b, 0),
                                                 wt(p, gate->c)->data, wt(p, up->c)->data,
                                                 b, bstride(p, gate->b), bstride(p, gate->a),
                                                 handoff, write_fp32, gate->d)) {
                    i += 2u;
                    continue;
                }
            }
            if (!p->allow_w8a8 && p->allow_fused_gate_up && b > 1u && i + 2u < prefix &&
                p->op[i].d == 4u &&
                (p->fused_glu[(i + 2u) / 32u] & (UINT32_C(1) << ((i + 2u) % 32u)))) {
                const uint64_t _ft0=HAP_perf_get_time_us();
                const struct apx_inst *gate = &p->op[i], *up = gate + 1;
                int handoff = 0;
                if (i + 3u < prefix) {
                    const struct apx_inst *down = &p->op[i + 3u];
                    const struct apx_weight *dw = wt(p, down->c);
                    if (down->code == APX_LINEAR_ROWS && down->d == 4u &&
                        down->b == gate->a && down->a != gate->a && dw &&
                        (dw->type == APX_Q4_K || dw->type == APX_Q6_K) &&
                        dw->cols == 6144u && dw->rows == 2048u)
                        handoff = 1;
                }
                if (!apx_hmx_gate_up_swiglu(bslot(p, gate->a, 0), bslot(p, gate->b, 0),
                                            wt(p, gate->c)->data, wt(p, up->c)->data,
                                            b, bstride(p, gate->b), bstride(p, gate->a), handoff)) {
                    apx_prof[5]+=HAP_perf_get_time_us()-_ft0;
                    apx_hvx_pool_pack_reset();
                    if (handoff) apx_hvx_pool_handoff_arm();
                    i += 2u;
                    continue;
                }
                // Failed before writing the destination; run Gate normally,
                // then try the existing single-output fusion at Up.
            }
            const unsigned glu = i + 1u;
            if (!p->allow_w8a8 && p->allow_fused_up && b > 1u && glu < prefix &&
                p->op[i].d == 4u &&
                (p->fused_glu[glu / 32u] & (UINT32_C(1) << (glu % 32u)))) {
                const uint64_t _ft0=HAP_perf_get_time_us();
                const struct apx_inst *up = &p->op[i];
                if (!apx_hmx_up_swiglu(bslot(p, p->op[glu].a, 0), bslot(p, up->b, 0),
                                      wt(p, up->c)->data, b, bstride(p, up->b), bstride(p, p->op[glu].a))) {
                    apx_prof[5]+=HAP_perf_get_time_us()-_ft0;
                    apx_hvx_pool_pack_reset();
                    ++i;
                    continue;
                }
            }
#endif
            eval_batch(p,&p->op[i],ids+off,b,start+off);
        }
#ifdef __hexagon__
        const uint64_t _st0=HAP_perf_get_time_us();
#endif
        for(unsigned j=0;j<b;j++){
            const unsigned idx=off+j;
            if(all!=APX_NO_LOGITS&&(all||idx+1==n)){
                batch_load_token(p,j);
                for(unsigned i=p->suffix;i<p->no;i++)eval(p,&p->op[i],ids[idx],start+idx);
                size_t bytes=4u*p->vocab;memcpy(dst,p->a[p->output].data,bytes);dst+=bytes;
            }
        }
#ifdef __hexagon__
        apx_prof[10]+=HAP_perf_get_time_us()-_st0;
#endif
        off+=b;
    }
    p->pos+=n;
    return 0;
}
int apx_graph_eval(struct apx_plan *p,const uint32_t *ids,unsigned n,unsigned all,void *out){
    if(!p->workspace||!n||(all>1&&all!=APX_NO_LOGITS&&all!=APX_ARGMAX_LOGITS)||p->pos>p->capacity||n>p->capacity-p->pos)return 1;
    for(unsigned j=0;j<n;j++)if(ids[j]>=p->vocab)return 2;
    if(!p->ready){for(unsigned i=0;i<p->nw;i++)if(!p->w[i].data)return 3;p->ready=1;}
    if(all==APX_ARGMAX_LOGITS&&n!=1)return 1;
    if(n>1){batch_prepare(p,n);if(p->batch_tokens)return graph_eval_batch(p,ids,n,all,out);}
    const unsigned prefix=all==APX_NO_LOGITS?cache_prefix_end(p):p->suffix;
    uint8_t *dst=out;
    for(unsigned j=0;j<n;j++){
        const unsigned limit=all==APX_NO_LOGITS?prefix:(all||j+1==n?p->no:prefix);
        for(unsigned i=0;i<limit;){
#ifdef __hexagon__
            const struct apx_inst *op0=&p->op[i];
            unsigned cnt=0;
            if(op0->code==APX_LINEAR_ROWS&&is_tile_layout(op0->d)){
                const struct apx_weight *w0=wt(p,op0->c);
                if(w0&&w0->data&&(w0->type==APX_Q4_K||w0->type==APX_Q6_K)){
                    cnt=1;
                    while(cnt<APX_TILE_MULTI_MAX&&i+cnt<limit){
                        const struct apx_inst *op=&p->op[i+cnt];
                        if(op->code!=APX_LINEAR_ROWS||op->d!=op0->d||op->b!=op0->b)break;
                        const struct apx_weight *w=wt(p,op->c);
                        if(!w||!w->data||w->cols!=w0->cols||
                           (w->type!=APX_Q4_K&&w->type!=APX_Q6_K))break;
                        unsigned dup=0;
                        for(unsigned k=0;k<cnt;k++)
                            if(p->op[i+k].a==op->a){dup=1;break;}
                        if(dup)break;
                        ++cnt;
                    }
                }
            }
            if(cnt>=2u){
                struct apx_tile_spec specs[APX_TILE_MULTI_MAX];
                for(unsigned k=0;k<cnt;k++){
                    const struct apx_inst *op=&p->op[i+k];
                    const struct apx_weight *w=wt(p,op->c);
                    specs[k]=(struct apx_tile_spec){p->a[op->a].data,w->data,
                                                    w->cols,w->rows,w->type,op->d};
                }
                apx_hvx_linear_rows_tile_multi(p->a[op0->b].data,specs,cnt);
                i+=cnt;
                continue;
            }
#endif
            eval(p,&p->op[i],ids[j],p->pos+j);
            i++;
        }
        if(limit==p->no){
            if(all==APX_ARGMAX_LOGITS){
                const float *v=p->a[p->output].data;
                uint32_t best=0;
                float best_val=v[0];
                for(unsigned k=0;k<p->vocab;k++){
                    uint32_t bits;
                    memcpy(&bits,&v[k],4);
                    if((bits&0x7f800000u)==0x7f800000u)return 5;
                    if(v[k]>best_val){best_val=v[k];best=k;}
                }
                memcpy(dst,&best,4);
                dst+=4;
            }else{
                size_t bytes=4u*p->vocab;memcpy(dst,p->a[p->output].data,bytes);dst+=bytes;
            }
        }
    }
    p->pos+=n;
    return 0;
}
