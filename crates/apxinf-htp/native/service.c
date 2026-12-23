#include "apxgraph.h"
#include "graph.h"
#include "hvx_pool.h"
#include "platform.h"
#include <HAP_mem.h>
#include <HAP_perf.h>
#include <qurt_hvx.h>
#include <qurt_memory.h>
#include <string.h>
#include <math.h>

#if !defined(__hexagon__) || __HEXAGON_ARCH__ != 79
#error This service is cDSP-only (v79).
#endif
#define HANDLE UINT64_C(0x4150584752415001)
static struct apx_plan graph;
static struct {const uint8_t *data; unsigned bytes; int fd;} shard[APX_MAX_SHARD];
static int live;

AEEResult apxgraph_open(const char *uri,remote_handle64 *h){
    if(!uri||!h||live)return 1;
    const int rc=apx_platform_init();
    if(rc)return rc;
    live=1;*h=HANDLE;return 0;
}
AEEResult apxgraph_close(remote_handle64 h){
    if(h!=HANDLE||!live)return 1;
    int err=0;
    for(unsigned i=0;i<APX_MAX_SHARD;i++)if(shard[i].data){
        int rc=HAP_mmap_put(shard[i].fd);
        if(rc){err=rc;continue;}
        shard[i].data=NULL;
    }
    if(err)return err;
    apx_hvx_pool_shutdown();
    apx_plan_free(&graph);
    apx_platform_shutdown();
    live=0;return 0;
}
AEEResult apxgraph_prepare(remote_handle64 h,const unsigned char *plan,int n){
    if(h!=HANDLE||!live||n<0)return 1;
    return apx_plan_create(&graph,plan,(size_t)n);
}
AEEResult apxgraph_attach(remote_handle64 h,int idx,int fd,int bytes){
    if(h!=HANDLE||!live||idx<0||idx>=APX_MAX_SHARD||fd<0||bytes<=0||shard[idx].data||graph.ready)return 1;
    void *va=NULL;uint64 pa=0;
    int rc=HAP_mmap_get(fd,&va,&pa);
    if(rc)return rc;
    if(!va){HAP_mmap_put(fd);return 2;}
    rc=qurt_mem_cache_clean((qurt_addr_t)(uintptr_t)va,(qurt_size_t)bytes,QURT_MEM_CACHE_INVALIDATE,QURT_MEM_DCACHE);
    if(rc){HAP_mmap_put(fd);return rc;}
    shard[idx].data=va;shard[idx].bytes=(unsigned)bytes;shard[idx].fd=fd;
    return 0;
}
AEEResult apxgraph_bind(remote_handle64 h,int w,int idx,int offset){
    if(h!=HANDLE||!live||!graph.workspace||graph.ready||w<0||(unsigned)w>=graph.nw||idx<0||idx>=APX_MAX_SHARD||
       offset<0||offset%128||!shard[idx].data||graph.w[w].data)return 1;
    unsigned n=shard[idx].bytes;
    if((unsigned)offset>n||graph.w[w].size>n-(unsigned)offset)return 2;
    graph.w[w].data=shard[idx].data+offset;
    return 0;
}
AEEResult apxgraph_reset(remote_handle64 h){
    if(h!=HANDLE||!live||!graph.workspace)return 1;
    graph.pos=0;return 0;
}
static uint32_t word(const unsigned char *p){uint32_t x;memcpy(&x,p,4);return x;}
static void reply(unsigned char *out,unsigned mode,uint64_t start,uint64_t stop){
    const uint32_t hdr[4]={APX_RESULT_MAGIC,APX_ABI,__HEXAGON_ARCH__,mode};
    memcpy(out,hdr,16);memcpy(out+16,&start,8);memcpy(out+24,&stop,8);
}
AEEResult apxgraph_run(remote_handle64 h,const unsigned char *req,int n,unsigned char *out,int nr){
    if(h!=HANDLE||!live||!req||!out||n<16||nr<32||word(req)!=APX_ABI)return 1;
    const unsigned wire=word(req+4), count=word(req+8), pos=word(req+12);
    const unsigned mode=wire&((1u<<APX_WORKER_SHIFT)-1);
    const unsigned requested=(wire>>APX_WORKER_SHIFT)&0xffu;
    const int allow_hmx=((wire>>APX_HMX_DISABLE_SHIFT)&1u)==0;
    const int allow_gqa=((wire>>APX_GQA_DISABLE_SHIFT)&1u)==0;
    if(mode==2){
        if(requested||n!=16||nr!=36||count>=APX_MAX_SHARD||!shard[count].data||pos>=shard[count].bytes)return 2;
        const uint64_t start=HAP_perf_get_time_us();
        const uint32_t v=shard[count].data[pos];
        memcpy(out+32,&v,4);reply(out,mode,start,HAP_perf_get_time_us());return 0;
    }
    if(mode==APX_PROF_READ){
        if(requested||n!=16||nr!=32+(int)sizeof(apx_prof))return 2;
        memcpy(out+32,apx_prof,sizeof(apx_prof));
        reply(out,mode,0,0);return 0;
    }
    if((mode>1&&mode!=APX_NO_LOGITS&&mode!=APX_ARGMAX_LOGITS)||!requested||requested>APX_MAX_HVX_WORKERS||!graph.workspace||!count||
       count>(mode==1?APX_MAX_BATCH:(mode==APX_ARGMAX_LOGITS?1u:APX_MAX_WIDE_BATCH))||
       pos!=graph.pos||n!=16+(int)(4*count)||
       nr!=32+(mode==APX_ARGMAX_LOGITS?4:(int)(4*graph.vocab*(mode==1?count:(mode==0?1:0)))))return 3;
    uint32_t ids[APX_MAX_WIDE_BATCH];memcpy(ids,req+16,4*count);
    int rc=qurt_hvx_lock(QURT_HVX_MODE_128B);
    if(rc)return rc;
    const uint64_t start=HAP_perf_get_time_us();
    unsigned active=1;
    if(graph.has_linear_rows)rc=apx_hvx_pool_begin(requested,allow_hmx,allow_gqa,&active);
    if(!rc){
        const int allow_w8a8=allow_hmx&&(((wire>>APX_W8A8_DISABLE_SHIFT)&1u)==0);
        graph.allow_w8a8=(uint8_t)allow_w8a8;
        apx_hvx_pool_set_w8a8(allow_w8a8);
        graph.allow_fused_gate_up=allow_hmx&&((wire>>APX_FUSE_GATE_UP_ENABLE_SHIFT)&1u);
        graph.allow_fused_up=allow_hmx&&
            (graph.allow_fused_gate_up||((wire>>APX_FUSE_UP_ENABLE_SHIFT)&1u));
        rc=apx_graph_eval(&graph,ids,count,mode,nr>32?out+32:NULL);
        if(graph.has_linear_rows){
            const int end=apx_hvx_pool_end();
            if(!rc)rc=end;
        }
    }
    const uint64_t end=HAP_perf_get_time_us();
    const int unlock=qurt_hvx_unlock();
    if(rc)return rc;
    if(unlock)return unlock;
    reply(out,mode|(active<<APX_WORKER_SHIFT),start,end);return 0;
}
