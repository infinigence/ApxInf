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
    const int is_kv = idx >= APX_KV_SHARD_BASE;
    if(h!=HANDLE||!live||idx<0||idx>=APX_MAX_SHARD||fd<0||bytes<=0||shard[idx].data||(!is_kv&&graph.ready))return 1;
    void *va=NULL;uint64 pa=0;
    int rc=HAP_mmap_get(fd,&va,&pa);
    if(rc)return rc;
    if(!va){HAP_mmap_put(fd);return 2;}
    if(!is_kv){
        rc=qurt_mem_cache_clean((qurt_addr_t)(uintptr_t)va,(qurt_size_t)bytes,QURT_MEM_CACHE_INVALIDATE,QURT_MEM_DCACHE);
        if(rc){HAP_mmap_put(fd);return rc;}
    }
    shard[idx].data=va;shard[idx].bytes=(unsigned)bytes;shard[idx].fd=fd;
    return 0;
}
AEEResult apxgraph_bind(remote_handle64 h,int w,int idx,int offset){
    if(h!=HANDLE||!live||!graph.workspace||graph.ready||w<0||(unsigned)w>=graph.nw||idx<0||idx>=APX_KV_SHARD_BASE||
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
static void clear_kv_ptr_in_shard(const uint8_t *base, unsigned bytes) {
    const uintptr_t lo = (uintptr_t)base;
    const uintptr_t hi = lo + (uintptr_t)bytes;
    for (unsigned l = 0; l < graph.caches; ++l) {
        if (graph.k_layer[l]) {
            const uintptr_t p = (uintptr_t)graph.k_layer[l];
            if (p >= lo && p < hi) graph.k_layer[l] = NULL;
        }
        if (graph.v_layer[l]) {
            const uintptr_t p = (uintptr_t)graph.v_layer[l];
            if (p >= lo && p < hi) graph.v_layer[l] = NULL;
        }
    }
}
AEEResult apxgraph_run(remote_handle64 h,const unsigned char *req,int n,unsigned char *out,int nr){
    if(h!=HANDLE||!live||!req||!out||n<16||nr<32||word(req)!=APX_ABI)return 1;
    const unsigned wire=word(req+4), count=word(req+8), pos=word(req+12);
    const unsigned mode=wire&((1u<<APX_WORKER_SHIFT)-1);
    const unsigned requested=(wire>>APX_WORKER_SHIFT)&0xffu;
    const int allow_hmx=((wire>>APX_HMX_DISABLE_SHIFT)&1u)==0;
    const int allow_gqa=((wire>>APX_GQA_DISABLE_SHIFT)&1u)==0;
    const unsigned window_mode=((wire>>APX_WINDOW_SHIFT)&1u)!=0;
    if(mode==2){
        if(requested||n!=16||nr!=36||count>=APX_MAX_SHARD||!shard[count].data||pos>=shard[count].bytes)return 2;
        const uint64_t start=HAP_perf_get_time_us();
        const uint32_t v=shard[count].data[pos];
        memcpy(out+32,&v,4);reply(out,mode,start,HAP_perf_get_time_us());return 0;
    }
    if(mode==APX_PROF_READ){
        if(requested||n!=16||nr!=32+(int)sizeof(apx_prof))return 2;
        uint64_t prof_us[24];
        for(unsigned i=0;i<24u;i++)
            prof_us[i]=(i==11u)?apx_prof[i]:HAP_perf_qtimer_count_to_us(apx_prof[i]);
        memcpy(out+32,prof_us,sizeof(prof_us));
        reply(out,mode,0,0);return 0;
    }
    if(mode==APX_KV_BIND){
        if(requested||n!=32||nr!=32||!graph.workspace||count>=graph.caches)return 2;
        const unsigned k_shard=word(req+16), k_off=word(req+20);
        const unsigned v_shard=word(req+24), v_off=word(req+28);
        if(k_shard<APX_KV_SHARD_BASE||k_shard>=APX_MAX_SHARD||!shard[k_shard].data||
           v_shard<APX_KV_SHARD_BASE||v_shard>=APX_MAX_SHARD||!shard[v_shard].data||
           (k_off&127u)||(v_off&127u))return 2;
        const size_t layer_bytes=(size_t)graph.kv_alloc_cap*graph.kv*sizeof(uint16_t);
        if((size_t)k_off>shard[k_shard].bytes||layer_bytes>shard[k_shard].bytes-(size_t)k_off||
           (size_t)v_off>shard[v_shard].bytes||layer_bytes>shard[v_shard].bytes-(size_t)v_off)return 2;
        graph.k_layer[count]=(uint16_t *)(uintptr_t)(shard[k_shard].data+k_off);
        graph.v_layer[count]=(uint16_t *)(uintptr_t)(shard[v_shard].data+v_off);
        reply(out,mode,0,0);return 0;
    }
    if(mode==APX_SET_KV_CAP){
        if(requested||n!=16||nr!=32||!graph.workspace||!count||count>graph.capacity||count<graph.pos)return 2;
        graph.kv_alloc_cap=count;
        reply(out,mode,0,0);return 0;
    }
    if(mode==APX_SET_POS){
        if(requested||n!=16||nr!=32||!graph.workspace||count>graph.pos)return 2;
        graph.pos=count;
        reply(out,mode,0,0);return 0;
    }
    if(mode==APX_SHARD_DETACH){
        if(requested||n!=16||nr!=32||count<APX_KV_SHARD_BASE||count>=APX_MAX_SHARD||!shard[count].data)return 2;
        clear_kv_ptr_in_shard(shard[count].data,shard[count].bytes);
        int rc=HAP_mmap_put(shard[count].fd);
        if(rc)return rc;
        shard[count].data=NULL;shard[count].bytes=0;shard[count].fd=-1;
        reply(out,mode,0,0);return 0;
    }
    if(mode==APX_KV_BIND_BATCH){
        if(requested||nr!=32||!graph.workspace||!count||count>graph.caches||n!=16+(int)(20*count))return 2;
        const size_t layer_bytes=(size_t)graph.kv_alloc_cap*graph.kv*sizeof(uint16_t);
        for(unsigned i=0;i<count;i++){
            const int off=16+(int)(20*i);
            const unsigned layer=word(req+off);
            const unsigned k_shard=word(req+off+4), k_off=word(req+off+8);
            const unsigned v_shard=word(req+off+12), v_off=word(req+off+16);
            if(layer>=graph.caches||k_shard<APX_KV_SHARD_BASE||k_shard>=APX_MAX_SHARD||!shard[k_shard].data||
               v_shard<APX_KV_SHARD_BASE||v_shard>=APX_MAX_SHARD||!shard[v_shard].data||
               (k_off&127u)||(v_off&127u))return 2;
            if((size_t)k_off>shard[k_shard].bytes||layer_bytes>shard[k_shard].bytes-(size_t)k_off||
               (size_t)v_off>shard[v_shard].bytes||layer_bytes>shard[v_shard].bytes-(size_t)v_off)return 2;
        }
        for(unsigned i=0;i<count;i++){
            const int off=16+(int)(20*i);
            const unsigned layer=word(req+off);
            const unsigned k_shard=word(req+off+4), k_off=word(req+off+8);
            const unsigned v_shard=word(req+off+12), v_off=word(req+off+16);
            graph.k_layer[layer]=(uint16_t *)(uintptr_t)(shard[k_shard].data+k_off);
            graph.v_layer[layer]=(uint16_t *)(uintptr_t)(shard[v_shard].data+v_off);
        }
        reply(out,mode,0,0);return 0;
    }
    if(mode==APX_SHARD_DETACH_BATCH){
        if(requested||nr!=32||!count||count>APX_MAX_SHARD||n!=16+(int)(4*count))return 2;
        uint8_t seen[APX_MAX_SHARD]={0};
        for(unsigned i=0;i<count;i++){
            const unsigned idx=word(req+16+(int)(4*i));
            if(idx<APX_KV_SHARD_BASE||idx>=APX_MAX_SHARD||!shard[idx].data||seen[idx])return 2;
            seen[idx]=1;
        }
        for(unsigned i=0;i<count;i++){
            const unsigned idx=word(req+16+(int)(4*i));
            clear_kv_ptr_in_shard(shard[idx].data,shard[idx].bytes);
            int rc=HAP_mmap_put(shard[idx].fd);
            if(rc)return rc;
            shard[idx].data=NULL;shard[idx].bytes=0;shard[idx].fd=-1;
        }
        reply(out,mode,0,0);return 0;
    }
    const int extra = window_mode ? 16 : 0;
    if((mode>1&&mode!=APX_NO_LOGITS&&mode!=APX_ARGMAX_LOGITS)||!requested||requested>APX_MAX_HVX_WORKERS||!graph.workspace||!count||
       count>(mode==1?APX_MAX_BATCH:APX_MAX_WIDE_BATCH)||
       pos!=graph.pos||n!=16+(int)(4*count)+extra)return 3;
    unsigned op_begin=0, op_end=graph.no, layer_begin=0, layer_end=graph.caches, is_last=1;
    if(window_mode){
        const int off=16+(int)(4*count);
        op_begin=word(req+off);
        op_end=word(req+off+4);
        layer_begin=word(req+off+8);
        const unsigned lef=word(req+off+12);
        is_last=(lef>>31)&1u;
        layer_end=lef&0x7fffffffu;
        if(op_begin>=op_end||op_end>graph.suffix||layer_begin>=layer_end||layer_end>graph.caches)return 3;
    }
    const unsigned eff_mode = is_last ? mode : APX_NO_LOGITS;
    if(nr!=32+(eff_mode==APX_ARGMAX_LOGITS?4:(int)(4*graph.vocab*(eff_mode==1?count:(eff_mode==0?1:0)))))return 3;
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
        graph.prof_decode=(uint8_t)(((wire>>APX_PROF_SHIFT)&1u)!=0);
        rc=apx_graph_eval_window(&graph,ids,count,eff_mode,nr>32?out+32:NULL,
                                 op_begin,op_end,layer_begin,layer_end,is_last,window_mode);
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
