#include "apxgraph.h"
#include <linux/dma-buf.h>
#include <sys/ioctl.h>
#include <rpcmem.h>
#include <errno.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

// FastRPC waits let the host CPU drop into deep idle; waking it back adds
// 2-4 ms to every cDSP request. A runnable helper thread keeps the cluster
// busy for the lifetime of an open session so requests return promptly.
static pthread_mutex_t apx_spin_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_t apx_spin_th;
static int apx_spin_refs;
static int apx_spin_running;
static int apx_spin_go;

static void *apx_spin_helper(void *arg)
{
    (void)arg;
    while (__atomic_load_n(&apx_spin_go, __ATOMIC_ACQUIRE)) {
        for (int i = 0; i < 4096; i++) __asm__ volatile("" ::: "memory");
        __asm__ volatile("yield" ::: "memory");
    }
    return NULL;
}

static void apx_spin_acquire(void)
{
    pthread_mutex_lock(&apx_spin_mu);
    if (apx_spin_refs++ == 0) {
        __atomic_store_n(&apx_spin_go, 1, __ATOMIC_RELEASE);
        if (pthread_create(&apx_spin_th, NULL, apx_spin_helper, NULL) == 0)
            apx_spin_running = 1;
        else
            apx_spin_go = 0;
    }
    pthread_mutex_unlock(&apx_spin_mu);
}
static void apx_spin_release(void)
{
    pthread_mutex_lock(&apx_spin_mu);
    if (apx_spin_refs > 0 && --apx_spin_refs == 0 && apx_spin_running) {
        __atomic_store_n(&apx_spin_go, 0, __ATOMIC_RELEASE);
        pthread_join(apx_spin_th, NULL);
        apx_spin_running = 0;
    }
    pthread_mutex_unlock(&apx_spin_mu);
}

int apx_open(const char *module,uint64_t *out){
    struct remote_rpc_control_unsigned_module pd={.domain=CDSP_DOMAIN_ID,.enable=1};
    int rc=remote_session_control(DSPRPC_CONTROL_UNSIGNED_MODULE,&pd,sizeof pd);
    if(rc)return rc;
    const char *suffix=strchr(apxgraph_URI,'?');
    char uri[256];
    int n=snprintf(uri,sizeof uri,"file:///%s%s%s",module,suffix,CDSP_DOMAIN);
    if(n<0||(size_t)n>=sizeof uri)return 1;
    remote_handle64 h=0;
    rc=apxgraph_open(uri,&h);
    if(!rc){
        *out=h;
        apx_spin_acquire();
    }
    return rc;
}
int apx_close(uint64_t h){
    int rc=apxgraph_close(h);
    apx_spin_release();
    return rc;
}
void *apx_alloc(int len){return rpcmem_alloc(RPCMEM_HEAP_ID_SYSTEM,RPCMEM_DEFAULT_FLAGS,len);}
void apx_free(void *p){rpcmem_free(p);}
int apx_fd(void *p){return rpcmem_to_fd(p);}
int apx_sync(int fd,int end){
    struct dma_buf_sync s={.flags=DMA_BUF_SYNC_WRITE|(end?DMA_BUF_SYNC_END:DMA_BUF_SYNC_START)};
    int rc;
    do{rc=ioctl(fd,DMA_BUF_IOCTL_SYNC,&s);}while(rc<0&&(errno==EINTR||errno==EAGAIN));
    return rc<0?errno:0;
}
int apx_map(int fd,void *p,int len){return fastrpc_mmap(CDSP_DOMAIN_ID,fd,p,0,(size_t)len,FASTRPC_MAP_FD);}
int apx_unmap(int fd,void *p,int len){return fastrpc_munmap(CDSP_DOMAIN_ID,fd,p,(size_t)len);}
int apx_prepare(uint64_t h,const uint8_t *p,int n){return apxgraph_prepare(h,p,n);}
int apx_attach(uint64_t h,int idx,int fd,int len){return apxgraph_attach(h,idx,fd,len);}
int apx_bind(uint64_t h,int w,int idx,int offset){return apxgraph_bind(h,w,idx,offset);}
int apx_reset(uint64_t h){return apxgraph_reset(h);}
int apx_run(uint64_t h,const uint8_t *p,int n,uint8_t *out,int nr){return apxgraph_run(h,p,n,out,nr);}
