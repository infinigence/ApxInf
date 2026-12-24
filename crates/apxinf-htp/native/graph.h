#ifndef APX_GRAPH_H
#define APX_GRAPH_H
#include <stdint.h>
#include <stddef.h>
#include "ops.h"

enum { APX_PROBE=0, APX_GATHER=1, APX_RMS=2, APX_LINEAR=3, APX_ROPE_CACHE=4,
       APX_GQA=5, APX_ADD=6, APX_SWIGLU=7, APX_LINEAR_ROWS=8 };
enum { APX_NO_LOGITS=3, APX_ARGMAX_LOGITS=4, APX_PROF_READ=5,
       APX_KV_BIND=6, APX_SET_POS=7, APX_SHARD_DETACH=8,
       APX_KV_BIND_BATCH=9, APX_SHARD_DETACH_BATCH=10,
       APX_SET_KV_CAP=11 };
enum { APX_PLAN_MAGIC=0x41505850, APX_RESULT_MAGIC=0x41505847, APX_ABI=2,
       APX_MAX_ACT=32, APX_MAX_WEIGHT=512, APX_MAX_OP=1024, APX_MAX_SHARD=256,
       APX_KV_SHARD_BASE=64,
       APX_MAX_HVX_WORKERS=6, APX_WORKER_SHIFT=8, APX_HMX_DISABLE_SHIFT=16,
       APX_GQA_DISABLE_SHIFT=17,
       APX_FUSE_UP_ENABLE_SHIFT=19,
       APX_FUSE_GATE_UP_ENABLE_SHIFT=20,
       APX_W8A8_DISABLE_SHIFT=21,
       APX_WINDOW_SHIFT=22,
       APX_PROF_SHIFT=25,
       /* Full-logits requests keep the 64-token cap; last-row prefill may
        * carry up to 256 tokens so long prompts share a single weight pass. */
       APX_MAX_BATCH=64, APX_MAX_WIDE_BATCH=256, APX_MAX_CTX=131072 };
struct apx_weight { uint32_t cols, rows, type, size; const uint8_t *data; };
struct apx_act { uint32_t n; float *data; };
struct apx_inst { uint32_t code, a,b,c,d,e,f,g; };
struct apx_plan {
    unsigned na,nw,no,suffix,output,vocab,capacity,kv_alloc_cap,caches,kv,head,pos;
    float eps;
    struct apx_act a[APX_MAX_ACT];
    struct apx_weight w[APX_MAX_WEIGHT];
    struct apx_inst op[APX_MAX_OP];
    float *workspace,*cs,*sn,*scores,*batch,*batch_alloc;
    uint16_t *kc,*vc,*kc_alloc,*vc_alloc;
    uint16_t *k_layer[64], *v_layer[64];
    double rope_inv_freq[128];
    float rope_inv_freq_f[128];
    float rope_step_c[128];
    float rope_step_s[128];
    unsigned rope_pos0, rope_len;
    uint32_t batch_off[APX_MAX_ACT];
    uint32_t batch_stride, batch_tokens;
    /* Bits mark SwiGLU instructions whose Up input can stay in VTCM. */
    uint32_t fused_glu[APX_MAX_OP / 32];
    uint8_t ready, has_linear_rows, batch_failed, allow_fused_up, allow_fused_gate_up, allow_w8a8, kv_external, prof_decode;
};
int apx_plan_create(struct apx_plan *p, const uint8_t *blob, size_t len);
void apx_plan_free(struct apx_plan *p);
int apx_graph_eval(struct apx_plan *p, const uint32_t *ids, unsigned n,
                   unsigned all_rows, void *out);
int apx_graph_eval_window(struct apx_plan *p, const uint32_t *ids, unsigned n,
                          unsigned all_rows, void *out,
                          unsigned op_begin, unsigned op_end,
                          unsigned layer_begin, unsigned layer_end,
                          unsigned is_last, unsigned window_mode);
#ifdef __hexagon__
extern uint64_t apx_prof[24];
#endif
#endif
