#define APX_HVX 1
#include "graph.h"
#include "hvx_pool.h"
#include "hmx_prefill.h"
#include "hmx_w8a8.h"
#include "gqa_decode_d3.h"
#include "platform.h"
#include <qurt_thread.h>
#include <qurt_sem.h>
#include <qurt_hvx.h>
#include <qurt_memory.h>
#include <HAP_perf.h>

static inline void hvx_flush_dcache(const void *ptr, size_t bytes) {
#if defined(__hexagon__)
    if (!ptr || !bytes) return;
    const uintptr_t a0 = (uintptr_t)ptr & ~(uintptr_t)63u;
    const uintptr_t a1 = ((uintptr_t)ptr + bytes + 63u) & ~(uintptr_t)63u;
    qurt_mem_cache_clean((qurt_addr_t)a0, (qurt_size_t)(a1 - a0),
                         QURT_MEM_CACHE_FLUSH, QURT_MEM_DCACHE);
#else
    (void)ptr; (void)bytes;
#endif
}
#if defined(__hexagon__)
#include <hexagon_protos.h>
#endif

#define WORKER_STACK (32u * 1024u)
#define ROW_ALIGNMENT 32u // 128-byte boundaries for F32 outputs

enum { JOB_LINEAR = 0, JOB_GQA_DECODE = 1, JOB_GQA_BATCH = 2, JOB_SWIGLU_BATCH = 3,
       JOB_TILE_PACK = 4, JOB_RMS_BATCH = 5, JOB_ADD_BATCH = 6,
       JOB_GATHER_BATCH = 7, JOB_ROPE_BATCH = 8,
       JOB_HMX_PACK = 9, JOB_HMX_DEQ = 10, JOB_HMX_OUT = 11,
       JOB_TILE_MULTI = 12, JOB_GQA_PREP = 13, JOB_GQA_COMP = 14,
       JOB_HMX_GQA_PREP = 15, JOB_HMX_GQA_SOFT = 16, JOB_HMX_GQA_OUT = 17,
       JOB_HMX_GQA_OLD = 18,
       JOB_HMX_UP_SWIGLU = 22, JOB_HMX_GATE_UP_SWIGLU = 23,
       JOB_HMX_W8A8_PACK = 24, JOB_HMX_W8A8_RESCALE = 25,
       JOB_HMX_W8A8_OUT = 26, JOB_HMX_W8A8_GU_SWIGLU = 27,
       JOB_HMX_GQA_SOFT_WIDE = 28, JOB_HMX_GQA_OUT_WIDE = 29,
       JOB_HMX_W8A8_RMS_PACK = 30, JOB_VTCM_COPY = 31,
       JOB_HMX_GQA_PREP_KH = 32, JOB_HMX_GQA_SOFT_WIDE_KH = 33,
       JOB_HMX_GQA_OUT_WIDE_KH = 34, JOB_HMX_GQA_W8PACK_KH0 = 35,
       JOB_HMX_GQA_W8PACK_KH1 = 36, JOB_HMX_W8A8_OUT_ADD_RMS_PACK = 37,
       JOB_ARGMAX = 38,
       JOB_HMX_FLASH_PREP_Q = 39, JOB_HMX_FLASH_PREP_K = 40,
       JOB_HMX_FLASH_PREP_V = 41, JOB_HMX_FLASH_SOFT = 42,
       JOB_HMX_FLASH_OACC = 43, JOB_HMX_FLASH_OUT = 44,
       JOB_HMX_FLASH_DEC_SOFT = 45, JOB_HMX_FLASH_DEC_OACC = 46,
       JOB_HMX_W8A8_RESCALE_SB = 47, JOB_HMX_FLASH_OACC_SOFT = 48,
       JOB_HMX_W8A8_OUT_QKV = 49, JOB_HMX_FLASH_DEC_OACC_PAR = 50,
       JOB_TILE_LINEAR_HOOK = 51, JOB_TILE_GU_SWIGLU_PACK = 52,
       JOB_TILE_ARGMAX = 53,
       JOB_HMX_W8A8_OUT_CHUNK = 54,
       JOB_HMX_W8A8_GU_CHUNK_SWIGLU = 55,
       JOB_HMX_W8A8_GU_PASS2_PACK = 56,
       JOB_HMX_W8A8_OUT_GROUP_ADD_RMS = 57,
       JOB_HMX_W8A8_RMS_PACK_P2 = 58,
       JOB_HMX_W8A8_GU_HALF1_PACK = 59 };
enum hmx_epilogue { HMX_STORE_F32, HMX_UP_SWIGLU, HMX_GATE_UP_SWIGLU };
struct r16_stage {
    uint8_t *act;
    unsigned soft_hi;
    unsigned flags[APX_MAX_HVX_WORKERS];
};
struct job {
    int kind;
    float *out;
    const float *x;
    const uint8_t *weights;
    unsigned cols, first, end, type;
    unsigned tokens, x_stride, out_stride, layout, prepacked, pack_act;
    const struct apx_q8_block *pack;
    const uint8_t *actv;
    unsigned act_stride;
    void *tile_slot;
    unsigned lane;
    const uint16_t *k, *v;
    unsigned hq, hk, d, visible, pos0;
    const uint32_t *ids;
    const float *w;
    float eps;
    float *q, *kb;
    const float *vb, *cos, *sin;
    uint16_t *kc, *vc;
    unsigned qh, kh, head_half, capacity, kv;
    unsigned q_stride, k_stride, v_stride;
    unsigned act_half_bytes;
    const struct apx_hmx_gqa_plan *gplan;
    const struct apx_hmx_flash_plan *fplan;
    const struct apx_hmx_flash_wave *fwave;
    const struct apx_hmx_flash_wave *fwave2;
    unsigned fraw_idx;
    const struct apx_hmx_w8a8_plan *w8p;
    const struct apx_hmx_w8a8_gu_plan *w8gu;
    const struct apx_hmx_w8a8_qkv_epi *w8epi;
    int w8_write_fp32;
    uint8_t *w8_dst, *w8_bias;
    const uint8_t *w8_meta;
    float *w8_dw;
    unsigned gkh, ghalf;
    const float *rms_w;
    float rms_r;
    const uint8_t *up_w;
    uint8_t *act_down;
    int has_hook, need_q6;
};
struct worker {
    qurt_thread_t tid;
    qurt_sem_t next, done;
    struct job job;
    int lock, stop, park, err, active_spin, use_pool_job;
    unsigned j_first, j_end;
    uint32_t host_gen;
    _Alignas(128) uint32_t go_gen;
    _Alignas(128) uint32_t done_gen;
};
static struct job pool_job;
static inline void pool_wake_worker(struct worker *w) {
    __atomic_store_n(&w->go_gen, ++w->host_gen, __ATOMIC_RELEASE);
}
static inline void pool_wait_worker(struct worker *w) {
    const uint32_t want = w->host_gen;
    while (__atomic_load_n(&w->done_gen, __ATOMIC_ACQUIRE) != want) {
#if defined(__hexagon__)
        __asm__ volatile("pause(#16)" ::: "memory");
#endif
    }
}
static struct worker workers[APX_MAX_HVX_WORKERS - 1];
static unsigned pool_alive;
static _Alignas(128) uint8_t stacks[APX_MAX_HVX_WORKERS - 1][WORKER_STACK];
// Packed Q8 activations for the Q4_K header layout. Batch calls use up to 32
// tokens of at most 2048 columns (8 blocks each).
static _Alignas(128) struct apx_q8_block q8_pack_buf[32 * 8];
// Per-lane GQA score scratch: 2*ceil(visible/32)*32 floats for visible<=2048.
static _Alignas(128) float gqa_scratch[APX_MAX_HVX_WORKERS][4096];
static uint32_t argmax_idx[APX_MAX_HVX_WORKERS];
static float argmax_val[APX_MAX_HVX_WORKERS];
static int argmax_rc[APX_MAX_HVX_WORKERS];
static unsigned lanes = 1;
static inline void pool_wake_shared_range(unsigned total) {
    unsigned q, r;
    if (__builtin_expect(lanes == 6u, 1)) {
        q = (unsigned)(((uint64_t)total * 0x2aaaaaabULL) >> 32);
        r = total - 6u * q;
    } else {
        q = total / lanes;
        r = total % lanes;
    }
    unsigned cur = q + (r ? 1u : 0u);
    for (unsigned i = 1; i < lanes; ++i) {
        struct worker *w = &workers[i - 1];
        const unsigned cnt = q + (i < r ? 1u : 0u);
        w->err = 0;
        w->use_pool_job = 1;
        w->j_first = cur;
        w->j_end = cur + cnt;
        cur += cnt;
        pool_wake_worker(w);
    }
}
static inline unsigned pool_lane0_end(unsigned total) {
    unsigned q, r;
    if (__builtin_expect(lanes == 6u, 1)) {
        q = (unsigned)(((uint64_t)total * 0x2aaaaaabULL) >> 32);
        r = total - 6u * q;
    } else {
        q = total / lanes;
        r = total % lanes;
    }
    return q + (r ? 1u : 0u);
}
// Adjacent projections sharing one activation vector (q/k, gate/up) reuse the
// packed Q8 blocks until any other tape op runs or a batch overwrites them.
static const float *pack_cache_x;
static unsigned pack_cache_cols;
static int pack_cache_valid;
// Tile kernels keep broadcast activation packs in VTCM. Adjacent projections
// sharing one activation vector reuse them until any other tape op runs.
static const float *tile_cache_x;
static uint8_t *tile_cache_act_ptr;
static unsigned tile_cache_cols, tile_cache_tokens, tile_cache_x_stride, tile_cache_layout;
static int tile_cache_valid, tile_cache_need_q6;
static _Alignas(128) uint32_t g_tile_pack_done;
static struct apx_tile_argmax_out g_tile_amax[APX_MAX_HVX_WORKERS];
static const float *g_tile_hook_x, *g_tile_hook_wrms;
static float g_tile_hook_r;
static unsigned g_tile_hook_cols, g_tile_hook_layout;
static int g_tile_hook_active, g_tile_hook_need_q6;
static uint8_t *g_tile_hook_dst;
static uint8_t *tile_vtcm;
static inline uint8_t *tile_current_act_ptr(void) {
    return tile_cache_act_ptr ? tile_cache_act_ptr : tile_vtcm;
}
static inline void tile_make_hook(struct apx_tile_pack_hook *h,
                                  const float *x, const float *w_rms, float rms_r,
                                  unsigned cols, unsigned layout, int need_q6,
                                  unsigned lane, uint8_t *dst) {
    const unsigned G = cols / 32u;
    h->x = x;
    h->w_rms = w_rms;
    h->rms_r = rms_r;
    h->cols = cols;
    h->layout = layout;
    h->need_q6 = need_q6;
    h->act_dst = dst;
    h->u0 = (unsigned)(((uint64_t)G * lane) / lanes);
    h->u1 = (unsigned)(((uint64_t)G * (lane + 1u)) / lanes);
    h->done_cnt = &g_tile_pack_done;
    h->total_lanes = lanes;
}
static inline void tile_run_pack_hook_pool(const struct apx_tile_pack_hook *hook) {
    if (!hook) return;
    if (hook->w_rms)
        apx_tile_rms_pack_vtcm_flat(hook->x, hook->w_rms, hook->rms_r, hook->cols,
                                    hook->act_dst, hook->u0, hook->u1,
                                    hook->layout, hook->need_q6);
    else
        apx_tile_pack_vtcm_flat_ex(hook->x, hook->cols, hook->act_dst,
                                   apx_tile_act_bytes(hook->cols), 1u, 0u,
                                   hook->u0, hook->u1, hook->layout, hook->need_q6);
    __asm__ volatile("syncht" ::: "memory");
    if (hook->done_cnt && hook->total_lanes > 1u) {
        __atomic_add_fetch(hook->done_cnt, 1u, __ATOMIC_RELEASE);
        while (__atomic_load_n(hook->done_cnt, __ATOMIC_ACQUIRE) < hook->total_lanes) {
#if defined(__hexagon__)
            __asm__ volatile("pause(#16)" ::: "memory");
#endif
        }
    }
}
// HMX prefill activation cache lives in the lower VTCM region; the tile path
// and HMX path invalidate each other because both reuse offset 0.
static const float *hmx_cache_x;
static unsigned hmx_cache_cols, hmx_cache_tokens, hmx_cache_x_stride;
static unsigned hmx_cache_act_off;
static int hmx_cache_valid;
/* One-shot VTCM activation handoff from the fused Gate/Up SwiGLU epilogue to
 * the immediately following Down projection. */
static const float *hmx_handoff_x;
static unsigned hmx_handoff_tokens, hmx_handoff_x_stride;
static unsigned hmx_handoff_act_off, hmx_handoff_out_off;
static int hmx_handoff_valid;
static const float *hmx_pend_x;
static unsigned hmx_pend_tokens, hmx_pend_x_stride;
static unsigned hmx_pend_act_off, hmx_pend_out_off;
static int hmx_enabled = 1;
static int hmx_gqa_enabled = 1;
static int hmx_w8a8_enabled = 1;
static int hmx_unavailable;
static const float *w8_cache_x;
static unsigned w8_cache_cols, w8_cache_tokens, w8_cache_x_stride;
static unsigned w8_cache_act_off, w8_cache_da_off;
static int w8_cache_valid;
static const float *w8_q_vtcm_key;
static unsigned w8_q_vtcm_tokens;
static unsigned w8_q_vtcm_off;
static int w8_q_vtcm_valid;
#define APX_FLASH_Q_VTCM_OFF 7340032u
#define APX_FLASH_Q_VTCM_OFF_512 6291456u
static size_t tile_vtcm_bytes;
static struct apx_tile_spec tile_multi_specs[APX_TILE_MULTI_MAX];
static unsigned tile_multi_count;
static int tile_multi_lane(unsigned lane);
void apx_hvx_pool_pack_reset(void) {
    pack_cache_valid = 0;
    tile_cache_valid = 0;
    w8_q_vtcm_valid = 0;
    hmx_cache_valid = 0;
    w8_cache_valid = 0;
    hmx_handoff_valid = 0;
}
void apx_hvx_pool_set_w8a8(int allow_w8a8) {
    hmx_w8a8_enabled = allow_w8a8 != 0;
}
int apx_hmx_gqa_is_enabled(void) {
    return hmx_gqa_enabled && hmx_enabled && !hmx_unavailable;
}
void apx_hvx_pool_handoff_arm(void) {
    hmx_handoff_x = hmx_pend_x;
    hmx_handoff_tokens = hmx_pend_tokens;
    hmx_handoff_x_stride = hmx_pend_x_stride;
    hmx_handoff_act_off = hmx_pend_act_off;
    hmx_handoff_out_off = hmx_pend_out_off;
    hmx_handoff_valid = 1;
}
// A failed join must not allow reuse of a live thread's stack or semaphores.
static int broken;

static size_t tile_vtcm_capacity(void) {
    return tile_vtcm_bytes - (size_t)APX_TILE_MAX_LANES * APX_TILE_VTCM_SLOT_BYTES;
}
static uint8_t *tile_lane_slot(unsigned lane) {
    return tile_vtcm + tile_vtcm_capacity() +
           (size_t)lane * APX_TILE_VTCM_SLOT_BYTES;
}

static void worker_main(void *arg) {
    struct worker *w = arg;
    const unsigned lane = (unsigned)(w - workers) + 1u;
    for (;;) {
        w->lock = qurt_hvx_try_lock(QURT_HVX_MODE_128B);
        if (w->lock) {
            w->active_spin = 0;
            qurt_sem_up(&w->done);
            qurt_sem_down(&w->next);
            if (w->stop) {
                qurt_thread_exit(0);
                return;
            }
            continue;
        }
        uint32_t gen = __atomic_load_n(&w->go_gen, __ATOMIC_RELAXED);
        w->active_spin = 1;
        qurt_sem_up(&w->done);
        for (;;) {
            uint32_t g;
            while ((g = __atomic_load_n(&w->go_gen, __ATOMIC_ACQUIRE)) == gen) {
#if defined(__hexagon__)
                __asm__ volatile("pause(#16)" ::: "memory");
#endif
            }
            gen = g;
            if (w->stop || w->park) break;
            struct job j = w->use_pool_job ? pool_job : w->job;
            if (w->use_pool_job) { j.first = w->j_first; j.end = w->j_end; }
            w->use_pool_job = 0;
            w->err = 0;
        if (j.kind == JOB_HMX_GQA_PREP) {
            apx_hmx_gqa_prep_range((uint8_t *)(uintptr_t)j.actv, j.gplan,
                                   j.x, j.k, j.v, j.first, j.end);
            __asm__ volatile("syncht" ::: "memory");
        } else if (j.kind == JOB_HMX_GQA_SOFT) {
            apx_hmx_gqa_soft_range((uint8_t *)(uintptr_t)j.actv, j.gplan,
                                   j.gkh, j.ghalf, lane, j.first, j.end);
            __asm__ volatile("syncht" ::: "memory");
        } else if (j.kind == JOB_HMX_GQA_OUT) {
            struct r16_stage *const stage=j.tile_slot;
            if (stage)
                stage->flags[lane] |= r16_stage_copy_range(j.actv+j.gplan->o_off,
                    stage->act, j.gplan->pos0/32u+j.ghalf, j.gkh, j.first, j.end);
            else
                apx_hmx_gqa_out_range(j.actv, j.gplan, j.out, j.gkh, j.ghalf,
                                      j.first, j.end);
            __asm__ volatile("syncht" ::: "memory");
        } else if (j.kind == JOB_HMX_GQA_SOFT_WIDE) {
            apx_hmx_gqa_soft_wide_range((uint8_t *)(uintptr_t)j.actv, j.gplan,
                                        lane, j.first, j.end);
            __asm__ volatile("syncht" ::: "memory");
        } else if (j.kind == JOB_HMX_GQA_OUT_WIDE) {
            apx_hmx_gqa_out_wide_range(j.actv, j.gplan, j.out, j.first, j.end);
            __asm__ volatile("syncht" ::: "memory");
        } else if (j.kind == JOB_HMX_GQA_PREP_KH) {
            apx_hmx_gqa_prep_kh_range((uint8_t *)(uintptr_t)j.actv, j.gplan,
                                      j.x, j.k, j.v, j.gkh, j.first, j.end);
            __asm__ volatile("syncht" ::: "memory");
        } else if (j.kind == JOB_HMX_GQA_SOFT_WIDE_KH) {
            apx_hmx_gqa_soft_wide_kh_range((uint8_t *)(uintptr_t)j.actv, j.gplan,
                                           j.gkh, lane, j.first, j.end);
            __asm__ volatile("syncht" ::: "memory");
        } else if (j.kind == JOB_HMX_GQA_OUT_WIDE_KH) {
            apx_hmx_gqa_out_wide_kh_range(j.actv, j.gplan, j.out, j.gkh, j.first, j.end);
            __asm__ volatile("syncht" ::: "memory");
        } else if (j.kind == JOB_HMX_GQA_W8PACK_KH0) {
            apx_hmx_gqa_out_w8pack_kh0_range((uint8_t *)(uintptr_t)j.actv, j.gplan, lane, lanes);
            __asm__ volatile("syncht" ::: "memory");
        } else if (j.kind == JOB_HMX_GQA_W8PACK_KH1) {
            apx_hmx_gqa_out_w8pack_kh1_range((uint8_t *)(uintptr_t)j.actv, j.gplan, lane, lanes);
            __asm__ volatile("syncht" ::: "memory");
        } else if (j.kind == JOB_HMX_FLASH_PREP_Q) {
            apx_hmx_flash_prep_q_range((uint8_t *)(uintptr_t)j.actv, j.fplan, j.x, j.first, j.end);
            __asm__ volatile("syncht" ::: "memory");
        } else if (j.kind == JOB_HMX_FLASH_PREP_K) {
            apx_hmx_flash_prep_k_range((uint8_t *)(uintptr_t)j.actv, j.fplan, j.fraw_idx, j.visible, j.gkh, j.first, j.end);
            __asm__ volatile("syncht" ::: "memory");
        } else if (j.kind == JOB_HMX_FLASH_PREP_V) {
            apx_hmx_flash_prep_v_range((uint8_t *)(uintptr_t)j.actv, j.fplan, j.fraw_idx, j.visible, j.gkh, j.first, j.end);
            __asm__ volatile("syncht" ::: "memory");
        } else if (j.kind == JOB_HMX_FLASH_SOFT) {
            apx_hmx_flash_soft_range((uint8_t *)(uintptr_t)j.actv, j.fplan, j.fwave, lane, j.first, j.end);
            __asm__ volatile("syncht" ::: "memory");
        } else if (j.kind == JOB_HMX_FLASH_OACC) {
            apx_hmx_flash_oacc_range((uint8_t *)(uintptr_t)j.actv, j.fplan, j.fwave, j.first, j.end);
            __asm__ volatile("syncht" ::: "memory");
        } else if (j.kind == JOB_HMX_FLASH_OACC_SOFT) {
            apx_hmx_flash_oacc_range((uint8_t *)(uintptr_t)j.actv, j.fplan, j.fwave, j.first, j.end);
            apx_hmx_flash_soft_range((uint8_t *)(uintptr_t)j.actv, j.fplan, j.fwave2, lane, j.first, j.end);
            __asm__ volatile("syncht" ::: "memory");
        } else if (j.kind == JOB_HMX_FLASH_OUT) {
            apx_hmx_flash_out_range(j.actv, j.fplan, j.out, j.first, j.end);
            __asm__ volatile("syncht" ::: "memory");
        } else if (j.kind == JOB_HMX_FLASH_DEC_SOFT) {
            apx_hmx_flash_dec_soft_range((uint8_t *)(uintptr_t)j.actv, j.fplan, j.visible, lane, j.first, j.end);
            __asm__ volatile("syncht" ::: "memory");
        } else if (j.kind == JOB_HMX_FLASH_DEC_OACC_PAR) {
            apx_hmx_flash_dec_oacc_range((uint8_t *)(uintptr_t)j.actv, j.fplan, j.first, j.end);
            __asm__ volatile("syncht" ::: "memory");
        } else if (j.kind == JOB_HMX_FLASH_DEC_OACC) {
            apx_hmx_flash_out_w8pack_range((uint8_t *)(uintptr_t)j.actv, j.fplan,
                                           j.w8_dst, j.w8_dw, j.tokens, lane, lanes);
            __asm__ volatile("syncht" ::: "memory");
        } else if (j.kind == JOB_HMX_GQA_OLD) {
            apx_gqa_old_pair_lane(j.out, j.x, j.k, j.v, gqa_scratch[lane],
                                  j.hq, j.hk, j.pos0, j.tokens, j.x_stride,
                                  j.out_stride, lane, lanes);
            __asm__ volatile("syncht" ::: "memory");
        } else if (j.kind == JOB_HMX_PACK) {
            uint8_t *act = (uint8_t *)(uintptr_t)j.actv;
            if (j.tokens > 32u)
                apx_hmx_pack_wide_range(j.x, j.cols, act, j.act_half_bytes,
                                        j.tokens, j.x_stride, j.first, j.end);
            else
                apx_hmx_pack_range(j.x, j.cols, act, j.tokens, j.x_stride,
                                   j.first, j.end);
            __asm__ volatile("syncht" ::: "memory");
        } else if (j.kind == JOB_HMX_W8A8_PACK) {
            apx_hmx_w8a8_pack_act_range(j.x, j.cols, j.tokens, j.x_stride,
                                        j.w8_dst, j.w8_dw, j.gkh, lane, lanes);
            __asm__ volatile("syncht" ::: "memory");
        } else if (j.kind == JOB_HMX_W8A8_RESCALE) {
            apx_hmx_w8a8_rescale_range(j.actv, j.w8_dst, j.w8_dw, j.w8_bias,
                                       j.w8_meta, j.w8p, j.gkh, j.ghalf,
                                       j.first, j.end);
            __asm__ volatile("syncht" ::: "memory");
        } else if (j.kind == JOB_HMX_W8A8_RESCALE_SB) {
            apx_hmx_w8a8_rescale_q4_sb_range(j.actv, j.w8_dst, j.w8_dw, j.w8_bias,
                                             j.w8_meta, j.w8p, j.gkh, j.ghalf,
                                             j.first, j.end);
            __asm__ volatile("syncht" ::: "memory");
        } else if (j.kind == JOB_HMX_W8A8_OUT) {
            apx_hmx_w8a8_out_range(j.out, j.out_stride, j.actv,
                                   (const float *)j.w, (const float *)j.w8_dw,
                                   j.w8p, j.first, j.end, j.w8_write_fp32);
            __asm__ volatile("syncht" ::: "memory");
        } else if (j.kind == JOB_HMX_W8A8_OUT_CHUNK) {
            apx_hmx_w8a8_out_chunk_range(j.out, j.out_stride, j.actv,
                                         (const float *)j.w, (const float *)j.w8_dw,
                                         j.w8p, j.gkh, j.ghalf,
                                         j.first, j.end, j.w8_write_fp32);
            __asm__ volatile("syncht" ::: "memory");
        } else if (j.kind == JOB_HMX_W8A8_GU_CHUNK_SWIGLU) {
            apx_hmx_w8a8_gu_chunk_swiglu_range((uint8_t *)(uintptr_t)j.actv,
                                               j.w8gu, j.weights, j.up_w,
                                               j.gkh, j.ghalf, lane, lanes);
            __asm__ volatile("syncht" ::: "memory");
        } else if (j.kind == JOB_HMX_W8A8_GU_PASS2_PACK) {
            apx_hmx_w8a8_gu_pass2_pack_range((uint8_t *)(uintptr_t)j.actv,
                                             j.w8gu, j.gkh, lane, lanes);
            __asm__ volatile("syncht" ::: "memory");
        } else if (j.kind == JOB_HMX_W8A8_GU_HALF1_PACK) {
            apx_hmx_w8a8_gu_half1_swiglu_pack_range((uint8_t *)(uintptr_t)j.actv,
                                                    j.w8gu, j.weights, j.up_w,
                                                    j.tokens, j.gkh, j.ghalf,
                                                    lane, lanes);
            __asm__ volatile("syncht" ::: "memory");
        } else if (j.kind == JOB_HMX_W8A8_OUT_GROUP_ADD_RMS) {
            apx_hmx_w8a8_out_group_add_rms_range(j.out, j.out_stride, j.w8_dst,
                                                 j.w8p, j.w, j.gkh, j.ghalf,
                                                 j.first, j.end);
            __asm__ volatile("syncht" ::: "memory");
        } else if (j.kind == JOB_HMX_W8A8_RMS_PACK_P2) {
            apx_hmx_w8a8_rms_pack_pass2_range(j.x, j.x_stride, j.w8_dst,
                                              j.w8p, j.w, j.eps,
                                              j.gkh, j.ghalf, lane, lanes);
            __asm__ volatile("syncht" ::: "memory");
        } else if (j.kind == JOB_HMX_W8A8_OUT_QKV) {
            apx_hmx_w8a8_out_qkv_range(j.out, j.out_stride, j.actv,
                                       (const float *)j.w, (const float *)j.w8_dw,
                                       j.w8p, j.first, j.end, j.w8epi);
            __asm__ volatile("syncht" ::: "memory");
        } else if (j.kind == JOB_HMX_W8A8_OUT_ADD_RMS_PACK) {
            apx_hmx_w8a8_out_add_rms_pack_range(j.out, j.out_stride, j.w8_dst,
                                                j.w8p, j.w, j.eps,
                                                j.gkh, j.ghalf, lane, lanes);
            __asm__ volatile("syncht" ::: "memory");
        } else if (j.kind == JOB_HMX_W8A8_RMS_PACK) {
            apx_hmx_w8a8_rms_pack_range(j.x, j.w, j.cols, j.eps, j.tokens,
                                        j.x_stride, j.w8_dst, j.w8_dw,
                                        j.gkh, lane, lanes);
            __asm__ volatile("syncht" ::: "memory");
        } else if (j.kind == JOB_HMX_W8A8_GU_SWIGLU) {
            apx_hmx_w8a8_gu_swiglu_pack_range(j.out, j.out_stride, j.w8_write_fp32,
                                              (uint8_t *)(uintptr_t)j.actv, j.w8gu,
                                              lane, lanes, j.gkh);
            __asm__ volatile("syncht" ::: "memory");
        } else if (j.kind == JOB_VTCM_COPY) {
            apx_hmx_w8a8_copy_vtcm_range(j.w8_dst, j.actv, j.first, j.end);
            __asm__ volatile("syncht" ::: "memory");
        } else if (j.kind == JOB_ARGMAX) {
            argmax_rc[lane] = apx_argmax_f32_range(j.x, j.first, j.end,
                                                   &argmax_idx[lane], &argmax_val[lane]);
        } else if (j.kind == JOB_HMX_DEQ) {
            uint8_t *dst = (uint8_t *)(uintptr_t)j.actv;
            apx_hmx_deq_range(j.weights, dst, j.type, j.first, j.end);
            __asm__ volatile("syncht" ::: "memory");
        } else if (j.kind == JOB_HMX_OUT || j.kind == JOB_HMX_UP_SWIGLU) {
            if (j.kind == JOB_HMX_UP_SWIGLU)
                apx_hmx_up_swiglu_range(j.out, j.out_stride, j.actv, j.tokens,
                                        j.first, j.end);
            else
                apx_hmx_out_range(j.out, j.out_stride, j.actv, j.cols, j.tokens,
                                  j.first, j.end);
            __asm__ volatile("syncht" ::: "memory");
        } else if (j.kind == JOB_HMX_GATE_UP_SWIGLU) {
            apx_hmx_gate_up_swiglu_range(j.out, j.out_stride, j.weights, j.actv,
                                         j.tokens, j.first, j.end,
                                         (int)j.pack_act);
            __asm__ volatile("syncht" ::: "memory");
        } else if (j.kind == JOB_GQA_DECODE) {
            d3_gqa_lane_decode(j.out, j.x, j.k, j.v, gqa_scratch[lane],
                               j.hq, j.hk, j.d, j.visible, lane, lanes);
            __asm__ volatile("syncht" ::: "memory");
        } else if (j.kind == JOB_GQA_BATCH) {
            apx_gqa_lane_batch(j.out, j.x, j.k, j.v, gqa_scratch[lane],
                               j.hq, j.hk, j.d, j.pos0, j.tokens,
                               j.x_stride, j.out_stride, lane, lanes);
        } else if (j.kind == JOB_GQA_PREP) {
            apx_gqa_batch_prep_lane((uint8_t *)(uintptr_t)j.actv, j.x, j.k, j.v,
                                    j.hq, j.hk, j.d, j.pos0, j.tokens,
                                    j.x_stride, j.first, j.end);
            __asm__ volatile("syncht" ::: "memory");
        } else if (j.kind == JOB_GQA_COMP) {
            apx_gqa_batch_comp_lane((const uint8_t *)(uintptr_t)j.actv, j.out,
                                    gqa_scratch[lane], j.x, j.k, j.v, j.hq, j.hk,
                                    j.d, j.pos0, j.tokens, j.x_stride, j.out_stride,
                                    j.first, j.end);
        } else if (j.kind == JOB_SWIGLU_BATCH) {
            apx_swiglu_lane_batch(j.out, j.x, j.d, j.tokens, j.out_stride,
                                  lane, lanes);
        } else if (j.kind == JOB_RMS_BATCH) {
            for (unsigned t = lane; t < j.tokens; t += lanes)
                apx_rms(j.out + (size_t)t * j.out_stride,
                        j.x + (size_t)t * j.x_stride, j.w, j.d, j.eps);
        } else if (j.kind == JOB_ADD_BATCH) {
            apx_add_lane_batch(j.out, j.x, j.d, j.tokens, j.out_stride,
                               lane, lanes);
        } else if (j.kind == JOB_GATHER_BATCH) {
            const size_t rb = apx_row_bytes(j.type, j.cols);
            for (unsigned t = lane; t < j.tokens; t += lanes) {
                if (t + lanes < j.tokens) {
                    const uint8_t *np = j.weights + (size_t)j.ids[t + lanes] * rb;
                    Q6_l2fetch_AP((void *)(uintptr_t)np,
                                  (uint64_t)Q6_R_combine_RlRl((int)rb, 1));
                }
                apx_row_f32(j.out + (size_t)t * j.out_stride,
                            j.weights + (size_t)j.ids[t] * rb, j.cols, j.type);
            }
        } else if (j.kind == JOB_ROPE_BATCH) {
            apx_rope_lane_batch(j.q, j.kb, j.vb, j.cos, j.sin, j.tokens,
                                j.pos0, j.qh, j.kh, j.d, j.head_half,
                                j.kc, j.vc, j.kv, j.q_stride, j.k_stride,
                                j.v_stride, lane, lanes, j.w8_write_fp32);
        } else if (j.kind == JOB_TILE_MULTI) {
            w->err = tile_multi_lane(lane);
        } else if (j.kind == JOB_TILE_LINEAR_HOOK) {
            struct apx_tile_pack_hook hk;
            const struct apx_tile_pack_hook *hkp = NULL;
            if (j.has_hook) {
                tile_make_hook(&hk, j.x, j.rms_w, j.rms_r, j.cols, j.layout,
                               j.need_q6, j.lane, (uint8_t *)(uintptr_t)j.actv);
                hkp = &hk;
            }
            w->err = apx_compact_linear_vtcm_ex(j.out, j.actv, j.weights, j.cols,
                                                j.type, j.first, j.end,
                                                j.tile_slot, j.lane, hkp, NULL);
        } else if (j.kind == JOB_TILE_GU_SWIGLU_PACK) {
            struct apx_tile_pack_hook hk;
            const struct apx_tile_pack_hook *hkp = NULL;
            if (j.has_hook) {
                tile_make_hook(&hk, j.x, j.rms_w, j.rms_r, j.cols, 5u,
                               0, j.lane, (uint8_t *)(uintptr_t)j.actv);
                hkp = &hk;
            }
            w->err = apx_compact_gate_up_swiglu_pack(j.act_down, j.actv, j.weights,
                                                     j.up_w, j.cols, j.first, j.end,
                                                     j.tile_slot, j.lane, j.need_q6, hkp);
            __asm__ volatile("syncht" ::: "memory");
        } else if (j.kind == JOB_TILE_ARGMAX) {
            struct apx_tile_pack_hook hk;
            const struct apx_tile_pack_hook *hkp = NULL;
            if (j.has_hook) {
                tile_make_hook(&hk, j.x, j.rms_w, j.rms_r, j.cols, j.layout,
                               j.need_q6, j.lane, (uint8_t *)(uintptr_t)j.actv);
                hkp = &hk;
            }
            w->err = apx_compact_linear_vtcm_ex(NULL, j.actv, j.weights, j.cols,
                                                j.type, j.first, j.end,
                                                j.tile_slot, j.lane, hkp,
                                                &g_tile_amax[j.lane]);
        } else if (j.kind == JOB_TILE_PACK) {
            const unsigned total = j.tokens * (j.cols / 32u);
            const unsigned u0 = (unsigned)(((uint64_t)total * lane) / lanes);
            const unsigned u1 = (unsigned)(((uint64_t)total * (lane + 1u)) / lanes);
            apx_tile_pack_vtcm_flat(j.x, j.cols, (void *)(uintptr_t)j.actv,
                                    (size_t)j.act_stride,
                                    j.tokens, j.x_stride, u0, u1, j.layout);
            __asm__ volatile("syncht" ::: "memory");
        } else if (j.layout == 4 || j.layout == 5) {
            if (j.tokens == 1)
                w->err = (j.layout == 5)
                    ? apx_compact_linear_vtcm(j.out, j.actv, j.weights, j.cols,
                                              j.type, j.first, j.end,
                                              j.tile_slot, j.lane)
                    : apx_tile_linear_vtcm(j.out, j.actv, j.weights, j.cols,
                                           j.type, j.first, j.end,
                                           j.tile_slot, j.lane);
            else
                w->err = (j.layout == 5)
                    ? apx_compact_linear_vtcm_batch(
                          j.out, j.actv, (uint32_t)j.act_stride, j.weights, j.cols,
                          j.type, j.first, j.end, j.tokens, j.out_stride,
                          j.tile_slot, j.lane)
                    : apx_tile_linear_vtcm_batch(
                          j.out, j.actv, (uint32_t)j.act_stride, j.weights, j.cols,
                          j.type, j.first, j.end, j.tokens, j.out_stride,
                          j.tile_slot, j.lane);
        } else if (j.tokens == 1) {
            if (j.layout == 2)
                apx_linear_q8_hdr(j.out, j.pack, j.weights, j.cols, j.first, j.end);
            else if (j.layout == 3)
                apx_linear_q8_c1(j.out, j.pack, j.weights, j.cols, j.first, j.end);
            else if (j.layout)
                apx_linear_c1(j.out, j.x, j.weights, j.cols, j.first, j.end, j.type);
            else
                apx_linear(j.out, j.x, j.weights, j.cols, j.first, j.end, j.type);
        } else if (j.prepacked) {
            apx_linear_batch_q4k_packed(j.out, j.weights, j.cols, j.first, j.end,
                                        j.tokens, j.out_stride, j.layout);
        } else if (j.layout == 2) {
            apx_linear_q8_hdr_batch(j.out, j.pack, j.weights, j.cols, j.first, j.end,
                                    j.tokens, j.x_stride, j.out_stride);
        } else if (j.layout == 1 || j.layout == 3) {
            apx_linear_c1_batch(j.out, j.x, j.weights, j.cols, j.first, j.end, j.type,
                                j.tokens, j.x_stride, j.out_stride);
        } else {
            apx_linear_batch(j.out, j.x, j.weights, j.cols, j.first, j.end, j.type,
                             j.tokens, j.x_stride, j.out_stride);
        }
        __atomic_store_n(&w->done_gen, gen, __ATOMIC_RELEASE);
        }
        w->active_spin = 0;
        const int ul = qurt_hvx_unlock();
        w->lock = ul;
        __atomic_store_n(&w->done_gen, gen, __ATOMIC_RELEASE);
        if (w->stop) {
            qurt_thread_exit(ul);
            return;
        }
        qurt_sem_up(&w->done);
        qurt_sem_down(&w->next);
        if (w->stop) {
            qurt_thread_exit(ul);
            return;
        }
    }
}

static void destroy_semaphores(struct worker *w) {
    qurt_sem_destroy(&w->done);
    qurt_sem_destroy(&w->next);
}

static int reap(struct worker *w) {
    int exit_status;
    const int rc = qurt_thread_join(w->tid, &exit_status);
    if (rc) {
        broken = rc;
        return rc;
    }
    destroy_semaphores(w);
    if (exit_status) broken = exit_status;
    return exit_status;
}

void apx_hvx_pool_shutdown(void) {
    const int hrc = apx_hmx_worker_stop();
    if (hrc && !broken) broken = hrc;
    for (unsigned i = 0; i < pool_alive; ++i) {
        workers[i].stop = 1;
        workers[i].park = 0;
        if (workers[i].active_spin)
            pool_wake_worker(&workers[i]);
        else
            qurt_sem_up(&workers[i].next);
    }
    for (unsigned i = 0; i < pool_alive; ++i) (void)reap(&workers[i]);
    pool_alive = 0;
    lanes = 1;
    pack_cache_valid = 0;
    tile_cache_valid = 0;
    w8_q_vtcm_valid = 0;
    hmx_cache_valid = 0;
    w8_cache_valid = 0;
    hmx_handoff_valid = 0;
    hmx_unavailable = 0;
}

int apx_hvx_pool_end(void) {
    const int hrc = apx_hmx_worker_stop();
    if (hrc && !broken) broken = hrc;
    if (broken) {
        apx_hvx_pool_shutdown();
        return broken;
    }
    for (unsigned i = 0; i + 1 < lanes; ++i) {
        workers[i].park = 1;
        pool_wake_worker(&workers[i]);
    }
    for (unsigned i = 0; i + 1 < lanes; ++i) {
        pool_wait_worker(&workers[i]);
        qurt_sem_down(&workers[i].done);
        if (workers[i].lock && !broken) broken = workers[i].lock;
    }
    lanes = 1;
    pack_cache_valid = 0;
    tile_cache_valid = 0;
    w8_q_vtcm_valid = 0;
    hmx_cache_valid = 0;
    w8_cache_valid = 0;
    hmx_handoff_valid = 0;
    hmx_unavailable = 0;
    if (broken) apx_hvx_pool_shutdown();
    return broken;
}

int apx_hvx_pool_begin(unsigned requested, int allow_hmx, int allow_gqa,
                       unsigned *active) {
    if (broken) return broken;
    size_t vbytes = 0;
    uint8_t *vbase = apx_platform_vtcm(&vbytes);
    if (!vbase ||
        vbytes < (size_t)APX_TILE_MAX_LANES * APX_TILE_VTCM_SLOT_BYTES) {
        broken = -1;
        return broken;
    }
    tile_vtcm = vbase;
    tile_vtcm_bytes = vbytes;
    hmx_enabled = allow_hmx != 0;
    hmx_gqa_enabled = allow_gqa != 0;
    hmx_unavailable = 0;
    hmx_cache_valid = 0;
    w8_cache_valid = 0;
    w8_q_vtcm_valid = 0;
    hmx_handoff_valid = 0;
    if (requested == 1) {
        *active = 1;
        pack_cache_valid = 0;
        tile_cache_valid = 0;
        return 0;
    }
    const unsigned want = requested - 1u;
    if (pool_alive == want) {
        for (unsigned i = 0; i < pool_alive; ++i) {
            workers[i].park = 0;
            qurt_sem_up(&workers[i].next);
        }
        unsigned ok = 1u;
        int failed = 0;
        for (unsigned i = 0; i < pool_alive; ++i) {
            qurt_sem_down(&workers[i].done);
            if (workers[i].lock) failed = 1;
            else ++ok;
        }
        if (failed) {
            apx_hvx_pool_shutdown();
            ok = 0u;
        }
        if (ok == requested) {
            lanes = ok;
            *active = lanes;
            pack_cache_valid = 0;
            tile_cache_valid = 0;
            hmx_cache_valid = 0;
            w8_cache_valid = 0;
            return 0;
        }
    } else if (pool_alive > 0) {
        apx_hvx_pool_shutdown();
    }
    const int priority = qurt_thread_get_priority(qurt_thread_get_id());
    for (unsigned i = 0; i < want; ++i) {
        struct worker *w = &workers[i];
        w->stop = 0;
        w->park = 0;
        // QuRT's default initialization is one, not zero. Empty rendezvous
        // prevent a worker from picking up an unpublished job, or the caller
        // from consuming an output row before the worker has written it.
        qurt_sem_init_val(&w->next, 0);
        qurt_sem_init_val(&w->done, 0);
        qurt_thread_attr_t attr;
        qurt_thread_attr_init(&attr);
        qurt_thread_attr_set_name(&attr, "apx_hvx_rows");
        if (priority >= 1 && priority <= 254)
            qurt_thread_attr_set_priority(&attr, (unsigned short)priority);
        qurt_thread_attr_set_detachstate(&attr, QURT_THREAD_ATTR_CREATE_JOINABLE);
        qurt_thread_attr_set_stack_addr(&attr, stacks[i]);
        qurt_thread_attr_set_stack_size(&attr, WORKER_STACK);
        if (qurt_thread_create(&w->tid, &attr, worker_main, w)) {
            destroy_semaphores(w);
            break;
        }
        qurt_sem_down(&w->done);
        if (w->lock) {
            w->stop = 1;
            qurt_sem_up(&w->next);
            if (reap(w)) {
                apx_hvx_pool_shutdown();
                return broken;
            }
            break;
        }
        ++pool_alive;
        ++lanes;
    }
    *active = lanes;
    pack_cache_valid = 0;
    tile_cache_valid = 0;
    w8_q_vtcm_valid = 0;
    hmx_cache_valid = 0;
    w8_cache_valid = 0;
    return 0;
}

static unsigned row_boundary(unsigned rows, unsigned lane) {
    return ROW_ALIGNMENT * ((rows / ROW_ALIGNMENT) * lane / lanes);
}

static void tile_pack_parallel(const float *x, unsigned cols, uint8_t *base,
                               size_t act_stride, unsigned tokens,
                               unsigned x_stride, unsigned layout) {
    hmx_cache_valid = 0;
    w8_cache_valid = 0;
    const unsigned total = tokens * (cols / 32u);
    if (lanes <= 1) {
        apx_tile_pack_vtcm_flat(x, cols, base, act_stride, tokens, x_stride,
                                0, total, layout);
        return;
    }
    for (unsigned i = 1; i < lanes; ++i) {
        struct worker *w = &workers[i - 1];
        w->err = 0;
        w->job = (struct job){
            .kind = JOB_TILE_PACK, .x = x, .cols = cols, .actv = base,
            .act_stride = (unsigned)act_stride, .tokens = tokens,
            .x_stride = x_stride, .layout = layout};
        pool_wake_worker(w);
    }
    const unsigned u1 = (unsigned)(((uint64_t)total) / lanes);
    apx_tile_pack_vtcm_flat(x, cols, base, act_stride, tokens, x_stride, 0, u1, layout);
    __asm__ volatile("syncht" ::: "memory");
    for (unsigned i = 1; i < lanes; ++i) {
        pool_wait_worker(&workers[i - 1]);
        const int werr = workers[i - 1].err;
        if (werr && !broken) broken = werr;
    }
}

static int tile_prepare_act_ex(const float *x, unsigned cols, unsigned tokens,
                               unsigned x_stride, unsigned layout, int need_q6) {
    const size_t ab = apx_tile_act_bytes(cols);
    if (!ab) return -1;
    if (tile_cache_valid && tile_cache_x == x && tile_cache_cols == cols &&
        tile_cache_tokens == tokens && tile_cache_x_stride == x_stride &&
        tile_cache_layout == layout && (!need_q6 || tile_cache_need_q6))
        return 0;
    if ((size_t)tokens * ab > tile_vtcm_capacity()) return 1;
    tile_pack_parallel(x, cols, tile_vtcm, ab, tokens, x_stride, layout);
    tile_cache_x = x;
    tile_cache_act_ptr = tile_vtcm;
    tile_cache_cols = cols;
    tile_cache_tokens = tokens;
    tile_cache_x_stride = x_stride;
    tile_cache_layout = layout;
    tile_cache_need_q6 = 1;
    tile_cache_valid = 1;
    return 0;
}
static int tile_prepare_act(const float *x, unsigned cols, unsigned tokens,
                            unsigned x_stride, unsigned layout) {
    return tile_prepare_act_ex(x, cols, tokens, x_stride, layout, 1);
}

static void tile_dispatch(float *out, const uint8_t *weights, unsigned cols,
                          unsigned rows, unsigned type, unsigned tokens,
                          unsigned out_stride, unsigned layout) {
    const unsigned ab = (unsigned)apx_tile_act_bytes(cols);
    uint8_t *act = (tokens == 1u) ? tile_current_act_ptr() : tile_vtcm;
    for (unsigned i = 1; i < lanes; ++i) {
        struct worker *w = &workers[i - 1];
        w->err = 0;
        w->job = (struct job){
            .kind = JOB_LINEAR, .out = out, .weights = weights, .cols = cols,
            .first = row_boundary(rows, i), .end = row_boundary(rows, i + 1),
            .type = type, .tokens = tokens, .x_stride = 0,
            .out_stride = out_stride, .layout = layout, .actv = act,
            .act_stride = ab, .tile_slot = tile_lane_slot(i), .lane = i};
        pool_wake_worker(w);
    }
    int rc;
    if (tokens == 1)
        rc = (layout == 5)
            ? apx_compact_linear_vtcm(out, act, weights, cols, type, 0,
                                      row_boundary(rows, 1), tile_lane_slot(0), 0)
            : apx_tile_linear_vtcm(out, act, weights, cols, type, 0,
                                   row_boundary(rows, 1), tile_lane_slot(0), 0);
    else
        rc = (layout == 5)
            ? apx_compact_linear_vtcm_batch(out, act, ab, weights, cols, type,
                                            0, row_boundary(rows, 1), tokens,
                                            out_stride, tile_lane_slot(0), 0)
            : apx_tile_linear_vtcm_batch(out, act, ab, weights, cols, type,
                                         0, row_boundary(rows, 1), tokens,
                                         out_stride, tile_lane_slot(0), 0);
    if (rc && !broken) broken = rc;
    for (unsigned i = 1; i < lanes; ++i) {
        pool_wait_worker(&workers[i - 1]);
        const int werr = workers[i - 1].err;
        if (werr && !broken) broken = werr;
    }
}

static void tile_linear_rows(float *out, const float *x, const uint8_t *weights,
                             unsigned cols, unsigned rows, unsigned type,
                             unsigned layout) {
    const int rc = tile_prepare_act_ex(x, cols, 1, 0, layout, type == APX_Q6_K);
    if (rc) {
        if (!broken) broken = -1;
        return;
    }
    tile_dispatch(out, weights, cols, rows, type, 1, 0, layout);
}

static unsigned tile_multi_boundary(unsigned lane, const unsigned *tiles,
                                    const unsigned *tb, unsigned count,
                                    unsigned long long total_tiles,
                                    unsigned long long total_bytes) {
    if (!lane) return 0;
    if (lane >= lanes) return (unsigned long long)total_tiles > 0xffffffffu
                                  ? 0xffffffffu
                                  : (unsigned)total_tiles;
    const unsigned long long target = total_bytes * lane / lanes;
    unsigned long long acc = 0;
    unsigned idx = 0;
    for (unsigned s = 0; s < count; ++s) {
        for (unsigned t = 0; t < tiles[s]; ++t) {
            acc += tb[s];
            ++idx;
            if (acc >= target) return idx;
        }
    }
    return idx;
}

static int tile_multi_lane(unsigned lane) {
    const unsigned count = tile_multi_count;
    if (!count || lane >= lanes) return 0;
    const unsigned cols = tile_multi_specs[0].cols;
    unsigned tiles[APX_TILE_MULTI_MAX], tb[APX_TILE_MULTI_MAX];
    unsigned long long total_tiles = 0, total_bytes = 0;
    for (unsigned s = 0; s < count; ++s) {
        if (tile_multi_specs[s].cols != cols) return -1;
        tb[s] = (unsigned)((tile_multi_specs[s].layout == 5u)
            ? apx_compact_tile_bytes(tile_multi_specs[s].type, cols)
            : apx_tile_bytes(tile_multi_specs[s].type, cols));
        if (!tb[s]) return -1;
        tiles[s] = tile_multi_specs[s].rows / APX_TILE_ROWS;
        total_tiles += tiles[s];
        total_bytes += (unsigned long long)tb[s] * tiles[s];
    }
    const unsigned g0 = tile_multi_boundary(lane, tiles, tb, count,
                                            total_tiles, total_bytes);
    const unsigned g1 = tile_multi_boundary(lane + 1, tiles, tb, count,
                                            total_tiles, total_bytes);
    unsigned seen = 0;
    int rc = 0;
    int hooked = 0;
    struct apx_tile_pack_hook hk;
    if (g_tile_hook_active) {
        tile_make_hook(&hk, g_tile_hook_x, g_tile_hook_wrms, g_tile_hook_r,
                       g_tile_hook_cols, g_tile_hook_layout,
                       g_tile_hook_need_q6, lane, g_tile_hook_dst);
    }
    for (unsigned s = 0; s < count && !rc; ++s) {
        const unsigned s0 = seen, s1 = seen + tiles[s];
        seen = s1;
        const unsigned a = g0 > s0 ? g0 : s0;
        const unsigned b = g1 < s1 ? g1 : s1;
        if (a >= b) continue;
        const struct apx_tile_spec *sp = &tile_multi_specs[s];
        const struct apx_tile_pack_hook *hkp = (g_tile_hook_active && !hooked) ? &hk : NULL;
        hooked = 1;
        rc = (sp->layout == 5u)
            ? apx_compact_linear_vtcm_ex(sp->out, tile_vtcm, sp->weights, cols,
                                         sp->type, (a - s0) * APX_TILE_ROWS,
                                         (b - s0) * APX_TILE_ROWS,
                                         tile_lane_slot(lane), lane, hkp, NULL)
            : apx_tile_linear_vtcm(sp->out, tile_vtcm, sp->weights, cols,
                                   sp->type, (a - s0) * APX_TILE_ROWS,
                                   (b - s0) * APX_TILE_ROWS,
                                   tile_lane_slot(lane), lane);
    }
    if (g_tile_hook_active && !hooked) tile_run_pack_hook_pool(&hk);
    return rc;
}

__attribute__((visibility("hidden")))
void apx_hvx_linear_rows_tile_multi(const float *x,
                                    const struct apx_tile_spec *specs,
                                    unsigned count) {
    if (count < 1u || count > APX_TILE_MULTI_MAX || !specs) return;
    const unsigned cols = specs[0].cols;
    int need_q6 = (specs[0].type == APX_Q6_K);
    for (unsigned s = 1; s < count; ++s) {
        if (specs[s].cols != cols) return;
        if (specs[s].type == APX_Q6_K) need_q6 = 1;
    }
    const int rc = tile_prepare_act_ex(x, cols, 1, 0, specs[0].layout, need_q6);
    if (rc) {
        if (!broken) broken = -1;
        return;
    }
    g_tile_hook_active = 0;
    for (unsigned s = 0; s < count; ++s) tile_multi_specs[s] = specs[s];
    tile_multi_count = count;
    __asm__ volatile("" ::: "memory");
    for (unsigned i = 1; i < lanes; ++i) {
        struct worker *w = &workers[i - 1];
        w->err = 0;
        w->job = (struct job){.kind = JOB_TILE_MULTI, .lane = i};
        pool_wake_worker(w);
    }
    int mrc = tile_multi_lane(0);
    if (mrc && !broken) broken = mrc;
    for (unsigned i = 1; i < lanes; ++i) {
        pool_wait_worker(&workers[i - 1]);
        const int werr = workers[i - 1].err;
        if (werr && !broken) broken = werr;
    }
}

__attribute__((visibility("hidden")))
void apx_hvx_linear_rows_tile_multi_rms(const float *x, const float *w_rms,
                                        float rms_r,
                                        const struct apx_tile_spec *specs,
                                        unsigned count) {
    if (count < 1u || count > APX_TILE_MULTI_MAX || !specs) return;
    const unsigned cols = specs[0].cols;
    int need_q6 = (specs[0].type == APX_Q6_K);
    for (unsigned s = 1; s < count; ++s) {
        if (specs[s].cols != cols) return;
        if (specs[s].type == APX_Q6_K) need_q6 = 1;
    }
    hmx_cache_valid = 0;
    w8_cache_valid = 0;
    tile_cache_valid = 0;
    __atomic_store_n(&g_tile_pack_done, 0u, __ATOMIC_RELAXED);
    g_tile_hook_x = x;
    g_tile_hook_wrms = w_rms;
    g_tile_hook_r = rms_r;
    g_tile_hook_cols = cols;
    g_tile_hook_layout = specs[0].layout;
    g_tile_hook_need_q6 = need_q6;
    g_tile_hook_dst = tile_vtcm;
    g_tile_hook_active = 1;
    for (unsigned s = 0; s < count; ++s) tile_multi_specs[s] = specs[s];
    tile_multi_count = count;
    __asm__ volatile("" ::: "memory");
    for (unsigned i = 1; i < lanes; ++i) {
        struct worker *w = &workers[i - 1];
        w->err = 0;
        w->job = (struct job){.kind = JOB_TILE_MULTI, .lane = i};
        pool_wake_worker(w);
    }
    int mrc = tile_multi_lane(0);
    if (mrc && !broken) broken = mrc;
    for (unsigned i = 1; i < lanes; ++i) {
        pool_wait_worker(&workers[i - 1]);
        const int werr = workers[i - 1].err;
        if (werr && !broken) broken = werr;
    }
    g_tile_hook_active = 0;
}

__attribute__((visibility("hidden")))
void apx_hvx_linear_rows_tile_pack_run(float *out, const float *x,
                                       const float *w_rms, float rms_r,
                                       const uint8_t *weights, unsigned cols,
                                       unsigned rows, unsigned type,
                                       unsigned layout) {
    const int need_q6 = (type == APX_Q6_K);
    hmx_cache_valid = 0;
    w8_cache_valid = 0;
    tile_cache_valid = 0;
    __atomic_store_n(&g_tile_pack_done, 0u, __ATOMIC_RELAXED);
    for (unsigned i = 1; i < lanes; ++i) {
        struct worker *w = &workers[i - 1];
        w->err = 0;
        w->job = (struct job){
            .kind = JOB_TILE_LINEAR_HOOK, .out = out, .x = x, .weights = weights,
            .cols = cols, .first = row_boundary(rows, i),
            .end = row_boundary(rows, i + 1), .type = type, .layout = layout,
            .actv = tile_vtcm, .tile_slot = tile_lane_slot(i), .lane = i,
            .rms_w = w_rms, .rms_r = rms_r, .has_hook = 1, .need_q6 = need_q6};
        pool_wake_worker(w);
    }
    struct apx_tile_pack_hook hk;
    tile_make_hook(&hk, x, w_rms, rms_r, cols, layout, need_q6, 0u, tile_vtcm);
    const int rc = apx_compact_linear_vtcm_ex(out, tile_vtcm, weights, cols, type,
                                              0u, row_boundary(rows, 1),
                                              tile_lane_slot(0), 0u, &hk, NULL);
    if (rc && !broken) broken = rc;
    for (unsigned i = 1; i < lanes; ++i) {
        pool_wait_worker(&workers[i - 1]);
        const int werr = workers[i - 1].err;
        if (werr && !broken) broken = werr;
    }
    if (!w_rms) {
        tile_cache_x = x;
        tile_cache_act_ptr = tile_vtcm;
        tile_cache_cols = cols;
        tile_cache_tokens = 1u;
        tile_cache_x_stride = 0u;
        tile_cache_layout = layout;
        tile_cache_need_q6 = need_q6;
        tile_cache_valid = 1;
    }
}

__attribute__((visibility("hidden")))
int apx_hvx_linear_rows_tile_argmax(const float *x, const float *w_rms,
                                    float rms_r, const uint8_t *weights,
                                    unsigned cols, unsigned rows, unsigned type,
                                    unsigned layout, uint32_t *out_idx) {
    const int need_q6 = (type == APX_Q6_K);
    hmx_cache_valid = 0;
    w8_cache_valid = 0;
    tile_cache_valid = 0;
    const int do_hook = (x != NULL);
    __atomic_store_n(&g_tile_pack_done, 0u, __ATOMIC_RELAXED);
    for (unsigned i = 1; i < lanes; ++i) {
        struct worker *w = &workers[i - 1];
        w->err = 0;
        g_tile_amax[i].bad = 0;
        w->job = (struct job){
            .kind = JOB_TILE_ARGMAX, .x = x, .weights = weights,
            .cols = cols, .first = row_boundary(rows, i),
            .end = row_boundary(rows, i + 1), .type = type, .layout = layout,
            .actv = tile_vtcm, .tile_slot = tile_lane_slot(i), .lane = i,
            .rms_w = w_rms, .rms_r = rms_r, .has_hook = do_hook, .need_q6 = need_q6};
        pool_wake_worker(w);
    }
    struct apx_tile_pack_hook hk;
    const struct apx_tile_pack_hook *hkp = NULL;
    if (do_hook) {
        tile_make_hook(&hk, x, w_rms, rms_r, cols, layout, need_q6, 0u, tile_vtcm);
        hkp = &hk;
    }
    g_tile_amax[0].bad = 0;
    const int rc0 = apx_compact_linear_vtcm_ex(NULL, tile_vtcm, weights, cols, type,
                                               0u, row_boundary(rows, 1),
                                               tile_lane_slot(0), 0u, hkp,
                                               &g_tile_amax[0]);
    if (rc0 && !broken) broken = rc0;
    for (unsigned i = 1; i < lanes; ++i) {
        pool_wait_worker(&workers[i - 1]);
        const int werr = workers[i - 1].err;
        if (werr && !broken) broken = werr;
    }
    if (broken) return -1;
    for (unsigned i = 0; i < lanes; ++i)
        if (g_tile_amax[i].bad) return 5;
    uint32_t bi = g_tile_amax[0].idx;
    float bv = g_tile_amax[0].val;
    for (unsigned i = 1; i < lanes; ++i) {
        if (g_tile_amax[i].val > bv ||
            (g_tile_amax[i].val == bv && g_tile_amax[i].idx < bi)) {
            bv = g_tile_amax[i].val;
            bi = g_tile_amax[i].idx;
        }
    }
    *out_idx = bi;
    return 0;
}

__attribute__((visibility("hidden")))
void apx_hvx_gate_up_swiglu_down_pack(const float *x, const float *w_rms,
                                      float rms_r, const float *down_key,
                                      const uint8_t *w_gate, const uint8_t *w_up,
                                      unsigned cols, unsigned rows,
                                      int down_need_q6) {
    uint8_t *act_in = tile_vtcm;
    uint8_t *act_down = tile_vtcm + apx_tile_act_bytes(cols);
    const int do_hook = (x != NULL);
    hmx_cache_valid = 0;
    w8_cache_valid = 0;
    tile_cache_valid = 0;
    __atomic_store_n(&g_tile_pack_done, 0u, __ATOMIC_RELAXED);
    for (unsigned i = 1; i < lanes; ++i) {
        struct worker *w = &workers[i - 1];
        w->err = 0;
        w->job = (struct job){
            .kind = JOB_TILE_GU_SWIGLU_PACK, .x = x, .weights = w_gate, .up_w = w_up,
            .cols = cols, .first = row_boundary(rows, i),
            .end = row_boundary(rows, i + 1), .actv = act_in, .act_down = act_down,
            .tile_slot = tile_lane_slot(i), .lane = i,
            .rms_w = w_rms, .rms_r = rms_r, .has_hook = do_hook,
            .need_q6 = down_need_q6};
        pool_wake_worker(w);
    }
    struct apx_tile_pack_hook hk;
    const struct apx_tile_pack_hook *hkp = NULL;
    if (do_hook) {
        tile_make_hook(&hk, x, w_rms, rms_r, cols, 5u, 0, 0u, act_in);
        hkp = &hk;
    }
    const int rc = apx_compact_gate_up_swiglu_pack(act_down, act_in, w_gate, w_up,
                                                   cols, 0u, row_boundary(rows, 1),
                                                   tile_lane_slot(0), 0u,
                                                   down_need_q6, hkp);
    __asm__ volatile("syncht" ::: "memory");
    if (rc && !broken) broken = rc;
    for (unsigned i = 1; i < lanes; ++i) {
        pool_wait_worker(&workers[i - 1]);
        const int werr = workers[i - 1].err;
        if (werr && !broken) broken = werr;
    }
    tile_cache_x = down_key;
    tile_cache_act_ptr = act_down;
    tile_cache_cols = rows;
    tile_cache_tokens = 1u;
    tile_cache_x_stride = 0u;
    tile_cache_layout = 5u;
    tile_cache_need_q6 = down_need_q6;
    tile_cache_valid = 1;
}

static inline void hvx_l2fetch_meta(const uint8_t *meta, unsigned pair0,
                                    unsigned np, unsigned n_groups) {
    if (!meta || !np) return;
    const uint8_t *p = meta + (size_t)pair0 * n_groups * APX_W8A8_META_PAIR_BYTES;
    const unsigned h = np * n_groups;
    const uint64_t ctrl = Q6_P_combine_RR((int)APX_W8A8_META_PAIR_BYTES,
        Q6_R_combine_RlRl((int)APX_W8A8_META_PAIR_BYTES, (int)h));
    Q6_l2fetch_AP((void *)(uintptr_t)p, ctrl);
}

static inline unsigned hmx_lane_unit(unsigned total, unsigned lane) {
    if (__builtin_expect(lanes == 6u, 1)) {
        const unsigned p = total * lane;
        return (unsigned)(((uint64_t)p * 0x2aaaaaabULL) >> 32);
    }
    return (unsigned)(((uint64_t)total * lane) / lanes);
}

static void hmx_wait_hvx_workers(void) {
    for (unsigned i = 1; i < lanes; ++i)
        pool_wait_worker(&workers[i - 1]);
}

static void hmx_pack_parallel(const float *x, unsigned cols, unsigned tokens,
                              unsigned x_stride, const struct apx_hmx_plan *p) {
    const unsigned per = (cols / 32u) * 16u;
    const unsigned total = per * p->halves;
    uint8_t *act = tile_vtcm + p->act_off;
    if (lanes <= 1) {
        if (tokens > 32u)
            apx_hmx_pack_wide_range(x, cols, act, p->act_half_bytes, tokens,
                                    x_stride, 0, total);
        else
            apx_hmx_pack_range(x, cols, act, tokens, x_stride, 0, total);
        __asm__ volatile("syncht" ::: "memory");
        return;
    }
    for (unsigned i = 1; i < lanes; ++i) {
        struct worker *w = &workers[i - 1];
        w->err = 0;
        w->job = (struct job){
            .kind = JOB_HMX_PACK, .x = x, .cols = cols, .actv = act,
            .tokens = tokens, .x_stride = x_stride,
            .act_half_bytes = p->act_half_bytes,
            .first = hmx_lane_unit(total, i), .end = hmx_lane_unit(total, i + 1)};
        pool_wake_worker(w);
    }
    if (tokens > 32u)
        apx_hmx_pack_wide_range(x, cols, act, p->act_half_bytes, tokens,
                                x_stride, 0, hmx_lane_unit(total, 1));
    else
        apx_hmx_pack_range(x, cols, act, tokens, x_stride, 0,
                           hmx_lane_unit(total, 1));
    __asm__ volatile("syncht" ::: "memory");
    hmx_wait_hvx_workers();
}

/* Launch HVX dequant of one chunk on the workers asynchronously while the
 * calling lane processes its own unit slice.  The caller waits the workers
 * with hmx_wait_hvx_workers() before submitting the HMX job that reads it. */
static void hmx_deq_launch(const uint8_t *src, uint8_t *dst, unsigned type,
                           unsigned total) {
    if (lanes > 1) {
        for (unsigned i = 1; i < lanes; ++i) {
            struct worker *w = &workers[i - 1];
            w->err = 0;
            w->job = (struct job){
                .kind = JOB_HMX_DEQ, .weights = src, .actv = dst, .type = type,
                .first = hmx_lane_unit(total, i),
                .end = hmx_lane_unit(total, i + 1)};
            pool_wake_worker(w);
        }
    }
    apx_hmx_deq_range(src, dst, type, 0, hmx_lane_unit(total, 1));
    __asm__ volatile("syncht" ::: "memory");
}

static void hmx_out_parallel(float *out, unsigned stride, unsigned tokens,
                             const struct apx_hmx_plan *p, enum hmx_epilogue epilogue,
                             const uint8_t *gate_tiles, int pack_act) {
    const int kind = epilogue == HMX_STORE_F32 ? JOB_HMX_OUT :
                     epilogue == HMX_UP_SWIGLU ? JOB_HMX_UP_SWIGLU : JOB_HMX_GATE_UP_SWIGLU;
    const unsigned total = epilogue == HMX_STORE_F32 ? p->ncol * 16u * p->halves :
                           (epilogue == HMX_GATE_UP_SWIGLU && pack_act) ? p->halves * 16u :
                           (tokens + 1u) / 2u;
    const uint8_t *obuf = tile_vtcm + p->out_off;
    for (unsigned i = 1; i < lanes; ++i) {
        struct worker *w = &workers[i - 1];
        w->err = 0;
        w->job = (struct job){
            .kind = kind, .out = out, .weights = gate_tiles,
            .out_stride = stride, .actv = obuf, .cols = p->rows, .tokens = tokens,
            .pack_act = (unsigned)pack_act,
            .first = hmx_lane_unit(total, i), .end = hmx_lane_unit(total, i + 1)};
        pool_wake_worker(w);
    }
    const unsigned end = hmx_lane_unit(total, 1);
    if (epilogue == HMX_GATE_UP_SWIGLU)
        apx_hmx_gate_up_swiglu_range(out, stride, gate_tiles, obuf, tokens, 0, end,
                                     pack_act);
    else if (epilogue == HMX_UP_SWIGLU)
        apx_hmx_up_swiglu_range(out, stride, obuf, tokens, 0, end);
    else
        apx_hmx_out_range(out, stride, obuf, p->rows, tokens, 0, end);
    __asm__ volatile("syncht" ::: "memory");
    hmx_wait_hvx_workers();
}

/* The optional second projection shares the exact plan and packed activation
 * but has a separate FP16 output. Keep ping-pong parity across the boundary
 * so the second weight stream can start before the first one drains. */
static int hmx_pipe_exec(const uint8_t *weights, const struct apx_hmx_plan *p,
                         uint8_t *outbuf, const uint8_t *next_weights,
                         uint8_t *next_outbuf) {
    uint8_t *base = tile_vtcm;
    const uint8_t *act = base + p->act_off;
    uint8_t *wbuf[2] = {base + p->wbuf_off[0], base + p->wbuf_off[1]};
    uint8_t *cbuf[2] = {base + p->cbuf_off[0], base + p->cbuf_off[1]};
    const uint32_t G = p->G, ncol = p->ncol, chunk = p->chunk_cols;
    const uint32_t nc = p->n_chunks * (next_weights ? 2u : 1u);
    const uint32_t stride = p->chunk_weight_stride;
    const uint32_t halves = p->halves, act_half = p->act_half_bytes;
    const uint32_t out_half = p->ncol * 2048u;
    uint32_t col = 0, ncols = ncol < chunk ? ncol : chunk;
    uint32_t prev_col = 0, prev_ncols = 0;
    uint8_t *prev_out = outbuf;
    if (apx_hmx_dma_start(cbuf[0], weights, ncols * stride)) return -1;
    int err = 0;
    int pending_hvx = 0, pending_hmx = 0;
    for (uint32_t i = 0; i < nc; ++i) {
        if (apx_hmx_dma_wait()) {
            err = -2;
            break;
        }
        if (i >= 2u) {
            pending_hmx = 0;
            if (apx_hmx_wait()) {
                err = -3;
                break;
            }
        }
        if (i >= 1u) {
            hmx_wait_hvx_workers();
            pending_hvx = 0;
            if (apx_hmx_submit(act, wbuf[(i - 1u) & 1u], prev_out, G, prev_col,
                               prev_ncols, halves, act_half, out_half)) {
                err = -4;
                break;
            }
            pending_hmx = 1;
        }
        prev_out = outbuf;
        prev_col = col;
        prev_ncols = ncols;
        if (i + 1u < nc) {
            col += ncols;
            if (col == ncol) {
                // More chunks remain, so move to the second projection.
                col = 0;
                weights = next_weights;
                outbuf = next_outbuf;
            }
            ncols = ncol - col;
            if (ncols > chunk) ncols = chunk;
            if (apx_hmx_dma_start(cbuf[(i + 1u) & 1u],
                                  weights + (uint64_t)col * stride,
                                  ncols * stride)) {
                err = -5;
                break;
            }
        }
        hmx_deq_launch(cbuf[i & 1u], wbuf[i & 1u], p->type, prev_ncols * G);
        pending_hvx = 1;
    }
    if (!err) {
        if (pending_hvx) {
            pending_hvx = 0;
            hmx_wait_hvx_workers();
        }
        if (pending_hmx) {
            pending_hmx = 0;
            if (apx_hmx_wait()) err = -6;
        }
        if (!err) {
            if (apx_hmx_submit(act, wbuf[(nc - 1u) & 1u], prev_out, G, prev_col,
                               prev_ncols, halves, act_half, out_half))
                err = -7;
            else if (apx_hmx_wait())
                err = -8;
        }
    }
    if (err) {
        if (pending_hmx) {
            pending_hmx = 0;
            (void)apx_hmx_wait();
        }
        if (pending_hvx) {
            pending_hvx = 0;
            hmx_wait_hvx_workers();
        }
        return err;
    }
    return 0;
}

static int hmx_prepare_linear(const float *x, unsigned tokens, unsigned x_stride,
                               const struct apx_hmx_plan *p) {
    if (!apx_hmx_worker_started()) {
        if (apx_hmx_worker_start(tile_vtcm)) {
            hmx_unavailable = 1;
            return -1;
        }
    }
    tile_cache_valid = 0;
    w8_cache_valid = 0;
    if (!(hmx_cache_valid && hmx_cache_x == x && hmx_cache_cols == p->cols &&
          hmx_cache_tokens == tokens && hmx_cache_x_stride == x_stride &&
          hmx_cache_act_off == p->act_off)) {
        hmx_pack_parallel(x, p->cols, tokens, x_stride, p);
        hmx_cache_x = x;
        hmx_cache_cols = p->cols;
        hmx_cache_tokens = tokens;
        hmx_cache_x_stride = x_stride;
        hmx_cache_act_off = p->act_off;
        hmx_cache_valid = 1;
    }
    apx_hmx_write_bias(tile_vtcm);
    __asm__ volatile("syncht" ::: "memory");
    return 0;
}

static int hmx_try_linear(float *out, const float *x, const uint8_t *weights,
                          unsigned cols, unsigned rows, unsigned type,
                          unsigned tokens, unsigned x_stride, unsigned out_stride,
                          enum hmx_epilogue epilogue) {
    int handoff = hmx_handoff_valid;
    hmx_handoff_valid = 0;
    if (!hmx_enabled || hmx_unavailable) return -1;
    if (tokens <= 1u || tokens > 128u) return -1;
    if (cols != 2048u && cols != 6144u) return -1;
    if (type != APX_Q4_K && type != APX_Q6_K) return -1;
    if (!rows || (rows % 32u) || rows > 6144u) return -1;
    if ((((uintptr_t)out | (uintptr_t)x | (uintptr_t)weights) & 127u) ||
        ((uintptr_t)tile_vtcm & 2047u) ||
        ((x_stride | out_stride) & 31u)) return -1;
    handoff = handoff && epilogue == HMX_STORE_F32 && cols == 6144u && rows == 2048u &&
              tokens == hmx_handoff_tokens && x == hmx_handoff_x &&
              x_stride == hmx_handoff_x_stride;
    struct apx_hmx_plan p;
    if (handoff) {
        hmx_cache_valid = 0;
        if (apx_hmx_down_handoff_plan(tile_vtcm_bytes, cols, rows, type, tokens,
                                       hmx_handoff_act_off, hmx_handoff_out_off, &p))
            return -1;
        if (!apx_hmx_worker_started()) {
            if (apx_hmx_worker_start(tile_vtcm)) {
                hmx_unavailable = 1;
                return -1;
            }
        }
        tile_cache_valid = 0;
        apx_hmx_write_bias(tile_vtcm);
        __asm__ volatile("syncht" ::: "memory");
    } else {
        // The lower HMX buffers may overlap the tile lane slots, but the two
        // paths invalidate each other's caches so they never share live contents.
        if (apx_hmx_plan(cols, rows, type, tile_vtcm_bytes, tokens, &p) ||
            hmx_prepare_linear(x, tokens, x_stride, &p)) return -1;
    }
    if (hmx_pipe_exec(weights, &p, tile_vtcm + p.out_off, NULL, NULL)) {
        hmx_cache_valid = 0;
        return -1;
    }
    if (handoff) {
        hmx_cache_x = x;
        hmx_cache_cols = p.cols;
        hmx_cache_tokens = tokens;
        hmx_cache_x_stride = x_stride;
        hmx_cache_act_off = p.act_off;
        hmx_cache_valid = 1;
    }
    hmx_out_parallel(out, out_stride, tokens, &p, epilogue, NULL, 0);
    return 0;
}

int apx_hmx_up_swiglu(float *gate, const float *x, const uint8_t *weights,
                       unsigned tokens, unsigned x_stride, unsigned out_stride) {
    return hmx_try_linear(gate, x, weights, 2048u, 6144u, APX_Q4_K,
                          tokens, x_stride, out_stride, HMX_UP_SWIGLU);
}

int apx_hmx_gate_up_swiglu(float *out, const float *x, const uint8_t *gate,
                            const uint8_t *up, unsigned tokens,
                            unsigned x_stride, unsigned out_stride, int handoff) {
    if (!hmx_enabled || hmx_unavailable) return -1;
    if (!gate || !up || !tile_vtcm ||
        (((uintptr_t)out | (uintptr_t)x | (uintptr_t)gate |
          (uintptr_t)up | (uintptr_t)tile_vtcm) & 127u) ||
        ((x_stride | out_stride) & 31u))
        return -1;
    struct apx_hmx_plan p;
    size_t gate_off;
    if (apx_hmx_gate_up_plan(tile_vtcm_bytes, tokens, &p, &gate_off) ||
        hmx_prepare_linear(x, tokens, x_stride, &p)) return -1;
    uint8_t *gate_tiles = tile_vtcm + gate_off;
    // Share the weight pipeline, but publish FP32 only after both passes succeed.
    if (hmx_pipe_exec(gate, &p, gate_tiles, up, tile_vtcm + p.out_off)) {
        hmx_cache_valid = 0;
        return -1;
    }
    if (handoff) {
        hmx_pend_x = out;
        hmx_pend_tokens = tokens;
        hmx_pend_x_stride = out_stride;
        hmx_pend_act_off = p.out_off;
        hmx_pend_out_off = p.act_off;
    }
    hmx_out_parallel(out, out_stride, tokens, &p, HMX_GATE_UP_SWIGLU, gate_tiles,
                     handoff);
    return 0;
}

static int hmx_w8a8_try_linear_ex(float *out, const float *x, const uint8_t *weights,
                                  unsigned cols, unsigned rows, unsigned type,
                                  unsigned tokens, unsigned x_stride, unsigned out_stride,
                                  int add_inplace, unsigned layout,
                                  const float *norm_key, const float *w_rms,
                                  float eps, unsigned norm_stride, int for_gu,
                                  const struct apx_hmx_w8a8_qkv_epi *qkv_epi) {
    if (!hmx_w8a8_enabled || !hmx_enabled || hmx_unavailable) return -1;
    if (layout != 4u && layout != 5u) return -1;
    if (tokens < 2u || tokens > 512u) return -1;
    if (cols != 2048u && cols != 6144u) return -1;
    if (type != APX_Q4_K && type != APX_Q6_K) return -1;
    if (!rows || (rows % 64u) || rows > 6144u) return -1;
    if ((((uintptr_t)out | (uintptr_t)x | (uintptr_t)weights) & 127u) ||
        ((uintptr_t)tile_vtcm & 2047u) ||
        ((x_stride | out_stride) & 31u)) return -1;

    const int is_q_tile_ddr = (qkv_epi && qkv_epi->mode == APX_W8_EPI_Q_ROPE_TILE_DDR &&
                               hmx_gqa_enabled && tile_vtcm_bytes >= 8388608u);
    const unsigned q_vtcm_off = (tokens > 256u && !is_q_tile_ddr)
        ? APX_FLASH_Q_VTCM_OFF_512 : APX_FLASH_Q_VTCM_OFF;
    const int is_q_tile = (qkv_epi && qkv_epi->mode == APX_W8_EPI_Q_ROPE_TILE &&
                           hmx_gqa_enabled && tile_vtcm_bytes >= 8388608u);
    const int is_kv_epi = (qkv_epi && (qkv_epi->mode == APX_W8_EPI_V_KV_FP16 ||
                                       qkv_epi->mode == APX_W8_EPI_K_ROPE_FP16));
    const size_t plan_cap = (is_q_tile || is_q_tile_ddr)
        ? (size_t)q_vtcm_off
        : ((is_kv_epi && w8_q_vtcm_valid) ? (size_t)w8_q_vtcm_off : tile_vtcm_bytes);
    if (!is_q_tile && !is_q_tile_ddr && !is_kv_epi) w8_q_vtcm_valid = 0;

    struct apx_hmx_w8a8_plan p;
    if (apx_hmx_w8a8_plan_compute(cols, rows, type, plan_cap, tokens, layout, &p)) {
        w8_q_vtcm_valid = 0;
        return -1;
    }
    if (p.out_streamed && qkv_epi && qkv_epi->mode != APX_W8_EPI_NONE)
        return -1;
    if (norm_key) {
        const size_t rms_need = p.out_streamed
            ? ((size_t)p.n_row_tiles_64 * 64u * APX_W8A8_ACT_TILE_BYTES + (size_t)p.n_row_tiles_64 * 64u * sizeof(float))
            : ((size_t)p.wbuf_off[0] + (size_t)lanes * 32896u);
        if (!add_inplace || rows != 2048u || (p.n_groups != 1u && p.n_groups != 3u) ||
            !w_rms || (norm_stride & 31u) != 0u ||
            (p.out_streamed && p.n_groups != 3u) ||
            rms_need > tile_vtcm_bytes)
            return -1;
    }
    if (qkv_epi && qkv_epi->mode != APX_W8_EPI_NONE) {
        if (norm_key || add_inplace || p.n_groups != 1u) return -1;
        const int m = qkv_epi->mode;
        if (m == APX_W8_EPI_V_KV_FP16 || m == APX_W8_EPI_K_ROPE_FP16) {
            if (rows != 256u || !qkv_epi->kv_dst || ((uintptr_t)qkv_epi->kv_dst & 127u) ||
                qkv_epi->kv_stride != 256u)
                return -1;
        } else if (m == APX_W8_EPI_Q_ROPE_F32 || m == APX_W8_EPI_Q_ROPE_TILE ||
                   m == APX_W8_EPI_Q_ROPE_TILE_DDR) {
            if ((m == APX_W8_EPI_Q_ROPE_TILE || m == APX_W8_EPI_Q_ROPE_TILE_DDR) &&
                !hmx_gqa_enabled) return -1;
            if (rows != 2048u || out_stride < 2048u) return -1;
        } else {
            return -1;
        }
        if (m != APX_W8_EPI_V_KV_FP16) {
            if (!qkv_epi->cs || !qkv_epi->sn ||
                (((uintptr_t)qkv_epi->cs | (uintptr_t)qkv_epi->sn) & 127u))
                return -1;
        }
    }
    if (!apx_hmx_worker_started()) {
        if (apx_hmx_worker_start(tile_vtcm)) {
            hmx_unavailable = 1;
            return -1;
        }
    }
    tile_cache_valid = 0;
    hmx_cache_valid = 0;
    uint8_t *act_vtcm = tile_vtcm + p.act_off;
    float *da_vtcm = (float *)(tile_vtcm + p.da_off);
    uint8_t *out_vtcm = tile_vtcm + p.out_off;
    float *dw_vtcm = (float *)(tile_vtcm + p.dw_off);
    uint8_t *bias_vtcm = tile_vtcm + p.bias_off;

    if (!(w8_cache_valid && w8_cache_x == x && w8_cache_cols == cols &&
          w8_cache_tokens == tokens && w8_cache_x_stride == x_stride &&
          w8_cache_act_off == p.act_off && w8_cache_da_off == p.da_off)) {
        const uint64_t _w8p0 = HAP_perf_get_qtimer_count();
        pool_job.kind = JOB_HMX_W8A8_PACK;
        pool_job.x = x;
        pool_job.cols = cols;
        pool_job.tokens = tokens;
        pool_job.x_stride = x_stride;
        pool_job.w8_dst = act_vtcm;
        pool_job.w8_dw = da_vtcm;
        pool_job.gkh = p.n_row_tiles_64;
        pool_wake_shared_range(0u);
        apx_hmx_w8a8_pack_act_range(x, cols, tokens, x_stride, act_vtcm, da_vtcm,
                                    p.n_row_tiles_64, 0u, lanes);
        __asm__ volatile("syncht" ::: "memory");
        hmx_wait_hvx_workers();
        apx_prof[2] += HAP_perf_get_qtimer_count() - _w8p0;
        w8_cache_x = x;
        w8_cache_cols = cols;
        w8_cache_tokens = tokens;
        w8_cache_x_stride = x_stride;
        w8_cache_act_off = p.act_off;
        w8_cache_da_off = p.da_off;
        w8_cache_valid = 1;
    }

    const uint64_t _w8m0 = HAP_perf_get_qtimer_count();
    uint8_t *wbuf[2] = {tile_vtcm + p.wbuf_off[0], tile_vtcm + p.wbuf_off[1]};
    uint8_t *cbuf[2] = {tile_vtcm + p.cbuf_off[0], tile_vtcm + p.cbuf_off[1]};
    const uint8_t *w8_meta = (layout == 5u)
        ? (weights + (size_t)p.ncol * p.chunk_weight_stride)
        : NULL;
    const unsigned npairs = p.npairs, chunk = p.chunk_pairs;
    const uint32_t pair_src_stride = 2u * p.chunk_weight_stride;
    const unsigned n_quads = (tokens + 3u) >> 2u;

    if (p.out_streamed) {
        const unsigned og = p.out_group_pairs;
        int dma_pref = 0;
        unsigned pref_np = 0u;
        for (unsigned g_p0 = 0; g_p0 < npairs; g_p0 += og) {
            const uint64_t _gm0 = HAP_perf_get_qtimer_count();
            const unsigned g_np = (npairs - g_p0 < og) ? (npairs - g_p0) : og;
            const unsigned g_end = g_p0 + g_np;
            unsigned pair0 = g_p0;
            unsigned np0 = dma_pref ? pref_np : (g_np < chunk ? g_np : chunk);
            unsigned prev_pair0 = 0, prev_np = 0;
            if (!dma_pref) {
                if (apx_hmx_dma_start(cbuf[0], weights + (uint64_t)pair0 * pair_src_stride,
                                      np0 * pair_src_stride)) {
                    w8_cache_valid = 0;
                    return -1;
                }
                hvx_l2fetch_meta(w8_meta, pair0, np0, p.n_groups);
            }
            dma_pref = 0;
            int err = 0, pending_hvx = 0, pending_hmx = 0;
            unsigned last_i = 0u;
            for (unsigned i = 0; ; ++i) {
                const uint64_t _td0 = HAP_perf_get_qtimer_count();
                if (apx_hmx_dma_wait()) { err = -2; break; }
                apx_prof[i == 0u ? 12u : 13u] += HAP_perf_get_qtimer_count() - _td0;
                if (i >= 2u) {
                    pending_hmx = 0;
                    const uint64_t _tm0 = HAP_perf_get_qtimer_count();
                    if (apx_hmx_wait()) { err = -3; break; }
                    apx_prof[16] += HAP_perf_get_qtimer_count() - _tm0;
                }
                if (i >= 1u) {
                    const uint64_t _tw0 = HAP_perf_get_qtimer_count();
                    hmx_wait_hvx_workers();
                    apx_prof[15] += HAP_perf_get_qtimer_count() - _tw0;
                    pending_hvx = 0;
                    if (apx_hmx_w8a8_submit(act_vtcm, wbuf[(i - 1u) & 1u], bias_vtcm,
                                            out_vtcm, &p, prev_pair0, prev_np)) {
                        err = -4; break;
                    }
                    pending_hmx = 1;
                }
                prev_pair0 = pair0;
                prev_np = np0;
                last_i = i;
                const int has_next = (pair0 + np0 < g_end);
                if (has_next) {
                    pair0 += np0;
                    np0 = g_end - pair0;
                    if (np0 > chunk) np0 = chunk;
                    if (apx_hmx_dma_start(cbuf[(i + 1u) & 1u],
                                          weights + (uint64_t)pair0 * pair_src_stride,
                                          np0 * pair_src_stride)) {
                        err = -5; break;
                    }
                    hvx_l2fetch_meta(w8_meta, pair0, np0, p.n_groups);
                }
                const uint64_t _th0 = HAP_perf_get_qtimer_count();
                const unsigned rtot = 2u * prev_np * p.n_groups;
                pool_job.kind = JOB_HMX_W8A8_RESCALE;
                pool_job.actv = cbuf[i & 1u];
                pool_job.w8_dst = wbuf[i & 1u];
                pool_job.w8_dw = dw_vtcm;
                pool_job.w8_bias = bias_vtcm;
                pool_job.w8_meta = w8_meta;
                pool_job.w8p = &p;
                pool_job.gkh = prev_pair0;
                pool_job.ghalf = prev_np;
                pool_wake_shared_range(rtot);
                apx_hmx_w8a8_rescale_range(cbuf[i & 1u], wbuf[i & 1u], dw_vtcm, bias_vtcm,
                                           w8_meta, &p, prev_pair0, prev_np, 0, pool_lane0_end(rtot));
                __asm__ volatile("syncht" ::: "memory");
                apx_prof[14] += HAP_perf_get_qtimer_count() - _th0;
                pending_hvx = 1;
                if (!has_next) break;
            }
            if (!err) {
                if (pending_hvx) {
                    pending_hvx = 0;
                    const uint64_t _tw0 = HAP_perf_get_qtimer_count();
                    hmx_wait_hvx_workers();
                    apx_prof[15] += HAP_perf_get_qtimer_count() - _tw0;
                }
                if (pending_hmx) {
                    pending_hmx = 0;
                    const uint64_t _tm0 = HAP_perf_get_qtimer_count();
                    if (apx_hmx_wait()) err = -6;
                    apx_prof[16] += HAP_perf_get_qtimer_count() - _tm0;
                }
                if (!err) {
                    const uint64_t _tf0 = HAP_perf_get_qtimer_count();
                    if (apx_hmx_w8a8_submit(act_vtcm, wbuf[last_i & 1u], bias_vtcm,
                                            out_vtcm, &p, prev_pair0, prev_np))
                        err = -7;
                    else if (apx_hmx_wait())
                        err = -8;
                    apx_prof[17] += HAP_perf_get_qtimer_count() - _tf0;
                }
            }
            if (err) {
                if (pending_hmx) (void)apx_hmx_wait();
                if (pending_hvx) hmx_wait_hvx_workers();
                w8_cache_valid = 0;
                w8_q_vtcm_valid = 0;
                return err;
            }
            apx_prof[3] += HAP_perf_get_qtimer_count() - _gm0;

            if (g_end < npairs) {
                pref_np = (npairs - g_end < chunk) ? (npairs - g_end) : chunk;
                if (!apx_hmx_dma_start(cbuf[0], weights + (uint64_t)g_end * pair_src_stride,
                                       pref_np * pair_src_stride)) {
                    hvx_l2fetch_meta(w8_meta, g_end, pref_np, p.n_groups);
                    dma_pref = 1;
                }
            }

            const uint64_t _go0 = HAP_perf_get_qtimer_count();
            if (norm_key) {
                pool_job.kind = JOB_HMX_W8A8_OUT_GROUP_ADD_RMS;
                pool_job.out = out;
                pool_job.out_stride = out_stride;
                pool_job.w8_dst = tile_vtcm;
                pool_job.w8p = &p;
                pool_job.w = w_rms;
                pool_job.gkh = g_p0;
                pool_job.ghalf = g_np;
                pool_wake_shared_range(n_quads);
                apx_hmx_w8a8_out_group_add_rms_range(out, out_stride, tile_vtcm, &p,
                                                     w_rms, g_p0, g_np,
                                                     0u, pool_lane0_end(n_quads));
            } else {
                pool_job.kind = JOB_HMX_W8A8_OUT_CHUNK;
                pool_job.out = out;
                pool_job.out_stride = out_stride;
                pool_job.actv = out_vtcm;
                pool_job.w = da_vtcm;
                pool_job.w8_dw = dw_vtcm;
                pool_job.w8p = &p;
                pool_job.gkh = g_p0;
                pool_job.ghalf = g_np;
                pool_job.w8_write_fp32 = add_inplace;
                pool_wake_shared_range(n_quads);
                apx_hmx_w8a8_out_chunk_range(out, out_stride, out_vtcm, da_vtcm, dw_vtcm,
                                             &p, g_p0, g_np, 0u, pool_lane0_end(n_quads),
                                             add_inplace);
            }
            __asm__ volatile("syncht" ::: "memory");
            hmx_wait_hvx_workers();
            apx_prof[4] += HAP_perf_get_qtimer_count() - _go0;
        }
        if (norm_key) {
            const uint64_t _gp2 = HAP_perf_get_qtimer_count();
            hmx_handoff_valid = 0;
            const unsigned act_dst_off = 0u;
            const unsigned da_dst_off = p.n_row_tiles_64 * 64u * APX_W8A8_ACT_TILE_BYTES;
            pool_job.kind = JOB_HMX_W8A8_RMS_PACK_P2;
            pool_job.x = out;
            pool_job.x_stride = out_stride;
            pool_job.w8_dst = tile_vtcm;
            pool_job.w8p = &p;
            pool_job.w = w_rms;
            pool_job.eps = eps;
            pool_job.gkh = act_dst_off;
            pool_job.ghalf = da_dst_off;
            pool_wake_shared_range(0u);
            apx_hmx_w8a8_rms_pack_pass2_range(out, out_stride, tile_vtcm, &p,
                                              w_rms, eps, act_dst_off, da_dst_off,
                                              0u, lanes);
            __asm__ volatile("syncht" ::: "memory");
            hmx_wait_hvx_workers();
            apx_prof[4] += HAP_perf_get_qtimer_count() - _gp2;
            w8_cache_x = norm_key;
            w8_cache_cols = 2048u;
            w8_cache_tokens = tokens;
            w8_cache_x_stride = norm_stride;
            w8_cache_act_off = act_dst_off;
            w8_cache_da_off = da_dst_off;
            w8_cache_valid = 1;
        }
        apx_prof[11]++;
        return 0;
    }

    unsigned pair0 = 0, np0 = npairs < chunk ? npairs : chunk;
    if (p.n_groups == 1u && npairs > 6u && chunk > 3u) np0 = 3u;
    unsigned prev_pair0 = 0, prev_np = 0;

    if (apx_hmx_dma_start(cbuf[0], weights, np0 * pair_src_stride)) {
        w8_cache_valid = 0;
        return -1;
    }
    hvx_l2fetch_meta(w8_meta, 0, np0, p.n_groups);
    int err = 0, pending_hvx = 0, pending_hmx = 0;
    unsigned last_i = 0u;
    for (unsigned i = 0; ; ++i) {
        const uint64_t _td0 = HAP_perf_get_qtimer_count();
        if (apx_hmx_dma_wait()) { err = -2; break; }
        apx_prof[i == 0u ? 12u : 13u] += HAP_perf_get_qtimer_count() - _td0;
        if (i >= 2u) {
            pending_hmx = 0;
            const uint64_t _tm0 = HAP_perf_get_qtimer_count();
            if (apx_hmx_wait()) { err = -3; break; }
            apx_prof[16] += HAP_perf_get_qtimer_count() - _tm0;
        }
        if (i >= 1u) {
            const uint64_t _tw0 = HAP_perf_get_qtimer_count();
            hmx_wait_hvx_workers();
            apx_prof[15] += HAP_perf_get_qtimer_count() - _tw0;
            pending_hvx = 0;
            if (apx_hmx_w8a8_submit(act_vtcm, wbuf[(i - 1u) & 1u], bias_vtcm,
                                    out_vtcm, &p, prev_pair0, prev_np)) {
                err = -4; break;
            }
            pending_hmx = 1;
        }
        prev_pair0 = pair0;
        prev_np = np0;
        last_i = i;
        const int has_next = (pair0 + np0 < npairs);
        if (has_next) {
            pair0 += np0;
            np0 = npairs - pair0;
            if (np0 > chunk) np0 = chunk;
            if (apx_hmx_dma_start(cbuf[(i + 1u) & 1u],
                                  weights + (uint64_t)pair0 * pair_src_stride,
                                  np0 * pair_src_stride)) {
                err = -5; break;
            }
            hvx_l2fetch_meta(w8_meta, pair0, np0, p.n_groups);
        }
        const uint64_t _th0 = HAP_perf_get_qtimer_count();
        const unsigned rtot = 2u * prev_np * p.n_groups;
        pool_job.actv = cbuf[i & 1u];
        pool_job.w8_dst = wbuf[i & 1u];
        pool_job.w8_dw = dw_vtcm;
        pool_job.w8_bias = bias_vtcm;
        pool_job.w8_meta = w8_meta;
        pool_job.w8p = &p;
        pool_job.gkh = prev_pair0;
        pool_job.ghalf = prev_np;
        if (p.layout == 5u && p.type == APX_Q4_K && rtot < lanes) {
            const unsigned sbtn = rtot * 8u;
            pool_job.kind = JOB_HMX_W8A8_RESCALE_SB;
            pool_wake_shared_range(sbtn);
            apx_hmx_w8a8_rescale_q4_sb_range(cbuf[i & 1u], wbuf[i & 1u], dw_vtcm, bias_vtcm,
                                             w8_meta, &p, prev_pair0, prev_np, 0, pool_lane0_end(sbtn));
        } else {
            pool_job.kind = JOB_HMX_W8A8_RESCALE;
            pool_wake_shared_range(rtot);
            apx_hmx_w8a8_rescale_range(cbuf[i & 1u], wbuf[i & 1u], dw_vtcm, bias_vtcm,
                                       w8_meta, &p, prev_pair0, prev_np, 0, pool_lane0_end(rtot));
        }
        __asm__ volatile("syncht" ::: "memory");
        apx_prof[14] += HAP_perf_get_qtimer_count() - _th0;
        pending_hvx = 1;
        if (!has_next) break;
    }
    if (!err) {
        if (pending_hvx) {
            pending_hvx = 0;
            const uint64_t _tw0 = HAP_perf_get_qtimer_count();
            hmx_wait_hvx_workers();
            apx_prof[15] += HAP_perf_get_qtimer_count() - _tw0;
        }
        if (pending_hmx) {
            pending_hmx = 0;
            const uint64_t _tm0 = HAP_perf_get_qtimer_count();
            if (apx_hmx_wait()) err = -6;
            apx_prof[16] += HAP_perf_get_qtimer_count() - _tm0;
        }
        if (!err) {
            const uint64_t _tf0 = HAP_perf_get_qtimer_count();
            if (apx_hmx_w8a8_submit(act_vtcm, wbuf[last_i & 1u], bias_vtcm,
                                    out_vtcm, &p, prev_pair0, prev_np))
                err = -7;
            else if (apx_hmx_wait())
                err = -8;
            apx_prof[17] += HAP_perf_get_qtimer_count() - _tf0;
        }
    }
    if (err) {
        if (pending_hmx) (void)apx_hmx_wait();
        if (pending_hvx) hmx_wait_hvx_workers();
        w8_cache_valid = 0;
        w8_q_vtcm_valid = 0;
        return err;
    }
    apx_prof[3] += HAP_perf_get_qtimer_count() - _w8m0;
    const uint64_t _w8o0 = HAP_perf_get_qtimer_count();
    if (norm_key) {
        hmx_handoff_valid = 0;
        unsigned act_dst_off = 0u;
        unsigned da_dst_off = p.n_row_tiles_64 * 64u * APX_W8A8_ACT_TILE_BYTES;
        if (for_gu && p.n_row_tiles_64 >= 3u) {
            struct apx_hmx_w8a8_gu_plan gu;
            const unsigned lt_end = p.wbuf_off[0] + lanes * 32896u;
            if (!apx_hmx_w8a8_gu_plan_compute(tile_vtcm_bytes, tokens, lanes, layout, &gu) &&
                gu.streamed_groups == 3u &&
                gu.da_in_off >= lt_end &&
                gu.act_in_off >= gu.da_in_off + gu.da_in_bytes) {
                act_dst_off = gu.act_in_off;
                da_dst_off = gu.da_in_off;
            }
        }
        pool_job.kind = JOB_HMX_W8A8_OUT_ADD_RMS_PACK;
        pool_job.out = out;
        pool_job.out_stride = out_stride;
        pool_job.w8_dst = tile_vtcm;
        pool_job.w8p = &p;
        pool_job.w = w_rms;
        pool_job.eps = eps;
        pool_job.gkh = act_dst_off;
        pool_job.ghalf = da_dst_off;
        pool_wake_shared_range(0u);
        apx_hmx_w8a8_out_add_rms_pack_range(out, out_stride, tile_vtcm, &p,
                                            w_rms, eps, act_dst_off, da_dst_off,
                                            0u, lanes);
        __asm__ volatile("syncht" ::: "memory");
        hmx_wait_hvx_workers();
        w8_cache_x = norm_key;
        w8_cache_cols = 2048u;
        w8_cache_tokens = tokens;
        w8_cache_x_stride = norm_stride;
        w8_cache_act_off = act_dst_off;
        w8_cache_da_off = da_dst_off;
        w8_cache_valid = 1;
    } else if (qkv_epi && qkv_epi->mode != APX_W8_EPI_NONE) {
        const unsigned otot = apx_hmx_w8a8_out_units(&p);
        struct apx_hmx_w8a8_qkv_epi epi_local = *qkv_epi;
        if (is_q_tile_ddr) {
            epi_local.kv_dst = (uint16_t *)(tile_vtcm + APX_FLASH_Q_VTCM_OFF);
        }
        float *q_out = is_q_tile ? (float *)(tile_vtcm + q_vtcm_off) : out;
        pool_job.kind = JOB_HMX_W8A8_OUT_QKV;
        pool_job.out = q_out;
        pool_job.out_stride = out_stride;
        pool_job.actv = out_vtcm;
        pool_job.w = da_vtcm;
        pool_job.w8_dw = dw_vtcm;
        pool_job.w8p = &p;
        pool_job.w8epi = &epi_local;
        pool_wake_shared_range(otot);
        apx_hmx_w8a8_out_qkv_range(q_out, out_stride, out_vtcm, da_vtcm, dw_vtcm,
                                   &p, 0, pool_lane0_end(otot), &epi_local);
        __asm__ volatile("syncht" ::: "memory");
        hmx_wait_hvx_workers();
        if (is_q_tile) {
            w8_q_vtcm_key = out;
            w8_q_vtcm_tokens = tokens;
            w8_q_vtcm_off = q_vtcm_off;
            w8_q_vtcm_valid = 1;
        } else if (is_q_tile_ddr) {
            const unsigned nh_q = (tokens + 31u) >> 5u;
            if (nh_q > 8u)
                hvx_flush_dcache(out, (size_t)2u * (nh_q - 8u) * 8u * 8192u);
            w8_q_vtcm_key = out;
            w8_q_vtcm_tokens = 256u;
            w8_q_vtcm_off = APX_FLASH_Q_VTCM_OFF;
            w8_q_vtcm_valid = 1;
        }
    } else {
        const unsigned otot = apx_hmx_w8a8_out_units(&p);
        pool_job.kind = JOB_HMX_W8A8_OUT;
        pool_job.out = out;
        pool_job.out_stride = out_stride;
        pool_job.actv = out_vtcm;
        pool_job.w = da_vtcm;
        pool_job.w8_dw = dw_vtcm;
        pool_job.w8p = &p;
        pool_job.w8_write_fp32 = add_inplace;
        pool_wake_shared_range(otot);
        apx_hmx_w8a8_out_range(out, out_stride, out_vtcm, da_vtcm, dw_vtcm,
                               &p, 0, pool_lane0_end(otot), add_inplace);
        __asm__ volatile("syncht" ::: "memory");
        hmx_wait_hvx_workers();
    }
    apx_prof[4] += HAP_perf_get_qtimer_count() - _w8o0;
    apx_prof[11]++;
    return 0;
}

static int hmx_w8a8_try_linear(float *out, const float *x, const uint8_t *weights,
                               unsigned cols, unsigned rows, unsigned type,
                               unsigned tokens, unsigned x_stride, unsigned out_stride,
                               int add_inplace, unsigned layout) {
    return hmx_w8a8_try_linear_ex(out, x, weights, cols, rows, type, tokens,
                                  x_stride, out_stride, add_inplace, layout,
                                  NULL, NULL, 0.0f, 0u, 0, NULL);
}

int apx_hmx_w8a8_linear_qkv(float *out, const float *x, const uint8_t *weights,
                            unsigned cols, unsigned rows, unsigned type,
                            unsigned tokens, unsigned x_stride, unsigned out_stride,
                            unsigned layout, int mode, uint16_t *kv_dst,
                            const float *cs, const float *sn, unsigned kv_stride) {
    const struct apx_hmx_w8a8_qkv_epi epi = {
        .mode = mode, .kv_dst = kv_dst, .cs = cs, .sn = sn, .kv_stride = kv_stride
    };
    return hmx_w8a8_try_linear_ex(out, x, weights, cols, rows, type, tokens,
                                  x_stride, out_stride, 0, layout,
                                  NULL, NULL, 0.0f, 0u, 0, &epi);
}

int apx_hmx_w8a8_rms_pack(const float *norm_key, const float *x,
                          const float *w_rms, unsigned cols, float eps,
                          unsigned tokens, unsigned x_stride,
                          unsigned norm_stride) {
    if (!hmx_w8a8_enabled || !hmx_enabled || hmx_unavailable) return -1;
    w8_q_vtcm_valid = 0;
    if (cols != 2048u || tokens < 2u || tokens > 512u) return -1;
    if (!norm_key || !x || !w_rms || !tile_vtcm) return -1;
    if ((((uintptr_t)x) & 127u) || ((uintptr_t)tile_vtcm & 2047u) ||
        (x_stride & 31u) || (norm_stride & 31u)) return -1;

    const unsigned n_rt = (tokens + 63u) / 64u;
    const unsigned da_off = n_rt * 64u * APX_W8A8_ACT_TILE_BYTES;
    if ((size_t)da_off + (size_t)n_rt * 64u * sizeof(float) > tile_vtcm_bytes)
        return -1;
    if (!apx_hmx_worker_started()) {
        if (apx_hmx_worker_start(tile_vtcm)) {
            hmx_unavailable = 1;
            return -1;
        }
    }
    tile_cache_valid = 0;
    hmx_cache_valid = 0;
    w8_cache_valid = 0;
    w8_q_vtcm_valid = 0;
    hmx_handoff_valid = 0;

    const uint64_t _rt0 = HAP_perf_get_qtimer_count();
    uint8_t *act_vtcm = tile_vtcm;
    float *da_vtcm = (float *)(tile_vtcm + da_off);
    pool_job.kind = JOB_HMX_W8A8_RMS_PACK;
    pool_job.x = x;
    pool_job.w = w_rms;
    pool_job.cols = cols;
    pool_job.eps = eps;
    pool_job.tokens = tokens;
    pool_job.x_stride = x_stride;
    pool_job.w8_dst = act_vtcm;
    pool_job.w8_dw = da_vtcm;
    pool_job.gkh = n_rt;
    pool_wake_shared_range(0u);
    apx_hmx_w8a8_rms_pack_range(x, w_rms, cols, eps, tokens, x_stride,
                                act_vtcm, da_vtcm, n_rt, 0u, lanes);
    __asm__ volatile("syncht" ::: "memory");
    hmx_wait_hvx_workers();
    apx_prof[1] += HAP_perf_get_qtimer_count() - _rt0;

    w8_cache_x = norm_key;
    w8_cache_cols = 2048u;
    w8_cache_tokens = tokens;
    w8_cache_x_stride = norm_stride;
    w8_cache_act_off = 0u;
    w8_cache_da_off = da_off;
    w8_cache_valid = 1;
    return 0;
}

int apx_hmx_w8a8_linear_add(float *dst_add, const float *x,
                            const uint8_t *weights, unsigned cols,
                            unsigned rows, unsigned type, unsigned tokens,
                            unsigned x_stride, unsigned out_stride,
                            unsigned layout) {
    return hmx_w8a8_try_linear(dst_add, x, weights, cols, rows, type, tokens,
                               x_stride, out_stride, 1, layout);
}

int apx_hmx_w8a8_linear_add_rms_pack(float *dst_add, const float *x,
                                     const uint8_t *weights, unsigned cols,
                                     unsigned rows, unsigned type,
                                     unsigned tokens, unsigned x_stride,
                                     unsigned out_stride, unsigned layout,
                                     const float *norm_key, const float *w_rms,
                                     float eps, unsigned norm_stride,
                                     int for_gu) {
    return hmx_w8a8_try_linear_ex(dst_add, x, weights, cols, rows, type, tokens,
                                  x_stride, out_stride, 1, layout,
                                  norm_key, w_rms, eps, norm_stride, for_gu, NULL);
}

int apx_hmx_w8a8_gate_up_swiglu(float *out, const float *x, const uint8_t *gate,
                                const uint8_t *up, unsigned tokens,
                                unsigned x_stride, unsigned out_stride,
                                int handoff, int write_fp32, unsigned layout) {
    if (!hmx_w8a8_enabled || !hmx_enabled || hmx_unavailable) return -1;
    if (layout != 4u && layout != 5u) return -1;
    if (tokens < 2u || tokens > 512u) return -1;
    if (tokens > 256u && write_fp32) return -1;
    if (!out || !x || !gate || !up || !tile_vtcm) return -1;
    if ((((uintptr_t)out | (uintptr_t)x | (uintptr_t)gate | (uintptr_t)up) & 127u) ||
        ((uintptr_t)tile_vtcm & 2047u) ||
        ((x_stride | out_stride) & 31u)) return -1;

    struct apx_hmx_w8a8_gu_plan gu;
    if (apx_hmx_w8a8_gu_plan_compute(tile_vtcm_bytes, tokens, lanes, layout, &gu))
        return -1;
    if (!apx_hmx_worker_started()) {
        if (apx_hmx_worker_start(tile_vtcm)) {
            hmx_unavailable = 1;
            return -1;
        }
    }
    const int act_hit = (w8_cache_valid && w8_cache_x == x &&
                         w8_cache_cols == 2048u &&
                         w8_cache_tokens == tokens &&
                         w8_cache_x_stride == x_stride);
    tile_cache_valid = 0;
    hmx_cache_valid = 0;
    w8_cache_valid = 0;
    w8_q_vtcm_valid = 0;
    hmx_handoff_valid = 0;

    uint8_t *act_in = tile_vtcm + gu.act_in_off;
    float *da_in = (float *)(tile_vtcm + gu.da_in_off);
    uint8_t *bias_vtcm = tile_vtcm + gu.base.bias_off;
    uint8_t *gate_out = tile_vtcm + gu.gate_out_off;
    uint8_t *up_out = tile_vtcm + gu.up_out_off;
    float *dw_gate = (float *)(tile_vtcm + gu.dw_gate_off);
    float *dw_up = (float *)(tile_vtcm + gu.dw_up_off);

    if (act_hit) {
        if (w8_cache_act_off != gu.act_in_off || w8_cache_da_off != gu.da_in_off) {
            if (w8_cache_da_off != gu.da_in_off) {
                memcpy(da_in, tile_vtcm + w8_cache_da_off,
                       gu.base.n_row_tiles_64 * 64u * sizeof(float));
            }
            if (w8_cache_act_off != gu.act_in_off) {
                const unsigned nvec = gu.act_in_bytes / 128u;
                const uint8_t *act_src = tile_vtcm + w8_cache_act_off;
                for (unsigned i = 1; i < lanes; ++i) {
                    struct worker *w = &workers[i - 1];
                    w->err = 0;
                    w->job = (struct job){
                        .kind = JOB_VTCM_COPY, .actv = act_src, .w8_dst = act_in,
                        .first = hmx_lane_unit(nvec, i),
                        .end = hmx_lane_unit(nvec, i + 1)};
                    pool_wake_worker(w);
                }
                apx_hmx_w8a8_copy_vtcm_range(act_in, act_src, 0u, hmx_lane_unit(nvec, 1));
                __asm__ volatile("syncht" ::: "memory");
                hmx_wait_hvx_workers();
            }
        }
    } else {
        const uint64_t _w8p0 = HAP_perf_get_qtimer_count();
        for (unsigned i = 1; i < lanes; ++i) {
            struct worker *w = &workers[i - 1];
            w->err = 0;
            w->job = (struct job){
                .kind = JOB_HMX_W8A8_PACK, .x = x, .cols = 2048u,
                .tokens = tokens, .x_stride = x_stride,
                .w8_dst = act_in, .w8_dw = da_in, .gkh = gu.base.n_row_tiles_64};
            pool_wake_worker(w);
        }
        apx_hmx_w8a8_pack_act_range(x, 2048u, tokens, x_stride, act_in, da_in,
                                    gu.base.n_row_tiles_64, 0u, lanes);
        __asm__ volatile("syncht" ::: "memory");
        hmx_wait_hvx_workers();
        apx_prof[2] += HAP_perf_get_qtimer_count() - _w8p0;
    }

    uint8_t *wbuf[2] = {tile_vtcm + gu.base.wbuf_off[0], tile_vtcm + gu.base.wbuf_off[1]};
    uint8_t *cbuf[2] = {tile_vtcm + gu.base.cbuf_off[0], tile_vtcm + gu.base.cbuf_off[1]};
    const unsigned npairs = gu.base.npairs, chunk = gu.base.chunk_pairs;
    const unsigned n_grp = gu.streamed_groups == 3u ? 3u : 1u;
    const uint32_t pair_src_stride = 2u * gu.base.chunk_weight_stride;
    const size_t meta_off = (size_t)(n_grp * gu.base.ncol) * gu.base.chunk_weight_stride;
    const uint8_t *gate_meta_base = (layout == 5u) ? (gate + meta_off) : NULL;
    const uint8_t *up_meta_base = (layout == 5u) ? (up + meta_off) : NULL;

    if (gu.chunk_streamed) {
        const unsigned og = gu.base.out_group_pairs;
        int dma_pref = 0;
        unsigned pref_np = 0u;
        for (unsigned g_down = 0; g_down < 3u; ++g_down) {
            const unsigned pair_off = g_down * npairs;
            const uint8_t *gate_g = gate + (size_t)pair_off * pair_src_stride;
            const uint8_t *up_g = up + (size_t)pair_off * pair_src_stride;
            const uint8_t *g_meta = gate_meta_base ? (gate_meta_base + (size_t)pair_off * APX_W8A8_META_PAIR_BYTES) : NULL;
            const uint8_t *u_meta = up_meta_base ? (up_meta_base + (size_t)pair_off * APX_W8A8_META_PAIR_BYTES) : NULL;
            for (unsigned sg_p0 = 0; sg_p0 < npairs; sg_p0 += og) {
                const uint64_t _w8m0 = HAP_perf_get_qtimer_count();
                const unsigned sg_np = (npairs - sg_p0 < og) ? (npairs - sg_p0) : og;
                const unsigned sg_end = sg_p0 + sg_np;
                unsigned cur_pair0 = sg_p0;
                unsigned cur_np = dma_pref ? pref_np : (sg_np < chunk ? sg_np : chunk);
                unsigned prev_pair0 = 0, prev_np = 0;
                const uint8_t *cur_wt = gate_g;
                const uint8_t *cur_meta = g_meta;
                float *cur_dw = dw_gate;
                uint8_t *cur_out = gate_out, *prev_out = gate_out;
                int cur_is_up = 0;
                if (!dma_pref) {
                    if (apx_hmx_dma_start(cbuf[0], cur_wt + (uint64_t)cur_pair0 * pair_src_stride,
                                          cur_np * pair_src_stride))
                        return -1;
                    hvx_l2fetch_meta(cur_meta, cur_pair0, cur_np, 1u);
                }
                dma_pref = 0;
                int err = 0, pending_hvx = 0, pending_hmx = 0;
                unsigned last_i = 0u;
                for (unsigned i = 0; ; ++i) {
                    const uint64_t _td0 = HAP_perf_get_qtimer_count();
                    if (apx_hmx_dma_wait()) { err = -2; break; }
                    apx_prof[i == 0u ? 12u : 13u] += HAP_perf_get_qtimer_count() - _td0;
                    if (i >= 2u) {
                        pending_hmx = 0;
                        const uint64_t _tm0 = HAP_perf_get_qtimer_count();
                        if (apx_hmx_wait()) { err = -3; break; }
                        apx_prof[16] += HAP_perf_get_qtimer_count() - _tm0;
                    }
                    if (i >= 1u) {
                        const uint64_t _tw0 = HAP_perf_get_qtimer_count();
                        hmx_wait_hvx_workers();
                        apx_prof[15] += HAP_perf_get_qtimer_count() - _tw0;
                        pending_hvx = 0;
                        if (apx_hmx_w8a8_submit(act_in, wbuf[(i - 1u) & 1u], bias_vtcm,
                                                prev_out, &gu.base, prev_pair0, prev_np)) {
                            err = -4; break;
                        }
                        pending_hmx = 1;
                    }
                    const unsigned res_pair0 = cur_pair0;
                    const unsigned res_np = cur_np;
                    float *res_dw = cur_dw;
                    const uint8_t *res_meta = cur_meta;
                    prev_pair0 = cur_pair0;
                    prev_np = cur_np;
                    prev_out = cur_out;
                    last_i = i;
                    const int has_next = !(cur_is_up && cur_pair0 + cur_np >= sg_end);
                    if (has_next) {
                        cur_pair0 += cur_np;
                        if (cur_pair0 == sg_end) {
                            cur_pair0 = sg_p0;
                            cur_is_up = 1;
                            cur_wt = up_g;
                            cur_meta = u_meta;
                            cur_dw = dw_up;
                            cur_out = up_out;
                        }
                        cur_np = sg_end - cur_pair0;
                        if (cur_np > chunk) cur_np = chunk;
                        if (apx_hmx_dma_start(cbuf[(i + 1u) & 1u],
                                              cur_wt + (uint64_t)cur_pair0 * pair_src_stride,
                                              cur_np * pair_src_stride)) {
                            err = -5; break;
                        }
                        hvx_l2fetch_meta(cur_meta, cur_pair0, cur_np, 1u);
                    }
                    const uint64_t _th0 = HAP_perf_get_qtimer_count();
                    const unsigned rtot = 2u * res_np;
                    pool_job.actv = cbuf[i & 1u];
                    pool_job.w8_dst = wbuf[i & 1u];
                    pool_job.w8_dw = res_dw;
                    pool_job.w8_bias = bias_vtcm;
                    pool_job.w8_meta = res_meta;
                    pool_job.w8p = &gu.base;
                    pool_job.gkh = res_pair0;
                    pool_job.ghalf = res_np;
                    if (gu.base.layout == 5u && gu.base.type == APX_Q4_K && rtot < lanes) {
                        const unsigned sbtn = rtot * 8u;
                        pool_job.kind = JOB_HMX_W8A8_RESCALE_SB;
                        pool_wake_shared_range(sbtn);
                        apx_hmx_w8a8_rescale_q4_sb_range(cbuf[i & 1u], wbuf[i & 1u], res_dw, bias_vtcm,
                                                         res_meta, &gu.base, res_pair0, res_np,
                                                         0, pool_lane0_end(sbtn));
                    } else {
                        pool_job.kind = JOB_HMX_W8A8_RESCALE;
                        pool_wake_shared_range(rtot);
                        apx_hmx_w8a8_rescale_range(cbuf[i & 1u], wbuf[i & 1u], res_dw, bias_vtcm,
                                                   res_meta, &gu.base, res_pair0, res_np,
                                                   0, pool_lane0_end(rtot));
                    }
                    __asm__ volatile("syncht" ::: "memory");
                    apx_prof[14] += HAP_perf_get_qtimer_count() - _th0;
                    pending_hvx = 1;
                    if (!has_next) break;
                }
                if (!err) {
                    if (pending_hvx) {
                        pending_hvx = 0;
                        const uint64_t _tw0 = HAP_perf_get_qtimer_count();
                        hmx_wait_hvx_workers();
                        apx_prof[15] += HAP_perf_get_qtimer_count() - _tw0;
                    }
                    if (pending_hmx) {
                        pending_hmx = 0;
                        const uint64_t _tm0 = HAP_perf_get_qtimer_count();
                        if (apx_hmx_wait()) err = -6;
                        apx_prof[16] += HAP_perf_get_qtimer_count() - _tm0;
                    }
                    if (!err) {
                        const uint64_t _tf0 = HAP_perf_get_qtimer_count();
                        if (apx_hmx_w8a8_submit(act_in, wbuf[last_i & 1u], bias_vtcm,
                                                prev_out, &gu.base, prev_pair0, prev_np))
                            err = -7;
                        else if (apx_hmx_wait())
                            err = -8;
                        apx_prof[17] += HAP_perf_get_qtimer_count() - _tf0;
                    }
                }
                if (err) {
                    if (pending_hmx) (void)apx_hmx_wait();
                    if (pending_hvx) hmx_wait_hvx_workers();
                    return err;
                }
                apx_prof[3] += HAP_perf_get_qtimer_count() - _w8m0;

                if (sg_end < npairs) {
                    pref_np = (npairs - sg_end < chunk) ? (npairs - sg_end) : chunk;
                    if (!apx_hmx_dma_start(cbuf[0], gate_g + (uint64_t)sg_end * pair_src_stride,
                                           pref_np * pair_src_stride)) {
                        hvx_l2fetch_meta(g_meta, sg_end, pref_np, 1u);
                        dma_pref = 1;
                    }
                } else if (g_down + 1u < 3u) {
                    const unsigned next_off = (g_down + 1u) * npairs;
                    const uint8_t *next_gate = gate + (size_t)next_off * pair_src_stride;
                    const uint8_t *next_meta = gate_meta_base ? (gate_meta_base + (size_t)next_off * APX_W8A8_META_PAIR_BYTES) : NULL;
                    pref_np = npairs < chunk ? npairs : chunk;
                    if (!apx_hmx_dma_start(cbuf[0], next_gate, pref_np * pair_src_stride)) {
                        hvx_l2fetch_meta(next_meta, 0u, pref_np, 1u);
                        dma_pref = 1;
                    }
                }

                const uint64_t _sg0 = HAP_perf_get_qtimer_count();
                if (gu.chunk_streamed == 2u && sg_p0 != 0u) {
                    pool_job.kind = JOB_HMX_W8A8_GU_HALF1_PACK;
                    pool_job.actv = tile_vtcm;
                    pool_job.w8gu = &gu;
                    pool_job.weights = gate_out;
                    pool_job.up_w = up_out;
                    pool_job.tokens = g_down;
                    pool_job.gkh = sg_p0;
                    pool_job.ghalf = sg_np;
                    pool_wake_shared_range(0u);
                    apx_hmx_w8a8_gu_half1_swiglu_pack_range(tile_vtcm, &gu, gate_out, up_out,
                                                            g_down, sg_p0, sg_np, 0u, lanes);
                } else {
                    pool_job.kind = JOB_HMX_W8A8_GU_CHUNK_SWIGLU;
                    pool_job.actv = tile_vtcm;
                    pool_job.w8gu = &gu;
                    pool_job.weights = gate_out;
                    pool_job.up_w = up_out;
                    pool_job.gkh = sg_p0;
                    pool_job.ghalf = sg_np;
                    pool_wake_shared_range(0u);
                    apx_hmx_w8a8_gu_chunk_swiglu_range(tile_vtcm, &gu, gate_out, up_out,
                                                       sg_p0, sg_np, 0u, lanes);
                }
                __asm__ volatile("syncht" ::: "memory");
                hmx_wait_hvx_workers();
                apx_prof[8] += HAP_perf_get_qtimer_count() - _sg0;
            }
            if (gu.chunk_streamed == 1u) {
                const uint64_t _p20 = HAP_perf_get_qtimer_count();
                pool_job.kind = JOB_HMX_W8A8_GU_PASS2_PACK;
                pool_job.actv = tile_vtcm;
                pool_job.w8gu = &gu;
                pool_job.gkh = g_down;
                pool_wake_shared_range(0u);
                apx_hmx_w8a8_gu_pass2_pack_range(tile_vtcm, &gu, g_down, 0u, lanes);
                __asm__ volatile("syncht" ::: "memory");
                hmx_wait_hvx_workers();
                apx_prof[8] += HAP_perf_get_qtimer_count() - _p20;
            }
        }
        apx_prof[11] += 2u;
        if (handoff) {
            w8_cache_x = out;
            w8_cache_cols = 6144u;
            w8_cache_tokens = tokens;
            w8_cache_x_stride = out_stride;
            w8_cache_act_off = gu.act_down_off;
            w8_cache_da_off = gu.da_down_off;
            w8_cache_valid = 1;
        }
        return 0;
    }

    int dma_prefetched = 0;
    unsigned pref_np = 0u;
    for (unsigned g_down = 0; g_down < n_grp; ++g_down) {
        const uint64_t _w8m0 = HAP_perf_get_qtimer_count();
        const unsigned pair_off = g_down * npairs;
        const uint8_t *gate_g = gate + (size_t)pair_off * pair_src_stride;
        const uint8_t *up_g = up + (size_t)pair_off * pair_src_stride;
        const uint8_t *cur_meta = gate_meta_base ? (gate_meta_base + (size_t)pair_off * APX_W8A8_META_PAIR_BYTES) : NULL;
        const uint8_t *up_meta = up_meta_base ? (up_meta_base + (size_t)pair_off * APX_W8A8_META_PAIR_BYTES) : NULL;
        unsigned cur_pair0 = 0, cur_np = dma_prefetched ? pref_np : (npairs < chunk ? npairs : chunk);
        if (!dma_prefetched && g_down == 0u && npairs > 6u && chunk > 3u) cur_np = 3u;
        unsigned prev_pair0 = 0, prev_np = 0;
        const uint8_t *cur_wt = gate_g;
        float *cur_dw = dw_gate;
        uint8_t *cur_out = gate_out, *prev_out = gate_out;
        int cur_is_up = 0;

        if (!dma_prefetched) {
            if (apx_hmx_dma_start(cbuf[0], cur_wt, cur_np * pair_src_stride))
                return -1;
            hvx_l2fetch_meta(cur_meta, cur_pair0, cur_np, 1u);
        }
        dma_prefetched = 0;
        int err = 0, pending_hvx = 0, pending_hmx = 0;
        unsigned last_i = 0u;
        for (unsigned i = 0; ; ++i) {
            const uint64_t _td0 = HAP_perf_get_qtimer_count();
            if (apx_hmx_dma_wait()) { err = -2; break; }
            apx_prof[i == 0u ? 12u : 13u] += HAP_perf_get_qtimer_count() - _td0;
            if (i >= 2u) {
                pending_hmx = 0;
                const uint64_t _tm0 = HAP_perf_get_qtimer_count();
                if (apx_hmx_wait()) { err = -3; break; }
                apx_prof[16] += HAP_perf_get_qtimer_count() - _tm0;
            }
            if (i >= 1u) {
                const uint64_t _tw0 = HAP_perf_get_qtimer_count();
                hmx_wait_hvx_workers();
                apx_prof[15] += HAP_perf_get_qtimer_count() - _tw0;
                pending_hvx = 0;
                if (apx_hmx_w8a8_submit(act_in, wbuf[(i - 1u) & 1u], bias_vtcm,
                                        prev_out, &gu.base, prev_pair0, prev_np)) {
                    err = -4; break;
                }
                pending_hmx = 1;
            }
            const unsigned res_pair0 = cur_pair0;
            const unsigned res_np = cur_np;
            float *res_dw = cur_dw;
            const uint8_t *res_meta = cur_meta;
            prev_pair0 = cur_pair0;
            prev_np = cur_np;
            prev_out = cur_out;
            last_i = i;
            const int has_next = !(cur_is_up && cur_pair0 + cur_np >= npairs);
            if (has_next) {
                cur_pair0 += cur_np;
                if (cur_pair0 == npairs) {
                    cur_pair0 = 0;
                    cur_is_up = 1;
                    cur_wt = up_g;
                    cur_meta = up_meta;
                    cur_dw = dw_up;
                    cur_out = up_out;
                }
                cur_np = npairs - cur_pair0;
                if (cur_np > chunk) cur_np = chunk;
                if (apx_hmx_dma_start(cbuf[(i + 1u) & 1u],
                                      cur_wt + (uint64_t)cur_pair0 * pair_src_stride,
                                      cur_np * pair_src_stride)) {
                    err = -5; break;
                }
                hvx_l2fetch_meta(cur_meta, cur_pair0, cur_np, 1u);
            }
            const uint64_t _th0 = HAP_perf_get_qtimer_count();
            const unsigned rtot = 2u * res_np;
            pool_job.actv = cbuf[i & 1u];
            pool_job.w8_dst = wbuf[i & 1u];
            pool_job.w8_dw = res_dw;
            pool_job.w8_bias = bias_vtcm;
            pool_job.w8_meta = res_meta;
            pool_job.w8p = &gu.base;
            pool_job.gkh = res_pair0;
            pool_job.ghalf = res_np;
            if (gu.base.layout == 5u && gu.base.type == APX_Q4_K && rtot < lanes) {
                const unsigned sbtn = rtot * 8u;
                pool_job.kind = JOB_HMX_W8A8_RESCALE_SB;
                pool_wake_shared_range(sbtn);
                apx_hmx_w8a8_rescale_q4_sb_range(cbuf[i & 1u], wbuf[i & 1u], res_dw, bias_vtcm,
                                                 res_meta, &gu.base, res_pair0, res_np, 0, pool_lane0_end(sbtn));
            } else {
                pool_job.kind = JOB_HMX_W8A8_RESCALE;
                pool_wake_shared_range(rtot);
                apx_hmx_w8a8_rescale_range(cbuf[i & 1u], wbuf[i & 1u], res_dw, bias_vtcm,
                                           res_meta, &gu.base, res_pair0, res_np, 0, pool_lane0_end(rtot));
            }
            __asm__ volatile("syncht" ::: "memory");
            apx_prof[14] += HAP_perf_get_qtimer_count() - _th0;
            pending_hvx = 1;
            if (!has_next) break;
        }
        if (!err) {
            if (pending_hvx) {
                pending_hvx = 0;
                const uint64_t _tw0 = HAP_perf_get_qtimer_count();
                hmx_wait_hvx_workers();
                apx_prof[15] += HAP_perf_get_qtimer_count() - _tw0;
            }
            if (pending_hmx) {
                pending_hmx = 0;
                const uint64_t _tm0 = HAP_perf_get_qtimer_count();
                if (apx_hmx_wait()) err = -6;
                apx_prof[16] += HAP_perf_get_qtimer_count() - _tm0;
            }
            if (!err) {
                const uint64_t _tf0 = HAP_perf_get_qtimer_count();
                if (apx_hmx_w8a8_submit(act_in, wbuf[last_i & 1u], bias_vtcm,
                                        prev_out, &gu.base, prev_pair0, prev_np))
                    err = -7;
                else if (apx_hmx_wait())
                    err = -8;
                apx_prof[17] += HAP_perf_get_qtimer_count() - _tf0;
            }
        }
        if (err) {
            if (pending_hmx) (void)apx_hmx_wait();
            if (pending_hvx) hmx_wait_hvx_workers();
            return err;
        }
        apx_prof[3] += HAP_perf_get_qtimer_count() - _w8m0;

        /* Overlap dma0 of next g_down's gate behind the ~3ms SwiGLU epilogue! */
        if (g_down + 1u < n_grp) {
            const unsigned next_off = (g_down + 1u) * npairs;
            const uint8_t *next_gate = gate + (size_t)next_off * pair_src_stride;
            const uint8_t *next_meta = gate_meta_base ? (gate_meta_base + (size_t)next_off * APX_W8A8_META_PAIR_BYTES) : NULL;
            pref_np = (npairs > 6u && chunk > 3u) ? 3u : (npairs < chunk ? npairs : chunk);
            if (!apx_hmx_dma_start(cbuf[0], next_gate, pref_np * pair_src_stride)) {
                hvx_l2fetch_meta(next_meta, 0u, pref_np, 1u);
                dma_prefetched = 1;
            }
        }

        const uint64_t _w8g0 = HAP_perf_get_qtimer_count();
        pool_job.kind = JOB_HMX_W8A8_GU_SWIGLU;
        pool_job.out = out;
        pool_job.out_stride = out_stride;
        pool_job.actv = tile_vtcm;
        pool_job.w8gu = &gu;
        pool_job.w8_write_fp32 = write_fp32;
        pool_job.gkh = g_down;
        pool_wake_shared_range(0u);
        apx_hmx_w8a8_gu_swiglu_pack_range(out, out_stride, write_fp32, tile_vtcm,
                                          &gu, 0u, lanes, g_down);
        __asm__ volatile("syncht" ::: "memory");
        hmx_wait_hvx_workers();
        apx_prof[8] += HAP_perf_get_qtimer_count() - _w8g0;
    }
    apx_prof[11] += 2u;

    if (handoff) {
        w8_cache_x = out;
        w8_cache_cols = 6144u;
        w8_cache_tokens = tokens;
        w8_cache_x_stride = out_stride;
        w8_cache_act_off = gu.act_down_off;
        w8_cache_da_off = gu.da_down_off;
        w8_cache_valid = 1;
    }
    return 0;
}

static void tile_linear_rows_batch(float *out, const float *x,
                                   const uint8_t *weights, unsigned cols,
                                   unsigned rows, unsigned type, unsigned tokens,
                                   unsigned x_stride, unsigned out_stride,
                                   int skip_hmx, unsigned layout) {
    if (!tokens) return;
    if (tokens == 1) {
        tile_linear_rows(out, x, weights, cols, rows, type, layout);
        return;
    }
    if (!skip_hmx && hmx_w8a8_try_linear(out, x, weights, cols, rows, type, tokens,
                                         x_stride, out_stride, 0, layout) == 0)
        return;
    if (layout == 4u && !skip_hmx &&
        hmx_try_linear(out, x, weights, cols, rows, type, tokens,
                       x_stride, out_stride, HMX_STORE_F32) == 0)
        return;
    const size_t ab = apx_tile_act_bytes(cols);
    if (!ab) {
        if (!broken) broken = -1;
        return;
    }
    size_t max_tokens = tile_vtcm_capacity() / ab;
    if (max_tokens > 32u) max_tokens = 32u;
    if (!max_tokens) {
        if (!broken) broken = -1;
        return;
    }
    if ((size_t)tokens <= max_tokens) {
        if (tile_prepare_act(x, cols, tokens, x_stride, layout)) {
            if (!broken) broken = -1;
            return;
        }
        tile_dispatch(out, weights, cols, rows, type, tokens, out_stride, layout);
        return;
    }
    tile_cache_valid = 0;
    for (unsigned t0 = 0; t0 < tokens; t0 += (unsigned)max_tokens) {
        const unsigned cnt = (tokens - t0) < (unsigned)max_tokens
                                 ? (tokens - t0)
                                 : (unsigned)max_tokens;
        tile_pack_parallel(x + (size_t)t0 * x_stride, cols, tile_vtcm, ab, cnt,
                           x_stride, layout);
        tile_dispatch(out + (size_t)t0 * out_stride, weights, cols, rows, type,
                      cnt, out_stride, layout);
        if (broken) break;
    }
}

void apx_hvx_linear_rows(float *out, const float *x, const uint8_t *weights,
                         unsigned cols, unsigned rows, unsigned type, unsigned layout) {
    if (layout == 4 || layout == 5) {
        tile_linear_rows(out, x, weights, cols, rows, type, layout);
        return;
    }
    tile_cache_valid = 0;
    hmx_cache_valid = 0;
    if (layout == 2 || layout == 3) {
        if (!(pack_cache_valid && pack_cache_x == x && pack_cache_cols == cols)) {
            apx_q8_pack(x, cols, q8_pack_buf);
            pack_cache_x = x;
            pack_cache_cols = cols;
            pack_cache_valid = 1;
        }
    } else {
        pack_cache_valid = 0;
    }
    for (unsigned i = 1; i < lanes; ++i) {
        struct worker *w = &workers[i - 1];
        w->err = 0;
        w->job = (struct job){.kind=JOB_LINEAR, .out=out, .x=x, .weights=weights,
                              .cols=cols, .first=row_boundary(rows, i),
                              .end=row_boundary(rows, i + 1), .type=type,
                              .tokens=1, .x_stride=0, .out_stride=0, .layout=layout,
                              .pack=q8_pack_buf};
        pool_wake_worker(w);
    }
    if (layout==2)
        apx_linear_q8_hdr(out, q8_pack_buf, weights, cols, 0, row_boundary(rows, 1));
    else if (layout==3)
        apx_linear_q8_c1(out, q8_pack_buf, weights, cols, 0, row_boundary(rows, 1));
    else if (layout)
        apx_linear_c1(out, x, weights, cols, 0, row_boundary(rows, 1), type);
    else
        apx_linear(out, x, weights, cols, 0, row_boundary(rows, 1), type);
    for (unsigned i = 1; i < lanes; ++i) pool_wait_worker(&workers[i - 1]);
}

void apx_hvx_linear_rows_batch(float *out, const float *x, const uint8_t *weights,
                               unsigned cols, unsigned rows, unsigned type,
                               unsigned tokens, unsigned x_stride, unsigned out_stride,
                               unsigned layout) {
    if (layout == 4 || layout == 5) {
        tile_linear_rows_batch(out, x, weights, cols, rows, type, tokens, x_stride,
                               out_stride, 0, layout);
        return;
    }
    if (tokens > 32u) {
        // Non-tile layouts keep their 32-token batch contract.
        for (unsigned t0 = 0; t0 < tokens; t0 += 32u) {
            const unsigned cnt = tokens - t0 < 32u ? tokens - t0 : 32u;
            apx_hvx_linear_rows_batch(out + (size_t)t0 * out_stride,
                                      x + (size_t)t0 * x_stride, weights, cols,
                                      rows, type, cnt, x_stride, out_stride, layout);
            if (broken) break;
        }
        return;
    }
    tile_cache_valid = 0;
    pack_cache_valid = 0;
    hmx_cache_valid = 0;
    const int q4k_packed = layout != 2 && type == APX_Q4_K && tokens > 1 &&
                           tokens <= 32 && cols > 0 && cols <= 6144u &&
                           (cols & 255u) == 0;
    if (layout==2) {
        const unsigned nb = cols / 256;
        for (unsigned t = 0; t < tokens && (size_t)t * nb < 32u * 8u; ++t)
            apx_q8_pack(x + (size_t)t * x_stride, cols, q8_pack_buf + (size_t)t * nb);
    } else if (layout==3 && tokens==1) {
        apx_q8_pack(x, cols, q8_pack_buf);
    } else if (q4k_packed) {
        apx_q4k_pack_batch(x, cols, tokens, x_stride);
    }
    for (unsigned i = 1; i < lanes; ++i) {
        struct worker *w = &workers[i - 1];
        w->err = 0;
        w->job = (struct job){.kind=JOB_LINEAR, .out=out, .x=x, .weights=weights,
                              .cols=cols, .first=row_boundary(rows, i),
                              .end=row_boundary(rows, i + 1), .type=type,
                              .tokens=tokens, .x_stride=x_stride, .out_stride=out_stride,
                              .layout=layout, .prepacked=(unsigned)q4k_packed,
                              .pack=q8_pack_buf};
        pool_wake_worker(w);
    }
    if (layout==2)
        apx_linear_q8_hdr_batch(out, q8_pack_buf, weights, cols, 0, row_boundary(rows, 1),
                                tokens, x_stride, out_stride);
    else if (layout==3 && tokens==1)
        apx_linear_q8_c1(out, q8_pack_buf, weights, cols, 0, row_boundary(rows, 1));
    else if (q4k_packed)
        apx_linear_batch_q4k_packed(out, weights, cols, 0, row_boundary(rows, 1),
                                    tokens, out_stride, layout);
    else if (layout)
        apx_linear_c1_batch(out, x, weights, cols, 0, row_boundary(rows, 1), type,
                            tokens, x_stride, out_stride);
    else
        apx_linear_batch(out, x, weights, cols, 0, row_boundary(rows, 1), type,
                         tokens, x_stride, out_stride);
    for (unsigned i = 1; i < lanes; ++i) pool_wait_worker(&workers[i - 1]);
}

void apx_hvx_swiglu_batch(float *gate, const float *up, unsigned n,
                          unsigned tokens, unsigned stride) {
    for (unsigned i = 1; i < lanes; ++i) {
        struct worker *w = &workers[i - 1];
        w->job = (struct job){.kind=JOB_SWIGLU_BATCH, .out=gate, .x=up, .d=n,
                              .tokens=tokens, .x_stride=stride, .out_stride=stride};
        pool_wake_worker(w);
    }
    apx_swiglu_lane_batch(gate, up, n, tokens, stride, 0, lanes);
    for (unsigned i = 1; i < lanes; ++i) pool_wait_worker(&workers[i - 1]);
}

static int hmx_gqa_flash_decode_try(float *out, const float *q, const uint16_t *k,
                                    const uint16_t *v, unsigned hq, unsigned hk,
                                    unsigned d, unsigned visible);

void apx_hvx_gqa_decode(float *out, const float *q, const uint16_t *k, const uint16_t *v,
                        unsigned hq, unsigned hk, unsigned d, unsigned visible) {
    if (visible > 512u && hmx_gqa_flash_decode_try(out, q, k, v, hq, hk, d, visible))
        return;
    for (unsigned i = 1; i < lanes; ++i) {
        struct worker *w = &workers[i - 1];
        w->job = (struct job){.kind=JOB_GQA_DECODE, .out=out, .x=q, .k=k, .v=v,
                              .hq=hq, .hk=hk, .d=d, .visible=visible};
        pool_wake_worker(w);
    }
    d3_gqa_lane_decode(out, q, k, v, gqa_scratch[0], hq, hk, d, visible, 0, lanes);
    __asm__ volatile("syncht" ::: "memory");
    for (unsigned i = 1; i < lanes; ++i) pool_wait_worker(&workers[i - 1]);
    d3_gqa_split_merge(out, hq, hk, d, visible, lanes);
}

void apx_hvx_rms_batch(float *out, const float *x, const float *w, unsigned n,
                       float eps, unsigned tokens, unsigned x_stride,
                       unsigned out_stride) {
    for (unsigned i = 1; i < lanes; ++i) {
        struct worker *wk = &workers[i - 1];
        wk->job = (struct job){.kind=JOB_RMS_BATCH, .out=out, .x=x, .w=w,
                               .d=n, .eps=eps, .tokens=tokens,
                               .x_stride=x_stride, .out_stride=out_stride};
        pool_wake_worker(wk);
    }
    for (unsigned t = 0; t < tokens; t += lanes)
        apx_rms(out + (size_t)t * out_stride, x + (size_t)t * x_stride, w, n, eps);
    for (unsigned i = 1; i < lanes; ++i) pool_wait_worker(&workers[i - 1]);
}

void apx_hvx_add_batch(float *dst, const float *src, unsigned n,
                       unsigned tokens, unsigned stride) {
    for (unsigned i = 1; i < lanes; ++i) {
        struct worker *wk = &workers[i - 1];
        wk->job = (struct job){.kind=JOB_ADD_BATCH, .out=dst, .x=src, .d=n,
                               .tokens=tokens, .x_stride=stride, .out_stride=stride};
        pool_wake_worker(wk);
    }
    apx_add_lane_batch(dst, src, n, tokens, stride, 0, lanes);
    for (unsigned i = 1; i < lanes; ++i) pool_wait_worker(&workers[i - 1]);
}

void apx_hvx_gather_batch(float *out, const uint8_t *weights, unsigned cols,
                          unsigned type, const uint32_t *ids, unsigned tokens,
                          unsigned out_stride) {
    const size_t rb = apx_row_bytes(type, cols);
    for (unsigned i = 1; i < lanes; ++i) {
        struct worker *wk = &workers[i - 1];
        wk->job = (struct job){.kind=JOB_GATHER_BATCH, .out=out, .weights=weights,
                               .cols=cols, .type=type, .ids=ids, .tokens=tokens,
                               .out_stride=out_stride};
        pool_wake_worker(wk);
    }
    for (unsigned t = 0; t < tokens; t += lanes)
        apx_row_f32(out + (size_t)t * out_stride,
                    weights + (size_t)ids[t] * rb, cols, type);
    for (unsigned i = 1; i < lanes; ++i) pool_wait_worker(&workers[i - 1]);
}

void apx_hvx_rope_batch(float *q, float *k, const float *v, const float *cos,
                        const float *sin, unsigned tokens, unsigned pos0,
                        unsigned qh, unsigned kh, unsigned d, unsigned head_half,
                        uint16_t *kc, uint16_t *vc, unsigned kv,
                        unsigned q_stride, unsigned k_stride, unsigned v_stride,
                        int write_k) {
    for (unsigned i = 1; i < lanes; ++i) {
        struct worker *wk = &workers[i - 1];
        wk->job = (struct job){.kind=JOB_ROPE_BATCH, .q=q, .kb=k, .vb=v,
                               .cos=cos, .sin=sin, .tokens=tokens, .pos0=pos0,
                               .qh=qh, .kh=kh, .d=d, .head_half=head_half,
                               .kc=kc, .vc=vc, .kv=kv,
                               .q_stride=q_stride, .k_stride=k_stride,
                               .v_stride=v_stride, .w8_write_fp32=write_k};
        pool_wake_worker(wk);
    }
    apx_rope_lane_batch(q, k, v, cos, sin, tokens, pos0, qh, kh, d, head_half,
                        kc, vc, kv, q_stride, k_stride, v_stride, 0, lanes, write_k);
    for (unsigned i = 1; i < lanes; ++i) pool_wait_worker(&workers[i - 1]);
}

int apx_hvx_argmax_f32(const float *x, unsigned n, uint32_t *out_idx) {
    if (!x || !n || !out_idx) return 1;
    if (lanes <= 1u || n < 1024u) {
        float val = 0.0f;
        return apx_argmax_f32_range(x, 0u, n, out_idx, &val);
    }
    const unsigned chunk = (((n + lanes - 1u) / lanes) + 31u) & ~31u;
    unsigned active = 0u;
    for (unsigned i = 1u; i < lanes; ++i) {
        const unsigned s = i * chunk;
        if (s >= n) break;
        const unsigned e = (s + chunk < n) ? (s + chunk) : n;
        struct worker *wk = &workers[i - 1u];
        wk->job = (struct job){.kind = JOB_ARGMAX, .x = x, .first = s, .end = e};
        pool_wake_worker(wk);
        active = i;
    }
    const unsigned e0 = (chunk < n) ? chunk : n;
    argmax_rc[0] = apx_argmax_f32_range(x, 0u, e0, &argmax_idx[0], &argmax_val[0]);
    for (unsigned i = 1u; i <= active; ++i) pool_wait_worker(&workers[i - 1u]);
    int rc = argmax_rc[0];
    for (unsigned i = 1u; i <= active; ++i)
        if (argmax_rc[i]) rc = argmax_rc[i];
    if (rc) return rc;
    uint32_t best_i = argmax_idx[0];
    float best_v = argmax_val[0];
    for (unsigned i = 1u; i <= active; ++i) {
        if (argmax_val[i] > best_v ||
            (argmax_val[i] == best_v && argmax_idx[i] < best_i)) {
            best_v = argmax_val[i];
            best_i = argmax_idx[i];
        }
    }
    *out_idx = best_i;
    return 0;
}


static int hmg_join(void) {
    int ok = 1;
    for (unsigned i = 1; i < lanes; ++i) {
        pool_wait_worker(&workers[i - 1]);
        const int werr = workers[i - 1].err;
        if (werr) {
            if (!broken) broken = werr;
            ok = 0;
        }
    }
    return ok;
}

static int hmx_gqa_try(float *out, const float *q, const uint16_t *k,
                       const uint16_t *v, unsigned hq, unsigned hk, unsigned d,
                       unsigned pos0, unsigned tokens, unsigned x_stride,
                       unsigned out_stride, struct r16_stage *stage) {
    hmx_handoff_valid = 0;
    if (!hmx_gqa_enabled || !hmx_enabled || hmx_unavailable) return 0;
    struct apx_hmx_gqa_plan gp;
    if (apx_hmx_gqa_plan(hq, hk, d, pos0, tokens, x_stride, out_stride,
                         tile_vtcm_bytes, lanes, &gp))
        return 0;
    if (stage && pos0==64u) gp.sm_off=stage->soft_hi;
    if (!apx_hmx_worker_started()) {
        if (apx_hmx_worker_start(tile_vtcm)) {
            hmx_unavailable = 1;
            return 0;
        }
    }
    uint8_t *vt = tile_vtcm;
    const unsigned tp = gp.prep_units;
    for (unsigned i = 1; i < lanes; ++i) {
        struct worker *w = &workers[i - 1];
        w->err = 0;
        w->job = (struct job){.kind = JOB_HMX_GQA_PREP, .x = q, .k = k, .v = v,
                              .actv = vt, .gplan = &gp,
                              .first = hmx_lane_unit(tp, i),
                              .end = hmx_lane_unit(tp, i + 1)};
        pool_wake_worker(w);
    }
    apx_hmx_gqa_prep_range(vt, &gp, q, k, v, 0, hmx_lane_unit(tp, 1));
    __asm__ volatile("syncht" ::: "memory");
    if (!hmg_join()) return 0;
    apx_hmx_write_bias(vt);
    __asm__ volatile("syncht" ::: "memory");
    for (unsigned kh = 0; kh < hk; kh++) {
        for (unsigned half = 0; half < gp.nh; half++) {
            /* First half of a 64-token block starting at 0 only covers rows
             * whose visible prefix is <=32: softmax zeroes those rows and OUT
             * publishes none of them (stage copy for half 0 is also a no-op).
             * OLD below is their sole writer, so this HMX wave is dead. */
            if (pos0 == 0u && tokens == 64u && half == 0u) continue;
            const uint8_t *qa = vt + gp.q_off +
                (size_t)(kh * gp.nh + half) * gp.group * 8192u;
            const uint8_t *kw = vt + gp.k_off + (size_t)kh * gp.nblk * 4u * 2048u;
            const uint8_t *vw = vt + gp.v_off + (size_t)kh * 4u * gp.nblk * 2048u;
            uint8_t *sp = vt + gp.sp_off;
            uint8_t *ob = vt + gp.o_off;
            if (apx_hmx_submit(qa, kw, sp, 4u, 0u, gp.nblk, gp.group, 8192u,
                               gp.nblk * 2048u) ||
                apx_hmx_wait()) {
                hmx_unavailable = 1;
                return 0;
            }
            __asm__ volatile("syncht" ::: "memory");
            const unsigned ts = gp.soft_units;
            for (unsigned i = 1; i < lanes; ++i) {
                struct worker *w = &workers[i - 1];
                w->err = 0;
                w->job = (struct job){.kind = JOB_HMX_GQA_SOFT, .actv = vt,
                                      .gplan = &gp, .gkh = kh, .ghalf = half,
                                      .first = hmx_lane_unit(ts, i),
                                      .end = hmx_lane_unit(ts, i + 1)};
                pool_wake_worker(w);
            }
            apx_hmx_gqa_soft_range(vt, &gp, kh, half, 0, 0,
                                   hmx_lane_unit(ts, 1));
            __asm__ volatile("syncht" ::: "memory");
            if (!hmg_join()) return 0;
            if (apx_hmx_submit(sp, vw, ob, gp.nblk, 0u, 4u, gp.group,
                               gp.nblk * 2048u, 8192u) ||
                apx_hmx_wait()) {
                hmx_unavailable = 1;
                return 0;
            }
            __asm__ volatile("syncht" ::: "memory");
            const unsigned to = gp.out_units;
            for (unsigned i = 1; i < lanes; ++i) {
                struct worker *w = &workers[i - 1];
                w->err = 0;
                w->job = (struct job){.kind = JOB_HMX_GQA_OUT, .actv = vt,
                                      .gplan = &gp, .out = out, .gkh = kh,
                                      .ghalf = half, .tile_slot = stage,
                                      .first = hmx_lane_unit(to, i),
                                      .end = hmx_lane_unit(to, i + 1)};
                pool_wake_worker(w);
            }
            if (stage)
                stage->flags[0] |= r16_stage_copy_range(ob, stage->act,
                    pos0/32u+half, kh, 0, hmx_lane_unit(to, 1));
            else
                apx_hmx_gqa_out_range(vt, &gp, out, kh, half, 0,
                                      hmx_lane_unit(to, 1));
            __asm__ volatile("syncht" ::: "memory");
            if (!hmg_join()) return 0;
        }
    }
    if (pos0 < 32u) {
        const unsigned tell = tokens * hk * gp.pairs;
        if (tell) {
            for (unsigned i = 1; i < lanes; ++i) {
                struct worker *w = &workers[i - 1];
                w->err = 0;
                w->job = (struct job){.kind = JOB_HMX_GQA_OLD, .out = out,
                                      .x = q, .k = k, .v = v, .hq = hq,
                                      .hk = hk, .pos0 = pos0, .tokens = tokens,
                                      .x_stride = x_stride,
                                      .out_stride = out_stride,
                                      .first = hmx_lane_unit(tell, i),
                                      .end = hmx_lane_unit(tell, i + 1)};
                pool_wake_worker(w);
            }
            apx_gqa_old_pair_lane(out, q, k, v, gqa_scratch[0], hq, hk, pos0,
                                  tokens, x_stride, out_stride, 0, lanes);
            __asm__ volatile("syncht" ::: "memory");
            if (!hmg_join()) return 0;
        }
    }
    return 1;
}

static int gqa_batch_fast_ok(const float *out, const float *q, const uint16_t *k,
                             const uint16_t *v, unsigned hq, unsigned hk, unsigned d,
                             unsigned pos0, unsigned tokens, unsigned x_stride,
                             unsigned out_stride, struct apx_gqa_batch_geom *g) {
    if (apx_gqa_batch_geom(hq, hk, d, pos0, tokens, g)) return 0;
    /* Single 32-position block: the padded block layout does about twice the
     * work of the per-token baseline for these short prompts. */
    if (g->nblk <= 1u) return 0;
    if (!tile_vtcm || ((uintptr_t)tile_vtcm & 127u)) return 0;
    if (g->bytes > (tile_vtcm_bytes & ~(size_t)127u)) return 0;
    if ((((uintptr_t)out | (uintptr_t)q) & 127u) ||
        (((uintptr_t)k | (uintptr_t)v) & 127u))
        return 0;
    if ((x_stride & 31u) || (out_stride & 31u)) return 0;
    if (x_stride < hq * d || out_stride < hq * d) return 0;
    return 1;
}

static int hmx_gqa_wide_try(float *out, const float *q, const uint16_t *k,
                            const uint16_t *v, unsigned hq, unsigned hk, unsigned d,
                            unsigned pos0, unsigned tokens, unsigned x_stride,
                            unsigned out_stride, int w8_handoff) {
    hmx_handoff_valid = 0;
    w8_q_vtcm_valid = 0;
    if (!hmx_gqa_enabled || !hmx_enabled || hmx_unavailable) return 0;
    if (!tile_vtcm || ((uintptr_t)tile_vtcm & 2047u)) return 0;
    if ((((uintptr_t)out | (uintptr_t)q | (uintptr_t)k | (uintptr_t)v) & 127u)) return 0;
    struct apx_hmx_gqa_plan gp;
    if (apx_hmx_gqa_wide_plan(hq, hk, d, pos0, tokens, x_stride, out_stride,
                              tile_vtcm_bytes, lanes, &gp))
        return 0;
    if (w8_handoff) {
        const unsigned n_rt = (tokens + 63u) >> 6u;
        const size_t need = (size_t)n_rt * 64u * 2048u + (size_t)n_rt * 64u * sizeof(float);
        if (hq != 16u || hk != 2u || d != 128u || !hmx_w8a8_enabled ||
            gp.o_off < need || (size_t)gp.lanes * gp.nblk * 256u < (size_t)n_rt * 64u * sizeof(float))
            return 0;
    }
    if (!apx_hmx_worker_started()) {
        if (apx_hmx_worker_start(tile_vtcm)) {
            hmx_unavailable = 1;
            return 0;
        }
    }
    uint8_t *vt = tile_vtcm;
    if (hk == 2u) {
        const unsigned tp_kh = 2u * gp.nblk + gp.group * gp.nh;
        const unsigned ts_kh = gp.nh * gp.group * 16u;
        /* 1. HVX prep(kh=0) + bias */
        for (unsigned i = 1; i < lanes; ++i) {
            struct worker *w = &workers[i - 1];
            w->err = 0;
            w->job = (struct job){.kind = JOB_HMX_GQA_PREP_KH, .x = q, .k = k, .v = v,
                                  .actv = vt, .gplan = &gp, .gkh = 0u,
                                  .first = hmx_lane_unit(tp_kh, i),
                                  .end = hmx_lane_unit(tp_kh, i + 1)};
            pool_wake_worker(w);
        }
        apx_hmx_gqa_prep_kh_range(vt, &gp, q, k, v, 0u, 0u, hmx_lane_unit(tp_kh, 1));
        apx_hmx_write_bias(vt);
        __asm__ volatile("syncht" ::: "memory");
        if (!hmg_join()) return 0;

        /* 2. HMX qk(kh=0) || HVX prep(kh=1) */
        if (apx_hmx_gqa_submit_qk_kh(vt, &gp, 0u)) { hmx_unavailable = 1; return 0; }
        for (unsigned i = 1; i < lanes; ++i) {
            struct worker *w = &workers[i - 1];
            w->err = 0;
            w->job = (struct job){.kind = JOB_HMX_GQA_PREP_KH, .x = q, .k = k, .v = v,
                                  .actv = vt, .gplan = &gp, .gkh = 1u,
                                  .first = hmx_lane_unit(tp_kh, i),
                                  .end = hmx_lane_unit(tp_kh, i + 1)};
            pool_wake_worker(w);
        }
        apx_hmx_gqa_prep_kh_range(vt, &gp, q, k, v, 1u, 0u, hmx_lane_unit(tp_kh, 1));
        __asm__ volatile("syncht" ::: "memory");
        {
            const int hj = hmg_join();
            const int hw = apx_hmx_wait();
            if (!hj || hw) { hmx_unavailable = 1; return 0; }
        }
        __asm__ volatile("syncht" ::: "memory");

        /* 3. HMX qk(kh=1) || HVX soft(kh=0) */
        if (apx_hmx_gqa_submit_qk_kh(vt, &gp, 1u)) { hmx_unavailable = 1; return 0; }
        for (unsigned i = 1; i < lanes; ++i) {
            struct worker *w = &workers[i - 1];
            w->err = 0;
            w->job = (struct job){.kind = JOB_HMX_GQA_SOFT_WIDE_KH, .actv = vt,
                                  .gplan = &gp, .gkh = 0u,
                                  .first = hmx_lane_unit(ts_kh, i),
                                  .end = hmx_lane_unit(ts_kh, i + 1)};
            pool_wake_worker(w);
        }
        apx_hmx_gqa_soft_wide_kh_range(vt, &gp, 0u, 0u, 0u, hmx_lane_unit(ts_kh, 1));
        __asm__ volatile("syncht" ::: "memory");
        {
            const int hj = hmg_join();
            const int hw = apx_hmx_wait();
            if (!hj || hw) { hmx_unavailable = 1; return 0; }
        }
        __asm__ volatile("syncht" ::: "memory");

        /* 4. HMX pv(kh=0) || HVX soft(kh=1) */
        if (apx_hmx_gqa_submit_pv_kh(vt, &gp, 0u)) { hmx_unavailable = 1; return 0; }
        for (unsigned i = 1; i < lanes; ++i) {
            struct worker *w = &workers[i - 1];
            w->err = 0;
            w->job = (struct job){.kind = JOB_HMX_GQA_SOFT_WIDE_KH, .actv = vt,
                                  .gplan = &gp, .gkh = 1u,
                                  .first = hmx_lane_unit(ts_kh, i),
                                  .end = hmx_lane_unit(ts_kh, i + 1)};
            pool_wake_worker(w);
        }
        apx_hmx_gqa_soft_wide_kh_range(vt, &gp, 1u, 0u, 0u, hmx_lane_unit(ts_kh, 1));
        __asm__ volatile("syncht" ::: "memory");
        {
            const int hj = hmg_join();
            const int hw = apx_hmx_wait();
            if (!hj || hw) { hmx_unavailable = 1; return 0; }
        }
        __asm__ volatile("syncht" ::: "memory");

        /* 5. HMX pv(kh=1) || HVX out(kh=0) or w8pack_pass1(kh=0) */
        if (apx_hmx_gqa_submit_pv_kh(vt, &gp, 1u)) { hmx_unavailable = 1; return 0; }
        if (w8_handoff) {
            for (unsigned i = 1; i < lanes; ++i) {
                struct worker *w = &workers[i - 1];
                w->err = 0;
                w->job = (struct job){.kind = JOB_HMX_GQA_W8PACK_KH0, .actv = vt,
                                      .gplan = &gp};
                pool_wake_worker(w);
            }
            apx_hmx_gqa_out_w8pack_kh0_range(vt, &gp, 0u, lanes);
        } else {
            for (unsigned i = 1; i < lanes; ++i) {
                struct worker *w = &workers[i - 1];
                w->err = 0;
                w->job = (struct job){.kind = JOB_HMX_GQA_OUT_WIDE_KH, .actv = vt,
                                      .gplan = &gp, .out = out, .gkh = 0u,
                                      .first = hmx_lane_unit(ts_kh, i),
                                      .end = hmx_lane_unit(ts_kh, i + 1)};
                pool_wake_worker(w);
            }
            apx_hmx_gqa_out_wide_kh_range(vt, &gp, out, 0u, 0u, hmx_lane_unit(ts_kh, 1));
        }
        __asm__ volatile("syncht" ::: "memory");
        {
            const int hj = hmg_join();
            const int hw = apx_hmx_wait();
            if (!hj || hw) { hmx_unavailable = 1; return 0; }
        }
        __asm__ volatile("syncht" ::: "memory");

        /* 6. HVX out(kh=1) or w8pack_pass1(kh=1)+pass2(kh=0,1) */
        if (w8_handoff) {
            for (unsigned i = 1; i < lanes; ++i) {
                struct worker *w = &workers[i - 1];
                w->err = 0;
                w->job = (struct job){.kind = JOB_HMX_GQA_W8PACK_KH1, .actv = vt,
                                      .gplan = &gp};
                pool_wake_worker(w);
            }
            apx_hmx_gqa_out_w8pack_kh1_range(vt, &gp, 0u, lanes);
        } else {
            for (unsigned i = 1; i < lanes; ++i) {
                struct worker *w = &workers[i - 1];
                w->err = 0;
                w->job = (struct job){.kind = JOB_HMX_GQA_OUT_WIDE_KH, .actv = vt,
                                      .gplan = &gp, .out = out, .gkh = 1u,
                                      .first = hmx_lane_unit(ts_kh, i),
                                      .end = hmx_lane_unit(ts_kh, i + 1)};
                pool_wake_worker(w);
            }
            apx_hmx_gqa_out_wide_kh_range(vt, &gp, out, 1u, 0u, hmx_lane_unit(ts_kh, 1));
        }
        __asm__ volatile("syncht" ::: "memory");
        if (!hmg_join()) return 0;
        if (w8_handoff) {
            const unsigned n_rt = (tokens + 63u) >> 6u;
            w8_cache_x = out;
            w8_cache_cols = 2048u;
            w8_cache_tokens = tokens;
            w8_cache_x_stride = out_stride;
            w8_cache_act_off = 0u;
            w8_cache_da_off = n_rt * 64u * 2048u;
            w8_cache_valid = 1;
        }
        return 1;
    }
    const unsigned tp = gp.prep_units;
    for (unsigned i = 1; i < lanes; ++i) {
        struct worker *w = &workers[i - 1];
        w->err = 0;
        w->job = (struct job){.kind = JOB_HMX_GQA_PREP, .x = q, .k = k, .v = v,
                              .actv = vt, .gplan = &gp,
                              .first = hmx_lane_unit(tp, i),
                              .end = hmx_lane_unit(tp, i + 1)};
        pool_wake_worker(w);
    }
    apx_hmx_gqa_prep_range(vt, &gp, q, k, v, 0, hmx_lane_unit(tp, 1));
    apx_hmx_write_bias(vt);
    __asm__ volatile("syncht" ::: "memory");
    if (!hmg_join()) return 0;
    if (apx_hmx_gqa_submit_qk_all(vt, &gp) || apx_hmx_wait()) {
        hmx_unavailable = 1;
        return 0;
    }
    __asm__ volatile("syncht" ::: "memory");
    const unsigned ts = gp.soft_units;
    for (unsigned i = 1; i < lanes; ++i) {
        struct worker *w = &workers[i - 1];
        w->err = 0;
        w->job = (struct job){.kind = JOB_HMX_GQA_SOFT_WIDE, .actv = vt,
                              .gplan = &gp,
                              .first = hmx_lane_unit(ts, i),
                              .end = hmx_lane_unit(ts, i + 1)};
        pool_wake_worker(w);
    }
    apx_hmx_gqa_soft_wide_range(vt, &gp, 0u, 0u, hmx_lane_unit(ts, 1));
    __asm__ volatile("syncht" ::: "memory");
    if (!hmg_join()) return 0;
    if (apx_hmx_gqa_submit_pv_all(vt, &gp) || apx_hmx_wait()) {
        hmx_unavailable = 1;
        return 0;
    }
    __asm__ volatile("syncht" ::: "memory");
    const unsigned to = gp.out_units;
    for (unsigned i = 1; i < lanes; ++i) {
        struct worker *w = &workers[i - 1];
        w->err = 0;
        w->job = (struct job){.kind = JOB_HMX_GQA_OUT_WIDE, .actv = vt,
                              .gplan = &gp, .out = out,
                              .first = hmx_lane_unit(to, i),
                              .end = hmx_lane_unit(to, i + 1)};
        pool_wake_worker(w);
    }
    apx_hmx_gqa_out_wide_range(vt, &gp, out, 0u, hmx_lane_unit(to, 1));
    __asm__ volatile("syncht" ::: "memory");
    if (!hmg_join()) return 0;
    return 1;
}

static inline void flash_fill_block_wave(struct apx_hmx_flash_wave *w,
                                         const struct apx_hmx_flash_plan *fp,
                                         unsigned gw, unsigned n_sub, unsigned na_full) {
    const unsigned b = gw / na_full;
    const unsigned wi = gw - b * na_full;
    const unsigned kh = (wi >= n_sub) ? 1u : 0u;
    const unsigned si = (wi >= n_sub) ? (wi - n_sub) : wi;
    const unsigned h0 = si * fp->sub_nh;
    const unsigned nh_w = (fp->nh - h0 < fp->sub_nh) ? (fp->nh - h0) : fp->sub_nh;
    const unsigned k0 = b * fp->b_kv;
    const unsigned klen = (fp->maxvis - k0 < fp->b_kv) ? (fp->maxvis - k0) : fp->b_kv;
    *w = (struct apx_hmx_flash_wave){
        .kh = kh, .h0 = h0, .nh_w = nh_w, .buf = gw & 1u,
        .wave_nblk = (klen + 31u) >> 5u, .k0 = k0, .klen = klen,
        .o_off = fp->o_off[gw & 1u],
    };
}

static int flash_run_prep_k(uint8_t *vt, const struct apx_hmx_flash_plan *fp,
                            unsigned raw_idx, unsigned klen, unsigned kh_sel) {
    const unsigned k_nblk = (klen + 31u) >> 5u;
    const unsigned tkv = (kh_sel < 2u) ? k_nblk : (2u * k_nblk);
    pool_job = (struct job){.kind = JOB_HMX_FLASH_PREP_K, .actv = vt,
                            .fplan = fp, .fraw_idx = raw_idx,
                            .visible = klen, .gkh = kh_sel};
    pool_wake_shared_range(tkv);
    apx_hmx_flash_prep_k_range(vt, fp, raw_idx, klen, kh_sel, 0u, pool_lane0_end(tkv));
    __asm__ volatile("syncht" ::: "memory");
    return hmg_join();
}

static int flash_run_prep_v(uint8_t *vt, const struct apx_hmx_flash_plan *fp,
                            unsigned raw_idx, unsigned klen, unsigned kh_sel) {
    const unsigned k_nblk = (klen + 31u) >> 5u;
    const unsigned tkv = (kh_sel < 2u) ? k_nblk : (2u * k_nblk);
    pool_job = (struct job){.kind = JOB_HMX_FLASH_PREP_V, .actv = vt,
                            .fplan = fp, .fraw_idx = raw_idx,
                            .visible = klen, .gkh = kh_sel};
    pool_wake_shared_range(tkv);
    apx_hmx_flash_prep_v_range(vt, fp, raw_idx, klen, kh_sel, 0u, pool_lane0_end(tkv));
    __asm__ volatile("syncht" ::: "memory");
    return hmg_join();
}

static int flash_run_soft(uint8_t *vt, const struct apx_hmx_flash_plan *fp,
                          const struct apx_hmx_flash_wave *fw) {
    const unsigned ts = fw->nh_w * 128u;
    pool_job = (struct job){.kind = JOB_HMX_FLASH_SOFT, .actv = vt,
                            .fplan = fp, .fwave = fw};
    pool_wake_shared_range(ts);
    apx_hmx_flash_soft_range(vt, fp, fw, 0u, 0u, pool_lane0_end(ts));
    __asm__ volatile("syncht" ::: "memory");
    return hmg_join();
}

static int flash_run_oacc(uint8_t *vt, const struct apx_hmx_flash_plan *fp,
                          const struct apx_hmx_flash_wave *fw) {
    const unsigned to = fw->nh_w * 128u;
    pool_job = (struct job){.kind = JOB_HMX_FLASH_OACC, .actv = vt,
                            .fplan = fp, .fwave = fw};
    pool_wake_shared_range(to);
    apx_hmx_flash_oacc_range(vt, fp, fw, 0u, pool_lane0_end(to));
    __asm__ volatile("syncht" ::: "memory");
    return hmg_join();
}

static int flash_run_oacc_soft(uint8_t *vt, const struct apx_hmx_flash_plan *fp,
                               const struct apx_hmx_flash_wave *fw_oacc,
                               const struct apx_hmx_flash_wave *fw_soft) {
    if (fw_oacc->nh_w != fw_soft->nh_w) {
        if (!flash_run_oacc(vt, fp, fw_oacc)) return 0;
        return flash_run_soft(vt, fp, fw_soft);
    }
    const unsigned t = fw_oacc->nh_w * 128u;
    const unsigned e0 = pool_lane0_end(t);
    pool_job = (struct job){.kind = JOB_HMX_FLASH_OACC_SOFT, .actv = vt,
                            .fplan = fp, .fwave = fw_oacc, .fwave2 = fw_soft};
    pool_wake_shared_range(t);
    apx_hmx_flash_oacc_range(vt, fp, fw_oacc, 0u, e0);
    apx_hmx_flash_soft_range(vt, fp, fw_soft, 0u, 0u, e0);
    __asm__ volatile("syncht" ::: "memory");
    return hmg_join();
}

static int hmx_gqa_flash_try(float *out, const float *q, const uint16_t *k,
                             const uint16_t *v, unsigned hq, unsigned hk,
                             unsigned d, unsigned pos0, unsigned tokens,
                             unsigned x_stride, unsigned out_stride,
                             int w8_handoff, int q_prepacked, size_t q_kh_stride) {
    hmx_handoff_valid = 0;
    if (!hmx_gqa_enabled || !hmx_enabled || hmx_unavailable) return 0;
    if (hq != 16u || hk != 2u || d != 128u || tokens < 2u || tokens > 512u) return 0;
    if (!tile_vtcm || ((uintptr_t)tile_vtcm & 2047u)) return 0;
    if ((((uintptr_t)out | (uintptr_t)q | (uintptr_t)k | (uintptr_t)v) & 127u)) return 0;
    if (w8_handoff && !hmx_w8a8_enabled) return 0;
    struct apx_hmx_flash_plan fp;
    if (apx_hmx_flash_plan(hq, hk, d, pos0, tokens, x_stride, out_stride,
                           tile_vtcm_bytes, lanes, &fp))
        return 0;
    if (!apx_hmx_worker_started()) {
        if (apx_hmx_worker_start(tile_vtcm)) {
            hmx_unavailable = 1;
            return 0;
        }
    }
    uint8_t *vt = tile_vtcm;
    const unsigned b_kv = fp.b_kv;
    const unsigned maxvis = fp.maxvis;
    const unsigned n_blocks = (maxvis + b_kv - 1u) / b_kv;
    const unsigned klen0 = maxvis < b_kv ? maxvis : b_kv;

    const int q_in_vtcm = (q_prepacked && w8_q_vtcm_valid && w8_q_vtcm_key == q &&
                           w8_q_vtcm_tokens == tokens && fp.q_off == w8_q_vtcm_off);
    w8_q_vtcm_valid = 0;

    /* Stage 18: prep_q (+ chained UDMA b=0 launch) */
    uint64_t _ft0 = HAP_perf_get_qtimer_count();
    int dma_inflight = 0;
    if (!q_in_vtcm && q_prepacked) {
        const unsigned half_bytes = (unsigned)((size_t)fp.nh * 8u * 8192u);
        const size_t kh_off = q_kh_stride ? q_kh_stride : (size_t)half_bytes;
        if (apx_hmx_dma_start_pair(vt + fp.q_off, (const uint8_t *)q, half_bytes,
                                   vt + fp.q_off + half_bytes,
                                   (const uint8_t *)q + kh_off, half_bytes))
            return 0;
        apx_hmx_write_bias(vt);
        __asm__ volatile("syncht" ::: "memory");
        if (apx_hmx_dma_wait()) return 0;
        if (apx_hmx_dma_start_pair(vt + fp.raw_k_off[0], k, klen0 * 512u,
                                   vt + fp.raw_v_off[0], v, klen0 * 512u))
            return 0;
        dma_inflight = 1;
    } else {
        if (apx_hmx_dma_start_pair(vt + fp.raw_k_off[0], k, klen0 * 512u,
                                   vt + fp.raw_v_off[0], v, klen0 * 512u))
            return 0;
        dma_inflight = 1;
        if (q_in_vtcm) {
            apx_hmx_write_bias(vt);
            __asm__ volatile("syncht" ::: "memory");
        } else {
            const unsigned tq = 16u * fp.nh;
            pool_job = (struct job){.kind = JOB_HMX_FLASH_PREP_Q, .x = q, .actv = vt, .fplan = &fp};
            pool_wake_shared_range(tq);
            apx_hmx_flash_prep_q_range(vt, &fp, q, 0u, pool_lane0_end(tq));
            apx_hmx_write_bias(vt);
            __asm__ volatile("syncht" ::: "memory");
            if (!hmg_join()) {
                if (dma_inflight) (void)apx_hmx_dma_wait();
                return 0;
            }
        }
    }
    apx_prof[18] += HAP_perf_get_qtimer_count() - _ft0;

    unsigned b_start = 0u;
    const unsigned n_full = pos0 / b_kv;
    const unsigned sub_nh = fp.sub_nh;
    const unsigned n_sub = (fp.nh + sub_nh - 1u) / sub_nh;
    const unsigned na_full = 2u * n_sub;
    const unsigned b_ring_end = (n_full < n_blocks && pos0 + 32u > n_full * b_kv)
                                    ? (n_full + 1u) : n_full;
    if (b_ring_end >= 2u && n_sub >= 2u && (fp.nh % sub_nh) == 0u) {
        const unsigned total_ring_waves = b_ring_end * na_full;
        struct apx_hmx_flash_wave ring[4];
        flash_fill_block_wave(&ring[0], &fp, 0u, n_sub, na_full);
        flash_fill_block_wave(&ring[1], &fp, 1u, n_sub, na_full);
        flash_fill_block_wave(&ring[2], &fp, 2u, n_sub, na_full);

        /* Prologue b=0: dmwait(0) -> prep_k(0,2) -> QK(0)||prep_v(0,2) -> dma(1) -> QK(1)||SOFT(0) */
        _ft0 = HAP_perf_get_qtimer_count();
        if (dma_inflight) {
            const int derr = apx_hmx_dma_wait();
            dma_inflight = 0;
            if (derr) return 0;
        }
        apx_prof[19] += HAP_perf_get_qtimer_count() - _ft0;

        _ft0 = HAP_perf_get_qtimer_count();
        if (!flash_run_prep_k(vt, &fp, 0u, b_kv, 2u)) return 0;
        apx_prof[20] += HAP_perf_get_qtimer_count() - _ft0;

        _ft0 = HAP_perf_get_qtimer_count();
        if (apx_hmx_flash_submit_qk(vt, &fp, &ring[0])) {
            hmx_unavailable = 1;
            return 0;
        }
        {
            const int hj = flash_run_prep_v(vt, &fp, 0u, b_kv, 2u);
            const int hw = apx_hmx_wait();
            if (!hj || hw) { hmx_unavailable = 1; return 0; }
        }
        __asm__ volatile("syncht" ::: "memory");
        apx_prof[21] += HAP_perf_get_qtimer_count() - _ft0;

        const unsigned klen1 = (maxvis - b_kv < b_kv) ? (maxvis - b_kv) : b_kv;
        if (apx_hmx_dma_start_pair(vt + fp.raw_k_off[0],
                                   (const uint8_t *)k + (size_t)b_kv * 512u,
                                   klen1 * 512u,
                                   vt + fp.raw_v_off[0],
                                   (const uint8_t *)v + (size_t)b_kv * 512u,
                                   klen1 * 512u))
            return 0;
        dma_inflight = 1;

        _ft0 = HAP_perf_get_qtimer_count();
        if (apx_hmx_flash_submit_qk(vt, &fp, &ring[1])) {
            hmx_unavailable = 1;
            if (dma_inflight) (void)apx_hmx_dma_wait();
            return 0;
        }
        {
            const int hj = flash_run_soft(vt, &fp, &ring[0]);
            const int hw = apx_hmx_wait();
            if (!hj || hw) {
                hmx_unavailable = 1;
                if (dma_inflight) (void)apx_hmx_dma_wait();
                return 0;
            }
        }
        __asm__ volatile("syncht" ::: "memory");
        apx_prof[22] += HAP_perf_get_qtimer_count() - _ft0;

        /* Continuous across-block ring steady state:
         * HMX PV(gw)+QK(gw+2) || HVX OACC(gw-1)+SOFT(gw+1) + half-slice prep(b+1). */
        for (unsigned gw = 0u; gw + 1u < total_ring_waves; ++gw) {
            const unsigned b = gw / na_full;
            const unsigned wi = gw - b * na_full;
            const struct apx_hmx_flash_wave *fw_qk = NULL;
            if (gw + 2u < total_ring_waves) {
                flash_fill_block_wave(&ring[(gw + 2u) & 3u], &fp, gw + 2u, n_sub, na_full);
                fw_qk = &ring[(gw + 2u) & 3u];
            }
            _ft0 = HAP_perf_get_qtimer_count();
            if (apx_hmx_flash_submit_pv_qk(vt, &fp, &ring[gw & 3u], fw_qk)) {
                hmx_unavailable = 1;
                if (dma_inflight) (void)apx_hmx_dma_wait();
                return 0;
            }
            int hj;
            if (gw == 0u)
                hj = flash_run_soft(vt, &fp, &ring[1]);
            else
                hj = flash_run_oacc_soft(vt, &fp, &ring[(gw - 1u) & 3u], &ring[(gw + 1u) & 3u]);
            if (!hj) {
                (void)apx_hmx_wait();
                if (dma_inflight) (void)apx_hmx_dma_wait();
                return 0;
            }
            /* Overlap next block's half-slice K/V prep behind in-flight HMX work. */
            if (b >= 1u && wi == 0u) {
                const unsigned bk0 = b * b_kv;
                const unsigned klen_b = (maxvis - bk0 < b_kv) ? (maxvis - bk0) : b_kv;
                if (!flash_run_prep_v(vt, &fp, 0u, klen_b, 1u)) {
                    (void)apx_hmx_wait();
                    if (dma_inflight) (void)apx_hmx_dma_wait();
                    return 0;
                }
                if (b + 1u < n_blocks) {
                    const unsigned nk0 = (b + 1u) * b_kv;
                    const unsigned nklen = (maxvis - nk0 < b_kv) ? (maxvis - nk0) : b_kv;
                    if (apx_hmx_dma_start_pair(vt + fp.raw_k_off[0],
                                               (const uint8_t *)k + (size_t)nk0 * 512u,
                                               nklen * 512u,
                                               vt + fp.raw_v_off[0],
                                               (const uint8_t *)v + (size_t)nk0 * 512u,
                                               nklen * 512u)) {
                        (void)apx_hmx_wait();
                        return 0;
                    }
                    dma_inflight = 1;
                }
            }
            if (b + 1u < b_ring_end) {
                const unsigned nk0 = (b + 1u) * b_kv;
                const unsigned nklen = (maxvis - nk0 < b_kv) ? (maxvis - nk0) : b_kv;
                if (wi == n_sub - 1u) {
                    if (dma_inflight) {
                        const int derr = apx_hmx_dma_wait();
                        dma_inflight = 0;
                        if (derr) { (void)apx_hmx_wait(); return 0; }
                    }
                    if (!flash_run_prep_k(vt, &fp, 0u, nklen, 0u)) {
                        (void)apx_hmx_wait();
                        return 0;
                    }
                }
                if (wi == n_sub) {
                    if (!flash_run_prep_v(vt, &fp, 0u, nklen, 0u)) {
                        (void)apx_hmx_wait();
                        if (dma_inflight) (void)apx_hmx_dma_wait();
                        return 0;
                    }
                }
                if (wi == na_full - 2u) {
                    if (!flash_run_prep_k(vt, &fp, 0u, nklen, 1u)) {
                        (void)apx_hmx_wait();
                        if (dma_inflight) (void)apx_hmx_dma_wait();
                        return 0;
                    }
                }
            }
            if (apx_hmx_wait()) {
                hmx_unavailable = 1;
                if (dma_inflight) (void)apx_hmx_dma_wait();
                return 0;
            }
            __asm__ volatile("syncht" ::: "memory");
            apx_prof[22] += HAP_perf_get_qtimer_count() - _ft0;
        }

        /* Drain last wave: HMX PV(last) || HVX OACC(last-1), then HVX OACC(last). */
        const unsigned last = total_ring_waves - 1u;
        _ft0 = HAP_perf_get_qtimer_count();
        if (apx_hmx_flash_submit_pv(vt, &fp, &ring[last & 3u])) {
            hmx_unavailable = 1;
            if (dma_inflight) (void)apx_hmx_dma_wait();
            return 0;
        }
        {
            const int hj = flash_run_oacc(vt, &fp, &ring[(last - 1u) & 3u]);
            const int hw = apx_hmx_wait();
            if (!hj || hw) {
                hmx_unavailable = 1;
                if (dma_inflight) (void)apx_hmx_dma_wait();
                return 0;
            }
        }
        __asm__ volatile("syncht" ::: "memory");
        if (!flash_run_oacc(vt, &fp, &ring[last & 3u])) {
            if (dma_inflight) (void)apx_hmx_dma_wait();
            return 0;
        }
        apx_prof[23] += HAP_perf_get_qtimer_count() - _ft0;
        b_start = b_ring_end;
    }

    for (unsigned b = b_start; b < n_blocks; ++b) {
        const unsigned k0 = b * b_kv;
        const unsigned klen = (maxvis - k0 < b_kv) ? (maxvis - k0) : b_kv;
        const unsigned k_nblk = (klen + 31u) >> 5u;
        const unsigned tkv = 2u * k_nblk;

        /* Stage 19: dmwait(b) for single-buffered raw_k[0]/raw_v[0] */
        _ft0 = HAP_perf_get_qtimer_count();
        if (dma_inflight) {
            const int derr = apx_hmx_dma_wait();
            dma_inflight = 0;
            if (derr) return 0;
        }
        apx_prof[19] += HAP_perf_get_qtimer_count() - _ft0;

        /* Collect causally active (kh, sub_half) waves for this KV block. */
        struct apx_hmx_flash_wave waves[16];
        unsigned na = 0u;
        for (unsigned kh = 0; kh < 2u; ++kh) {
            for (unsigned h0 = 0; h0 < fp.nh; h0 += fp.sub_nh) {
                const unsigned nh_w = (fp.nh - h0 < fp.sub_nh)
                                          ? (fp.nh - h0)
                                          : fp.sub_nh;
                unsigned vis_end = pos0 + (h0 + nh_w) * 32u;
                if (vis_end > maxvis) vis_end = maxvis;
                if (vis_end <= k0) continue;
                const unsigned vis_in = (vis_end - k0 < klen) ? (vis_end - k0) : klen;
                waves[na] = (struct apx_hmx_flash_wave){
                    .kh = kh, .h0 = h0, .nh_w = nh_w, .buf = na & 1u,
                    .wave_nblk = (vis_in + 31u) >> 5u, .k0 = k0, .klen = klen,
                    .o_off = fp.o_off[na & 1u],
                };
                ++na;
            }
        }
        if (!na) {
            if (b + 1u < n_blocks) {
                const unsigned nk0 = (b + 1u) * b_kv;
                const unsigned nklen = (maxvis - nk0 < b_kv) ? (maxvis - nk0) : b_kv;
                if (apx_hmx_dma_start_pair(vt + fp.raw_k_off[0],
                                           (const uint8_t *)k + (size_t)nk0 * 512u,
                                           nklen * 512u,
                                           vt + fp.raw_v_off[0],
                                           (const uint8_t *)v + (size_t)nk0 * 512u,
                                           nklen * 512u))
                    return 0;
                dma_inflight = 1;
            }
            continue;
        }

        /* Stage 20: HVX prep_k(0) */
        _ft0 = HAP_perf_get_qtimer_count();
        (void)tkv;
        if (!flash_run_prep_k(vt, &fp, 0u, klen, 2u)) {
            if (dma_inflight) (void)apx_hmx_dma_wait();
            return 0;
        }
        apx_prof[20] += HAP_perf_get_qtimer_count() - _ft0;

        /* Stage 21: HMX QK(0) || HVX prep_v(0) */
        _ft0 = HAP_perf_get_qtimer_count();
        if (apx_hmx_flash_submit_qk(vt, &fp, &waves[0])) {
            hmx_unavailable = 1;
            if (dma_inflight) (void)apx_hmx_dma_wait();
            return 0;
        }
        {
            const int hj = flash_run_prep_v(vt, &fp, 0u, klen, 2u);
            const int hw = apx_hmx_wait();
            if (!hj || hw) {
                hmx_unavailable = 1;
                if (dma_inflight) (void)apx_hmx_dma_wait();
                return 0;
            }
        }
        __asm__ volatile("syncht" ::: "memory");
        apx_prof[21] += HAP_perf_get_qtimer_count() - _ft0;

        /* raw_k[0] and raw_v[0] are now dead for block b: prefetch block b+1 */
        if (b + 1u < n_blocks) {
            const unsigned nk0 = (b + 1u) * b_kv;
            const unsigned nklen = (maxvis - nk0 < b_kv) ? (maxvis - nk0) : b_kv;
            if (apx_hmx_dma_start_pair(vt + fp.raw_k_off[0],
                                       (const uint8_t *)k + (size_t)nk0 * 512u,
                                       nklen * 512u,
                                       vt + fp.raw_v_off[0],
                                       (const uint8_t *)v + (size_t)nk0 * 512u,
                                       nklen * 512u))
                return 0;
            dma_inflight = 1;
        }

        if (na == 1u) {
            /* Stage 22: SOFT(0) -> PV(0) */
            _ft0 = HAP_perf_get_qtimer_count();
            if (!flash_run_soft(vt, &fp, &waves[0])) {
                if (dma_inflight) (void)apx_hmx_dma_wait();
                return 0;
            }
            if (apx_hmx_flash_submit_pv(vt, &fp, &waves[0]) || apx_hmx_wait()) {
                hmx_unavailable = 1;
                if (dma_inflight) (void)apx_hmx_dma_wait();
                return 0;
            }
            __asm__ volatile("syncht" ::: "memory");
            apx_prof[22] += HAP_perf_get_qtimer_count() - _ft0;

            /* Stage 23: OACC(0) */
            _ft0 = HAP_perf_get_qtimer_count();
            if (!flash_run_oacc(vt, &fp, &waves[0])) {
                if (dma_inflight) (void)apx_hmx_dma_wait();
                return 0;
            }
            apx_prof[23] += HAP_perf_get_qtimer_count() - _ft0;
        } else {
            /* Stage 22 (pre): QK(1) || SOFT(0) */
            _ft0 = HAP_perf_get_qtimer_count();
            if (apx_hmx_flash_submit_qk(vt, &fp, &waves[1])) {
                hmx_unavailable = 1;
                if (dma_inflight) (void)apx_hmx_dma_wait();
                return 0;
            }
            {
                const int hj = flash_run_soft(vt, &fp, &waves[0]);
                const int hw = apx_hmx_wait();
                if (!hj || hw) {
                    hmx_unavailable = 1;
                    if (dma_inflight) (void)apx_hmx_dma_wait();
                    return 0;
                }
            }
            __asm__ volatile("syncht" ::: "memory");
            apx_prof[22] += HAP_perf_get_qtimer_count() - _ft0;

            for (unsigned wi = 0; wi + 1u < na; ++wi) {
                _ft0 = HAP_perf_get_qtimer_count();
                const struct apx_hmx_flash_wave *fw_qk =
                    (wi + 2u < na) ? &waves[wi + 2u] : NULL;
                if (apx_hmx_flash_submit_pv_qk(vt, &fp, &waves[wi], fw_qk)) {
                    hmx_unavailable = 1;
                    if (dma_inflight) (void)apx_hmx_dma_wait();
                    return 0;
                }
                int hj;
                if (wi > 0u)
                    hj = flash_run_oacc_soft(vt, &fp, &waves[wi - 1u], &waves[wi + 1u]);
                else
                    hj = flash_run_soft(vt, &fp, &waves[wi + 1u]);
                const int hw = apx_hmx_wait();
                if (!hj || hw) {
                    hmx_unavailable = 1;
                    if (dma_inflight) (void)apx_hmx_dma_wait();
                    return 0;
                }
                __asm__ volatile("syncht" ::: "memory");
                apx_prof[22] += HAP_perf_get_qtimer_count() - _ft0;
            }

            /* Epilogue: HMX PV(na-1) || HVX OACC(na-2), then HVX OACC(na-1). */
            _ft0 = HAP_perf_get_qtimer_count();
            if (apx_hmx_flash_submit_pv(vt, &fp, &waves[na - 1u])) {
                hmx_unavailable = 1;
                if (dma_inflight) (void)apx_hmx_dma_wait();
                return 0;
            }
            {
                const int hj = flash_run_oacc(vt, &fp, &waves[na - 2u]);
                const int hw = apx_hmx_wait();
                if (!hj || hw) {
                    hmx_unavailable = 1;
                    if (dma_inflight) (void)apx_hmx_dma_wait();
                    return 0;
                }
            }
            __asm__ volatile("syncht" ::: "memory");

            if (!flash_run_oacc(vt, &fp, &waves[na - 1u])) {
                if (dma_inflight) (void)apx_hmx_dma_wait();
                return 0;
            }
            apx_prof[23] += HAP_perf_get_qtimer_count() - _ft0;
        }
    }
    if (dma_inflight && apx_hmx_dma_wait()) return 0;

    /* Epilogue (added to stage 18: prep_q + epilogue) */
    _ft0 = HAP_perf_get_qtimer_count();
    if (w8_handoff == 2) {
        uint8_t *act_dst = (uint8_t *)out;
        float *da_dst = (float *)((uint8_t *)out + 524288u);
        for (unsigned i = 1; i < lanes; ++i) {
            struct worker *w = &workers[i - 1];
            w->err = 0;
            w->job = (struct job){.kind = JOB_HMX_FLASH_DEC_OACC, .actv = vt,
                                  .fplan = &fp, .w8_dst = act_dst,
                                  .w8_dw = da_dst, .tokens = tokens};
            pool_wake_worker(w);
        }
        apx_hmx_flash_out_w8pack_range(vt, &fp, act_dst, da_dst, tokens, 0u, lanes);
        __asm__ volatile("syncht" ::: "memory");
        if (!hmg_join()) return 0;
        hvx_flush_dcache(out, 524288u + 1024u);
    } else if (w8_handoff == 3) {
        const size_t act_all_bytes = (size_t)((256u + tokens + 63u) >> 6u) * 64u * 2048u;
        uint8_t *act_dst = vt + 524288u;
        float *da_dst = (float *)(vt + act_all_bytes) + 256u;
        if (apx_hmx_dma_start_pair(vt, (const uint8_t *)out, 524288u,
                                   vt + act_all_bytes, (const uint8_t *)out + 524288u, 1024u))
            return 0;
        for (unsigned i = 1; i < lanes; ++i) {
            struct worker *w = &workers[i - 1];
            w->err = 0;
            w->job = (struct job){.kind = JOB_HMX_FLASH_DEC_OACC, .actv = vt,
                                  .fplan = &fp, .w8_dst = act_dst,
                                  .w8_dw = da_dst, .tokens = tokens};
            pool_wake_worker(w);
        }
        apx_hmx_flash_out_w8pack_range(vt, &fp, act_dst, da_dst, tokens, 0u, lanes);
        __asm__ volatile("syncht" ::: "memory");
        const int hj = hmg_join();
        const uint32_t derr = apx_hmx_dma_wait();
        if (!hj || derr) return 0;
        w8_cache_x = out;
        w8_cache_cols = 2048u;
        w8_cache_tokens = 256u + tokens;
        w8_cache_x_stride = out_stride;
        w8_cache_act_off = 0u;
        w8_cache_da_off = (unsigned)act_all_bytes;
        w8_cache_valid = 1;
    } else if (w8_handoff) {
        const unsigned n_rt = (tokens + 63u) >> 6u;
        uint8_t *act_dst = vt;
        float *da_dst = (float *)(vt + (size_t)n_rt * 64u * 2048u);
        for (unsigned i = 1; i < lanes; ++i) {
            struct worker *w = &workers[i - 1];
            w->err = 0;
            w->job = (struct job){.kind = JOB_HMX_FLASH_DEC_OACC, .actv = vt,
                                  .fplan = &fp, .w8_dst = act_dst,
                                  .w8_dw = da_dst, .tokens = tokens};
            pool_wake_worker(w);
        }
        apx_hmx_flash_out_w8pack_range(vt, &fp, act_dst, da_dst, tokens, 0u, lanes);
        __asm__ volatile("syncht" ::: "memory");
        if (!hmg_join()) return 0;
        w8_cache_x = out;
        w8_cache_cols = 2048u;
        w8_cache_tokens = tokens;
        w8_cache_x_stride = out_stride;
        w8_cache_act_off = 0u;
        w8_cache_da_off = n_rt * 64u * 2048u;
        w8_cache_valid = 1;
    } else {
        const unsigned tout = 2u * fp.nh * 128u;
        for (unsigned i = 1; i < lanes; ++i) {
            struct worker *w = &workers[i - 1];
            w->err = 0;
            w->job = (struct job){.kind = JOB_HMX_FLASH_OUT, .actv = vt,
                                  .fplan = &fp, .out = out,
                                  .first = hmx_lane_unit(tout, i),
                                  .end = hmx_lane_unit(tout, i + 1)};
            pool_wake_worker(w);
        }
        apx_hmx_flash_out_range(vt, &fp, out, 0u, hmx_lane_unit(tout, 1));
        __asm__ volatile("syncht" ::: "memory");
        if (!hmg_join()) return 0;
    }
    apx_prof[18] += HAP_perf_get_qtimer_count() - _ft0;
    return 1;
}

static int hmx_gqa_flash_decode_try(float *out, const float *q, const uint16_t *k,
                                    const uint16_t *v, unsigned hq, unsigned hk,
                                    unsigned d, unsigned visible) {
    if (!hmx_gqa_enabled || !hmx_enabled || hmx_unavailable) return 0;
    if (!tile_vtcm || ((uintptr_t)tile_vtcm & 2047u)) return 0;
    if ((((uintptr_t)out | (uintptr_t)q | (uintptr_t)k | (uintptr_t)v) & 127u)) return 0;
    struct apx_hmx_flash_plan fp;
    if (apx_hmx_flash_decode_plan(hq, hk, d, visible, tile_vtcm_bytes, lanes, &fp))
        return 0;
    pack_cache_valid = 0;
    tile_cache_valid = 0;
    w8_q_vtcm_valid = 0;
    hmx_cache_valid = 0;
    w8_cache_valid = 0;
    hmx_handoff_valid = 0;
    if (!apx_hmx_worker_started()) {
        if (apx_hmx_worker_start(tile_vtcm)) {
            hmx_unavailable = 1;
            return 0;
        }
    }
    uint8_t *vt = tile_vtcm;
    const unsigned b_kv = fp.b_kv;
    const unsigned n_blocks = (visible + b_kv - 1u) / b_kv;
    const unsigned klen0 = visible < b_kv ? visible : b_kv;
    int dma_inflight = 0;
    if (apx_hmx_dma_start_pair(vt + fp.raw_k_off[0], k, klen0 * 512u,
                               vt + fp.raw_v_off[0], v, klen0 * 512u))
        return 0;
    dma_inflight = 1;
    apx_hmx_flash_dec_prep_q(vt, &fp, q);
    memset(vt + fp.l_off, 0, fp.ml_bytes);
    apx_hmx_write_bias(vt);
    __asm__ volatile("syncht" ::: "memory");

    for (unsigned b = 0; b < n_blocks; ++b) {
        const unsigned cur = b & 1u;
        const unsigned k0 = b * b_kv;
        const unsigned klen = (visible - k0 < b_kv) ? (visible - k0) : b_kv;
        const unsigned k_nblk = (klen + 31u) >> 5u;
        const unsigned tkv = 2u * k_nblk;

        if (dma_inflight) {
            const int derr = apx_hmx_dma_wait();
            dma_inflight = 0;
            if (derr) return 0;
        }
        /* Prefetch NEXT block (K+V chained!) while HVX/HMX run current block! */
        if (b + 1u < n_blocks) {
            const unsigned nk0 = (b + 1u) * b_kv;
            const unsigned nklen = (visible - nk0 < b_kv) ? (visible - nk0) : b_kv;
            if (apx_hmx_dma_start_pair(vt + fp.raw_k_off[cur ^ 1u],
                                       (const uint8_t *)k + (size_t)nk0 * 512u,
                                       nklen * 512u,
                                       vt + fp.raw_v_off[cur ^ 1u],
                                       (const uint8_t *)v + (size_t)nk0 * 512u,
                                       nklen * 512u))
                return 0;
            dma_inflight = 1;
        }

        (void)tkv;
        if (!flash_run_prep_k(vt, &fp, cur, klen, 2u)) {
            if (dma_inflight) (void)apx_hmx_dma_wait();
            return 0;
        }

        if (apx_hmx_flash_dec_submit_qk(vt, &fp, k_nblk)) {
            hmx_unavailable = 1;
            if (dma_inflight) (void)apx_hmx_dma_wait();
            return 0;
        }
        {
            const int hj = flash_run_prep_v(vt, &fp, cur, klen, 2u);
            const int hw = apx_hmx_wait();
            if (!hj || hw) {
                hmx_unavailable = 1;
                if (dma_inflight) (void)apx_hmx_dma_wait();
                return 0;
            }
        }
        __asm__ volatile("syncht" ::: "memory");

        for (unsigned i = 1; i < lanes; ++i) {
            struct worker *w = &workers[i - 1];
            w->err = 0;
            w->job = (struct job){.kind = JOB_HMX_FLASH_DEC_SOFT, .actv = vt,
                                  .fplan = &fp, .visible = klen,
                                  .first = hmx_lane_unit(8u, i),
                                  .end = hmx_lane_unit(8u, i + 1)};
            pool_wake_worker(w);
        }
        apx_hmx_flash_dec_soft_range(vt, &fp, klen, 0u, 0u, hmx_lane_unit(8u, 1));
        __asm__ volatile("syncht" ::: "memory");
        if (!hmg_join()) {
            if (dma_inflight) (void)apx_hmx_dma_wait();
            return 0;
        }

        if (apx_hmx_flash_dec_submit_pv(vt, &fp, k_nblk) || apx_hmx_wait()) {
            hmx_unavailable = 1;
            if (dma_inflight) (void)apx_hmx_dma_wait();
            return 0;
        }
        __asm__ volatile("syncht" ::: "memory");

        pool_job = (struct job){.kind = JOB_HMX_FLASH_DEC_OACC_PAR, .actv = vt, .fplan = &fp};
        pool_wake_shared_range(8u);
        apx_hmx_flash_dec_oacc_range(vt, &fp, 0u, pool_lane0_end(8u));
        __asm__ volatile("syncht" ::: "memory");
        if (!hmg_join()) {
            if (dma_inflight) (void)apx_hmx_dma_wait();
            return 0;
        }
    }
    if (dma_inflight && apx_hmx_dma_wait()) return 0;
    apx_hmx_flash_dec_out(vt, &fp, out);
    __asm__ volatile("syncht" ::: "memory");
    return 1;
}

int apx_hmx_gqa_wide_w8pack_ex(float *out, const float *q, const uint16_t *k,
                               const uint16_t *v, unsigned hq, unsigned hk,
                               unsigned d, unsigned pos0, unsigned tokens,
                               unsigned x_stride, unsigned out_stride,
                               int q_prepacked) {
    pack_cache_valid = 0;
    tile_cache_valid = 0;
    hmx_cache_valid = 0;
    w8_cache_valid = 0;
    if (tokens >= 258u && pos0 + tokens > 4096u &&
        hq == 16u && hk == 2u && d == 128u && hmx_w8a8_enabled) {
        if (q_prepacked) {
            if (hmx_gqa_flash_try(out, q, k, v, hq, hk, d, pos0, 256u,
                                  x_stride, out_stride, 2, 1, 0u) &&
                hmx_gqa_flash_try(out, q, k, v, hq, hk, d, pos0 + 256u, tokens - 256u,
                                  x_stride, out_stride, 3, 1, 0u))
                return 0;
        } else {
            if (hmx_gqa_flash_try(out, q, k, v, hq, hk, d, pos0, 256u,
                                  x_stride, out_stride, 2, 0, 0u) &&
                hmx_gqa_flash_try(out, q + (size_t)256u * x_stride,
                                  k, v, hq, hk, d, pos0 + 256u, tokens - 256u,
                                  x_stride, out_stride, 3, 0, 0u))
                return 0;
        }
    }
    if ((pos0 + tokens > 512u || tokens > 256u) && hq == 16u && hk == 2u && d == 128u && hmx_w8a8_enabled) {
        if (hmx_gqa_flash_try(out, q, k, v, hq, hk, d, pos0, tokens,
                              x_stride, out_stride, 1, q_prepacked, 0u))
            return 0;
    }
    w8_q_vtcm_valid = 0;
    return q_prepacked ? -1 : (hmx_gqa_wide_try(out, q, k, v, hq, hk, d, pos0, tokens,
                                                x_stride, out_stride, 1) ? 0 : -1);
}

int apx_hmx_gqa_wide_w8pack(float *out, const float *q, const uint16_t *k,
                            const uint16_t *v, unsigned hq, unsigned hk,
                            unsigned d, unsigned pos0, unsigned tokens,
                            unsigned x_stride, unsigned out_stride) {
    return apx_hmx_gqa_wide_w8pack_ex(out, q, k, v, hq, hk, d, pos0, tokens,
                                      x_stride, out_stride, 0);
}

static void gqa_batch_impl(float *out, const float *q, const uint16_t *k, const uint16_t *v,
                           unsigned hq, unsigned hk, unsigned d, unsigned pos0,
                           unsigned tokens, unsigned x_stride, unsigned out_stride,
                           int skip_hmx) {
    if (!skip_hmx && tokens >= 2u && tokens <= 512u) {
        pack_cache_valid = 0;
        tile_cache_valid = 0;
        hmx_cache_valid = 0;
        w8_cache_valid = 0;
        if ((pos0 + tokens > 512u || tokens > 256u) && hq == 16u && hk == 2u && d == 128u) {
            if (hmx_gqa_flash_try(out, q, k, v, hq, hk, d, pos0, tokens, x_stride, out_stride, 0, 0, 0u))
                return;
        } else if (hmx_gqa_wide_try(out, q, k, v, hq, hk, d, pos0, tokens, x_stride, out_stride, 0)) {
            return;
        }
    }
    if (tokens > 64u) {
        for (unsigned q0 = 0; q0 < tokens; q0 += 64u) {
            const unsigned qn = tokens - q0 > 64u ? 64u : tokens - q0;
            gqa_batch_impl(out + (size_t)q0 * out_stride, q + (size_t)q0 * x_stride,
                           k, v, hq, hk, d, pos0 + q0, qn, x_stride, out_stride, skip_hmx);
        }
        return;
    }
    struct apx_gqa_batch_geom g;
    if (gqa_batch_fast_ok(out, q, k, v, hq, hk, d, pos0, tokens, x_stride,
                          out_stride, &g)) {
        uint8_t *vt = tile_vtcm;
        pack_cache_valid = 0;
        tile_cache_valid = 0;
        hmx_cache_valid = 0;
        w8_cache_valid = 0;
        if (!skip_hmx && hmx_gqa_try(out, q, k, v, hq, hk, d, pos0, tokens,
                                     x_stride, out_stride, NULL))
            return;
        for (unsigned i = 1; i < lanes; ++i) {
            struct worker *w = &workers[i - 1];
            w->err = 0;
            w->job = (struct job){.kind = JOB_GQA_PREP, .x = q, .k = k, .v = v,
                                  .hq = hq, .hk = hk, .d = d, .pos0 = pos0,
                                  .tokens = tokens, .x_stride = x_stride,
                                  .actv = vt, .first = i, .end = lanes};
            pool_wake_worker(w);
        }
        apx_gqa_batch_prep_lane(vt, q, k, v, hq, hk, d, pos0, tokens, x_stride,
                                0, lanes);
        __asm__ volatile("syncht" ::: "memory");
        for (unsigned i = 1; i < lanes; ++i) {
            pool_wait_worker(&workers[i - 1]);
            const int werr = workers[i - 1].err;
            if (werr && !broken) broken = werr;
        }
        for (unsigned i = 1; i < lanes; ++i) {
            struct worker *w = &workers[i - 1];
            w->err = 0;
            w->job = (struct job){.kind = JOB_GQA_COMP, .out = out, .x = q, .k = k,
                                  .v = v, .actv = vt,
                                  .hq = hq, .hk = hk, .d = d, .pos0 = pos0,
                                  .tokens = tokens, .x_stride = x_stride,
                                  .out_stride = out_stride,
                                  .first = i, .end = lanes};
            pool_wake_worker(w);
        }
        apx_gqa_batch_comp_lane(vt, out, gqa_scratch[0], q, k, v, hq, hk, d, pos0,
                                tokens, x_stride, out_stride, 0, lanes);
        for (unsigned i = 1; i < lanes; ++i) {
            pool_wait_worker(&workers[i - 1]);
            const int werr = workers[i - 1].err;
            if (werr && !broken) broken = werr;
        }
        return;
    }
    for (unsigned i = 1; i < lanes; ++i) {
        struct worker *w = &workers[i - 1];
        w->job = (struct job){.kind=JOB_GQA_BATCH, .out=out, .x=q, .k=k, .v=v,
                              .hq=hq, .hk=hk, .d=d, .pos0=pos0, .tokens=tokens,
                              .x_stride=x_stride, .out_stride=out_stride};
        pool_wake_worker(w);
    }
    apx_gqa_lane_batch(out, q, k, v, gqa_scratch[0], hq, hk, d, pos0, tokens,
                       x_stride, out_stride, 0, lanes);
    for (unsigned i = 1; i < lanes; ++i) pool_wait_worker(&workers[i - 1]);
}

void apx_hvx_gqa_batch(float *out, const float *q, const uint16_t *k, const uint16_t *v,
                       unsigned hq, unsigned hk, unsigned d, unsigned pos0,
                       unsigned tokens, unsigned x_stride, unsigned out_stride) {
    gqa_batch_impl(out,q,k,v,hq,hk,d,pos0,tokens,x_stride,out_stride,0);
}

/* Raw copies are published block-by-block only after hmx_gqa_try joins
 * every worker and HMX wave. Never retry a failed HMX attempt after commit. */
static void r16_restore_blocks(float *attn, unsigned stride,
                               const struct r16_stage *s, unsigned complete) {
    for (unsigned h=1u;h<2u*complete;++h)
        r16_stage_restore_range(attn,stride,s->act,h,0,1024u);
    __asm__ volatile("syncht" ::: "memory");
}

/* 0: unchanged graph must execute both. 1: both are complete.
 * 2: GQA is complete/materialized, graph must execute ordinary O. */
int apx_hvx_gqa_o_128(float *attn, const float *q, const uint16_t *k,
                      const uint16_t *v, float *out, const uint8_t *weights,
                      unsigned stride) {
    if (lanes!=6u || broken || !hmx_enabled || !hmx_gqa_enabled ||
        hmx_unavailable || !tile_vtcm || tile_vtcm_bytes!=(8u<<20) ||
        stride!=2048u || !weights || !attn || !out || !q || !k || !v ||
        (((uintptr_t)tile_vtcm|(uintptr_t)weights|(uintptr_t)out)&127u))
        return 0;

    struct apx_hmx_plan o;
    if (apx_hmx_plan(2048u,2048u,APX_Q4_K,tile_vtcm_bytes,128u,&o) ||
        o.halves!=4u || o.act_half_bytes!=131072u || o.out_bytes!=524288u)
        return 0;
    const uint64_t a0=o.out_off, a1=a0+o.out_bytes;
    if ((uint64_t)o.act_off+(uint64_t)o.halves*o.act_half_bytes!=a0 ||
        o.wbuf_off[0]!=a1 || a1>tile_vtcm_bytes ||
        (o.act_off&2047u) || (a0&2047u))
        return 0;
    struct r16_stage s={.act=tile_vtcm+(size_t)a0,.soft_hi=(unsigned)a1};
    const unsigned gap=64u*stride;
    for (unsigned w=0;w<2u;++w) {
        struct apx_gqa_batch_geom g;
        struct apx_hmx_gqa_plan p;
        if (!gqa_batch_fast_ok(attn+w*gap,q+w*gap,k,v,16,2,128,w*64u,64,
                               stride,stride,&g) ||
            apx_hmx_gqa_plan(16,2,128,w*64u,64,stride,stride,
                             tile_vtcm_bytes,lanes,&p) ||
            p.nh!=2u || p.group!=8u || p.out_units!=512u ||
            (uint64_t)p.o_off+65536u!=p.sm_off || p.sm_off>a0)
            return 0;
        const uint64_t sm=(uint64_t)p.lanes*p.nblk*256u;
        if ((!w && (uint64_t)p.sm_off+sm>a0) || (w && a1+sm>tile_vtcm_bytes))
            return 0;
    }
    apx_hvx_pool_pack_reset();
    for (unsigned w=0;w<2u;++w) {
        float *d=attn+w*gap;
        const float *x=q+w*gap;
        if (!hmx_gqa_try(d,x,k,v,16,2,128,w*64u,64,stride,stride,&s)) {
            r16_restore_blocks(attn,stride,&s,w);
            gqa_batch_impl(d,x,k,v,16,2,128,w*64u,64,stride,stride,1);
            if (!w)
                gqa_batch_impl(attn+gap,q+gap,k,v,16,2,128,64,64,stride,stride,0);
            return 2;
        }
    }
    unsigned special=0;
    for (unsigned l=0;l<lanes;++l) special|=s.flags[l];
    if (special) {
        r16_restore_blocks(attn,stride,&s,2);
        return 2;
    }
    o.out_off=o.act_off;
    o.act_off=(unsigned)a0;
    struct apx_hmx_plan first=o;
    first.halves=1u;
    hmx_pack_parallel(attn,2048u,128u,stride,&first); /* pack OLD half only */
    apx_hmx_write_bias(tile_vtcm);
    __asm__ volatile("syncht" ::: "memory");
    if (hmx_pipe_exec(weights,&o,tile_vtcm+o.out_off,NULL,NULL)) {
        r16_restore_blocks(attn,stride,&s,2);
        /* Original O would now take the tile fallback once, not retry HMX. */
        tile_linear_rows_batch(out,attn,weights,2048u,2048u,APX_Q4_K,128u,
                               stride,stride,1,4u);
    } else {
        hmx_out_parallel(out,stride,128u,&o,HMX_STORE_F32,NULL,0);
    }
    return 1;
}
