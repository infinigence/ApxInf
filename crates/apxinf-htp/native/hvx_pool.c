#define APX_HVX 1
#include "graph.h"
#include "hvx_pool.h"
#include "hmx_prefill.h"
#include "gqa_decode_d3.h"
#include "platform.h"
#include <qurt_thread.h>
#include <qurt_sem.h>
#include <qurt_hvx.h>

#define WORKER_STACK (32u * 1024u)
#define ROW_ALIGNMENT 32u // 128-byte boundaries for F32 outputs

enum { JOB_LINEAR = 0, JOB_GQA_DECODE = 1, JOB_GQA_BATCH = 2, JOB_SWIGLU_BATCH = 3,
       JOB_TILE_PACK = 4, JOB_RMS_BATCH = 5, JOB_ADD_BATCH = 6,
       JOB_GATHER_BATCH = 7, JOB_ROPE_BATCH = 8,
       JOB_HMX_PACK = 9, JOB_HMX_DEQ = 10, JOB_HMX_OUT = 11,
       JOB_TILE_MULTI = 12, JOB_GQA_PREP = 13, JOB_GQA_COMP = 14,
       JOB_HMX_GQA_PREP = 15, JOB_HMX_GQA_SOFT = 16, JOB_HMX_GQA_OUT = 17,
       JOB_HMX_GQA_OLD = 18,
       JOB_HMX_UP_SWIGLU = 22, JOB_HMX_GATE_UP_SWIGLU = 23 };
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
    unsigned gkh, ghalf;
};
struct worker {
    qurt_thread_t tid;
    qurt_sem_t next, done;
    struct job job;
    int lock, stop, err;
};
static struct worker workers[APX_MAX_HVX_WORKERS - 1];
static _Alignas(128) uint8_t stacks[APX_MAX_HVX_WORKERS - 1][WORKER_STACK];
// Packed Q8 activations for the Q4_K header layout. Batch calls use up to 32
// tokens of at most 2048 columns (8 blocks each).
static _Alignas(128) struct apx_q8_block q8_pack_buf[32 * 8];
// Per-lane GQA score scratch: 2*ceil(visible/32)*32 floats for visible<=2048.
static _Alignas(128) float gqa_scratch[APX_MAX_HVX_WORKERS][4096];
static unsigned lanes = 1;
// Adjacent projections sharing one activation vector (q/k, gate/up) reuse the
// packed Q8 blocks until any other tape op runs or a batch overwrites them.
static const float *pack_cache_x;
static unsigned pack_cache_cols;
static int pack_cache_valid;
// Tile kernels keep broadcast activation packs in VTCM. Adjacent projections
// sharing one activation vector reuse them until any other tape op runs.
static const float *tile_cache_x;
static unsigned tile_cache_cols, tile_cache_tokens, tile_cache_x_stride;
static int tile_cache_valid;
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
static int hmx_unavailable;
static uint8_t *tile_vtcm;
static size_t tile_vtcm_bytes;
static struct apx_tile_spec tile_multi_specs[APX_TILE_MULTI_MAX];
static unsigned tile_multi_count;
static int tile_multi_lane(unsigned lane);
void apx_hvx_pool_pack_reset(void) {
    pack_cache_valid = 0;
    tile_cache_valid = 0;
    hmx_cache_valid = 0;
    hmx_handoff_valid = 0;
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
    w->lock = qurt_hvx_try_lock(QURT_HVX_MODE_128B);
    qurt_sem_up(&w->done);
    if (w->lock) {
        qurt_thread_exit(0); // No context was acquired to release.
        return;
    }
    for (;;) {
        qurt_sem_down(&w->next);
        if (w->stop) break;
        const struct job j = w->job;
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
            for (unsigned t = lane; t < j.tokens; t += lanes)
                apx_row_f32(j.out + (size_t)t * j.out_stride,
                            j.weights + (size_t)j.ids[t] * rb, j.cols, j.type);
        } else if (j.kind == JOB_ROPE_BATCH) {
            apx_rope_lane_batch(j.q, j.kb, j.vb, j.cos, j.sin, j.tokens,
                                j.pos0, j.qh, j.kh, j.d, j.head_half,
                                j.kc, j.vc, j.kv, j.q_stride, j.k_stride,
                                j.v_stride, lane, lanes);
        } else if (j.kind == JOB_TILE_MULTI) {
            w->err = tile_multi_lane(lane);
        } else if (j.kind == JOB_TILE_PACK) {
            const unsigned total = j.tokens * (j.cols / 32u);
            const unsigned u0 = (unsigned)(((uint64_t)total * lane) / lanes);
            const unsigned u1 = (unsigned)(((uint64_t)total * (lane + 1u)) / lanes);
            apx_tile_pack_vtcm_flat(j.x, j.cols, (void *)(uintptr_t)j.actv,
                                    (size_t)j.act_stride,
                                    j.tokens, j.x_stride, u0, u1);
        } else if (j.layout == 4) {
            if (j.tokens == 1)
                w->err = apx_tile_linear_vtcm(j.out, j.actv, j.weights, j.cols,
                                              j.type, j.first, j.end,
                                              j.tile_slot, j.lane);
            else
                w->err = apx_tile_linear_vtcm_batch(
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
        qurt_sem_up(&w->done);
    }
    qurt_thread_exit(qurt_hvx_unlock());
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

int apx_hvx_pool_end(void) {
    const int hrc = apx_hmx_worker_stop();
    if (hrc && !broken) broken = hrc;
    for (unsigned i = 0; i + 1 < lanes; ++i) {
        workers[i].stop = 1;
        qurt_sem_up(&workers[i].next);
    }
    for (unsigned i = 0; i + 1 < lanes; ++i) (void)reap(&workers[i]);
    lanes = 1;
    pack_cache_valid = 0;
    tile_cache_valid = 0;
    hmx_cache_valid = 0;
    hmx_handoff_valid = 0;
    hmx_unavailable = 0;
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
    hmx_handoff_valid = 0;
    if (requested == 1) {
        *active = 1;
        pack_cache_valid = 0;
        tile_cache_valid = 0;
        return 0;
    }
    const int priority = qurt_thread_get_priority(qurt_thread_get_id());
    for (unsigned i = 0; i + 1 < requested; ++i) {
        struct worker *w = &workers[i];
        w->stop = 0;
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
            if (reap(w)) return apx_hvx_pool_end();
            break;
        }
        ++lanes;
    }
    *active = lanes;
    pack_cache_valid = 0;
    tile_cache_valid = 0;
    hmx_cache_valid = 0;
    return 0;
}

static unsigned row_boundary(unsigned rows, unsigned lane) {
    return ROW_ALIGNMENT * ((rows / ROW_ALIGNMENT) * lane / lanes);
}

static void tile_pack_parallel(const float *x, unsigned cols, uint8_t *base,
                               size_t act_stride, unsigned tokens,
                               unsigned x_stride) {
    hmx_cache_valid = 0;
    const unsigned total = tokens * (cols / 32u);
    if (lanes <= 1) {
        apx_tile_pack_vtcm_flat(x, cols, base, act_stride, tokens, x_stride,
                                0, total);
        return;
    }
    for (unsigned i = 1; i < lanes; ++i) {
        struct worker *w = &workers[i - 1];
        w->err = 0;
        w->job = (struct job){
            .kind = JOB_TILE_PACK, .x = x, .cols = cols, .actv = base,
            .act_stride = (unsigned)act_stride, .tokens = tokens,
            .x_stride = x_stride};
        qurt_sem_up(&w->next);
    }
    const unsigned u1 = (unsigned)(((uint64_t)total) / lanes);
    apx_tile_pack_vtcm_flat(x, cols, base, act_stride, tokens, x_stride, 0, u1);
    for (unsigned i = 1; i < lanes; ++i) {
        qurt_sem_down(&workers[i - 1].done);
        const int werr = workers[i - 1].err;
        if (werr && !broken) broken = werr;
    }
}

static int tile_prepare_act(const float *x, unsigned cols, unsigned tokens,
                            unsigned x_stride) {
    const size_t ab = apx_tile_act_bytes(cols);
    if (!ab) return -1;
    if (tile_cache_valid && tile_cache_x == x && tile_cache_cols == cols &&
        tile_cache_tokens == tokens && tile_cache_x_stride == x_stride)
        return 0;
    if ((size_t)tokens * ab > tile_vtcm_capacity()) return 1;
    tile_pack_parallel(x, cols, tile_vtcm, ab, tokens, x_stride);
    tile_cache_x = x;
    tile_cache_cols = cols;
    tile_cache_tokens = tokens;
    tile_cache_x_stride = x_stride;
    tile_cache_valid = 1;
    return 0;
}

static void tile_dispatch(float *out, const uint8_t *weights, unsigned cols,
                          unsigned rows, unsigned type, unsigned tokens,
                          unsigned out_stride) {
    const unsigned ab = (unsigned)apx_tile_act_bytes(cols);
    for (unsigned i = 1; i < lanes; ++i) {
        struct worker *w = &workers[i - 1];
        w->err = 0;
        w->job = (struct job){
            .kind = JOB_LINEAR, .out = out, .weights = weights, .cols = cols,
            .first = row_boundary(rows, i), .end = row_boundary(rows, i + 1),
            .type = type, .tokens = tokens, .x_stride = 0,
            .out_stride = out_stride, .layout = 4, .actv = tile_vtcm,
            .act_stride = ab, .tile_slot = tile_lane_slot(i), .lane = i};
        qurt_sem_up(&w->next);
    }
    int rc;
    if (tokens == 1)
        rc = apx_tile_linear_vtcm(out, tile_vtcm, weights, cols, type, 0,
                                  row_boundary(rows, 1), tile_lane_slot(0), 0);
    else
        rc = apx_tile_linear_vtcm_batch(out, tile_vtcm, ab, weights, cols, type,
                                        0, row_boundary(rows, 1), tokens,
                                        out_stride, tile_lane_slot(0), 0);
    if (rc && !broken) broken = rc;
    for (unsigned i = 1; i < lanes; ++i) {
        qurt_sem_down(&workers[i - 1].done);
        const int werr = workers[i - 1].err;
        if (werr && !broken) broken = werr;
    }
}

static void tile_linear_rows(float *out, const float *x, const uint8_t *weights,
                             unsigned cols, unsigned rows, unsigned type) {
    const int rc = tile_prepare_act(x, cols, 1, 0);
    if (rc) {
        if (!broken) broken = -1;
        return;
    }
    tile_dispatch(out, weights, cols, rows, type, 1, 0);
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
        tb[s] = (unsigned)apx_tile_bytes(tile_multi_specs[s].type, cols);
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
    for (unsigned s = 0; s < count && !rc; ++s) {
        const unsigned s0 = seen, s1 = seen + tiles[s];
        seen = s1;
        const unsigned a = g0 > s0 ? g0 : s0;
        const unsigned b = g1 < s1 ? g1 : s1;
        if (a >= b) continue;
        const struct apx_tile_spec *sp = &tile_multi_specs[s];
        rc = apx_tile_linear_vtcm(sp->out, tile_vtcm, sp->weights, cols,
                                  sp->type, (a - s0) * APX_TILE_ROWS,
                                  (b - s0) * APX_TILE_ROWS,
                                  tile_lane_slot(lane), lane);
    }
    return rc;
}

__attribute__((visibility("hidden")))
void apx_hvx_linear_rows_tile_multi(const float *x,
                                    const struct apx_tile_spec *specs,
                                    unsigned count) {
    if (count < 1u || count > APX_TILE_MULTI_MAX || !specs) return;
    const unsigned cols = specs[0].cols;
    for (unsigned s = 1; s < count; ++s)
        if (specs[s].cols != cols) return;
    const int rc = tile_prepare_act(x, cols, 1, 0);
    if (rc) {
        if (!broken) broken = -1;
        return;
    }
    for (unsigned s = 0; s < count; ++s) tile_multi_specs[s] = specs[s];
    tile_multi_count = count;
    __asm__ volatile("" ::: "memory");
    for (unsigned i = 1; i < lanes; ++i) {
        struct worker *w = &workers[i - 1];
        w->err = 0;
        w->job = (struct job){.kind = JOB_TILE_MULTI, .lane = i};
        qurt_sem_up(&w->next);
    }
    int mrc = tile_multi_lane(0);
    if (mrc && !broken) broken = mrc;
    for (unsigned i = 1; i < lanes; ++i) {
        qurt_sem_down(&workers[i - 1].done);
        const int werr = workers[i - 1].err;
        if (werr && !broken) broken = werr;
    }
}

static unsigned hmx_lane_unit(unsigned total, unsigned lane) {
    return (unsigned)(((uint64_t)total * lane) / lanes);
}

static void hmx_wait_hvx_workers(void) {
    for (unsigned i = 1; i < lanes; ++i)
        qurt_sem_down(&workers[i - 1].done);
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
        qurt_sem_up(&w->next);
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
            qurt_sem_up(&w->next);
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
        qurt_sem_up(&w->next);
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
    if ((((uintptr_t)out | (uintptr_t)x | (uintptr_t)weights | (uintptr_t)tile_vtcm) & 127u) ||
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
                       unsigned tokens, unsigned stride) {
    return hmx_try_linear(gate, x, weights, 2048u, 6144u, APX_Q4_K,
                          tokens, stride, stride, HMX_UP_SWIGLU);
}

int apx_hmx_gate_up_swiglu(float *out, const float *x, const uint8_t *gate,
                            const uint8_t *up, unsigned tokens, unsigned stride,
                            int handoff) {
    if (!hmx_enabled || hmx_unavailable) return -1;
    if (!gate || !up || !tile_vtcm ||
        (((uintptr_t)out | (uintptr_t)x | (uintptr_t)gate |
          (uintptr_t)up | (uintptr_t)tile_vtcm) & 127u) || (stride & 31u))
        return -1;
    struct apx_hmx_plan p;
    size_t gate_off;
    if (apx_hmx_gate_up_plan(tile_vtcm_bytes, tokens, &p, &gate_off) ||
        hmx_prepare_linear(x, tokens, stride, &p)) return -1;
    uint8_t *gate_tiles = tile_vtcm + gate_off;
    // Share the weight pipeline, but publish FP32 only after both passes succeed.
    if (hmx_pipe_exec(gate, &p, gate_tiles, up, tile_vtcm + p.out_off)) {
        hmx_cache_valid = 0;
        return -1;
    }
    if (handoff) {
        hmx_pend_x = out;
        hmx_pend_tokens = tokens;
        hmx_pend_x_stride = stride;
        hmx_pend_act_off = p.out_off;
        hmx_pend_out_off = p.act_off;
    }
    hmx_out_parallel(out, stride, tokens, &p, HMX_GATE_UP_SWIGLU, gate_tiles,
                     handoff);
    return 0;
}

static void tile_linear_rows_batch(float *out, const float *x,
                                   const uint8_t *weights, unsigned cols,
                                   unsigned rows, unsigned type, unsigned tokens,
                                   unsigned x_stride, unsigned out_stride,
                                   int skip_hmx) {
    if (!tokens) return;
    if (tokens == 1) {
        tile_linear_rows(out, x, weights, cols, rows, type);
        return;
    }
    if (!skip_hmx && hmx_try_linear(out, x, weights, cols, rows, type, tokens,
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
        if (tile_prepare_act(x, cols, tokens, x_stride)) {
            if (!broken) broken = -1;
            return;
        }
        tile_dispatch(out, weights, cols, rows, type, tokens, out_stride);
        return;
    }
    tile_cache_valid = 0;
    for (unsigned t0 = 0; t0 < tokens; t0 += (unsigned)max_tokens) {
        const unsigned cnt = (tokens - t0) < (unsigned)max_tokens
                                 ? (tokens - t0)
                                 : (unsigned)max_tokens;
        tile_pack_parallel(x + (size_t)t0 * x_stride, cols, tile_vtcm, ab, cnt,
                           x_stride);
        tile_dispatch(out + (size_t)t0 * out_stride, weights, cols, rows, type,
                      cnt, out_stride);
        if (broken) break;
    }
}

void apx_hvx_linear_rows(float *out, const float *x, const uint8_t *weights,
                         unsigned cols, unsigned rows, unsigned type, unsigned layout) {
    if (layout == 4) {
        tile_linear_rows(out, x, weights, cols, rows, type);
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
        qurt_sem_up(&w->next);
    }
    if (layout==2)
        apx_linear_q8_hdr(out, q8_pack_buf, weights, cols, 0, row_boundary(rows, 1));
    else if (layout==3)
        apx_linear_q8_c1(out, q8_pack_buf, weights, cols, 0, row_boundary(rows, 1));
    else if (layout)
        apx_linear_c1(out, x, weights, cols, 0, row_boundary(rows, 1), type);
    else
        apx_linear(out, x, weights, cols, 0, row_boundary(rows, 1), type);
    for (unsigned i = 1; i < lanes; ++i) qurt_sem_down(&workers[i - 1].done);
}

void apx_hvx_linear_rows_batch(float *out, const float *x, const uint8_t *weights,
                               unsigned cols, unsigned rows, unsigned type,
                               unsigned tokens, unsigned x_stride, unsigned out_stride,
                               unsigned layout) {
    if (layout == 4) {
        tile_linear_rows_batch(out, x, weights, cols, rows, type, tokens, x_stride,
                               out_stride, 0);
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
        qurt_sem_up(&w->next);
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
    for (unsigned i = 1; i < lanes; ++i) qurt_sem_down(&workers[i - 1].done);
}

void apx_hvx_swiglu_batch(float *gate, const float *up, unsigned n,
                          unsigned tokens, unsigned stride) {
    for (unsigned i = 1; i < lanes; ++i) {
        struct worker *w = &workers[i - 1];
        w->job = (struct job){.kind=JOB_SWIGLU_BATCH, .out=gate, .x=up, .d=n,
                              .tokens=tokens, .x_stride=stride, .out_stride=stride};
        qurt_sem_up(&w->next);
    }
    apx_swiglu_lane_batch(gate, up, n, tokens, stride, 0, lanes);
    for (unsigned i = 1; i < lanes; ++i) qurt_sem_down(&workers[i - 1].done);
}

void apx_hvx_gqa_decode(float *out, const float *q, const uint16_t *k, const uint16_t *v,
                        unsigned hq, unsigned hk, unsigned d, unsigned visible) {
    for (unsigned i = 1; i < lanes; ++i) {
        struct worker *w = &workers[i - 1];
        w->job = (struct job){.kind=JOB_GQA_DECODE, .out=out, .x=q, .k=k, .v=v,
                              .hq=hq, .hk=hk, .d=d, .visible=visible};
        qurt_sem_up(&w->next);
    }
    d3_gqa_lane_decode(out, q, k, v, gqa_scratch[0], hq, hk, d, visible, 0, lanes);
    for (unsigned i = 1; i < lanes; ++i) qurt_sem_down(&workers[i - 1].done);
}

void apx_hvx_rms_batch(float *out, const float *x, const float *w, unsigned n,
                       float eps, unsigned tokens, unsigned x_stride,
                       unsigned out_stride) {
    for (unsigned i = 1; i < lanes; ++i) {
        struct worker *wk = &workers[i - 1];
        wk->job = (struct job){.kind=JOB_RMS_BATCH, .out=out, .x=x, .w=w,
                               .d=n, .eps=eps, .tokens=tokens,
                               .x_stride=x_stride, .out_stride=out_stride};
        qurt_sem_up(&wk->next);
    }
    for (unsigned t = 0; t < tokens; t += lanes)
        apx_rms(out + (size_t)t * out_stride, x + (size_t)t * x_stride, w, n, eps);
    for (unsigned i = 1; i < lanes; ++i) qurt_sem_down(&workers[i - 1].done);
}

void apx_hvx_add_batch(float *dst, const float *src, unsigned n,
                       unsigned tokens, unsigned stride) {
    for (unsigned i = 1; i < lanes; ++i) {
        struct worker *wk = &workers[i - 1];
        wk->job = (struct job){.kind=JOB_ADD_BATCH, .out=dst, .x=src, .d=n,
                               .tokens=tokens, .x_stride=stride, .out_stride=stride};
        qurt_sem_up(&wk->next);
    }
    apx_add_lane_batch(dst, src, n, tokens, stride, 0, lanes);
    for (unsigned i = 1; i < lanes; ++i) qurt_sem_down(&workers[i - 1].done);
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
        qurt_sem_up(&wk->next);
    }
    for (unsigned t = 0; t < tokens; t += lanes)
        apx_row_f32(out + (size_t)t * out_stride,
                    weights + (size_t)ids[t] * rb, cols, type);
    for (unsigned i = 1; i < lanes; ++i) qurt_sem_down(&workers[i - 1].done);
}

void apx_hvx_rope_batch(float *q, float *k, const float *v, const float *cos,
                        const float *sin, unsigned tokens, unsigned pos0,
                        unsigned qh, unsigned kh, unsigned d, unsigned head_half,
                        uint16_t *kc, uint16_t *vc, unsigned kv,
                        unsigned q_stride, unsigned k_stride, unsigned v_stride) {
    for (unsigned i = 1; i < lanes; ++i) {
        struct worker *wk = &workers[i - 1];
        wk->job = (struct job){.kind=JOB_ROPE_BATCH, .q=q, .kb=k, .vb=v,
                               .cos=cos, .sin=sin, .tokens=tokens, .pos0=pos0,
                               .qh=qh, .kh=kh, .d=d, .head_half=head_half,
                               .kc=kc, .vc=vc, .kv=kv,
                               .q_stride=q_stride, .k_stride=k_stride,
                               .v_stride=v_stride};
        qurt_sem_up(&wk->next);
    }
    apx_rope_lane_batch(q, k, v, cos, sin, tokens, pos0, qh, kh, d, head_half,
                        kc, vc, kv, q_stride, k_stride, v_stride, 0, lanes);
    for (unsigned i = 1; i < lanes; ++i) qurt_sem_down(&workers[i - 1].done);
}


static int hmg_join(void) {
    int ok = 1;
    for (unsigned i = 1; i < lanes; ++i) {
        qurt_sem_down(&workers[i - 1].done);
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
        qurt_sem_up(&w->next);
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
                qurt_sem_up(&w->next);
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
                qurt_sem_up(&w->next);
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
                qurt_sem_up(&w->next);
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

static void gqa_batch_impl(float *out, const float *q, const uint16_t *k, const uint16_t *v,
                           unsigned hq, unsigned hk, unsigned d, unsigned pos0,
                           unsigned tokens, unsigned x_stride, unsigned out_stride,
                           int skip_hmx) {
    struct apx_gqa_batch_geom g;
    if (gqa_batch_fast_ok(out, q, k, v, hq, hk, d, pos0, tokens, x_stride,
                          out_stride, &g)) {
        uint8_t *vt = tile_vtcm;
        pack_cache_valid = 0;
        tile_cache_valid = 0;
        hmx_cache_valid = 0;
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
            qurt_sem_up(&w->next);
        }
        apx_gqa_batch_prep_lane(vt, q, k, v, hq, hk, d, pos0, tokens, x_stride,
                                0, lanes);
        __asm__ volatile("syncht" ::: "memory");
        for (unsigned i = 1; i < lanes; ++i) {
            qurt_sem_down(&workers[i - 1].done);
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
            qurt_sem_up(&w->next);
        }
        apx_gqa_batch_comp_lane(vt, out, gqa_scratch[0], q, k, v, hq, hk, d, pos0,
                                tokens, x_stride, out_stride, 0, lanes);
        for (unsigned i = 1; i < lanes; ++i) {
            qurt_sem_down(&workers[i - 1].done);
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
        qurt_sem_up(&w->next);
    }
    apx_gqa_lane_batch(out, q, k, v, gqa_scratch[0], hq, hk, d, pos0, tokens,
                       x_stride, out_stride, 0, lanes);
    for (unsigned i = 1; i < lanes; ++i) qurt_sem_down(&workers[i - 1].done);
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
        stride!=25088u || !weights || !attn || !out || !q || !k || !v ||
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
                               stride,stride,1);
    } else {
        hmx_out_parallel(out,stride,128u,&o,HMX_STORE_F32,NULL,0);
    }
    return 1;
}
