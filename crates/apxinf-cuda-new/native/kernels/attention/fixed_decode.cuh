// Copyright 2026 ApxInf contributors.
// Fixed decode kernels, moved without arithmetic changes from the legacy port.
#pragma once
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
namespace {
#define FIXED_DECODE_BLOCK_SIZE 256
__global__ void attention_softmax_f32_kernel(
    const float* scores, float* output,
    uint32_t cols, uint32_t rows, uint32_t kv_offset, uint32_t n_heads)
{
    uint32_t n_col_blocks = (cols + blockDim.x - 1) / blockDim.x;
    uint32_t row = blockIdx.x / n_col_blocks;
    uint32_t col = (blockIdx.x % n_col_blocks) * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    uint32_t seq_pos = row / n_heads;
    uint32_t valid_cols = min(seq_pos + kv_offset + 1, cols);
    float max_val = -INFINITY;
    for (uint32_t c = 0; c < valid_cols; c++)
        max_val = fmaxf(max_val, scores[row * cols + c]);
    float sum_exp = 0.0f;
    for (uint32_t c = 0; c < valid_cols; c++)
        sum_exp += expf(scores[row * cols + c] - max_val);
    if (col < cols) {
        output[row * cols + col] = col < valid_cols
            ? expf(scores[row * cols + col] - max_val) / sum_exp
            : 0.0f;
    }
}

__global__ void attention_softmax_bf16_kernel(
    const __nv_bfloat16* scores, __nv_bfloat16* output,
    uint32_t cols, uint32_t rows, uint32_t kv_offset, uint32_t n_heads)
{
    uint32_t n_col_blocks = (cols + blockDim.x - 1) / blockDim.x;
    uint32_t row = blockIdx.x / n_col_blocks;
    uint32_t col = (blockIdx.x % n_col_blocks) * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    uint32_t seq_pos = row / n_heads;
    uint32_t valid_cols = min(seq_pos + kv_offset + 1, cols);
    float max_val = -INFINITY;
    for (uint32_t c = 0; c < valid_cols; c++)
        max_val = fmaxf(max_val, __bfloat162float(scores[row * cols + c]));
    float sum_exp = 0.0f;
    for (uint32_t c = 0; c < valid_cols; c++)
        sum_exp += expf(__bfloat162float(scores[row * cols + c]) - max_val);
    if (col < cols) {
        float value = col < valid_cols
            ? expf(__bfloat162float(scores[row * cols + col]) - max_val) / sum_exp
            : 0.0f;
        output[row * cols + col] = __float2bfloat16(value);
    }
}

__global__ void attention_softmax_decode_f32_kernel(
    const float* scores, float* output,
    uint32_t cols, uint32_t n_heads, const uint32_t* pos_ptr)
{
    uint32_t row = blockIdx.y;
    uint32_t col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= n_heads) return;

    uint32_t valid_cols = min(*pos_ptr + 1, cols);
    float max_val = -INFINITY;
    for (uint32_t c = 0; c < valid_cols; c++) {
        max_val = fmaxf(max_val, scores[row * cols + c]);
    }
    float sum_exp = 0.0f;
    for (uint32_t c = 0; c < valid_cols; c++) {
        sum_exp += expf(scores[row * cols + c] - max_val);
    }
    if (col < cols) {
        if (col < valid_cols) {
            output[row * cols + col] = expf(scores[row * cols + col] - max_val) / sum_exp;
        } else {
            output[row * cols + col] = 0.0f;
        }
    }
}
// ── Flash-decoding (split-K) — legacy kernels/custom/attention.cuh ───────

#ifndef LLMDEC_SPLITK_WARPS
#define LLMDEC_SPLITK_WARPS 16
#endif

template<int HEAD_DIM, int WARPS>
__global__ void flash_attn_decode_bf16_splitk_kernel(
    const __nv_bfloat16* q, const __nv_bfloat16* k_cache,
    const __nv_bfloat16* v_cache, __nv_bfloat16* out,
    uint32_t n_heads, uint32_t n_kv_heads,
    uint32_t bucket_kv_len, uint32_t max_seq_len,
    float scale, const uint32_t* pos_ptr)
{
    constexpr int ELEMS_PER_THREAD = HEAD_DIM / 32;
    uint32_t q_head = blockIdx.x;
    uint32_t gqa_ratio = n_heads / n_kv_heads;
    uint32_t kv_head = q_head / gqa_ratio;
    int tid = threadIdx.x;
    int warp_id = tid / 32;
    int lane = tid % 32;

    uint32_t pos = *pos_ptr;
    uint32_t valid_len = pos + 1;
    if (valid_len > bucket_kv_len) valid_len = bucket_kv_len;

    // Load Q into shared memory once; every warp reads the same Q.
    __shared__ float q_sm[HEAD_DIM];
    if (warp_id == 0) {
        #pragma unroll
        for (int i = 0; i < ELEMS_PER_THREAD; i++)
            q_sm[i * 32 + lane] = __bfloat162float(q[q_head * HEAD_DIM + i * 32 + lane]);
    }
    __syncthreads();
    float q_reg[ELEMS_PER_THREAD];
    #pragma unroll
    for (int i = 0; i < ELEMS_PER_THREAD; i++) q_reg[i] = q_sm[i * 32 + lane];

    const __nv_bfloat16* k_base =
        k_cache + kv_head * max_seq_len * HEAD_DIM;
    const __nv_bfloat16* v_base =
        v_cache + kv_head * max_seq_len * HEAD_DIM;

    // Each warp's private online-softmax over its strided timesteps.
    float m = -INFINITY;
    float l = 0.0f;
    float acc[ELEMS_PER_THREAD];
    #pragma unroll
    for (int i = 0; i < ELEMS_PER_THREAD; i++) acc[i] = 0.0f;

    for (uint32_t t = warp_id; t < valid_len; t += WARPS) {
        float dot = 0.0f;
        #pragma unroll
        for (int i = 0; i < ELEMS_PER_THREAD; i++) {
            float kv = __bfloat162float(k_base[t * HEAD_DIM + i * 32 + lane]);
            dot += q_reg[i] * kv;
        }
        for (int off = 16; off > 0; off >>= 1)
            dot += __shfl_xor_sync(0xffffffff, dot, off);
        dot *= scale;

        float m_new = fmaxf(m, dot);
        float p = expf(dot - m_new);
        float exp_m = expf(m - m_new);
        l = l * exp_m + p;
        #pragma unroll
        for (int i = 0; i < ELEMS_PER_THREAD; i++)
            acc[i] = acc[i] * exp_m + p * __bfloat162float(v_base[t * HEAD_DIM + i * 32 + lane]);
        m = m_new;
    }

    // Stage each warp's (m, l, acc) into shared memory and merge.
    __shared__ float warp_m[WARPS];
    __shared__ float warp_l[WARPS];
    __shared__ float warp_acc[WARPS][HEAD_DIM];
    if (lane == 0) { warp_m[warp_id] = m; warp_l[warp_id] = l; }
    #pragma unroll
    for (int i = 0; i < ELEMS_PER_THREAD; i++)
        warp_acc[warp_id][i * 32 + lane] = acc[i];
    __syncthreads();

    // Warp 0 merges all WARPS states into the final output.
    if (warp_id == 0) {
        float m_total = -INFINITY;
        #pragma unroll
        for (int w = 0; w < WARPS; w++) m_total = fmaxf(m_total, warp_m[w]);
        float l_total = 0.0f;
        float acc_total[ELEMS_PER_THREAD];
        #pragma unroll
        for (int i = 0; i < ELEMS_PER_THREAD; i++) acc_total[i] = 0.0f;
        #pragma unroll
        for (int w = 0; w < WARPS; w++) {
            float factor = expf(warp_m[w] - m_total);
            l_total += warp_l[w] * factor;
            #pragma unroll
            for (int i = 0; i < ELEMS_PER_THREAD; i++)
                acc_total[i] += warp_acc[w][i * 32 + lane] * factor;
        }
        float inv_l = (l_total > 0.0f) ? (1.0f / l_total) : 0.0f;
        __nv_bfloat16* out_row = out + q_head * HEAD_DIM;
        #pragma unroll
        for (int i = 0; i < ELEMS_PER_THREAD; i++)
            out_row[i * 32 + lane] = __float2bfloat16(acc_total[i] * inv_l);
    }
}

// ── Split-KV GQA flash decoding ──────────────────────────────────────────
// grid = (kv_heads, SPLITKV_MAX_SPLITS). One block owns every query head of a
// GQA group, so each K/V row is read once per group. The active split count
// derives from *pos_ptr, so one captured graph serves every position. Each
// split writes an unnormalized (acc, m, l) record; the last split to finish
// (atomic counter) merges them and resets its counter to zero.

// 4 warps/block (was 8): halves s_acc shared memory (~16 KiB vs ~32 KiB at
// head_dim 128), improving occupancy on Orin-class GPUs; MAX_SPLITS raised to
// 64 so launch grid can still field ~2*n_kv_heads*splits warps across the chip.
#define SPLITKV_WARPS 4
#define SPLITKV_MAX_GROUP 8
#define SPLITKV_MAX_SPLITS 64
#define SPLITKV_MIN_CHUNK 16

template<int E>
__device__ __forceinline__ void splitkv_load_bf16(const __nv_bfloat16* p, float (&out)[E]) {
    static_assert(E == 2 || E == 4, "head_dim must be 64 or 128");
    if constexpr (E == 4) {
        uint2 raw = __ldg(reinterpret_cast<const uint2*>(p));
        float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
        float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
        out[0] = a.x; out[1] = a.y; out[2] = b.x; out[3] = b.y;
    } else {
        uint32_t raw = __ldg(reinterpret_cast<const uint32_t*>(p));
        float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw));
        out[0] = a.x; out[1] = a.y;
    }
}

template<int HEAD_DIM>
__global__ void __launch_bounds__(SPLITKV_WARPS * 32)
flash_decode_splitkv_bf16_kernel(
    const __nv_bfloat16* q, const __nv_bfloat16* k_cache,
    const __nv_bfloat16* v_cache, __nv_bfloat16* out,
    float* partial, uint32_t* counters,
    uint32_t n_heads, uint32_t n_kv_heads,
    uint32_t bucket_kv_len, uint32_t max_seq_len,
    float scale, const uint32_t* pos_ptr)
{
    constexpr int E = HEAD_DIM / 32;
    constexpr int G = SPLITKV_MAX_GROUP;
    constexpr int REC = HEAD_DIM + 2;
    static_assert(G == 8, "the score reduce-scatter maps head h to lanes 4h..4h+3");
    const uint32_t kv_head = blockIdx.x;
    const uint32_t split = blockIdx.y;
    const uint32_t group = n_heads / n_kv_heads;
    const int tid = threadIdx.x;
    const int warp = tid / 32;
    const int lane = tid % 32;

    uint32_t valid = min(*pos_ptr + 1, bucket_kv_len);
    const uint32_t launch_splits = gridDim.y;
    uint32_t splits = min(
        launch_splits, (valid + SPLITKV_MIN_CHUNK - 1) / SPLITKV_MIN_CHUNK);
    if (split >= splits) return;
    uint32_t chunk = (valid + splits - 1) / splits;
    uint32_t begin = split * chunk;
    uint32_t end = min(begin + chunk, valid);

    // Scores live in the log2 domain: q is pre-scaled by scale*log2(e).
    const float q_scale = scale * 1.4426950408889634f;
    float qr[G][E];
    #pragma unroll
    for (int g = 0; g < G; g++) {
        if (g < (int)group) {
            splitkv_load_bf16<E>(q + (kv_head * group + g) * HEAD_DIM + lane * E, qr[g]);
            #pragma unroll
            for (int e = 0; e < E; e++) qr[g][e] *= q_scale;
        } else {
            #pragma unroll
            for (int e = 0; e < E; e++) qr[g][e] = 0.0f;
        }
    }

    const __nv_bfloat16* k_base = k_cache + (size_t)kv_head * max_seq_len * HEAD_DIM + lane * E;
    const __nv_bfloat16* v_base = v_cache + (size_t)kv_head * max_seq_len * HEAD_DIM + lane * E;

    // After the reduce-scatter below, lanes 4h..4h+3 own head h's score, so
    // each lane tracks the softmax state (m, l) of head lane/4 only.
    const bool b4 = lane & 16, b3 = lane & 8, b2 = lane & 4;
    float m = -INFINITY, l = 0.0f;
    float acc[G][E];
    #pragma unroll
    for (int g = 0; g < G; g++) {
        #pragma unroll
        for (int e = 0; e < E; e++) acc[g][e] = 0.0f;
    }

    float kf[E], vf[E];
    uint32_t t0 = begin + warp;
    if (t0 < end) {
        splitkv_load_bf16<E>(k_base + (size_t)t0 * HEAD_DIM, kf);
        splitkv_load_bf16<E>(v_base + (size_t)t0 * HEAD_DIM, vf);
    }
    #pragma unroll 2
    for (uint32_t t = t0; t < end; t += SPLITKV_WARPS) {
        float kf_next[E], vf_next[E];
        const uint32_t t_next = t + SPLITKV_WARPS;
        if (t_next < end) {
            splitkv_load_bf16<E>(k_base + (size_t)t_next * HEAD_DIM, kf_next);
            splitkv_load_bf16<E>(v_base + (size_t)t_next * HEAD_DIM, vf_next);
        }
        float dot[G];
        #pragma unroll
        for (int g = 0; g < G; g++) {
            dot[g] = 0.0f;
            #pragma unroll
            for (int e = 0; e < E; e++) dot[g] += qr[g][e] * kf[e];
        }
        float w4[4];
        #pragma unroll
        for (int i = 0; i < 4; i++) {
            float keep = b4 ? dot[i + 4] : dot[i];
            float send = b4 ? dot[i] : dot[i + 4];
            w4[i] = keep + __shfl_xor_sync(0xffffffff, send, 16);
        }
        float w2[2];
        #pragma unroll
        for (int j = 0; j < 2; j++) {
            float keep = b3 ? w4[j + 2] : w4[j];
            float send = b3 ? w4[j] : w4[j + 2];
            w2[j] = keep + __shfl_xor_sync(0xffffffff, send, 8);
        }
        float s = (b2 ? w2[1] : w2[0]) + __shfl_xor_sync(0xffffffff, b2 ? w2[0] : w2[1], 4);
        s += __shfl_xor_sync(0xffffffff, s, 2);
        s += __shfl_xor_sync(0xffffffff, s, 1);

        float m_new = fmaxf(m, s);
        float c = exp2f(m - m_new);
        float p = exp2f(s - m_new);
        l = l * c + p;
        m = m_new;
        #pragma unroll
        for (int g = 0; g < G; g++) {
            float cg = __shfl_sync(0xffffffff, c, g * 4);
            float pg = __shfl_sync(0xffffffff, p, g * 4);
            #pragma unroll
            for (int e = 0; e < E; e++) acc[g][e] = acc[g][e] * cg + pg * vf[e];
        }
        if (t_next < end) {
            #pragma unroll
            for (int e = 0; e < E; e++) {
                kf[e] = kf_next[e];
                vf[e] = vf_next[e];
            }
        }
    }

    __shared__ float s_m[SPLITKV_WARPS][G];
    __shared__ float s_l[SPLITKV_WARPS][G];
    __shared__ float s_acc[SPLITKV_WARPS][G][HEAD_DIM];
    __shared__ bool s_last;
    if ((lane & 3) == 0) { s_m[warp][lane >> 2] = m; s_l[warp][lane >> 2] = l; }
    #pragma unroll
    for (int g = 0; g < G; g++) {
        #pragma unroll
        for (int e = 0; e < E; e++) s_acc[warp][g][lane * E + e] = acc[g][e];
    }
    __syncthreads();

    float* block_rec =
        partial + ((size_t)(kv_head * SPLITKV_MAX_SPLITS + split) * G) * REC;
    for (uint32_t idx = tid; idx < group * HEAD_DIM; idx += blockDim.x) {
        uint32_t g = idx / HEAD_DIM;
        uint32_t d = idx % HEAD_DIM;
        float mt = -INFINITY;
        #pragma unroll
        for (int w = 0; w < SPLITKV_WARPS; w++) mt = fmaxf(mt, s_m[w][g]);
        float lt = 0.0f, at = 0.0f;
        if (mt != -INFINITY) {
            #pragma unroll
            for (int w = 0; w < SPLITKV_WARPS; w++) {
                float f = s_m[w][g] == -INFINITY ? 0.0f : exp2f(s_m[w][g] - mt);
                lt += s_l[w][g] * f;
                at += s_acc[w][g][d] * f;
            }
        }
        float* rec = block_rec + g * REC;
        rec[d] = at;
        if (d == 0) { rec[HEAD_DIM] = mt; rec[HEAD_DIM + 1] = lt; }
    }
    __threadfence();
    __syncthreads();
    if (tid == 0) s_last = atomicAdd(&counters[kv_head], 1u) == splits - 1;
    __syncthreads();
    if (!s_last) return;

    // Merge: stage every split's (m, l) in shared memory once, turn them into
    // normalized weights, then stream only the acc vectors with loads in flight.
    __shared__ float s_w[SPLITKV_MAX_SPLITS][G];
    const float* head_recs =
        partial + ((size_t)kv_head * SPLITKV_MAX_SPLITS * G) * REC;
    float* s_split_m = &s_acc[0][0][0];
    float* s_split_l = s_split_m + SPLITKV_MAX_SPLITS * G;
    for (uint32_t i = tid; i < splits * G; i += blockDim.x) {
        const float* rec = head_recs + i * REC;
        s_split_m[i] = __ldcg(rec + HEAD_DIM);
        s_split_l[i] = __ldcg(rec + HEAD_DIM + 1);
    }
    __syncthreads();
    if (tid < G) {
        float mt = -INFINITY;
        for (uint32_t s = 0; s < splits; s++) mt = fmaxf(mt, s_split_m[s * G + tid]);
        float lt = 0.0f;
        for (uint32_t s = 0; s < splits; s++) {
            float ms = s_split_m[s * G + tid];
            float f = ms == -INFINITY ? 0.0f : exp2f(ms - mt);
            s_w[s][tid] = f;
            lt += s_split_l[s * G + tid] * f;
        }
        float inv = lt > 0.0f ? 1.0f / lt : 0.0f;
        for (uint32_t s = 0; s < splits; s++) s_w[s][tid] *= inv;
    }
    __syncthreads();
    for (uint32_t idx = tid; idx < group * HEAD_DIM; idx += blockDim.x) {
        uint32_t g = idx / HEAD_DIM;
        uint32_t d = idx % HEAD_DIM;
        const float* acc_col = head_recs + g * REC + d;
        float at = 0.0f;
        #pragma unroll 8
        for (uint32_t s = 0; s < splits; s++)
            at += __ldcg(acc_col + (size_t)s * G * REC) * s_w[s][g];
        out[(kv_head * group + g) * HEAD_DIM + d] = __float2bfloat16(at);
    }
    if (tid == 0) counters[kv_head] = 0;
}

}  // namespace
