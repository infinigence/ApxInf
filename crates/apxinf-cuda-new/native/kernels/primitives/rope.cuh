#pragma once

// Copyright 2026 apxinf contributors.
// Pure CUDA operators grouped by physical operation; launch policy lives under adapters/.

// ── RoPE ──────────────────────────────────────────────────────────────────

__global__ void rope_f32_kernel(
    const float* input, float* output,
    uint32_t head_dim, uint32_t n_heads, uint32_t seq_len,
    float rope_theta, uint32_t pos_offset)
{
    uint32_t pair_idx = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t head_idx = blockIdx.y;
    uint32_t seq_idx  = blockIdx.z;
    if (pair_idx >= head_dim / 2) return;

    uint32_t pos = seq_idx + pos_offset;
    float freq = 1.0f / powf(rope_theta, 2.0f * (float)pair_idx / (float)head_dim);
    float angle = (float)pos * freq;
    float cos_val = cosf(angle);
    float sin_val = sinf(angle);

    uint32_t base = seq_idx * n_heads * head_dim + head_idx * head_dim;
    uint32_t idx0 = base + 2 * pair_idx;
    uint32_t idx1 = base + 2 * pair_idx + 1;

    float x0 = input[idx0];
    float x1 = input[idx1];
    output[idx0] = x0 * cos_val - x1 * sin_val;
    output[idx1] = x0 * sin_val + x1 * cos_val;
}



// ── RoPE Batched (half-split, no sync) ────────────────────────────────────
//
// Input/output shape: [seq_len, n_heads, head_dim]
// Half-split pairs: (i, i + head_dim/2) for i in 0..head_dim/2
// This matches the CPU RoPE convention (not interleaved).

__global__ void rope_batched_f32_kernel(
    const float* input, float* output,
    uint32_t head_dim, uint32_t n_heads, uint32_t seq_len,
    float rope_theta, uint32_t pos_offset)
{
    uint32_t pair_idx = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t head_idx = blockIdx.y;
    uint32_t seq_idx  = blockIdx.z;
    if (pair_idx >= head_dim / 2) return;

    uint32_t pos = seq_idx + pos_offset;
    float freq = 1.0f / powf(rope_theta, 2.0f * (float)pair_idx / (float)head_dim);
    float angle = (float)pos * freq;
    float cos_val = cosf(angle);
    float sin_val = sinf(angle);

    uint32_t base = seq_idx * n_heads * head_dim + head_idx * head_dim;
    uint32_t half = head_dim / 2;
    uint32_t idx0 = base + pair_idx;
    uint32_t idx1 = base + half + pair_idx;

    float x0 = input[idx0];
    float x1 = input[idx1];
    output[idx0] = x0 * cos_val - x1 * sin_val;
    output[idx1] = x0 * sin_val + x1 * cos_val;
}



// RoPE for a single token (seq_len=1), pos from device ptr. Half-split pairs.
__global__ void rope_decode_f32_kernel(
    const float* input, float* output,
    uint32_t head_dim, uint32_t n_heads,
    float rope_theta, const uint32_t* pos_ptr)
{
    uint32_t pair_idx = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t head_idx = blockIdx.y;
    if (pair_idx >= head_dim / 2) return;

    uint32_t pos = *pos_ptr;
    float freq = 1.0f / powf(rope_theta, 2.0f * (float)pair_idx / (float)head_dim);
    float angle = (float)pos * freq;
    float cos_val = cosf(angle);
    float sin_val = sinf(angle);

    uint32_t base = head_idx * head_dim;
    uint32_t half = head_dim / 2;
    uint32_t idx0 = base + pair_idx;
    uint32_t idx1 = base + half + pair_idx;
    float x0 = input[idx0];
    float x1 = input[idx1];
    output[idx0] = x0 * cos_val - x1 * sin_val;
    output[idx1] = x0 * sin_val + x1 * cos_val;
}



// ── RoPE (bf16) — interleaved-pairs variant, matches rope_f32 ─────────────

__global__ void rope_bf16_kernel(
    const __nv_bfloat16* input, __nv_bfloat16* output,
    uint32_t head_dim, uint32_t n_heads, uint32_t seq_len,
    float rope_theta, uint32_t pos_offset)
{
    uint32_t pair_idx = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t head_idx = blockIdx.y;
    uint32_t seq_idx  = blockIdx.z;
    if (pair_idx >= head_dim / 2) return;

    uint32_t pos = seq_idx + pos_offset;
    float freq = 1.0f / powf(rope_theta, 2.0f * (float)pair_idx / (float)head_dim);
    float angle = (float)pos * freq;
    float cos_val = cosf(angle);
    float sin_val = sinf(angle);

    uint32_t base = seq_idx * n_heads * head_dim + head_idx * head_dim;
    uint32_t idx0 = base + 2 * pair_idx;
    uint32_t idx1 = base + 2 * pair_idx + 1;

    float x0 = __bfloat162float(input[idx0]);
    float x1 = __bfloat162float(input[idx1]);
    output[idx0] = __float2bfloat16(x0 * cos_val - x1 * sin_val);
    output[idx1] = __float2bfloat16(x0 * sin_val + x1 * cos_val);
}



// ── RoPE Batched (bf16) — half-split pairs ────────────────────────────────

__global__ void rope_batched_bf16_kernel(
    const __nv_bfloat16* input, __nv_bfloat16* output,
    uint32_t head_dim, uint32_t n_heads, uint32_t seq_len,
    float rope_theta, uint32_t pos_offset)
{
    uint32_t pair_idx = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t head_idx = blockIdx.y;
    uint32_t seq_idx  = blockIdx.z;
    if (pair_idx >= head_dim / 2) return;

    uint32_t pos = seq_idx + pos_offset;
    float freq = 1.0f / powf(rope_theta, 2.0f * (float)pair_idx / (float)head_dim);
    float angle = (float)pos * freq;
    float cos_val = cosf(angle);
    float sin_val = sinf(angle);

    uint32_t base = seq_idx * n_heads * head_dim + head_idx * head_dim;
    uint32_t half = head_dim / 2;
    uint32_t idx0 = base + pair_idx;
    uint32_t idx1 = base + half + pair_idx;

    float x0 = __bfloat162float(input[idx0]);
    float x1 = __bfloat162float(input[idx1]);
    output[idx0] = __float2bfloat16(x0 * cos_val - x1 * sin_val);
    output[idx1] = __float2bfloat16(x0 * sin_val + x1 * cos_val);
}



__global__ void rope_decode_bf16_kernel(
    const __nv_bfloat16* input, __nv_bfloat16* output,
    uint32_t head_dim, uint32_t n_heads,
    float rope_theta, const uint32_t* pos_ptr)
{
    uint32_t pair_idx = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t head_idx = blockIdx.y;
    if (pair_idx >= head_dim / 2) return;

    uint32_t pos = *pos_ptr;
    float freq = 1.0f / powf(rope_theta, 2.0f * (float)pair_idx / (float)head_dim);
    float angle = (float)pos * freq;
    float cos_val = cosf(angle);
    float sin_val = sinf(angle);

    uint32_t base = head_idx * head_dim;
    uint32_t half = head_dim / 2;
    uint32_t idx0 = base + pair_idx;
    uint32_t idx1 = base + half + pair_idx;
    float x0 = __bfloat162float(input[idx0]);
    float x1 = __bfloat162float(input[idx1]);
    output[idx0] = __float2bfloat16(x0 * cos_val - x1 * sin_val);
    output[idx1] = __float2bfloat16(x0 * sin_val + x1 * cos_val);
}


// Fused single-token RoPE + K-cache write. This is the same physical kernel
// used by the legacy CUDA path, kept with the RoPE primitive that launches it.
__global__ void rope_k_write_bf16_kernel(
    const __nv_bfloat16* k_in,
    __nv_bfloat16* k_cache,
    uint32_t head_dim, uint32_t n_kv_heads, uint32_t max_seq_len,
    float rope_theta, const uint32_t* pos_ptr)
{
    uint32_t pair_idx = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t head_idx = blockIdx.y;
    if (pair_idx >= head_dim / 2) return;

    uint32_t pos = *pos_ptr;
    if (pos >= max_seq_len) return;
    float freq = 1.0f / powf(rope_theta, 2.0f * (float)pair_idx / (float)head_dim);
    float angle = (float)pos * freq;
    float cos_val = cosf(angle);
    float sin_val = sinf(angle);

    uint32_t src_base = head_idx * head_dim;
    uint32_t half = head_dim / 2;
    float x0 = __bfloat162float(k_in[src_base + pair_idx]);
    float x1 = __bfloat162float(k_in[src_base + half + pair_idx]);

    uint32_t dst_base = head_idx * max_seq_len * head_dim + pos * head_dim;
    k_cache[dst_base + pair_idx] = __float2bfloat16(x0 * cos_val - x1 * sin_val);
    k_cache[dst_base + half + pair_idx] = __float2bfloat16(x0 * sin_val + x1 * cos_val);
}

// Single-launch decode Q RoPE + K RoPE/cache write + V cache append.
// blockIdx.y < n_heads selects a query head, the next n_kv_heads a key head,
// the last n_kv_heads a value head. Per-element math is identical to
// rope_decode_bf16_kernel, rope_k_write_bf16_kernel and
// kv_cache_append_decode_bf16_kernel, so results are bit-identical.
__global__ void rope_decode_qkv_cache_bf16_kernel(
    const __nv_bfloat16* q_in, __nv_bfloat16* q_out,
    const __nv_bfloat16* k_in, __nv_bfloat16* k_cache,
    const __nv_bfloat16* v_in, __nv_bfloat16* v_cache,
    uint32_t head_dim, uint32_t n_heads, uint32_t n_kv_heads,
    uint32_t max_seq_len, float rope_theta, const uint32_t* pos_ptr)
{
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t head = blockIdx.y;
    uint32_t pos = *pos_ptr;
    const bool cache_in_range = pos < max_seq_len;

    if (head >= n_heads + n_kv_heads) {
        if (!cache_in_range) return;
        uint32_t h = head - n_heads - n_kv_heads;
        if (idx >= head_dim) return;
        v_cache[h * max_seq_len * head_dim + pos * head_dim + idx] = v_in[h * head_dim + idx];
        return;
    }

    uint32_t half = head_dim / 2;
    if (idx >= half) return;
    float freq = 1.0f / powf(rope_theta, 2.0f * (float)idx / (float)head_dim);
    float angle = (float)pos * freq;
    float cos_val = cosf(angle);
    float sin_val = sinf(angle);

    const __nv_bfloat16* src;
    __nv_bfloat16* dst;
    uint32_t src_base, dst_base;
    if (head < n_heads) {
        src = q_in;
        dst = q_out;
        src_base = head * head_dim;
        dst_base = src_base;
    } else {
        if (!cache_in_range) return;
        uint32_t h = head - n_heads;
        src = k_in;
        dst = k_cache;
        src_base = h * head_dim;
        dst_base = h * max_seq_len * head_dim + pos * head_dim;
    }
    float x0 = __bfloat162float(src[src_base + idx]);
    float x1 = __bfloat162float(src[src_base + half + idx]);
    dst[dst_base + idx] = __float2bfloat16(x0 * cos_val - x1 * sin_val);
    dst[dst_base + half + idx] = __float2bfloat16(x0 * sin_val + x1 * cos_val);
}

struct alignas(16) RopeBf16Pack8 {
    __nv_bfloat16 x[8];
};

// Vectorized multi-token packed QKV split + RoPE on Q/K + head-major K/V cache
// append for 16B-aligned BF16 inputs without bias and head_dim <= 256,
// head_dim % 16 == 0.
// Computes (cos, sin) once per (token, pair) in shared memory and reuses them
// across all q_heads + kv_heads using 128-bit (8xBF16) vector loads/stores.
template <int kToksPerBlock>
__global__ void split_qkv_rope_head_major_cache_bf16_vec8_kernel(
    const __nv_bfloat16* __restrict__ qkv,
    __nv_bfloat16* __restrict__ q,
    __nv_bfloat16* __restrict__ k_cache,
    __nv_bfloat16* __restrict__ v_cache,
    uint32_t head_dim, uint32_t q_heads, uint32_t kv_heads, uint32_t tokens,
    uint32_t max_seq_len, int32_t position_offset, int32_t cache_offset,
    float theta)
{
    static_assert(kToksPerBlock == 1 || kToksPerBlock == 2);
    constexpr uint32_t kBlockThreads = 128;
    constexpr uint32_t kThreadsPerTok = kBlockThreads / kToksPerBlock;

    __shared__ float s_cos[128];
    __shared__ float s_sin[128];

    const uint32_t tid = threadIdx.x;
    const uint32_t t_local = tid / kThreadsPerTok;
    const uint32_t lane = tid % kThreadsPerTok;
    const uint32_t token = blockIdx.x * kToksPerBlock + t_local;
    const uint32_t half = head_dim >> 1;

    if (token < tokens && lane < half) {
        const int32_t position = position_offset + static_cast<int32_t>(token);
        const float freq =
            1.0f / powf(theta, 2.0f * static_cast<float>(lane) /
                                   static_cast<float>(head_dim));
        float sin_val, cos_val;
        sincosf(static_cast<float>(position) * freq, &sin_val, &cos_val);
        s_cos[t_local * half + lane] = cos_val;
        s_sin[t_local * half + lane] = sin_val;
    }
    __syncthreads();

    if (token >= tokens) return;

    const uint32_t vec_half = half >> 3;
    const uint32_t v_idx = lane % vec_half;
    const uint32_t h_group = lane / vec_half;
    const uint32_t heads_per_step = kThreadsPerTok / vec_half;

    const uint32_t q_width = q_heads * head_dim;
    const uint32_t kv_width = kv_heads * head_dim;
    const uint32_t fused_width = q_width + 2 * kv_width;
    const int64_t qkv_tok_base = static_cast<int64_t>(token) * fused_width;
    const int64_t cache_slot =
        static_cast<int64_t>(cache_offset) + static_cast<int64_t>(token);
    const bool cache_in_range =
        cache_slot >= 0 && cache_slot < static_cast<int64_t>(max_seq_len);
    const int64_t cache_tok_off = cache_slot * head_dim;
    const int64_t head_stride = static_cast<int64_t>(max_seq_len) * head_dim;

    if (h_group < heads_per_step) {
        float c[8], s[8];
        const uint32_t pair_base = t_local * half + v_idx * 8;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            c[i] = s_cos[pair_base + i];
            s[i] = s_sin[pair_base + i];
        }

        const int64_t q_tok_base = static_cast<int64_t>(token) * q_width;
        for (uint32_t h = h_group; h < q_heads; h += heads_per_step) {
            const int64_t src_off =
                qkv_tok_base + static_cast<int64_t>(h) * head_dim + v_idx * 8;
            const int64_t dst_off =
                q_tok_base + static_cast<int64_t>(h) * head_dim + v_idx * 8;
            const RopeBf16Pack8 first =
                *reinterpret_cast<const RopeBf16Pack8*>(qkv + src_off);
            const RopeBf16Pack8 second =
                *reinterpret_cast<const RopeBf16Pack8*>(qkv + src_off + half);
            RopeBf16Pack8 out0, out1;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float x0 = __bfloat162float(first.x[i]);
                const float x1 = __bfloat162float(second.x[i]);
                out0.x[i] = __float2bfloat16(x0 * c[i] - x1 * s[i]);
                out1.x[i] = __float2bfloat16(x1 * c[i] + x0 * s[i]);
            }
            *reinterpret_cast<RopeBf16Pack8*>(q + dst_off) = out0;
            *reinterpret_cast<RopeBf16Pack8*>(q + dst_off + half) = out1;
        }

        const int64_t k_src_base = qkv_tok_base + q_width;
        for (uint32_t h = h_group; cache_in_range && h < kv_heads; h += heads_per_step) {
            const int64_t src_off =
                k_src_base + static_cast<int64_t>(h) * head_dim + v_idx * 8;
            const int64_t dst_off =
                static_cast<int64_t>(h) * head_stride + cache_tok_off +
                v_idx * 8;
            const RopeBf16Pack8 first =
                *reinterpret_cast<const RopeBf16Pack8*>(qkv + src_off);
            const RopeBf16Pack8 second =
                *reinterpret_cast<const RopeBf16Pack8*>(qkv + src_off + half);
            RopeBf16Pack8 out0, out1;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float x0 = __bfloat162float(first.x[i]);
                const float x1 = __bfloat162float(second.x[i]);
                out0.x[i] = __float2bfloat16(x0 * c[i] - x1 * s[i]);
                out1.x[i] = __float2bfloat16(x1 * c[i] + x0 * s[i]);
            }
            *reinterpret_cast<RopeBf16Pack8*>(k_cache + dst_off) = out0;
            *reinterpret_cast<RopeBf16Pack8*>(k_cache + dst_off + half) = out1;
        }
    }

    const uint32_t vec_full = head_dim >> 3;
    const uint32_t total_v_vecs = kv_heads * vec_full;
    const int64_t v_src_base = qkv_tok_base + q_width + kv_width;
    for (uint32_t task = lane; cache_in_range && task < total_v_vecs;
         task += kThreadsPerTok) {
        const uint32_t h = task / vec_full;
        const uint32_t vv = task % vec_full;
        const RopeBf16Pack8 val = *reinterpret_cast<const RopeBf16Pack8*>(
            qkv + v_src_base + static_cast<int64_t>(h) * head_dim + vv * 8);
        *reinterpret_cast<RopeBf16Pack8*>(
            v_cache + static_cast<int64_t>(h) * head_stride + cache_tok_off +
            vv * 8) = val;
    }
}

// Multi-token packed QKV split + RoPE on Q/K + head-major K/V cache append.
// Grid: (tokens, q_heads + 2 * kv_heads, (head_dim + block-1) / block).
// tokens stay on grid.x so S>=65536 does not hit the 65535 Y/Z limit.
// Math matches split_qkv_rope (__nv_bfloat16) followed by kv_cache_append_bf16.
__global__ void split_qkv_rope_head_major_cache_bf16_kernel(
    const __nv_bfloat16* qkv, const __nv_bfloat16* bias,
    __nv_bfloat16* q, __nv_bfloat16* k_cache, __nv_bfloat16* v_cache,
    uint32_t head_dim, uint32_t q_heads, uint32_t kv_heads, uint32_t tokens,
    uint32_t max_seq_len, int32_t position_offset, int32_t cache_offset,
    float theta)
{
    uint32_t token = blockIdx.x;
    uint32_t projection_head = blockIdx.y;
    uint32_t idx = blockIdx.z * blockDim.x + threadIdx.x;
    if (token >= tokens) return;

    const uint32_t q_width = q_heads * head_dim;
    const uint32_t kv_width = kv_heads * head_dim;
    const uint32_t fused_width = q_width + 2 * kv_width;
    const int32_t position = position_offset + static_cast<int32_t>(token);

    if (projection_head >= q_heads + 2 * kv_heads) return;

    if (projection_head >= q_heads + kv_heads) {
        if (idx >= head_dim) return;
        const int64_t cache_slot =
            static_cast<int64_t>(cache_offset) + static_cast<int64_t>(token);
        if (cache_slot < 0 || cache_slot >= static_cast<int64_t>(max_seq_len)) return;
        const uint32_t head = projection_head - q_heads - kv_heads;
        const uint32_t source =
            token * fused_width + q_width + kv_width + head * head_dim;
        float value = __bfloat162float(qkv[source + idx]);
        if (bias != nullptr) {
            value += __bfloat162float(
                bias[q_width + kv_width + head * head_dim + idx]);
        }
        const uint32_t dst =
            head * max_seq_len * head_dim +
            (static_cast<uint32_t>(cache_offset) + token) * head_dim + idx;
        v_cache[dst] = __float2bfloat16(value);
        return;
    }

    const uint32_t half = head_dim / 2;
    if (idx >= half) return;
    float freq = 1.0f / powf(theta, 2.0f * (float)idx / (float)head_dim);
    float angle = (float)position * freq;
    float cos_val = cosf(angle);
    float sin_val = sinf(angle);

    if (projection_head < q_heads) {
        const uint32_t source =
            token * fused_width + projection_head * head_dim;
        float first = __bfloat162float(qkv[source + idx]);
        float second = __bfloat162float(qkv[source + half + idx]);
        if (bias != nullptr) {
            first += __bfloat162float(bias[projection_head * head_dim + idx]);
            second +=
                __bfloat162float(bias[projection_head * head_dim + half + idx]);
        }
        const uint32_t destination =
            (token * q_heads + projection_head) * head_dim;
        q[destination + idx] = __float2bfloat16(first * cos_val - second * sin_val);
        q[destination + half + idx] =
            __float2bfloat16(second * cos_val + first * sin_val);
    } else {
        const int64_t cache_slot =
            static_cast<int64_t>(cache_offset) + static_cast<int64_t>(token);
        if (cache_slot < 0 || cache_slot >= static_cast<int64_t>(max_seq_len)) return;
        const uint32_t head = projection_head - q_heads;
        const uint32_t source = token * fused_width + q_width + head * head_dim;
        float first = __bfloat162float(qkv[source + idx]);
        float second = __bfloat162float(qkv[source + half + idx]);
        if (bias != nullptr) {
            first += __bfloat162float(bias[q_width + head * head_dim + idx]);
            second += __bfloat162float(
                bias[q_width + head * head_dim + half + idx]);
        }
        const uint32_t dst_base =
            head * max_seq_len * head_dim +
            (static_cast<uint32_t>(cache_offset) + token) * head_dim;
        k_cache[dst_base + idx] = __float2bfloat16(first * cos_val - second * sin_val);
        k_cache[dst_base + half + idx] =
            __float2bfloat16(second * cos_val + first * sin_val);
    }
}

// ── mRoPE (bf16) — Qwen3-VL multimodal RoPE ───────────────────────────────
//
// Same math as rotate_half RoPE but with a per-pair axis lookup: the 64
// frequency pairs (head_dim=128 assumed by Qwen3-VL) are assigned to one
// of three position axes {T,H,W} following HF's `apply_interleaved_mrope`
// (`transformers/models/qwen3_vl/modeling_qwen3_vl.py`):
//
//   axis(p) = 1 (H)   if p % 3 == 1  and  p < sec_h * 3
//           = 2 (W)   if p % 3 == 2  and  p < sec_w * 3
//           = 0 (T)   otherwise    (defaults, includes the tail p >= max*3)
//
// This matches HF exactly for Qwen3-VL's mrope_section=[24,20,20].
// Rotation itself is GPT-J style: pair p rotates elements [p, p+head_dim/2].
// pos_ids is `[seq_len, 3]` flat u32 (t,h,w per token). For text-only calls,
// pass (i,i,i) and mRoPE degenerates to 1-D RoPE.

__device__ __forceinline__ uint32_t mrope_axis_for_pair(
    uint32_t pair_idx, uint32_t sec_h, uint32_t sec_w)
{
    uint32_t rem = pair_idx % 3;
    if (rem == 1 && pair_idx < sec_h * 3) return 1;
    if (rem == 2 && pair_idx < sec_w * 3) return 2;
    return 0;
}

__global__ void rope_mrope_bf16_kernel(
    const __nv_bfloat16* input, __nv_bfloat16* output,
    uint32_t head_dim, uint32_t n_heads, uint32_t seq_len,
    float theta, const uint32_t* pos_ids,
    uint32_t sec_h, uint32_t sec_w)
{
    uint32_t pair_idx = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t head_idx = blockIdx.y;
    uint32_t seq_idx  = blockIdx.z;
    if (pair_idx >= head_dim / 2) return;

    uint32_t axis = mrope_axis_for_pair(pair_idx, sec_h, sec_w);
    uint32_t pos  = pos_ids[seq_idx * 3 + axis];

    float freq    = 1.0f / powf(theta, 2.0f * (float)pair_idx / (float)head_dim);
    float angle   = (float)pos * freq;
    float cos_val = cosf(angle);
    float sin_val = sinf(angle);

    uint32_t base = seq_idx * n_heads * head_dim + head_idx * head_dim;
    uint32_t half = head_dim / 2;
    uint32_t idx0 = base + pair_idx;
    uint32_t idx1 = base + half + pair_idx;
    float x0 = __bfloat162float(input[idx0]);
    float x1 = __bfloat162float(input[idx1]);
    output[idx0] = __float2bfloat16(x0 * cos_val - x1 * sin_val);
    output[idx1] = __float2bfloat16(x0 * sin_val + x1 * cos_val);
}

// Fps-modulated streams keep fractional temporal positions, so the same
// three-section mRoPE reads them as f32 instead of ids.
__global__ void rope_mrope_f32_bf16_kernel(
    const __nv_bfloat16* input, __nv_bfloat16* output,
    uint32_t head_dim, uint32_t n_heads, uint32_t seq_len,
    float theta, const float* pos_ids,
    uint32_t sec_h, uint32_t sec_w)
{
    uint32_t pair_idx = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t head_idx = blockIdx.y;
    uint32_t seq_idx  = blockIdx.z;
    if (pair_idx >= head_dim / 2) return;

    uint32_t axis = mrope_axis_for_pair(pair_idx, sec_h, sec_w);
    float pos  = pos_ids[seq_idx * 3 + axis];

    float freq    = 1.0f / powf(theta, 2.0f * (float)pair_idx / (float)head_dim);
    float angle   = pos * freq;
    float cos_val = cosf(angle);
    float sin_val = sinf(angle);

    uint32_t base = seq_idx * n_heads * head_dim + head_idx * head_dim;
    uint32_t half = head_dim / 2;
    uint32_t idx0 = base + pair_idx;
    uint32_t idx1 = base + half + pair_idx;
    float x0 = __bfloat162float(input[idx0]);
    float x1 = __bfloat162float(input[idx1]);
    output[idx0] = __float2bfloat16(x0 * cos_val - x1 * sin_val);
    output[idx1] = __float2bfloat16(x0 * sin_val + x1 * cos_val);
}



// Decode-position variant: seq_len is always 1, pos_ids is a [3] u32 buffer
// read from device memory (so the captured graph is static across replay).
__global__ void rope_mrope_decode_bf16_kernel(
    const __nv_bfloat16* input, __nv_bfloat16* output,
    uint32_t head_dim, uint32_t n_heads,
    float theta, const uint32_t* pos_ids,
    uint32_t sec_h, uint32_t sec_w)
{
    uint32_t pair_idx = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t head_idx = blockIdx.y;
    if (pair_idx >= head_dim / 2) return;

    uint32_t axis = mrope_axis_for_pair(pair_idx, sec_h, sec_w);
    uint32_t pos  = pos_ids[axis];

    float freq    = 1.0f / powf(theta, 2.0f * (float)pair_idx / (float)head_dim);
    float angle   = (float)pos * freq;
    float cos_val = cosf(angle);
    float sin_val = sinf(angle);

    uint32_t base = head_idx * head_dim;
    uint32_t half = head_dim / 2;
    uint32_t idx0 = base + pair_idx;
    uint32_t idx1 = base + half + pair_idx;
    float x0 = __bfloat162float(input[idx0]);
    float x1 = __bfloat162float(input[idx1]);
    output[idx0] = __float2bfloat16(x0 * cos_val - x1 * sin_val);
    output[idx1] = __float2bfloat16(x0 * sin_val + x1 * cos_val);
}



// ── Vision 2D-RoPE (bf16) — Qwen3-VL vision tower ────────────────────────
//
// HF's `Qwen3VLVisionRotaryEmbedding` + `rot_pos_emb` + `apply_rotary_pos_
// emb_vision`: head_dim=64, 16 freq pairs per axis, first 16 pairs use the
// h coordinate, next 16 pairs use the w coordinate. Rotation is rotate_half
// (pair p rotates elements [p, p + head_dim/2]).
//
// pos_ids is `[seq_len, 2]` flat u32 (h, w) per token. theta defaults to
// 10000.0 for the vision tower.

__global__ void rope_vision_2d_bf16_kernel(
    const __nv_bfloat16* input, __nv_bfloat16* output,
    uint32_t head_dim, uint32_t n_heads, uint32_t seq_len,
    float theta, const uint32_t* pos_ids)
{
    uint32_t pair_idx = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t head_idx = blockIdx.y;
    uint32_t seq_idx  = blockIdx.z;
    uint32_t half = head_dim / 2;
    if (pair_idx >= half) return;

    // First half of pairs → h axis (pos_ids[seq, 0]); second half → w.
    uint32_t axis = (pair_idx < half / 2) ? 0u : 1u;
    uint32_t pair_in_axis = pair_idx < half / 2 ? pair_idx : pair_idx - (half / 2);
    uint32_t pos = pos_ids[seq_idx * 2 + axis];

    float freq  = 1.0f / powf(theta, 2.0f * (float)pair_in_axis / (float)half);
    float angle = (float)pos * freq;
    float cos_val = cosf(angle);
    float sin_val = sinf(angle);

    uint32_t base = seq_idx * n_heads * head_dim + head_idx * head_dim;
    uint32_t idx0 = base + pair_idx;
    uint32_t idx1 = base + half + pair_idx;
    float x0 = __bfloat162float(input[idx0]);
    float x1 = __bfloat162float(input[idx1]);
    output[idx0] = __float2bfloat16(x0 * cos_val - x1 * sin_val);
    output[idx1] = __float2bfloat16(x0 * sin_val + x1 * cos_val);
}

// Apply the same 2D rotary embedding to Q and K in one launch. Flattening the
// sequence/head/pair dimensions avoids launching one mostly-idle 256-thread
// block for every (sequence, head) tuple when head_dim is 64.
__global__ void rope_vision_2d_pair_bf16_kernel(
    const __nv_bfloat16* q, const __nv_bfloat16* k,
    __nv_bfloat16* q_out, __nv_bfloat16* k_out,
    uint32_t head_dim, uint32_t n_heads, uint32_t seq_len,
    float theta, const uint32_t* pos_ids)
{
    uint64_t linear = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t half = head_dim / 2;
    uint64_t total = (uint64_t)seq_len * n_heads * half;
    if (linear >= total) return;

    uint32_t pair_idx = (uint32_t)(linear % half);
    uint64_t token_head = linear / half;
    uint32_t head_idx = (uint32_t)(token_head % n_heads);
    uint32_t seq_idx = (uint32_t)(token_head / n_heads);
    uint32_t axis = pair_idx < half / 2 ? 0u : 1u;
    uint32_t pair_in_axis = pair_idx < half / 2 ? pair_idx : pair_idx - half / 2;
    uint32_t pos = pos_ids[seq_idx * 2 + axis];

    float freq = 1.0f / powf(theta, 2.0f * (float)pair_in_axis / (float)half);
    float angle = (float)pos * freq;
    float cos_val = cosf(angle);
    float sin_val = sinf(angle);

    uint64_t base = ((uint64_t)seq_idx * n_heads + head_idx) * head_dim;
    uint64_t idx0 = base + pair_idx;
    uint64_t idx1 = base + half + pair_idx;

    float q0 = __bfloat162float(q[idx0]);
    float q1 = __bfloat162float(q[idx1]);
    q_out[idx0] = __float2bfloat16(q0 * cos_val - q1 * sin_val);
    q_out[idx1] = __float2bfloat16(q0 * sin_val + q1 * cos_val);

    float k0 = __bfloat162float(k[idx0]);
    float k1 = __bfloat162float(k[idx1]);
    k_out[idx0] = __float2bfloat16(k0 * cos_val - k1 * sin_val);
    k_out[idx1] = __float2bfloat16(k0 * sin_val + k1 * cos_val);
}

// Fuse the vision QKV layout split, bias and 2D RoPE.  The explicit BF16
// rounding before rotation preserves the established two-kernel contract:
// split_qkv_bias_bf16 writes BF16 Q/K/V, then rope reads those BF16 values.
template <bool kPrecomputed>
__global__ void qkv_split_bias_vision_rope_bf16_kernel(
    const __nv_bfloat16* qkv, const __nv_bfloat16* bias,
    __nv_bfloat16* q_out, __nv_bfloat16* k_out, __nv_bfloat16* v_out,
    uint32_t head_dim, uint32_t n_heads, uint32_t seq_len,
    float theta, const uint32_t* pos_ids, const float2* rotation_table)
{
    uint64_t linear = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t half = head_dim / 2;
    const uint64_t total = (uint64_t)seq_len * n_heads * half;
    if (linear >= total) return;

    const uint32_t pair_idx = (uint32_t)(linear % half);
    const uint64_t token_head = linear / half;
    const uint32_t head_idx = (uint32_t)(token_head % n_heads);
    const uint32_t seq_idx = (uint32_t)(token_head / n_heads);
    const uint32_t width = n_heads * head_dim;
    const uint64_t qkv_row = (uint64_t)seq_idx * 3 * width;
    const uint32_t head_col = head_idx * head_dim;
    const uint32_t second = pair_idx + half;
    const uint64_t out_base = ((uint64_t)seq_idx * n_heads + head_idx) * head_dim;

    // Match split_qkv_bias_bf16's intermediate output rounding exactly.
    const __nv_bfloat16 q0_bf16 = __float2bfloat16(
        __bfloat162float(qkv[qkv_row + head_col + pair_idx]) +
        __bfloat162float(bias[head_col + pair_idx]));
    const __nv_bfloat16 q1_bf16 = __float2bfloat16(
        __bfloat162float(qkv[qkv_row + head_col + second]) +
        __bfloat162float(bias[head_col + second]));
    const __nv_bfloat16 k0_bf16 = __float2bfloat16(
        __bfloat162float(qkv[qkv_row + width + head_col + pair_idx]) +
        __bfloat162float(bias[width + head_col + pair_idx]));
    const __nv_bfloat16 k1_bf16 = __float2bfloat16(
        __bfloat162float(qkv[qkv_row + width + head_col + second]) +
        __bfloat162float(bias[width + head_col + second]));

    float sine, cosine;
    if constexpr (kPrecomputed) {
        const float2 rotation =
            rotation_table[static_cast<size_t>(seq_idx) * half + pair_idx];
        cosine = rotation.x;
        sine = rotation.y;
    } else {
        const uint32_t axis = pair_idx < half / 2 ? 0u : 1u;
        const uint32_t pair_in_axis =
            pair_idx < half / 2 ? pair_idx : pair_idx - half / 2;
        const uint32_t pos = pos_ids[seq_idx * 2 + axis];
        const float frequency =
            1.0f / powf(theta, 2.0f * static_cast<float>(pair_in_axis) /
                                   static_cast<float>(half));
        sincosf(static_cast<float>(pos) * frequency, &sine, &cosine);
    }
    const float q0 = __bfloat162float(q0_bf16);
    const float q1 = __bfloat162float(q1_bf16);
    const float k0 = __bfloat162float(k0_bf16);
    const float k1 = __bfloat162float(k1_bf16);
    q_out[out_base + pair_idx] = __float2bfloat16(q0 * cosine - q1 * sine);
    q_out[out_base + second] = __float2bfloat16(q0 * sine + q1 * cosine);
    k_out[out_base + pair_idx] = __float2bfloat16(k0 * cosine - k1 * sine);
    k_out[out_base + second] = __float2bfloat16(k0 * sine + k1 * cosine);

    v_out[out_base + pair_idx] = __float2bfloat16(
        __bfloat162float(qkv[qkv_row + 2 * width + head_col + pair_idx]) +
        __bfloat162float(bias[2 * width + head_col + pair_idx]));
    v_out[out_base + second] = __float2bfloat16(
        __bfloat162float(qkv[qkv_row + 2 * width + head_col + second]) +
        __bfloat162float(bias[2 * width + head_col + second]));
}
