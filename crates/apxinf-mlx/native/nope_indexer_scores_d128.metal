// Fused NoPE lightning indexer score kernel for H in {4, 8} heads of dimension 128.
// Grid: (32, ceil(kv_len / 16), B * L), threadgroup: (32, 1, 1).
// q: [B, L, H, 128], k: [B, kv_len, 128], w: [B, L, H] (fp32) -> out: [B, L, kv_len].
// Adapted from jundot/omlx 0.8.8 (Apache-2.0); see NOTICE.
const uint lane = thread_position_in_threadgroup.x;
const uint tile = threadgroup_position_in_grid.y;
const uint bl = threadgroup_position_in_grid.z;

const uint B = q_shape[0];
const uint L = q_shape[1];
const uint kv_len = k_shape[1];
if (bl >= B * L) return;

const uint b = bl / L;
const uint l = bl % L;
const uint k_start = tile * 16;
if (k_start >= kv_len) return;

const uint q_pos = uint(q_offset[0]) + l;

float qh[H][4];
float wh[H];
const uint q_base = (bl * H) * 128 + lane * 4;
for (uint h = 0; h < H; ++h) {
    for (uint i = 0; i < 4; ++i) {
        qh[h][i] = float(q[q_base + h * 128 + i]);
    }
    wh[h] = w[bl * H + h];
}

const uint k_end = min(k_start + 16, kv_len);
const uint k_batch_base = b * kv_len * 128;
const uint out_base = bl * kv_len;

for (uint kp = k_start; kp < k_end; ++kp) {
    if (kp > q_pos) {
        if (lane == 0) {
            out[out_base + kp] = T_OUT(sentinel[0]);
        }
        continue;
    }
    const uint k_off = k_batch_base + kp * 128 + lane * 4;
    float k0 = float(k[k_off + 0]);
    float k1 = float(k[k_off + 1]);
    float k2 = float(k[k_off + 2]);
    float k3 = float(k[k_off + 3]);

    float d[H];
    for (uint h = 0; h < H; ++h) {
        d[h] = simd_sum(
            fma(qh[h][0], k0, fma(qh[h][1], k1, fma(qh[h][2], k2, qh[h][3] * k3))));
    }

    if (lane == 0) {
        float sc = (d[0] > 0.0f ? d[0] : 0.0f) * wh[0]
                 + (d[1] > 0.0f ? d[1] : 0.0f) * wh[1]
                 + (d[2] > 0.0f ? d[2] : 0.0f) * wh[2]
                 + (d[3] > 0.0f ? d[3] : 0.0f) * wh[3];
        for (uint h = 4; h < H; ++h) {
            sc += (d[h] > 0.0f ? d[h] : 0.0f) * wh[h];
        }
        out[out_base + kp] = T_OUT(sc);
    }
}
