// Retention-discounted wide-residual stream write.
// Grid: (ceil(D/tg)*tg, N, 1), threadgroup: (min(256, D), 1, 1).
// streams: [N, S, D], update: [N, D] -> out: [N, S, D].
// Adapted from jundot/omlx 0.8.8 (Apache-2.0); see NOTICE.
const uint tid = thread_position_in_threadgroup.x;
const uint col = thread_position_in_grid.x;
const uint row = thread_position_in_grid.y;
const uint N = streams_shape[0];
const uint S = streams_shape[1];
const uint D = streams_shape[2];

threadgroup float w_sh[8];
threadgroup float ret_sh[8];
if (tid < S && S <= 8) {
    const float mf = max_forget[0];
    w_sh[tid] = 2.0f / (1.0f + exp(-write_logit[tid]));
    ret_sh[tid] = 1.0f - mf / (1.0f + exp(retention_logit[tid]));
}
threadgroup_barrier(mem_flags::mem_threadgroup);

if (row >= N || col >= D) return;

const float u = float(update[row * D + col]);
const uint base = row * S * D + col;
if (S <= 8) {
    for (uint s = 0; s < S; ++s) {
        float x = float(streams[base + s * D]);
        out[base + s * D] = T_IO(fma(u, w_sh[s], x * ret_sh[s]));
    }
} else {
    const float mf = max_forget[0];
    for (uint s = 0; s < S; ++s) {
        float w = 2.0f / (1.0f + exp(-write_logit[s]));
        float ret = 1.0f - mf / (1.0f + exp(retention_logit[s]));
        float x = float(streams[base + s * D]);
        out[base + s * D] = T_IO(fma(u, w, x * ret));
    }
}
