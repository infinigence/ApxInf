// Grouped RMSNorm with SiLU gating before normalization (group size 64).
// Grid: (32, grid_y, N), threadgroup: (32, tg_y, 1).
// x, gate: [N, G, 64], weight: [G * 64], eps: [1] -> out: [N, G, 64].
// Adapted from jundot/omlx 0.8.8 (Apache-2.0); see NOTICE.
const uint lane = thread_position_in_grid.x;
const uint g = thread_position_in_grid.y;
const uint row = thread_position_in_grid.z;
const uint N = x_shape[0];
const uint G = x_shape[1];
if (row >= N || g >= G) return;

const uint base = (row * G + g) * 64;
const uint wbase = g * 64;

float x0 = float(x[base + lane]);
float g0 = float(gate[base + lane]);
float v0 = x0 * (g0 / (1.0f + exp(-g0)));

float x1 = float(x[base + lane + 32]);
float g1 = float(gate[base + lane + 32]);
float v1 = x1 * (g1 / (1.0f + exp(-g1)));

float sq = simd_sum(v0 * v0 + v1 * v1);
float inv_rms = rsqrt(sq * (1.0f / 64.0f) + eps[0]);

out[base + lane] = T_IO(v0 * inv_rms * float(weight[wbase + lane]));
out[base + lane + 32] = T_IO(v1 * inv_rms * float(weight[wbase + lane + 32]));
