// Tanh-clamped squared ReLU activation: relu(T_IO(scale * tanh(x / scale)))^2.
// Adapted from jundot/omlx 0.8.8 (Apache-2.0); see NOTICE.
const uint idx = thread_position_in_grid.x;
const uint total = x_shape[0];
if (idx >= total) return;

const float sc = clamp_scale[0];
float xv = float(x[idx]);
float clamped = float(T_IO(sc * tanh(xv / sc)));
float r = clamped > 0.0f ? clamped : 0.0f;
out[idx] = T_IO(r * r);
