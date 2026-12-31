// Fused single-step K=4 depthwise convolution and 3-row history shift.
// One thread per channel; supports strided prefix input without copy.
// Grid: (C, 1, 1), threadgroup: (64, 1, 1).
// Adapted from EngineTailor (MIT) and qhy991/metalinfer (Apache-2.0); see NOTICE.
const uint c = thread_position_in_grid.x;
const uint h = c * uint(history_strides[2]);
const uint row = uint(history_strides[1]);
const uint w = c * uint(weight_strides[0]);
const uint tap = uint(weight_strides[1]);
const T x0 = history[h];
const T x1 = history[h + row];
const T x2 = history[h + 2 * row];
const T x3 = current[c * uint(current_strides[2])];

float acc = 0.0f;
acc += float(x0) * float(weight[w]);
acc += float(x1) * float(weight[w + tap]);
acc += float(x2) * float(weight[w + 2 * tap]);
acc += float(x3) * float(weight[w + 3 * tap]);
raw[c] = T(acc);
next_history[c] = x1;
next_history[C + c] = x2;
next_history[2 * C + c] = x3;
