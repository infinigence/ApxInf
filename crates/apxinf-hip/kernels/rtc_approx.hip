// RLinf-style approximate RTC Euler update for π0.5 (`apxinf_hip::native`):
// BF16 storage, F32 math, one rounding per stored output, capturable by HIP Graph.
//
// Matches RLinf's `rlinf/models/embodiment/openpi/sampling/rtc_guidance.py`
// (`sample_actions_with_rtc_guidance`, flow_ode):
//   x0_pred = x_t - t * v_t
//   x1_pred = x_t + (1 - t) * v_t
//   x_t_mean = (1 - t_next) * x0_pred + t_next * x1_pred = x_t + dt * v_t
//   x_t_next = x_t_mean + guidance_scale * (target - x_t_mean) * mask[row]
//
// `guidance_scale` is read from device memory (`const float*`) so a captured
// HIP Graph replays across varying `guidance_clip` values without re-capturing
// (scalar kernel args are baked into graph nodes at capture time).

#include "common.h"

namespace {

using namespace apxinf_hip;
using bf16 = uint16_t;

__device__ __forceinline__ float ld(const bf16* p, int64_t i) { return bf16_to_f32(p[i]); }
inline const bf16* in(const void* p) { return static_cast<const bf16*>(p); }
inline bf16* out(void* p) { return static_cast<bf16*>(p); }

__global__ void rtc_approx_euler_kernel(const bf16* x, const bf16* v, const bf16* target,
                                        const bf16* mask, bf16* y, int64_t rows, int cols,
                                        float dt, const float* guidance_scale) {
  const float scale = *guidance_scale;
  const int64_t count = rows * cols;
  for (int64_t i = global_index(); i < count; i += grid_stride()) {
    const float x_mean = ld(x, i) + dt * ld(v, i);
    const float m = ld(mask, i / cols);
    const float corrected = x_mean + scale * (ld(target, i) - x_mean) * m;
    y[i] = f32_to_bf16(corrected);
  }
}

}  // namespace

extern "C" int apxinf_hip_native_rtc_approx_euler(const void* x, const void* v, const void* target,
                                                  const void* mask, void* y, int64_t rows, int cols,
                                                  float dt, const float* guidance_scale,
                                                  void* stream) {
  if (rows <= 0 || cols <= 0 || guidance_scale == nullptr) return kInvalidArgument;
  const int64_t count = rows * cols;
  rtc_approx_euler_kernel<<<grid_for(count, kElementwiseBlock), kElementwiseBlock, 0, as_stream(stream)>>>(
      in(x), in(v), in(target), in(mask), out(y), rows, cols, dt, guidance_scale);
  return last_launch_status();
}
