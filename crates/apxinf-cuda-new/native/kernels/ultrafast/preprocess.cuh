// SPDX-License-Identifier: Apache-2.0
// Adapted from UltraFast Embodied. See VENDOR.md for changes.
#include <cuda_bf16.h>
namespace uf::io {
using bf = __nv_bfloat16;
// OpenCV INTER_AREA upscale, uint8 separable fixed-point resize (11-bit weights).
__device__ __forceinline__ int row(const unsigned char *p, int a) {
  return (p[0] * (2048 - a) + p[3] * a) >> 4;
}
__global__ void image(const unsigned char *src, const int2 *xy, const bf *lut, bf *dst) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  int patch = i / 768, c = i / 256 % 3;
  int u = (patch / 4 % 8) * 2 + patch % 2, v = (patch / 32 % 8) * 2 + (patch / 2) % 2;
  int2 x = xy[16 * u + i % 16], y = xy[16 * v + i / 16 % 16];
  // Device-resident resize tables must not allow an invalid gather.
  x.x = max(0, min(x.x, 254));
  y.x = max(0, min(y.x, 254));
  x.y = max(0, min(x.y, 2048));
  y.y = max(0, min(y.y, 2048));
  const auto *p = src + ((patch / 256 * 256 + y.x) * 256 + x.x) * 3 + c;
  int val = (((row(p, x.y) * (2048 - y.y)) >> 16) + ((row(p + 768, x.y) * y.y) >> 16) + 2) >> 2;
  int j = patch * 1536 + c * 512 + i % 256;
  dst[j] = dst[j + 256] = lut[val];
}
__global__ void state(const float *s, const double *bounds, bf *d) {
  int i = threadIdx.x;
  float v = 0;
  if (i < 8) {
    float z = (s[i] - bounds[i]) / (bounds[8 + i] - bounds[i]);
    v = fminf(1.f, fmaxf(-1.f, 2 * z - 1));
  }
  d[i] = __float2bfloat16(v);
}
__global__ void decode(const bf *x, const double *b, float *out) {
  int i = threadIdx.x;
  if (i >= 112) return;
  int d = i % 7;
  float a = __bfloat162float(x[i / 7 * 132 + d]);
  if (!isfinite(a)) {
    out[i] = a;
    return;
  }
  float r = (fminf(1.f, fmaxf(-1.f, a)) + 1.f) * 0.5f;
  // Match the two FP64 range operations before the public FP32 readout.
  out[i] = __double2float_rn(__dadd_rn(__dmul_rn((double)r, b[d + 7] - b[d]), b[d]));
}
}  // namespace uf::io
