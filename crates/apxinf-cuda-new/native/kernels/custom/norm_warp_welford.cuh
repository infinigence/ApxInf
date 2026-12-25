#pragma once
// Four-element lane groups, then a warp and four-warp Welford tree.
// Reduction order follows PyTorch CUDA LayerNorm at 08187d9e.
// See native/vendor/pytorch/LICENSE.
namespace apxinf::norm::kernels {
using Bf16 = __nv_bfloat16;
struct Stats { float mean, m2, n; };
__device__ Stats merge(Stats a, Stats b) {
    float count = a.n + b.n;
    if (count == 0.f) return {};
    float reciprocal = 1.f / count;
    float wa = a.n * reciprocal;
    float wb = b.n * reciprocal;
    float delta = b.mean - a.mean;
    return {wa*a.mean + wb*b.mean, a.m2+b.m2+delta*delta*a.n*wb, count};
}

__global__ void warp_welford_layer_norm(const Bf16* x, const Bf16* weight, const Bf16* bias,
                           Bf16* y, int width, float eps) {
    x += int64_t(blockIdx.x) * width;
    y += int64_t(blockIdx.x) * width;
    const int lane = threadIdx.x % 32;
    const int warp = threadIdx.x / 32;
    __shared__ Stats by_warp[32];
    __shared__ float row_mean, row_rstd;
    Stats local{};
    for (int i = threadIdx.x; i < width / 4; i += blockDim.x) {
        for (int c = 0; c < 4; ++c) {
            float value = __bfloat162float(x[4*i+c]);
            float diff = value - local.mean;
            local.n += 1.f;
            local.mean += diff * (1.f/local.n);
            local.m2 += diff * (value-local.mean);
        }
    }
    for (int step = 16; step; step /= 2) {
        Stats other{__shfl_down_sync(0xffffffffu, local.mean, step),
                    __shfl_down_sync(0xffffffffu, local.m2, step),
                    __shfl_down_sync(0xffffffffu, local.n, step)};
        local = merge(local,other);
    }
    if (!lane) by_warp[warp] = local;
    __syncthreads();
    for (int gap = blockDim.x / 64; gap; gap /= 2) {
        if (!lane && warp < gap) by_warp[warp] = merge(by_warp[warp], by_warp[warp+gap]);
        __syncthreads();
    }
    if (!threadIdx.x) {
        row_mean = by_warp[0].mean;
        row_rstd = rsqrtf(by_warp[0].m2 / float(width) + eps);
    }
    __syncthreads();
    for (int i = threadIdx.x; i < width; i += blockDim.x) {
        const float normalized = row_rstd * (__bfloat162float(x[i]) - row_mean);
        y[i] = __float2bfloat16(__bfloat162float(weight[i])*normalized+__bfloat162float(bias[i]));
    }
}
}
