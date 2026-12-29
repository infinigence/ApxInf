#include <cuda_runtime.h>
#include <cstdint>

namespace apxinf::cuda_new::planar_swiglu {

// Invert the packed [tile, k_tile, rank, projection, panel, k, n]
// permutation into the dense GEMM's [input, output] BF16 weight matrices.
template <int Columns, int Depth, int DepthTile, bool Paired>
__global__ void unpack(const uint16_t* packed, uint16_t* first, uint16_t* second) {
    constexpr int projections = Paired ? 2 : 1;
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= Columns * Depth * projections) return;

    int offset = index;
    const int n_lane = offset % 64;
    offset /= 64;
    const int k_lane = offset % DepthTile;
    offset /= DepthTile;
    const int panel = offset % 2;
    offset /= 2;
    const int projection = offset % projections;
    offset /= projections;
    const int rank = offset % 2;
    offset /= 2;
    const int k_tile = offset % (Depth / DepthTile);
    const int tile = offset / (Depth / DepthTile);
    const int n = tile * 256 + rank * 128 + panel * 64 + n_lane;
    const int k = k_tile * DepthTile + k_lane;
    (projection == 0 ? first : second)[k * Columns + n] = packed[index];
}

}  // namespace apxinf::cuda_new::planar_swiglu

extern "C" cudaError_t apxinf_planar_swiglu_unpack(
    const uint16_t* pair, const uint16_t* down, uint16_t* gate,
    uint16_t* up, uint16_t* dense_down, cudaStream_t stream) {
    using apxinf::cuda_new::planar_swiglu::unpack;
    constexpr int threads = 256;
    constexpr int elements = 9728 * 2560;
    static_assert(elements % threads == 0);
    unpack<9728, 2560, 64, true><<<2 * elements / threads, threads, 0, stream>>>(pair, gate, up);
    if (const auto status = cudaGetLastError(); status != cudaSuccess) return status;
    unpack<2560, 9728, 128, false><<<elements / threads, threads, 0, stream>>>(down, dense_down, nullptr);
    return cudaGetLastError();
}
