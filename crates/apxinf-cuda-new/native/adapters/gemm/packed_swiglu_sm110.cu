#include "../../kernels/gemm/packed_swiglu_sm110.cuh"

#if CUDART_VERSION >= 13000
namespace {

struct CaptureFrontier {
    unsigned long long id{};
    cudaGraphNode_t node{};
};

cudaError_t capture_frontier(cudaStream_t stream, CaptureFrontier* frontier) {
    *frontier = {};
    cudaStreamCaptureStatus status;
    const cudaGraphNode_t* nodes = nullptr;
    const cudaGraphEdgeData* edges = nullptr;
    size_t count = 0;
    unsigned long long id = 0;
    auto rc = cudaStreamGetCaptureInfo(stream, &status, &id, nullptr, &nodes, &edges, &count);
    if (rc != cudaSuccess) return rc;
    if (status == cudaStreamCaptureStatusActive && count == 1 && edges &&
        edges[0].type == cudaGraphDependencyTypeDefault &&
        edges[0].from_port == 0 && edges[0].to_port == 0) {
        *frontier = {id, nodes[0]};
    }
    return cudaSuccess;
}

// Only the next launch can see this replacement. Its prologue must touch
// immutable storage only, then wait before accessing any mutable buffer.
cudaError_t depend_on_launch(cudaStream_t stream, cudaGraphNode_t node) {
    cudaGraphEdgeData edge{};
    edge.type = cudaGraphDependencyTypeProgrammatic;
    edge.from_port = cudaGraphKernelNodePortLaunchCompletion;
    return cudaStreamUpdateCaptureDependencies(stream, &node, &edge, 1,
                                                cudaStreamSetCaptureDependencies);
}

struct CapturedModulation {
    CaptureFrontier frontier;
    const void* output{};
};
thread_local CapturedModulation last_modulation;

}  // namespace
#endif

extern "C" cudaError_t apxinf_packed_swiglu_fill_sm110(
    unsigned short* lut, cudaStream_t stream) {
    packed_swiglu_gate::fill<<<256, 256, 0, stream>>>(lut);
    return cudaGetLastError();
}

extern "C" cudaError_t apxinf_packed_swiglu_m10_k768_n3072_sm110(
    const __nv_bfloat16* input, const uint4* gate_up, const uint4* down,
    const unsigned short* lut, const __nv_bfloat16* gate_bias,
    const __nv_bfloat16* up_bias, const __nv_bfloat16* down_bias,
    __nv_bfloat16* product, float* partial, const __nv_bfloat162* residual,
    const __nv_bfloat162* gate_style, const __nv_bfloat162* scale,
    const __nv_bfloat162* shift, __nv_bfloat162* hidden,
    __nv_bfloat162* modulated, float eps, cudaStream_t stream) {
#if CUDART_VERSION >= 13000
    CaptureFrontier before_gate;
    auto rc = capture_frontier(stream, &before_gate);
    if (rc != cudaSuccess) return rc;
    const auto producer = last_modulation;
    last_modulation = {};
    if (before_gate.node && before_gate.id == producer.frontier.id &&
        before_gate.node == producer.frontier.node && input == producer.output) {
        rc = depend_on_launch(stream, before_gate.node);
        if (rc != cudaSuccess) return rc;
    }
#endif
    packed_swiglu_gate::gate_up_codec<false><<<96, 128, 0, stream>>>(
        {input, gate_up, lut}, gate_bias, up_bias, product, nullptr, nullptr);
    auto status = cudaGetLastError();
    if (status != cudaSuccess) return status;
#if CUDART_VERSION >= 13000
    CaptureFrontier before_down;
    status = capture_frontier(stream, &before_down);
    if (status != cudaSuccess) return status;
    if (before_down.node) {
        status = depend_on_launch(stream, before_down.node);
        if (status != cudaSuccess) return status;
        packed_swiglu_down::down_codec<<<dim3(24, 3), 64, 0, stream>>>({product, down}, partial);
        status = cudaGetLastError();
    } else
#endif
    {
        cudaLaunchAttribute dependency{};
        dependency.id = cudaLaunchAttributeProgrammaticStreamSerialization;
        dependency.val.programmaticStreamSerializationAllowed = 1;
        cudaLaunchConfig_t config{};
        config.gridDim = dim3(24, 3);
        config.blockDim = dim3(64);
        config.stream = stream;
        config.attrs = &dependency;
        config.numAttrs = 1;
        status = cudaLaunchKernelEx(&config, packed_swiglu_down::down_codec,
            packed_swiglu_down::Plan{product, down}, partial);
    }
    if (status != cudaSuccess) return status;
    using namespace packed_swiglu_down;
    modulate_packed_down<<<kResidualRows, kResidualThreads, 0, stream>>>(
        residual, partial, down_bias, gate_style + kResidualWidth, scale,
        shift, hidden, modulated, kResidualWidth, eps);
    return cudaGetLastError();
}

extern "C" cudaError_t apxinf_gated_rms_modulated_sm110(
    const __nv_bfloat162* branch, const __nv_bfloat162* residual,
    const __nv_bfloat162* gate_style, const __nv_bfloat162* scale,
    const __nv_bfloat162* shift, __nv_bfloat162* hidden, __nv_bfloat162* modulated,
    float eps, cudaStream_t stream) {
    using namespace packed_swiglu_down;
    modulate_dense_residual<<<kResidualRows, kResidualThreads, 0, stream>>>(
        residual, branch, gate_style + kResidualWidth, scale, shift, hidden,
        modulated, kResidualWidth, eps);
    auto status = cudaGetLastError();
#if CUDART_VERSION >= 13000
    last_modulation = {};
    if (status == cudaSuccess) {
        status = capture_frontier(stream, &last_modulation.frontier);
        if (last_modulation.frontier.node) last_modulation.output = modulated;
    }
#endif
    return status;
}
