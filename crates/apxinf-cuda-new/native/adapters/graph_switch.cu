#include <algorithm>
#include <cstdint>
#include <cuda_runtime.h>
#include <functional>
#include <memory>
#include <new>

#include "../kernels/custom/graph_condition.cuh"

extern "C" cudaError_t apxinf_graph_switch_handle(cudaGraph_t graph, uint64_t* handle) {
#if CUDART_VERSION >= 13000
    cudaGraphConditionalHandle value{};
    const auto status = cudaGraphConditionalHandleCreate(&value, graph, 0, 0);
    if (status == cudaSuccess) *handle = value;
    return status;
#else
    return cudaErrorNotSupported;
#endif
}

extern "C" cudaError_t apxinf_graph_capture_into(cudaStream_t stream, cudaGraph_t graph) {
#if CUDART_VERSION >= 13000
    size_t count = 0;
    auto status = cudaGraphGetNodes(graph, nullptr, &count);
    if (status != cudaSuccess) return status;
    if (count == 0) {
        return cudaStreamBeginCaptureToGraph(stream, graph, nullptr, nullptr, 0,
                                             cudaStreamCaptureModeThreadLocal);
    }
    std::unique_ptr<cudaGraphNode_t[]> nodes(new (std::nothrow) cudaGraphNode_t[count]);
    if (!nodes) return cudaErrorMemoryAllocation;
    status = cudaGraphGetNodes(graph, nodes.get(), &count);
    if (status != cudaSuccess) return status;
    return cudaStreamBeginCaptureToGraph(stream, graph, nodes.get(), nullptr, count,
                                         cudaStreamCaptureModeThreadLocal);
#else
    return cudaErrorNotSupported;
#endif
}

extern "C" cudaError_t apxinf_graph_switch_select(cudaStream_t stream, uint64_t handle,
                                                 const int32_t* selector, int32_t first,
                                                 int32_t last) {
#if CUDART_VERSION >= 13000
    select_branch<<<1, 1, 0, stream>>>(handle, selector, first, last);
    return cudaPeekAtLastError();
#else
    return cudaErrorNotSupported;
#endif
}

extern "C" cudaError_t apxinf_graph_while_test(cudaStream_t stream, uint64_t handle,
                                              const int32_t* predicate) {
#if CUDART_VERSION >= 13000
    test_loop_condition<<<1, 1, 0, stream>>>(handle, predicate);
    return cudaPeekAtLastError();
#else
    return cudaErrorNotSupported;
#endif
}

static cudaError_t add_conditional(cudaGraph_t graph, uint64_t handle, bool loop,
                                   unsigned count, cudaGraph_t* bodies) {
#if CUDART_VERSION >= 13000
    size_t num_nodes = 0;
    auto status = cudaGraphGetNodes(graph, nullptr, &num_nodes);
    if (status != cudaSuccess) return status;
    std::unique_ptr<cudaGraphNode_t[]> nodes(new (std::nothrow) cudaGraphNode_t[num_nodes]);
    if (!nodes) return cudaErrorMemoryAllocation;
    status = cudaGraphGetNodes(graph, nodes.get(), &num_nodes);
    if (status != cudaSuccess) return status;
    size_t num_edges = 0;
    status = cudaGraphGetEdges(graph, nullptr, nullptr, nullptr, &num_edges);
    if (status != cudaSuccess) return status;
    if (num_edges != 0) {
        std::unique_ptr<cudaGraphNode_t[]> from(new (std::nothrow) cudaGraphNode_t[num_edges]);
        std::unique_ptr<cudaGraphNode_t[]> to(new (std::nothrow) cudaGraphNode_t[num_edges]);
        std::unique_ptr<cudaGraphEdgeData[]> edges(new (std::nothrow) cudaGraphEdgeData[num_edges]);
        if (!from || !to || !edges) return cudaErrorMemoryAllocation;
        status = cudaGraphGetEdges(graph, from.get(), to.get(), edges.get(), &num_edges);
        if (status != cudaSuccess) return status;
        // A full-completion path to another dependency makes this edge redundant.
        // Programmatic edges do not imply their producer has completed.
        size_t completed = 0;
        for (size_t i = 0; i < num_edges; ++i) {
            const auto& edge = edges[i];
            if (edge.type == cudaGraphDependencyTypeDefault && edge.from_port == 0 &&
                edge.to_port == 0) {
                from[completed++] = from[i];
            }
        }
        auto less = std::less<cudaGraphNode_t>{};
        std::sort(from.get(), from.get() + completed, less);
        const auto end = std::remove_if(nodes.get(), nodes.get() + num_nodes, [&](auto node) {
            return std::binary_search(from.get(), from.get() + completed, node, less);
        });
        num_nodes = static_cast<size_t>(end - nodes.get());
    }
    cudaGraphNodeParams params{};
    params.type = cudaGraphNodeTypeConditional;
    params.conditional.handle = handle;
    params.conditional.type = loop ? cudaGraphCondTypeWhile : cudaGraphCondTypeSwitch;
    params.conditional.size = count;
    cudaGraphNode_t node{};
    status = cudaGraphAddNode(&node, graph, nodes.get(), nullptr, num_nodes, &params);
    if (status != cudaSuccess) return status;
    for (unsigned i = 0; i != count; ++i) bodies[i] = params.conditional.phGraph_out[i];
    return cudaSuccess;
#else
    return cudaErrorNotSupported;
#endif
}

extern "C" cudaError_t apxinf_graph_switch_add(cudaGraph_t graph, uint64_t handle,
                                              unsigned count, cudaGraph_t* bodies) {
    return add_conditional(graph, handle, false, count, bodies);
}

extern "C" cudaError_t apxinf_graph_while_add(cudaGraph_t graph, uint64_t handle,
                                             cudaGraph_t* body) {
    return add_conditional(graph, handle, true, 1, body);
}
