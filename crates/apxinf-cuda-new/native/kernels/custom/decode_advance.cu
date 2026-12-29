// Whisper decode-loop conditioning.
//
// One device step that closes a CUDA 13 WHILE conditional body: it consumes the
// argmax the body just produced, appends it to the run's token list, advances
// the device position row and every layer's attention metadata, and decides
// whether the enclosing conditional runs the body again. Doing this on the
// device removes the per-step host round trip (position / metadata publish plus
// the token read-back) that the python-side replay loop needed.

#include <apxinf_cuda/whisper_frontend.h>
#include <apxinf_cuda/whisper_shape.h>

#include "../../framework/runtime_internal.h"

#include <cuda_runtime.h>

#include <climits>
#include <cstdint>

namespace {

constexpr int kMaxDecodeTokens = APXINF_WHISPER_MAX_TARGET_POSITIONS;

// Host-mapped control block. The layout (four int32 words then the token run)
// lives in whisper_shape.h so this kernel, argmax_advance_kernel and the Rust
// host mapping cannot drift apart; the device only touches `count`, `stop` and
// `tokens`.
using DecodeAdvanceCtrl = apxinf_whisper_decode_ctrl_t;

__global__ void decode_advance_kernel(cudaGraphConditionalHandle handle,
                                      int32_t* __restrict__ pos_ids,
                                      int32_t* const* __restrict__ ordered,
                                      int32_t layers,
                                      const int32_t* __restrict__ index,
                                      DecodeAdvanceCtrl* __restrict__ ctrl,
                                      int32_t eos) {
  if (blockIdx.x != 0 || threadIdx.x != 0) return;
  // A straight-line K-step block keeps executing after the run stopped.  The
  // freeze keeps those steps from appending a token, moving the position row
  // or moving the attention words, so only the run up to the stop is visible.
  if (ctrl->stop || ctrl->limit <= 0 || ctrl->count < 0) {
    if (handle != 0) {
      __threadfence_system();
      cudaGraphSetConditional(handle, 0u);
    }
    return;
  }
  const int32_t token = index[0];
  int32_t count = ctrl->count;
  if (count >= 0 && count < kMaxDecodeTokens) ctrl->tokens[count] = token;
  count += 1;
  ctrl->count = count;
  // `start_position` is the row this first body iteration consumes, and
  // `count` is 1-based here, so this is the row the body just used.
  const int32_t position = ctrl->start_position + count - 1;
  // Next iteration's row, and the matching attention words, exactly as the
  // host-loop arm publishes them before each replay.
  pos_ids[0] = position + 1;
  const int32_t valid = position + 2;
  for (int32_t layer = 0; layer < layers; ++layer) {
    int32_t* words = ordered[layer];
    words[0] = valid;
    words[1] = position + 1;
  }
  const bool stop = token == eos || count >= ctrl->limit;
  ctrl->stop = stop ? 1 : 0;
  // Publish every word above before the conditional reads the handle: the
  // token list is host memory, so the fence must be system-wide, and it must
  // come before the handle is written.
  __threadfence_system();
  // Only a WHILE body's last step carries a handle; every step of a
  // straight-line block passes zero.
  if (handle != 0) cudaGraphSetConditional(handle, stop ? 0u : 1u);
}

}  // namespace

extern "C" apxinf_status_t apxinf_whisper_decode_advance_launch(
    apxinf_runtime_t runtime, uint64_t handle, int32_t eos,
    const apxinf_whisper_decode_advance_bindings_t* bindings) {
  return apxinf::framework::abi_boundary([&] {
    if (runtime == nullptr || bindings == nullptr ||
        bindings->pos_ids == nullptr || bindings->index == nullptr ||
        bindings->ctrl == nullptr || bindings->layers <= 0 ||
        bindings->layers > INT32_MAX || bindings->ordered == nullptr) {
      throw apxinf::framework::Failure(APXINF_STATUS_INVALID_ARGUMENT,
                                       "invalid Whisper decode advance bindings");
    }
    if (reinterpret_cast<uintptr_t>(bindings->pos_ids) % alignof(int32_t) != 0 ||
        reinterpret_cast<uintptr_t>(bindings->index) % alignof(int32_t) != 0 ||
        reinterpret_cast<uintptr_t>(bindings->ctrl) % alignof(DecodeAdvanceCtrl) != 0 ||
        reinterpret_cast<uintptr_t>(bindings->ordered) % alignof(int32_t*) != 0) {
      throw apxinf::framework::Failure(APXINF_STATUS_INVALID_ARGUMENT,
                                       "misaligned Whisper decode advance buffer");
    }
    apxinf::framework::check_cuda(cudaSetDevice(runtime->device));
    const auto stream = static_cast<cudaStream_t>(bindings->stream);
    decode_advance_kernel<<<1, 1, 0, stream>>>(
        static_cast<cudaGraphConditionalHandle>(handle),
        static_cast<int32_t*>(bindings->pos_ids),
        static_cast<int32_t* const*>(bindings->ordered),
        static_cast<int32_t>(bindings->layers),
        static_cast<const int32_t*>(bindings->index),
        static_cast<DecodeAdvanceCtrl*>(bindings->ctrl), eos);
    apxinf::framework::check_cuda(cudaGetLastError());
  });
}

extern "C" apxinf_status_t apxinf_whisper_while_graph_create(
    apxinf_runtime_t runtime, void** parent_out, void** body_out,
    uint64_t* handle_out) {
  return apxinf::framework::abi_boundary([&] {
    if (runtime == nullptr || parent_out == nullptr || body_out == nullptr ||
        handle_out == nullptr) {
      throw apxinf::framework::Failure(APXINF_STATUS_INVALID_ARGUMENT,
                                       "null WHILE graph output");
    }
    apxinf::framework::check_cuda(cudaSetDevice(runtime->device));
    cudaGraph_t parent = nullptr;
    apxinf::framework::check_cuda(cudaGraphCreate(&parent, 0));
    cudaGraphConditionalHandle handle = 0;
    cudaError_t status =
        cudaGraphConditionalHandleCreate(&handle, parent, 1,
                                         cudaGraphCondAssignDefault);
    if (status != cudaSuccess) {
      cudaGraphDestroy(parent);
      apxinf::framework::check_cuda(status);
    }
    cudaGraphNode_t node = nullptr;
    cudaGraphNodeParams params = {};
    params.type = cudaGraphNodeTypeConditional;
    params.conditional.handle = handle;
    params.conditional.type = cudaGraphCondTypeWhile;
    params.conditional.size = 1;
    status = cudaGraphAddNode(&node, parent, nullptr, nullptr, 0, &params);
    cudaGraph_t body =
        status == cudaSuccess && params.conditional.phGraph_out != nullptr
            ? params.conditional.phGraph_out[0]
            : nullptr;
    if (status != cudaSuccess || body == nullptr) {
      cudaGraphDestroy(parent);
      apxinf::framework::check_cuda(status);
      throw apxinf::framework::Failure(APXINF_STATUS_CUDA_ERROR,
                                       "WHILE conditional produced no body graph");
    }
    *parent_out = parent;
    *body_out = body;
    *handle_out = static_cast<uint64_t>(handle);
  });
}

extern "C" apxinf_status_t apxinf_whisper_graph_audit(void* graph,
                                                       int64_t* nodes_out,
                                                       int64_t* memcpy_out) {
  return apxinf::framework::abi_boundary([&] {
    if (graph == nullptr || nodes_out == nullptr || memcpy_out == nullptr) {
      throw apxinf::framework::Failure(APXINF_STATUS_INVALID_ARGUMENT,
                                       "null graph audit argument");
    }
    const auto target = static_cast<cudaGraph_t>(graph);
    size_t count = 0;
    apxinf::framework::check_cuda(cudaGraphGetNodes(target, nullptr, &count));
    cudaGraphNode_t* nodes = nullptr;
    if (count > 0) {
      nodes = new cudaGraphNode_t[count];
      const cudaError_t listed = cudaGraphGetNodes(target, nodes, &count);
      if (listed != cudaSuccess) {
        delete[] nodes;
        apxinf::framework::check_cuda(listed);
      }
    }
    int64_t memcpys = 0;
    for (size_t index = 0; index < count; ++index) {
      cudaGraphNodeType type;
      if (cudaGraphNodeGetType(nodes[index], &type) != cudaSuccess) continue;
      if (type == cudaGraphNodeTypeMemcpy) memcpys += 1;
    }
    delete[] nodes;
    *nodes_out = static_cast<int64_t>(count);
    *memcpy_out = memcpys;
  });
}
