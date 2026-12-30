// Pointwise prefill transforms; no attention provider, recipe or candidate changes.
#include "../../framework/runtime_internal.h"
#include "../../include/apxinf_cuda/types.h"
#include "../../kernels/custom/attention_gates_f16.h"
#include <cstdint>
#include <string>
namespace {
using apxinf::framework::Failure;
using apxinf::framework::abi_boundary;
void check(int status, const char* what) {
  if (status != 0)
    throw Failure(APXINF_STATUS_PROVIDER_ERROR,
                  std::string(what) + " failed with status " + std::to_string(status));
}
}

extern "C" apxinf_status_t apxinf_attention_gate_quantized_f16(
    apxinf_runtime_t runtime, void* data, const void* gate, void* quantized,
    int64_t count, float scale, void* stream) {
  return abi_boundary([&] {
    if (!runtime) throw Failure(APXINF_STATUS_INVALID_ARGUMENT, "null gate runtime");
    check(apxinf::cuda_new::attention_f16::apply_output_gate_quantized(
        data, gate, quantized, count, scale, static_cast<cudaStream_t>(stream)),
        "half output gate with static FP8 quantization");
  });
}

extern "C" apxinf_status_t apxinf_attention_split_gate_norm_f16(
    apxinf_runtime_t runtime, const void* fused, const void* weight,
    void* query, void* gate, int rows, float epsilon, void* stream) {
  return abi_boundary([&] {
    if (!runtime) throw Failure(APXINF_STATUS_INVALID_ARGUMENT, "null split norm runtime");
    check(apxinf::cuda_new::attention_f16::split_query_and_gate_norm(
        fused, weight, query, gate, rows, epsilon, static_cast<cudaStream_t>(stream)),
        "half query/gate split with head RMS normalization");
  });
}
