// SPDX-License-Identifier: Apache-2.0

#include "../../include/apxinf_cuda/moe.h"
#include "../../framework/runtime_internal.h"

using apxinf::framework::Failure;

namespace {
[[noreturn]] void unsupported() {
  throw Failure(
      APXINF_STATUS_UNSUPPORTED,
      "TensorRT-Edge-LLM NVFP4 MoE is available only in the aarch64 SM110 build");
}
}  // namespace

extern "C" apxinf_status_t apxinf_moe_edge_nvfp4_workspace_size(
    const apxinf_moe_edge_nvfp4_spec_t*, size_t*) {
  return apxinf::framework::abi_boundary([] { unsupported(); });
}

extern "C" apxinf_status_t apxinf_moe_edge_nvfp4(
    apxinf_runtime_t, const apxinf_moe_edge_nvfp4_spec_t*,
    const apxinf_moe_edge_nvfp4_bindings_t*) {
  return apxinf::framework::abi_boundary([] { unsupported(); });
}

extern "C" apxinf_status_t apxinf_moe_edge_nvfp4_concurrent(
    apxinf_runtime_t runtime, const apxinf_moe_edge_nvfp4_spec_t* spec,
    const apxinf_moe_edge_nvfp4_bindings_t* bindings) {
  return apxinf_moe_edge_nvfp4(runtime, spec, bindings);
}

extern "C" apxinf_status_t apxinf_moe_edge_nvfp4_workspace_size_storage_f16(
    const apxinf_moe_edge_nvfp4_spec_t*, size_t*) {
  return apxinf::framework::abi_boundary([] { unsupported(); });
}

extern "C" apxinf_status_t apxinf_moe_edge_nvfp4_storage_f16(
    apxinf_runtime_t, const apxinf_moe_edge_nvfp4_spec_t*,
    const apxinf_moe_edge_nvfp4_bindings_t*) {
  return apxinf::framework::abi_boundary([] { unsupported(); });
}

extern "C" apxinf_status_t apxinf_moe_edge_nvfp4_concurrent_storage_f16(
    apxinf_runtime_t runtime, const apxinf_moe_edge_nvfp4_spec_t* spec,
    const apxinf_moe_edge_nvfp4_bindings_t* bindings) {
  return apxinf_moe_edge_nvfp4_storage_f16(runtime, spec, bindings);
}

extern "C" apxinf_status_t apxinf_moe_edge_nvfp4_routed_storage_f16(
    apxinf_runtime_t runtime, const apxinf_moe_edge_nvfp4_spec_t* spec,
    const apxinf_moe_edge_nvfp4_bindings_t* bindings, const void*, int) {
  return apxinf_moe_edge_nvfp4_storage_f16(runtime, spec, bindings);
}

extern "C" apxinf_status_t apxinf_moe_edge_nvfp4_expanded_workspace_size_storage_f16(
    const apxinf_moe_edge_nvfp4_spec_t*, size_t*) {
  return apxinf::framework::abi_boundary([] { unsupported(); });
}

extern "C" apxinf_status_t apxinf_moe_edge_nvfp4_expanded_storage_f16(
    apxinf_runtime_t runtime, const apxinf_moe_edge_nvfp4_spec_t* spec,
    const apxinf_moe_edge_nvfp4_bindings_t* bindings) {
  return apxinf_moe_edge_nvfp4_storage_f16(runtime, spec, bindings);
}
