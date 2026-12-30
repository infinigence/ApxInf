#pragma once

#include "moe_types.h"
#include "runtime.h"

#ifdef __cplusplus
extern "C" {
#endif

apxinf_status_t apxinf_moe_route_topk(
    apxinf_runtime_t runtime, const apxinf_moe_route_spec_t* spec,
    const apxinf_moe_route_bindings_t* bindings);

apxinf_status_t apxinf_moe_route_topk_only(
    apxinf_runtime_t runtime, const apxinf_moe_route_spec_t* spec,
    const apxinf_moe_route_bindings_t* bindings);

apxinf_status_t apxinf_moe_combine(
    apxinf_runtime_t runtime, const apxinf_moe_combine_spec_t* spec,
    const apxinf_moe_combine_bindings_t* bindings);

apxinf_status_t apxinf_moe_add_shared(
    apxinf_runtime_t runtime, const apxinf_moe_combine_spec_t* spec,
    const apxinf_moe_add_shared_bindings_t* bindings);

apxinf_status_t apxinf_moe_add_shared_residual(
    apxinf_runtime_t runtime, const apxinf_moe_combine_spec_t* spec,
    const apxinf_moe_add_shared_bindings_t* bindings);

apxinf_status_t apxinf_moe_nvfp4_experts(
    apxinf_runtime_t runtime, const apxinf_moe_nvfp4_experts_spec_t* spec,
    const apxinf_moe_nvfp4_experts_bindings_t* bindings);

apxinf_status_t apxinf_moe_edge_nvfp4_workspace_size(
    const apxinf_moe_edge_nvfp4_spec_t* spec, size_t* workspace_bytes);

apxinf_status_t apxinf_moe_edge_nvfp4(
    apxinf_runtime_t runtime, const apxinf_moe_edge_nvfp4_spec_t* spec,
    const apxinf_moe_edge_nvfp4_bindings_t* bindings);

// Same numerical/workspace contract as apxinf_moe_edge_nvfp4. The caller
// supplies independently scheduled peer work; this function creates no stream.
// Qualified CUDA13.2+ SM110/20-SM M4 Qwen geometry reserves two SMs for that
// peer. All other geometries retain the full persistent grid.
apxinf_status_t apxinf_moe_edge_nvfp4_concurrent(
    apxinf_runtime_t runtime, const apxinf_moe_edge_nvfp4_spec_t* spec,
    const apxinf_moe_edge_nvfp4_bindings_t* bindings);

apxinf_status_t apxinf_moe_edge_bf16_decode_workspace_size(
    const apxinf_moe_edge_bf16_decode_spec_t* spec, size_t* workspace_bytes);

apxinf_status_t apxinf_moe_edge_bf16_decode(
    apxinf_runtime_t runtime, const apxinf_moe_edge_bf16_decode_spec_t* spec,
    const apxinf_moe_edge_bf16_decode_bindings_t* bindings);

/* SM101 half IO over the same workspace/quantized-payload contract. */
apxinf_status_t apxinf_moe_edge_bf16_decode_workspace_size_storage_f16(
    const apxinf_moe_edge_bf16_decode_spec_t* spec, size_t* workspace_bytes);

apxinf_status_t apxinf_moe_edge_bf16_decode_storage_f16(
    apxinf_runtime_t runtime, const apxinf_moe_edge_bf16_decode_spec_t* spec,
    const apxinf_moe_edge_bf16_decode_bindings_t* bindings);

/* SM101 half IO over the same workspace/quantized-payload contract. */
apxinf_status_t apxinf_moe_edge_nvfp4_workspace_size_storage_f16(
    const apxinf_moe_edge_nvfp4_spec_t* spec, size_t* workspace_bytes);

apxinf_status_t apxinf_moe_edge_nvfp4_storage_f16(
    apxinf_runtime_t runtime, const apxinf_moe_edge_nvfp4_spec_t* spec,
    const apxinf_moe_edge_nvfp4_bindings_t* bindings);


apxinf_status_t apxinf_moe_edge_nvfp4_concurrent_storage_f16(
    apxinf_runtime_t runtime, const apxinf_moe_edge_nvfp4_spec_t* spec,
    const apxinf_moe_edge_nvfp4_bindings_t* bindings);

/* Single FP16 row with uniform expert input scales. The expert_ids and
   expert_weights bindings point to writable router outputs on this path. */
apxinf_status_t apxinf_moe_edge_nvfp4_routed_storage_f16(
    apxinf_runtime_t runtime, const apxinf_moe_edge_nvfp4_spec_t* spec,
    const apxinf_moe_edge_nvfp4_bindings_t* bindings, const void* logits,
    int renormalize);

/* Only for the expanded output entrypoint. The caller owns all route outputs. */
apxinf_status_t apxinf_moe_edge_nvfp4_expanded_workspace_size_storage_f16(
    const apxinf_moe_edge_nvfp4_spec_t* spec, size_t* workspace_bytes);

apxinf_status_t apxinf_moe_edge_nvfp4_expanded_storage_f16(
    apxinf_runtime_t runtime, const apxinf_moe_edge_nvfp4_spec_t* spec,
    const apxinf_moe_edge_nvfp4_bindings_t* bindings);

apxinf_status_t apxinf_moe_reduce_shared_residual(
    apxinf_runtime_t runtime, const apxinf_moe_combine_spec_t* spec,
    const apxinf_moe_add_shared_bindings_t* bindings);

#ifdef __cplusplus
}
#endif
