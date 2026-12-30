set(SOC_VERSION Ascend910B4-1)
set(ASCEND_CANN_PACKAGE_PATH "$ENV{ASCEND_HOME_PATH}")

include("$ENV{ASCEND_HOME_PATH}/${CMAKE_SYSTEM_PROCESSOR}-linux/tikcpp/ascendc_kernel_cmake/ascendc.cmake")

set(APXINF_INT8_SOURCES "")
if(APXINF_BF16_INT8)
  set(APXINF_INT8_SOURCES
    "${CMAKE_CURRENT_LIST_DIR}/gemm/native/w8a8_int8_384.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/gemm/native/w8a8_int8_320.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/norm/native/add_rms_quant_384_bf16.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/norm/native/add_rms_quant_320_bf16.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/pointwise/native/dynamic_quant_bf16.cpp"
  )
endif()

ascendc_library(apxinf_910b_native_bf16_kernels STATIC
    "${CMAKE_CURRENT_LIST_DIR}/attention/native/prefill_attention_bf16.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/attention/native/prefill_attention_384_bf16.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/attention/native/prefill_attention_320_bf16.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/attention/native/short_gqa_bf16.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/attention/native/short_gqa_448_bf16.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/attention/native/pack_attention_kv_bf16.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/attention/native/vision_attention_bf16.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/gemm/native/gate_up_swiglu_bf16.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/gemm/native/gate_up_swiglu_448_bf16.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/gemm/native/gate_up_swiglu_384_bf16.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/gemm/native/action_gate_up_swiglu_bf16.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/gemm/native/action_mlp_swiglu_bf16.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/gemm/native/swiglu_down_bf16.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/gemm/native/swiglu_down_448_bf16.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/gemm/native/swiglu_down_384_bf16.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/gemm/native/gemm_bias_gelu_bf16.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/gemm/native/gemm_bias_from_nz_bf16.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/gemm/native/projection_528x2048x6144_bf16.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/gemm/native/projection_528x2048x2048_bf16.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/gemm/native/projection_528x2048x5120_bf16.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/gemm/native/projection_528x2048x32_bf16.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/gemm/native/projection_448x2048x6144_bf16.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/gemm/native/projection_448x2048x2048_bf16.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/gemm/native/projection_448x2048x5120_bf16.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/gemm/native/projection_448x2048x32_bf16.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/gemm/native/projection_384x2048x6144_bf16.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/gemm/native/projection_384x2048x2048_bf16.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/gemm/native/projection_384x2048x5120_bf16.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/gemm/native/projection_384x2048x32_bf16.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/gemm/native/projection_320x2048x6144_bf16.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/gemm/native/projection_320x2048x2048_bf16.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/gemm/native/projection_320x2048x5120_bf16.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/gemm/native/projection_320x2048x32_bf16.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/gemm/native/projection_16x_bf16.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/gemm/native/projection_868x1024x3072_bf16.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/gemm/native/projection_868x1024x1024_bf16.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/linear_attention/native/pack_delta_qkv_bf16.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/linear_attention/native/delta_gated_readout_bf16.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/linear_attention/native/delta_chunk_decay.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/linear_attention/native/delta_projected_gates.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/linear_attention/native/delta_state_scan.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/linear_attention/native/delta_qkv_l2_bf16.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/linear_attention/native/delta_conv_l2_448_bf16.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/linear_attention/native/delta_conv_l2_384_bf16.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/linear_attention/native/delta_proj_conv_384_bf16.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/linear_attention/native/delta_ab_conv_320_bf16.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/linear_attention/native/delta_readout_rows_bf16.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/linear_attention/native/delta_cann_gates_bf16.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/linear_attention/native/delta_cann_gates_384_bf16.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/linear_attention/native/delta_cann_gates_320_bf16.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/linear_attention/native/chunk_gated_delta_384_bf16.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/linear_attention/native/chunk_gated_delta_320_bf16.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/norm/native/add_layer_norm_bf16.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/norm/native/add_rms_bf16.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/norm/native/add_rms_448_bf16.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/norm/native/add_rms_384_bf16.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/norm/native/add_rms_320_bf16.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/norm/native/gated_residual_adaptive_rms_bf16.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/norm/native/action_adarms_pair_bf16.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/norm/native/action_adarms_initial_bf16.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/pointwise/native/causal_conv4_silu_bf16.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/pointwise/native/causal_conv4_silu_448_bf16.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/pointwise/native/sigmoid_mul_bf16.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/pointwise/native/swiglu_bf16.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/rope/native/cast_partial_rope_bf16.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/rope/native/packed_qkv_rms_partial_rope_bf16.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/rope/native/split_qkv_rope_bf16.cpp"
    ${APXINF_INT8_SOURCES}
)

if(DEFINED ENV{APXINF_CATLASS_INCLUDE} AND EXISTS "$ENV{APXINF_CATLASS_INCLUDE}")
  set(APXINF_CATLASS_INCLUDE "$ENV{APXINF_CATLASS_INCLUDE}")
elseif(EXISTS "${ASCEND_CANN_PACKAGE_PATH}/opp/built-in/op_impl/ai_core/tbe/impl/ops_legacy/ascendc/common/catlass/include")
  set(APXINF_CATLASS_INCLUDE "${ASCEND_CANN_PACKAGE_PATH}/opp/built-in/op_impl/ai_core/tbe/impl/ops_legacy/ascendc/common/catlass/include")
elseif(EXISTS "${ASCEND_CANN_PACKAGE_PATH}/opp/built-in/op_impl/ai_core/tbe/impl/ops_transformer/ascendc/common/catlass/include")
  set(APXINF_CATLASS_INCLUDE "${ASCEND_CANN_PACKAGE_PATH}/opp/built-in/op_impl/ai_core/tbe/impl/ops_transformer/ascendc/common/catlass/include")
else()
  message(FATAL_ERROR "CATLASS include directory not found (set APXINF_CATLASS_INCLUDE)")
endif()
ascendc_include_directories(apxinf_910b_native_bf16_kernels PRIVATE "${APXINF_CATLASS_INCLUDE}")
