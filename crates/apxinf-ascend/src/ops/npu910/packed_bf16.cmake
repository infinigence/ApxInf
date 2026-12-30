set(SOC_VERSION Ascend910B4-1)
set(ASCEND_CANN_PACKAGE_PATH "$ENV{ASCEND_HOME_PATH}")
set(ASCENDC_CMAKE_DIR "${ASCEND_CANN_PACKAGE_PATH}/${CMAKE_SYSTEM_PROCESSOR}-linux/tikcpp/ascendc_kernel_cmake")
include("${ASCENDC_CMAKE_DIR}/ascendc.cmake")

ascendc_library(apxinf_910b_bf16_kernels STATIC
    "${CMAKE_CURRENT_LIST_DIR}/gemm/native/packed_bf16/action_qkv.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/rope/native/packed_bf16/action_qkv_rope.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/rope/native/packed_bf16/prefix_qkv_rope.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/norm/native/packed_bf16/ada_gate_residual_rms_norm.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/pointwise/native/packed_bf16/geglu.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/gemm/native/packed_bf16/prefix_down.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/gemm/native/packed_bf16/prefix_gate_up.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/gemm/native/packed_bf16/prefix_gate_up_packed.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/norm/native/packed_bf16/prefix_add_rms_norm_zn.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/gemm/native/packed_bf16/prefix_gate_up_geglu.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/gemm/native/packed_bf16/prefix_pair_gate_up.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/gemm/native/packed_bf16/prefix_geglu_packed.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/gemm/native/packed_bf16/prefix_down_packed.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/gemm/native/packed_bf16/action_down_nz.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/pointwise/native/packed_bf16/action_geglu_nz.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/gemm/native/packed_bf16/action_gate_up_packed.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/attention/native/packed_bf16/action_scaled_softmax.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/attention/native/packed_bf16/action_aligned_softmax.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/attention/native/packed_bf16/action_reserve_aligned_kv.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/pointwise/native/packed_bf16/vision_bias_gelu.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/gemm/native/packed_bf16/vision_fc1_gelu.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/gemm/native/packed_bf16/vision_fc2_nz.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/rope/native/packed_bf16/vision_qkv_bias.cpp"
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
ascendc_include_directories(apxinf_910b_bf16_kernels PRIVATE "${APXINF_CATLASS_INCLUDE}")
