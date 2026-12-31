cmake_minimum_required(VERSION 3.16)
project(apxinf_950_bf16_kernels LANGUAGES CXX)
set(CMAKE_BUILD_TYPE Release)
# SoC names are lower-case in CANN's tikcpp list (`ascend910b4`,
# `ascend950pr_9589`); older callers passed `Ascend910B4`. Accept both.
string(TOLOWER "${SOC_VERSION}" SOC_LOWER)
if(NOT SOC_LOWER MATCHES "^ascend950")
  message(FATAL_ERROR "Expected Ascend 950 SoC, got ${SOC_VERSION}")
endif()
# CANN's top-level package root, before the host-arch component
# (`aarch64-linux` on aarch64 hosts, `x86_64-linux` on x86_64 hosts).
if(EXISTS ${ASCEND_CANN_PACKAGE_PATH}/aarch64-linux/tikcpp/ascendc_kernel_cmake/ascendc.cmake)
  set(CANN_ARCH_DIR ${ASCEND_CANN_PACKAGE_PATH}/aarch64-linux)
elseif(EXISTS ${ASCEND_CANN_PACKAGE_PATH}/x86_64-linux/tikcpp/ascendc_kernel_cmake/ascendc.cmake)
  set(CANN_ARCH_DIR ${ASCEND_CANN_PACKAGE_PATH}/x86_64-linux)
else()
  message(FATAL_ERROR "no tikcpp/ascendc_kernel_cmake under ${ASCEND_CANN_PACKAGE_PATH}")
endif()
message(STATUS "CANN host component: ${CANN_ARCH_DIR}")
include(${CANN_ARCH_DIR}/tikcpp/ascendc_kernel_cmake/ascendc.cmake)
# MXFP4-only vector kernels (activation MX quant, GeGLU+quant, ViT GELU pad
# quant, DiT gate+add+RMSNorm+quant). Selected by the Rust build so the BF16
# and FP8 kernel libraries stay free of these symbols.
option(APXINF_MXFP4 "Build the MXFP4 vector fusion kernels" OFF)
if(APXINF_MXFP4)
  list(APPEND APXINF_MX_SOURCES fusions/native/mxfp4/mx_fusions.cpp)
endif()
message(STATUS "APXINF_MXFP4=${APXINF_MXFP4}")
ascendc_library(apxinf_950_bf16_kernels SHARED
    pointwise/native/pointwise_fusions.cpp
    rope/native/rope_fusions.cpp
    norm/native/norm_fusions.cpp
    # FP8 W8A8 path: fused GEMM epilogues and prologue kernels used by the
    # PI0.5 fp8_static blocks (language gate/up+GeGLU, expert gate/up+GeGLU,
    # expert QKV+RoPE, vision QKV and vision FC1+GELU).
    gemm/native/lang_gateup_geglu.cpp
    gemm/native/expert_gateup_geglu.cpp
    gemm/native/expert_qkv_rope.cpp
    gemm/native/vision_fc1_gelu.cpp
    gemm/native/vision_qkv_fused.cpp
    ${APXINF_MX_SOURCES})
