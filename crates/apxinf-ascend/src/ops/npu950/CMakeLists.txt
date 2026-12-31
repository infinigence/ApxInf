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
ascendc_library(apxinf_950_bf16_kernels SHARED
    pointwise/native/pointwise_fusions.cpp
    rope/native/rope_fusions.cpp
    norm/native/norm_fusions.cpp)
