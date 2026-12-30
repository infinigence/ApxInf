cmake_minimum_required(VERSION 3.16)
project(apxinf_950_bf16opt_kernels LANGUAGES CXX)
set(CMAKE_BUILD_TYPE Release)

# A separate project from `npu950/` on purpose. CANN's `ascendc_library` drives a
# single precompile pass per project and hard-codes that pass in the project's
# own build tree, so two `ascendc_library` targets in one project make the device
# linker receive an object file it cannot type ("unknown file type"). The FP8
# kernels stay in `npu950/`, these BF16 kernels get their own project, and
# `build.rs` configures both.
string(TOLOWER "${SOC_VERSION}" SOC_LOWER)
if(NOT SOC_LOWER MATCHES "^ascend950")
  message(FATAL_ERROR "Expected Ascend 950 SoC, got ${SOC_VERSION}")
endif()

if(EXISTS ${ASCEND_CANN_PACKAGE_PATH}/aarch64-linux/tikcpp/ascendc_kernel_cmake/ascendc.cmake)
  set(CANN_ARCH_DIR ${ASCEND_CANN_PACKAGE_PATH}/aarch64-linux)
elseif(EXISTS ${ASCEND_CANN_PACKAGE_PATH}/x86_64-linux/tikcpp/ascendc_kernel_cmake/ascendc.cmake)
  set(CANN_ARCH_DIR ${ASCEND_CANN_PACKAGE_PATH}/x86_64-linux)
else()
  message(FATAL_ERROR "no tikcpp/ascendc_kernel_cmake under ${ASCEND_CANN_PACKAGE_PATH}")
endif()
message(STATUS "CANN host component: ${CANN_ARCH_DIR}")
include(${CANN_ARCH_DIR}/tikcpp/ascendc_kernel_cmake/ascendc.cmake)

# Catlass ships the 950 MMA building blocks (`catlass/...`) and its tensor
# algebra layer (`tla/...`). The FP8 project already vendored it; reuse the same
# copy instead of adding a second one.
set(CATLASS_INCLUDE "${CMAKE_CURRENT_LIST_DIR}/third_party/catlass/include")
if(NOT EXISTS ${CATLASS_INCLUDE}/catlass/catlass.hpp)
  message(FATAL_ERROR "catlass headers missing under ${CATLASS_INCLUDE}")
endif()

# One kernel per stage of the BF16 timeline: `action_*` for the 18-layer action
# expert, `lm_*` for the language backbone, `vision_*` for the 27-layer ViT, and
# `action_out_norm_euler` closing a denoise step with the norm+Euler fold.
ascendc_library(apxinf_950_bf16opt_kernels SHARED
    action_qkv_rope.cpp
    action_gate_up_norm.cpp
    action_down_geglu.cpp
    action_out_norm_euler.cpp
    action_output.cpp
    lm_qkv_rope.cpp
    lm_gate_up_geglu.cpp
    lm_down.cpp
    language_out.cpp
    vision_qkv_split.cpp
    vision_qkv_split_norm.cpp
    vision_fc1_gelu.cpp
    # gate+residual+RMSNorm fold (`try_gate_residual_rms_norm`).
    native/norm_fusions.cpp)

ascendc_include_directories(apxinf_950_bf16opt_kernels PRIVATE ${CATLASS_INCLUDE})
