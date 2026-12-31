cmake_minimum_required(VERSION 3.16)
find_package(ASC REQUIRED)
project(ApxInfCatlassGemm LANGUAGES ASC CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(NOT DEFINED ENV{ASCEND_HOME_PATH})
    message(FATAL_ERROR "Cannot find ASCEND_HOME_PATH, please run setenv.bash.")
endif()
set(ASCEND_HOME_PATH $ENV{ASCEND_HOME_PATH})

include(${CMAKE_CURRENT_SOURCE_DIR}/third_party/catlass/cmake/funcs.cmake)
ensure_bisheng_stdlib_source()

set(CATLASS_ARCH 3510)
set(SOC_VERSION Ascend950PR_9589)
set(CATLASS_INCLUDE_DIR ${CMAKE_CURRENT_SOURCE_DIR}/third_party/catlass/include)

add_compile_definitions(_GLIBCXX_USE_CXX11_ABI=1)
add_compile_definitions(CATLASS_ARCH=${CATLASS_ARCH})
add_compile_options($<$<COMPILE_LANGUAGE:ASC>:--npu-arch=dav-${CATLASS_ARCH}>)
add_compile_options($<$<COMPILE_LANGUAGE:ASC>:-Wno-macro-redefined>)
add_compile_options($<$<COMPILE_LANGUAGE:ASC>:-Wno-ignored-attributes>)
add_compile_options($<$<COMPILE_LANGUAGE:ASC>:-Wno-unused-value>)
add_link_options($<$<COMPILE_LANGUAGE:ASC>:-Wno-unused-command-line-argument>)

add_library(apxinf_catlass_gemm SHARED action_gemm.cpp vector_fusions.cpp vision_post_fused.cpp language_post_fused.cpp)
set_source_files_properties(action_gemm.cpp vector_fusions.cpp vision_post_fused.cpp language_post_fused.cpp PROPERTIES LANGUAGE ASC)
target_include_directories(apxinf_catlass_gemm PRIVATE ${CATLASS_INCLUDE_DIR})
# Explicit CANN runtime/tiling includes: some CANN installs (the
# x86_64-linux unified layout) do not put these on the bisheng driver's
# builtin search path, breaking <acl/acl.h> and <platform/platform_ascendc.h>
# in action_gemm.cpp.
if(EXISTS ${ASCEND_HOME_PATH}/${CMAKE_SYSTEM_PROCESSOR}-linux/include)
    target_include_directories(apxinf_catlass_gemm PRIVATE ${ASCEND_HOME_PATH}/${CMAKE_SYSTEM_PROCESSOR}-linux/include)
endif()
if(EXISTS ${ASCEND_HOME_PATH}/${CMAKE_SYSTEM_PROCESSOR}-linux/asc/include/utils/tiling)
    target_include_directories(apxinf_catlass_gemm PRIVATE ${ASCEND_HOME_PATH}/${CMAKE_SYSTEM_PROCESSOR}-linux/asc/include/utils/tiling)
endif()
target_link_directories(apxinf_catlass_gemm PRIVATE
    ${ASCEND_HOME_PATH}/lib64
    ${ASCEND_HOME_PATH}/${CMAKE_SYSTEM_PROCESSOR}-linux/devlib)
# Newer CANN packages place host-side dev libs (e.g. libascend_hal.so) under
# devlib/linux/<arch> instead of devlib/ directly; add that dir when present.
if(EXISTS ${ASCEND_HOME_PATH}/${CMAKE_SYSTEM_PROCESSOR}-linux/devlib/linux/${CMAKE_SYSTEM_PROCESSOR})
    target_link_directories(apxinf_catlass_gemm PRIVATE
        ${ASCEND_HOME_PATH}/${CMAKE_SYSTEM_PROCESSOR}-linux/devlib/linux/${CMAKE_SYSTEM_PROCESSOR})
endif()
target_compile_definitions(apxinf_catlass_gemm PRIVATE L2_CACHE_HINT)

target_link_libraries(apxinf_catlass_gemm PRIVATE
    ascendc_runtime runtime profapi mmpa ascend_dump c_sec error_manager
    ascendcl tiling_api nnopbase platform dl m)
if(EXISTS ${ASCEND_HOME_PATH}/lib64/libascendalog.so)
    target_link_libraries(apxinf_catlass_gemm PRIVATE ascendalog)
endif()
if(EXISTS ${ASCEND_HOME_PATH}/lib64/libunified_dlog.so)
    target_link_libraries(apxinf_catlass_gemm PRIVATE unified_dlog)
endif()
target_link_libraries(apxinf_catlass_gemm PRIVATE ascend_hal)
