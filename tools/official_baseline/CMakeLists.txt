cmake_minimum_required(VERSION 3.16)
project(official_baseline LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Host-only unit test of the real C++ validation path: strict pure-decimal
# parsing and fixed-tolerance host_verify. No ACL, no device, no CANN.
add_executable(host_verify_test host_verify_test.cpp)
target_include_directories(host_verify_test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")

set(CANN_ROOT "$ENV{ASCEND_HOME_PATH}")
if("${CANN_ROOT}" STREQUAL "")
  message(FATAL_ERROR "ASCEND_HOME_PATH must point at the CANN toolkit root")
endif()
if(NOT EXISTS "${CANN_ROOT}/include/aclnnop/aclnn_rms_norm.h")
  message(FATAL_ERROR "aclnnRmsNorm header not found under ASCEND_HOME_PATH")
endif()

add_executable(rmsnorm_official rmsnorm_official.cpp)
target_include_directories(rmsnorm_official PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}" "${CANN_ROOT}/include")
target_link_directories(rmsnorm_official PRIVATE "${CANN_ROOT}/lib64")
target_link_libraries(rmsnorm_official PRIVATE ascendcl nnopbase opapi)

# Same-buffer A/B/A retest binary (Issue #46). Same interface and link
# attribution as the single-shot prototype; not executed by the tests.
add_executable(rmsnorm_retest rmsnorm_retest.cpp)
target_include_directories(rmsnorm_retest PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}" "${CANN_ROOT}/include")
target_link_directories(rmsnorm_retest PRIVATE "${CANN_ROOT}/lib64")
target_link_libraries(rmsnorm_retest PRIVATE ascendcl nnopbase opapi)

# Absolute-timing collection binary (Issue #50). Independent of the
# single-shot and retest paths; compile/link only, the binary is never
# executed by the tests (device execution awaits review).
add_executable(rmsnorm_timing rmsnorm_timing.cpp)
target_include_directories(rmsnorm_timing PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}" "${CANN_ROOT}/include")
target_link_directories(rmsnorm_timing PRIVATE "${CANN_ROOT}/lib64")
target_link_libraries(rmsnorm_timing PRIVATE ascendcl nnopbase opapi)
