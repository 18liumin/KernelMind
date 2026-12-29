cmake_minimum_required(VERSION 3.16)
project(kernelmind LANGUAGES CXX)
set(ASCEND_CANN_PACKAGE_PATH "$ENV{ASCEND_HOME_PATH}")
set(SOC_VERSION "$ENV{KM_SOC}")
set(RUN_MODE npu)
if(NOT "$ENV{KM_ASCENDC_CMAKE}" STREQUAL "")
  set(ASCENDC_CMAKE "$ENV{KM_ASCENDC_CMAKE}")
else()
find_file(ASCENDC_CMAKE ascendc.cmake PATHS
  "${ASCEND_CANN_PACKAGE_PATH}/${CMAKE_SYSTEM_PROCESSOR}-linux/tikcpp/ascendc_kernel_cmake"
  "${ASCEND_CANN_PACKAGE_PATH}/compiler/tikcpp/ascendc_kernel_cmake"
  "${ASCEND_CANN_PACKAGE_PATH}/tools/tikcpp/ascendc_kernel_cmake"
  "${ASCEND_CANN_PACKAGE_PATH}/ascendc_devkit/tikcpp/ascendc_kernel_cmake"
  NO_DEFAULT_PATH)
endif()
if(NOT ASCENDC_CMAKE OR NOT SOC_VERSION)
  message(FATAL_ERROR "Check ASCEND_HOME_PATH, ascendc.cmake and KM_SOC")
endif()
include(${ASCENDC_CMAKE})
ascendc_library(km_kernel SHARED kernel.cpp)
set(CMAKE_BUILD_RPATH "$ORIGIN/lib")
add_executable(run_kernel runner.cpp)
target_include_directories(run_kernel PRIVATE "${ASCEND_CANN_PACKAGE_PATH}/include")
target_link_directories(run_kernel PRIVATE "${ASCEND_CANN_PACKAGE_PATH}/lib64")
target_link_libraries(run_kernel PRIVATE km_kernel ascendcl)
