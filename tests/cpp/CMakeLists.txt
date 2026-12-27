# Catch2: prefer system package (apt/brew) when available; pin 3.16.0 via CPM otherwise.
find_package(
  Catch2
  3
  CONFIG
  QUIET
)
if(Catch2_FOUND)
  message(STATUS "Using system Catch2 ${Catch2_VERSION}")
else()
  CPMFindPackage(
    NAME Catch2
    VERSION 3.16.0
    GITHUB_REPOSITORY catchorg/Catch2
    OPTIONS "CATCH_INSTALL_DOCS OFF" "CATCH_INSTALL_EXTRAS OFF"
  )
endif()
if(NOT TARGET Catch2::Catch2WithMain)
  message(
    FATAL_ERROR "Catch2 is required for DMT_BUILD_TESTING=ON but was not found or downloaded."
  )
endif()

if(Catch2_DIR)
  list(APPEND CMAKE_MODULE_PATH ${Catch2_DIR})
endif()
if(Catch2_SOURCE_DIR)
  list(APPEND CMAKE_MODULE_PATH ${Catch2_SOURCE_DIR}/extras)
endif()

include(CTest)
include(Catch)

# Test executables:
# - dmt_tests: public API tests (compiles against include/ only, no lib/).
# - dmt_internal_tests: internal/white-box unit tests (include "lib/..." headers).
# - dmt_alloc_tests: replaces global operator new (include/ only, no lib/).
set(TARGET_TESTS ${PROJECT_NAME}_tests)
set(TARGET_INTERNAL_TESTS ${PROJECT_NAME}_internal_tests)
set(TARGET_ALLOC_TESTS ${PROJECT_NAME}_alloc_tests)

set(ALLOC_TEST_SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/fdmt_alloc_cpu_t.cpp)

set(
  INTERNAL_TEST_SOURCES_CPU
  ${CMAKE_CURRENT_SOURCE_DIR}/boxcar_plans_trace_t.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/cfdmt_boxcar_cpu_t.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/cfdmt_lead_cpu_t.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/ddmt_cpu_t.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/ddmt_fft_cpu_t.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/dm_grids_t.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/dm_utils_t.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/fdmt_boxcar_driven_cpu_t.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/fdmt_boxcar_kadane_cpu_t.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/fdmt_boxcar_mask_cpu_t.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/fdmt_chunk_cpu_t.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/fdmt_cpu_t.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/fdmt_fft_api_t.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/fdmt_fft_boxcar_cpu_t.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/fdmt_fft_cpu_t.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/fdmt_fused_tile_cpu_t.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/fdmt_skew_cpu_t.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/fft_cpu_t.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/kadane_monoid_t.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/kadane_plan_t.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/kadane_simd_t.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/logging_t.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/planned_vector_t.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/simd_bitpack_cpu_t.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/unpacker_cpu_t.cpp
)

set(
  INTERNAL_TEST_SOURCES_GPU
  ${CMAKE_CURRENT_SOURCE_DIR}/cfdmt_boxcar_cuda_t.cu
  ${CMAKE_CURRENT_SOURCE_DIR}/cfdmt_cuda_t.cu
  ${CMAKE_CURRENT_SOURCE_DIR}/ddmt_cuda_t.cu
  ${CMAKE_CURRENT_SOURCE_DIR}/ddmt_fft_cuda_t.cu
  ${CMAKE_CURRENT_SOURCE_DIR}/ddmt_tiled_parity_t.cu
  ${CMAKE_CURRENT_SOURCE_DIR}/fdmt_boxcar_cuda_t.cu
  ${CMAKE_CURRENT_SOURCE_DIR}/fdmt_boxcar_driven_cuda_t.cu
  ${CMAKE_CURRENT_SOURCE_DIR}/fdmt_boxcar_mask_cuda_t.cu
  ${CMAKE_CURRENT_SOURCE_DIR}/fdmt_fft_boxcar_cuda_t.cu
  ${CMAKE_CURRENT_SOURCE_DIR}/fdmt_skew_cuda_t.cu
  ${CMAKE_CURRENT_SOURCE_DIR}/fft_cuda_t.cu
  ${CMAKE_CURRENT_SOURCE_DIR}/fft_engines_cuda_t.cu
  ${CMAKE_CURRENT_SOURCE_DIR}/planned_vector_cuda_t.cu
  ${CMAKE_CURRENT_SOURCE_DIR}/unpacker_cuda_t.cu
)

# Any new test file added to tests/cpp/ defaults to the public-API target
# (cannot include "lib/..." headers), enforcing the public header boundary by default.
file(GLOB PUBLIC_TEST_SOURCES CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/*.cpp)
list(REMOVE_ITEM PUBLIC_TEST_SOURCES ${ALLOC_TEST_SOURCE} ${INTERNAL_TEST_SOURCES_CPU})

set(INTERNAL_TEST_SOURCES ${INTERNAL_TEST_SOURCES_CPU})
if(DMT_GPU_BACKEND)
  file(GLOB PUBLIC_TEST_SOURCES_GPU CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/*.cu)
  list(REMOVE_ITEM PUBLIC_TEST_SOURCES_GPU ${INTERNAL_TEST_SOURCES_GPU})
  set_source_files_properties(
    ${PUBLIC_TEST_SOURCES_GPU} ${INTERNAL_TEST_SOURCES_GPU} PROPERTIES LANGUAGE ${DMT_GPU_BACKEND}
  )
  list(APPEND PUBLIC_TEST_SOURCES ${PUBLIC_TEST_SOURCES_GPU})
  list(APPEND INTERNAL_TEST_SOURCES ${INTERNAL_TEST_SOURCES_GPU})
endif()

# Common settings of a test executable; include_lib allows "lib/..." includes.
function(dmt_configure_test_target target_name include_lib)
  if(include_lib)
    target_include_directories(
      ${target_name} PRIVATE ${PROJECT_SOURCE_DIR}/include ${PROJECT_SOURCE_DIR}
                             ${CMAKE_CURRENT_SOURCE_DIR}
    )
  else()
    target_include_directories(
      ${target_name} PRIVATE ${PROJECT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR}
    )
  endif()
  target_compile_definitions(${target_name} PRIVATE ${DMT_BACKEND_DEFINITIONS})
  # DMT_COMPILE_OPTIONS (the CPM fmt) before Catch2, so a system fmt installed
  # next to Catch2 cannot shadow it (see bench/CMakeLists.txt).
  target_link_libraries(
    ${target_name}
    PRIVATE ${PROJECT_NAME}::${DMT_LIBRARY_NAME}
            ${DMT_COMPILE_OPTIONS}
            Catch2::Catch2WithMain
            OpenMP::OpenMP_CXX
  )
  # After DMT_COMPILE_OPTIONS, so the GPU flags come last on the command line.
  if(DMT_GPU_BACKEND)
    target_link_libraries(${target_name} PRIVATE ${DMT_GPU_OPTIONS} ${DMT_GPU_LIBRARIES})
  endif()
endfunction()

add_executable(${TARGET_TESTS} ${PUBLIC_TEST_SOURCES})
dmt_configure_test_target(${TARGET_TESTS} FALSE)

add_executable(${TARGET_INTERNAL_TESTS} ${INTERNAL_TEST_SOURCES})
dmt_configure_test_target(${TARGET_INTERNAL_TESTS} TRUE)

add_executable(${TARGET_ALLOC_TESTS} ${ALLOC_TEST_SOURCE})
dmt_configure_test_target(${TARGET_ALLOC_TESTS} FALSE)

# Device tests are tagged [gpu] (or [parity]); they run on this build's GPU
# backend (test names prefixed with it) and are labelled `gpu`, so
# `ctest -LE gpu` runs the host tests only. Host tests that need a long run
# to exercise their logic are tagged [slow] and labelled `slow` instead of
# `cpu`; the CI test presets skip them. Those tagged [long] take over 12 s
# under gcov and add (almost) no line coverage: they are labelled `cpu-long`,
# and only the coverage preset skips them. One label each:
# catch_discover_tests does not pass a label list through. Every test runs
# on one thread (OMP_NUM_THREADS=1): ctest runs tests in parallel, one per
# core. The exception is the few host tests tagged [threads]: they run on two
# threads, and ctest counts them as two cores.
function(dmt_discover target spec prefix label)
  # catch_discover_tests drops an empty prefix, which leaves the names plain.
  catch_discover_tests(
    ${target}
    TEST_SPEC "${spec}"
    TEST_PREFIX "${prefix}"
    PROPERTIES LABELS "${label}" ENVIRONMENT "OMP_NUM_THREADS=1" ${ARGN}
  )
endfunction()

set(_dmt_cpu_prefix "")
if(DMT_GPU_BACKEND)
  set(_dmt_cpu_prefix "cpu:")
  string(TOLOWER "${DMT_GPU_BACKEND}:" _dmt_gpu_prefix)
endif()
foreach(target IN ITEMS ${TARGET_TESTS} ${TARGET_INTERNAL_TESTS})
  dmt_discover(${target} "~[gpu]~[slow]~[threads]~[long]" "${_dmt_cpu_prefix}" cpu)
  dmt_discover(${target} "[long]~[gpu]~[threads]" "${_dmt_cpu_prefix}" cpu-long)
  dmt_discover(${target} "[slow]~[gpu]" "${_dmt_cpu_prefix}" slow)
  if(DMT_GPU_BACKEND)
    dmt_discover(${target} "[gpu]~[oom]" "${_dmt_gpu_prefix}" gpu)
    dmt_discover(${target} "[gpu][oom]" "${_dmt_gpu_prefix}" gpu RUN_SERIAL TRUE)
  endif()
endforeach()
dmt_discover(${TARGET_ALLOC_TESTS} "~[gpu]" "${_dmt_cpu_prefix}" cpu)
# The test presets set OMP_THREAD_LIMIT=1, which would keep these on one
# thread. Before CMake 3.22 the override is ignored and they still pass there.
set(_dmt_two_threads PROCESSORS 2 ENVIRONMENT_MODIFICATION "OMP_THREAD_LIMIT=set:2")
dmt_discover(
  ${TARGET_INTERNAL_TESTS} "[threads]~[long]" "${_dmt_cpu_prefix}" cpu ${_dmt_two_threads}
)
dmt_discover(
  ${TARGET_INTERNAL_TESTS} "[threads][long]" "${_dmt_cpu_prefix}" cpu-long ${_dmt_two_threads}
)
