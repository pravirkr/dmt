CPMFindPackage(
  NAME benchmark
  VERSION 1.9.5
  URL https://github.com/google/benchmark/archive/refs/tags/v1.9.5.tar.gz
  OPTIONS "BENCHMARK_ENABLE_WERROR OFF" "BENCHMARK_FORCE_WERROR OFF" "BENCHMARK_ENABLE_TESTING OFF"
)

# One benchmark executable: dmt_add_benchmark(<target> <main library> <sources>...)
function(dmt_add_benchmark target main_lib)
  add_executable(${target} ${ARGN})
  target_include_directories(
    ${target} PRIVATE ${PROJECT_SOURCE_DIR}/include ${PROJECT_SOURCE_DIR}/lib
                      ${CMAKE_CURRENT_SOURCE_DIR}
  )
  target_compile_definitions(${target} PRIVATE ${DMT_BACKEND_DEFINITIONS})
  # DMT_COMPILE_OPTIONS (the CPM fmt) before the benchmark package: a system fmt
  # next to it (Homebrew's /opt/homebrew/include) would otherwise be found first
  # and mix two fmt versions into one binary, which garbles formatted floats.
  target_link_libraries(
    ${target}
    PRIVATE ${PROJECT_NAME}::${DMT_LIBRARY_NAME}
            ${DMT_COMPILE_OPTIONS}
            ${main_lib}
            OpenMP::OpenMP_CXX
  )
  if(DMT_GPU_BACKEND)
    target_link_libraries(${target} PRIVATE ${DMT_GPU_OPTIONS} ${DMT_GPU_LIBRARIES})
  endif()
endfunction()

# Developer microbenchmarks (dmt_bench): FDMT CPU/GPU fusion & packed studies,
# the skewed-window stage breakdown, and CohFDMT GPU stages. The published,
# preset-based numbers come from dmt_bench_suite (bench/suite).
set(BENCH_SOURCES
    ${CMAKE_CURRENT_SOURCE_DIR}/fdmt_cpu_b.cpp ${CMAKE_CURRENT_SOURCE_DIR}/fdmt_skew_cpu_b.cpp
)
if(DMT_GPU_BACKEND)
  set(BENCH_SOURCES_CUDA
      ${CMAKE_CURRENT_SOURCE_DIR}/fdmt_cuda_b.cu ${CMAKE_CURRENT_SOURCE_DIR}/cfdmt_cuda_b.cu
  )
  list(APPEND BENCH_SOURCES ${BENCH_SOURCES_CUDA})
  set_source_files_properties(${BENCH_SOURCES_CUDA} PROPERTIES LANGUAGE ${DMT_GPU_BACKEND})
endif()
dmt_add_benchmark(${PROJECT_NAME}_bench benchmark::benchmark_main ${BENCH_SOURCES})

# Peak memory of the tree and skewed-window FDMT engines on the suite presets.
dmt_add_benchmark(
  ${PROJECT_NAME}_bench_mem benchmark::benchmark_main
  ${CMAKE_CURRENT_SOURCE_DIR}/fdmt_skew_mem_b.cpp
)

# Published benchmark suite (bench/suite): one fixed configuration shared by
# FDMT, FDMT-FFT and DDMT on CPU and GPU (CUDA or HIP), run by bench/scripts/run_suite.py
# and plotted by bench/scripts/plot_suite.py. See bench/README.md. Its own main()
# (suite_main.cpp) makes one measurement per point the default.
set(BENCH_SOURCES_SUITE
    ${CMAKE_CURRENT_SOURCE_DIR}/suite/suite_main.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/suite/suite_cpu.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/suite/suite_cfdmt_cpu.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/suite/suite_cfdmt_boxcar_cpu.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/suite/suite_boxcar_cpu.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/suite/suite_multibeam_cpu.cpp
)
if(DMT_GPU_BACKEND)
  set(BENCH_SOURCES_SUITE_CUDA
      ${CMAKE_CURRENT_SOURCE_DIR}/suite/suite_cuda.cu
      ${CMAKE_CURRENT_SOURCE_DIR}/suite/suite_cfdmt_cuda.cu
      ${CMAKE_CURRENT_SOURCE_DIR}/suite/suite_cfdmt_boxcar_cuda.cu
      ${CMAKE_CURRENT_SOURCE_DIR}/suite/suite_boxcar_cuda.cu
      ${CMAKE_CURRENT_SOURCE_DIR}/suite/suite_multibeam_cuda.cu
  )
  set_source_files_properties(
    ${BENCH_SOURCES_SUITE_CUDA} PROPERTIES LANGUAGE ${DMT_GPU_BACKEND}
  )
  list(APPEND BENCH_SOURCES_SUITE ${BENCH_SOURCES_SUITE_CUDA})
endif()

dmt_add_benchmark(${PROJECT_NAME}_bench_suite benchmark::benchmark ${BENCH_SOURCES_SUITE})
