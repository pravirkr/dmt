cmake_minimum_required(VERSION 3.18...3.30)

project(
  dmt
  VERSION 0.9.5
  LANGUAGES CXX
  DESCRIPTION "Dispersion Measure Transform Library"
)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# Compiler version requirements: the system compilers of Ubuntu 22.04,
# Debian 12 and RHEL 9 (GCC 11+), and Clang 17+. dmt needs only C++20 language
# features and library parts that libstdc++ 11 ships; string formatting uses
# fmt (libstdc++ < 13 has no <format>).
if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
  if(CMAKE_CXX_COMPILER_VERSION VERSION_LESS 11.0)
    message(FATAL_ERROR "GCC >= 11 is required. Found: ${CMAKE_CXX_COMPILER_VERSION}")
  endif()
elseif(CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
  if(CMAKE_CXX_COMPILER_VERSION VERSION_LESS 17.0)
    message(FATAL_ERROR "Clang >= 17 is required. Found: ${CMAKE_CXX_COMPILER_VERSION}")
  endif()
elseif(NOT CMAKE_CXX_COMPILER_ID STREQUAL "AppleClang")
  message(
    WARNING
      "Compiler '${CMAKE_CXX_COMPILER_ID}' is not officially tested. Proceed at your own risk."
  )
endif()

# Configuration options
option(DMT_BUILD_DOCS "Build documentation" OFF)
# Tests default to ON only when dmt is the top-level project, not when it is
# pulled in via add_subdirectory/FetchContent/CPM. Python bindings default to
# ON only under scikit-build-core (pip install), so a plain C++ configure
# needs neither Python nor pybind11.
if(CMAKE_SOURCE_DIR STREQUAL PROJECT_SOURCE_DIR)
  set(DMT_IS_TOP_LEVEL ON)
else()
  set(DMT_IS_TOP_LEVEL OFF)
endif()
if(DEFINED SKBUILD)
  set(_dmt_python_default ON)
else()
  set(_dmt_python_default OFF)
endif()
option(DMT_BUILD_PYTHON "Build Python bindings" ${_dmt_python_default})
unset(_dmt_python_default)
option(DMT_BUILD_TESTING "Build C++ tests" ${DMT_IS_TOP_LEVEL})
option(DMT_BUILD_BENCHMARKS "Build benchmarks" OFF)
option(DMT_ENABLE_COVERAGE "Enable coverage reporting" OFF)
option(DMT_ENABLE_IPO "Enable interprocedural optimization (LTO) on Release builds" OFF)
option(DMT_ENABLE_NATIVE_ARCH "Use -march=native in Release builds" ON)
# A fixed CPU target instead of native, for binaries that run on other machines
# (containers, shared cluster installs, login vs compute nodes). The SIMD
# kernels are chosen at compile time: x86-64-v3 keeps AVX2/FMA (Haswell, 2013+),
# x86-64-v4 adds AVX-512, x86-64-v2 drops to SSE4.2.
set(DMT_CPU_ARCH
    ""
    CACHE STRING "Release -march value (e.g. x86-64-v3, x86-64-v4); overrides native when set"
)
option(DMT_USE_SYSTEM_DEPS "Prefer compatible system packages over pinned bundled dependencies" OFF)
# BUILD_SHARED_LIBS is a standard CMake option (ON = shared dmt, OFF = static dmt).
option(BUILD_SHARED_LIBS "Build shared libraries" OFF)

# Python extensions are installed as a single module file; embed dmt statically
# instead of shipping a separate libdmt.so plus loader search-path tweaks.
if(DMT_BUILD_PYTHON AND BUILD_SHARED_LIBS)
  message(FATAL_ERROR "DMT_BUILD_PYTHON=ON requires BUILD_SHARED_LIBS=OFF. "
                      "Python wheels should statically link dmt into libdmt.cpython-*.so."
  )
endif()

# Set C++ standard
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
# dmt uses no C++20 modules. CMake >= 3.28 would otherwise scan every source
# for them on GCC >= 14, and ccache cannot cache those compiles.
set(CMAKE_CXX_SCAN_FOR_MODULES OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# Default to Release when no build type is specified (packaging-friendly).
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  message(STATUS "Setting build type to 'Release' as none was specified.")
  set(CMAKE_BUILD_TYPE
      Release
      CACHE STRING "Choose the type of build: Debug, Release, MinSizeRel, RelWithDebInfo." FORCE
  )
  set_property(
    CACHE CMAKE_BUILD_TYPE
    PROPERTY STRINGS
             "Debug"
             "Release"
             "MinSizeRel"
             "RelWithDebInfo"
  )
endif()

# Optional LTO for Release builds.
if(CMAKE_BUILD_TYPE MATCHES "Release" AND DMT_ENABLE_IPO)
  include(CheckIPOSupported)
  check_ipo_supported(RESULT ipo_supported)
  if(ipo_supported)
    set(CMAKE_INTERPROCEDURAL_OPTIMIZATION TRUE)
    message(STATUS "IPO/LTO enabled for Release build.")
  else()
    message(FATAL_ERROR "DMT_ENABLE_IPO=ON but IPO/LTO is not supported by this toolchain.")
  endif()
else()
  set(CMAKE_INTERPROCEDURAL_OPTIMIZATION FALSE)
endif()

# Project structure and paths
list(APPEND CMAKE_MODULE_PATH ${PROJECT_SOURCE_DIR}/cmake)
include(GNUInstallDirs)

# Release CPU target: DMT_CPU_ARCH, else native, else the compiler default.
if(DMT_CPU_ARCH)
  set(DMT_MARCH_FLAG "-march=${DMT_CPU_ARCH}")
  include(CheckCXXCompilerFlag)
  # One cached result per value, so changing DMT_CPU_ARCH re-runs the check.
  string(MAKE_C_IDENTIFIER "DMT_HAS_MARCH_${DMT_CPU_ARCH}" _dmt_march_ok)
  check_cxx_compiler_flag(${DMT_MARCH_FLAG} ${_dmt_march_ok})
  if(NOT ${_dmt_march_ok})
    message(FATAL_ERROR "DMT_CPU_ARCH=${DMT_CPU_ARCH}: ${CMAKE_CXX_COMPILER_ID} rejects "
                        "${DMT_MARCH_FLAG} (x86-64-v* values need an x86-64 compiler).")
  endif()
elseif(DMT_ENABLE_NATIVE_ARCH)
  set(DMT_MARCH_FLAG "-march=native")
else()
  set(DMT_MARCH_FLAG "")
endif()
message(STATUS "CPU target (Release): ${DMT_MARCH_FLAG}")

# Compiler flags (Interface target to hold global compile options)
set(DMT_COMPILE_OPTIONS ${PROJECT_NAME}_COMPILE_OPTIONS)
add_library(${DMT_COMPILE_OPTIONS} INTERFACE)
# Host-compiler flags; CUDA and HIP sources get their own (dmt_gpu_options in
# cmake/dmtGPU.cmake), so host flags such as -march=native or -ffast-math do
# not leak into GPU compilations.
set(_dmt_cxx "$<COMPILE_LANGUAGE:CXX>")
target_compile_options(
  ${DMT_COMPILE_OPTIONS} INTERFACE $<${_dmt_cxx}:-Wall;-Wextra;-Wpedantic>
)
include(CheckCXXCompilerFlag)
check_cxx_compiler_flag(
  "-Wno-missing-designated-field-initializers" DMT_HAS_WNO_MISSING_DESIGNATED_FIELD_INITIALIZERS
)
if(DMT_HAS_WNO_MISSING_DESIGNATED_FIELD_INITIALIZERS)
  target_compile_options(
    ${DMT_COMPILE_OPTIONS}
    INTERFACE $<${_dmt_cxx}:-Wno-missing-designated-field-initializers>
  )
endif()
# Debug builds (also the asan and coverage presets) keep assertions at -O1,
# the level the sanitizers are designed for.
set(DMT_DEBUG_OPT_LEVEL
    "-O1"
    CACHE STRING "Optimization flag for Debug builds (also coverage builds)"
)
set(DMT_CXX_CONFIG_FLAGS_DEBUG ${DMT_DEBUG_OPT_LEVEL} -g)
set(DMT_CXX_CONFIG_FLAGS_RELEASE -O3 -DNDEBUG -ffast-math)
if(DMT_MARCH_FLAG)
  list(APPEND DMT_CXX_CONFIG_FLAGS_RELEASE "${DMT_MARCH_FLAG}")
endif()
set(DMT_CXX_CONFIG_FLAGS_RELWITHDEBINFO -O2 -DNDEBUG -g)
set(DMT_CXX_CONFIG_FLAGS_MINSIZEREL -Os -DNDEBUG)
target_compile_options(
  ${DMT_COMPILE_OPTIONS}
  INTERFACE
    $<${_dmt_cxx}:$<$<CONFIG:Debug>:${DMT_CXX_CONFIG_FLAGS_DEBUG}>>
    $<${_dmt_cxx}:$<$<CONFIG:Release>:${DMT_CXX_CONFIG_FLAGS_RELEASE}>>
    $<${_dmt_cxx}:$<$<CONFIG:RelWithDebInfo>:${DMT_CXX_CONFIG_FLAGS_RELWITHDEBINFO}>>
    $<${_dmt_cxx}:$<$<CONFIG:MinSizeRel>:${DMT_CXX_CONFIG_FLAGS_MINSIZEREL}>>
)
unset(_dmt_cxx)

# OpenMP detection
find_package(OpenMP REQUIRED COMPONENTS CXX)

# GPU backend: DMT_GPU selects the toolchain of lib/cuda/ (CUDA or HIP). The
# library's private C++ macros (DMT_ENABLE_CUDA/HIP/GPU) follow from it
# (lib/CMakeLists.txt).
include(dmtGPU)

# CPM.cmake Setup
include(cmake/CPM.cmake)
set(CPM_USE_LOCAL_PACKAGES
    ${DMT_USE_SYSTEM_DEPS}
    CACHE BOOL "Try to find packages locally before downloading" FORCE
)
if(DEFINED ENV{CPM_SOURCE_CACHE})
  set(CPM_SOURCE_CACHE
      $ENV{CPM_SOURCE_CACHE}
      CACHE PATH "Directory to cache downloaded CPM sources"
  )
endif()

# Target naming: library target is `dmt`, exported alias is `dmt::dmt`.
set(DMT_LIBRARY_NAME ${PROJECT_NAME})
set(DMT_PYTHON_LIBRARY_NAME ${PROJECT_NAME}lib)
set(DMT_CMAKE_PACKAGE_DIR "${CMAKE_INSTALL_LIBDIR}/cmake/${PROJECT_NAME}")

# BUILD_INTERFACE keeps flags off the installed export set. PUBLIC so in-tree
# consumers (tests, pybind modules) inherit compile and -lgcov link flags.
function(dmt_enable_coverage target)
  if(NOT DMT_ENABLE_COVERAGE)
    return()
  endif()
  if(NOT
     CMAKE_CXX_COMPILER_ID
     MATCHES
     "GNU|Clang"
  )
    message(
      FATAL_ERROR
        "Code coverage requested, but not supported for compiler ${CMAKE_CXX_COMPILER_ID}."
    )
  endif()
  target_compile_options(
    ${target}
    PUBLIC $<BUILD_INTERFACE:$<$<COMPILE_LANGUAGE:CXX>:-g>>
           $<BUILD_INTERFACE:$<$<COMPILE_LANGUAGE:CXX>:--coverage>>
  )
  target_link_options(${target} PUBLIC $<BUILD_INTERFACE:--coverage>)
endfunction()

add_subdirectory(lib)
if(DMT_BUILD_PYTHON)
  add_subdirectory(src)
endif()
if(DMT_BUILD_TESTING)
  enable_testing()
  add_subdirectory(tests/cpp)
endif()
if(DMT_BUILD_BENCHMARKS)
  add_subdirectory(bench)
endif()
if(DMT_BUILD_DOCS)
  add_subdirectory(docs)
endif()

# Install / export: find_package(dmt) + target dmt::dmt
# Python wheel builds (scikit-build-core) only install the Python extension.
if(NOT DEFINED SKBUILD)
  include(CMakePackageConfigHelpers)

  set(DMT_BUILT_GPU "${DMT_GPU_BACKEND}")
  set(DMT_BUILT_WITH_LIBHIPCXX OFF)
  if(DMT_GPU_BACKEND STREQUAL "HIP" AND libhipcxx_FOUND)
    set(DMT_BUILT_WITH_LIBHIPCXX ON)
  endif()

  set(DMT_BUILT_AS_SHARED OFF)
  if(BUILD_SHARED_LIBS)
    set(DMT_BUILT_AS_SHARED ON)
  endif()

  # Install targets
  install(
    TARGETS ${DMT_LIBRARY_NAME}
    EXPORT dmtTargets
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
    INCLUDES
    DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
  )

  # Generate public version header (DMT_VERSION_MAJOR/MINOR/PATCH)
  configure_file(
    ${PROJECT_SOURCE_DIR}/cmake/dmt_version.hpp.in
    ${CMAKE_CURRENT_BINARY_DIR}/generated/include/dmt/common/version.hpp
    @ONLY
  )

  # Install headers
  install(
    DIRECTORY ${PROJECT_SOURCE_DIR}/include/
    DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
    PATTERN ".DS_Store" EXCLUDE
  )
  install(
    FILES ${CMAKE_CURRENT_BINARY_DIR}/generated/include/dmt/common/version.hpp
    DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/dmt/common
  )
  # dmtConfig.cmake's find_dependency(FFTW) (static builds) needs the finder.
  install(FILES ${PROJECT_SOURCE_DIR}/cmake/FindFFTW.cmake DESTINATION ${DMT_CMAKE_PACKAGE_DIR})

  # Generate and install export file
  install(
    EXPORT dmtTargets
    FILE dmtTargets.cmake
    NAMESPACE ${PROJECT_NAME}::
    DESTINATION ${DMT_CMAKE_PACKAGE_DIR}
  )

  configure_package_config_file(
    ${PROJECT_SOURCE_DIR}/cmake/dmtConfig.cmake.in ${CMAKE_CURRENT_BINARY_DIR}/dmtConfig.cmake
    INSTALL_DESTINATION ${DMT_CMAKE_PACKAGE_DIR}
  )

  write_basic_package_version_file(
    ${CMAKE_CURRENT_BINARY_DIR}/dmtConfigVersion.cmake
    VERSION ${PROJECT_VERSION}
    COMPATIBILITY SameMajorVersion
  )

  install(FILES ${CMAKE_CURRENT_BINARY_DIR}/dmtConfig.cmake
                ${CMAKE_CURRENT_BINARY_DIR}/dmtConfigVersion.cmake
          DESTINATION ${DMT_CMAKE_PACKAGE_DIR}
  )
endif()

# Print feature summary
include(FeatureSummary)
feature_summary(WHAT ALL)

set(_dmt_modes "CPU")
if(DMT_GPU_BACKEND STREQUAL "CUDA")
  string(APPEND _dmt_modes " + CUDA (${CMAKE_CUDA_ARCHITECTURES})")
elseif(DMT_GPU_BACKEND STREQUAL "HIP")
  string(APPEND _dmt_modes " + HIP (${CMAKE_HIP_ARCHITECTURES})")
endif()
message(STATUS "dmt build mode: ${_dmt_modes} (DMT_GPU=${DMT_GPU})")
