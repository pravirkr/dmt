# Finds the single-precision FFTW 3 library.
#
#   find_package(FFTW [REQUIRED] COMPONENTS FLOAT_LIB)
#
# FLOAT_LIB is the only component. Result:
#   FFTW::Float           imported target
#   FFTW_FOUND, FFTW_FLOAT_LIB_FOUND, FFTW_VERSION (from pkg-config, if known)
#   FFTW_LIBRARIES, FFTW_INCLUDE_DIRS
# Input:
#   FFTW_ROOT (or the environment variable FFTWDIR)  search only this prefix
#   FFTW_USE_STATIC_LIBS                             accept only a static library
include(FindPackageHandleStandardArgs)

if(NOT FFTW_ROOT AND DEFINED ENV{FFTWDIR})
  set(FFTW_ROOT "$ENV{FFTWDIR}")
endif()
if(FFTW_ROOT)
  set(_fftw_lib_search PATHS "${FFTW_ROOT}" NO_DEFAULT_PATH)
  set(_fftw_inc_search ${_fftw_lib_search})
else()
  find_package(PkgConfig QUIET)
  if(PKG_CONFIG_FOUND)
    pkg_check_modules(PKG_FFTW QUIET fftw3f)
    set(FFTW_VERSION "${PKG_FFTW_VERSION}")
  endif()
  set(_fftw_lib_search HINTS ${PKG_FFTW_LIBRARY_DIRS})
  set(_fftw_inc_search HINTS ${PKG_FFTW_INCLUDE_DIRS})
endif()

set(_fftw_saved_suffixes "${CMAKE_FIND_LIBRARY_SUFFIXES}")
if(FFTW_USE_STATIC_LIBS)
  set(CMAKE_FIND_LIBRARY_SUFFIXES "${CMAKE_STATIC_LIBRARY_SUFFIX}")
endif()
find_library(
  FFTW_FLOAT_LIB
  NAMES fftw3f libfftw3f-3 ${_fftw_lib_search}
  PATH_SUFFIXES lib lib64
)
set(CMAKE_FIND_LIBRARY_SUFFIXES "${_fftw_saved_suffixes}")
find_path(
  FFTW_INCLUDE_DIRS
  NAMES fftw3.h ${_fftw_inc_search}
  PATH_SUFFIXES include
)
mark_as_advanced(FFTW_FLOAT_LIB FFTW_INCLUDE_DIRS)

set(FFTW_LIBRARIES "")
set(FFTW_FLOAT_LIB_FOUND FALSE)
if(FFTW_FLOAT_LIB)
  set(FFTW_LIBRARIES "${FFTW_FLOAT_LIB}")
  set(FFTW_FLOAT_LIB_FOUND TRUE)
endif()
find_package_handle_standard_args(
  FFTW
  REQUIRED_VARS FFTW_FLOAT_LIB FFTW_INCLUDE_DIRS
  VERSION_VAR FFTW_VERSION
  HANDLE_COMPONENTS
)

# Created once: a project may run find_package(FFTW) before find_package(dmt).
if(FFTW_FOUND AND NOT TARGET FFTW::Float)
  add_library(FFTW::Float INTERFACE IMPORTED)
  set_target_properties(
    FFTW::Float PROPERTIES INTERFACE_INCLUDE_DIRECTORIES "${FFTW_INCLUDE_DIRS}"
                           INTERFACE_LINK_LIBRARIES "${FFTW_FLOAT_LIB}"
  )
endif()
