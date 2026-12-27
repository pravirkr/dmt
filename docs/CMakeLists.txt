# docs/CMakeLists.txt
# conf.py runs Doxygen for the C++ API page.
find_program(SPHINX_EXECUTABLE sphinx-build)
if(SPHINX_EXECUTABLE)
  add_custom_target(
    docs
    COMMAND ${SPHINX_EXECUTABLE} -b html "${CMAKE_CURRENT_SOURCE_DIR}"
            "${CMAKE_CURRENT_BINARY_DIR}/html"
    COMMENT "Building the HTML documentation"
    VERBATIM
  )
  message(STATUS "Configured documentation target: 'ninja docs' or 'make docs'")
else()
  message(STATUS "sphinx-build not found; 'docs' target unavailable")
endif()
