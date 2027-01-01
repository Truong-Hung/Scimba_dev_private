# scimba-native: the sparse direct solver of scimba as XLA FFI calls.
#
# SuperLU is downloaded (pinned release, checked hash) and built as a static,
# position-independent library linked into libscimba_native; only BLAS is a
# runtime dependency (Accelerate on macOS, the system BLAS on Linux).
#
# Options:
#   -DJAX_FFI_INCLUDE_DIR=...    the XLA FFI headers (default: jax.ffi.include_dir())
#   -DSCIMBA_SUPERLU_SOURCE=...  a local SuperLU source tree (offline builds)
#   -DSCIMBA_NATIVE_CUDA=ON      the cuDSS backend (needs the CUDA toolkit and cuDSS)
#   -DSCIMBA_NATIVE_DEV_COPY=ON  copy the library into python/scimba_native (in-tree use)
cmake_minimum_required(VERSION 3.24)
project(scimba_native LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

option(SCIMBA_NATIVE_CUDA "Build the cuDSS backend" OFF)
option(SCIMBA_NATIVE_DEV_COPY "Copy the library next to the Python package sources" OFF)
set(SCIMBA_SUPERLU_SOURCE "" CACHE PATH "Local SuperLU source tree (skips the download)")
set(SUPERLU_VERSION 7.0.1)
set(SUPERLU_SHA256 86dcca1e086f8b8079990d07f00eb707fc9ef412cf3b2ce808b37956f0de2cb8)

# ---------------------------------------------------------------- XLA FFI headers
if(NOT JAX_FFI_INCLUDE_DIR)
  find_package(Python REQUIRED COMPONENTS Interpreter)
  execute_process(
    COMMAND "${Python_EXECUTABLE}" -c "import jax; print(jax.ffi.include_dir())"
    OUTPUT_VARIABLE JAX_FFI_INCLUDE_DIR OUTPUT_STRIP_TRAILING_WHITESPACE
    RESULT_VARIABLE found_jax)
  if(NOT found_jax EQUAL 0)
    message(FATAL_ERROR "jax is needed for the XLA FFI headers (or set JAX_FFI_INCLUDE_DIR)")
  endif()
endif()
message(STATUS "XLA FFI headers: ${JAX_FFI_INCLUDE_DIR}")

# ---------------------------------------------------------------- BLAS
if(APPLE)
  set(SCIMBA_BLAS_LIBRARIES "-framework Accelerate")
else()
  set(BLA_VENDOR OpenBLAS)
  find_package(BLAS)
  if(NOT BLAS_FOUND)
    unset(BLA_VENDOR)
    find_package(BLAS REQUIRED)
  endif()
  set(SCIMBA_BLAS_LIBRARIES "${BLAS_LIBRARIES}")
endif()
message(STATUS "BLAS: ${SCIMBA_BLAS_LIBRARIES}")

# ---------------------------------------------------------------- SuperLU
include(ExternalProject)
set(superlu_prefix ${CMAKE_BINARY_DIR}/superlu)
set(superlu_lib ${superlu_prefix}/lib/${CMAKE_STATIC_LIBRARY_PREFIX}superlu${CMAKE_STATIC_LIBRARY_SUFFIX})
if(SCIMBA_SUPERLU_SOURCE)
  set(superlu_source SOURCE_DIR ${SCIMBA_SUPERLU_SOURCE})
else()
  set(superlu_source
      URL https://github.com/xiaoyeli/superlu/archive/refs/tags/v${SUPERLU_VERSION}.tar.gz
      URL_HASH SHA256=${SUPERLU_SHA256}
      DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
endif()
string(REPLACE ";" "|" superlu_blas "${SCIMBA_BLAS_LIBRARIES}")
ExternalProject_Add(superlu_build
  ${superlu_source}
  LIST_SEPARATOR |
  CMAKE_ARGS
    -DCMAKE_BUILD_TYPE=Release
    -DCMAKE_C_COMPILER=${CMAKE_C_COMPILER}
    -DCMAKE_OSX_DEPLOYMENT_TARGET=${CMAKE_OSX_DEPLOYMENT_TARGET}
    -DCMAKE_OSX_ARCHITECTURES=${CMAKE_OSX_ARCHITECTURES}
    -DCMAKE_POSITION_INDEPENDENT_CODE=ON
    -DCMAKE_C_VISIBILITY_PRESET=hidden
    -DBUILD_SHARED_LIBS=OFF
    -DCMAKE_INSTALL_PREFIX=${superlu_prefix}
    -DCMAKE_INSTALL_LIBDIR=lib
    -Denable_internal_blaslib=OFF
    -DTPL_BLAS_LIBRARIES=${superlu_blas}
    -Denable_fortran=OFF
    -Denable_tests=OFF
    -Denable_examples=OFF
    -Denable_single=ON
    -Denable_double=ON
    -Denable_complex=OFF
    -Denable_complex16=ON
  BUILD_BYPRODUCTS ${superlu_lib})
add_library(superlu_static STATIC IMPORTED)
set_target_properties(superlu_static PROPERTIES IMPORTED_LOCATION ${superlu_lib})
add_dependencies(superlu_static superlu_build)

# ---------------------------------------------------------------- the library
add_library(scimba_native SHARED src/common.cc src/superlu_backend.cc)
target_include_directories(scimba_native PRIVATE ${JAX_FFI_INCLUDE_DIR} ${superlu_prefix}/include)
target_link_libraries(scimba_native PRIVATE superlu_static ${SCIMBA_BLAS_LIBRARIES})
set_target_properties(scimba_native PROPERTIES
  CXX_VISIBILITY_PRESET hidden
  VISIBILITY_INLINES_HIDDEN ON)
if(NOT APPLE)
  # Keep SuperLU's symbols private: scipy loads its own SuperLU in the same process.
  target_link_options(scimba_native PRIVATE "-Wl,--exclude-libs,ALL" "-Wl,-Bsymbolic")
endif()

if(SCIMBA_NATIVE_CUDA)
  include(cmake/cudss.cmake)
endif()

install(TARGETS scimba_native LIBRARY DESTINATION scimba_native)
if(SCIMBA_NATIVE_DEV_COPY)
  add_custom_command(TARGET scimba_native POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy $<TARGET_FILE:scimba_native>
            ${CMAKE_CURRENT_SOURCE_DIR}/python/scimba_native/)
endif()
