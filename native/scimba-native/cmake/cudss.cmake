# The cuDSS backend: libscimba_native_cuda, a second shared library, so that a
# CPU install never loads CUDA. cuDSS is found from CUDSS_ROOT (an archive or
# a system install) or from the nvidia-cudss-cu12 / -cu13 pip wheels of the
# Python that configures the build.
# The CUDA runtime: a toolkit when there is one, else the nvidia-cuda-runtime
# wheel that jax[cuda12] installs (headers and libcudart), given by
# CUDA_RUNTIME_ROOT. No kernel is compiled: no nvcc is needed.
set(CUDA_RUNTIME_ROOT "" CACHE PATH "Prefix with include/cuda_runtime.h and lib/libcudart")
if(CUDA_RUNTIME_ROOT)
  find_path(CUDART_INCLUDE_DIR cuda_runtime.h HINTS ${CUDA_RUNTIME_ROOT} PATH_SUFFIXES include REQUIRED)
  find_library(CUDART_LIBRARY NAMES cudart libcudart.so.12 libcudart.so.13
               HINTS ${CUDA_RUNTIME_ROOT} PATH_SUFFIXES lib lib64 REQUIRED)
  # cuda_runtime.h includes crt/host_config.h, which the nvidia-cuda-runtime
  # wheel does not ship: it is in the nvidia-cuda-nvcc wheel (installed by
  # jax[cuda12]) next to it, or in a toolkit.
  find_path(CUDA_CRT_INCLUDE_DIR crt/host_config.h
            HINTS ${CUDA_RUNTIME_ROOT} ${CUDA_RUNTIME_ROOT}/../cuda_nvcc
                  ${CUDA_RUNTIME_ROOT}/../cu12 ${CUDA_RUNTIME_ROOT}/../cu13
            PATH_SUFFIXES include)
  if(NOT CUDA_CRT_INCLUDE_DIR)
    message(FATAL_ERROR "crt/host_config.h (included by cuda_runtime.h) not found "
            "near ${CUDA_RUNTIME_ROOT}: install nvidia-cuda-nvcc-cu12 or point "
            "CUDA_RUNTIME_ROOT to a CUDA toolkit")
  endif()
  add_library(scimba_cudart INTERFACE)
  target_include_directories(scimba_cudart INTERFACE ${CUDART_INCLUDE_DIR} ${CUDA_CRT_INCLUDE_DIR})
  target_link_libraries(scimba_cudart INTERFACE ${CUDART_LIBRARY})
else()
  find_package(CUDAToolkit REQUIRED)
  add_library(scimba_cudart INTERFACE)
  target_link_libraries(scimba_cudart INTERFACE CUDA::cudart)
endif()

set(CUDSS_ROOT "" CACHE PATH "cuDSS install prefix (include/, lib/)")
set(cudss_hints ${CUDSS_ROOT})
if(NOT CUDSS_ROOT)
  find_package(Python REQUIRED COMPONENTS Interpreter)
  execute_process(
    COMMAND "${Python_EXECUTABLE}" -c
      "import importlib.util, os; s = importlib.util.find_spec('nvidia.cu12') or importlib.util.find_spec('nvidia.cu13') or importlib.util.find_spec('nvidia.cudss'); print(os.path.dirname(s.origin) if s and s.origin else (list(s.submodule_search_locations)[0] if s else ''))"
    OUTPUT_VARIABLE cudss_wheel OUTPUT_STRIP_TRAILING_WHITESPACE)
  list(APPEND cudss_hints ${cudss_wheel} ${cudss_wheel}/cudss)
endif()
find_path(CUDSS_INCLUDE_DIR cudss.h HINTS ${cudss_hints} PATH_SUFFIXES include REQUIRED)
# the wheels ship only the versioned name: libcudss.so.0 up to 0.8,
# libcudss.so.1 from 1.0 (nvidia-cudss-cu12 1.0.0.35: nvidia/cu12/lib)
find_library(CUDSS_LIBRARY NAMES cudss libcudss.so.1 libcudss.so.0 HINTS ${cudss_hints}
             PATH_SUFFIXES lib lib64 REQUIRED)
message(STATUS "cuDSS: ${CUDSS_INCLUDE_DIR} ${CUDSS_LIBRARY}")

add_library(scimba_native_cuda SHARED src/common.cc src/cudss_backend.cc)
target_include_directories(scimba_native_cuda PRIVATE ${JAX_FFI_INCLUDE_DIR} ${CUDSS_INCLUDE_DIR})
target_link_libraries(scimba_native_cuda PRIVATE scimba_cudart ${CUDSS_LIBRARY})
set_target_properties(scimba_native_cuda PROPERTIES
  CXX_VISIBILITY_PRESET hidden
  VISIBILITY_INLINES_HIDDEN ON
  # the cuDSS and CUDA runtime of the pip wheels, found next to the package
  INSTALL_RPATH "$ORIGIN/../nvidia/cu12/lib;$ORIGIN/../nvidia/cu13/lib;$ORIGIN/../nvidia/cudss/lib;$ORIGIN/../nvidia/cuda_runtime/lib")
install(TARGETS scimba_native_cuda LIBRARY DESTINATION scimba_native)
if(SCIMBA_NATIVE_DEV_COPY)
  add_custom_command(TARGET scimba_native_cuda POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy $<TARGET_FILE:scimba_native_cuda>
            ${CMAKE_CURRENT_SOURCE_DIR}/python/scimba_native/)
endif()
