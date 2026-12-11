# chatak's BeAR extension (chatak/_bear_ext*.so), built against an unmodified BeAR: BeAR's headers, the static
# libraries of BeAR's Python build, and the pybind11 BeAR fetched. Build it with build.sh (it reads BeAR's compilers and
# GPU architecture from BeAR's CMake cache).
cmake_minimum_required(VERSION 3.18)
project(chatak_bear_ext LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

if(NOT BEAR_PATH)
  if(DEFINED ENV{BEAR_PATH})
    set(BEAR_PATH "$ENV{BEAR_PATH}")
  else()
    set(BEAR_PATH "$ENV{HOME}/BeAR")
  endif()
endif()
get_filename_component(BEAR_PATH "${BEAR_PATH}" ABSOLUTE)
if(NOT EXISTS "${BEAR_PATH}/src/forward_model/transmission/transmission.h")
  message(FATAL_ERROR "BeAR not found in BEAR_PATH = ${BEAR_PATH}")
endif()
message(STATUS "BeAR: ${BEAR_PATH}")

# Static libraries of BeAR's Python build (in build/ and _deps/*-build/)
function(find_bear_library variable name required)
  file(GLOB_RECURSE hits "${BEAR_PATH}/build/${name}" "${BEAR_PATH}/_deps/*/${name}")
  list(LENGTH hits count)
  if(count EQUAL 0)
    if(required)
      message(FATAL_ERROR "${name} not found in ${BEAR_PATH}/build or ${BEAR_PATH}/_deps: build BeAR (with its Python "
                          "module) first")
    endif()
    set(${variable} "" PARENT_SCOPE)
  else()
    list(GET hits 0 first)
    set(${variable} "${first}" PARENT_SCOPE)
    message(STATUS "  ${first}")
  endif()
endfunction()

find_bear_library(BEAR_LIB libbear_for_py.a TRUE)
find_bear_library(BEAR_CUDA_LIB libbear_cuda_for_py.a FALSE)
find_bear_library(BEAR_STUBS_LIB libbear_cpu_stubs_for_py.a FALSE)
find_bear_library(FASTCHEM_LIB libfastchem_lib_for_py.a TRUE)
find_bear_library(DISORT_LIB libdisortpp.a TRUE)
find_bear_library(ADDING_DOUBLING_LIB libadding_doubling.a TRUE)
find_bear_library(ADDING_DOUBLING_CUDA_LIB libadding_doubling_cuda.a FALSE)

if(BEAR_CUDA_LIB)
  set(CHATAK_BEAR_CUDA ON)
  enable_language(CUDA)
  find_package(CUDAToolkit REQUIRED)
  if(NOT BEAR_SM)
    message(FATAL_ERROR "Set BEAR_SM to BeAR's GPU architecture (e.g. 70 for V100); build.sh reads it from BeAR's "
                        "CMake cache")
  endif()
  set(CMAKE_CUDA_ARCHITECTURES ${BEAR_SM})
  set(BEAR_GPU_LIBS ${BEAR_CUDA_LIB} ${ADDING_DOUBLING_CUDA_LIB})
  set(EXT_KERNELS cloud_kernels.cu)
  message(STATUS "CUDA build of BeAR: sm_${BEAR_SM}")
elseif(BEAR_STUBS_LIB)
  set(CHATAK_BEAR_CUDA OFF)
  set(BEAR_GPU_LIBS ${BEAR_STUBS_LIB})
  set(EXT_KERNELS cloud_kernels_cpu.cpp)
  message(STATUS "CPU-only build of BeAR")
else()
  message(FATAL_ERROR "Neither libbear_cuda_for_py.a nor libbear_cpu_stubs_for_py.a was found in ${BEAR_PATH}")
endif()

find_package(OpenMP REQUIRED CXX)
find_package(LAPACK)

set(PYBIND11_FINDPYTHON ON)
add_subdirectory("${BEAR_PATH}/_deps/pybind11-src" "${CMAKE_BINARY_DIR}/pybind11")

pybind11_add_module(_bear_ext bear_ext.cpp ${EXT_KERNELS})
target_include_directories(_bear_ext PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
# BeAR's headers as system headers: their warnings are not ours
target_include_directories(_bear_ext SYSTEM PRIVATE
  "${BEAR_PATH}/src"
  "${BEAR_PATH}/_deps/boost_math-src/include"
  "${BEAR_PATH}/_deps/eigen-src"
  "${BEAR_PATH}/_deps/tomlplusplus-src/include")

# BeAR commit the extension is built against (chatak warns if BeAR's checkout differs)
execute_process(COMMAND git -C "${BEAR_PATH}" rev-parse HEAD OUTPUT_VARIABLE BEAR_COMMIT
                OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
if(NOT BEAR_COMMIT)
  set(BEAR_COMMIT "unknown")
endif()
target_compile_definitions(_bear_ext PRIVATE CHATAK_BEAR_COMMIT="${BEAR_COMMIT}")
target_compile_options(_bear_ext PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-O3>)

set(BEAR_STATIC_LIBS ${BEAR_LIB} ${BEAR_GPU_LIBS} ${FASTCHEM_LIB} ${DISORT_LIB} ${ADDING_DOUBLING_LIB})
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  # the archives refer to each other: let the linker search them repeatedly
  target_link_libraries(_bear_ext PRIVATE -Wl,--start-group ${BEAR_STATIC_LIBS} -Wl,--end-group)
else()
  target_link_libraries(_bear_ext PRIVATE ${BEAR_STATIC_LIBS})
endif()
target_link_libraries(_bear_ext PRIVATE OpenMP::OpenMP_CXX)
if(LAPACK_FOUND)
  target_link_libraries(_bear_ext PRIVATE ${LAPACK_LIBRARIES})
endif()
if(CHATAK_BEAR_CUDA)
  target_link_libraries(_bear_ext PRIVATE CUDA::cudart_static)
  # BeAR's GPU radiative transfer (linked through the emission model, i.e. occultations) calls cuBLAS
  if(TARGET CUDA::cublas)
    target_link_libraries(_bear_ext PRIVATE CUDA::cublas)
  else()
    message(FATAL_ERROR "cuBLAS (CUDA::cublas) not found in the CUDA toolkit; BeAR's GPU library needs it")
  endif()
endif()

# The module goes into the chatak package (chatak/_bear_ext*.so)
set(CHATAK_PACKAGE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../chatak")
set_target_properties(_bear_ext PROPERTIES LIBRARY_OUTPUT_DIRECTORY "${CHATAK_PACKAGE_DIR}")
message(STATUS "BeAR commit: ${BEAR_COMMIT}; output: ${CHATAK_PACKAGE_DIR}")
