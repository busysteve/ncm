cmake_minimum_required(VERSION 3.24)

project(ncm LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Sibling checkout of CUDA nnCUDA (../nnCUDA), CUDA/CPU nnCUDA_CPU (../nnCUDA_CPU),
# OpenCL nnCL (../nnCL), ROCm nnROCm (../nnROCm), Arc nnArc (../nnArc),
# AGX nnAGX (../nnAGX), or CPU nnCPU (../nnCPU).
# ./build.sh cuda [arch]|cuda_cpu [arch]|opencl|amd|arc|agx|cpu sets this. The selected tree's own tests stay out of `all`.
set(NN_SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/../nnCUDA" CACHE PATH "path to CUDA nnCUDA, CUDA/CPU nnCUDA_CPU, OpenCL nnCL, ROCm nnROCm, Arc nnArc, AGX nnAGX, or CPU nnCPU")
if(NOT EXISTS "${NN_SOURCE}/CMakeLists.txt")
  message(FATAL_ERROR "NN_SOURCE has no CMakeLists.txt: ${NN_SOURCE}")
endif()
# nnCL ships src/kernels.cl. nnROCm ships elementwise.hip. nnArc ships elementwise.cpp.
# nnAGX ships src/kernels.metal. nnCUDA_CPU ships include/nn/place.hpp.
# nnCPU ships src/thread_pool.cpp and not place.hpp. The CUDA tree has none of those.
set(NN_IS_OPENCL FALSE)
set(NN_IS_ROCM FALSE)
set(NN_IS_ARC FALSE)
set(NN_IS_AGX FALSE)
set(NN_IS_CPU FALSE)
set(NN_IS_CUDA_CPU FALSE)
if(EXISTS "${NN_SOURCE}/src/kernels.cl")
  set(NN_IS_OPENCL TRUE)
elseif(EXISTS "${NN_SOURCE}/src/elementwise.hip")
  set(NN_IS_ROCM TRUE)
elseif(EXISTS "${NN_SOURCE}/src/elementwise.cpp")
  set(NN_IS_ARC TRUE)
elseif(EXISTS "${NN_SOURCE}/src/kernels.metal")
  set(NN_IS_AGX TRUE)
elseif(EXISTS "${NN_SOURCE}/include/nn/place.hpp")
  set(NN_IS_CUDA_CPU TRUE)
elseif(EXISTS "${NN_SOURCE}/src/thread_pool.cpp")
  set(NN_IS_CPU TRUE)
endif()
if(NN_IS_AGX)
  if(NOT APPLE)
    message(FATAL_ERROR "nnAGX builds only on Apple platforms (Metal).")
  endif()
  enable_language(OBJCXX)
elseif(NN_IS_ROCM)
  if(NOT DEFINED CMAKE_HIP_COMPILER)
    set(CMAKE_HIP_COMPILER /opt/rocm/bin/amdclang++)
  endif()
  if(NOT DEFINED CMAKE_HIP_ARCHITECTURES)
    set(CMAKE_HIP_ARCHITECTURES gfx1152)
  endif()
  # Enable HIP in this directory so executables can link nnROCm device code.
  # The nested project() call does not publish CMAKE_HIP_LINK_EXECUTABLE here.
  enable_language(HIP)
elseif(NOT NN_IS_OPENCL AND NOT NN_IS_ARC AND NOT NN_IS_CPU AND NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES 86)
endif()
add_subdirectory(${NN_SOURCE} nn_build EXCLUDE_FROM_ALL)
if(NN_IS_OPENCL)
  message(STATUS "ncm backend: OpenCL (${NN_SOURCE})")
elseif(NN_IS_ROCM)
  message(STATUS "ncm backend: ROCm (${NN_SOURCE})")
elseif(NN_IS_ARC)
  message(STATUS "ncm backend: Arc (${NN_SOURCE})")
elseif(NN_IS_AGX)
  message(STATUS "ncm backend: AGX (${NN_SOURCE})")
elseif(NN_IS_CUDA_CPU)
  message(STATUS "ncm backend: CUDA/CPU (${NN_SOURCE})")
elseif(NN_IS_CPU)
  message(STATUS "ncm backend: CPU (${NN_SOURCE})")
else()
  message(STATUS "ncm backend: CUDA (${NN_SOURCE})")
endif()

find_package(Threads REQUIRED)

add_library(ncm STATIC
  src/checkpoint.cpp
  src/codec.cpp
  src/data.cpp
  src/dialogue.cpp
  src/generate.cpp
  src/hierarchy.cpp
  src/model.cpp
  src/parallel.cpp
  src/presets.cpp
  src/train.cpp
  src/trunk.cpp
)
target_link_libraries(ncm PUBLIC nn Threads::Threads)
target_include_directories(ncm
  PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include
  PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src
)

add_executable(ncm_tests tests/test_ncm.cpp)
target_link_libraries(ncm_tests PRIVATE ncm)
if(NOT NN_IS_ARC AND NOT NN_IS_AGX)
  target_compile_definitions(ncm_tests PRIVATE NCM_NN_ACTIVATION_DTYPE)
endif()

add_executable(train_tiny examples/train_tiny.cpp)
target_link_libraries(train_tiny PRIVATE ncm)

add_executable(generate examples/generate.cpp)
target_link_libraries(generate PRIVATE ncm)

add_executable(train_data examples/train_data.cpp)
target_link_libraries(train_data PRIVATE ncm)

add_executable(chat examples/chat.cpp)
target_link_libraries(chat PRIVATE ncm)

add_executable(finetune examples/finetune.cpp)
target_link_libraries(finetune PRIVATE ncm)

# nnROCm device code is linked by the HIP compiler. Host objects stay C++.
# nnArc device code is linked with -fsycl.
set(NCM_BINS ncm_tests train_tiny generate train_data chat finetune)
if(NN_IS_ROCM)
  set_target_properties(${NCM_BINS} PROPERTIES LINKER_LANGUAGE HIP)
endif()
if(NN_IS_ARC)
  foreach(ncm_bin ${NCM_BINS})
    target_compile_options(${ncm_bin} PRIVATE -fsycl)
    target_link_options(${ncm_bin} PRIVATE -fsycl)
  endforeach()
endif()

enable_testing()
add_test(NAME ncm_tests COMMAND ncm_tests)
