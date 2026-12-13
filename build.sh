#!/bin/sh
# Configure and build ncm against one backend:
#   ./build.sh cuda [N] sibling ../nnCUDA  (CUDA nn. N is the architecture, such as 75 or 86.
#                        The default is 86. CMAKE_CUDA_ARCHITECTURES is used when N is omitted.)
#   ./build.sh opencl   sibling ../nnCL    (OpenCL)
#   ./build.sh amd      sibling ../nnROCm  (ROCm, architecture gfx1152 unless CMAKE_HIP_ARCHITECTURES is set)
#   ./build.sh arc      sibling ../nnArc   (Intel Arc, SYCL via icpx, JIT SPIR-V)
#   ./build.sh agx      sibling ../nnAGX   (Apple AGX, Metal; macOS only)
#   ./build.sh cpu      sibling ../nnCPU   (Multithreaded CPU-only)
#   ./build.sh cuda_cpu [N] sibling ../nnCUDA_CPU
#                        (CUDA nn that can place a suffix of layers on the CPU.
#                        N is the architecture, as for cuda. The default keeps every layer on CUDA.)
# With no argument, NN_SOURCE is used when set. Otherwise OpenCL is chosen when
# ../nnCL is present and nvcc is not, CPU is chosen when ../nnCPU is present and
# nvcc is not, and CUDA is chosen otherwise.
set -eu

cd "$(dirname "$0")"

usage() {
  echo "usage: ./build.sh [cuda|cuda_cpu|opencl|amd|arc|agx|cpu] [arch]" >&2
  exit 1
}

if [ "$#" -gt 2 ]; then
  usage
fi

backend="${1:-}"
cuda_arch="${2:-}"
nn_source="${NN_SOURCE:-}"

case "$backend" in
  cuda|nn|nncuda|nnCUDA)
    nn_source="$(CDPATH= cd ../nnCUDA && pwd)"
    ;;
  cuda_cpu|cuda-cpu|nncuda_cpu|nnCUDA_CPU)
    nn_source="$(CDPATH= cd ../nnCUDA_CPU && pwd)"
    ;;
  opencl|nncl|nnCL)
    nn_source="$(CDPATH= cd ../nnCL && pwd)"
    ;;
  amd|rocm|nnrocm|nnROCm)
    nn_source="$(CDPATH= cd ../nnROCm && pwd)"
    ;;
  arc|intel|nnarc|nnArc)
    nn_source="$(CDPATH= cd ../nnArc && pwd)"
    ;;
  agx|apple|nnagx|nnAGX)
    nn_source="$(CDPATH= cd ../nnAGX && pwd)"
    ;;
  cpu|nncpu|nnCPU)
    nn_source="$(CDPATH= cd ../nnCPU && pwd)"
    ;;
  "")
    if [ -z "$nn_source" ]; then
      if [ -f ../nnCL/src/kernels.cl ] && ! command -v nvcc >/dev/null 2>&1; then
        nn_source="$(CDPATH= cd ../nnCL && pwd)"
      elif [ -f ../nnCPU/src/thread_pool.cpp ] && ! command -v nvcc >/dev/null 2>&1; then
        nn_source="$(CDPATH= cd ../nnCPU && pwd)"
      else
        nn_source="$(CDPATH= cd ../nnCUDA && pwd)"
      fi
    else
      nn_source="$(CDPATH= cd "$nn_source" && pwd)"
    fi
    ;;
  *)
    usage
    ;;
esac

if [ -n "$cuda_arch" ]; then
  case "$cuda_arch" in
    *[!0-9]*|0*)
      echo "ncm: CUDA architecture must be a number such as 75 or 86" >&2
      exit 1
      ;;
  esac
  if [ -f "$nn_source/src/kernels.cl" ] || [ -f "$nn_source/src/elementwise.hip" ] ||
     [ -f "$nn_source/src/elementwise.cpp" ] || [ -f "$nn_source/src/kernels.metal" ] ||
     { [ -f "$nn_source/src/thread_pool.cpp" ] && [ ! -f "$nn_source/include/nn/place.hpp" ]; }; then
    echo "ncm: the architecture number is only for the CUDA backend" >&2
    exit 1
  fi
fi

# Resolve icpx before touching build/. A missing compiler must not clear a cache
# that was configured for another backend.
arc_cxx=""
if [ -f "$nn_source/src/elementwise.cpp" ] && [ ! -f "$nn_source/src/kernels.cl" ] &&
   [ ! -f "$nn_source/src/elementwise.hip" ]; then
  if [ -n "${CMAKE_CXX_COMPILER:-}" ] && [ -x "${CMAKE_CXX_COMPILER}" ] &&
     [ "$(basename "${CMAKE_CXX_COMPILER}")" = "icpx" ]; then
    arc_cxx="${CMAKE_CXX_COMPILER}"
  fi
  if [ -z "$arc_cxx" ]; then
    for candidate in \
        /opt/intel/oneapi/compiler/latest/bin/icpx \
        /opt/intel/oneapi/compiler/2026.0/bin/icpx
    do
      if [ -x "$candidate" ]; then
        arc_cxx="$candidate"
        break
      fi
    done
  fi
  if [ -z "$arc_cxx" ] && command -v icpx >/dev/null 2>&1; then
    arc_cxx="$(command -v icpx)"
  fi
  if [ -z "$arc_cxx" ]; then
    echo "ncm: icpx was not found. Install intel-oneapi-dpcpp-cpp." >&2
    exit 1
  fi
fi

# Refuse before touching build/. A non-Apple host must not clear a cache that
# was configured for another backend.
if [ -f "$nn_source/src/kernels.metal" ] && [ "$(uname -s)" != "Darwin" ]; then
  echo "ncm: nnAGX needs Apple Metal. This host is $(uname -s)." >&2
  exit 1
fi

if [ -f build/CMakeCache.txt ]; then
  cached="$(sed -n 's/^NN_SOURCE:[A-Z]*=//p' build/CMakeCache.txt)"
  if [ -n "$cached" ] && [ "$cached" != "$nn_source" ]; then
    echo "ncm: clearing build/ configured with $cached" >&2
    rm -rf build
  fi
fi

if [ -f "$nn_source/src/kernels.cl" ]; then
  echo "ncm backend: OpenCL ($nn_source)"
  cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DNN_SOURCE="$nn_source"
elif [ -f "$nn_source/src/elementwise.hip" ]; then
  echo "ncm backend: ROCm ($nn_source)"
  cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DNN_SOURCE="$nn_source" \
    -DCMAKE_HIP_COMPILER="${CMAKE_HIP_COMPILER:-/opt/rocm/bin/amdclang++}" \
    -DCMAKE_HIP_ARCHITECTURES="${CMAKE_HIP_ARCHITECTURES:-gfx1152}"
elif [ -f "$nn_source/src/elementwise.cpp" ]; then
  echo "ncm backend: Arc ($nn_source)"
  cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DNN_SOURCE="$nn_source" \
    -DCMAKE_CXX_COMPILER="$arc_cxx"
elif [ -f "$nn_source/src/kernels.metal" ]; then
  echo "ncm backend: AGX ($nn_source)"
  cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DNN_SOURCE="$nn_source"
elif [ -f "$nn_source/src/thread_pool.cpp" ] && [ ! -f "$nn_source/include/nn/place.hpp" ]; then
  echo "ncm backend: CPU ($nn_source)"
  cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DNN_SOURCE="$nn_source"
else
  # C++ sources in nn include CUDA headers. The HPC SDK nvcc rejects GCC later than 15.
  host_cxx="${CXX:-}"
  if [ -z "$host_cxx" ]; then
    host_cxx="$(command -v c++ || command -v g++ || true)"
  fi
  if [ -z "$host_cxx" ]; then
    echo "ncm: no C++ host compiler found" >&2
    exit 1
  fi
  is_gcc=""
  if "$host_cxx" --version 2>/dev/null | grep -qiE 'gcc|g\+\+|free software foundation'; then
    is_gcc=1
  fi
  major=""
  if [ -n "$is_gcc" ]; then
    major="$("$host_cxx" -dumpversion 2>/dev/null | cut -d. -f1)"
  fi
  if [ -n "$major" ] && [ "$major" -gt 15 ] && command -v g++-15 >/dev/null 2>&1; then
    echo "ncm host compiler: g++-15 (GCC $major is newer than this CUDA build allows)" >&2
    host_cxx="$(command -v g++-15)"
  fi
  if [ -n "$host_cxx" ] && [ -f build/CMakeCache.txt ]; then
    cached="$(sed -n 's/^CMAKE_CXX_COMPILER:FILEPATH=//p' build/CMakeCache.txt)"
    if [ -n "$cached" ] && [ "$cached" != "$host_cxx" ]; then
      echo "ncm: clearing build/ configured with $cached" >&2
      rm -rf build
    fi
  fi
  arch="${cuda_arch:-${CMAKE_CUDA_ARCHITECTURES:-86}}"
  cuda_label="CUDA"
  if [ -f "$nn_source/include/nn/place.hpp" ]; then
    cuda_label="CUDA/CPU"
  fi
  echo "ncm backend: $cuda_label ($nn_source) arch $arch"
  cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DNN_SOURCE="$nn_source" \
    -DCMAKE_CUDA_ARCHITECTURES="$arch" \
    -DCMAKE_CXX_COMPILER="$host_cxx" -DCMAKE_CUDA_HOST_COMPILER="$host_cxx"
fi

cmake --build build -j --target ncm_tests train_tiny generate train_data chat finetune
./build/ncm_tests
./build/train_tiny
