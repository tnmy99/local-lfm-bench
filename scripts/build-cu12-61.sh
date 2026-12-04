#!/usr/bin/env bash
# CUDA 12.6 build with compute_61 PTX so Turing uses llama.cpp's Pascal MMQ path.
# This is the experiment the CUDA-13 warning suggests; CUDA 13 cannot compile 61.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CUDA="$ROOT/.mamba/cu126/bin"
export PATH="$CUDA:$PATH"
cd "$ROOT/src/llama.cpp"
[ -e "$ROOT/.mamba/cu126/include/nvml.h" ] || \
  ln -sf ../targets/x86_64-linux/include/nvml.h "$ROOT/.mamba/cu126/include/nvml.h"
cmake -S . -B build-cu12-61 -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES="61-virtual;80-virtual" \
  -DCMAKE_CUDA_COMPILER="$CUDA/nvcc" \
  -DCMAKE_CUDA_HOST_COMPILER="$CUDA/x86_64-conda-linux-gnu-g++" \
  -DCMAKE_C_COMPILER="$CUDA/x86_64-conda-linux-gnu-gcc" \
  -DCMAKE_CXX_COMPILER="$CUDA/x86_64-conda-linux-gnu-g++" \
  -DLLAMA_CURL=OFF \
  -DGGML_NATIVE=ON \
  -DGGML_CUDA_FORCE_MMQ=ON \
  -DGGML_CUDA_NVML=OFF \
  -DCMAKE_EXE_LINKER_FLAGS="-Wl,-rpath-link,$ROOT/.mamba/cu126/lib -Wl,-rpath,$ROOT/.mamba/cu126/lib -L$ROOT/.mamba/cu126/lib" \
  -DCMAKE_SHARED_LINKER_FLAGS="-Wl,-rpath-link,$ROOT/.mamba/cu126/lib -Wl,-rpath,$ROOT/.mamba/cu126/lib -L$ROOT/.mamba/cu126/lib"
cmake --build build-cu12-61 --target llama-server llama-cli -j 4
echo "[cu12-61] done"
