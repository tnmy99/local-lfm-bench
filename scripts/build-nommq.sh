#!/usr/bin/env bash
# CUDA 13.3 build without FORCE_MMQ: lets llama.cpp choose cuBLAS where it can,
# which may serve the 5-7 column verify pass better than the MMQ path.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CUDA="$ROOT/.mamba/cuda126/bin"
export PATH="$CUDA:$PATH"
cd "$ROOT/src/llama.cpp"
[ -e "$ROOT/.mamba/cuda126/include/nvml.h" ] || \
  ln -sf ../targets/x86_64-linux/include/nvml.h "$ROOT/.mamba/cuda126/include/nvml.h"
cmake -S . -B build-nommq -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES=75 \
  -DCMAKE_CUDA_COMPILER="$CUDA/nvcc" \
  -DCMAKE_CUDA_HOST_COMPILER="$CUDA/x86_64-conda-linux-gnu-g++" \
  -DCMAKE_C_COMPILER="$CUDA/x86_64-conda-linux-gnu-gcc" \
  -DCMAKE_CXX_COMPILER="$CUDA/x86_64-conda-linux-gnu-g++" \
  -DLLAMA_CURL=OFF \
  -DGGML_NATIVE=ON \
  -DGGML_CUDA_FORCE_MMQ=OFF \
  -DGGML_CUDA_NVML=OFF \
  -DCMAKE_EXE_LINKER_FLAGS="-Wl,-rpath-link,$ROOT/.mamba/cuda126/lib -Wl,-rpath,$ROOT/.mamba/cuda126/lib -L$ROOT/.mamba/cuda126/lib" \
  -DCMAKE_SHARED_LINKER_FLAGS="-Wl,-rpath-link,$ROOT/.mamba/cuda126/lib -Wl,-rpath,$ROOT/.mamba/cuda126/lib -L$ROOT/.mamba/cuda126/lib"
cmake --build build-nommq --target llama-server llama-cli -j 4
echo "[nommq] done"
