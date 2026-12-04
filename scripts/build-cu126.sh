#!/usr/bin/env bash
# Second toolchain: CUDA 12.6, same llama.cpp source. llama.cpp warns that CUDA 13
# cannot compile the Pascal/Turing MMQ path (compute_61), so this build is the A/B.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CUDA="$ROOT/.mamba/cu126/bin"
export PATH="$CUDA:$PATH"
cd "$ROOT/src/llama.cpp"
"$CUDA/nvcc" --version | tail -2
[ -e "$ROOT/.mamba/cu126/include/nvml.h" ] || \
  ln -sf ../targets/x86_64-linux/include/nvml.h "$ROOT/.mamba/cu126/include/nvml.h"
cmake -S . -B build-cu126 -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES=75 \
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
cmake --build build-cu126 --target llama-bench llama-cli -j 4
echo "[cu126] done"
