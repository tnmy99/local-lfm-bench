#!/usr/bin/env bash
# Build llama.cpp with CUDA for sm_75 without sudo, then fetch the F16 model.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
mkdir -p .tools .mamba models logs results research

# --- micromamba -------------------------------------------------------------
if [ ! -x .tools/bin/micromamba ]; then
  echo "[bootstrap] fetching micromamba"
  curl -Ls https://micro.mamba.pm/api/micromamba/linux-64/latest \
    | tar -xvj -C .tools bin/micromamba
fi
export MAMBA_ROOT_PREFIX="$ROOT/.mamba"

# --- CUDA 12.6 toolchain (no sudo) -----------------------------------------
if [ ! -x "$ROOT/.mamba/cuda126/bin/nvcc" ]; then
  echo "[bootstrap] creating cuda126 env"
  .tools/bin/micromamba create -y -p "$ROOT/.mamba/cuda126" \
    --override-channels -c nvidia -c conda-forge \
    'cuda-nvcc=12.6' 'cuda-cudart-dev=12.6' 'gxx_linux-64=13.4' cmake ninja
else
  echo "[bootstrap] cuda126 env present"
fi

CUDA="$ROOT/.mamba/cuda126/bin"
export PATH="$CUDA:$PATH"
# conda ships nvml.h under targets/.../include; llama.cpp includes <nvml.h>
[ -e "$ROOT/.mamba/cuda126/include/nvml.h" ] || \
  ln -sf ../targets/x86_64-linux/include/nvml.h "$ROOT/.mamba/cuda126/include/nvml.h"
echo "[bootstrap] toolchain: $(command -v cmake) / $(command -v ninja) / $(command -v nvcc)"

# --- llama.cpp --------------------------------------------------------------
if [ ! -d src/llama.cpp/.git ]; then
  echo "[bootstrap] cloning llama.cpp"
  mkdir -p src
  git clone --depth 1 https://github.com/ggml-org/llama.cpp src/llama.cpp
fi
cd src/llama.cpp
echo "[bootstrap] HEAD: $(git rev-parse --short HEAD) $(git log -1 --format=%cs)"

if [ ! -x build-cuda/bin/llama-bench ]; then
  cmake -S . -B build-cuda -G Ninja \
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
    -DCMAKE_EXE_LINKER_FLAGS="-Wl,-rpath-link,$ROOT/.mamba/cuda126/lib -Wl,-rpath,$ROOT/.mamba/cuda126/lib -L$ROOT/.mamba/cuda126/lib" \
    -DCMAKE_SHARED_LINKER_FLAGS="-Wl,-rpath-link,$ROOT/.mamba/cuda126/lib -Wl,-rpath,$ROOT/.mamba/cuda126/lib -L$ROOT/.mamba/cuda126/lib"
  cmake --build build-cuda --target llama-bench llama-cli llama-server -j 4
fi

echo "[bootstrap] build done:"
ls -la build-cuda/bin/llama-bench build-cuda/bin/llama-cli build-cuda/bin/llama-server

# --- model ------------------------------------------------------------------
cd "$ROOT"
MODEL="models/LFM3-1.7B-F16.gguf"
if [ ! -f "$MODEL" ]; then
  echo "[bootstrap] downloading $MODEL (~3.5 GB)"
  curl -L --fail --retry 3 -C - \
    -o "$MODEL.part" \
    "https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF/resolve/main/LFM3-1.7B-F16.gguf"
  mv "$MODEL.part" "$MODEL"
fi
ls -l "$MODEL"
echo "[bootstrap] OK"
