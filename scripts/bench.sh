#!/usr/bin/env bash
# One llama-bench run -> results/<label>.jsonl (raw, never edited by hand).
# Usage: scripts/bench.sh <label> <model.gguf> [extra llama-bench flags...]
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BIN="$ROOT/src/llama.cpp/build-cuda/bin/llama-bench"
LABEL="${1:?label}"; MODEL="${2:?model}"; shift 2
mkdir -p "$ROOT/results"
OUT="$ROOT/results/$LABEL.jsonl"
echo "[bench] $LABEL  $(basename "$MODEL")  $*"
"$BIN" -m "$MODEL" -p 128 -n 64 -r 5 -o jsonl "$@" | tee "$OUT"
