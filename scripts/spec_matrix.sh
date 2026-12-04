#!/usr/bin/env bash
# Screening sweep for DSpark: math + code prompts, prints tok/s and acceptance.
# Usage: spec_matrix.sh <label> <n-max> <p-min> <draft.gguf>
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
LABEL="${1:?label}"; NMAX="${2:?nmax}"; PMIN="${3:-0}"; DRAFT="${4:?draft}"; shift 4
PORT=8099
BIN="${BIN:-$ROOT/src/llama.cpp/build-cuda/bin/llama-server}"
TARGET="${TARGET:-$ROOT/models/LFM3-1.7B-Q8_0.gguf}"

# A stale server on the port silently answers the probes. Refuse that.
if ss -ltn "sport = :$PORT" | grep -q ":$PORT"; then
  echo "[spec] port $PORT already in use; killing the listener" >&2
  OLD=$(ss -ltnp "sport = :$PORT" | grep -o 'pid=[0-9]*' | head -1 | cut -d= -f2)
  [ -n "$OLD" ] && kill "$OLD" 2>/dev/null
  sleep 2
fi

"$BIN" -m "$TARGET" -md "$DRAFT" \
  --spec-type draft-dspark --spec-draft-n-max "$NMAX" --spec-draft-n-min 0 \
  --spec-draft-p-min "$PMIN" \
  -ngl 99 -fa on -ub 128 -t 4 -c 16384 "$@" \
  --host 127.0.0.1 --port "$PORT" > "$ROOT/logs/spec-$LABEL.log" 2>&1 &
PID=$!
trap 'kill "$PID" 2>/dev/null || true' EXIT
for _ in $(seq 1 90); do curl -sf "http://127.0.0.1:$PORT/health" >/dev/null && break; sleep 1; done

probe() {
  local tag="$1"; local prompt="$2"; local out="$ROOT/results/spec-$LABEL-$tag.json"
  curl -s --max-time 180 "http://127.0.0.1:$PORT/v1/chat/completions" \
    -H 'Content-Type: application/json' \
    -d "$(python3 -c 'import json,sys; print(json.dumps({"model":"lfm3","messages":[{"role":"user","content":sys.argv[1]}],"max_tokens":350,"temperature":0.1,"top_k":50,"repetition_penalty":1.1,"chat_template_kwargs":{"enable_thinking":False}}))' "$prompt")" \
    > "$out"
  python3 - "$out" "$LABEL" "$tag" <<'PY'
import json, sys
d = json.load(open(sys.argv[1])); t = d.get("timings", {})
acc = t.get("draft_n_accepted", 0); dn = t.get("draft_n", 0)
print(f"{sys.argv[2]}/{sys.argv[3]}: {t.get('predicted_per_second',0):.1f} tok/s | {acc}/{dn} ({100*acc/dn if dn else 0:.1f}%) | {d['usage']['completion_tokens']} tok")
PY
}

probe math "A train travels 240 km in 3 hours, then 180 km in 2 hours. What is its average speed for the whole journey? Show the arithmetic step by step."
probe code "Write a Python function merge_sorted(a, b) that merges two sorted lists into one sorted list without using sorted(). Include a docstring and three assertions."
probe prose "Write about 250 words explaining why token generation speed on a small GPU is limited by memory bandwidth, and what speculative decoding changes. Plain prose, no lists."
