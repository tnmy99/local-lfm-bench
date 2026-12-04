#!/usr/bin/env bash
# Probe speculative decoding: start server, send 2 fixed requests, print timings.
# Usage: spec_probe.sh <label> <n-max> <draft.gguf> <port>
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
LABEL="${1:?label}"; NMAX="${2:?nmax}"; DRAFT="${3:?draft}"; PORT="${4:-8099}"
BIN="$ROOT/src/llama.cpp/build-cuda/bin/llama-server"

"$BIN" -m "$ROOT/models/LFM3-1.7B-Q8_0.gguf" -md "$DRAFT" \
  --spec-type draft-dspark --spec-draft-n-max "$NMAX" --spec-draft-n-min 0 \
  -ngl 99 -fa on -ub 128 -t 4 -c 16384 \
  --host 127.0.0.1 --port "$PORT" > "$ROOT/logs/spec-$LABEL.log" 2>&1 &
PID=$!
trap 'kill "$PID" 2>/dev/null || true' EXIT

for _ in $(seq 1 90); do
  if curl -sf "http://127.0.0.1:$PORT/health" >/dev/null; then break; fi
  sleep 1
done

for r in 1 2; do
  curl -s --max-time 180 "http://127.0.0.1:$PORT/v1/chat/completions" \
    -H 'Content-Type: application/json' \
    -d '{"model":"lfm3","messages":[{"role":"user","content":"Write about 250 words explaining why token generation speed on a small GPU is limited by memory bandwidth, and what speculative decoding changes. Plain prose, no lists."}],"max_tokens":400,"temperature":0.1,"top_k":50,"repetition_penalty":1.1,"chat_template_kwargs":{"enable_thinking":false}}' \
    > "$ROOT/results/spec-$LABEL-$r.json"
  python3 - "$ROOT/results/spec-$LABEL-$r.json" "$LABEL" "$r" <<'PY'
import json, sys
path, label, run = sys.argv[1], sys.argv[2], sys.argv[3]
d = json.load(open(path))
t = d.get("timings", {})
acc = t.get("draft_n_accepted", 0)
dn = t.get("draft_n", 0)
print(f"{label} run{run}: {t.get('predicted_per_second',0):.1f} tok/s | draft {acc}/{dn} accepted ({100*acc/dn if dn else 0:.1f}%) | tokens {d['usage']['completion_tokens']}")
PY
done
