#!/usr/bin/env bash
# Project gate. Runs in the pre-commit hook and by hand.
set -euo pipefail
cd "$(dirname "$0")/.."

fail() { echo "FAIL: $*" >&2; exit 1; }

echo "== shell syntax =="
for f in scripts/*.sh; do
  bash -n "$f" || fail "bash -n $f"
done

echo "== python syntax =="
python3 - <<'PY'
import pathlib
for p in sorted(pathlib.Path("scripts").glob("*.py")):
    compile(p.read_text(), str(p), "exec")
PY

if command -v shellcheck >/dev/null 2>&1; then
  echo "== shellcheck =="
  shellcheck -S warning scripts/*.sh || fail "shellcheck"
fi

echo "== size cap (1000 lines) =="
for f in scripts/*.sh scripts/*.py; do
  n=$(wc -l < "$f")
  [ "$n" -lt 1000 ] || fail "$f has $n lines"
done

echo "== forbidden paths =="
bad=$(git ls-files | grep -E '^(models|\.mamba|src|logs|research|wiki)/|^results/inkling-|^results/SUMMARY\.md$' || true)
if [ -n "$bad" ]; then
  printf '%s\n' "$bad" >&2
  fail "forbidden path tracked"
fi

echo "== tracked file size (max 5 MB) =="
big=$(git ls-files -z | xargs -0 -r du -b 2>/dev/null | awk '$1 > 5*1024*1024 {print}')
[ -z "$big" ] || fail "file over 5 MB: $big"

echo "== required docs =="
[ -f README.md ] || fail "README.md missing"
[ -f LICENSE ] || fail "LICENSE missing"

echo "== all gates passed =="
