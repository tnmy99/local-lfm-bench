# local-lfm-bench

Measured llama.cpp inference for LFM3-1.7B on a GTX 1650 Ti (4 GB, Turing sm_75):
decode and prefill at several context depths, CUDA 12.6 vs 13.3, and a DSpark
speculative-decoding sweep. README.md is the public write-up; results/ holds the
raw output it summarises.

This file is the only project doc (rules, decisions, progress).

## Scope

- v1 covers **LFM3-1.7B only**: F16, Q8_0 and Q4_K_M target runs, and the DSpark draft.
- The **Inkling 2 Mini** experiment on the same laptop is separate and still in progress.
  It does not belong in this repo: keep `results/inkling-*`, `research/`, `wiki/` and
  `results/SUMMARY.md` out.
- Model weights are never committed. `models/` and `.mamba/` are local build state.

## Rules

- No source file may reach 1000 lines. Split at a module boundary, never at line 1000.
- Every commit goes through the gate: `tools/check.sh` (shell syntax, Python syntax,
  shellcheck when installed, the 1000-line cap, a forbidden-path check and a 5 MB file cap).
  Commits never use `--no-verify`.
- Wire the gate once per clone: `git config core.hooksPath .githooks`.
- Raw results are append-only. Never hand-edit a JSONL or a `spec-*.json`; add a new run.
- The README's headline numbers are a claim about `results/leaderboard.csv`. If a run is
  added or a number changes, update both in the same commit and keep the run count true.
- Commits are author'd by the repo config; keep the subject line imperative and short.

## Adding a run

```bash
scripts/bench.sh my-label models/LFM3-1.7B-F16.gguf     # writes results/my-label.jsonl
python3 scripts/leaderboard.py                          # rebuilds results/leaderboard.csv
tools/check.sh                                          # gate by hand
git add results/my-label.jsonl results/leaderboard.csv
git commit -m "Add <label> run"
```

Speculative-decoding runs go through `scripts/spec_probe.sh` / `scripts/spec_matrix.sh`
and land in `results/spec-*.json`.

## Rebuild from scratch

`scripts/bootstrap.sh` fetches micromamba, builds llama.cpp for sm_75 and downloads the
F16 model (~3.5 GB). It needs an NVIDIA driver and network; it does not need sudo.

## Current state

- 215 files tracked, about 1 MB of git, 62 llama-bench runs in `results/leaderboard.csv`.
- Latest commit is the initial published snapshot; no CI. The gate is local.
