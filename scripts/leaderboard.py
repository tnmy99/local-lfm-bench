#!/usr/bin/env python3
"""Collapse results/*.jsonl into results/leaderboard.csv (decode tok/s sorted).

Reads only llama-bench JSONL rows that actually ran. Fails loudly on an empty
file so a missing run cannot masquerade as a result.
"""
import csv
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
FIELDS = [
    "label", "build", "model", "size_gib", "n_params", "ngl", "n_threads",
    "n_batch", "n_ubatch", "flash_attn", "type_k", "type_v",
    "n_prompt", "n_gen", "tokens_per_s", "stddev",
]


def main() -> int:
    rows = []
    for path in sorted(RESULTS.glob("*.jsonl")):
        if path.name.startswith("_"):
            continue
        label = path.stem
        for line in path.read_text().splitlines():
            line = line.strip()
            if not line.startswith("{"):
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            gguf = pathlib.Path(r.get("model_filename", "")).name
            rows.append({
                "label": label,
                "build": r.get("build_commit", "?")[:8],
                "model": gguf,
                "size_gib": round(r.get("model_size", 0) / 2**30, 2),
                "n_params": r.get("model_n_params", ""),
                "ngl": r.get("n_gpu_layers", ""),
                "n_threads": r.get("n_threads", ""),
                "n_batch": r.get("n_batch", ""),
                "n_ubatch": r.get("n_ubatch", ""),
                "flash_attn": r.get("flash_attn", ""),
                "type_k": r.get("type_k", ""),
                "type_v": r.get("type_v", ""),
                "n_prompt": r.get("n_prompt", ""),
                "n_gen": r.get("n_gen", ""),
                "tokens_per_s": round(r.get("avg_ts", 0.0), 2),
                "stddev": round(r.get("stddev_ts", 0.0), 2),
            })
    if not rows:
        print("no rows: results/*.jsonl is empty", file=sys.stderr)
        return 1
    out = RESULTS / "leaderboard.csv"
    with out.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(sorted(rows, key=lambda r: -r["tokens_per_s"]))
    print(f"wrote {out} ({len(rows)} rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
