# local-lfm-bench

Measured llama.cpp inference for **LFM3-1.7B on a 4 GB laptop GPU** — decode, prefill, two
CUDA toolchains, and a speculative-decoding sweep with a DSpark draft model. Everything here
was run on one laptop; raw output is in [`results/`](results/).

**Headline:** 49.8 tok/s decode at short context on F16 (91% of the card's bandwidth
ceiling), 42.5 tok/s at 16k context, 150 tok/s prefill, and **133.9 tok/s** on math with
8-bit weights plus speculation. 199 tok/s did not happen; the ceiling and why are below.

## Hardware

| | |
|---|---|
| GPU | NVIDIA GTX 1650 Ti (TU117, sm_75, 4096 MiB, 3730 MiB usable) |
| CPU | Intel i5-10300H |
| RAM | 15 GB |
| Driver | 615.78.08, performance power profile |
| OS | Linux, CUDA 13.3 and 12.6 toolchains |

Model: `LiquidAI/LFM3-1.7B-GGUF`, `LFM3-1.7B-F16.gguf` — 3,466,626,336 bytes (3.22 GiB),
1,728,801,600 parameters, no weight quantization.

Build: llama.cpp at `f6d944f` (2026-11-29), built for `CMAKE_CUDA_ARCHITECTURES=75`.
Protocol: `llama-bench`, 5 reps, median; prefill (pp) and decode (tg) measured separately.

## Best configuration

```bash
llama-server -m models/LFM3-1.7B-F16.gguf \
  -ngl 99 -fa on -ub 256 -t 4 -c 16384 \
  --host 127.0.0.1 --port 8099
```

Verified with a real `/v1/chat/completions` request: coherent reply, **45.3 tok/s** decode.
The model is a reasoning model — it fills `reasoning_content` first;
`chat_template_kwargs: {"enable_thinking": false}` gives direct answers.

## Decode vs context

CUDA 13 build, `-ngl 99 -fa on -ub 128 -t 4`:

| depth | decode tok/s |
|------:|-------------:|
| 0     | 49.8 |
| 4096  | 47.3 |
| 8192  | 45.5 |
| 16384 | 42.5 |

VRAM at 16k depth: 3666 MiB of 4096 (3730 usable). The model loads and runs with ~64 MiB
headroom; **16k is the practical context ceiling**.

## Prefill

| prompt | ub 128 | ub 256 |
|-------:|-------:|-------:|
| 128    | 150.0  | 149.6  |
| 512    | 147.5  | —      |
| 2048   | 141.9  | 148.4  |

Flag sweep (ub 64/128/256/512, flash-attention on/off, 4 vs 6 threads, KV in host RAM,
KV cache q8_0) stays within 47.9–49.8 tok/s on decode. `ub 256` is worth ~4% prefill at
2k and nothing on decode; KV q8_0 at 16k gives 43.2 vs 42.5 (+1.6%, noise).

## Speculative decoding (DSpark)

Target LFM3-1.7B **Q8_0**, draft `rasyosef/LFM3-1.7B-DSpark-GGUF` **Q8_0**, `ub 128`,
`t 4`, `temp 0.1`, `top_k 50`, `rep 1.1`. Exact drafting: the target verifies every draft.

| n-max | math | code | prose |
|------:|-----:|-----:|------:|
| 2 | 103.6 | 100.5 | 68.6 |
| 3 | 114.2 | 94.3  | 63.6 |
| **4** | **133.9** | **116.2** | **70.3** |
| 5 | 108.8 | 85.2  | 52.3 |
| 8 | 63.5  | 52.6  | 29.3 |

Notes from the sweep:

- n-max 4 is the best point. Graph capture is worth ~3%; the fixed cost is the 5-column
  verify pass, not draft length.
- `llama-cli` reaches 158.7 tok/s with the same settings where the HTTP server gives 133.9 —
  ~16% is server machinery, not compute.
- Draft quant: Q8_0 (345 MB) beats F16 (641 MB) and Q4_K_M (193 MB) — Q8 keeps acceptance
  and halves draft bytes. Target quant: Q8_0 wins; Q4_K_M loses more in acceptance than it
  gains in bytes.
- F16 target cannot be paired with a drafter on 4 GB (3307 + 329 MiB does not fit). One
  target layer on CPU loads but drops to 48.5 tok/s.
- Four concurrent prose streams: 89.4 tok/s aggregate (~23 each).

## CUDA 12.6 vs 13.3

Same source, two toolchains. No meaningful difference; CUDA 13 is marginally ahead at short
context. The llama.cpp warning about CUDA 13 and pre-Ampere MMQ does not translate into a win
for an F16 model (no MMQ path involved).

| test | CUDA 13.3 | CUDA 12.6 |
|------|----------:|----------:|
| tg, depth 0 | 49.82 | 49.24 |
| tg, 4k | 47.30 | 47.22 |
| tg, 8k | 45.45 | 45.57 |
| tg, 16k | 42.50 | 42.75 |
| pp 128 | 150.0 | 146.2 |
| pp 2048, ub 256 | 148.4 | 148.4 |

## Where it stops

192 GB/s ÷ 3.47 GB of weights ≈ **55 tok/s** for F16 decode. Measured 49.8 at short context
is 91% of that. No flag, kernel or C rewrite turns that into 2–3×; only a smaller numeric
format can (Q8_0 ceiling ~107 tok/s, Q4_K_M ~175 tok/s).

Best measured with 8-bit weights and speculation: **133.9 tok/s math, 116.2 code, 70.3
prose** (CUDA 13, n-max 4). Step accounting puts it at ~84 GB/s effective, 44% of the
ceiling; 199 needs ~66%, so the remaining work is kernel/step overhead, not flags.

## Reproduce

```bash
git clone https://github.com/tnmy99/local-lfm-bench
cd local-lfm-bench

# CUDA toolchain, llama.cpp build, F16 model (~3.5 GB download)
scripts/bootstrap.sh

# one measured run -> results/<label>.jsonl
scripts/bench.sh my-run models/LFM3-1.7B-F16.gguf

# collapse every results/*.jsonl into results/leaderboard.csv
python3 scripts/leaderboard.py
```

`bootstrap.sh` builds without sudo (micromamba + CUDA 12.6 toolchain) and fetches the F16
model from Hugging Face. Speculative-decoding scripts: `scripts/spec_probe.sh` and
`scripts/spec_matrix.sh`.

## What is not in this repo

- Model weights and the llama.cpp source tree (downloaded by `bootstrap.sh`).
- The local build environment (`models/`, `.mamba/`, `src/`, `logs/`).
- Research notes and the paper wiki.
- A separate **Inkling 2 Mini** experiment on the same laptop — still in progress, not part
  of these numbers.

## Raw data

- `results/leaderboard.csv` — 62 `llama-bench` runs, sorted by decode tok/s.
- `results/*.jsonl` — raw `llama-bench` rows (F16, Q8_0, CUDA A/B, flag sweeps).
- `results/spec-*.json` — prompt/response dumps from the DSpark screening sweep.
- `results/dspark-run*.json` — the spec-decoding runs.

## License

Apache-2.0. See [LICENSE](LICENSE).
