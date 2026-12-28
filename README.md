# Drafts on Two Clocks — exact batched inference on one T4

`submission.py::make_engine(context, variant)` implements an exact greedy inference
engine for Qwen/Qwen2.5-1.5B (revision `8faed761d45a263340a0528343f099c05c9a4323`,
FP16) on a single Colab NVIDIA T4. It supports `"optimized"` and `"ablation"`.
No draft model, no cross-request token mixing, and no cross-trial state are used.

## Method

The reference target-only engine forwards one request at a time and rebuilds its
KV cache by concatenation on every step. We replace that with:

1. **Static-slot KV pool** (`engine/cache.py`): one FP16 tensor of shape
   `[layers, 2, slots, kv_heads, 832, head_dim]` allocated once per replay.
   Slots are written in place and never compacted or concatenated.
2. **Batched exact forward** (`engine/forward.py`): all decoding requests advance
   in a single forward and eligible prefill jobs are packed into a single forward.
   Attention uses explicit masks for ragged batches and `torch.argmax` for greedy
   tie-breaking (lowest token ID). `@torch.inference_mode()` prevents autograd
   graph accumulation and keeps T4 peak memory near model size (~3.2 GiB).
3. **Adaptive prefill chunking** (`engine/scheduler.py`, `optimized`): a
   Reservoir-style jitter cap bounds prefill work packed into a step while
   decode streams run, with an online cost model, a small quantile reserve, and
   banked slack. Chunks stay on 128-token boundaries.
4. **Chained block-hash prefix reuse** (`engine/cache.py`): exact 128-token
   prompt blocks from finished requests can be copied into new slots (with the
   last prompt token recomputed) when a prefix matches.

The **ablation** variant uses the exact same cache, batching and prefix path,
but replaces adaptive chunking with one fixed 128-token prefill chunk for the
oldest prefill request per step (`PREFILL_PACK=0`, fixed chunk budget). This
isolates the contribution of jitter-capped prefill packing/scheduling.

All knobs are overridable with `IIPC_*` environment variables (`engine/config.py`).

## Reproduce `results/practice.json` on a Colab T4

Start with a Colab runtime with one hosted NVIDIA T4, then run from this commit:

```bash
git clone https://github.com/dhruvkjain/infer_experiment.git
cd infer_experiment
python benchmark/setup_t4.py
python benchmark/prepare_inputs.py --out public-inputs.json
python benchmark/practice.py --public-inputs public-inputs.json --out results/practice.json
```

The last command warms up, replays both public workloads (`burst`, `pressure`)
three times each for `baseline`, `optimized`, and `ablation` with fresh state,
and writes the required raw JSON to `results/practice.json`. To regenerate
`report.pdf` from that JSON (needs `reportlab`):
`python -m pip install reportlab && python benchmark/make_report.py`. Optional
canary check against `public-oracle.json`:

```bash
python benchmark/practice.py --public-inputs public-inputs.json --trials 1 \
  --variants optimized --workloads burst --canary --out results/canary.json
```

A CPU-only logic check that needs no model download:

```bash
python benchmark/practice.py --tiny --trials 1 --out results/tiny-check.json
python benchmark/debug_exact.py
```

## Measured practice results (3-trial medians, T4 FP16)

| Workload | Variant | Exact | p95 TTFT (ms) | p95 worst gap (ms) | Makespan (ms) | Peak (MiB) | Forwards |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Burst | baseline | 1.000 | 7542.7 | — | 11089.1 | 3071.0 | — |
| Burst | optimized | 1.000 | 1769.5 | — | 2817.2 | 3192.2 | 74 |
| Burst | ablation | 1.000 | 2045.5 | — | 3085.1 | 3164.8 | 89 |
| Pressure | baseline | 1.000 | 11858.3 | 399.4 | 13191.4 | 3084.4 | — |
| Pressure | optimized | 1.000 | 3031.1 | 111.5 | 3942.1 | 3178.4 | 101 |
| Pressure | ablation | 1.000 | 3423.0 | 117.7 | 4363.5 | 3173.0 | 118 |

Optimized improves Burst p95 TTFT by **4.26×** and Pressure p95 worst inter-token
gap by **3.58×** while matching the oracle exactly (all requests, all trials),
with makespan at 25–30% of baseline and Pressure p95 TTFT at 25.6% of baseline.

See `report.pdf` for the mechanism-to-counter analysis and observed limits.

## Benchmarking and profiling tools

All experimental outputs are ignored by git except the final `results/practice.json`.
See `TODO.md` for the full optimization roadmap.

```bash
# Shape x SDPA backend x GQA expansion matrix (CUDA events + host enqueue time)
python benchmark/profile_shapes.py --out results/profile-shapes.json
python benchmark/profile_shapes.py --shapes decode_b8 --profiler --out results/profile-decode.json

# Per-step trace of a real replay (unsynced judge-equivalent clock)
python benchmark/step_trace.py --public-inputs public-inputs.json \
  --workload pressure --variant optimized --out results/step-trace-pressure.json

# Env-knob grid; each config runs in a fresh subprocess, results appended to JSONL
python benchmark/sweep.py --public-inputs public-inputs.json \
  --grid IIPC_JITTER_MS=20,40,60,80,120 --trials 3 --out results/sweep.jsonl
```

## Repository layout

- `submission.py` — judge adapter (`make_engine`), step execution, counters
- `engine/config.py` — tunables and environment overrides
- `engine/cache.py` — static KV pool and chained block-hash prefix cache
- `engine/forward.py` — batched exact Qwen2 forward over static slots
- `engine/scheduler.py` — adaptive jitter-capped planner and fixed-chunk ablation
- `benchmark/practice.py` — baseline reference, warmup/replay contract, JSON writer
- `benchmark/setup_t4.py`, `benchmark/prepare_inputs.py` — Colab environment and tokenization
- `benchmark/debug_exact.py`, `benchmark/debug_trace.py`, `benchmark/debug_baseline.py` — local checks
- `benchmark/profile_shapes.py`, `benchmark/step_trace.py`, `benchmark/sweep.py`, `benchmark/make_report.py` — profiling, sweep and report tools
- `TODO.md` — optimization roadmap and guardrails
- `results/practice.json` — raw three-trial T4 measurements
- `report.pdf` — experimental analysis
