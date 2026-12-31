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
2. **Bit-exact batched forward** (`engine/forward.py`, `IIPC_EXACT=1`): all
   decoding requests advance in one forward, and every logit is bitwise equal to
   the one-request reference on the T4. FP16 results depend on which GPU kernel
   runs, so each request gets the kernel calls it would get alone: strided-batched
   or per-row GEMMs, one unpadded attention call per request, RMSNorm means
   reduced per request, and prompts in single-request 128-token chunks.
3. **CUDA graphs** (`engine/graphs.py`): launching the thousands of small kernels of
   an exact forward took the host longer than running them took the GPU. Everything
   between two attention calls is recorded once and replayed with one launch. The
   graphs hold no request state and are recorded when the first engine is created,
   before the clock starts (~13 s, ~1.8 GiB of GPU memory on top of the allocated peak).
4. **Two-clock scheduling** (`engine/scheduler.py`, `optimized`): each step decodes
   first, then runs one 128-token prompt chunk of the oldest waiting prompt. Exact decode costs about the same per
   request at any batch size, so new streams stop joining decode once
   `IIPC_DECODE_CAP=4` are running. Every request still gets its first token straight
   away, and running streams are never paused, but a late stream can wait longer for
   its second token. Objects loaded before the replay are hidden from Python's garbage
   collector while the engine is alive, which avoids ~250 ms pauses.
5. **Prefix reuse from live slots** (`engine/cache.py`): prompts are split into chained
   128-token blocks. A block can be copied as soon as any request in this replay has
   computed it, twins wait for it instead of computing it again, and an exact repeat
   of a prompt needs no forward at all.

`METHODS.md` shows the whole design, the progress so far, and every method tried or
ruled out, including why ride-along prefill is not used.

The **ablation** variant uses the exact same cache, batching and prefix path,
but replaces the scheduler with one fixed 128-token prefill chunk for the oldest
prefill request per step and no decode cap. This isolates the contribution of
scheduling.

All knobs are overridable with `IIPC_*` environment variables (`engine/config.py`).

## Reproduce `results/practice.json` on a Colab T4

Start with a Colab runtime with one hosted NVIDIA T4, then run from this commit:

```bash
git clone https://github.com/sidd-27/infer_experiment.git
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

| Workload | Variant | Exact | p95 TTFT (ms) | p95 worst gap (ms) | Makespan (ms) | Peak (MiB) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Burst | baseline | 1.000 | 8025.9 | — | 11495.2 | 3216.3 |
| Burst | optimized | 1.000 | 2431.4 | — | 5528.3 | 3473.2 |
| Burst | ablation | 1.000 | 3686.6 | — | 5541.6 | 3473.2 |
| Pressure | baseline | 1.000 | 12061.5 | 336.4 | 13531.4 | 3229.8 |
| Pressure | optimized | 1.000 | 6449.0 | 113.4 | 7856.4 | 3478.1 |
| Pressure | ablation | 1.000 | 6289.5 | 170.0 | 7357.4 | 3478.1 |

Measured 2026-12-30 at commit `92c22ab`. Optimized improves Burst p95 TTFT by
**3.30×** and Pressure p95 worst gap by **2.97×**. The slowest single trials reach
3.28× and 2.81×. The raw data is in `results/practice.json`.

The Pressure ratio depends a lot on the baseline: its median gap was between 336 and
470 ms in our five official runs. The run before this one (`f45df63`) gave 3.95× with a
470 ms baseline, although our own gap was slightly longer then (119 against 113 ms).

While streams decode, only one prompt gets a piece per step (`82c4fcc`). This changes
nothing on the public pair, but on random T4 traces with 20 mixed prompts it shortens the
Pressure gap from about 133 to 111 ms.

On 32 random traces drawn from the official limits (`benchmark/trace_suite.py`,
seeds 1–4, at `f45df63`), every token matches the baseline, every guard passes, and the official
formula gives 17.9 of 20 points for Burst and 19.6 of 20 for Pressure. A trace with a
single request is the weak spot at ~1.3×, because nothing can be batched or shared.

The first engine reached 4.26× and 3.58× but was not bit-exact: about 0.1% of
tokens flipped on FP16 near-ties. Its raw data is the `results/practice.json` of
commit `7f298dd`. Reproduce it with
`IIPC_EXACT=0 IIPC_DECODE_CAP=0 IIPC_PREFIX_REUSE=0 IIPC_PREFIX_SLOTS=0 IIPC_WIDE_QUEUE=4 IIPC_GC_FREEZE=0 IIPC_PREFILL_PACK=1`. See `TODO.md` section 1c.

See `report.pdf` for the analysis and observed limits. It is a working draft whose text
the team still has to rewrite (`DRAFT` in `benchmark/make_report.py`).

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

# Interleaved A/B rounds in one process, robust to T4 clock changes
python benchmark/ab_sweep.py --public-inputs public-inputs.json \
  --rounds 4 --config "" --config DECODE_CAP=2

# Random traces from the official limits, scored with the official formula and guards
python benchmark/trace_suite.py --public-inputs public-inputs.json --seed 1 --out results/suite-1.jsonl

# Rank scheduler settings on many random traces with a virtual clock, CPU only
python benchmark/simulate.py --seeds 100:150 --config "" --config DECODE_CAP=5

# GPU cores, CPU cores and memory: ledger, kernel groups, replay samples
python benchmark/resource_profile.py --public-inputs public-inputs.json --out results/resource-profile.json

# Are all logits bitwise equal to the reference, and if not, which op differs?
python benchmark/exactness_probe.py --public-inputs public-inputs.json
python benchmark/op_invariance.py --public-inputs public-inputs.json
```

## Repository layout

- `submission.py` — judge adapter (`make_engine`), step execution, counters
- `requirements.txt` — empty, because the supplied environment is sufficient
- `engine/config.py` — tunables and environment overrides
- `engine/cache.py` — static KV pool and chained block-hash prefix cache
- `engine/forward.py` — batched exact Qwen2 forward over static slots
- `engine/graphs.py` — exact forward recorded as CUDA graphs
- `engine/scheduler.py` — adaptive jitter-capped planner and fixed-chunk ablation
- `benchmark/practice.py` — baseline reference, warmup/replay contract, JSON writer
- `benchmark/setup_t4.py`, `benchmark/prepare_inputs.py` — Colab environment and tokenization
- `benchmark/debug_exact.py`, `benchmark/debug_trace.py`, `benchmark/debug_baseline.py` — local checks
- `benchmark/profile_shapes.py`, `benchmark/step_trace.py`, `benchmark/sweep.py`, `benchmark/ab_sweep.py`, `benchmark/make_report.py` — profiling, sweep and report tools
- `benchmark/exactness_probe.py`, `benchmark/op_invariance.py` — bitwise checks against the reference
- `benchmark/trace_suite.py`, `benchmark/simulate.py` — random traces with the official score, on the T4 or simulated
- `benchmark/resource_profile.py` — memory ledger, kernel groups with core occupancy, CPU and GPU use in a replay
- `benchmark/host_noise.py` — finds CPU use on the VM that does not come from the engine
- `METHODS.md` — architecture diagram with every method considered
- `TODO.md` — optimization roadmap, measurements and guardrails
- `results/practice.json` — raw three-trial T4 measurements (commit `92c22ab`)
- `report.pdf` — experimental analysis (working draft)
