# PS: Drafts on Two Clocks

An exact greedy batched inference engine for `Qwen/Qwen2.5-1.5B` (FP16) on a single Colab NVIDIA T4.

This project was built for the IICPC hackathon problem "Drafts on Two Clocks". 

## overview
implements `submission.py::make_engine(context, variant)` with two variants:

- `optimized`: batched exact inference with a scheduler tuned for low time-to-first-token and low inter-token gaps.
- `ablation`: same engine and kernels, but with fixed 128-token prefill chunks, one prefill request per step, and no decode admission cap.

## current state

- Public practice results are saved in `results/practice.json` (3 trials, Tesla T4, FP16, `torch 2.12.0+cu126`, commit `38f9633`), with full summaries and an interleaved `cached_scaled` A/B in `results/public_inputs/`.
- Exactness: every timed trial of `optimized` and `ablation` matches `baseline` token IDs and counts on both public workloads (`exact_fraction = 1.0`, all 3/3 runs each), all official 125% guards pass, and the Qwen canary passes.
- Public practice medians (public traces are practice only; official scoring uses 4 hidden Burst + 4 hidden Pressure traces):

| Workload | Variant | Primary metric (median) | Speedup vs baseline | Makespan (median) | Exact | Peak MiB |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Burst | baseline | 8687.4 ms p95 TTFT | 1.00x | 12095.0 ms | 1.000 | 3216 |
| Burst | optimized | 2241.2 ms p95 TTFT | **3.88x** | 5078.8 ms | 1.000 | 7837 |
| Burst | ablation | 3336.1 ms p95 TTFT | 2.60x | 5012.6 ms | 1.000 | 7836 |
| Pressure | baseline | 421.4 ms p95 worst gap | 1.00x | 14038.3 ms | 1.000 | 3230 |
| Pressure | optimized | 97.3 ms p95 worst gap | **4.33x** | 6432.1 ms | 1.000 | 7837 |
| Pressure | ablation | 147.2 ms p95 worst gap | 2.86x | 6399.8 ms | 1.000 | 7836 |

- Peak memory of `optimized` is ~7,837 MiB (7.65 GiB) because `cached_scaled` keeps an extra FP32 K/V mirror (+4,369 MiB over SDPA); this fits comfortably on a 15 GiB T4.
- Interleaved A/B of `cached_scaled` (`IIPC_DECODE_CACHED_SCALED=1` vs `0`, 3 rounds each, identical schedules and `exact=1.0` in every round): burst p95 TTFT 2500.7 -> 2307.2 ms (-7.7%), pressure p95 worst gap 103.3 -> 98.0 ms (-5.1%).

## how ?

- **Static KV cache**: preallocated per-request slots, no per-step cache rebuilding.
- **Exact batched forward**: decoding requests are batched while keeping results bit-exact to the reference behavior.
- **`cached_scaled` decode attention**: single-token FP16 decode reads a pre-scaled, per-head-repeated FP32 K/V mirror (`StaticKVCache.kv32`) and runs direct FP32 `matmul` + `softmax` + `matmul` per unpadded row instead of SDPA's per-call casts and GQA expansion. Bit-identical to SDPA on T4 FP16 (4,155/4,155 sweep cases). Controlled by `IIPC_DECODE_CACHED_SCALED` in `engine/config.py`.
- **CUDA graphs**: replay recorded GPU work to cut Python/kernel launch overhead.
- **Scheduling**: decode runs first; prompt prefill is chunked so active streams keep making progress.
- **Prefix reuse**: shared prompt prefixes can reuse already-computed KV blocks when safe.

## detailed architecture
<img width="3691" height="2170" alt="image" src="https://github.com/user-attachments/assets/2421ba20-baf0-416c-a48b-ccbad96e7c8d" />

## flamegraph
![Flame burst](./results/profile/flame-burst.svg)

## run on colab (T4)

Select a **T4 GPU** runtime, then run from the submitted commit:

```bash
git clone https://github.com/dhruvkjain/infer_experiment.git
cd infer_experiment
python benchmark/setup_t4.py
python benchmark/prepare_inputs.py --out public-inputs.json
python benchmark/practice.py --public-inputs public-inputs.json --out results/practice.json --trials 3 --canary
```

The last command (defaults: `--variants baseline optimized ablation`, `--workloads burst pressure`, `--device cuda`) writes the committed `results/practice.json` and takes roughly 4-5 minutes on a T4 including model load and per-variant warmups. Keeping `baseline` in `--variants` is required for a real `exact_fraction` check: `practice.py` reports `exact_fraction = 1.0` unconditionally when `baseline` is omitted.

`cached_scaled` bit-exactness check and full public-inputs benchmark (writes `summary.md`, `summary.json` and `sweep-ab.jsonl` under `results/public_inputs/` without overwriting `results/practice.json`):

```bash
python benchmark/check_decode_cached.py --device cuda --sweep --seeds 5
python benchmark/run_public_inputs.py --public-inputs public-inputs.json \
  --out-dir results/public_inputs --trials 3 --canary --check --ab-cached --ab-rounds 3
```

To reproduce an `optimized`-only canary check (`exact_fraction` is checked against `public-oracle.json` via `--canary`, not baseline):

```bash
python benchmark/practice.py --public-inputs public-inputs.json --trials 1 \
  --variants optimized --workloads burst --canary --out results/canary.json
```

For profiling (`cached_scaled` on/off phases, decode microbenchmark, nsys/ncu), open `profile_engine.ipynb` on a Colab T4 runtime.

Local CPU-only logic checks (no model download):

```bash
python benchmark/practice.py --tiny --trials 1 --out results/tiny-check.json
python benchmark/debug_exact.py
```

## main files

- `submission.py` - judge entry point (`make_engine`)
- `engine/scheduler.py` - decode cap, prompt chunks, fixed-chunk ablation
- `engine/config.py` - tunables with `IIPC_*` environment overrides (`DECODE_CACHED_SCALED`, etc.)
- `engine/cache.py` - KV slots, FP32 `kv32` mirror (`cached_scaled`), prefix blocks and their owners
- `engine/forward.py` - exact forward: separate rows, attention, KV writes
- `engine/graphs.py` - exact forward with CUDA graph segments and `cached_scaled` decode attention
- `benchmark/` - measurement, profiling, and debug scripts (`practice.py`, `run_public_inputs.py`, `check_decode_cached.py`, `ab_sweep.py`)
- `profile_engine.ipynb` - Colab T4 profiling notebook (phase traces, decode A/B, nsys, ncu, public_inputs benchmark)
- `results/practice.json` - saved public practice measurements (`practice.py` raw output)
- `results/public_inputs/` - `summary.md`/`summary.json`, raw `practice.json`, and interleaved `cached_scaled` A/B (`sweep-ab.jsonl`)
- `results/profile/` - phase summaries, `decode-bench.json`, nsys/ncu summaries (large `.ncu-rep` and `*-trace.json` captures are gitignored)
- `report-evidence.md` - measured tables and analysis mapped to the report rubric
- `report.pdf` - report

## Notes

- This repo is tuned for the hackathon's T4/Colab setup.
- `requirements.txt` is empty because the expected environment already provides the main dependencies.
