# PS: Drafts on Two Clocks

An exact greedy batched inference engine for `Qwen/Qwen2.5-1.5B` (FP16) on a single Colab NVIDIA T4.

This project was built for the IICPC hackathon problem "Drafts on Two Clocks". 

## overview
implements `submission.py::make_engine(context, variant)` with two variants:

- `optimized`: batched exact inference with a scheduler tuned for low time-to-first-token and low inter-token gaps.
- `ablation`: same engine and kernels, but with simpler fixed scheduling (one prefill chunk per step, no decode cap).

## current state

- Public practice results are saved in `results/practice.json` (3 trials, T4 FP16).
- The optimized variant matches the baseline outputs exactly on the measured runs.
- On the saved public runs, optimized improves against baseline:
  - Burst p95 time to first token: **3.30x** (8025.9 ms -> 2431.4 ms)
  - Pressure p95 worst gap: **2.97x** (336.4 ms -> 113.4 ms)

## how ?

- **Static KV cache**: preallocated per-request slots, no per-step cache rebuilding.
- **Exact batched forward**: decoding requests are batched while keeping results bit-exact to the reference behavior.
- **CUDA graphs**: replay recorded GPU work to cut Python/kernel launch overhead.
- **Scheduling**: decode runs first; prompt prefill is chunked so active streams keep making progress.
- **Prefix reuse**: shared prompt prefixes can reuse already-computed KV blocks when safe.

## detailed architecture
<img width="3691" height="2170" alt="image" src="https://github.com/user-attachments/assets/2421ba20-baf0-416c-a48b-ccbad96e7c8d" />


## run on colab (T4)

```bash
git clone https://github.com/dhruvkjain/infer_experiment.git
cd infer_experiment
python benchmark/setup_t4.py
python benchmark/prepare_inputs.py --out public-inputs.json
python benchmark/practice.py --public-inputs public-inputs.json --out results/practice.json
```

Optional canary check:

```bash
python benchmark/practice.py --public-inputs public-inputs.json --trials 1 \
  --variants optimized --workloads burst --canary --out results/canary.json
```

Local CPU-only logic checks (no model download):

```bash
python benchmark/practice.py --tiny --trials 1 --out results/tiny-check.json
python benchmark/debug_exact.py
```

## main files

- `submission.py` - judge entry point (`make_engine`)
- `engine/scheduler.py` - decode cap, prompt chunks, fixed-chunk ablation
- `engine/cache.py` - KV slots, prefix blocks and their owners
- `engine/forward.py` - exact forward: separate rows, attention, KV writes
- `engine/graphs.py` - the same forward recorded as CUDA graphs
- `benchmark/` - measurement, profiling, and debug scripts
- `results/practice.json` - saved public practice measurements
- `report.pdf` - report draft

## Notes

- This repo is tuned for the hackathon's T4/Colab setup.
- `requirements.txt` is empty because the expected environment already provides the main dependencies.
